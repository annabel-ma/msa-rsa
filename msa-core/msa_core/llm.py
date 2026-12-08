"""Local LLM backends (no external API).

Backends
--------
* `vllm` (default): loads the model in-process with vLLM and generates whole
  batches at once. Needs a CUDA GPU and `uv sync --extra gpu`.
* `server`: an OpenAI-compatible server you host yourself, e.g. on a GPU box:
      vllm serve Qwen/Qwen3.8-27B --reasoning-parser qwen3 --language-model-only
  then `--backend server --base-url http://<host>:8000/v1`.
* `replay:<example-set>/<example>`: an offline stand-in for testing the
  plumbing without a GPU.

Models (`--model`, a preset name or any Hugging Face id)
--------------------------------------------------------
  llama-3.1-70b    the paper's model. bf16 needs ~140 GB (`--tp 2` on 2x80 GB)
  llama-3.1-8b     small model for trying the pipeline on one GPU
  qwen3.8-27b      Qwen/Qwen3.8-27B, bf16 ~54 GB (one 80 GB GPU)
  qwen3.8-27b-fp8  Qwen/Qwen3.8-27B-FP8, ~27 GB (one 40-48 GB GPU)
  qwen4-35b-a3b    Qwen/Qwen4-35B-A3B, mixture of experts with 3B active parameters.
                   Needs the vllm/vllm-openai:qwen4 image, so use it through
                   `--backend server` (see msa-core/scripts/cannon/with_vllm_server.sh)

Qwen3.8 and Qwen4 think by default. We turn thinking off unless `--thinking` is
passed, because the paper's LM was a non-reasoning model. Any `<think>` block
that reaches the output is stripped before parsing.

Every backend takes a batch of `Request`s. Responses are cached on disk, keyed by
the model configuration, the full request and its `sample_id`, so an interrupted
run resumes without regenerating. The sample_id also seeds the sampler.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .examples import Example, load_example


@dataclass(frozen=True)
class ModelPreset:
    hf_id: str
    # Sampling settings other than temperature (temperatures come from the paper's stages).
    sampling: dict = field(default_factory=dict)
    supports_thinking: bool = False
    engine_kwargs: dict = field(default_factory=dict)
    note: str = ""
    # Whether the reply can be forced to start with given text (Request.prefill). Qwen4's chat format can't.
    supports_prefill: bool = True


_QWEN38_ENGINE = {"language_model_only": True}  # skip the vision tower; text-only task
_QWEN38_SAMPLING = {"top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}  # model card, non-thinking mode

MODEL_PRESETS = {
    "llama-3.1-70b": ModelPreset("meta-llama/Llama-3.1-70B-Instruct", note="paper's model"),
    "llama-3.1-8b": ModelPreset("meta-llama/Llama-3.1-8B-Instruct", note="for smoke tests"),
    "qwen3.8-27b": ModelPreset("Qwen/Qwen3.8-27B", _QWEN38_SAMPLING, True, _QWEN38_ENGINE),
    "qwen3.8-27b-fp8": ModelPreset("Qwen/Qwen3.8-27B-FP8", _QWEN38_SAMPLING, True, _QWEN38_ENGINE),
    # Same recommended non-thinking sampling as Qwen3.8 (model card).
    "qwen4-35b-a3b": ModelPreset("Qwen/Qwen4-35B-A3B", _QWEN38_SAMPLING, True, _QWEN38_ENGINE,
                                 note="serve with the vllm/vllm-openai:qwen4 image", supports_prefill=False),
}
DEFAULT_MODEL = "llama-3.1-70b"

# Qwen3.8 thinking-mode sampling, from the model card.
_QWEN38_THINKING_SAMPLING = {"top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}


def resolve_model(name: str) -> ModelPreset:
    if name in MODEL_PRESETS:
        return MODEL_PRESETS[name]
    for p in MODEL_PRESETS.values():
        if p.hf_id == name:
            return p
    return ModelPreset(name)


@dataclass(frozen=True)
class Request:
    user: str
    system: str | None = None
    temperature: float = 0.0
    max_tokens: int = 4096
    sample_id: str = "0"
    # Text the assistant's reply is forced to start with (returned as part of the reply).
    prefill: str | None = None

    def messages(self) -> list[dict]:
        msgs = ([{"role": "system", "content": self.system}] if self.system else []) + [
            {"role": "user", "content": self.user}
        ]
        if self.prefill:
            msgs.append({"role": "assistant", "content": self.prefill})
        return msgs

    def key(self, fingerprint: str) -> str:
        payload = [fingerprint, self.messages(), self.temperature, self.max_tokens, self.sample_id]
        return hashlib.sha256(json.dumps(payload).encode()).hexdigest()

    def seed(self) -> int:
        return int(hashlib.sha256(self.sample_id.encode()).hexdigest()[:8], 16)


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def strip_thinking(text: str) -> str:
    text = _THINK_RE.sub("", text)
    # A reasoning parser may already have removed the opening tag.
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.lstrip()


class DiskCache:
    """Append-only JSONL cache that is safe for many jobs at once.

    Several Slurm jobs on different nodes can share one cache over NFS, where
    concurrent appends to a single file can interleave. So each process writes
    only to its own shard, `<name>.d/<host>-<job>-<pid>-<time>.jsonl`, and at
    start-up every process reads the legacy single file `path` (if present) plus
    all shards. Unreadable lines (e.g. a shard another job is still writing) are
    skipped with a warning rather than crashing the run.
    """

    def __init__(self, path: Path):
        self.path = path
        self.shard_dir = path.with_name(path.stem + ".d")
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        job = os.environ.get("SLURM_JOB_ID", "local")
        self.shard = self.shard_dir / f"{socket.gethostname()}-{job}-{os.getpid()}-{int(time.time())}.jsonl"
        self._lock = threading.Lock()
        self._data: dict[str, str] = {}
        bad = 0
        for f in [path, *sorted(self.shard_dir.glob("*.jsonl"))]:
            if not f.is_file():
                continue
            with f.open(encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                        self._data[rec["key"]] = rec["response"]
                    except (json.JSONDecodeError, KeyError, TypeError):
                        bad += 1
        if bad:
            print(f"[cache] skipped {bad} unreadable line(s) in {path} and {self.shard_dir}/", file=sys.stderr)

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def put_many(self, items: list[tuple[str, str]]):
        if not items:
            return
        text = "".join(json.dumps({"key": k, "response": r}) + "\n" for k, r in items)
        with self._lock:
            with self.shard.open("a", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            self._data.update(items)


class CachedBackend:
    """Shared cache handling; subclasses implement `_generate(requests)`."""

    name: str
    fingerprint: str
    cache: DiskCache | None = None
    supports_prefill: bool = True

    def generate(self, requests: list[Request]) -> list[str]:
        out: list[str | None] = [None] * len(requests)
        todo = []
        for i, r in enumerate(requests):
            hit = self.cache.get(r.key(self.fingerprint)) if self.cache else None
            if hit is not None:
                out[i] = hit
            else:
                todo.append(i)
        if todo:
            fresh = self._generate([requests[i] for i in todo])
            for i, text in zip(todo, fresh):
                out[i] = strip_thinking(text)
            if self.cache:
                self.cache.put_many([(requests[i].key(self.fingerprint), out[i]) for i in todo])
        return out  # type: ignore[return-value]

    def complete(self, request: Request) -> str:
        return self.generate([request])[0]

    def _generate(self, requests: list[Request]) -> list[str]:
        raise NotImplementedError


@dataclass
class GenConfig:
    preset: ModelPreset
    thinking: bool = False
    reasoning_effort: str | None = None
    thinking_token_budget: int = 16384  # extra max_tokens added when thinking is on

    def __post_init__(self):
        if self.thinking and not self.preset.supports_thinking:
            raise SystemExit(f"{self.preset.hf_id} has no thinking mode")

    def sampling(self) -> dict:
        if self.thinking and self.preset.hf_id.startswith(("Qwen/Qwen3.8", "Qwen/Qwen4")):
            return dict(_QWEN38_THINKING_SAMPLING)
        return dict(self.preset.sampling)

    def chat_template_kwargs(self) -> dict | None:
        if not self.preset.supports_thinking:
            return None
        kw = {"enable_thinking": self.thinking}
        if self.thinking and self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        return kw

    def max_tokens(self, base: int) -> int:
        return base + (self.thinking_token_budget if self.thinking else 0)

    def fingerprint(self) -> str:
        return json.dumps([self.preset.hf_id, self.thinking, self.reasoning_effort, self.sampling()])


class VLLMBackend(CachedBackend):
    def __init__(self, gen: GenConfig, *, tensor_parallel_size: int = 1, max_model_len: int = 32768,
                 gpu_memory_utilization: float = 0.92, quantization: str | None = None,
                 extra_engine_kwargs: dict | None = None, cache: DiskCache | None = None):
        try:
            from vllm import LLM
        except ImportError as e:
            raise SystemExit("vLLM is not installed. On the GPU machine run: uv sync --extra gpu") from e
        self.gen = gen
        self.name = gen.preset.hf_id
        self.fingerprint = gen.fingerprint()
        self.cache = cache
        self.supports_prefill = gen.preset.supports_prefill
        engine = dict(gen.preset.engine_kwargs)
        engine.update(extra_engine_kwargs or {})
        # The model-stage prompt carries 3-4 complete worked examples (~15-25k tokens).
        self._engine_args = dict(
            model=gen.preset.hf_id,
            tensor_parallel_size=tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            quantization=quantization,
            enable_prefix_caching=True,  # the few-shot examples repeat across requests
            **engine,
        )
        self._llm_instance = None

    @property
    def _llm(self):
        # Loaded on first use, so a rerun answered entirely from the cache needs no GPU.
        if self._llm_instance is None:
            from vllm import LLM
            self._llm_instance = LLM(**self._engine_args)
        return self._llm_instance

    def _generate(self, requests):
        from vllm import SamplingParams

        extra = self.gen.sampling()
        params = [
            SamplingParams(temperature=r.temperature, max_tokens=self.gen.max_tokens(r.max_tokens),
                           seed=r.seed(), **extra)
            for r in requests
        ]
        kwargs = {}
        if (ctk := self.gen.chat_template_kwargs()) is not None:
            kwargs["chat_template_kwargs"] = ctk
        out: list[str | None] = [None] * len(requests)
        # Prefilled requests continue the final assistant message instead of starting a new one.
        for prefilled in (False, True):
            idx = [i for i, r in enumerate(requests) if bool(r.prefill) == prefilled]
            if not idx:
                continue
            mode = dict(add_generation_prompt=False, continue_final_message=True) if prefilled else {}
            outputs = self._llm.chat([requests[i].messages() for i in idx], [params[i] for i in idx],
                                     use_tqdm=True, **mode, **kwargs)
            for i, o in zip(idx, outputs):
                out[i] = (requests[i].prefill or "") + o.outputs[0].text
        return out


class ServerBackend(CachedBackend):
    """A self-hosted OpenAI-compatible server (e.g. `vllm serve`)."""

    def __init__(self, gen: GenConfig, base_url: str, *, api_key_env: str = "LOCAL_API_KEY",
                 concurrency: int = 32, cache: DiskCache | None = None):
        from openai import OpenAI

        self.gen = gen
        self.name = gen.preset.hf_id
        self.fingerprint = gen.fingerprint()
        self.cache = cache
        self.supports_prefill = gen.preset.supports_prefill
        self.concurrency = concurrency
        self._client = OpenAI(api_key=os.environ.get(api_key_env, "EMPTY"), base_url=base_url)

    def _one(self, r: Request) -> str:
        sampling = self.gen.sampling()
        extra_body = {k: v for k, v in sampling.items() if k == "top_k"}
        if (ctk := self.gen.chat_template_kwargs()) is not None:
            extra_body["chat_template_kwargs"] = ctk
        if r.prefill:  # vLLM server extension: continue the final assistant message
            extra_body.update(add_generation_prompt=False, continue_final_message=True)
        resp = self._client.chat.completions.create(
            model=self.name, messages=r.messages(), temperature=r.temperature,
            max_tokens=self.gen.max_tokens(r.max_tokens), seed=r.seed(),
            **{k: v for k, v in sampling.items() if k != "top_k"},
            extra_body=extra_body or None,
        )
        return (r.prefill or "") + (resp.choices[0].message.content or "")

    def _generate(self, requests):
        with ThreadPoolExecutor(self.concurrency) as pool:
            return list(pool.map(self._one, requests))


class ReplayBackend(CachedBackend):
    """Offline stand-in that answers each MSA stage with a worked example's own blocks.

    Running the pipeline on that example's scenario with this backend checks
    prompt assembly, tag extraction and WebPPL execution without a GPU.
    """

    def __init__(self, example: Example):
        self.example = example
        self.name = self.fingerprint = f"replay:{example.name}"
        self.cache = None

    def _answer(self, user: str) -> str:
        ex = self.example
        if user.startswith("Is the following a reasonable translation") or user.startswith("You are given a scenario"):
            return "Rating: 8/10"
        if "Write a world model in WebPPL" in user:
            return ex.block("<START_WEBPPL_MODEL>", "<END_WEBPPL_MODEL>")
        if "Write a natural language description of the causal structure" in user:
            return ex.block("<START_SCRATCHPAD>", "<END_SCRATCHPAD>")
        if "Translate the conditions and query into WebPPL code" in user:
            return ex.block("<START_LANGUAGE_TO_WEBPPL_CODE>", "<END_LANGUAGE_TO_WEBPPL_CODE>")
        raise ValueError("ReplayBackend does not recognise this prompt")

    def _generate(self, requests):
        return [self._answer(r.user) for r in requests]


def _parse_engine_arg(s: str) -> tuple[str, object]:
    k, _, v = s.partition("=")
    try:
        return k, json.loads(v)
    except json.JSONDecodeError:
        return k, v


def add_llm_args(p):
    g = p.add_argument_group("LLM (local GPU)")
    g.add_argument("--backend", default="vllm",
                   help="vllm | server | replay:<example-set>/<example>, e.g. replay:e1-e2/canoe-racing")
    g.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"preset ({', '.join(MODEL_PRESETS)}) or a Hugging Face model id")
    g.add_argument("--thinking", action="store_true", help="enable thinking mode (Qwen3.8); off by default")
    g.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"],
                   help="thinking depth (Qwen3.8: low, medium, xhigh; Qwen4: low, high, xhigh)")
    g.add_argument("--tensor-parallel-size", "--tp", type=int, default=1)
    g.add_argument("--max-model-len", type=int, default=32768)
    g.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    g.add_argument("--quantization", help="e.g. awq, gptq, fp8")
    g.add_argument("--engine-arg", action="append", default=[], metavar="KEY=VALUE",
                   help="extra vllm.LLM keyword argument, repeatable (value parsed as JSON when possible)")
    g.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
                   help="for --backend server (default: $VLLM_BASE_URL, set by with_vllm_server.sh)")
    g.add_argument("--no-cache", action="store_true")


def make_backend(args, cache_path: Path) -> CachedBackend:
    """The backend chosen on the command line (`add_llm_args`). Replies are cached next to `cache_path`."""
    cache = None if args.no_cache else DiskCache(cache_path)
    if args.backend.startswith("replay:"):
        set_name, _, ex_name = args.backend.removeprefix("replay:").rpartition("/")
        return ReplayBackend(load_example(set_name or "e1-e2", ex_name))
    gen = GenConfig(resolve_model(args.model), thinking=args.thinking, reasoning_effort=args.reasoning_effort)
    if args.backend == "server":
        return ServerBackend(gen, args.base_url, cache=cache)
    if args.backend == "vllm":
        return VLLMBackend(
            gen, tensor_parallel_size=args.tensor_parallel_size, max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization, quantization=args.quantization,
            extra_engine_kwargs=dict(map(_parse_engine_arg, args.engine_arg)), cache=cache,
        )
    raise SystemExit(f"Unknown backend {args.backend!r}")


# --- Response parsing helpers ---------------------------------------------

def extract_block(text: str, start: str, end: str) -> str | None:
    """Return `start ... end` from an LLM response, tolerating a missing end tag."""
    i = text.find(start)
    if i < 0:
        return None
    j = text.find(end, i)
    if j < 0:
        return text[i:].rstrip() + "\n" + end
    return text[i : j + len(end)]


def extract_rating(text: str) -> float | None:
    """Pull a 0-10 rating out of a free-text judgement."""
    for pat in (r"(\d+(?:\.\d+)?)\s*(?:/|out of)\s*10", r"[Rr]ating[^0-9]{0,20}(\d+(?:\.\d+)?)",
                r"[Ss]core[^0-9]{0,20}(\d+(?:\.\d+)?)"):
        m = re.search(pat, text)
        if m and 0 <= float(m.group(1)) <= 10:
            return float(m.group(1))
    nums = [float(n) for n in re.findall(r"\b\d+(?:\.\d+)?\b", text) if 0 <= float(n) <= 10]
    return nums[-1] if nums else None
