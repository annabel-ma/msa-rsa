#!/bin/bash
# Install Node.js (Linux x64) and WebPPL into msa-core/, where every project looks for them.
set -euo pipefail
cd "$(dirname "$0")/../.."     # msa-core/

if [ ! -x .tools/node/bin/node ]; then
  V=v26.13.1; P=linux-x64; F=node-$V-$P.tar.xz
  mkdir -p .tools/dl && cd .tools/dl
  curl -fsSLO "https://nodejs.org/dist/$V/$F" && curl -fsSLO "https://nodejs.org/dist/$V/SHASUMS256.txt"
  grep " $F\$" SHASUMS256.txt | sha256sum -c -
  tar -xJf "$F" -C .. && mv "../node-$V-$P" ../node && cd ../.. && rm -rf .tools/dl
fi
PATH="$PWD/.tools/node/bin:$PATH" npm install --no-fund --no-audit
