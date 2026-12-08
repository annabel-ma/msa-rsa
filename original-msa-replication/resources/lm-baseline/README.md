# LM-only baseline: text we wrote

The authors' template (`lm-only-baseline-prompts/lm-only-baseline-prompt`) has
placeholders for the experiment instructions and for the rating scale of each
question type, and the release does not include the text they used. These files
are our reconstruction from the paper's supplement. Replace them if you obtain
the originals.

- `instructions.txt`: experiment instructions, with the slider tutorial
  described in words (the paper says the GIF tutorial was "described in text").
  `{COMMENTARY_NOTE}` is filled with a sentence for Exp. 3 only.
- `scales.json`: anchor labels for each question type. The constant-variable
  scale is copied from the authors' template; the others follow its format.
  The prediction scale matches how the example WebPPL programs score
  `who_would_win_by_how_much` (0 = Team 1 definitely wins, 100 = Team 2
  definitely wins).
