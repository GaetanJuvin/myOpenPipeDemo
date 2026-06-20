# myOpenPipeDemo

A minimal RL fine-tuning harness.

A compact, self-contained explanation of how reinforcement learning fine-tuning
of an LLM works (GRPO), plus one runnable example. Derived from
[OpenPipe ART](https://github.com/OpenPipe/ART) — see [`ATTRIBUTION.md`](ATTRIBUTION.md).

This repo is intentionally small: it's meant to be **read**, or **pasted into an
LLM as context** — not to ship a full training stack.

## Start here

- **[`HOW_IT_WORKS.md`](HOW_IT_WORKS.md)** — the mechanism, end to end: rollout →
  reward → group-normalized advantage → clipped-IS policy update, with a worked
  example.
- **[`examples/json_extraction/`](examples/json_extraction/)** — the example it
  refers to: train a model to extract strict JSON, scored by a few lines of
  Python.

## Try the example offline

The reward logic runs with just the Python standard library — no GPU, no
accounts, nothing to install:

```bash
python examples/json_extraction/extract.py --check
```

Actually training a model needs the full ART library (`pip install openpipe-art`)
and a CUDA machine; see the example's
[README](examples/json_extraction/README.md).

## License & attribution

Apache 2.0, inherited from OpenPipe ART. See [`LICENSE`](LICENSE) and
[`ATTRIBUTION.md`](ATTRIBUTION.md).
