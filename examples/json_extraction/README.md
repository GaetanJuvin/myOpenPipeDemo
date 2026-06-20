# JSON Extraction — RL example

Train a small model to turn a sentence into a strict JSON object using
reinforcement learning (GRPO) with a **programmatic reward** — no LLM judge.

```text
"Maria is 34 and lives in Lisbon."  ->  {"name": "Maria", "age": 34, "city": "Lisbon"}
```

Single-turn, fully reproducible, scored in code. The mechanism this demonstrates
is explained end to end in [`../../HOW_IT_WORKS.md`](../../HOW_IT_WORKS.md).

## 1. Offline reward check — no GPU, no install

The reward logic runs on the Python standard library alone:

```bash
python extract.py --check
```

```text
reward  valid_json  field_acc  case
------------------------------------------------
 1.00           1      1.00   perfect
 1.00           1      1.00   fenced
 0.73           1      0.67   one field wrong
 0.20           1      0.00   valid but all wrong
 0.00           0      0.00   not json
 0.00           1      0.00   json array
```

## 2. Real training — needs the ART library + a GPU

`extract.py` calls the real ART API (`art.TrajectoryGroup`,
`gather_trajectory_groups`, `LocalBackend`). To actually train, install ART and
run on a CUDA machine:

```bash
pip install "openpipe-art[backend]"
export WANDB_API_KEY=...
python extract.py
```

You'll see the mean reward climb as the model first learns to emit valid JSON,
then the correct field values:

```text
step  1  mean_reward=0.41
step  5  mean_reward=0.74
step 10  mean_reward=0.92
```

## How it maps to ART

| Concept | Where it lives in `extract.py` |
| --- | --- |
| Scenario (input + gold answer) | `Extraction` dataclass, `TRAIN` / `VALIDATION` |
| Reward function | `score_extraction` — pure Python, unit-testable |
| One attempt | `rollout()` — builds an `art.Trajectory`, calls the model, scores it |
| GRPO comparison group | `art.TrajectoryGroup` of `ROLLOUTS_PER_GROUP` rollouts |
| Training step | `gather_trajectory_groups(...)` → `backend.train(...)` → `model.log(...)` |

## Things to try

- **Tighten the reward** — penalize extra keys, or require `age` to be a real
  integer (not the string `"34"`).
- **Harder inputs** — sentences with two people, or a missing field, so the
  model must decide what to emit.
- **A learned judge** — replace `score_extraction` with an LLM judge
  (`ruler_score_group` in ART) and compare it to the code reward.
