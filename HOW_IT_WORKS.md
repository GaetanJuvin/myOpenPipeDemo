# How RL fine-tuning works (the harness)

A compact, self-contained explanation of how reinforcement learning fine-tuning
of an LLM works, the way [OpenPipe ART](https://github.com/OpenPipe/ART) does it
(GRPO). It's written to be pasted into an LLM as context, or read on its own. A
runnable example lives in [`examples/json_extraction/`](examples/json_extraction/).

---

## The one-sentence version

The model improves by **making several attempts at the same prompt, scoring
each, and shifting probability toward the tokens of the better attempts** — using
only a scalar reward per attempt, never a "correct answer."

You own three things: **data** (scenarios), **rollout** (run one attempt → a
trajectory), and **reward** (score it). The framework owns inference, the
gradient step, checkpoints, and GPUs.

---

## The loop

```
current model (LoRA adapter served by vLLM)
   │  rollout: N attempts per scenario   (record each sampled token's logprob)
   ▼
N trajectories ──reward()──► N scalar rewards
   │  group-normalize:  advantage = (reward − group_mean) / group_std
   ▼
per-token advantages ─► clipped importance-sampling REINFORCE loss
   │  gradient step — on the model's own (assistant) tokens only
   ▼
updated LoRA adapter ──hot-reload into vLLM── back to the top
```

Four phases per step: **rollout → reward → advantage → update.**

---

## Worked example (one step)

Task: turn `"Maria is 34 and lives in Lisbon."` into
`{"name":"Maria","age":34,"city":"Lisbon"}`. Reward = `0.2` for any valid JSON
object + `0.8 × fraction of correct fields` (so `1.0` is perfect, `0.0` is not
JSON at all). See `score_extraction` in the example.

**1. Rollout ×4**, temperature 1.0, so the attempts genuinely differ:

| attempt | output | reward |
|---|---|---|
| a | `{"name":"Maria","age":34,"city":"Lisbon"}` | 1.00 |
| b | `{"name":"Maria","age":34,"city":"Porto"}`  | 0.73 |
| c | `{"name":"Maria"}` + prose                   | 0.20 |
| d | `Maria is 34...` (not JSON)                  | 0.00 |

During generation the inference server records the **logprob of every token it
sampled** — call these `old_logprobs`. They're the anchor for the update.

**2. Reward → advantage** (the GRPO core). Within the group:

```
group_mean = mean(1.00, 0.73, 0.20, 0.00) = 0.483
group_std  ≈ 0.39
advantage_i = (reward_i − group_mean) / (group_std + 1e-6)
```

| attempt | advantage | meaning |
|---|---|---|
| a | **+1.33** | well above average → do more of this |
| b | +0.63 | slightly above |
| c | −0.73 | below average |
| d | **−1.24** | worst → do less of this |

Two properties this bakes in:

- The signal is **relative to the group**, so you never need a calibrated
  reward — only "better than its siblings." A reward of 0.73 isn't "good" or
  "bad" in the absolute; it's good *because the others scored lower*.
- If all attempts tie, every advantage is 0 and **the group is dropped** — it
  teaches nothing. This is why you want a *dense* reward and *non-zero
  temperature*: both create within-group spread, which is the entire signal.

**3. The update.** Every assistant token inherits its trajectory's advantage.
The default loss (a clipped importance-sampling REINFORCE, sometimes called
CISPO) is, per token:

```
prob_ratio  = exp(new_logprobs − old_logprobs)     # learner vs. the policy that sampled
policy_loss = −( clip(prob_ratio, 1−ε, 1+ε_high) · advantage · new_logprobs )
```

applied **only to the model's own generated tokens** (an `assistant_mask` —
prompt tokens get no gradient).

- For attempt **a** (advantage +1.33), minimizing the loss *raises* the logprobs
  of its tokens → the JSON-shaped output becomes more likely.
- For attempt **d** (−1.24), it *lowers* the logprobs of the non-JSON tokens.
- `prob_ratio` corrects for the slight drift between the weights doing the
  training and the (slightly older) weights that did the sampling; the clip
  (defaults `ε=1.0`, `ε_high=4.0`) keeps that correction stable. An optional
  KL-to-reference penalty exists but is off by default.

**4. Apply & reload.** The gradient updates a **LoRA adapter** (small low-rank
weight deltas, not the full model). The new adapter is hot-loaded back into the
inference server, so the *next* step's rollouts come from the improved model.
Repeat.

---

## Why the reward curve moves the way it does

Early on, most attempts are non-JSON (reward 0) with a few valid ones (0.2). That
spread alone gives positive advantage to "produce a JSON object," so the model
learns the **format** first. Once nearly everything is valid JSON, the remaining
within-group spread comes from **field correctness**, so that's what advantages
now reward. Format, then content — purely because of where the reward *variance*
sits at each stage. You can watch this as `valid_json` saturating to 1.0 before
`field_accuracy` does.

---

## The pieces, and what you write

| Piece | Who writes it | In the example |
|---|---|---|
| Scenarios (input + gold) | you | `Extraction` dataclass, `TRAIN`/`VALIDATION` |
| Reward | you | `score_extraction` (pure Python, unit-testable) |
| Rollout (one attempt → trajectory) | you | `rollout()` |
| Group of N attempts (GRPO unit) | framework API | `art.TrajectoryGroup` |
| Run rollouts, compute advantages, step | framework | `gather_trajectory_groups` → `backend.train` |
| Advantage normalization + loss | framework | upstream ART (`preprocessing/tokenize.py`, `loss.py`) |

The exact formulas above come from upstream ART: the advantage is computed in
`src/art/preprocessing/tokenize.py` (`advantage = reward − reward_mean`, divided
by `reward_std`), and the loss in `src/art/loss.py`.

---

## Design rules that matter in practice

- **Dense reward, not binary.** 0/1 gives almost no gradient when every early
  attempt is wrong. Partial credit (valid-JSON floor + scaled accuracy) gives the
  model a slope to climb.
- **Keep the reward simple and tested.** A reward bug looks exactly like a
  learning failure. The example's `--check` scores known outputs offline so you
  can trust the function before spending any GPU time.
- **Temperature > 0 during rollout.** Identical attempts = zero advantage =
  nothing learned.
- **Validate with one rollout per scenario.** Grouping is a *training*
  construct; during evaluation you're only measuring, so N rollouts per scenario
  is wasted inference.
- **Mask to assistant tokens.** Only gradient the tokens the model produced, not
  the prompt.

---

## The example, inline

The complete script (also at [`examples/json_extraction/extract.py`](examples/json_extraction/extract.py)).
`python extract.py --check` runs the reward offline with no dependencies; real
training needs `pip install "openpipe-art[backend]"` and a CUDA machine.

````python
"""Strict JSON extraction — a single-turn, programmatically-scored RL example.

Each scenario is a short sentence; the agent must reply with a JSON object that
has exactly the keys name (string), age (integer), city (string). The reward is
computed in code, so the loop needs no LLM judge.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from dataclasses import dataclass
from typing import Any

# --- Dataset: input text + the JSON we expect back ------------------------- #

@dataclass(frozen=True)
class Extraction:
    id: str
    text: str
    fields: dict[str, Any]

TRAIN: list[Extraction] = [
    Extraction("t1", "Maria is 34 and lives in Lisbon.",
               {"name": "Maria", "age": 34, "city": "Lisbon"}),
    Extraction("t2", "A developer named Tom, aged 29, is based in Berlin.",
               {"name": "Tom", "age": 29, "city": "Berlin"}),
    Extraction("t3", "In Tokyo you'll find Aiko, who just turned 41.",
               {"name": "Aiko", "age": 41, "city": "Tokyo"}),
    Extraction("t4", "Carlos (52) has lived in Madrid his whole life.",
               {"name": "Carlos", "age": 52, "city": "Madrid"}),
    Extraction("t5", "She introduced herself as Priya, 26, from Mumbai.",
               {"name": "Priya", "age": 26, "city": "Mumbai"}),
    Extraction("t6", "Liam, a 38-year-old from Dublin, runs a bakery.",
               {"name": "Liam", "age": 38, "city": "Dublin"}),
    Extraction("t7", "The new hire is Sofia, 31 years old, relocating to Oslo.",
               {"name": "Sofia", "age": 31, "city": "Oslo"}),
    Extraction("t8", "Nairobi resident Kevin is 45.",
               {"name": "Kevin", "age": 45, "city": "Nairobi"}),
    Extraction("t9", "At 27, Hana moved from her hometown to Seoul.",
               {"name": "Hana", "age": 27, "city": "Seoul"}),
    Extraction("t10", "Diego, who is 60, retired in Bogota.",
               {"name": "Diego", "age": 60, "city": "Bogota"}),
    Extraction("t11", "You should meet Noor; she is 33 and works in Cairo.",
               {"name": "Noor", "age": 33, "city": "Cairo"}),
    Extraction("t12", "An engineer, Sven, 47, commutes daily into Stockholm.",
               {"name": "Sven", "age": 47, "city": "Stockholm"}),
]

VALIDATION: list[Extraction] = [
    Extraction("v1", "Wei is 39 and recently settled in Singapore.",
               {"name": "Wei", "age": 39, "city": "Singapore"}),
    Extraction("v2", "Meet Olga, a 44-year-old from Warsaw.",
               {"name": "Olga", "age": 44, "city": "Warsaw"}),
    Extraction("v3", "Based in Lima, Rosa just celebrated turning 28.",
               {"name": "Rosa", "age": 28, "city": "Lima"}),
    Extraction("v4", "Ahmed, age 36, calls Amman home.",
               {"name": "Ahmed", "age": 36, "city": "Amman"}),
]

# --- Reward: pure Python, no ART import, so it is trivially testable -------- #

SYSTEM_PROMPT = (
    "You extract structured data from text. "
    "Respond with ONLY a JSON object containing exactly these keys: "
    '"name" (string), "age" (integer), "city" (string). '
    "Do not add other keys, prose, or markdown code fences."
)

def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()

def _normalize(value: Any) -> str:
    return str(value).strip().lower()

def score_extraction(content, gold):
    """0.0 = not JSON; 0.2 = valid JSON, fields wrong; 0.2 + 0.8*accuracy."""
    if content is None:
        return 0.0, {"valid_json": 0.0, "field_accuracy": 0.0}
    try:
        parsed = json.loads(_strip_code_fences(content))
    except (json.JSONDecodeError, TypeError):
        return 0.0, {"valid_json": 0.0, "field_accuracy": 0.0}
    if not isinstance(parsed, dict):
        return 0.0, {"valid_json": 1.0, "field_accuracy": 0.0}
    correct = sum(
        1 for key, want in gold.items()
        if key in parsed and _normalize(parsed[key]) == _normalize(want)
    )
    accuracy = correct / len(gold)
    return 0.2 + 0.8 * accuracy, {"valid_json": 1.0, "field_accuracy": accuracy}

# --- Rollout: one scenario -> one Trajectory (the only product-specific code) #

def build_rollout():
    import openai
    import art

    @art.retry(exceptions=(openai.LengthFinishReasonError,))
    async def rollout(model, step, scenario):
        trajectory = art.Trajectory(
            messages_and_choices=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": scenario.text},
            ],
            metadata={"scenario_id": scenario.id, "step": step},
            reward=0,
        )
        client = model.openai_client()
        chat = await client.chat.completions.create(
            model=model.get_inference_name(),
            messages=trajectory.messages(),
            max_completion_tokens=128,
            temperature=1.0,  # diversity within the group is what it learns from
        )
        choice = chat.choices[0]
        trajectory.messages_and_choices.append(choice)
        reward, metrics = score_extraction(choice.message.content, scenario.fields)
        trajectory.reward = reward
        for key, value in metrics.items():
            trajectory.metrics[key] = value
        return trajectory

    return rollout

# --- Training loop --------------------------------------------------------- #

TRAIN_STEPS = 10
GROUPS_PER_STEP = 2
ROLLOUTS_PER_GROUP = 4     # the GRPO comparison group
LEARNING_RATE = 1e-5
VALIDATE_EVERY = 5
SEED = 42

def schedule_batches(scenarios, groups_per_step, steps, seed=SEED):
    """Deterministic per-step batches; reshuffle each epoch so runs resume."""
    rng = random.Random(seed)
    pool, batches = [], []
    while len(batches) < steps:
        if len(pool) < groups_per_step:
            epoch = list(scenarios)
            rng.shuffle(epoch)
            pool.extend(epoch)
        batches.append(pool[:groups_per_step])
        pool = pool[groups_per_step:]
    return batches

async def train():
    import art
    from art.local import LocalBackend
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    rollout = build_rollout()
    model = art.TrainableModel(
        name="qwen-json-v1",
        project="json-extraction",
        base_model="Qwen/Qwen2.5-3B-Instruct",
    )
    backend = LocalBackend()
    await model.register(backend)

    schedule = schedule_batches(TRAIN, GROUPS_PER_STEP, TRAIN_STEPS)
    for step in range(await model.get_step(), TRAIN_STEPS):
        batch = schedule[step]
        train_groups = await art.gather_trajectory_groups(
            (
                art.TrajectoryGroup(
                    (rollout(model, step, s) for _ in range(ROLLOUTS_PER_GROUP)),
                    metadata={"scenario_id": s.id},
                )
                for s in batch
            ),
            pbar_desc=f"train step {step}",
            max_exceptions=ROLLOUTS_PER_GROUP * len(batch),
        )
        result = await backend.train(model, train_groups, learning_rate=LEARNING_RATE)
        await model.log(train_groups, metrics=result.metrics, step=result.step, split="train")

        rewards = [t.reward for g in train_groups for t in g.trajectories]
        mean = sum(rewards) / len(rewards) if rewards else float("nan")
        print(f"step {result.step:>2}  mean_reward={mean:.3f}")

        if VALIDATE_EVERY and result.step % VALIDATE_EVERY == 0:
            # One rollout per scenario: grouping is a training construct only.
            val_groups = await art.gather_trajectory_groups(
                (
                    art.TrajectoryGroup(
                        (rollout(model, result.step, s) for _ in range(1)),
                        metadata={"scenario_id": s.id},
                    )
                    for s in VALIDATION
                ),
                pbar_desc=f"val step {result.step}",
                max_exceptions=len(VALIDATION),
            )
            await model.log(val_groups, step=result.step, split="val")

    print(f"\nDone. Inference model: {model.get_inference_name()}")

# --- Offline reward self-check (no ART, no accounts) ----------------------- #

def check():
    gold = {"name": "Maria", "age": 34, "city": "Lisbon"}
    cases = {
        "perfect":             '{"name": "Maria", "age": 34, "city": "Lisbon"}',
        "fenced":              '```json\n{"name":"Maria","age":34,"city":"Lisbon"}\n```',
        "one field wrong":     '{"name": "Maria", "age": 30, "city": "Lisbon"}',
        "valid but all wrong": '{"name": "X", "age": 1, "city": "Y"}',
        "not json":            "Maria is 34 and lives in Lisbon.",
        "json array":          '["Maria", 34, "Lisbon"]',
    }
    print("reward  valid_json  field_acc  case")
    print("-" * 48)
    for label, content in cases.items():
        reward, metrics = score_extraction(content, gold)
        print(f"{reward:5.2f}   {metrics['valid_json']:9.0f}  "
              f"{metrics['field_accuracy']:8.2f}   {label}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check()
    else:
        asyncio.run(train())

if __name__ == "__main__":
    main()
````
