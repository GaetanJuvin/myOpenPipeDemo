"""Strict JSON extraction — a single-turn, programmatically-scored RL tutorial.

Each scenario is a short sentence; the agent must reply with a JSON object that
has exactly the keys ``name`` (string), ``age`` (integer) and ``city`` (string).
The reward is computed in code, so the loop needs no LLM judge.

This script targets the OpenPipe ART API directly (``import art``). See
``../../HOW_IT_WORKS.md`` for the mechanism this demonstrates.

Offline reward self-check (no GPU, no accounts, no model):

    python extract.py --check

Real training (needs `pip install "openpipe-art[backend]"` + a CUDA machine):

    python extract.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from dataclasses import dataclass
from typing import Any

# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Extraction:
    """One scenario: the input text and the JSON we expect back."""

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


# --------------------------------------------------------------------------- #
# Reward (pure Python — no ART import, so it is trivially testable offline)
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = (
    "You extract structured data from text. "
    "Respond with ONLY a JSON object containing exactly these keys: "
    '"name" (string), "age" (integer), "city" (string). '
    "Do not add other keys, prose, or markdown code fences."
)


def _strip_code_fences(text: str) -> str:
    """Models often wrap JSON in ```json ... ``` fences. Remove them."""
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()[1:]  # drop the opening fence line
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]  # drop the closing fence line
    return "\n".join(lines).strip()


def _normalize(value: Any) -> str:
    return str(value).strip().lower()


def score_extraction(
    content: str | None, gold: dict[str, Any]
) -> tuple[float, dict[str, float]]:
    """Return (reward, metrics) for one model response.

    Reward is shaped to give partial credit:
      * 0.0                   -> output is not a valid JSON object
      * 0.2                   -> valid JSON object, every field wrong
      * 0.2 + 0.8 * accuracy  -> valid JSON, some/all fields correct
      * 1.0                   -> all fields correct

    The 0.2 floor for "valid JSON" gives GRPO a gradient to first learn the
    format, then the content. The metrics are logged next to the reward so you
    can watch format-following and field accuracy separately.
    """
    if content is None:
        return 0.0, {"valid_json": 0.0, "field_accuracy": 0.0}

    try:
        parsed = json.loads(_strip_code_fences(content))
    except (json.JSONDecodeError, TypeError):
        return 0.0, {"valid_json": 0.0, "field_accuracy": 0.0}

    if not isinstance(parsed, dict):
        return 0.0, {"valid_json": 1.0, "field_accuracy": 0.0}

    correct = sum(
        1
        for key, want in gold.items()
        if key in parsed and _normalize(parsed[key]) == _normalize(want)
    )
    accuracy = correct / len(gold)
    reward = 0.2 + 0.8 * accuracy
    return reward, {"valid_json": 1.0, "field_accuracy": accuracy}


# --------------------------------------------------------------------------- #
# Rollout — the only product-specific code. One scenario in, one Trajectory out.
# --------------------------------------------------------------------------- #


def build_rollout():
    """Build the rollout closure. Imported lazily so --check needs no ART."""
    import openai

    import art

    @art.retry(exceptions=(openai.LengthFinishReasonError,))
    async def rollout(model: "art.Model", step: int, scenario: Extraction):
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
            temperature=1.0,  # diversity within the GRPO group is what it learns from
        )
        choice = chat.choices[0]
        trajectory.messages_and_choices.append(choice)

        reward, metrics = score_extraction(choice.message.content, scenario.fields)
        trajectory.reward = reward
        for key, value in metrics.items():
            trajectory.metrics[key] = value
        return trajectory

    return rollout


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #

TRAIN_STEPS = 10
GROUPS_PER_STEP = 2       # scenarios compared per step
ROLLOUTS_PER_GROUP = 4    # the GRPO comparison group: N rollouts of one scenario
LEARNING_RATE = 1e-5
VALIDATE_EVERY = 5
SEED = 42


def schedule_batches(scenarios, groups_per_step, steps, seed=SEED):
    """Deterministic per-step batches: cycle through scenarios, reshuffling
    each epoch. Same schedule every run, so training resumes cleanly."""
    rng = random.Random(seed)
    pool: list = []
    batches: list[list] = []
    while len(batches) < steps:
        if len(pool) < groups_per_step:
            epoch = list(scenarios)
            rng.shuffle(epoch)
            pool.extend(epoch)
        batches.append(pool[:groups_per_step])
        pool = pool[groups_per_step:]
    return batches


async def train() -> None:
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

    print(f"Training '{model.name}' for up to {TRAIN_STEPS} steps...\n")
    for step in range(await model.get_step(), TRAIN_STEPS):
        batch = schedule[step]

        train_groups = await art.gather_trajectory_groups(
            (
                art.TrajectoryGroup(
                    (rollout(model, step, scenario) for _ in range(ROLLOUTS_PER_GROUP)),
                    metadata={"scenario_id": scenario.id},
                )
                for scenario in batch
            ),
            pbar_desc=f"train step {step}",
            max_exceptions=ROLLOUTS_PER_GROUP * len(batch),
        )

        result = await backend.train(model, train_groups, learning_rate=LEARNING_RATE)
        await model.log(
            train_groups, metrics=result.metrics, step=result.step, split="train"
        )

        rewards = [t.reward for g in train_groups for t in g.trajectories]
        mean = sum(rewards) / len(rewards) if rewards else float("nan")
        print(f"step {result.step:>2}  mean_reward={mean:.3f}")

        if VALIDATE_EVERY and result.step % VALIDATE_EVERY == 0:
            # Validation uses ONE rollout per scenario: GRPO grouping is for
            # training only, so paying for 4x here would waste inference.
            val_groups = await art.gather_trajectory_groups(
                (
                    art.TrajectoryGroup(
                        (rollout(model, result.step, scenario) for _ in range(1)),
                        metadata={"scenario_id": scenario.id},
                    )
                    for scenario in VALIDATION
                ),
                pbar_desc=f"val step {result.step}",
                max_exceptions=len(VALIDATION),
            )
            await model.log(val_groups, step=result.step, split="val")

    inference_name = model.get_inference_name()
    print(f"\nDone. Inference model name: {inference_name}")
    print("Call it like any OpenAI-compatible model:")
    print(f'    client.chat.completions.create(model="{inference_name}", messages=[...])')


# --------------------------------------------------------------------------- #
# Offline self-check
# --------------------------------------------------------------------------- #


def check() -> None:
    """Offline sanity check of the reward function — no ART, no accounts."""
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
        print(
            f"{reward:5.2f}   {metrics['valid_json']:9.0f}  "
            f"{metrics['field_accuracy']:8.2f}   {label}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict JSON extraction RL tutorial.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run the offline reward self-check and exit (no training).",
    )
    args = parser.parse_args()

    if args.check:
        check()
    else:
        asyncio.run(train())


if __name__ == "__main__":
    main()
