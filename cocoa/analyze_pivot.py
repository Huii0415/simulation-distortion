"""Verify the English pivot collisions and compute paired source-level results."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import mean

from run_pivot import REGISTERS, ROOT, normalized_pivot
from run_audit import conversation, sha

ARMS = ("natural", "preserved", "reversed")
REPETITIONS = 10000
SEED = 94933


def read(path, expected):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if [row["id"] for row in rows] != expected:
        raise ValueError(f"Wrong sample or sequence in {path}")
    return rows


def inspect(pivot, scored):
    references = pivot["references"]
    english = {key: normalized_pivot(pivot["english"][key]["text"]) for key in REGISTERS}
    collision = len(set(english.values())) == 1
    probabilities = {}
    decisions = {}
    correct = {}
    seen_prompts = {}
    for event, reverse in (REGISTERS, REGISTERS[::-1]):
        for arm, label in (("natural", "unspecified"), ("preserved", event), ("reversed", reverse)):
            orders = scored["score"][event][arm]
            if len(orders) != 2:
                raise ValueError("Expected both candidate orders")
            values = []
            for formal_first, record in zip((True, False), orders):
                row = {**references, "lang": pivot["language"], "source": english[event]}
                prompt = conversation(row, label, formal_first)
                digest = sha(prompt.encode())
                p_formal = record["probability"]
                if digest != record["prompt_sha256"] or not 0 <= p_formal <= 1:
                    raise ValueError(f"Unexpected prompt hash or probability for {pivot['id']}")
                if seen_prompts.setdefault(digest, p_formal) != p_formal:
                    raise ValueError(f"Inconsistent score for identical prompt in {pivot['id']}")
                values.append(p_formal)
            key = event, arm
            probabilities[key] = mean(values)
            decisions[key] = "formal" if probabilities[key] >= .5 else "informal"
            correct[key] = decisions[key] == event
    if len(seen_prompts) != scored["unique_prompt_count"]:
        raise ValueError("Incorrect unique prompt count")
    neutral_hashes = [
        tuple(order["prompt_sha256"] for order in scored["score"][event]["natural"])
        for event in REGISTERS
    ]
    if collision != (neutral_hashes[0] == neutral_hashes[1]):
        raise ValueError("Strict collision must agree with serialized prompt identity")
    return {
        "id": pivot["id"], "collision": collision, "english": english,
        "probabilities": probabilities, "decisions": decisions, "correct": correct,
        "unique_prompts": len(seen_prompts),
    }


def contrasts(row):
    correct = row["correct"]
    p = row["probabilities"]
    decisions = row["decisions"]
    return [
        mean(correct[key, "preserved"] - correct[key, "natural"] for key in REGISTERS),
        mean(correct[key, "reversed"] - correct[key, "natural"] for key in REGISTERS),
        mean(correct[key, "preserved"] - correct[key, "reversed"] for key in REGISTERS),
        float(all(correct[key, "preserved"] for key in REGISTERS))
        - float(all(correct[key, "natural"] for key in REGISTERS)),
        mean(decisions[key, "preserved"] != decisions[key, "reversed"] for key in REGISTERS),
        mean((1 if key == "formal" else -1) *
             (p[key, "preserved"] - p[key, "reversed"]) for key in REGISTERS),
    ]


def intervals(rows):
    names = ("register_B_minus_A", "register_C_minus_A", "register_B_minus_C",
             "paired_B_minus_A", "cue_choice_flip", "gold_aligned_cue_probability_gain")
    observations = [contrasts(row) for row in rows]
    random = Random(SEED)
    sampled = [[] for _ in names]
    for _ in range(REPETITIONS):
        selected = random.choices(observations, k=len(observations))
        for result, values in zip(sampled, zip(*selected)):
            result.append(mean(values))
    result = {}
    for name, observed, draws in zip(names, zip(*observations), sampled):
        draws.sort()
        result[name] = {"estimate": mean(observed),
                        "ci95": [draws[int(.025 * REPETITIONS)], draws[int(.975 * REPETITIONS)-1]]}
    return result


def summarize(rows):
    result = {"pairs": len(rows), "arms": {}}
    if not rows:
        return result
    for arm in ARMS:
        counts = Counter()
        for row in rows:
            flags = [row["correct"][key, arm] for key in REGISTERS]
            counts["both"] += all(flags)
            for key, flag in zip(REGISTERS, flags):
                counts[key] += flag
        result["arms"][arm] = {
            "formal_correct": counts["formal"], "informal_correct": counts["informal"],
            "overall_correct": counts["formal"] + counts["informal"], "both_correct": counts["both"],
            "formal_error_rate": 1 - counts["formal"]/len(rows),
            "informal_error_rate": 1 - counts["informal"]/len(rows),
        }
    for field, before, after in (("repair", False, True), ("regression", True, False)):
        result[field] = {key: sum((row["correct"][key, "natural"],
                                   row["correct"][key, "preserved"]) == (before, after)
                                 for row in rows) for key in REGISTERS}
    result["contrasts"] = intervals(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record_dir", type=Path)
    args = parser.parse_args()
    expected = json.loads((ROOT / "qwen3-confirmation.jsonl").read_text().splitlines()[0])["metadata"]["items"]
    pivots = read(args.record_dir / "pivots.jsonl", expected)
    scored = read(args.record_dir / "scores.jsonl", expected)
    rows = [inspect(pivot, score) for pivot, score in zip(pivots, scored)]
    collapsed = [row for row in rows if row["collision"]]
    collision_by_cell = Counter(row["id"].rsplit(":", 1)[0] for row in collapsed)
    examples = []
    for row in rows:
        switch = all(row["correct"][key, "preserved"] for key in REGISTERS)
        if row["id"] in ("es:topical_chat:98", "es:topical_chat:15") or (not examples and row["collision"] and switch):
            examples.append({
                "id": row["id"], "english": row["english"], "collision": row["collision"],
                "choices": {key: {arm: row["decisions"][key, arm] for arm in ARMS} for key in REGISTERS},
            })
    print(json.dumps({
        "strict_collision_rate": len(collapsed)/len(rows),
        "strict_collision_count": len(collapsed),
        "collision_by_cell": dict(sorted(collision_by_cell.items())),
        "collision_ids": [row["id"] for row in collapsed],
        "unique_scored_prompts": sum(row["unique_prompts"] for row in rows),
        "bootstrap": {"unit": "source pair", "repetitions": REPETITIONS, "seed": SEED,
                      "interval": "equal-tailed percentile"},
        "all": summarize(rows),
        "strict_collisions": summarize(collapsed),
        "nonidentical_pivots": summarize([row for row in rows if not row["collision"]]),
        "examples": examples,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
