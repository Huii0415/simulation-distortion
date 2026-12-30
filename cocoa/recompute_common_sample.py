"""Compute TE, contextual sensitivity and correctness on the common 128 pairs."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = {
    "0.5B": "qwen05-scores.jsonl",
    "1.5B": "qwen15-scores.jsonl",
    "3B": "qwen3-confirmation.jsonl",
}


def mean(values):
    return math.fsum(values) / len(values)


def entropy(p):
    return -math.fsum(x * math.log2(x) for x in (p, 1 - p) if x > 0.0)


def information(p, q):
    pooled = entropy((p + q) / 2)
    within = (entropy(p) + entropy(q)) / 2
    return pooled, within, max(0., pooled - within)


def read_scores(filename):
    with (ROOT / filename).open(encoding="utf-8") as stream:
        header = json.loads(next(stream))["metadata"]
        rows = [json.loads(line) for line in stream]
    items = header["items"]
    if len(set(items)) != len(items) or items != [record["id"] for record in rows]:
        raise ValueError(f"Score records and selection header disagree: {filename}")
    return items, {record["id"]: record for record in rows}


def first_32_per_cell(items):
    by_cell = defaultdict(list)
    for identifier in items:
        by_cell[identifier.rsplit(":", 1)[0]].append(identifier)
    if len(by_cell) != 4 or any(len(cell) < 32 for cell in by_cell.values()):
        raise ValueError("Expected at least 32 pairs in each of four language–domain cells")
    return {identifier for cell in by_cell.values() for identifier in cell[:32]}


def summarize(pairs, scores):
    entropy = []
    sensitivity = []
    outcomes = Counter()
    for identifier in pairs:
        record = scores[identifier]["formal_probability_by_order"]
        orders = (record["formal"], record["informal"])
        if any(len(arm) != 2 or any(not 0 <= probability <= 1 for probability in arm) for arm in orders):
            raise ValueError(f"Expected two valid order-specific probabilities per request: {identifier}")
        formal, informal = map(mean, orders)
        pooled, _, mutual_information = information(formal, informal)
        entropy.append(pooled)
        sensitivity.append(mutual_information)
        # Following the archived rule, a tie selects the formal candidate.
        outcomes[formal >= 0.5, informal < 0.5] += 1

    both, neither = outcomes[True, True], outcomes[False, False]
    formal_only, informal_only = outcomes[True, False], outcomes[False, True]
    return {
        "translation_entropy_bits": mean(entropy),
        "contextual_sensitivity_bits": mean(sensitivity),
        "formal_correct": both + formal_only,
        "informal_correct": both + informal_only,
        "both_correct": both,
        "one_correct": formal_only + informal_only,
        "neither_correct": neither,
        "overall_correctness": (2 * both + formal_only + informal_only) / (2 * len(pairs)),
    }


def main():
    datasets = {model: read_scores(filename) for model, filename in FILES.items()}
    pairs = datasets["3B"][0]
    cells = Counter(identifier.rsplit(":", 1)[0] for identifier in pairs)
    if len(cells) != 4 or any(count != 32 for count in cells.values()):
        raise ValueError("Expected 32 common pairs in each of four language–domain cells")
    for model in ("0.5B", "1.5B"):
        if first_32_per_cell(datasets[model][0]) != set(pairs):
            raise ValueError(f"Common pairs disagree with the recorded selection order: {model}")
    report = {
        "common_pairs": len(pairs),
        "counts_by_cell": dict(sorted(cells.items())),
        "models": {model: summarize(pairs, scores) for model, (_, scores) in datasets.items()},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
