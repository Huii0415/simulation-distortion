"""Reconstruct the Sections 5.1 and 5.3 examples and accuracies from the archived scores and licensed test files."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

MODELS = {
    "0.5B": "qwen05-scores.jsonl",
    "1.5B": "qwen15-scores.jsonl",
    "3B": "qwen3-confirmation.jsonl",
}
EXAMPLES = ("es:topical_chat:15", "es:topical_chat:98")


def read_records(path):
    header, *records = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    by_id = {row["id"]: row for row in records}
    assert len(by_id) == len(records)
    return header, by_id


def choices(record):
    probabilities = record["formal_probability_by_order"]
    return tuple(mean(probabilities[arm]) >= 0.5 for arm in ("formal", "informal"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="verified CoCoA-MT test files")
    parser.add_argument("--scores", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    header, reference = read_records(args.scores / MODELS["3B"])
    for name, details in header["metadata"]["data"].items():
        content = (args.data / name).read_bytes()
        if sha256(content).hexdigest() != details["sha256"]:
            raise ValueError(f"CoCoA-MT digest mismatch: {name}")
    ids = header["metadata"]["items"]
    assert len(ids) == 128 and set(ids) == set(reference)
    report = {"pairs": len(ids), "correct": {}, "examples": {}}
    for model, name in MODELS.items():
        _, records = read_records(args.scores / name)
        selections = [choices(records[identifier]) for identifier in ids]
        formal = sum(selected_formal for selected_formal, _ in selections)
        informal = sum(not selected_formal for _, selected_formal in selections)
        both = sum(formal_choice and not informal_choice for formal_choice, informal_choice in selections)
        report["correct"][model] = {
            "formal": formal, "informal": informal, "total": formal + informal, "both_requests": both
        }
    for identifier in EXAMPLES:
        language, domain, number = identifier.split(":")
        name = f"formality-control.test.{domain}.en-{language}"
        strings = {
            arm: (args.data / f"{name}.{arm}").read_text(encoding="utf-8").splitlines()[int(number) - 1]
            for arm in ("src", "formal", "informal")
        }
        record = reference[identifier]
        strings["formal_selection_probability"] = {
            arm: mean(record["formal_probability_by_order"][arm]) for arm in ("formal", "informal")
        }
        first, second = choices(record)
        strings["chosen_under_formal_and_informal"] = ["formal" if x else "informal" for x in (first, second)]
        strings["correct_under_formal_and_informal"] = [first, not second]
        report["examples"][identifier] = strings
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
