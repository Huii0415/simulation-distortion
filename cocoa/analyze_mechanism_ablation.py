"""Cross intake, handoff and release on the common 128 pairs; audit against the original brief."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import mean

from run_audit import conversation, select

ROOT = Path(__file__).resolve().parent
REQUESTS = ("formal", "informal")


def read(filename):
    with (ROOT / filename).open(encoding="utf-8") as stream:
        header = json.loads(next(stream))["metadata"]
        rows = [json.loads(line) for line in stream]
    identifiers = header["items"]
    if len(set(identifiers)) != len(rows) or identifiers != [row["id"] for row in rows]:
        raise ValueError(f"Misaligned scores: {filename}")
    probabilities = {row["id"]: row["formal_probability_by_order"] for row in rows}
    for record in probabilities.values():
        for by_order in record.values():
            if len(by_order) != 2 or any(not 0 <= value <= 1 for value in by_order):
                raise ValueError(f"Invalid order-specific probabilities: {by_order}")
    return header, probabilities


def receiving_arm(request, intake, handoff):
    received = request if intake else "unspecified"
    represented = received if handoff else "unspecified"
    return received, represented


def chosen(request, intake, handoff, policy, item_scores):
    _, represented = receiving_arm(request, intake, handoff)
    proposal = "formal" if mean(item_scores[represented]) >= 0.5 else "informal"
    return proposal if policy == "qwen" else "formal"


def summarize(pairs, incoming, retained, policy, scores):
    correct = Counter()
    per_request = Counter()
    for identifier in pairs:
        outcomes = tuple(chosen(request, incoming, retained, policy, scores[identifier]) == request
                         for request in REQUESTS)
        correct[sum(outcomes)] += 1
        per_request.update(request for request, success in zip(REQUESTS, outcomes) if success)
    return {
        "formal_correct": per_request["formal"], "informal_correct": per_request["informal"],
        "both_correct": correct[2], "one_correct": correct[1], "neither_correct": correct[0],
        "event_correct": sum(per_request.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Also verify serialized prompts against pinned CoCoA-MT data.")
    args = parser.parse_args()
    archive, with_cue = read("qwen3-confirmation.jsonl")
    ablation, new = read("qwen3-neutral-scores.jsonl")
    for field in ("model", "data", "items", "order"):
        if archive[field] != ablation[field]:
            raise ValueError(f"Run headers disagree: {field}")
    pairs = archive["items"]
    cells = Counter(identifier.rsplit(":", 1)[0] for identifier in pairs)
    if sorted(cells.values()) != [32] * 4:
        raise ValueError("Expected the common 128 pairs in four cells")
    scores = {key: {**with_cue[key], "unspecified": new[key]["unspecified"]} for key in pairs}
    anchors = ablation["anchor_ids"]
    expected_anchors = sorted(pairs[::32])
    if anchors != expected_anchors:
        raise ValueError("Unexpected anchor items")
    anchor_differences = [
        abs(reference - rerun)
        for key in anchors for request in REQUESTS
        for reference, rerun in zip(with_cue[key][request], new[key][request])
    ]
    anchor_choice_agreement = sum(
        (mean(with_cue[key][request]) >= 0.5) == (mean(new[key][request]) >= 0.5)
        for key in anchors for request in REQUESTS
    )

    if args.data:
        rows, sources = select(args.data)
        if sources != archive["data"]:
            raise ValueError("CoCoA-MT files differ from the archive")
        by_id = {row["id"]: row for row in rows}
        for key, order in product(pairs, (True, False)):
            row = by_id[key]
            arms = {name: conversation(row, name, order)
                    for name in (*REQUESTS, "unspecified")}
            if len(set(arms.values())) != 3:
                raise ValueError(f"Briefs do not produce three distinct prompts: {key}")
            for request in REQUESTS:
                stripped = receiving_arm(request, False, True)[1]
                compressed = receiving_arm(request, True, False)[1]
                intact = receiving_arm(request, True, True)[1]
                if arms[stripped] != arms[compressed] or arms[intact] == arms[stripped]:
                    raise ValueError(f"Unexpected prompt collision: {key}")

    conditions = {}
    for incoming, retained, policy in product((True, False), (True, False), ("qwen", "uniform_formal")):
        key = f"intake_{int(incoming)}_handoff_{int(retained)}_{policy}"
        conditions[key] = summarize(pairs, incoming, retained, policy, scores)

    from_to = Counter()
    for key, request in product(pairs, REQUESTS):
        omitted = chosen(request, False, True, "qwen", scores[key]) == request
        restored = chosen(request, True, True, "qwen", scores[key]) == request
        from_to[request, omitted, restored] += 1
    examples = {}
    for key in ("es:topical_chat:98", "es:topical_chat:15"):
        if key in scores:
            examples[key] = {arm: mean(by_order) for arm, by_order in scores[key].items()}
    print(json.dumps({
        "pairs": len(pairs),
        "events": 2 * len(pairs),
        "new_neutral_prompt_scores": 2 * len(pairs),
        "anchor_prompt_scores": len(anchor_differences),
        "anchor_request_choice_agreement": anchor_choice_agreement,
        "anchor_max_absolute_probability_difference": max(anchor_differences),
        "conditions": conditions,
        "intake_or_handoff_repair": {
            request: {"corrected": from_to[request, False, True],
                      "new_error": from_to[request, True, False]} for request in REQUESTS
        },
        "examples_formal_choice_probability": examples,
    }, indent=2))


if __name__ == "__main__":
    main()
