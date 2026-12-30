"""Exploratory single-order comparison using archived pivot scores only."""
import json
from pathlib import Path
from random import Random
from statistics import mean
from collections import defaultdict
from run_audit import normalize

ROOT = Path(__file__).resolve().parent
DRAWS, SEED = 10000, 94933


def read(name):
    path = ROOT / "pivot" / name
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]


def total(rows):
    return tuple(map(sum, zip(*rows, strict=True)))


def policy(records, origin):
    # Probabilities refer to the formal candidate, presented first then second.
    x, y = (r["probability"] for r in records)

    def correct(prob):
        return int((prob >= 0.5) == (origin == "formal"))

    return (correct(mean((x, y))), mean((correct(x), correct(y))),
            int(x < 0.5) + int(y >= 0.5), int(correct(x) != correct(y)))


def effects(vectors):
    n, a, c, b, d, *_ = total(vectors)
    return [100 * x / n for x in (a - c, b - d, (a - c) - (b - d))]


def main():
    groups = defaultdict(lambda: defaultdict(list))
    for p, s in zip(read("pivots.jsonl"), read("scores.jsonl"), strict=True):
        assert p["id"] == s["id"]
        domain = p["id"].split(":")[1]
        for origin in ("formal", "informal"):
            arms = s["score"][origin]
            a, b, pos, change = policy(arms["preserved"], origin)
            c, d, _, _ = policy(arms["natural"], origin)
            groups[domain][normalize(p["source"])].append((1, a, c, b, d, pos, change))
    units = [[total(v) for v in g.values()] for g in groups.values()]
    assert sorted(map(len, units)) == [34, 36]
    flat = [v for g in units for v in g]
    n, a, c, b, d, pos, changes = total(flat)
    report = dict(decisions=n, presentations=n * 2, correct_label_B_choices=pos,
                  correct_label_decisions_changed=changes,
                  averaged_correct=dict(correct_label=a, no_label=c),
                  single_expected_correct=dict(correct_label=b, no_label=d),
                  bootstrap_draws=DRAWS, seed=SEED)
    rng = Random(SEED)
    draws = [effects([v for g in units for v in rng.choices(g, k=len(g))])
             for _ in range(DRAWS)]
    for name, point, sample in zip(("average_gain_pp", "single_gain_pp", "gap_pp"),
                                   effects(flat), zip(*draws), strict=True):
        y = sorted(sample)
        report[name] = dict(estimate=point, ci95=[y[249], y[9750]])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
