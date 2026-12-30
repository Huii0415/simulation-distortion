"""Recompute the final workbook's ratings and frozen paired MSCTD metrics."""
from collections import Counter, defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from random import Random
from statistics import mean

from sacrebleu.metrics import BLEU

ROOT = Path(__file__).resolve().parent
ARMS = ("text", "relevant", "irrelevant")
COMPARISONS = (("relevant", "text"), ("irrelevant", "text"), ("relevant", "irrelevant"))
LABELS = ("propositional_fidelity", "feature_fidelity", "unsupported_addition")
SEED = 54891
DRAWS = 10000


def load():
    items = {row["sample_id"]: row for row in json.loads((ROOT / "frozen_msctd.json").read_text())["items"]}
    generations = {(row["sample_id"], row["condition"]): row["translation"]
                   for row in map(json.loads, (ROOT / "generations.jsonl").read_text().splitlines())}
    archived = json.loads((ROOT / "metrics_results.json").read_text())
    comet = {(row["sample_id"], row["condition"]): row["score"]
             for row in archived["comet_segments"]}
    expected = {(i, arm) for i in items for arm in ARMS}
    if set(generations) != expected or set(comet) != expected:
        raise ValueError("Frozen generations and COMET must cover all 192 item/condition pairs")
    rows = {}
    codes = set()
    with (ROOT / "final_human_ratings.csv").open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            key = int(record["sample_id"]), record["condition_after_unmasking"]
            if key not in expected or key in rows or record["blind_code"] in codes:
                raise ValueError(f"Invalid or duplicate rating: {key}")
            codes.add(record["blind_code"])
            if any(record[label] not in ("0", "1") for label in LABELS):
                raise ValueError(f"Nonbinary score: {key}")
            rows[key] = {"translation_zh": generations[key], "comet_wmt22_da": comet[key],
                         **{label: int(record[label]) for label in LABELS}}
    if set(rows) != expected:
        raise ValueError("Workbook is missing one or more item/condition pairs")
    return items, rows, archived


def bootstrap(items, rows, reports):
    bleu = BLEU(tokenize='zh')
    ordered = list(items)
    dialogues = defaultdict(list)
    for index, i in enumerate(ordered):
        dialogues[items[i]['dialogue_id']].append(index)
    refs = [[items[i]['reference'] for i in ordered]]
    scores = {}
    cluster_stats = {}
    for arm in ARMS:
        selected = [rows[i, arm] for i in ordered]
        hypotheses = [row['translation_zh'].strip() for row in selected]
        stats = bleu._extract_corpus_statistics(hypotheses, refs)
        scores[arm] = {
            'bleu': bleu.corpus_score(hypotheses, refs).score,
            'comet': mean(row['comet_wmt22_da'] for row in selected),
            'vsf': sum(row['feature_fidelity'] for row in selected) / len(ordered),
            'vsf_correct': sum(row['feature_fidelity'] for row in selected),
        }
        for metric in ('bleu', 'comet'):
            if not isclose(scores[arm][metric], reports[metric][arm], abs_tol=1e-12):
                raise ValueError(f'Reproduced {metric} differs for {arm}')
        cluster_stats[arm] = [
            (tuple(map(sum, zip(*(stats[index] for index in indices)))),
             sum(selected[index]['comet_wmt22_da'] for index in indices),
             sum(selected[index]['feature_fidelity'] for index in indices))
            for indices in dialogues.values()
        ]

    samples = {test: {metric: [] for metric in ('bleu', 'comet', 'vsf')} for test in COMPARISONS}
    ns = [len(indices) for indices in dialogues.values()]
    rng = Random(SEED)
    for _ in range(DRAWS):
        sampled = Counter(rng.choices(range(len(ns)), k=len(ns)))
        n = sum(ns[i] * count for i, count in sampled.items())
        by_arm = {}
        for arm in ARMS:
            clusters = cluster_stats[arm]
            totals = [0] * len(clusters[0][0])
            comet_sum, correct = 0.0, 0
            for index, count in sampled.items():
                stat, c, v = clusters[index]
                for j, value in enumerate(stat):
                    totals[j] += count * value
                comet_sum += count * c
                correct += count * v
            by_arm[arm] = {'bleu': bleu._compute_score_from_stats(totals).score,
                            'comet': comet_sum / n, 'vsf': correct / n}
        for comparison, outcomes in samples.items():
            a, b = comparison
            for metric, values in outcomes.items():
                values.append(by_arm[a][metric] - by_arm[b][metric])

    contrasts = {}
    for (a, b), outcomes in samples.items():
        entry = {}
        for metric, values in outcomes.items():
            values.sort()
            entry[metric] = {
                'difference': scores[a][metric] - scores[b][metric],
                'ci95': [values[int(.025 * DRAWS)], values[int(.975 * DRAWS) - 1]],
            }
        switches = Counter((rows[i, b]['feature_fidelity'], rows[i, a]['feature_fidelity']) for i in ordered)
        contrasts[f'{a}_minus_{b}'] = {**entry, 'repair': switches[0, 1], 'regression': switches[1, 0]}

    return scores, contrasts, len(dialogues)


def main():
    items, rows, reports = load()
    scores, contrasts, dialogues = bootstrap(items, rows, reports)
    subsets = {}
    for subset in ("all", "affect", "pragmatic", "control", "visual"):
        selected = [i for i, item in items.items()
                    if subset in ("all", item["subset"]) or (subset == "visual" and item["subset"] != "control")]
        subsets[subset] = {"items": len(selected), "arm": {
            arm: {label: sum(rows[i, arm][label] for i in selected) for label in LABELS} for arm in ARMS
        }}
    print(json.dumps({
        "translations": len(rows), "items": len(items), "dialogues": dialogues,
        "seed": SEED, "bootstrap_draws": DRAWS, "bleu_signature": reports["bleu_signature"],
        "scores": scores, "contrasts": contrasts, "subsets": subsets,
    }, indent=2))


if __name__ == "__main__":
    main()
