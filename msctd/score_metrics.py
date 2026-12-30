"""Score corpus BLEU and optional local COMET on the frozen MSCTD translations."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from statistics import mean

from sacrebleu.metrics import BLEU

ROOT = Path(__file__).resolve().parent
ARMS = ("text", "relevant", "irrelevant")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gpu", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    items = {row["sample_id"]: row for row in json.loads((ROOT / "frozen_msctd.json").read_text())["items"]}
    translations = {}
    for line in (ROOT / "generations.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["sample_id"], row["condition"]
        if key in translations:
            raise ValueError(f"Duplicate translation: {key}")
        translations[key] = row["translation"].strip()
    if set(translations) != {(key, arm) for key in items for arm in ARMS}:
        raise ValueError("Incomplete visual experiment")
    corpus = [{"src": row["source"], "ref": row["reference"], "mt": translations[key, arm],
               "sample_id": key, "condition": arm}
              for arm in ARMS for key, row in items.items()]
    metrics = BLEU(tokenize="zh")
    result = {"bleu": {}}
    for arm in ARMS:
        selected = [row for row in corpus if row["condition"] == arm]
        result["bleu"][arm] = metrics.corpus_score(
            [row["mt"] for row in selected], [[row["ref"] for row in selected]]
        ).score
    result["bleu_signature"] = str(metrics.get_signature())
    if args.checkpoint:
        from comet import load_from_checkpoint

        model = load_from_checkpoint(str(args.checkpoint), reload_hparams=True, local_files_only=True)
        scores = model.predict(
            [{name: row[name] for name in ("src", "mt", "ref")} for row in corpus],
            batch_size=8, gpus=int(args.gpu == "mps"), accelerator=args.gpu, progress_bar=False,
        ).scores
        result["comet"] = {arm: mean(float(score) for row, score in zip(corpus, scores)
                                     if row["condition"] == arm) for arm in ARMS}
        result["comet_segments"] = [
            {"sample_id": row["sample_id"], "condition": row["condition"], "score": float(score)}
            for row, score in zip(corpus, scores)
        ]
        result["comet_checkpoint"] = "Unbabel/wmt22-comet-da"
        result["comet_version"] = importlib.metadata.version("unbabel-comet")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
