"""Score neutral-address prompts and replay fixed anchor items with Qwen2.5-3B."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from run_audit import measure, select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("qwen3-confirmation.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8321")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not re.fullmatch(r"http://(127\.0\.0\.1|localhost):[0-9]+", args.server):
        parser.error("Expected a loopback server URL.")

    with args.archive.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))["metadata"]
    rows, sources = select(args.data)
    if header["data"] != sources:
        raise ValueError("CoCoA-MT hashes disagree with the archived scores")
    by_id = {row["id"]: row for row in rows}
    items = header["items"]
    # The first pair in each language-domain cell anchors comparability to the prior run.
    anchors = {items[i] for i in range(0, len(items), 32)}
    metadata = {
        "protocol": "mechanism-ablation-v1",
        "model": header["model"],
        "data": sources,
        "items": items,
        "anchor_ids": sorted(anchors),
        "order": ["formal_first", "informal_first"],
    }

    def score(row):
        arms = ["unspecified"]
        if row["id"] in anchors:
            arms.extend(("formal", "informal"))
        return {
            "id": row["id"],
            "formal_probability_by_order": {
                arm: [measure(args.server, row, arm, first) for first in (True, False)]
                for arm in arms
            },
        }

    with args.output.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(args.workers) as pool:
        print(json.dumps({"metadata": metadata}), file=stream, flush=True)
        for index, record in enumerate(pool.map(score, (by_id[key] for key in items)), 1):
            print(json.dumps(record), file=stream, flush=True)
            if index % 16 == 0:
                print(f"Scored {index}/{len(items)} pairs", flush=True)


if __name__ == "__main__":
    main()
