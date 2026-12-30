"""Score explicit briefs on the first 32 hash-selected items per original cell."""
import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run_audit import DOMAINS, LANGUAGES, measure, select


def freeze_subset(items):
    cells = defaultdict(list)
    for item in items:
        cells[item["lang"], item["domain"]].append(item)
    return [item for lang in LANGUAGES for domain in DOMAINS
            for item in cells[lang, domain][:32]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8319")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not re.fullmatch(r"http://(127\.0\.0\.1|localhost):[0-9]+", args.server):
        parser.error("Expected a loopback server URL.")
    all_items, data = select(args.data)
    items = freeze_subset(all_items)
    meta = {"data": data, "model": json.loads(args.provenance.read_text()),
            "items": [item["id"] for item in items], "order": ["formal_first", "informal_first"],
            "protocol": "explicit-confirmation-v1"}

    def score(row):
        record = {k: row[k] for k in ("id", "family", "lang", "domain")}
        record["formal_probability_by_order"] = {
            brief: [measure(args.server, row, brief, order) for order in (True, False)]
            for brief in ("formal", "informal")}
        return record

    with args.output.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(args.workers) as pool:
        print(json.dumps({"metadata": meta}), file=stream, flush=True)
        for n, record in enumerate(pool.map(score, items), 1):
            print(json.dumps(record), file=stream, flush=True)
            if n % 16 == 0:
                print(f"{args.output.name}: {n}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
