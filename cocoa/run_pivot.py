"""Translate fixed CoCoA-MT reference pairs through English and rescore both registers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

from run_audit import conversation, post, select, sha

ROOT = Path(__file__).resolve().parent
REGISTERS = ("formal", "informal")
PIVOT_INSTRUCTION = "Translate the following sentence into English accurately and naturally. Return only the translation."


def normalized_pivot(text):
    return " ".join(text.split())


def generate(server, source):
    prompt = (
        f"<|im_start|>system\n{PIVOT_INSTRUCTION}<|im_end|>\n"
        f"<|im_start|>user\n{source}<|im_end|>\n<|im_start|>assistant\n"
    )
    result = post(server, "/completion", {
        "prompt": prompt, "n_predict": 256, "seed": 417, "temperature": 0,
        "top_k": 1, "repeat_penalty": 1.0, "cache_prompt": True,
    })
    text = result["content"]
    if result.get("stopped_limit") or result.get("truncated") or not text.strip():
        raise ValueError("Empty, truncated or token-limited English pivot")
    return {"text": text, "prompt_sha256": sha(prompt.encode())}


def score(server, prompt, formal_first):
    result = post(server, "/completion", {
        "prompt": prompt, "n_predict": 1, "n_probs": 2, "post_sampling_probs": True,
        "grammar": 'root ::= "A" | "B"',
        "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
        "repeat_penalty": 1.0, "seed": 417, "logit_bias": [["A", 30.0], ["B", 30.0]],
        "cache_prompt": True,
    })
    entries = result["completion_probabilities"]
    if len(entries) != 1:
        raise ValueError("Expected one scored token")
    probabilities = {entry["token"]: entry["prob"] for entry in entries[0]["top_probs"]}
    if set(probabilities) != {"A", "B"} or sum(probabilities.values()) <= 0:
        raise ValueError(f"Expected both choices, received {probabilities}")
    return probabilities["A" if formal_first else "B"] / sum(probabilities.values())


def pivot_pair(server, row):
    return {"id": row["id"], "references": {key: row[key] for key in REGISTERS},
            "language": row["lang"], "source": row["source"],
            "english": {key: generate(server, row[key]) for key in REGISTERS}}


def downstream_pair(server, row, pivots):
    english = {key: normalized_pivot(pivots["english"][key]["text"]) for key in REGISTERS}
    cache = {}
    arms = {}
    for event, reverse in (REGISTERS, REGISTERS[::-1]):
        arms[event] = {}
        for arm, label in (("natural", "unspecified"), ("preserved", event), ("reversed", reverse)):
            orders = []
            for formal_first in (True, False):
                prompt = conversation({**row, "source": english[event]}, label, formal_first)
                if prompt not in cache:
                    cache[prompt] = {"probability": score(server, prompt, formal_first),
                                     "prompt_sha256": sha(prompt.encode())}
                orders.append(cache[prompt])
            arms[event][arm] = orders
    return {"id": row["id"], "score": arms, "unique_prompt_count": len(cache)}


def run_rows(path, rows, function, workers):
    existing = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                existing[row["id"]] = row
    remaining = [row for row in rows if row["id"] not in existing]
    with ThreadPoolExecutor(workers) as pool, path.open("a", encoding="utf-8") as handle:
        for index, result in enumerate(pool.map(function, remaining), len(existing) + 1):
            existing[result["id"]] = result
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 8 == 0:
                print(f"{path.name} {index}/{len(rows)}", flush=True)
    if set(existing) != {row["id"] for row in rows}:
        raise ValueError(f"{path.name} has unexpected IDs")
    return existing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8321")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("all", "generate", "score"), default="all")
    args = parser.parse_args()
    if not re.fullmatch(r"http://(127\.0\.0\.1|localhost):[0-9]+", args.server):
        parser.error("Expected a loopback server")
    header = json.loads((ROOT / "qwen3-confirmation.jsonl").read_text().splitlines()[0])["metadata"]
    selected, hashes = select(args.data)
    if header["data"] != hashes or len(header["items"]) != 128:
        raise ValueError("Archive hashes or original selection disagree")
    by_id = {row["id"]: row for row in selected}
    rows = [by_id[key] for key in header["items"]]
    args.output.mkdir(exist_ok=True)
    raw = args.output / "pivots.jsonl"
    if args.stage == "score":
        with raw.open(encoding="utf-8") as handle:
            pivots = {row["id"]: row for row in map(json.loads, handle)}
    else:
        pivots = run_rows(raw, rows, lambda row: pivot_pair(args.server, row), args.workers)
    if args.stage != "generate":
        run_rows(args.output / "scores.jsonl", rows,
                 lambda row: downstream_pair(args.server, row, pivots[row["id"]]), args.workers)


if __name__ == "__main__":
    main()
