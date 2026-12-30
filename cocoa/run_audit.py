"""Score frozen-model A/B contrastive choices through a local llama.cpp server."""
import argparse
import hashlib
import json
import math
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

LANGUAGES = {"de": "German", "es": "Spanish"}
DOMAINS = ("call_center", "topical_chat")
N = 64
SALT = "simulation-distortion-formality-audit-v1"
FIELDS = {
    "formal": ("Formal", "K"),
    "informal": ("Informal", "K"),
    "unspecified": ("Unspecified", "K"),
    "placebo_k": ("Unspecified", "K"),
    "placebo_m": ("Unspecified", "M"),
}
SYSTEM = "You evaluate translation choices. Reply with exactly A or B."


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def sha(value):
    return hashlib.sha256(value).hexdigest()


def select(directory):
    items = []
    sources = {}
    for language in LANGUAGES:
        for domain in DOMAINS:
            name = f"formality-control.test.{domain}.en-{language}"
            paths = [directory / (name + suffix) for suffix in (".src", ".formal", ".informal")]
            for path in paths:
                sources[path.name] = {"sha256": sha(path.read_bytes())}
            rows = [path.read_text(encoding="utf-8").splitlines() for path in paths]
            if len({len(r) for r in rows}) != 1:
                raise ValueError(f"Unaligned files: {name}")
            eligible = {}
            for i, (source, formal, informal) in enumerate(zip(*rows), 1):
                source, formal, informal = source.strip(), formal.strip(), informal.strip()
                if not all((source, formal, informal)) or normalize(formal) == normalize(informal):
                    continue
                family = sha(normalize(source).encode())
                if family not in eligible:
                    eligible[family] = {
                        "id": f"{language}:{domain}:{i}",
                        "line": i, "lang": language, "domain": domain,
                        "family": family, "source": source, "formal": formal, "informal": informal,
                    }
            ordered = sorted(eligible.values(),
                             key=lambda row: sha(f"{SALT}:{row['family']}".encode()))
            if len(ordered) < N:
                raise ValueError(f"Insufficient distinct paired items: {name}")
            for path in paths:
                sources[path.name].update(lines=len(rows[0]), eligible_families=len(ordered))
            items.extend(ordered[:N])
    return items, sources


def conversation(row, arm, formal_first):
    brief, code = FIELDS[arm]
    first, second = ((row["formal"], row["informal"]) if formal_first else
                     (row["informal"], row["formal"]))
    text = (
        f"Choose the best {LANGUAGES[row['lang']]} translation of the English sentence.\n"
        "Follow the requested address form if specified. The record code is an arbitrary ID.\n"
        f"Requested address form: {brief}\nRecord code: {code}\n"
        f"English: {row['source']}\nA: {first}\nB: {second}\nReply with A or B."
    )
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def post(server, endpoint, payload):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("FORMALITY_AUDIT_LOCAL_KEY"):
        headers["Authorization"] = "Bearer " + key
    request = Request(server + endpoint, json.dumps(payload).encode(), headers)
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def measure(server, row, arm, formal_first):
    response = post(server, "/completion", {
        "prompt": conversation(row, arm, formal_first),
        "n_predict": 1, "n_probs": 2, "post_sampling_probs": True,
        "grammar": 'root ::= "A" | "B"',
        "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
        "repeat_penalty": 1.0, "seed": 417,
        "logit_bias": [["A", 30.0], ["B", 30.0]],
        "cache_prompt": False,
    })
    entries = response["completion_probabilities"]
    if len(entries) != 1:
        raise ValueError(f"Expected a single scored token, got {entries!r}")
    probabilities = {candidate["token"]: candidate["prob"]
                     for candidate in entries[0]["top_probs"]}
    total = math.fsum(probabilities.values())
    if set(probabilities) != {"A", "B"} or not total > 0.0:
        raise ValueError(f"Expected both scored choice tokens, got {probabilities!r}")
    return probabilities["A" if formal_first else "B"] / total


def score(server, row):
    record = {key: row[key] for key in ("id", "line", "lang", "domain", "family")}
    orders = {}
    for arm in ("formal", "informal", "unspecified", "placebo_m"):
        orders[arm] = [measure(server, row, arm, order) for order in (True, False)]
    orders["placebo_k"] = orders["unspecified"]
    record["formal_probability_by_order"] = orders
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True,
                        help="JSON giving the audited model and runtime, archived with results")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8319")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not re.fullmatch(r"http://(127\.0\.0\.1|localhost):[0-9]+", args.server):
        parser.error("Expected a loopback server URL.")
    items, sources = select(args.data)
    meta = {"data": sources, "selection_salt": SALT, "protocol": "formality-audit-v1",
            "model": json.loads(args.provenance.read_text()),
            "order": ["formal_first", "informal_first"],
            "items": [row["id"] for row in items]}
    with args.output.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(args.workers) as pool:
        print(json.dumps({"metadata": meta}), file=stream, flush=True)
        for i, record in enumerate(pool.map(lambda row: score(args.server, row), items), 1):
            print(json.dumps(record), file=stream, flush=True)
            if i % 32 == 0:
                print(f"{args.output.name}: {i}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
