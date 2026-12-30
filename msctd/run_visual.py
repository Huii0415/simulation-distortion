"""Run original English-Chinese translations in three frozen MSCTD conditions."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ORDER = ("text", "relevant", "irrelevant")
INSTRUCTION = (
    "Translate the current utterance into Chinese, preserving its meaning, interpersonal tone, "
    "affect and pragmatic stance. Use dialogue history and visual context when they are relevant. "
    "Do not introduce information unsupported by the source. Return only the Chinese translation."
)


def post(server, payload):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("MSCTD_LOCAL_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    request = Request(f"{server}/v1/chat/completions", data=json.dumps(payload).encode(), headers=headers)
    with urlopen(request, timeout=240) as response:
        return json.load(response)


def translate(server, archive, item, arm):
    history = "\n".join(item["history"]) if item["history"] else "(none)"
    task = f"Dialogue history (earliest first):\n{history}\n\nCurrent utterance:\n{item['source']}"
    content = []
    if arm != "text":
        image = arm == "relevant"
        path = item["image" if image else "irrelevant_image"]
        data = archive.read(path)
        if sha256(data).hexdigest() != item["image_sha256" if image else "irrelevant_sha256"]:
            raise ValueError(f"Image hash mismatch: {path}")
        uri = f"data:image/jpeg;base64,{base64.b64encode(data).decode('ascii')}"
        content.append({"type": "image_url", "image_url": {"url": uri}})
    content.append({"type": "text", "text": task})
    messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": content}]
    result = post(server, {
        "messages": messages, "temperature": 0.0, "top_k": 1, "seed": 417, "max_tokens": 160,
        "cache_prompt": True, "repeat_penalty": 1.0,
    })
    choice = result["choices"][0]
    translation = choice["message"]["content"]
    if choice["finish_reason"] == "length" or not translation.strip():
        raise ValueError(f"Empty or truncated output for {item['sample_id']} / {arm}")
    return {"sample_id": item["sample_id"], "condition": arm, "translation": translation,
            "finish_reason": choice["finish_reason"], "usage": result["usage"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--server", default="http://127.0.0.1:8324")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "generations.jsonl")
    args = parser.parse_args()
    if not re.fullmatch(r"http://(127\.0\.0\.1|localhost):[0-9]+", args.server):
        parser.error("Expected a loopback server")
    items = json.loads((ROOT / "frozen_msctd.json").read_text())["items"]
    prior = (args.output.read_text().splitlines() if args.output.exists() else [])
    completed = {(row["sample_id"], row["condition"]) for row in map(json.loads, prior)}
    pending = [(item, arm) for arm in ORDER for item in items
               if (item["sample_id"], arm) not in completed]
    # Consecutive control requests share one actual image prefix.
    pending.sort(key=lambda job: (ORDER.index(job[1]),
                                  job[0]["irrelevant_image"] if job[1] == "irrelevant" else "",
                                  job[0]["sample_id"]))
    with (ZipFile(args.archive) as source,
          args.output.open("a", encoding="utf-8") as output,
          ThreadPoolExecutor(max_workers=args.workers) as pool):
        def run(job):
            item, arm = job
            return translate(args.server, source, item, arm)

        for index, row in enumerate(pool.map(run, pending), len(completed) + 1):
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            if index % 12 == 0:
                print(f"Translated {index}/{len(items) * len(ORDER)} conditions", flush=True)


if __name__ == "__main__":
    main()
