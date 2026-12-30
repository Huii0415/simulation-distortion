"""Fetch the pinned CoCoA-MT inputs and check them against the audit manifest."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

COMMIT = "441e23a7c41beeac6329ffdb27d47024eb71b829"
BASE = f"https://raw.githubusercontent.com/amazon-science/contrastive-controlled-mt/{COMMIT}/CoCoA-MT/test"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    scores = Path(__file__).with_name("qwen05-scores.jsonl")
    with scores.open() as stream:
        data = json.loads(next(stream))["metadata"]["data"]
    args.destination.mkdir(parents=True, exist_ok=True)
    for name, fields in sorted(data.items()):
        location = args.destination / name
        if location.exists():
            content = location.read_bytes()
        else:
            github_name = name.removesuffix(".src")
            lang = github_name.split(".")[3]
            with urlopen(f"{BASE}/{lang}/{github_name}", timeout=30) as response:
                content = response.read()
        if hashlib.sha256(content).hexdigest() != fields["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {name}. Check the contents or use a new directory.")
        if not location.exists():
            location.write_bytes(content)
        print(name, "verified")


if __name__ == "__main__":
    main()
