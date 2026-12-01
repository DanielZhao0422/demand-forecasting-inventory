"""Build the static Pages artifact from the versioned public presentation."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

PAGES = (
    "index.html", "technical.html", "demo/index.html", "assets/site.css", "assets/mark.svg",
    "assets/case.mjs", "assets/ui.mjs", "assets/demo.mjs", "assets/decision.mjs", "assets/plot.mjs",
    "assets/data/examples.json", "assets/data/manifest.json", "assets/data/results.json",
)
def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_data():
    folder = Path("docs/assets/data")
    manifest = read_json(folder / "manifest.json")
    if set(manifest["exports"]) != {"results.json", "examples.json"}:
        raise ValueError("Unexpected Pages data export")
    for name, item in manifest["exports"].items():
        path = folder / name
        if item["bytes"] != path.stat().st_size or item["sha256"] != sha(path):
            raise ValueError(f"Public export does not match its manifest: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    validate_data()
    args.destination.mkdir(parents=True)
    for name in PAGES:
        path = args.destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("docs") / name, path)
    (args.destination / ".nojekyll").touch(exist_ok=False)
    print(f"Staged {len(PAGES) + 1} Pages files")


if __name__ == "__main__":
    main()
