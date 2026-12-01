"""Stage the static Pages artifact or audit the public repository allowlist."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

PAGES = (
    "index.html", "technical.html", "demo/index.html", "assets/site.css", "assets/mark.svg",
    "assets/case.mjs", "assets/ui.mjs", "assets/demo.mjs", "assets/decision.mjs", "assets/plot.mjs",
    "assets/data/examples.json", "assets/data/manifest.json", "assets/data/results.json",
)
PUBLIC_DOCS = (
    "docs/data_contract.md", "docs/data_dictionary.md", "docs/final_evaluation_protocol.md",
    "docs/phase2_evaluation_protocol.md", "docs/model_development.md", "docs/probabilistic_forecasting.md",
    "docs/decision_engine_feasibility.md", "docs/research_results.md", "docs/reproduce.md",
    "docs/phase5_executable_manifest.json", "docs/phase5_executable_lock.sha256",
    "docs/phase5c_official_keys_manifest.json", "docs/phase5c_official_keys_lock.sha256",
)
EXPLICIT = (
    ".gitattributes", ".gitignore", ".github/workflows/pages.yml", "LICENSE", "NOTICE.md", "README.md",
    "scripts/export_phase6.py", "scripts/phase7_release.py", "scripts/audit_phase5_missing_days.py",
    "scripts/freeze_phase5_proposal.py", "docs/assets/previews/case-study.png",
    "docs/assets/previews/optimizer.png", *PUBLIC_DOCS, *(f"docs/{name}" for name in PAGES),
)
PATTERNS = (
    rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----",
    rb"(?:ghp_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{35,}|hf_[a-zA-Z0-9]{28,}|AKIA[A-Z0-9]{16})",
    rb"[A-Za-z]:[\\/]+Users[\\/]+",
    rb"[A-Z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Z0-9.-]+\.[A-Z]{2,}",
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


def repository_files():
    freeze = read_json(Path("docs/phase5_executable_manifest.json"))
    for name, expected in freeze["files"].items():
        if sha(Path(name)) != expected:
            raise ValueError(f"Original executable does not match its freeze: {name}")
    names = set(EXPLICIT) | set(freeze["files"])
    names |= {path.as_posix() for path in Path("src/demand_inventory/phase5c").glob("*.py")}
    names |= {path.as_posix() for path in Path("tests").glob("test_*.py")}
    names |= {"tests/phase6_browser.py", "tests/phase6_decision.test.mjs"}
    for name in sorted(names):
        path = Path(name)
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 2_000_000:
            raise ValueError(f"Missing or oversized candidate: {name}")
        content = path.read_bytes()
        if path.suffix != ".png" and any(re.search(pattern, content, re.I) for pattern in PATTERNS):
            # The scanner necessarily includes samples of excluded patterns itself.
            if name != "scripts/phase7_release.py":
                raise ValueError(f"Potential private string in {name}")
        yield name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument("--pages", type=Path)
    targets.add_argument("--audit", type=Path)
    args = parser.parse_args()
    validate_data()
    if args.pages:
        args.pages.mkdir(parents=True)
        for name in PAGES:
            path = args.pages / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path("docs") / name, path)
        (args.pages / ".nojekyll").touch(exist_ok=False)
        print(f"Staged {len(PAGES) + 1} Pages files")
        return
    names = list(repository_files())
    args.audit.mkdir(parents=True)
    records = {name: {"sha256": sha(Path(name)), "bytes": Path(name).stat().st_size} for name in names}
    (args.audit / "files.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    (args.audit / "git-paths.txt").write_bytes(("\n".join(names) + "\n").encode("utf-8"))
    print(f"Audited {len(names)} repository files ({sum(x['bytes'] for x in records.values()):,} bytes)")


if __name__ == "__main__":
    main()
