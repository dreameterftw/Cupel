"""Create a fresh code.zip containing runnable source, reports, and scored traces."""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from config import CODE_DIR, REPO_ROOT


EXCLUDED_PARTS = {".env", ".venv", "venv", "env", "__pycache__", "cache", "checkpoints", "data", "dataset", ".git", "node_modules"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def package(output: Path | None = None) -> Path:
    output = Path(output or (REPO_ROOT / "code.zip"))
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".zip.tmp")
    if temp.exists():
        temp.unlink()
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
        for path in sorted(CODE_DIR.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(CODE_DIR)
            if any(part in EXCLUDED_PARTS for part in rel.parts) or path.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            if path.suffix.lower() == ".jsonl" or path.name in {"sample_predictions.csv", "sample_evaluation.md", "diagnostic_predictions.csv"}:
                continue
            archive.write(path, rel.as_posix())
    temp.replace(output)
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        for required in ("main.py", "requirements.txt", "README.md"):
            if required not in names:
                raise RuntimeError(f"Required file missing from code.zip: {required}")
        bad = [name for name in names if Path(name).name == ".env" or "dataset/" in name or "cache/" in name]
        if bad:
            raise RuntimeError(f"Excluded files unexpectedly packaged: {bad[:5]}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(package(args.output))


if __name__ == "__main__":
    main()
