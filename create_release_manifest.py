#!/usr/bin/env python3
"""Create deterministic file and SHA-256 inventories for this release."""

from __future__ import annotations

import csv
import hashlib
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FILE_MANIFEST = ROOT / "FILE_MANIFEST.csv"
SHA256SUMS = ROOT / "SHA256SUMS.txt"
EXCLUDED = {
    "FILE_MANIFEST.csv",
    "SHA256SUMS.txt",
    "verify_public_package.py",
}
VCS_METADATA_DIRECTORY_NAMES = frozenset({".git", ".hg", ".svn"})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def regular_files() -> list[Path]:
    """Enumerate release files without descending into VCS implementation data."""
    files: list[Path] = []
    for directory, dirnames, filenames in os.walk(ROOT, topdown=True):
        dirnames[:] = sorted(
            (
                name
                for name in dirnames
                if name.casefold() not in VCS_METADATA_DIRECTORY_NAMES
            ),
            key=str.casefold,
        )
        base = Path(directory)
        for name in filenames:
            if name.casefold() in VCS_METADATA_DIRECTORY_NAMES:
                continue
            path = base / name
            if path.relative_to(ROOT).as_posix() not in EXCLUDED:
                files.append(path)
    return sorted(
        files,
        key=lambda path: path.relative_to(ROOT).as_posix().casefold(),
    )


def role(path: str) -> str:
    if path in {".gitattributes", ".gitignore"}:
        return "repository metadata"
    suffix = Path(path).suffix.lower()
    if path.startswith("data/raw/"):
        return "raw-data link/provenance metadata"
    if suffix == ".py":
        return "code"
    if suffix in {".csv", ".json"}:
        return "secondary/derived data or manifest"
    if suffix == ".tex":
        return "typeset table source"
    if suffix in {".pdf", ".png", ".svg"}:
        return "generated publication artefact"
    if suffix in {".md", ".cff", ".txt"}:
        return "documentation or environment metadata"
    return "supporting file"


def main() -> int:
    files = regular_files()
    rows = []
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        rows.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "role": role(relative),
            }
        )

    with FILE_MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("path", "bytes", "sha256", "role"),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    SHA256SUMS.write_text(
        "".join(f"{row['sha256']}  {row['path']}\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    total_bytes = sum(int(row["bytes"]) for row in rows)
    print(
        f"Wrote {len(rows)} entries; indexed payload "
        f"{total_bytes / (1024 * 1024):.2f} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
