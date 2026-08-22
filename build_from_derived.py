#!/usr/bin/env python3
"""Rebuild and verify figures and tables without bundled raw data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PAPER = ROOT / "results" / "publication"
FIGURE_SCRIPTS = PAPER / "figures" / "scripts"
TABLE_SCRIPT = PAPER / "tables" / "scripts" / "build_tables_v2.py"
SI_SCRIPTS = PAPER / "supplementary" / "scripts"
SI_S6_METADATA_NORMALIZER = SI_SCRIPTS / "normalize_frozen_si_s6_metadata.py"
SI_FIGURES = PAPER / "supplementary" / "figures"
SI_SOURCE = PAPER / "supplementary" / "source_data"
sys.path.insert(0, str(FIGURE_SCRIPTS))

from public_provenance import resolve_public_provenance_path  # noqa: E402

BYTECODE_CLEANUP_SKIP_DIRECTORIES = frozenset(
    {".git", ".hg", ".svn", ".venv", "venv", "env", ".tox", ".nox"}
)
EXPECTED_FROZEN_S6_RAW_INPUT = (
    "data/external/aries_nrel_mc250/characterization_200.csv"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(arguments: list[str], *, cwd: Path = ROOT) -> None:
    display = " ".join(arguments)
    print(f"\n$ {display}", flush=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(arguments, cwd=cwd, env=env, check=True)


def validate_si_bundles() -> None:
    """Hash-check the six supplied SI figure outputs and their Source Data."""
    for number in range(1, 7):
        stem = f"Supplementary_Figure_S{number}"
        manifest_path = SI_FIGURES / "manifests" / f"{stem}_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for path_key, digest_key in (
            ("generator", "generator_sha256"),
            ("shared_helper", "shared_helper_sha256"),
            ("provenance_helper", "provenance_helper_sha256"),
        ):
            dependency = ROOT / manifest[path_key]
            if (
                not dependency.is_file()
                or sha256_file(dependency) != manifest[digest_key]
            ):
                raise AssertionError(
                    f"{stem}: {path_key} hash mismatch: {manifest[path_key]}"
                )
        if number == 6:
            normalization = manifest.get("metadata_normalization", {})
            normalizer_path = ROOT / normalization.get("script", "")
            if (
                normalization.get("scope")
                != "metadata-only; plotted content and PNG IDAT bytes unchanged"
                or not normalizer_path.is_file()
                or normalization.get("script_sha256")
                != sha256_file(normalizer_path)
            ):
                raise AssertionError(f"{stem}: frozen-metadata normalization contract mismatch")
        for entry in manifest.get("inputs", []):
            input_path = resolve_public_provenance_path(entry["path"], ROOT)
            if not input_path.is_file():
                if number == 6 and entry["path"] == EXPECTED_FROZEN_S6_RAW_INPUT:
                    continue
                raise AssertionError(f"{stem}: missing declared input: {entry['path']}")
            if sha256_file(input_path) != entry["sha256"]:
                raise AssertionError(f"{stem}: input hash mismatch: {entry['path']}")
            if int(entry.get("bytes", input_path.stat().st_size)) != input_path.stat().st_size:
                raise AssertionError(f"{stem}: input size mismatch: {entry['path']}")
        source_path = ROOT / manifest["source_data"]
        if not source_path.is_file() or sha256_file(source_path) != manifest["source_data_sha256"]:
            raise AssertionError(f"{stem}: Source Data hash mismatch")
        expected_source = SI_SOURCE / f"{stem}_source_data.csv"
        if source_path.resolve() != expected_source.resolve():
            raise AssertionError(f"{stem}: unexpected Source Data path")
        for output in manifest["outputs"]:
            path = ROOT / output["path"]
            if not path.is_file() or sha256_file(path) != output["sha256"]:
                raise AssertionError(f"{stem}: output hash mismatch: {output['path']}")
            if int(output.get("bytes", path.stat().st_size)) != path.stat().st_size:
                raise AssertionError(f"{stem}: output size mismatch: {output['path']}")
    print("Supplementary Figure S1--S6 output/Source Data hashes: PASS")


def remove_bytecode() -> None:
    cache_directories: list[Path] = []
    for directory, dirnames, filenames in os.walk(ROOT, topdown=True):
        dirnames[:] = sorted(
            (
                name
                for name in dirnames
                if name.casefold() not in BYTECODE_CLEANUP_SKIP_DIRECTORIES
            ),
            key=str.casefold,
        )
        base = Path(directory)
        if base.name.casefold() == "__pycache__":
            cache_directories.append(base)
        for name in filenames:
            if name.casefold().endswith((".pyc", ".pyo")):
                (base / name).unlink()
    for directory in sorted(
        cache_directories,
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        directory.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate frozen inputs and outputs without regenerating artefacts",
    )
    args = parser.parse_args()

    python = sys.executable
    if args.check_only:
        run([python, str(TABLE_SCRIPT), "--verify-only"])
        run([python, str(FIGURE_SCRIPTS / "build_all_figures.py"), "--check-only"])
    else:
        run([python, str(TABLE_SCRIPT)])
        run([python, str(FIGURE_SCRIPTS / "build_all_figures.py")])
        run([python, str(FIGURE_SCRIPTS / "verify_figures.py")])
        run([python, str(SI_SCRIPTS / "build_si_tables.py")])
        run([python, str(SI_SCRIPTS / "make_si_figures.py"), "--shared-only"])
        run([python, str(SI_SCRIPTS / "make_si_figure_s3_refined.py")])
        run([python, str(SI_SCRIPTS / "make_si_figure_s4_refined.py")])
        run([python, str(SI_S6_METADATA_NORMALIZER)])

    validate_si_bundles()

    if not args.check_only:
        remove_bytecode()
        run([python, str(ROOT / "create_release_manifest.py")])
    run([python, str(ROOT / "verify_public_package.py")])
    print("\nDerived-data release build: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
