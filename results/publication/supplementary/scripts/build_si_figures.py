"""Dispatch the canonical Supplementary Figure set without cross-figure writes.

The common ``make_si_figures.py`` entry point delegates here.  Its internal
shared-only mode owns S1, S2 and S5; S3, S4 and S6 have dedicated final
generators.  Every step is checked against the complete non-owned bundle so a
generator cannot silently replace another figure, Source Data file or
manifest.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
SUPP = HERE.parent
PUBLICATION_DIR = SUPP.parent
ROOT = SUPP.parents[2]

CANONICAL_GENERATORS = {
    1: HERE / "make_si_figures.py",
    2: HERE / "make_si_figures.py",
    3: HERE / "make_si_figure_s3_refined.py",
    4: HERE / "make_si_figure_s4_refined.py",
    5: HERE / "make_si_figures.py",
    6: HERE / "make_si_figure_s6_original.py",
}

BUILD_STEPS = (
    ("shared S1/S2/S5", HERE / "make_si_figures.py", frozenset({1, 2, 5})),
    ("dedicated S3", HERE / "make_si_figure_s3_refined.py", frozenset({3})),
    ("dedicated S4", HERE / "make_si_figure_s4_refined.py", frozenset({4})),
    ("dedicated S6", HERE / "make_si_figure_s6_original.py", frozenset({6})),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def bundle_paths(number: int) -> tuple[Path, ...]:
    stem = f"Supplementary_Figure_S{number}"
    return (
        SUPP / "figures" / f"{stem}.pdf",
        SUPP / "figures" / f"{stem}.svg",
        SUPP / "figures" / f"{stem}.png",
        SUPP / "figures" / "manifests" / f"{stem}_manifest.json",
        SUPP / "source_data" / f"{stem}_source_data.csv",
    )


def snapshot(numbers: set[int] | frozenset[int]) -> dict[str, str | None]:
    return {
        rel(path): sha256_file(path) if path.is_file() else None
        for number in sorted(numbers)
        for path in bundle_paths(number)
    }


def validate_bundle(number: int) -> None:
    stem = f"Supplementary_Figure_S{number}"
    manifest_path = (
        SUPP / "figures" / "manifests" / f"{stem}_manifest.json"
    )
    if not manifest_path.is_file():
        raise AssertionError(f"missing canonical manifest: {rel(manifest_path)}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_generator = CANONICAL_GENERATORS[number]
    if manifest.get("figure") != stem:
        raise AssertionError(f"figure identity drift in {rel(manifest_path)}")
    if manifest.get("generator") != rel(expected_generator):
        raise AssertionError(
            f"{stem} generator drift: {manifest.get('generator')!r}"
        )
    if manifest.get("generator_sha256") != sha256_file(expected_generator):
        raise AssertionError(f"{stem} generator hash drift")

    source_path = ROOT / manifest["source_data"]
    if (
        not source_path.is_file()
        or manifest.get("source_data_sha256") != sha256_file(source_path)
    ):
        raise AssertionError(f"{stem} Source Data hash drift")

    expected_outputs = {
        rel(SUPP / "figures" / f"{stem}.{suffix}")
        for suffix in ("pdf", "svg", "png")
    }
    observed_outputs = {entry["path"] for entry in manifest["outputs"]}
    if observed_outputs != expected_outputs:
        raise AssertionError(
            f"{stem} output roster drift: {sorted(observed_outputs)}"
        )
    for entry in manifest["outputs"]:
        path = ROOT / entry["path"]
        if not path.is_file() or entry["sha256"] != sha256_file(path):
            raise AssertionError(f"{stem} output hash drift: {entry['path']}")
        if "bytes" in entry and int(entry["bytes"]) != path.stat().st_size:
            raise AssertionError(f"{stem} output size drift: {entry['path']}")


def main() -> int:
    all_figures = frozenset(CANONICAL_GENERATORS)
    for label, script, owned in BUILD_STEPS:
        non_owned = all_figures - owned
        before = snapshot(non_owned)
        print(f"Running {label}: {rel(script)}")
        arguments = ["--shared-only"] if script.name == "make_si_figures.py" else []
        subprocess.run(
            [sys.executable, str(script), *arguments],
            cwd=PUBLICATION_DIR,
            check=True,
        )
        after = snapshot(non_owned)
        changed = [path for path in before if before[path] != after[path]]
        if changed:
            raise AssertionError(
                f"{label} modified non-owned figure assets: {changed}"
            )
        for number in sorted(owned):
            validate_bundle(number)

    for number in sorted(all_figures):
        validate_bundle(number)
    print("Canonical SI Figure build complete: S1--S6")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
