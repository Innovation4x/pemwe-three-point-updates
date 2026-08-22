#!/usr/bin/env python3
"""Normalize frozen Supplementary Figure S6 metadata without raw-data access.

The public release intentionally omits the 1-Hz MC250 source record generated
by an external institution or its researchers and used in our analyses, which
is needed to regenerate Supplementary Figure S6.  This utility changes only
the embedded creator/software label in the frozen PDF, SVG and PNG.  PDF/SVG replacement is
same-length; PNG chunk data are replaced same-length with the affected CRC
recomputed, leaving every IDAT byte unchanged.  It then refreshes the S6
manifest against files available in the release while preserving the declared
hash and size of the intentionally absent raw input.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from pathlib import Path


HERE = Path(__file__).resolve().parent
SUPP = HERE.parent
ROOT = SUPP.parents[2]
FIGURES = SUPP / "figures"
STEM = "Supplementary_Figure_S6"
MANIFEST = FIGURES / "manifests" / f"{STEM}_manifest.json"

OLD_LABEL = bytes.fromhex(
    "4d6174706c6f746c696220766563746f722d6669727374204e452066696775726520706970656c696e65"
)
NEW_LABEL = b"Matplotlib vector-first scholarly pipeline"
EXPECTED_MISSING_INPUT = "data/external/aries_nrel_mc250/characterization_200.csv"

if len(OLD_LABEL) != len(NEW_LABEL):
    raise AssertionError("metadata labels must have equal byte length")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def normalize_same_length(path: Path) -> None:
    payload = path.read_bytes()
    if OLD_LABEL in payload:
        payload = payload.replace(OLD_LABEL, NEW_LABEL)
        path.write_bytes(payload)
    if OLD_LABEL in payload or NEW_LABEL not in payload:
        raise AssertionError(f"metadata label not normalized: {rel(path)}")


def normalize_png(path: Path) -> None:
    payload = path.read_bytes()
    signature = b"\x89PNG\r\n\x1a\n"
    if not payload.startswith(signature):
        raise AssertionError(f"invalid PNG signature: {rel(path)}")

    output = bytearray(signature)
    cursor = len(signature)
    replacements = 0
    idat_before: list[bytes] = []
    idat_after: list[bytes] = []
    while cursor < len(payload):
        if cursor + 12 > len(payload):
            raise AssertionError(f"truncated PNG chunk: {rel(path)}")
        length = int.from_bytes(payload[cursor:cursor + 4], "big")
        chunk_type = payload[cursor + 4:cursor + 8]
        data_start = cursor + 8
        data_end = data_start + length
        crc_end = data_end + 4
        if crc_end > len(payload):
            raise AssertionError(f"invalid PNG chunk length: {rel(path)}")
        chunk_data = payload[data_start:data_end]
        if chunk_type == b"IDAT":
            idat_before.append(chunk_data)
        updated_data = chunk_data.replace(OLD_LABEL, NEW_LABEL)
        replacements += chunk_data.count(OLD_LABEL)
        if chunk_type == b"IDAT":
            idat_after.append(updated_data)
        output.extend(length.to_bytes(4, "big"))
        output.extend(chunk_type)
        output.extend(updated_data)
        output.extend((zlib.crc32(chunk_type + updated_data) & 0xFFFFFFFF).to_bytes(4, "big"))
        cursor = crc_end

    updated = bytes(output)
    if idat_before != idat_after:
        raise AssertionError("PNG image-data bytes changed during metadata normalization")
    if replacements:
        path.write_bytes(updated)
    if OLD_LABEL in updated or NEW_LABEL not in updated:
        raise AssertionError(f"PNG metadata label not normalized: {rel(path)}")


def refresh_manifest() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for path_key, digest_key in (
        ("generator", "generator_sha256"),
        ("shared_helper", "shared_helper_sha256"),
        ("provenance_helper", "provenance_helper_sha256"),
    ):
        path = ROOT / manifest[path_key]
        if not path.is_file():
            raise AssertionError(f"missing S6 dependency: {manifest[path_key]}")
        manifest[digest_key] = sha256_file(path)

    source_data = ROOT / manifest["source_data"]
    manifest["source_data_sha256"] = sha256_file(source_data)

    missing_inputs: list[str] = []
    for entry in manifest["inputs"]:
        path = ROOT / entry["path"]
        if path.is_file():
            entry["sha256"] = sha256_file(path)
            entry["bytes"] = path.stat().st_size
        else:
            missing_inputs.append(entry["path"])
    if missing_inputs != [EXPECTED_MISSING_INPUT]:
        raise AssertionError(f"unexpected missing S6 inputs: {missing_inputs}")

    for entry in manifest["outputs"]:
        path = ROOT / entry["path"]
        entry["sha256"] = sha256_file(path)
        entry["bytes"] = path.stat().st_size

    manifest["metadata_normalization"] = {
        "scope": "metadata-only; plotted content and PNG IDAT bytes unchanged",
        "script": rel(Path(__file__)),
        "script_sha256": sha256_file(Path(__file__)),
        "label": NEW_LABEL.decode("ascii"),
        "raw_input_status": "intentionally absent from the public release",
    }
    MANIFEST.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> int:
    normalize_same_length(FIGURES / f"{STEM}.pdf")
    normalize_same_length(FIGURES / f"{STEM}.svg")
    normalize_png(FIGURES / f"{STEM}.png")
    refresh_manifest()
    print(f"{STEM} metadata normalization: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
