#!/usr/bin/env python3
"""Verify the public code-and-derived-data release package.

The verifier is intentionally read-only: it writes no report and changes no
package file.  It checks the release layout, raw-data link contract, Source
Data rosters, archive hygiene, high-confidence secret patterns, and the two
release manifests against the bytes currently on disk.

``FILE_MANIFEST.csv``, ``SHA256SUMS.txt`` and this verifier are deliberately
excluded from manifest coverage.  The two manifest files cannot hash one
another without a cycle, and the verifier is expected to be the final file
installed after manifest creation.  Every other regular file, including
``create_release_manifest.py``, must occur exactly once in both manifests.
Repository implementation metadata (``.git``, ``.hg`` and ``.svn``) is not
part of the release payload and is pruned before traversal.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Iterable


ROOT = Path(__file__).resolve().parent
MAX_FILE_BYTES = 25 * 1024 * 1024

FILE_MANIFEST = ROOT / "FILE_MANIFEST.csv"
SHA256SUMS = ROOT / "SHA256SUMS.txt"
RAW_LINKS = ROOT / "data" / "raw" / "RAW_DATA_LINKS.csv"
RAW_PROVENANCE = ROOT / "data" / "raw" / "RAW_DATA_PROVENANCE.csv"

MANIFEST_EXCLUSIONS = frozenset(
    {
        "FILE_MANIFEST.csv",
        "SHA256SUMS.txt",
        "verify_public_package.py",
    }
)
CONTENT_SCAN_EXCLUSIONS = MANIFEST_EXCLUSIONS
VCS_METADATA_DIRECTORY_NAMES = frozenset({".git", ".hg", ".svn"})

REQUIRED_DIRECTORIES = (
    "analysis/gate1",
    "analysis/figures/panel_csv",
    "analysis/registries",
    "analysis/tables",
    "data/raw",
    "experiments/t23",
    "results/calibration",
    "results/publication/endpoint",
    "results/publication/figures/scripts",
    "results/publication/figures/source_data",
    "results/publication/supplementary/scripts",
    "results/publication/supplementary/source_data",
    "results/publication/tables/scripts",
    "src/calibration",
)

REQUIRED_FILES = (
    ".gitattributes",
    ".gitignore",
    "README.md",
    "CITATION.cff",
    "LICENSES.md",
    "LICENSE-CODE.txt",
    "LICENSE-DATA.txt",
    "COMMERCIAL_USE.md",
    "THIRD_PARTY_NOTICES.md",
    "requirements-build.txt",
    "requirements-analysis.txt",
    "build_from_derived.py",
    "FILE_MANIFEST.csv",
    "SHA256SUMS.txt",
    "data/raw/RAW_DATA_LINKS.csv",
    "data/raw/RAW_DATA_PROVENANCE.csv",
    "results/publication/figures/captions_v2.md",
    "results/publication/figures/scripts/build_all_figures.py",
    "results/publication/figures/scripts/verify_figures.py",
    "results/publication/tables/Main_Table1A_display.tex",
    "results/publication/tables/Main_Table1B_display.tex",
    "results/publication/tables/scripts/build_tables_v2.py",
    "results/publication/supplementary/captions_si.md",
    "results/publication/supplementary/tables/Supplementary_Table_S16.tex",
    "results/publication/supplementary/tables/Supplementary_Table_S17.tex",
    "results/publication/supplementary/scripts/build_si_tables.py",
    "results/publication/supplementary/scripts/make_si_figures.py",
)

FORBIDDEN_MANUSCRIPT_FILES = (
    "results/publication/main.pdf",
    "results/publication/main.tex",
    "results/publication/manuscript_metadata.tex",
    "results/publication/shared_preamble.tex",
    "results/publication/supplementary/content.tex",
    "results/publication/supplementary/references_si.tex",
    "results/publication/supplementary/si_literature_review.tex",
    "results/publication/supplementary/tables/SI_contents.tex",
)

EXPECTED_FIGURE_SOURCE_DATA = frozenset(
    {
        "Figure1_source_data.csv",
        "Figure2_source_data.csv",
        "Figure3_fixed_support_source_data.csv",
        "Figure4_typical_influence_source_data.csv",
        "Figure5_external_scope_source_data.csv",
        "ED_Figure1_evidence_regime_source_data.csv",
        "ED_Figure2_practical_rank_sensitivity_source_data.csv",
        "ED_Figure3_nestedK_audit_source_data.csv",
        "ED_Figure4_robustness_source_data.csv",
        "ED_Figure5_source_data.csv",
        "ED_Figure7_conditioning_error_source_data.csv",
        "ED_Figure8_regime_map_source_data.csv",
    }
)

EXPECTED_SI_SOURCE_DATA = frozenset(
    {
        "F0_statistical_status.csv",
        "SI_Table_S10_display.csv",
        "SI_Table_S11_display.csv",
        "SI_Table_S13_exposure_stratified_master.csv",
        "SI_Table_S14_mc250_holdout_display.csv",
        "SI_Table_S15_fzj_bounded_display.csv",
        "SI_Table_S1A_provenance_master.csv",
        "SI_Table_S1B_display.csv",
        "SI_Table_S1B_excluded_master.csv",
        "SI_Table_S2_display.csv",
        "SI_Table_S3_display.csv",
        "SI_Table_S4_display.csv",
        "SI_Table_S5_analysed_display.csv",
        "SI_Table_S6_display.csv",
        "SI_Table_S7_display.csv",
        "SI_Table_S8_display.csv",
        "SI_Table_S9_display.csv",
        "Supplementary_Figure_S1_source_data.csv",
        "Supplementary_Figure_S2_source_data.csv",
        "Supplementary_Figure_S3_source_data.csv",
        "Supplementary_Figure_S4_source_data.csv",
        "Supplementary_Figure_S5_source_data.csv",
        "Supplementary_Figure_S6_source_data.csv",
        "Supplementary_Note_11_source_data.csv",
    }
)

RAW_LINK_COLUMNS = (
    "source_id",
    "dataset_title",
    "doi_landing_url",
    "source_repository_url",
    "licence",
    "files_or_paths",
    "sha256",
    "bytes",
    "bundled",
    "use_status",
    "note",
)

RAW_PROVENANCE_COLUMNS = (
    "source_id",
    "dataset_title",
    "doi_or_url",
    "licence",
    "evidence_tier",
    "use_status",
    "provenance_class",
    "file_role",
    "file_path",
    "sha256",
    "bytes",
    "n_curves",
    "n_groups",
    "lineage",
    "note",
)

FORBIDDEN_BINARY_SUFFIXES = frozenset({".zip", ".xlsx", ".xls", ".docx"})
FORBIDDEN_DIRECTORY_NAMES = frozenset(
    {
        ".idea",
        ".venv",
        ".vscode",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".nox",
        ".ruff_cache",
        ".tox",
        ".ipynb_checkpoints",
        "backup",
        "backups",
        "archive",
        "archives",
        "build",
        "dist",
        "env",
        "venv",
    }
)
FORBIDDEN_BUILD_ENDINGS = (
    ".aux",
    ".bbl",
    ".blg",
    ".fdb_latexmk",
    ".fls",
    ".lof",
    ".log",
    ".lot",
    ".nav",
    ".out",
    ".pyc",
    ".pyo",
    ".snm",
    ".synctex.gz",
    ".toc",
    ".vrb",
    ".bak",
    ".backup",
    ".orig",
    ".rej",
    ".swp",
    ".tmp",
    "~",
)
FORBIDDEN_CREDENTIAL_FILENAMES = frozenset(
    {
        ".env",
        ".netrc",
        "credentials.json",
        "id_dsa",
        "id_ed25519",
        "id_rsa",
        "secrets.json",
        "token.json",
    }
)
FORBIDDEN_CACHE_FILENAMES = frozenset({".ds_store", "thumbs.db"})

WINDOWS_USER_PATH = re.compile(rb"(?i)[A-Z]:[\\/]+Users[\\/]")
POSIX_HOME_PATH = re.compile(rb"(?<![A-Za-z0-9:])/" + rb"home/")

SECRET_PATTERNS = (
    ("private key", re.compile(rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("AWS access key", re.compile(rb"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(
        rb"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
    )),
    ("Slack token", re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    ("Google API key", re.compile(rb"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("OpenAI-style API key", re.compile(
        rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"
    )),
)
GENERIC_SECRET = re.compile(
    rb"(?i)(?:api[_-]?key|access[_-]?token|client[_-]?secret|password|passwd)"
    rb"[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9/+_.-]{12,})"
)
PLACEHOLDER_SECRET_WORDS = (
    b"example",
    b"placeholder",
    b"redacted",
    b"changeme",
    b"your_",
    b"none",
    b"null",
)


class Audit:
    """Collect failures without stopping at the first defect."""

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.checks: dict[str, object] = {}

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warning(self, message: str) -> None:
        self.warnings.append(message)


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_paths() -> list[Path]:
    """Enumerate release paths without descending into VCS implementation data."""
    paths: list[Path] = []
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
        paths.extend(base / name for name in dirnames)
        paths.extend(
            base / name
            for name in filenames
            if name.casefold() not in VCS_METADATA_DIRECTORY_NAMES
        )
    return sorted(paths, key=lambda path: rel(path).lower())


def regular_files() -> list[Path]:
    return [path for path in package_paths() if path.is_file()]


def safe_manifest_path(value: str) -> str | None:
    """Return a normalized POSIX package path, or ``None`` if unsafe."""
    if not value or "\\" in value or re.match(r"(?i)^[A-Z]:", value):
        return None
    candidate = PurePosixPath(value)
    if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
        return None
    normalized = candidate.as_posix()
    if normalized != value or value.startswith("/"):
        return None
    return normalized


def read_csv_contract(
    path: Path, expected_columns: tuple[str, ...], audit: Audit
) -> list[dict[str, str]]:
    if not path.is_file():
        audit.error(f"missing CSV contract: {rel(path)}")
        return []
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            observed = tuple(reader.fieldnames or ())
            if observed != expected_columns:
                audit.error(
                    f"{rel(path)} header mismatch: {observed!r} != {expected_columns!r}"
                )
                return []
            return [dict(row) for row in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        audit.error(f"cannot read {rel(path)}: {type(exc).__name__}: {exc}")
        return []


def role_values(value: str, *, field: str, source_id: str, audit: Audit) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for raw_entry in value.split(";"):
        entry = raw_entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            audit.error(f"RAW_DATA_LINKS {source_id}: {field} entry lacks role:value")
            continue
        role, item = (part.strip() for part in entry.split(":", 1))
        if not role or not item:
            audit.error(f"RAW_DATA_LINKS {source_id}: empty role or value in {field}")
            continue
        entries.append((role, item))
    if not entries:
        audit.error(f"RAW_DATA_LINKS {source_id}: {field} has no entries")
    return entries


def check_required_layout(files: list[Path], audit: Audit) -> None:
    for value in REQUIRED_DIRECTORIES:
        path = ROOT / value
        if not path.is_dir():
            audit.error(f"missing required directory: {value}")
        elif not any(path.iterdir()):
            audit.error(f"required directory is empty: {value}")
    for value in REQUIRED_FILES:
        path = ROOT / value
        if not path.is_file() or path.stat().st_size == 0:
            audit.error(f"missing or empty required file: {value}")

    forbidden_present = [
        value for value in FORBIDDEN_MANUSCRIPT_FILES if (ROOT / value).exists()
    ]
    if forbidden_present:
        audit.error(
            "manuscript/SI document files must not be bundled: "
            f"{forbidden_present!r}"
        )

    tex_files = [path for path in files if path.suffix.lower() == ".tex"]
    invalid_tex = []
    for path in tex_files:
        relative = rel(path)
        in_table_directory = relative.startswith("results/publication/tables/") or relative.startswith(
            "results/publication/supplementary/tables/"
        )
        numbered_table = path.name.startswith(("Main_Table", "ED_Table", "Supplementary_Table_"))
        if not (in_table_directory and numbered_table):
            invalid_tex.append(relative)
    if invalid_tex:
        audit.error(f"non-table TeX files remain in the public package: {invalid_tex!r}")
    if len(tex_files) != 23:
        audit.error(f"expected 23 retained numbered table TeX files, found {len(tex_files)}")

    pdf_files = [path for path in files if path.suffix.lower() == ".pdf"]
    invalid_pdf = [
        rel(path) for path in pdf_files
        if "figures" not in Path(rel(path)).parts
    ]
    if invalid_pdf:
        audit.error(f"non-figure PDF files remain in the public package: {invalid_pdf!r}")
    if len(pdf_files) != 18:
        audit.error(f"expected 18 retained Figure PDFs, found {len(pdf_files)}")

    audit.checks["required_directories"] = len(REQUIRED_DIRECTORIES)
    audit.checks["required_files"] = len(REQUIRED_FILES)
    audit.checks["regular_files"] = len(files)
    audit.checks["manuscript_exclusion"] = {
        "forbidden_files_present": forbidden_present,
        "retained_numbered_table_tex": len(tex_files),
        "retained_figure_pdfs": len(pdf_files),
    }


def check_source_data_rosters(audit: Audit) -> None:
    contracts = (
        (
            ROOT / "results" / "publication" / "figures" / "source_data",
            EXPECTED_FIGURE_SOURCE_DATA,
            "Main/Extended Data Figure Source Data",
        ),
        (
            ROOT / "results" / "publication" / "supplementary" / "source_data",
            EXPECTED_SI_SOURCE_DATA,
            "Supplementary Source Data",
        ),
    )
    for directory, expected, label in contracts:
        if not directory.is_dir():
            audit.error(f"missing {label} directory: {rel(directory)}")
            continue
        observed = {path.name for path in directory.iterdir() if path.is_file()}
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        if missing:
            audit.error(f"{label}: missing files {missing}")
        if extra:
            audit.error(f"{label}: unexpected files {extra}")
        for name in sorted(expected & observed):
            path = directory / name
            try:
                with path.open(encoding="utf-8-sig", newline="") as handle:
                    reader = csv.reader(handle)
                    header = next(reader, [])
                    first_row = next(reader, [])
                if not header or not first_row:
                    audit.error(f"{label}: empty header or data body in {rel(path)}")
            except (OSError, UnicodeError, csv.Error) as exc:
                audit.error(f"{label}: unreadable CSV {rel(path)}: {exc}")
        audit.checks[label] = {
            "expected": len(expected),
            "observed": len(observed),
        }


def raw_path_is_bundled(value: str) -> bool:
    """Return whether a raw-data path or glob resolves inside the package."""
    normalized = value.replace("\\", "/").strip()
    if not normalized or re.match(r"(?i)^[a-z][a-z0-9+.-]*://", normalized):
        return False
    if normalized.startswith("/") or re.match(r"(?i)^[A-Z]:", normalized):
        return False
    if any(char in normalized for char in "*?["):
        return any(ROOT.glob(normalized))
    return (ROOT / PurePosixPath(normalized)).exists()


def check_raw_manifests(audit: Audit) -> None:
    links = read_csv_contract(RAW_LINKS, RAW_LINK_COLUMNS, audit)
    provenance = read_csv_contract(RAW_PROVENANCE, RAW_PROVENANCE_COLUMNS, audit)

    if len(links) != 23:
        audit.error(f"RAW_DATA_LINKS must contain 23 rows, observed {len(links)}")
    link_ids = [row.get("source_id", "").strip() for row in links]
    if len(set(link_ids)) != len(link_ids) or any(not value for value in link_ids):
        audit.error("RAW_DATA_LINKS source_id values must be non-empty and unique")

    for row in links:
        source_id = row.get("source_id", "").strip() or "<blank>"
        for column in (
            "source_id",
            "dataset_title",
            "doi_landing_url",
            "licence",
            "files_or_paths",
            "sha256",
            "bytes",
            "bundled",
            "use_status",
        ):
            if not row.get(column, "").strip():
                audit.error(f"RAW_DATA_LINKS {source_id}: blank required field {column}")
        if row.get("bundled", "").strip().lower() != "no":
            audit.error(f"RAW_DATA_LINKS {source_id}: bundled must be 'no'")
        if not row.get("doi_landing_url", "").strip().startswith("https://doi.org/"):
            audit.error(
                f"RAW_DATA_LINKS {source_id}: doi_landing_url must start https://doi.org/"
            )
        repository_url = row.get("source_repository_url", "").strip()
        if repository_url and not re.match(r"^https://", repository_url):
            audit.error(
                f"RAW_DATA_LINKS {source_id}: non-empty source_repository_url must be HTTPS"
            )

        path_entries = role_values(
            row.get("files_or_paths", ""), field="files_or_paths",
            source_id=source_id, audit=audit,
        )
        hash_entries = role_values(
            row.get("sha256", ""), field="sha256",
            source_id=source_id, audit=audit,
        )
        byte_entries = role_values(
            row.get("bytes", ""), field="bytes",
            source_id=source_id, audit=audit,
        )
        path_roles = [role for role, _ in path_entries]
        if path_roles != [role for role, _ in hash_entries]:
            audit.error(f"RAW_DATA_LINKS {source_id}: path/hash roles are not parallel")
        if path_roles != [role for role, _ in byte_entries]:
            audit.error(f"RAW_DATA_LINKS {source_id}: path/bytes roles are not parallel")
        for _, digest in hash_entries:
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                audit.error(f"RAW_DATA_LINKS {source_id}: invalid SHA-256 value")
        for _, size in byte_entries:
            if not size.isdigit() or int(size) < 0:
                audit.error(f"RAW_DATA_LINKS {source_id}: invalid byte count {size!r}")
        for _, raw_path in path_entries:
            if raw_path_is_bundled(raw_path):
                audit.error(
                    f"RAW_DATA_LINKS {source_id}: raw item is bundled despite bundled=no: "
                    f"{raw_path}"
                )

    if len(provenance) != 36:
        audit.error(
            f"RAW_DATA_PROVENANCE must contain 36 rows, observed {len(provenance)}"
        )
    provenance_ids = {row.get("source_id", "").strip() for row in provenance}
    if provenance_ids != set(link_ids):
        audit.error(
            "RAW_DATA_PROVENANCE source set differs from RAW_DATA_LINKS: "
            f"only_provenance={sorted(provenance_ids - set(link_ids))}, "
            f"only_links={sorted(set(link_ids) - provenance_ids)}"
        )
    for index, row in enumerate(provenance, start=2):
        source_id = row.get("source_id", "").strip() or f"row {index}"
        if not re.fullmatch(r"[0-9a-f]{64}", row.get("sha256", "").strip()):
            audit.error(f"RAW_DATA_PROVENANCE {source_id}: invalid SHA-256")
        size = row.get("bytes", "").strip()
        if not size.isdigit() or int(size) < 0:
            audit.error(f"RAW_DATA_PROVENANCE {source_id}: invalid byte count")
        raw_path = row.get("file_path", "").strip()
        if raw_path_is_bundled(raw_path):
            audit.error(
                f"RAW_DATA_PROVENANCE {source_id}: raw item is bundled: {raw_path}"
            )

    audit.checks["raw_data"] = {
        "links_rows": len(links),
        "unique_sources": len(set(link_ids)),
        "provenance_rows": len(provenance),
        "bundled_values": sorted(
            {row.get("bundled", "").strip().lower() for row in links}
        ),
    }


def check_package_hygiene(files: list[Path], audit: Audit) -> None:
    oversize: list[str] = []
    forbidden_binary: list[str] = []
    forbidden_build: list[str] = []
    forbidden_directory: list[str] = []
    forbidden_credentials: list[str] = []
    symlinks: list[str] = []

    for path in package_paths():
        value = rel(path)
        if path.is_symlink():
            symlinks.append(value)
        relative_parts = path.relative_to(ROOT).parts
        # Include the final component for directories so an empty cache,
        # backup or archive directory cannot evade the release audit.
        directory_parts = relative_parts if path.is_dir() else relative_parts[:-1]
        parts = {part.lower() for part in directory_parts}
        if parts & FORBIDDEN_DIRECTORY_NAMES:
            forbidden_directory.append(value)

    for path in files:
        value = rel(path)
        lower_name = path.name.lower()
        if path.stat().st_size > MAX_FILE_BYTES:
            oversize.append(value)
        if path.suffix.lower() in FORBIDDEN_BINARY_SUFFIXES:
            forbidden_binary.append(value)
        if any(lower_name.endswith(ending) for ending in FORBIDDEN_BUILD_ENDINGS):
            forbidden_build.append(value)
        if lower_name in FORBIDDEN_CACHE_FILENAMES:
            forbidden_build.append(value)
        if lower_name in FORBIDDEN_CREDENTIAL_FILENAMES:
            forbidden_credentials.append(value)

    for label, values in (
        ("symbolic links", symlinks),
        ("files larger than 25 MiB", oversize),
        ("forbidden raw binary files", forbidden_binary),
        ("cache/backup/archive/build paths", forbidden_directory),
        ("cache or build auxiliary files", forbidden_build),
        ("credential container files", forbidden_credentials),
    ):
        if values:
            audit.error(f"{label}: {sorted(set(values))}")

    audit.checks["hygiene"] = {
        "maximum_allowed_bytes": MAX_FILE_BYTES,
        "largest_file_bytes": max((path.stat().st_size for path in files), default=0),
        "symlinks": len(symlinks),
        "forbidden_raw_binaries": len(forbidden_binary),
        "forbidden_build_or_cache_items": len(set(forbidden_directory + forbidden_build)),
        "vcs_metadata_exclusions": sorted(VCS_METADATA_DIRECTORY_NAMES),
    }


def check_content_safety(files: list[Path], audit: Audit) -> None:
    local_path_hits: list[str] = []
    secret_hits: list[str] = []
    scanned = 0

    for path in files:
        value = rel(path)
        if value in CONTENT_SCAN_EXCLUSIONS:
            continue
        try:
            payload = path.read_bytes()
        except OSError as exc:
            audit.error(f"cannot inspect {value}: {exc}")
            continue
        scanned += 1
        if WINDOWS_USER_PATH.search(payload) or POSIX_HOME_PATH.search(payload):
            local_path_hits.append(value)
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(payload):
                secret_hits.append(f"{value}: {label}")
        for line_number, line in enumerate(payload.splitlines(), start=1):
            match = GENERIC_SECRET.search(line)
            if not match:
                continue
            candidate = match.group(1).lower()
            if any(word in candidate for word in PLACEHOLDER_SECRET_WORDS):
                continue
            secret_hits.append(f"{value}:{line_number}: assigned credential-like value")

    if local_path_hits:
        audit.error(f"absolute local user paths detected: {sorted(set(local_path_hits))}")
    if secret_hits:
        audit.error(f"possible secrets detected: {sorted(set(secret_hits))}")
    audit.checks["content_safety"] = {
        "files_scanned": scanned,
        "scan_exclusions": sorted(CONTENT_SCAN_EXCLUSIONS),
        "absolute_local_path_hits": len(set(local_path_hits)),
        "possible_secret_hits": len(set(secret_hits)),
    }


def check_submission_identity(files: list[Path], audit: Audit) -> None:
    """Reject obsolete submission branding, including binary metadata.

    The byte markers are encoded so that this verifier does not itself contain
    the retired labels it is designed to detect.  Provenance references to
    other Nature Portfolio journals are intentionally outside this check.
    """

    retired_markers = (
        ("former journal name", bytes.fromhex("6e617475726520656e65726779")),
        ("former journal slug", bytes.fromhex("6e6174757265656e65726779")),
        ("former journal hyphenation", bytes.fromhex("6e61747572652d656e65726779")),
        ("former journal underscore form", bytes.fromhex("6e61747572655f656e65726779")),
        ("former publication-tier wording", bytes.fromhex("6e61747572652d74696572")),
        ("former publication-style wording", bytes.fromhex("6e61747572652d7374796c65")),
        ("former readiness key", bytes.fromhex("6e655f72656164696e657373")),
        ("former figure-pipeline metadata", bytes.fromhex("6e652066696775726520706970656c696e65")),
        ("former result-path namespace", bytes.fromhex("70617065725f6e65")),
        ("former manuscript identifier prefix", bytes.fromhex("6e656e657267792d")),
    )
    path_marker = bytes.fromhex("70617065725f6e65").decode("ascii")
    path_hits: list[str] = []
    content_hits: list[str] = []

    for path in files:
        value = rel(path)
        if path_marker in value.casefold():
            path_hits.append(value)
        try:
            payload = path.read_bytes().lower()
        except OSError as exc:
            audit.error(f"cannot inspect submission identity in {value}: {exc}")
            continue
        for label, marker in retired_markers:
            if marker in payload:
                content_hits.append(f"{value}: {label}")

    citation_path = ROOT / "CITATION.cff"
    target_identity_valid = False
    if citation_path.is_file():
        try:
            citation = citation_path.read_text(encoding="utf-8-sig").casefold()
        except (OSError, UnicodeError) as exc:
            audit.error(f"cannot verify Scientific Reports identity in CITATION.cff: {exc}")
        else:
            target_identity_valid = (
                "journal: scientific reports" in citation
                and "status: submitted" in citation
                and "under peer review at scientific reports" in citation
            )
            if not target_identity_valid:
                audit.error(
                    "CITATION.cff does not identify Scientific Reports as the "
                    "submitted, peer-review-stage journal"
                )

    if path_hits:
        audit.error(f"obsolete submission namespace remains in paths: {sorted(path_hits)}")
    if content_hits:
        audit.error(
            "obsolete submission branding remains in package bytes: "
            f"{sorted(content_hits)}"
        )

    audit.checks["submission_identity"] = {
        "target_journal": "Scientific Reports",
        "retired_path_hits": len(path_hits),
        "retired_content_hits": len(content_hits),
        "citation_identity_valid": target_identity_valid,
        "binary_files_included_in_scan": True,
    }


def read_file_manifest(audit: Audit) -> dict[str, tuple[int, str, str]]:
    rows = read_csv_contract(
        FILE_MANIFEST, ("path", "bytes", "sha256", "role"), audit
    )
    result: dict[str, tuple[int, str, str]] = {}
    for line_number, row in enumerate(rows, start=2):
        value = row.get("path", "").strip()
        normalized = safe_manifest_path(value)
        if normalized is None:
            audit.error(f"FILE_MANIFEST line {line_number}: unsafe path {value!r}")
            continue
        if normalized in result:
            audit.error(f"FILE_MANIFEST duplicate path: {normalized}")
            continue
        byte_text = row.get("bytes", "").strip()
        digest = row.get("sha256", "").strip()
        role = row.get("role", "").strip()
        if not byte_text.isdigit() or int(byte_text) < 0:
            audit.error(f"FILE_MANIFEST {normalized}: invalid byte count")
            continue
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            audit.error(f"FILE_MANIFEST {normalized}: invalid SHA-256")
            continue
        if not role:
            audit.error(f"FILE_MANIFEST {normalized}: blank role")
            continue
        result[normalized] = (int(byte_text), digest, role)
    return result


def read_sha256sums(audit: Audit) -> dict[str, str]:
    if not SHA256SUMS.is_file():
        audit.error("missing SHA256SUMS.txt")
        return {}
    result: dict[str, str] = {}
    pattern = re.compile(r"^([0-9a-f]{64})  (.+)$")
    try:
        lines = SHA256SUMS.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        audit.error(f"cannot read SHA256SUMS.txt: {exc}")
        return {}
    for line_number, line in enumerate(lines, start=1):
        if not line:
            continue
        match = pattern.fullmatch(line)
        if not match:
            audit.error(f"SHA256SUMS.txt line {line_number}: malformed entry")
            continue
        digest, value = match.groups()
        normalized = safe_manifest_path(value)
        if normalized is None:
            audit.error(f"SHA256SUMS.txt line {line_number}: unsafe path {value!r}")
            continue
        if normalized in result:
            audit.error(f"SHA256SUMS.txt duplicate path: {normalized}")
            continue
        result[normalized] = digest
    return result


def check_release_manifests(files: list[Path], audit: Audit) -> None:
    file_manifest_exists = FILE_MANIFEST.is_file()
    sums_exist = SHA256SUMS.is_file()
    file_manifest = read_file_manifest(audit)
    sums = read_sha256sums(audit)
    actual_paths = {rel(path) for path in files} - MANIFEST_EXCLUSIONS
    manifest_paths = set(file_manifest)
    sum_paths = set(sums)

    for label, exists, observed in (
        ("FILE_MANIFEST.csv", file_manifest_exists, manifest_paths),
        ("SHA256SUMS.txt", sums_exist, sum_paths),
    ):
        # A missing manifest is already a direct error.  Avoid following it
        # with a package-wide omission list that obscures the actionable
        # diagnosis; exact coverage is still enforced whenever the file exists.
        if not exists:
            continue
        missing = sorted(actual_paths - observed)
        extra = sorted(observed - actual_paths)
        if missing:
            audit.error(f"{label} omits package files: {missing}")
        if extra:
            audit.error(f"{label} lists absent or excluded files: {extra}")

    if manifest_paths != sum_paths:
        audit.error(
            "FILE_MANIFEST.csv and SHA256SUMS.txt path sets differ: "
            f"only_file_manifest={sorted(manifest_paths - sum_paths)}, "
            f"only_sha256sums={sorted(sum_paths - manifest_paths)}"
        )

    verified = 0
    for value in sorted(actual_paths & manifest_paths & sum_paths):
        path = ROOT / PurePosixPath(value)
        if not path.is_file():
            audit.error(f"manifested path is not a regular file: {value}")
            continue
        expected_bytes, file_digest, _ = file_manifest[value]
        sum_digest = sums[value]
        actual_bytes = path.stat().st_size
        actual_digest = sha256_file(path)
        if expected_bytes != actual_bytes:
            audit.error(
                f"FILE_MANIFEST byte mismatch for {value}: "
                f"{expected_bytes} != {actual_bytes}"
            )
        if file_digest != sum_digest:
            audit.error(f"manifest SHA-256 disagreement for {value}")
        if file_digest != actual_digest:
            audit.error(f"FILE_MANIFEST SHA-256 mismatch for {value}")
        if sum_digest != actual_digest:
            audit.error(f"SHA256SUMS SHA-256 mismatch for {value}")
        if (
            expected_bytes == actual_bytes
            and file_digest == sum_digest == actual_digest
        ):
            verified += 1

    audit.checks["release_manifests"] = {
        "coverage_exclusions": sorted(MANIFEST_EXCLUSIONS),
        "expected_files": len(actual_paths),
        "file_manifest_entries": len(file_manifest),
        "sha256sums_entries": len(sums),
        "fully_verified_files": verified,
    }


def check_licensing_notice(audit: Audit) -> None:
    required_text = {
        "LICENSE-CODE.txt": (
            "PolyForm Noncommercial License 1.0.0",
            "https://polyformproject.org/licenses/noncommercial/1.0.0",
            "Required Notice:",
        ),
        "LICENSE-DATA.txt": (
            "Creative Commons Attribution-NonCommercial 4.0 International",
            "https://creativecommons.org/licenses/by-nc/4.0/",
            "https://creativecommons.org/licenses/by-nc/4.0/legalcode.en",
        ),
        "COMMERCIAL_USE.md": (
            "separate written agreement",
            "ywkim@jejunu.ac.kr",
            "third parties",
        ),
        "LICENSES.md": (
            "PolyForm Noncommercial License 1.0.0",
            "CC BY-NC 4.0",
            "third-party",
            "not licensed by these repository licences",
        ),
    }
    validated: dict[str, bool] = {}
    for name, needles in required_text.items():
        path = ROOT / name
        if not path.is_file():
            validated[name] = False
            continue
        try:
            content = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            audit.error(f"cannot read {name}: {type(exc).__name__}: {exc}")
            validated[name] = False
            continue
        normalized = " ".join(content.split()).casefold()
        missing = [
            needle
            for needle in needles
            if " ".join(needle.split()).casefold() not in normalized
        ]
        if missing:
            audit.error(f"{name} is missing required licensing text: {missing!r}")
            validated[name] = False
        else:
            validated[name] = True

    status_paths = (
        ROOT / "LICENSES.md",
        ROOT / "README.md",
        ROOT / "results" / "publication" / "supplementary" / "source_data_index.csv",
    )
    obsolete = ("licence selection is pending", "project-internal (archive)",
                "project repository")
    obsolete_hits: list[str] = []
    for path in status_paths:
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8-sig").casefold()
        for marker in obsolete:
            if marker in content:
                obsolete_hits.append(f"{rel(path)}: {marker}")
    if obsolete_hits:
        audit.error(f"obsolete licensing markers remain: {obsolete_hits!r}")

    audit.checks["first_party_licensing"] = {
        "code": "PolyForm Noncommercial License 1.0.0",
        "derived_data": "CC BY-NC 4.0",
        "notice_files_validated": validated,
        "obsolete_markers": obsolete_hits,
    }



def check_display_item_assets(audit: Audit) -> None:
    """Every item in the package-local publication roster must be present."""
    publication = ROOT / "results" / "publication"
    roster = publication / "supplementary" / "display_item_crosswalk.csv"
    missing = []
    with roster.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        asset = (publication / row["internal_asset"]).resolve()
        if not asset.is_relative_to(publication.resolve()) or not asset.is_file():
            missing.append({"item": row["reader_facing_item"], "asset": row["internal_asset"]})
    if missing:
        audit.error(f"publication roster contains missing assets: {missing}")
    audit.checks["display_item_assets"] = {"items": len(rows), "missing": missing}


def main() -> int:
    audit = Audit()
    files = regular_files()

    check_required_layout(files, audit)
    check_source_data_rosters(audit)
    check_display_item_assets(audit)
    check_raw_manifests(audit)
    check_package_hygiene(files, audit)
    check_content_safety(files, audit)
    check_submission_identity(files, audit)
    check_release_manifests(files, audit)
    check_licensing_notice(audit)

    report = {
        "status": "PASS" if not audit.errors else "FAIL",
        "scope": "public code and derived-data package",
        "package_root": ".",
        "checks": audit.checks,
        "warnings": audit.warnings,
        "errors": audit.errors,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if not audit.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
