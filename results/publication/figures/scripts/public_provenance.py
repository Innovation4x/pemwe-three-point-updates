"""Reader-facing provenance aliases for released Source Data.

The analysis repository retains its original computational paths in the hash
manifests.  Released CSV files use stable, descriptive aliases so that
temporary workflow-stage names do not become part of the scientific record.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd


_INTERNAL_PATH = re.compile(
    r"(?:(?:results/publication/)?prewrite_gate/|"
    r"analysis/(?=(?:gate1|tables|registries|figures/panel_csv)/))"
    r"(?P<tail>[A-Za-z0-9_.\-/]+)"
)
_STAGE_PATH = re.compile(
    r"\bgate1/(?P<name>gate(?:11|12|13|14|15|16)[a-z]?_[A-Za-z0-9_.-]+)"
)
_STAGE_FILE = re.compile(
    r"\b(?P<name>gate(?:11|12|13|14|15|16)[a-z]?_[A-Za-z0-9_.-]+"
    r"\.(?:csv|json))\b"
)
_STAGE_TOKEN = re.compile(
    r"\b(?P<name>gate(?:11|12|13|14|15|16)[a-z]?_[A-Za-z0-9_.-]+)\b"
)


def _clean_name(name: str) -> str:
    """Remove a workflow-stage prefix while preserving the scientific stem."""
    return re.sub(r"^gate(?:11|12|13|14|15|16)[a-z]?_", "", name)


def _family(tail: str) -> str:
    lower = tail.lower()
    name = Path(tail).name.lower()
    if "gate11" in lower or name.startswith(("fig1", "fig4", "main_table_1b")):
        return "primary_benchmark"
    if "gate12" in lower:
        return "source_robustness"
    if "gate13" in lower or name.startswith("fig3"):
        return "support_regime"
    if "gate14" in lower or "nested" in name or "onset" in name:
        return "nested_k"
    if "gate15" in lower or name.startswith("fig2"):
        return "identifiability"
    if "gate16" in lower or name.startswith("fig5") or "external" in name:
        return "external_audit"
    if "experimental_unit_registry" in name or "hierarchy" in name:
        return "cohort_registry"
    if "eligibility" in name or "duplicate" in name:
        return "cohort_registry"
    if "split_manifest" in name:
        return "split_registry"
    if "source_weighted" in name:
        return "source_weighting"
    if "estimator" in name:
        return "estimator_registry"
    if "/registries/" in f"/{lower}":
        return "cohort_registry"
    if "/tables/" in f"/{lower}":
        return "summary_tables"
    if "/figures/panel_csv/" in f"/{lower}":
        return "figure_inputs"
    return "derived_outputs"


def _alias_tail(tail: str) -> str:
    name = _clean_name(Path(tail).name)
    return f"analysis/{_family(tail)}/{name}"


def public_provenance_text(value: object) -> object:
    """Replace internal workflow paths or stage labels in a public text cell."""
    if not isinstance(value, str) or not value:
        return value
    text = value.replace("\\", "/")
    reader_replacements = {
        "T4_field_PEM": "T4_laboratory_profile_PEM",
        "post-selection external target (outcome inspected in prior rounds)": (
            "post-selection external target selected and analysed after "
            "outcome inspection"
        ),
        "broad/SI population (outcome inspected in prior rounds)": (
            "broad/SI population analysed after outcome inspection"
        ),
        "yes - analyzed in prior study rounds (all new subset analyses are retrospective)": (
            "yes - outcomes were inspected before the reported subset analyses; "
            "all such analyses are retrospective"
        ),
        " (contract amendment A1)": "",
        "laboratory-cluster": "shared-provenance-block",
        "laboratory cluster": "shared-provenance block",
    }
    for internal, public in reader_replacements.items():
        text = text.replace(internal, public)
    text = _INTERNAL_PATH.sub(
        lambda match: _alias_tail(match.group("tail")), text
    )
    text = _STAGE_PATH.sub(
        lambda match: _alias_tail(match.group("name")), text
    )
    text = _STAGE_FILE.sub(
        lambda match: _alias_tail(match.group("name")), text
    )
    text = _STAGE_TOKEN.sub(
        lambda match: _alias_tail(match.group("name")), text
    )
    stage_labels = {
        r"\bgate11[a-z]?\b": "primary-benchmark analysis",
        r"\bgate12[a-z]?\b": "source-robustness analysis",
        r"\bgate13[a-z]?\b": "matched-support analysis",
        r"\bgate14[a-z]?\b": "nested-K analysis",
        r"\bgate15[a-z]?\b": "identifiability analysis",
        r"\bgate16[a-z]?\b": "external-evidence audit",
    }
    for pattern, replacement in stage_labels.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def public_provenance_path(path: Path) -> str:
    """Return the stable public alias for one repository input path."""
    normalized = path.as_posix()
    aliased = public_provenance_text(normalized)
    if not isinstance(aliased, str):
        raise TypeError("public provenance alias must be text")
    return aliased


def assert_public_provenance_value(value: str, *, label: str) -> None:
    """Reject one release-facing value that still requires aliasing."""
    aliased = public_provenance_text(value)
    if aliased != value:
        raise AssertionError(
            f"{label}: internal workflow provenance remains: {value}"
        )


@lru_cache(maxsize=512)
def _resolve_alias_cached(alias: str, root_text: str) -> str:
    root = Path(root_text)
    if not alias.startswith("analysis/"):
        return str(root / alias)
    analysis_root = root / "analysis"
    search_roots = (
        analysis_root / "gate1",
        analysis_root / "tables",
        analysis_root / "registries",
        analysis_root / "figures" / "panel_csv",
    )
    matches: list[Path] = []
    for directory in search_roots:
        if not directory.is_dir():
            continue
        for candidate in directory.iterdir():
            if (
                candidate.is_file()
                and public_provenance_path(candidate.relative_to(root)) == alias
            ):
                matches.append(candidate)
    if len(matches) != 1:
        raise AssertionError(
            f"public provenance alias must resolve uniquely: {alias} -> "
            f"{[path.as_posix() for path in matches]}"
        )
    return str(matches[0])


def resolve_public_provenance_path(value: str, root: Path) -> Path:
    """Resolve a public alias to its current repository input for hash checks."""
    return Path(_resolve_alias_cached(value, str(root.resolve())))


def neutralize_public_provenance(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with workflow-stage strings removed from text columns."""
    column_aliases = {
        "gate12_equivalent": "hierarchical_recomputation_equivalent",
        "gate12_hierarchy_note": "hierarchical_recomputation_note",
    }
    public = frame.rename(columns=column_aliases).copy()
    for column in public.select_dtypes(include=["object", "string"]).columns:
        public[column] = public[column].map(public_provenance_text)
    return public


def neutralize_public_provenance_object(value: object) -> object:
    """Recursively alias workflow paths embedded in a JSON-compatible object."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            public_key = (
                public_provenance_text(key)
                if isinstance(key, str) and "/" in key
                else key
            )
            result[public_key] = neutralize_public_provenance_object(item)
        return result
    if isinstance(value, list):
        return [neutralize_public_provenance_object(item) for item in value]
    if isinstance(value, tuple):
        return [neutralize_public_provenance_object(item) for item in value]
    return public_provenance_text(value)


def assert_public_provenance(frame: pd.DataFrame, *, label: str) -> None:
    """Fail if a release-facing frame exposes a temporary workflow path."""
    forbidden = re.compile(
        r"prewrite_gate|(?:^|[/\s])gate1(?:[/\s]|$)|"
        r"\bgate(?:11|12|13|14|15|16)[a-z]?(?:_|/|\b)|"
        r"T4_field_PEM|contract amendment A1|"
        r"outcome inspected in prior rounds|prior study rounds|"
        r"laboratory[- ]cluster",
        flags=re.IGNORECASE,
    )
    bad_columns = [
        str(column) for column in frame.columns
        if forbidden.search(str(column))
    ]
    if bad_columns:
        raise AssertionError(
            f"{label}: internal workflow provenance in columns: {bad_columns}"
        )
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        bad = frame[column].dropna().astype(str).map(
            lambda value: bool(forbidden.search(value))
        )
        if bad.any():
            example = frame.loc[bad[bad].index[0], column]
            raise AssertionError(
                f"{label}: internal workflow provenance in {column}: {example}"
            )


def assert_public_provenance_csv(path: Path) -> None:
    """Apply the release-facing provenance check to a CSV on disk."""
    assert_public_provenance(pd.read_csv(path), label=path.name)
