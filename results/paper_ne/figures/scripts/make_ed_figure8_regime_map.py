#!/usr/bin/env python3
"""Build internal ED Figure 8 (reader-facing Extended Data Figure 7).

This display carries the algebraic regime map and the five retrospective
mixed-chemistry, common-support placement contrasts.  It is supporting
evidence: the tiles encode algebraic/data-support status rather than estimator
rankings, and the empirical contrasts are descriptive rather than a
population-level placement test.
"""
from __future__ import annotations

import json
from pathlib import Path

import make_figure3_regime_map as regime_core
from figure_common import (
    ROOT,
    common_parser,
    observed_min_font,
    save_bundle,
    sha256_file,
    write_source_data,
)


STEM = "ED_Figure8_regime_map"
CORE_SCRIPT = Path(regime_core.__file__).resolve()


def _record_implementation_dependency(manifest_path: Path) -> None:
    """Bind the imported plotting/calculation implementation to the manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["reader_facing_display"] = "Extended Data Figure 7"
    manifest["implementation_dependencies"] = [{
        "path": CORE_SCRIPT.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(CORE_SCRIPT),
        "bytes": CORE_SCRIPT.stat().st_size,
        "role": "validated regime-map calculations and vector drawing primitives",
    }]
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = common_parser(__doc__ or "Build Extended Data Figure 8")
    parser.add_argument(
        "--matched-rows",
        type=Path,
        default=ROOT / "analysis" / "gate1"
        / "gate13b_matched_support_rows.csv",
        help="Curve-level matched-support rows used to audit every contrast count",
    )
    parser.add_argument(
        "--unit-registry",
        type=Path,
        default=ROOT / "analysis" / "registries"
        / "experimental_unit_registry.csv",
        help="Registry used for chemistry, source, shared-provenance-block and tier counts",
    )
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    matched_rows_path = args.matched_rows.resolve()
    unit_registry_path = args.unit_registry.resolve()

    admiss, contrast, matched, registry, paths = regime_core._load_inputs(
        input_root,
        matched_rows_path,
        unit_registry_path,
    )
    audit, assertions = regime_core._validate(
        admiss,
        contrast,
        matched,
        registry,
    )
    assertions.pop("nested_k_location", None)
    assertions.update({
        "display_role": (
            "Extended Data supporting evidence; algebraic admissibility plus "
            "retrospective mixed-chemistry placement contrasts"
        ),
        "main_text_ranking_claim": False,
        "population_level_placement_test_claimed": False,
        "nested_k_evidence": "reported in a separate Extended Data display",
        "panel_titles_rendered": False,
        "zero_shot_regime_rendered": True,
        "two_layer_cell_encoding": (
            "fill = algebraic admissibility; hatch = beyond-span prediction "
            "not data-supported"
        ),
        "k2_free_fit_wording": "structurally inadmissible",
        "panel_b_free_k2_slot": (
            "pale warm not-applicable slot with vermillion outline; no hatch; "
            "no marker; no value implied; no contrast by construction"
        ),
        "panel_b_arm_labels": ["Ridge residual", "Free target-only"],
        "panel_b_rows_connected_as_trajectory": False,
        "panel_b_group_counts_rendered_per_row": True,
        "reader_facing_display": "Extended Data Figure 7",
        "reader_profile_minimum_font_pt": 5.5,
        "panel_a_hatch_semantics": (
            "beyond-anchor-span prediction not supported by anchor data"
        ),
        "panel_b_structural_na_encoding": (
            "pale warm slot with vermillion outline; no hatch, marker or "
            "interval"
        ),
        "panel_b_group_count_column": "n (PEM + alkaline)",
        "k1_display_scope": (
            "outside evaluated comparison and not shown; free "
            "three-coefficient update remains structurally inadmissible"
        ),
        "reader_footer_visual_bottom_figure_fraction": (
            regime_core.READER_FOOTER_VISUAL_BOTTOM
        ),
        "reader_footer_bottom_alignment": (
            "panel-a 2x2 key and panel-b direction guide share their "
            "figure-space visual lower edge"
        ),
        "panel_b_row_labels_two_line": True,
    })

    if args.check_only:
        print(
            f"{STEM}: ten admissibility regimes and five common-support "
            "placement contrasts verified; no files written"
        )
        return 0

    source_data_path = output_dir / "source_data" / f"{STEM}_source_data.csv"
    audit_export = audit.copy()
    audit_export["matched_support_rows_file"] = (
        paths[2].relative_to(ROOT).as_posix()
    )
    audit_export["metadata_registry_file"] = (
        paths[3].relative_to(ROOT).as_posix()
    )
    write_source_data(
        [
            ("a: algebraic admissibility", paths[0], admiss),
            ("b: common-support placement", paths[1], contrast),
            ("b: exact cohort audit", paths[2], audit_export),
        ],
        source_data_path,
    )

    fig = regime_core._build_figure(
        admiss, contrast, audit, reader_profile=True)
    assertions["minimum_font_pt_observed"] = observed_min_font(fig)
    outputs = save_bundle(
        fig,
        stem=STEM,
        output_dir=output_dir,
        source_inputs=paths,
        source_data_path=source_data_path,
        script_path=Path(__file__),
        assertions=assertions,
    )
    _record_implementation_dependency(outputs["manifest"])
    print(json.dumps(
        {key: path.as_posix() for key, path in outputs.items()},
        indent=2,
        sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
