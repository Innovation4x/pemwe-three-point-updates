"""Build or validate the complete production Main and Extended Data package.

This is the single entry point used for manuscript integration.  Individual
figure scripts remain independently runnable so that a visual revision never
silently changes another panel.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from figure_common import DEFAULT_INPUT_ROOT, DEFAULT_OUTPUT_DIR, ROOT
from verify_figures import ALL_STEMS


HERE = Path(__file__).resolve().parent
SCRIPTS = (
    ("Figure1_transfer_span", "make_figure1_transfer_span.py", "panel"),
    ("Figure2_observability", "make_figure2_observability.py", "panel"),
    ("Figure3_fixed_support", "make_figure3_fixed_support.py", None),
    ("Figure4_typical_influence", "make_figure4_typical_influence.py", "panel"),
    ("Figure5_external_scope", "make_figure5_external_scope.py", "panel"),
    ("ED_Figure1_evidence_regime", "make_ed_figure1_evidence_regime.py", "panel"),
    ("ED_Figure2_practical_rank_sensitivity",
     "make_ed_figure2_practical_rank_sensitivity.py", None),
    ("ED_Figure3_nestedK_audit", "make_ed_figure3_nestedk_audit.py", "panel"),
    ("ED_Figure4_robustness", "make_ed_figure4_robustness.py", "panel"),
    ("ED_Figure5_external_audit", "make_ed_figure5_external_audit.py", "panel"),
    ("ED_Figure7_conditioning_error", "make_ed_figure7_conditioning.py", "conditioning"),
    ("ED_Figure8_regime_map", "make_ed_figure8_regime_map.py", "panel"),
)
BUILDER_STEMS = tuple(stem for stem, _, _ in SCRIPTS)
if BUILDER_STEMS != ALL_STEMS:
    raise RuntimeError(
        "Builder/verifier figure rosters differ: "
        f"builder={BUILDER_STEMS!r}; verifier={ALL_STEMS!r}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build all data-bearing Main and Extended Data figures."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument(
        "--conditioning-input-root",
        type=Path,
        default=ROOT / "results",
        help="Directory containing conditioning_error_binding JSON/CSV masters.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run every numerical/input contract without writing artwork.",
    )
    args = parser.parse_args()

    for _, script_name, input_role in SCRIPTS:
        script = HERE / script_name
        if not script.is_file():
            raise FileNotFoundError(f"Missing figure generator: {script}")
        command = [sys.executable, str(script), "--output-dir", str(args.output_dir)]
        if input_role == "panel":
            command.extend(["--input-root", str(args.input_root)])
        elif input_role == "conditioning":
            command.extend(["--input-root", str(args.conditioning_input_root)])
        if args.check_only:
            command.append("--check-only")
        print(f"[{script.stem}] {' '.join(command[1:])}", flush=True)
        subprocess.run(command, check=True)

    mode = "validated" if args.check_only else "built"
    print(f"All Main and Extended Data figures {mode} successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
