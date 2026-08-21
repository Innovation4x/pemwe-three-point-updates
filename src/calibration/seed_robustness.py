"""
src/calibration/seed_robustness.py
Core-anchored seed-perturbation study for the stochastic benchmark learners (anchor regime).

Protocol (v2, core-aligned). The core benchmark seeds every fit with its split's
deterministic hash seed (results/splits_manifest.json). An earlier draft of this study
used global seeds 0-4, which cannot reproduce the core realization at any variant and
therefore certified only its own protocol. This version uses seed VARIANTS
    fit seed = manifest split seed + OFFSET,  OFFSETS = [0, 1013, 2027, 3041, 4057],
so variant 0 reproduces the core anchor rows BIT-IDENTICALLY (gated against
results/v5_category_benchmark_rows.json inside the artifact) and the four nonzero
offsets quantify stochastic-learner sensitivity around the published realization.
The NN family keeps its internal 5-member ensembling (seed+s) exactly as in the core;
the offset shifts the whole ensemble base seed. Deterministic models are recomputed at
every variant as an internal control (variant-sd exactly zero).

Analysis units follow the benchmark contract: within each variant, split -> real
curve -> configuration-group median (collapse_split_curve_group); model level =
median group RMSE; paired gap = equally weighted mean over matched independent groups
of (model - ridge). Per-variant PER-GROUP levels and gaps are persisted so every
summary is independently recomputable from this artifact alone. This is a sensitivity
study around the core realization, not a new headline estimand.

Run: python -u src/calibration/seed_robustness.py [--resume]
Out: results/seed_robustness_anchor.json
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, warnings
from datetime import datetime, timezone
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from calibration.v5_comparison_models import MODELS, predict, ready_models, rmse_mV  # noqa: E402
from calibration.prior_utils import home_lab_prior                       # noqa: E402
from calibration.group_inference import (                                # noqa: E402
    collapse_split_curve_group, core_provenance, load_verified_core)

CANONICAL = "PIML-R(Ridge)"
SEED_OFFSETS = [0, 1013, 2027, 3041, 4057]   # offset 0 = the core realization
SKIP = {"Transformer-pre"}   # dedicated S7 eval covers it; pretrain too costly here
CHECKPOINT = ROOT / "results" / "seed_robustness_anchor.checkpoint.json"
ROWS_PATH = ROOT / "results" / "v5_category_benchmark_rows.json"
MANIFEST_PATH = ROOT / "results" / "splits_manifest.json"


def _write_json_atomic(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def main(argv=None):
    started_perf = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="resume an identity-checked checkpoint after a complete target curve")
    args = parser.parse_args(argv)
    core = load_verified_core()
    all_df, base, dev = core["all_df"], core["base"], core["dev"]
    models = [m for m in ready_models(include_si=True) if m not in SKIP]

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    anchors = [sp for sp in manifest if sp["regime"] == "anchor"]
    core_rows = json.loads(ROWS_PATH.read_text(encoding="utf-8"))
    core_anchor = {(x["model"], x["system"], x["config"]): x["rmse_mV"]
                   for x in core_rows if x["regime"] == "anchor"}

    # curves in manifest order, with the CORE split indices and hash seed per curve
    configs = []
    for sp in anchors:
        system, cfg = str(sp["system"]), str(sp["config"])
        cdf = dev[(dev["source"] == system) & (dev["config"] == cfg)]
        cs = cdf.sort_values("J_Acm2").reset_index(drop=True)
        groups = cs["curve_group"].astype(str).unique()
        if len(groups) != 1:
            raise RuntimeError(f"{system}|{cfg} maps to {len(groups)} curve groups")
        tr = cs.iloc[list(sp["train_idx"])].reset_index(drop=True)
        te = cs.iloc[list(sp["test_idx"])].reset_index(drop=True)
        configs.append((system, cfg, str(groups[0]), (tr, te),
                        home_lab_prior(all_df, base, system, cfg), int(sp["seed"])))
    n_groups = len({(s, g) for s, _, g, _, _, _ in configs})
    print(f"anchor curves: {len(configs)} | groups: {n_groups} | "
          f"models: {len(models)} | seed offsets: {SEED_OFFSETS}")

    # rmse[model][offset][curve_i]
    rmse = {m: {o: [np.nan] * len(configs) for o in SEED_OFFSETS} for m in models}
    identity = {
        "core_run_fingerprint": core["doc"]["run_fingerprint"],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "models": models,
        "seed_offsets": SEED_OFFSETS,
        "curves": [[s, c, g, seed] for s, c, g, _split, _p, seed in configs],
    }
    start_curve = 0
    if args.resume and CHECKPOINT.exists():
        checkpoint = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        if checkpoint.get("identity") != json.loads(json.dumps(identity)):
            raise RuntimeError("seed-robustness checkpoint identity mismatch; refuse stale resume")
        start_curve = int(checkpoint.get("completed_curves", 0))
        if not 0 <= start_curve <= len(configs):
            raise RuntimeError("seed-robustness checkpoint has invalid completed_curves")
        stored = checkpoint.get("rmse", {})
        for m in models:
            for o in SEED_OFFSETS:
                values = stored.get(m, {}).get(str(o))
                if not isinstance(values, list) or len(values) != len(configs):
                    raise RuntimeError("seed-robustness checkpoint dimensions are inconsistent")
                rmse[m][o] = [float("nan") if v is None else float(v) for v in values]
        print(f"resuming identity-checked checkpoint at curve {start_curve}/{len(configs)}")
    elif CHECKPOINT.exists():
        raise RuntimeError(f"checkpoint exists at {CHECKPOINT}; pass --resume or archive it explicitly")

    for ci, (system, cfg, curve_group, (tr, te), p, core_seed) in enumerate(configs):
        if ci < start_curve:
            continue
        y = te["V_cell_V"].values
        for o in SEED_OFFSETS:
            for m in models:
                try:
                    r = rmse_mV(predict(m, tr, te, p, seed=core_seed + o), y)
                except Exception:
                    r = float("nan")
                rmse[m][o][ci] = r
        _write_json_atomic(CHECKPOINT, {
            "identity": identity,
            "completed_curves": ci + 1,
            "rmse": {m: {str(o): [None if not np.isfinite(v) else float(v)
                                    for v in rmse[m][o]]
                         for o in SEED_OFFSETS}
                     for m in models},
        })
        if (ci + 1) % 5 == 0:
            print(f"  ...{ci+1}/{len(configs)} curves", flush=True)

    # ---- bit-identity gate: offset 0 must reproduce the stored core anchor rows ----
    diffs = []
    for ci, (system, cfg, _g, _sp, _p, _seed) in enumerate(configs):
        for m in models:
            stored = core_anchor.get((m, system, cfg))
            got = rmse[m][0][ci]
            got_r = None if not np.isfinite(got) else round(float(got), 3)
            if stored != got_r:
                diffs.append({"model": m, "system": system, "config": cfg,
                              "core": stored, "recomputed": got_r})
    bit_identical = len(diffs) == 0
    if not bit_identical:
        print(f"BIT-IDENTITY FAILURE: {len(diffs)} diffs (first: {diffs[0]})", flush=True)

    out = {"provenance": {**core_provenance(core["doc"]),
                           "analysis_script_path": "src/calibration/seed_robustness.py",
                           "analysis_script_sha256": identity["script_sha256"],
                           "splits_manifest_path": "results/splits_manifest.json",
                           "core_rows_path": "results/v5_category_benchmark_rows.json"},
           "purpose": ("core-anchored seed-perturbation study of the anchor (K=3) regime: "
                       "variant 0 uses the exact per-split manifest hash seeds of the core "
                       "benchmark and must reproduce its anchor rows bit-identically; the four "
                       "nonzero offsets quantify stochastic-learner sensitivity around that "
                       "published realization. Sensitivity study, not a new headline estimand."),
           "seeding_protocol": ("fit seed = manifest split seed + offset; offsets "
                                f"{SEED_OFFSETS}; NN families keep internal 5-member "
                                "ensembling (seed+s) exactly as in the core"),
           "regime": "anchor", "prior": "OEDI home-lab frozen (in-home group-LOCO)",
           "excluded_models": sorted(SKIP),
           "exclusion_note": ("Transformer-pre only is excluded because synthetic pretraining has "
                              "a dedicated evaluation; Transformer-nopt is included"),
           "analysis_unit": ("source-qualified curve_group after real-curve collapse, evaluated "
                             "separately for each seed-offset variant"),
           "model_level_estimand": ("median configuration-group RMSE within each variant, "
                                    "summarized by mean and sample SD across the five variants; "
                                    "variant 0 is the core realization"),
           "contrast_estimand": ("mean matched configuration-group RMSE gap versus PIML-R(Ridge) "
                                  "within each variant, summarized across the five variants"),
           "n_curves": len(configs), "n_configuration_groups": n_groups,
           "n_configs": n_groups, "seed_offsets": SEED_OFFSETS, "canonical": CANONICAL,
           "bit_identity_offset0_vs_core": {"identical": bit_identical, "n_diffs": len(diffs),
                                             "diffs_preview": diffs[:5]},
           "models": {}, "per_variant_group_levels": {}}

    group_by_model_offset = {}
    for o in SEED_OFFSETS:
        nested = []
        for ci, (system, cfg, curve_group, _split, _p, _seed) in enumerate(configs):
            for m in models:
                nested.append({"offset": o, "model": m, "source": system, "config": cfg,
                               "curve_group": curve_group, "value": rmse[m][o][ci]})
        _curve, groups = collapse_split_curve_group(
            nested, value_key="value", strata_keys=("offset", "model"))
        for key, value in groups.items():
            offset, model, source, group = key
            group_by_model_offset.setdefault((model, offset), {})[(source, group)] = value

    # persist per-variant per-group levels and ridge gaps (independent recomputability)
    for o in SEED_OFFSETS:
        ref = group_by_model_offset.get((CANONICAL, o), {})
        variant = {}
        for m in models:
            gm = group_by_model_offset.get((m, o), {})
            variant[m] = {
                "group_levels_mV": {f"{k[0]}|{k[1]}": round(float(v), 6)
                                     for k, v in sorted(gm.items())},
                "per_group_gap_vs_ridge_mV": ({f"{k[0]}|{k[1]}": round(float(gm[k] - ref[k]), 6)
                                                for k in sorted(set(gm).intersection(ref))}
                                               if m != CANONICAL else None),
            }
        out["per_variant_group_levels"][str(o)] = variant

    # per-variant headline (median over groups) and paired gap vs Ridge
    for m in models:
        headline_per_variant = [float(np.median(list(group_by_model_offset.get((m, o), {}).values())))
                                if group_by_model_offset.get((m, o)) else float("nan")
                                for o in SEED_OFFSETS]
        gap_per_variant = []
        for o in SEED_OFFSETS:
            gm = group_by_model_offset.get((m, o), {})
            gr = group_by_model_offset.get((CANONICAL, o), {})
            common = sorted(set(gm).intersection(gr))
            gaps = [gm[key] - gr[key] for key in common]
            gap_per_variant.append(float(np.mean(gaps)) if gaps else float("nan"))
        hp = np.array(headline_per_variant, float); gp = np.array(gap_per_variant, float)
        signs = gp[np.isfinite(gp)]
        out["models"][m] = {
            "strategy": MODELS[m]["strategy"],
            "core_realization_mV": round(float(hp[0]), 3) if np.isfinite(hp[0]) else None,
            "rmse_mean_mV": round(float(np.nanmean(hp)), 2),
            "rmse_variant_sd_mV": round(float(np.nanstd(hp, ddof=1)) if np.isfinite(hp).sum() > 1 else 0.0, 3),
            "rmse_per_variant": [round(float(x), 2) for x in hp],
            "gap_vs_ridge_core_mV": (round(float(gp[0]), 3)
                                      if m != CANONICAL and np.isfinite(gp[0]) else None),
            "gap_vs_ridge_mean_mV": round(float(np.nanmean(gp)), 2) if m != CANONICAL else None,
            "gap_vs_ridge_variant_sd_mV": (round(float(np.nanstd(gp, ddof=1))
                                                  if np.isfinite(gp).sum() > 1 else 0.0, 3)
                                            if m != CANONICAL else None),
            "gap_sign_stable": (bool(np.all(signs > 0)) or bool(np.all(signs < 0))
                                 if m != CANONICAL and signs.size else None),
            "deterministic": bool(round(float(np.nanstd(hp)), 4) == 0.0),
        }

    out["timing"] = {
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(float(time.perf_counter() - started_perf), 3),
    }
    out_path = ROOT / "results" / "seed_robustness_anchor.json"
    _write_json_atomic(out_path, out)
    CHECKPOINT.unlink(missing_ok=True)

    print(f"\nbit-identity offset0 vs core: {bit_identical} ({len(diffs)} diffs)")
    print(f"{'model':32s} {'core':>8s} {'mean+-sd':>18s} {'gap mean+-sd':>18s} stable")
    for m in models:
        s = out["models"][m]
        core_v = s["core_realization_mV"]
        gap = (f"{s['gap_vs_ridge_mean_mV']:+8.2f}+-{s['gap_vs_ridge_variant_sd_mV']:.3f}"
               if m != CANONICAL else "           (ref)")
        print(f"{m:32s} {core_v if core_v is not None else float('nan'):8.2f} "
              f"{s['rmse_mean_mV']:9.2f}+-{s['rmse_variant_sd_mV']:.3f} "
              f"{gap:>18s} {s['gap_sign_stable']}")
    print(f"\nsaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
