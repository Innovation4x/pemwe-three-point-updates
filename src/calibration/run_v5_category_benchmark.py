"""
v5 category benchmark harness (S0-S7 adaptation strategies).

Common-work priority-1 (Doc 2 §3.0): one harness that
  (1) builds a SHARED split manifest (deterministic, all models see identical splits),
  (2) runs every ready model in the v5_comparison_models registry across the three
      regimes (Interpolation / Extrapolation / Few-shot) on the DEV measured set
      (OEDI + UCT + Charles; ARIES held out as L4 lockbox),
  (3) computes V_cell RMSE [mV] per split and aggregates per (regime, model) with a
      config-cluster bootstrap 95% CI of the gap vs the reference (null) adapter
      PIML-R(Ridge) -- the simplest in-class learner, NOT a proposed model
      (capacity is tested against it; nothing robustly beats it = structure>>capacity).

Deterministic split seed (Doc 2 §3.0): hash(system|config|regime|rep) via md5 (stable
across runs), so the manifest is reproducible and every model uses the same indices.

Regimes (per config curve, sorted by J):
  - anchor   (Interp/spanning): train = 2 lowest-J + highest measured J
                                      (index n-1 after sorting, not fixed 3.0 A/cm2) ; test = rest
  - random_K3 (Interp):         train = 3 random points (<=REPS repeats) ; test = rest
  - low2_only (Extrap):         train = 2 lowest-J ; test = J>=1.5

Outputs: results/splits_manifest.json , results/v5_category_benchmark.json
"""
from __future__ import annotations
import argparse, hashlib, json, sys, warnings, itertools, platform
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from calibration.loso_test import load_all_sources  # noqa: E402
from calibration.step3_multi_lit_external import load_base_params, fit_split_prior  # noqa: E402
from calibration.v5_comparison_models import MODELS, predict, ready_models, rmse_mV  # noqa: E402
from calibration.prior_utils import home_lab_prior  # noqa: E402
from calibration.oedi_preprocessing import validate_canonical_oedi  # noqa: E402

DEV = ["OEDI_8567", "UCT_Prague_2024", "CharlesU_2024"]   # ARIES (NREL_MC250) = L4 lockbox, excluded
CANONICAL = "PIML-R(Ridge)"   # gap reference = simplest in-class (null) adapter; NOT a proposed model (capacity tested against it). Var name retained for compatibility.

# Physics-placement categories: WHERE the physics-based model enters the predictor. These pool the
# adaptation strategies S0-S7, and are not one-to-one with them: the physics-based model itself is
# split across S0/S1 (frozen, recalibrated) and the data-only family across S5/S7 (with/without a
# Transformer). Category membership is a design choice, not a sample, so the category aggregate is
# a secondary descriptive-inferential summary and is Holm-corrected within its own family of six.
LOCKBOX_PROVENANCE_NOTE = (
    "NREL_MC250 is the primary 10-point NLR 305 / DOI 10.7799/3007835 Simulated Wind MC250 "
    "characterization profile. The NLR 306 / DOI 10.7799/3007836 Simulated Wave sidecar "
    "duplicates the J/V curve and is SI/ED corroboration only, nominal n=2 but effectively n=1.")

PLACEMENT = {
    "C1": ("Physics-based model", ["S0", "S1"]),
    "C2": ("Physics-residual", ["S2"]),
    "C3": ("Physics-loss", ["S3"]),
    "C4": ("Feature reuse", ["S4"]),
    "C5": ("Data-only", ["S5", "S7"]),
    "C6": ("Classical empirical", ["S6"]),
}
SOURCE_PROVENANCE = {
    "OEDI_8567": {"input_path": "data/experimental/oedi_8567/BOT_Data.xlsx",
                  "raw_source_path": "data/experimental/oedi_8567/BOT_Data.xlsx",
                  "legacy_derivative_path": "gpt-test/oedi_operational_config_labeled.csv",
                  "source_provenance_type": "measured/source-data raw workbook; nominal-current canonicalization",
                  "role": "B1 DEV/home prior; 12 real A/B curves nested in 7 group-LOCO clusters"},
    "UCT_Prague_2024": {"input_path": "data/external/uct_prague_wse2_polarization.json",
                        "raw_source_path": "data/external/uct_prague_wse2/",
                        "source_provenance_type": "measured/source-data curated JSON",
                        "role": "B2 DEV cross-vendor target"},
    "CharlesU_2024": {"input_path": "data/external/charlesu_ti_iro2_polarization.json",
                      "raw_source_path": "data/external/zenodo_14545131_ti_iro2/",
                      "source_provenance_type": "measured/source-data curated JSON",
                      "role": "B3 DEV cross-vendor target and TiN OOD example"},
    "NREL_MC250": {"input_path": "data/external/nrel_aries_mc250_polarization.json",
                   "raw_source_path": "data/external/aries_nrel_mc250/characterization_200.csv",
                   "source_provenance_type": "measured/source-data field target",
                   "role": "B4 lockbox/cross-condition target; excluded from DEV splits"},
}


def _sha256(path):
    p = ROOT / path
    if not p.exists() or p.is_dir():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_fingerprint(dev, base, models, reps):
    """Hash every value and implementation surface that can change fitted rows.

    A split manifest alone is insufficient: the same labels/indices can point to
    changed voltages or a regenerated source prior.  The checkpoint therefore
    binds to canonical data values, base parameters, the model roster/protocol,
    and the directly imported implementation files.
    """
    cols = ["source", "config", "curve_group", "T_K", "P_bar", "J_Acm2", "V_cell_V"]
    ordered = dev[cols].sort_values(["source", "config", "J_Acm2"]).reset_index(drop=True)
    data_rows = []
    for row in ordered.to_dict(orient="records"):
        data_rows.append({
            "source": str(row["source"]), "config": str(row["config"]),
            "curve_group": str(row["curve_group"]),
            "T_K": float(row["T_K"]), "P_bar": float(row["P_bar"]),
            "J_Acm2": float(row["J_Acm2"]), "V_cell_V": float(row["V_cell_V"]),
        })
    code_paths = [
        "src/calibration/run_v5_category_benchmark.py",
        "src/calibration/loso_test.py",
        "src/calibration/oedi_preprocessing.py",
        "src/calibration/prior_utils.py",
        "src/calibration/step3_multi_lit_external.py",
        "src/calibration/v5_comparison_models.py",
        "src/calibration/pem_model.py",
        "src/extra_exp/models.py",
        "src/calibration/soft_pinn_fewshot.py",
        "src/calibration/transformer_fewshot.py",
        "src/extra_exp/data_loader.py",
    ]
    transformer_inputs = [
        "data/matlab_hifi/matlab_calibrated_20260527_001139.csv",
        "data/nrel_bulk/nrel_calibrated_20260527_001437.csv",
        "data/python_bv/bv_calibrated_20260527_001636.csv",
    ]
    packages = {}
    for package in ("numpy", "scipy", "scikit-learn", "torch", "xgboost"):
        try:
            packages[package] = package_version(package)
        except PackageNotFoundError:
            packages[package] = None
    runtime = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "torch_cuda_version": torch.version.cuda,
        "device": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
    }
    payload = {
        "canonical_data": data_rows,
        "base_parameters": {k: float(v) for k, v in sorted(base.items())},
        "models": list(models),
        "reps": int(reps),
        "code_sha256": {path: _sha256(path) for path in code_paths},
        "transformer_input_sha256": {path: _sha256(path) for path in transformer_inputs},
        "runtime": runtime,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    summary = {
        "sha256": digest,
        "n_canonical_rows": len(data_rows),
        "base_parameters": payload["base_parameters"],
        "models": payload["models"],
        "reps": payload["reps"],
        "code_sha256": payload["code_sha256"],
        "transformer_input_sha256": payload["transformer_input_sha256"],
        "runtime": payload["runtime"],
    }
    return digest, summary


def _seed(system, config, regime, rep):
    h = hashlib.md5(f"{system}|{config}|{regime}|{rep}".encode()).hexdigest()
    return int(h, 16) % (2 ** 31)


def gen_splits(cdf, system, config, reps):
    """Return list of dicts: {regime, rep, seed, train_idx, test_idx} for one config curve."""
    cdf = cdf.sort_values("J_Acm2").reset_index(drop=True)
    n = len(cdf)
    J = cdf["J_Acm2"].values
    if np.unique(np.round(J.astype(float), 10)).size != n:
        raise ValueError(
            f"{system}|{config} contains repeated current set points; "
            "aggregate replicates before generating point-count splits")
    out = []
    if n < 5:
        return out
    low = [i for i in range(n) if J[i] <= 1.0]
    # anchor: 2 lowest-J + highest measured J (n-1 after sorting; not fixed 3.0 A/cm2)
    if len(low) >= 2:
        tr = [low[0], low[1], n - 1]
        te = [i for i in range(n) if i not in tr]
        if te:
            out.append({"regime": "anchor", "rep": 0, "seed": _seed(system, config, "anchor", 0),
                        "train_idx": tr, "test_idx": te})
    # low2_only: 2 lowest-J -> predict J>=1.5
    if len(low) >= 2:
        tr = [low[0], low[1]]
        te = [i for i in range(n) if J[i] >= 1.5]
        if te:
            out.append({"regime": "low2_only", "rep": 0, "seed": _seed(system, config, "low2_only", 0),
                        "train_idx": tr, "test_idx": te})
    # random_K3: up to `reps` random triples (deterministic)
    combos = list(itertools.combinations(range(n), 3))
    s0 = _seed(system, config, "random_K3", 0)
    rng = np.random.default_rng(s0)
    if len(combos) > reps:
        idx = rng.choice(len(combos), size=reps, replace=False)
        combos = [combos[i] for i in idx]
    for r, tr in enumerate(combos):
        tr = list(tr)
        te = [i for i in range(n) if i not in tr]
        if te:
            out.append({"regime": "random_K3", "rep": r, "seed": _seed(system, config, "random_K3", r),
                        "train_idx": tr, "test_idx": te})
    return out


def cluster_bootstrap_gap(per_group_gap, n_boot=10000, seed=0):
    """Bootstrap equally weighted independent-group gaps.

    OEDI A/B outcomes are median-collapsed within their shared configuration
    group before this function is called; other sources currently have one
    curve per group.
    """
    arr = np.array([g for g in per_group_gap if np.isfinite(g)], float)
    if arr.size < 2:
        return {"mean_mV": round(float(arr.mean()), 2) if arr.size else None, "ci": None, "p": None, "cohen_d": None, "n": int(arr.size)}
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(arr, arr.size, replace=True).mean() for _ in range(n_boot)])
    p = 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0)))
    sd = float(arr.std(ddof=1))
    return {"mean_mV": round(float(arr.mean()), 2),
            "ci": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
            "p": round(min(p, 1.0), 4),
            "cohen_d": round(float(arr.mean() / sd), 3) if sd > 0 else None,
            "n": int(arr.size)}


def _group_medians(rows, models, regime):
    """Collapse split -> real curve -> independent configuration group.

    The returned model levels and paired gaps weight the 18 development
    configuration groups equally.  OEDI contributes 12 measured A/B curves
    nested in seven groups; sibling curves never enter inference independently.
    """
    curve_med = {name: {} for name in models}
    curve_keys = sorted({
        (x["system"], x["config"], x.get("curve_group", x["config"]))
        for x in rows if x["regime"] == regime
    })
    for sysm, cfg, group in curve_keys:
        for name in models:
            vals = [x["rmse_mV"] for x in rows
                    if x["regime"] == regime and x["system"] == sysm and x["config"] == cfg
                    and x["model"] == name and x["rmse_mV"] is not None]
            if vals:
                curve_med[name][(sysm, cfg, group)] = float(np.median(vals))

    group_med = {name: {} for name in models}
    group_keys = sorted({(sysm, group) for sysm, _, group in curve_keys})
    for name in models:
        for sysm, group in group_keys:
            values = [value for (s, _cfg, g), value in curve_med[name].items()
                      if s == sysm and g == group]
            if values:
                group_med[name][(sysm, group)] = float(np.median(values))
    ridge_group = dict(group_med.get(CANONICAL, {}))
    return group_med, ridge_group, curve_med, group_keys


def _holm(items):
    """items: list of (key, p). Returns {key: p_holm} using step-down Holm."""
    fam = sorted([(k, p) for k, p in items if p is not None], key=lambda x: x[1])
    out, prev, m = {}, 0.0, len(fam)
    for i, (k, pv) in enumerate(fam):
        prev = min(1.0, max(prev, (m - i) * pv))
        out[k] = round(prev, 4)
    return out


def aggregate_categories(rows, models):
    """Per-(regime, physics-placement category) aggregation.

    For each independent configuration group the category is represented by the MEDIAN of its member models'
    group-level median RMSE (median, not mean, so one catastrophic member - e.g. the
    empirical fit's heavy failure tail - cannot stand in for its class), and that representative
    is compared with the ridge-residual reference on the same configuration. The paired
    per-group gaps then go through the identical configuration-group bootstrap as the
    model-level contract. The reference model is excluded from its own category (C2), so the
    residual category is not compared against a set containing itself.
    """
    strat_of = {m: MODELS[m]["strategy"] for m in models}
    agg = {}
    for regime in sorted({x["regime"] for x in rows}):
        group_med, ridge_group, _, _ = _group_medians(rows, models, regime)
        cat_out = {}
        for cid, (label, strategies) in PLACEMENT.items():
            members = [m for m in models
                       if strat_of[m] in strategies and m != CANONICAL]
            gaps = []
            for k in ridge_group:
                vals = [group_med[m][k] for m in members if k in group_med[m]]
                if vals:
                    gaps.append(float(np.median(vals)) - ridge_group[k])
            cat_out[cid] = {"label": label, "strategies": strategies, "members": members,
                            "n_members": len(members),
                            "gap_vs_ridge": cluster_bootstrap_gap(gaps)}
        holm = _holm([(cid, cat_out[cid]["gap_vs_ridge"]["p"]) for cid in cat_out])
        for cid, ph in holm.items():
            cat_out[cid]["gap_vs_ridge"]["p_holm"] = ph
        agg[regime] = cat_out
    return agg


def aggregate(rows, models):
    """Per-(regime, model) aggregation: split -> curve -> group median RMSE,
    then overall group-weighted median + gap-vs-Ridge (configuration-group bootstrap) and
    per-regime Holm across the family. Pure function of `rows`, so a
    surgical re-run of a single model can be re-aggregated with the IDENTICAL canonical code."""
    regimes = sorted({x["regime"] for x in rows})
    agg = {}
    for regime in regimes:
        group_med, ridge_group, curve_med, _ = _group_medians(rows, models, regime)
        model_out = {}
        for name in models:
            meds = list(group_med[name].values())
            overall = round(float(np.median(meds)), 2) if meds else None
            gap = [group_med[name][k] - ridge_group[k]
                   for k in group_med[name] if k in ridge_group]
            model_out[name] = {"strategy": MODELS[name]["strategy"], "overall_median_mV": overall,
                               "n_configs": len(meds), "n_configuration_groups": len(meds),
                               "n_curves": len(curve_med[name]),
                               "gap_vs_ridge": cluster_bootstrap_gap(gap)}
        holm = _holm([(nm, model_out[nm]["gap_vs_ridge"]["p"]) for nm in models if nm != CANONICAL])
        for nm, ph in holm.items():
            model_out[nm]["gap_vs_ridge"]["p_holm"] = ph
        agg[regime] = model_out
    return agg


def _reaggregate(out_dir):
    """Recompute both aggregates from the persisted rows and refresh them in the JSON.

    aggregate()/aggregate_categories() are pure functions of `rows`, so this reproduces the
    canonical numbers bit-for-bit without re-running any model.
    """
    rows = json.loads((out_dir / "v5_category_benchmark_rows.json").read_text(encoding="utf-8"))
    models = sorted({x["model"] for x in rows})
    doc_path = out_dir / "v5_category_benchmark.json"
    doc = json.loads(doc_path.read_text(encoding="utf-8"))
    before = json.dumps(doc["aggregate"], sort_keys=True)
    doc["lockbox_provenance_note"] = LOCKBOX_PROVENANCE_NOTE
    doc["aggregate"] = aggregate(rows, models)
    doc["aggregate_category"] = aggregate_categories(rows, models)
    doc["aggregate_category_note"] = (
        "Secondary summary of the model-level contract: per configuration each physics-placement "
        "category is represented by the median of its member models' per-configuration median "
        "RMSE, compared with the ridge-residual reference on the same configuration, then "
        "configuration-cluster bootstrapped. The reference is excluded from its own category. "
        "Holm correction is applied within the six categories, a separate family from the "
        "model-level Holm correction. Category membership is a design choice, not a sample.")
    doc_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    same = before == json.dumps(doc["aggregate"], sort_keys=True)
    print(f"re-aggregated from {len(rows)} rows; model-level aggregate unchanged: {same}")
    for regime, cats in doc["aggregate_category"].items():
        print(f"\n=== {regime} (physics placement) ===")
        for cid, d in sorted(cats.items(), key=lambda kv: -(kv[1]['gap_vs_ridge']['mean_mV'] or -9e9)):
            g = d["gap_vs_ridge"]
            print(f"  {cid} {d['label']:<22s} n={d['n_members']}  {g['mean_mV']:+8.1f} "
                  f"{g['ci']}  p_holm={g.get('p_holm')}")
    return same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8, help="max random_K3 repeats per config")
    ap.add_argument("--skip", nargs="*", default=[], help="model names to exclude (e.g. heavy Transformers; their authoritative numbers come from the dedicated S7 eval)")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--reaggregate", action="store_true",
                    help="skip all model fitting; recompute the aggregates from the stored rows")
    ap.add_argument("--resume", action="store_true",
                    help="resume a matching long run from the atomic checkpoint, if present")
    ap.add_argument("--checkpoint-every", type=int, default=5,
                    help="atomically checkpoint completed splits at this interval")
    args = ap.parse_args()
    if args.reaggregate:
        _reaggregate(Path(args.out))
        return

    all_df = load_all_sources()
    oedi_audit = validate_canonical_oedi(all_df)
    base = load_base_params()
    dev = all_df[all_df["source"].isin(DEV)].reset_index(drop=True)
    # EPB prior = canonical unique-curve OEDI home lab. OEDI targets use
    # group-LOCO; cross-vendor targets use all seven unique OEDI curves.
    p_rep = home_lab_prior(all_df, base, "UCT_Prague_2024", None)   # representative OEDI-all prior for the record
    skip = set(args.skip)
    models = [m for m in ready_models(include_si=True) if m not in skip]
    curve_counts = dev.groupby("source")["config"].nunique().to_dict()
    group_counts = dev.groupby("source")["curve_group"].nunique().to_dict()
    print(f"DEV curves: {curve_counts} | groups: {group_counts} | "
          f"models={len(models)} | prior=OEDI home-lab", flush=True)

    # 1) split manifest
    manifest, per_split = [], []
    for system, sdf in dev.groupby("source"):
        for config, cdf in sdf.groupby("config"):
            groups = sorted(set(cdf["curve_group"].astype(str)))
            if len(groups) != 1:
                raise AssertionError(f"target curve {system}|{config} maps to {len(groups)} groups")
            curve_group = groups[0]
            for sp in gen_splits(cdf, system, config, args.reps):
                rec = {"system": system, "config": str(config),
                       "curve_group": curve_group, **sp}
                manifest.append(rec)
                per_split.append((system, str(config), curve_group,
                                  cdf.sort_values("J_Acm2").reset_index(drop=True), sp))

    run_fingerprint, fingerprint_inputs = _run_fingerprint(dev, base, models, args.reps)

    out_dir = Path(args.out); out_dir.mkdir(exist_ok=True)
    checkpoint_path = out_dir / "v5_category_benchmark.checkpoint.json"
    if not args.resume and checkpoint_path.exists():
        checkpoint_path.unlink()

    # 2) run all models on every split
    # rows: (regime, system, config, rep, model, rmse_mV)
    rows = []
    start_split = 0
    if args.resume and checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("run_fingerprint") != run_fingerprint:
            raise RuntimeError("checkpoint fingerprint does not match current data/base/code")
        if checkpoint.get("manifest") != manifest or checkpoint.get("models") != models:
            raise RuntimeError("checkpoint does not match the current manifest/model roster")
        start_split = int(checkpoint.get("completed_splits", 0))
        if not (0 <= start_split <= len(per_split)):
            raise RuntimeError("checkpoint completed_splits is outside the manifest")
        rows = list(checkpoint.get("rows", []))
        if len(rows) != start_split * len(models):
            raise RuntimeError("checkpoint row count is inconsistent with completed_splits")
        for row_index, row in enumerate(rows):
            split_index, model_index = divmod(row_index, len(models))
            expected_split = manifest[split_index]
            expected = {
                "system": expected_split["system"],
                "config": expected_split["config"],
                "curve_group": expected_split["curve_group"],
                "regime": expected_split["regime"],
                "rep": expected_split["rep"],
                "model": models[model_index],
            }
            if any(row.get(key) != value for key, value in expected.items()):
                raise RuntimeError(
                    f"checkpoint row {row_index} does not match manifest/model order")
        print(f"resuming from split {start_split}/{len(per_split)}", flush=True)

    def save_checkpoint(completed_splits):
        payload = {"completed_splits": int(completed_splits),
                   "run_fingerprint": run_fingerprint,
                   "fingerprint_inputs": fingerprint_inputs,
                   "models": models, "manifest": manifest, "rows": rows}
        tmp = checkpoint_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(checkpoint_path)

    for si, (system, config, curve_group, cdf, sp) in enumerate(
            per_split[start_split:], start=start_split):
        tr = cdf.iloc[sp["train_idx"]].reset_index(drop=True)
        te = cdf.iloc[sp["test_idx"]].reset_index(drop=True)
        y = te["V_cell_V"].values
        p = home_lab_prior(all_df, base, system, config)
        for name in models:
            try:
                pred = predict(name, tr, te, p, seed=sp["seed"])
                r = rmse_mV(pred, y)
            except Exception:
                r = float("nan")
            rows.append({"regime": sp["regime"], "system": system, "config": config,
                         "curve_group": curve_group,
                         "rep": sp["rep"], "model": name, "strategy": MODELS[name]["strategy"],
                         "rmse_mV": None if not np.isfinite(r) else round(float(r), 3)})
        if args.checkpoint_every > 0 and ((si + 1) % args.checkpoint_every == 0):
            save_checkpoint(si + 1)
        if (si + 1) % 25 == 0:
            print(f"  ...{si + 1}/{len(per_split)} splits done", flush=True)

    if per_split and (not checkpoint_path.exists()
                      or json.loads(checkpoint_path.read_text(encoding="utf-8")).get("completed_splits") != len(per_split)):
        save_checkpoint(len(per_split))

    # 3) aggregate per (regime, model): per-config median RMSE -> overall median + gap vs Ridge,
    #    and the secondary per-(regime, physics-placement category) summary
    agg = aggregate(rows, models)
    agg_cat = aggregate_categories(rows, models)
    regimes = sorted(agg.keys())

    manifest_path = out_dir / "splits_manifest.json"
    rows_path = out_dir / "v5_category_benchmark_rows.json"
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    rows_path.write_text(json.dumps(rows), encoding="utf-8")
    source_counts = {}
    for s in DEV:
        g = dev[dev["source"] == s]
        source_counts[s] = {"n_points": int(len(g)),
                            "n_curves": int(g["config"].nunique()),
                            "n_configs": int(g["curve_group"].nunique()),
                            "n_configuration_groups": int(g["curve_group"].nunique()),
                            **SOURCE_PROVENANCE[s],
                            "input_sha256": _sha256(SOURCE_PROVENANCE[s]["input_path"])}
    (out_dir / "v5_category_benchmark.json").write_text(json.dumps(
        {"dev": DEV, "lockbox": "NREL_MC250",
         "lockbox_provenance_note": LOCKBOX_PROVENANCE_NOTE,
         "canonical": CANONICAL,
         "run_fingerprint": run_fingerprint,
         "fingerprint_inputs": fingerprint_inputs,
         "n_splits": len(per_split), "n_models": len(models),
         "prior": {k: float(v) for k, v in p_rep.items()},
         "prior_scheme": "OEDI replicate-aware frozen prior (+ in-home group-LOCO; equal total weight per configuration group)",
         "oedi_preprocessing": {
             **oedi_audit,
             "order": "identify A/B replicate -> round J to nominal 0.01 A cm-2 -> aggregate within replicate -> retain nominal 0.10-3.00 A cm-2",
             "replicates": "real A/B polarization curves retained separately and nested in configuration groups",
             "bit_identical_twin": "Slot 30wt% 2.08 mL min-1 duplicate worksheet removed; canonical Gravure 30wt% A and B retained",
             "in_home_exclusion": "entire canonical configuration group, including every A/B sibling",
             "inference_unit": "configuration group; replicate-curve outcomes median-collapsed within group",
         },
         "provenance": {
             "source_systems": source_counts,
             "lockbox_metadata": {**SOURCE_PROVENANCE["NREL_MC250"],
                                  "input_sha256": _sha256(SOURCE_PROVENANCE["NREL_MC250"]["input_path"]),
                                  "dev_split_role": "excluded from v5_category_benchmark_rows and splits_manifest"},
             "split_manifest_path": "results/splits_manifest.json",
             "split_manifest_sha256": _sha256(str(manifest_path.relative_to(ROOT)).replace("\\", "/")),
             "rows_path": "results/v5_category_benchmark_rows.json",
             "rows_sha256": _sha256(str(rows_path.relative_to(ROOT)).replace("\\", "/")),
             "split_protocol": "per config sorted by J; anchor=two lowest-J + highest measured J (train_idx n-1 after sorting; not fixed closest-to-3.0 A/cm2), low2_only=two lowest-J with J>=1.5 held out, random_K3 deterministic md5 seeds",
              "schema_note": "rows and splits_manifest are list-shaped and carry both real curve config and independent curve_group; hashes are stored here.",
         },
         "aggregate": agg,
         "aggregate_category": agg_cat,
          "aggregate_category_note": (
              "Secondary summary of the model-level contract: per independent configuration group each "
              "physics-placement category is represented by the median of its member models' "
              "group-level median RMSE after within-group replicate collapse, compared with the "
              "ridge-residual reference on the same group, then group-cluster bootstrapped. The reference is "
             "excluded from its own category. Holm correction is applied within the six "
              "categories, a separate family from the model-level Holm correction. Category "
              "membership is a design choice, not a sample.")}, indent=2), encoding="utf-8")
    checkpoint_path.unlink(missing_ok=True)

    # 4) print summary
    print(f"\nsplits={len(per_split)}  saved manifest + v5_category_benchmark.json")
    for regime in regimes:
        print(f"\n=== {regime} ===  (median RMSE mV | gap vs PIML-R(Ridge) [CI], p)")
        ranked = sorted(agg[regime].items(),
                        key=lambda kv: (kv[1]["overall_median_mV"] is None, kv[1]["overall_median_mV"] or 9e9))
        for name, d in ranked:
            g = d["gap_vs_ridge"]
            gs = (f"{g['mean_mV']:+.1f} {g['ci']} p={g['p']} pHolm={g.get('p_holm')} d={g.get('cohen_d')}"
                  if g and g["mean_mV"] is not None else "--")
            print(f"  {name:<18s}[{d['strategy']}] {str(d['overall_median_mV']):>8s} mV  | {gs}")


if __name__ == "__main__":
    main()
