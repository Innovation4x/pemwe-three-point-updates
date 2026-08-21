"""
Home-lab (OEDI) frozen EPB prior for the S0-S7 few-shot adaptation axis.

Protocol fidelity: the EPB is calibrated ONCE on the home lab (OEDI 8567), frozen, and then
adapted to a NEW lab (UCT / Charles) from K few-shot points. So:
  - cross-vendor targets (UCT, Charles): prior = OEDI-only, so the target source is disjoint
    from the direct calibration rows and from the upstream OEDI reference.
  - OEDI's own target curves (in-home adaptation): prior = canonical OEDI MINUS the complete
    target curve group (group-LOCO) at the direct-refit level. Real A/B curves are retained but
    receive equal total weight at the configuration-group level; the bit-identical worksheet is
    represented once. The refit is nevertheless initialized at
    and L2-regularized toward a canonical all-OEDI base reference that includes the target group;
    these folds therefore remain diagnostics rather than strictly upstream-independent tests.

This replaces the earlier DEV-3-pooled prior fit (which folded UCT+Charles measured points into
V_base, giving prior/eval overlap and optimistic absolute few-shot RMSE). Using OEDI-only also
makes the new S0-S7 numbers prior-consistent with the v5 cross-lab headline (also OEDI-only).
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from calibration.step3_multi_lit_external import fit_split_prior  # noqa: E402
from calibration.oedi_preprocessing import (  # noqa: E402
    HOME, canonical_oedi_fingerprint, prepare_oedi_prior_rows,
    resolve_curve_group)

_CACHE = {}


def clear_home_lab_prior_cache():
    """Clear cached fitted priors (useful for explicit sensitivity workflows)."""
    _CACHE.clear()


def _base_fingerprint(base):
    numeric = {str(k): float(v) for k, v in base.items()
               if isinstance(v, (int, float))}
    payload = json.dumps(numeric, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def home_lab_prior_cache_key(all_df, base, target_system, target_config):
    """Return a cache key bound to target group, base and canonical OEDI data."""
    target_group = (resolve_curve_group(all_df, target_config)
                    if target_system == HOME else None)
    return (HOME, target_group, _base_fingerprint(base),
            canonical_oedi_fingerprint(all_df))


def home_lab_prior(all_df, base, target_system, target_config):
    """EPB prior: unique OEDI curves or in-home group-LOCO.

    ``base`` is the all-OEDI initialization/regularization centre used by ``fit_split_prior``.
    The canonical refit rows preserve A/B as real replicate curves, represent the bit-identical
    twin worksheet once, and give every configuration group equal total weight. Excluding an
    in-home target removes its complete group (including its A/B sibling) from the direct fit
    rows. The upstream base centre is itself
    canonicalized but is an all-OEDI fit, so it still includes the in-home target group; this
    pathway remains explicitly separate from the direct-row group-LOCO.
    """
    if target_system == HOME:
        # ``target_config`` is replicate-specific. Resolve it through the
        # canonical frame so its A/B sibling is excluded with the whole group.
        target_group = resolve_curve_group(all_df, target_config)
    else:
        target_group = None
    key = home_lab_prior_cache_key(all_df, base, target_system, target_config)
    if key in _CACHE:
        return _CACHE[key]
    oedi = prepare_oedi_prior_rows(all_df, exclude_curve_group=target_group,
                                   equal_curve_weight=True)
    p = fit_split_prior(oedi.reset_index(drop=True), base)
    _CACHE[key] = p
    return p
