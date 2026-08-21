"""
Deterministic regenerator for the SI model-settings tables (stab:hyper, stab:hyperext).

Single auditable registry of every training/hyperparameter setting printed in the
manuscript's SI Note 8 tables, each row carrying its code provenance (file:line at
the time of extraction). PRINTS the LaTeX to stdout; the manuscript embeds the same
content inline. If any model implementation changes, re-run this script and diff.

Extraction audit (2026-07-03, three independent passes over):
  src/extra_exp/models.py                      (canonical ridge/Bayes/GP/RF/XGB/linear/MLP)
  src/calibration/v5_comparison_models.py      (registry, recal, trees/KRR/splines, clip)
  src/calibration/soft_pinn_fewshot.py         (PIML-L consistency + beta sweep)
  src/calibration/pde_pinn_fewshot.py          (PIML-L governing-relation residual)
  src/calibration/transformer_fewshot.py       (FT-Transformer, pretrain corpus)
  src/calibration/source_pretrain.py           (six source-pretrained baselines)
  src/calibration/run_source_access_ledger.py  (source-pooled op)
  src/calibration/capacity_deconfound.py       (capacity ladder)
  src/calibration/n_sweep_headrule.py          (K sweep)
  src/calibration/run_residual_dim_ladder.py   (residual-dimension ladder)

Environment (pinned): Python 3.10.18, scikit-learn 1.7.1, SciPy 1.15.3, NumPy 2.0.1,
PyTorch 2.5.1, XGBoost 3.2.0.

Known code-comment discrepancies resolved in favour of executed code:
  - pde_pinn_fewshot.py docstring says "4x128 GELU"; executed defaults are 3 layers x 64
    hidden (function signature line ~72). Table cites 3x64.
  - Transformer: the manuscript's benchmark numbers are the REGISTRY run (n_seeds=5;
    checked against results/v5_category_benchmark.json aggregates and stored rows).
    The dedicated S7 side-evaluation (N_SEEDS=3, unclipped) appears nowhere in the
    manuscript. Table cites 5 seeds; the historical "three seeds" manuscript wording
    was corrected accordingly (adversarial verification, 2026-07-03).
  - np.interp does not extrapolate (holds end values); only PCHIP/CubicSpline do.
  - n_sweep K=2 uses the two lowest-J points ONLY (no high-J point).
  - Benchmark fits receive per-split md5 hash seeds; registry default seed 42 is used
    by the sweep/diagnostic evaluations only.
"""

# (model, family, settings, seeds/ensemble, provenance)
ROWS_BENCH = [
    ("Frozen model (zero-shot)", "S0", "no target-side free parameters", "--",
     "v5_comparison_models.py:53"),
    ("Recalibrated model", "S1",
     r"SciPy \texttt{least\_squares}; refits (contact resistance, $\log_{10}$ anodic-exchange-current scale); bounds $[0,0.5]\,\Omega\,$cm$^2$, $\pm1$ decade; start (calibrated $R$, $0$); max.\ 200 evaluations; falls back to start values on solver failure",
     "deterministic", "v5_comparison_models.py:79-84"),
    ("Ridge residual (reference)", "S2",
     r"\texttt{Ridge}($\alpha=10^{-2}$, no intercept) on per-configuration basis $[1,\,J-1.5,\,\eta_a]$; residual target",
     "deterministic", "extra_exp/models.py:94-101"),
    ("Neural residual", "S2",
     r"MLP $3\times64$, tanh; inputs $[J,T,P]$; residual target; Adam lr $10^{-3}$, weight decay $10^{-5}$; 200 epochs; batch 256; standardized $X,y$",
     "5 seeds (base$+0..4$); mean", "extra_exp/models.py:243-285"),
    ("Bayesian-ridge residual", "S2",
     r"\texttt{BayesianRidge}(no intercept), library defaults; same basis and target as the ridge residual",
     "deterministic", "extra_exp/models.py:104-110"),
    ("Gaussian-process residual (centred)", "S2",
     r"kernel RBF($1.0$)$+$White($10^{-5}$); \texttt{normalize\_y}=true; 1 restart; inputs $[J,$ config one-hot$]$; residual target",
     "random\\_state seed$+100$", "extra_exp/models.py:113-123"),
    ("Physics-mean Gaussian-process residual", "S2",
     r"identical to the centred variant except \texttt{normalize\_y}=false (zero-mean residual prior)",
     "random\\_state seed$+100$", "extra_exp/models.py:126-127"),
    ("Physics-loss (consistency)", "S3",
     r"MLP $3\times64$, tanh; loss $(1-\beta)\,\mathrm{MSE}_{\mathrm{data}}+\beta\,\mathrm{MSE}(\widehat{V}-V_{\mathrm{base}})$ at 48 collocation points (uniform $J$ over train-and-test current range, floor $0.1$\,A\,cm$^{-2}$, median $T,P$); $\beta=0.5$; Adam lr $10^{-3}$, wd $10^{-5}$; 400 epochs",
     "5 seeds; mean", "soft_pinn_fewshot.py:53-92"),
    ("Physics-loss (governing-relation residual)", "S3",
     r"two nets ($V$-net $3\times64$, $\lambda$-net $3\times64$, GELU); loss $L_{\mathrm{data}}+0.1\,L_{\mathrm{alg}}+0.05\,L_{\mathrm{diff}}$(Springer membrane ODE, autograd)$+0.1\,L_{\mathrm{bc}}$($\lambda{=}22/14$); 32 collocation points (same range rule); Adam lr $2{\times}10^{-3}$, wd $10^{-5}$; 700 epochs",
     "3 seeds; mean", "pde_pinn_fewshot.py:41-125"),
    ("Feature reuse (neural network)", "S4",
     r"same MLP and training as the neural residual; inputs $[J,T,P,V_{\mathrm{base}},\eta_a]$; raw-voltage target",
     "5 seeds; mean", "v5_comparison_models.py:119-129"),
    ("Feature reuse (Gaussian process)", "S4",
     r"kernel RBF($1.0$)$+$White($10^{-4}$); \texttt{normalize\_y}=true; 1 restart; inputs $[J,$ one-hot$, V_{\mathrm{base}}]$",
     "random\\_state seed", "extra_exp/models.py:133-141"),
    ("Feature reuse (kernel ridge)", "S4",
     r"\texttt{KernelRidge}(RBF, $\alpha=10^{-2}$, $\gamma$ default); standardized inputs $[J,$ one-hot$, V_{\mathrm{base}}]$",
     "deterministic", "v5_comparison_models.py:133-139"),
    ("Feature reuse (random forest)", "S4",
     r"300 trees, max depth 8; inputs $[J,$ one-hot$, V_{\mathrm{base}}]$",
     "random\\_state seed", "extra_exp/models.py:144-151"),
    ("Feature reuse (boosted trees)", "S4",
     r"XGBoost: 300 trees, max depth 3, lr $0.03$, hist method; inputs $[J,$ one-hot$, V_{\mathrm{base}}]$",
     "random\\_state seed", "extra_exp/models.py:154-162"),
    ("Data-only Gaussian process", "S5",
     r"as feature-reuse GP with inputs $[J]$ only",
     "random\\_state seed", "extra_exp/models.py:133-141"),
    ("Data-only extra-trees", "S5",
     r"500 trees, unlimited depth; inputs $[J,$ one-hot$]$",
     "random\\_state seed", "v5_comparison_models.py:155-162"),
    ("Data-only linear", "S5",
     r"ordinary least squares on $[J]$",
     "deterministic", "extra_exp/models.py:165-168"),
    ("Data-only neural network", "S5",
     r"same MLP and training as the neural residual; inputs $[J,T,P]$; raw-voltage target",
     "5 seeds; mean", "v5_comparison_models.py:167-178"),
    ("Empirical Tafel--ohmic fit", "S6",
     r"least squares $V=A+B_{\mathrm{eff}}\log_{10}(J/J_{\mathrm{ref}})+R_{\mathrm{eff}}J$, $J_{\mathrm{ref}}=1$ A cm$^{-2}$; the three fitted coefficients are reduced regression coefficients, not a physical decomposition; duplicate currents averaged; requires $\geq3$ distinct currents (else undefined)",
     "deterministic", "v5_comparison_models.py:184-198"),
    ("Piecewise-linear / monotone / cubic interpolation", "S6",
     r"\texttt{np.interp} / \texttt{PchipInterpolator} / \texttt{CubicSpline} (falls back to monotone below 4 points); duplicate currents averaged; monotone and cubic splines extrapolate, piecewise-linear holds end values",
     "deterministic", "v5_comparison_models.py:184-216"),
    ("Backbone-free linear ridge", "S6",
     r"\texttt{Ridge}($\alpha=1.0$) on raw $[J]$ (no physics term)",
     "deterministic", "v5_comparison_models.py:218-222"),
    ("Transformer (with / without synthetic pretraining)", "S7",
     r"feature-tokenizer Transformer: $d_{\mathrm{model}}{=}64$, 4 layers, 8 heads, FF 128, GELU; dropout 0.1 (pretraining) / 0.0 (fitting); pretraining on a 3000-sample synthetic pool, 40 epochs, lr $10^{-3}$, batch 256; target fit 300 epochs, lr $3{\times}10^{-4}$ (pretrained) or 400 epochs, lr $10^{-3}$ (from scratch); Adam wd $10^{-5}$; pretraining seeds $100+s$, pool subsample seed 7; untuned",
     "5 seeds; mean", "transformer_fewshot.py:47-185; v5_comparison_models.py:236-242"),
]

ROWS_EXT = [
    ("Source pretraining (networks)",
     r"200 epochs, lr $10^{-3}$, batch 256, wd $10^{-5}$ (budget-matched to the from-scratch networks); measured-data loss and scalers use equal total weight per calibration-source configuration group; pretrain seeds $100+s$",
     "source_pretrain.py:59-69,154-164"),
    ("Linear probe (LP)",
     r"body frozen; \texttt{Ridge}($\alpha=10^{-2}$, with intercept) head on penultimate features",
     "source_pretrain.py:65,203"),
    ("Weight-regularized full fine-tune (FT)",
     r"300 epochs, lr $3{\times}10^{-4}$, full batch, Adam wd $10^{-5}$; loss $+\,\lambda\lVert\theta-\theta_0\rVert_2^2$, $\lambda\in\{0,0.01,0.1,1,10\}$ selected on a deterministic source-only held-out configuration group (widest nominal-current support; all A/B siblings excluded); fallback $0.1$",
     "source_pretrain.py:63,66,209-215,313-400"),
    ("Source-conditioned / pooled Gaussian process",
     r"conditioned: kernel fit on an equal-group source mean curve then frozen for the $K$ points; pooled: same kernel spec fit on that group-balanced source curve$\,\cup\,K$",
     "source_pretrain.py:406-426"),
    ("Warm-started empirical fit",
     r"$(A_K^{\!\top}A_K+\mu I)\theta=A_K^{\!\top}y_K+\mu\theta_{\mathrm{src}}$, $\mu\in\{0,0.1,1,10\}$ on the same source holdout; fallback $1.0$",
     "source_pretrain.py:67,429-485"),
    ("Source-pooled (ledger)",
     r"the identical registry model retrained on equal-size configuration-group source rows$\,\cup\,K$; no setting changes; per-split manifest seeds",
     "run_source_access_ledger.py:104-148"),
    ("Capacity ladder",
     r"neural rungs $1{\times}8$, $2{\times}16$, $2{\times}64$, $3{\times}64$, $3{\times}128$ (identical training); degree-4 polynomial ridge, $\alpha\in\{10^{2},1,10^{-2},10^{-4},10^{-6}\}$; RBF kernel ridge ($\gamma=1$), $\alpha\in\{10,1,10^{-1},10^{-3},10^{-5}\}$; residual placement throughout; split-to-curve-to-configuration-group inference",
     "capacity_deconfound.py:46-183"),
    ("Physics-loss weight sweep",
     r"$\beta\in\{0,0.3,0.5,0.7,0.9,1.0\}$, 3 seeds per weight; best weight per configuration",
     "soft_pinn_fewshot.py:127-151"),
    ("Point-count sweep",
     r"$K\in\{2,3,4,5,6,8,10,12\}$; $K=2$: two lowest-$J$ points ONLY and score $J\geq1.5$\,A\,cm$^{-2}$ as in the core extrapolation regime; $K\geq3$: two lowest-$J$ $+$ highest-$J$ $+$ $(K-3)$ evenly spaced interior points, score the remainder; practical tie = $|$gap$|\leq5$\,mV with configuration-group bootstrap CI covering zero; exact group sign-flip tests Holm-corrected across $K$",
     "n_sweep_headrule.py:34-181"),
    ("Residual-dimension ladder",
     r"bases $\{1\}$, $\{J-1.5\}$, $\{1,J-1.5\}$, $\{1,J-1.5,\ln J\}$; \texttt{Ridge}($\alpha=10^{-2}$, no intercept); identical splits, clip and statistics",
     "run_residual_dim_ladder.py:49-87"),
]

SHARED = (r"Shared elements: every prediction is clipped to $[0.5,3.5]$\,V before scoring; "
          r"in the benchmark every fit receives its split's deterministic hash seed and "
          r"ensemble member $s$ uses seed$+s$ (registry default seed 42 = sweep/diagnostic "
          r"evaluations only); unlisted parameters are library defaults "
          r"at the pinned versions (Python 3.10.18, scikit-learn 1.7.1, SciPy 1.15.3, "
          r"NumPy 2.0.1, PyTorch 2.5.1, XGBoost 3.2.0). $\eta_a$ denotes the fixed model's "
          r"anodic overpotential; one-hot refers to the per-configuration indicator basis.")


def main():
    print("% ---- stab:hyper (25 benchmark models) ----")
    for m, s, cfg, seeds, prov in ROWS_BENCH:
        print(f"{m} & {cfg} & {seeds} \\\\  % {s}; {prov}")
    print("\n% ---- stab:hyperext (source-access + sweeps) ----")
    for m, cfg, prov in ROWS_EXT:
        print(f"{m} & {cfg} \\\\  % {prov}")
    print("\n% shared footer:\n% " + SHARED)


if __name__ == "__main__":
    main()
