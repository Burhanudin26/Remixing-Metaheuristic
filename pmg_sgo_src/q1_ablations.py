"""Q1 Causal Ablation Suite for PMG-SGO & 4 Comparison Papers (3-Seed Parity).

Two reviewer-proof experiments (3 seeds: 42, 52, 62):
  A. Pure Optimizer Ablation on Heterogeneous Imbalance Space (Imb-Only, max_evals=200):
     PMG-SGO (Multi-Group + Patience) vs Standard SGO (Single-Group) vs Optuna (TPE)
     under identical V4 fitness F_AP+BA = 0.495*(1-AP) + 0.495*(1-BA) + 0.01*(|m|/p)
     and identical default classifier hyperparameters.
  B. Causal Fitness-Swap on 4 Reference Papers (Individual, Non-Pooled):
     Paper1_BEE_CatBoost (LogLoss -> F_AP+BA), Paper2_MA_SVM (Acc -> F_AP+BA),
     Paper3_IBSSA_Stack (Acc+Sparsity -> F_AP+BA), Paper4_SGO_RF (Acc -> F_AP+BA),
     isolating Delta_Fitness vs Delta_Imbalance+Calibration relative to Our Best PMG-SGO.
"""

from __future__ import annotations

import copy
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import average_precision_score, balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    CatBoostClassifier = None
    HAS_CATBOOST = False

from .imbalance_methods import GROUP_NAMES
from .models_and_eval import DATASETS6, DEFAULT_HPS, compute_metrics, load_dataset
from .optimizers import (
    _eval_single_candidate,
    _latin_hypercube_block,
    _make_candidate_dict,
    _sgo_acquiring_update,
    _sgo_improving_update,
    run_pmg_sgo,
)
from .paper_benchmarks import (
    SPEC_BY_ID,
    _binarize_sigmoid,
    _build_paper4_clf,
    _decode_paper1_bee_hp,
    _decode_paper4_hp,
    _predict_pos_proba,
    _safe_ros,
)
from .reporting import _df_to_markdown, _holm_bonferroni, _safe_wilcoxon
from .runner import _build_full_row, _done_keys, _load_existing_df, _upsert_rows
from .v4_controlled import BALANCE_GROUP, IMBALANCE_GROUP, SMALL_DATASETS, V4_WEIGHTS

OPT_KEY_COLS = ["optimizer", "dataset", "classifier", "seed"]
FSWAP_KEY_COLS = ["paper_model", "dataset", "seed"]
FSWAP_BASE_MODELS: Tuple[str, ...] = (
    "Paper1_BEE_CatBoost",
    "Paper2_MA_SVM",
    "Paper3_IBSSA_Stack",
    "Paper4_SGO_RF",
)
Q1_METRICS: List[str] = [
    "test_average_precision",
    "test_balanced_accuracy",
    "test_recall",
    "test_specificity",
    "test_f1",
    "test_mcc",
]
TPE_METHOD_KEYS: List[str] = [f"g{g}_s{s}" for g in range(4) for s in range(2)]


# ---------------------------------------------------------------------------
# Sub-Experiment A: Imb-Only Optimizer Ablation (PMG-SGO vs Std SGO vs Optuna)
# ---------------------------------------------------------------------------


def _eval_batch_imb(
    parallel_ctx: Any,
    workers: int,
    data: Dict[str, Any],
    clf_name: str,
    mask: np.ndarray,
    items: List[Tuple[int, int, np.ndarray]],
    hp: Dict[str, Any],
    seed: int,
    fitness_weights: Tuple[float, float, float],
) -> List[Tuple[float, float, float, Dict[str, Any]]]:
    """Evaluate a batch of (group_id, method_slot, u_imb) candidates on Imb-Only."""
    if parallel_ctx is not None and workers > 1 and len(items) > 1:
        return list(
            parallel_ctx(
                delayed(_eval_single_candidate)(
                    data, clf_name, mask, gid, mslot, u_imb, hp, seed, fitness_weights
                )
                for gid, mslot, u_imb in items
            )
        )
    return [
        _eval_single_candidate(
            data, clf_name, mask, gid, mslot, u_imb, hp, seed, fitness_weights
        )
        for gid, mslot, u_imb in items
    ]


def _decode_flat_sgo_imb(x: np.ndarray) -> Tuple[int, int, np.ndarray]:
    """Decode flat 6D vector in [0, 1]^6 into (group_id, method_slot, u_imb[4])."""
    xc = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    gid = int(np.floor(min(xc[0], 0.999999) * 4))
    mslot = int(xc[1] >= 0.5)
    return gid, mslot, xc[2:6]


def run_std_sgo_imb_only(
    data: Dict[str, Any],
    clf_name: str,
    max_evals: int = 200,
    pop_size: int = 20,
    snapshot_eval: int = 160,
    seed: int = 42,
    workers: int = 8,
    fitness_weights: Tuple[float, float, float] = V4_WEIGHTS,
) -> Dict[str, Any]:
    """Run flat single-group Standard SGO on heterogeneous 8-method imbalance space."""
    rng = np.random.default_rng(seed)
    p_feats = len(data["features"])
    all_ones_fs = np.full(p_feats, 4.0, dtype=float)
    all_ones_mask = np.ones(p_feats, dtype=bool)
    default_hp = dict(DEFAULT_HPS[clf_name])
    default_x_hp = np.full(1, 0.5, dtype=float)

    t0 = time.perf_counter()
    pop = _latin_hypercube_block(pop_size, 6, rng)
    n_evals = 0
    best_fit = math.inf
    global_champ: Dict[str, Any] | None = None
    best_at_160: Dict[str, Any] | None = None
    trace: List[float] = []

    def _record_eval(vec: np.ndarray, gid: int, mslot: int, u_imb: np.ndarray, res: Tuple[float, float, float, Dict[str, Any]]) -> None:
        nonlocal n_evals, best_fit, global_champ, best_at_160
        fit, cv_ap, cv_ba, meta = res
        n_evals += 1
        cand = _make_candidate_dict(
            gid, mslot, all_ones_fs, all_ones_mask, u_imb, default_x_hp, default_hp, fit, cv_ap, cv_ba, meta
        )
        if fit < best_fit:
            best_fit = float(fit)
            global_champ = copy.deepcopy(cand)
        if best_at_160 is None and n_evals >= snapshot_eval:
            best_at_160 = copy.deepcopy(global_champ)
        if n_evals % 20 == 0:
            trace.append(float(best_fit))

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        k0 = min(pop_size, max_evals)
        pop = pop[:k0]
        init_decoded = [_decode_flat_sgo_imb(pop[i]) for i in range(k0)]
        init_res = _eval_batch_imb(parallel_ctx, workers, data, clf_name, all_ones_mask, init_decoded, default_hp, seed, fitness_weights)
        fits = np.zeros(k0, dtype=float)
        for i, ((gid, mslot, u_imb), res) in enumerate(zip(init_decoded, init_res)):
            fits[i] = float(res[0])
            _record_eval(pop[i], gid, mslot, u_imb, res)
        gbest_x = pop[int(np.argmin(fits))].copy()

        while n_evals < max_evals:
            # Phase 1: Improving (c = 0.2)
            k_p1 = min(k0, max_evals - n_evals)
            if k_p1 <= 0:
                break
            p1_vecs = [_sgo_improving_update(pop[i], gbest_x, rng, c=0.2) for i in range(k_p1)]
            p1_dec = [_decode_flat_sgo_imb(v) for v in p1_vecs]
            p1_res = _eval_batch_imb(parallel_ctx, workers, data, clf_name, all_ones_mask, p1_dec, default_hp, seed, fitness_weights)
            for i, (vec, (gid, mslot, u_imb), res) in enumerate(zip(p1_vecs, p1_dec, p1_res)):
                _record_eval(vec, gid, mslot, u_imb, res)
                if res[0] < fits[i]:
                    fits[i] = float(res[0])
                    pop[i] = vec
                if res[0] <= best_fit:
                    gbest_x = vec.copy()

            if n_evals >= max_evals:
                break

            # Phase 2: Acquiring
            k_p2 = min(k0, max_evals - n_evals)
            if k_p2 <= 0:
                break
            p2_vecs: List[np.ndarray] = []
            for i in range(k_p2):
                peers = [idx for idx in range(k0) if idx != i]
                j = int(rng.choice(peers)) if peers else i
                p2_vecs.append(_sgo_acquiring_update(pop[i], pop[j], gbest_x, bool(fits[j] < fits[i]), rng))
            p2_dec = [_decode_flat_sgo_imb(v) for v in p2_vecs]
            p2_res = _eval_batch_imb(parallel_ctx, workers, data, clf_name, all_ones_mask, p2_dec, default_hp, seed, fitness_weights)
            for i, (vec, (gid, mslot, u_imb), res) in enumerate(zip(p2_vecs, p2_dec, p2_res)):
                _record_eval(vec, gid, mslot, u_imb, res)
                if res[0] < fits[i]:
                    fits[i] = float(res[0])
                    pop[i] = vec
                if res[0] <= best_fit:
                    gbest_x = vec.copy()
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    opt_seconds = time.perf_counter() - t0
    if not trace or (n_evals % 20 != 0):
        trace.append(float(best_fit))
    assert global_champ is not None
    if best_at_160 is None:
        best_at_160 = copy.deepcopy(global_champ)
    return {
        "global_champion": global_champ,
        "best_at_160": best_at_160,
        "n_evals": int(n_evals),
        "opt_seconds": float(opt_seconds),
        "convergence_trace": trace,
        "switch_log": [],
    }


def run_optuna_tpe_imb_only(
    data: Dict[str, Any],
    clf_name: str,
    max_evals: int = 200,
    snapshot_eval: int = 160,
    seed: int = 42,
    workers: int = 8,
    fitness_weights: Tuple[float, float, float] = V4_WEIGHTS,
) -> Dict[str, Any]:
    """Run Optuna (multivariate TPE) on conditional hierarchical 8-method imbalance space."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    p_feats = len(data["features"])
    all_ones_fs = np.full(p_feats, 4.0, dtype=float)
    all_ones_mask = np.ones(p_feats, dtype=bool)
    default_hp = dict(DEFAULT_HPS[clf_name])
    default_x_hp = np.full(1, 0.5, dtype=float)

    sampler = optuna.samplers.TPESampler(
        seed=int(seed),
        n_startup_trials=min(20, max_evals),
        multivariate=True,
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)

    t0 = time.perf_counter()
    n_evals = 0
    best_fit = math.inf
    global_champ: Dict[str, Any] | None = None
    best_at_160: Dict[str, Any] | None = None
    trace: List[float] = []

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        batch_limit = max(1, int(workers))
        while n_evals < max_evals:
            bs = min(batch_limit, max_evals - n_evals)
            trials: List[optuna.trial.Trial] = []
            items: List[Tuple[int, int, np.ndarray]] = []
            for _ in range(bs):
                tr = study.ask()
                mkey = tr.suggest_categorical("imb_method", TPE_METHOD_KEYS)
                gid = int(mkey[1])
                mslot = int(mkey[4])
                u_imb = np.array(
                    [tr.suggest_float(f"{mkey}_u{k}", 0.0, 1.0) for k in range(4)],
                    dtype=float,
                )
                trials.append(tr)
                items.append((gid, mslot, u_imb))

            results = _eval_batch_imb(
                parallel_ctx, workers, data, clf_name, all_ones_mask, items, default_hp, seed, fitness_weights
            )
            for tr, (gid, mslot, u_imb), (fit, cv_ap, cv_ba, meta) in zip(trials, items, results):
                study.tell(tr, float(fit))
                n_evals += 1
                cand = _make_candidate_dict(
                    gid, mslot, all_ones_fs, all_ones_mask, u_imb, default_x_hp, default_hp, fit, cv_ap, cv_ba, meta
                )
                if fit < best_fit:
                    best_fit = float(fit)
                    global_champ = copy.deepcopy(cand)
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(global_champ)
                if n_evals % 20 == 0:
                    trace.append(float(best_fit))
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    opt_seconds = time.perf_counter() - t0
    if not trace or (n_evals % 20 != 0):
        trace.append(float(best_fit))
    assert global_champ is not None
    if best_at_160 is None:
        best_at_160 = copy.deepcopy(global_champ)
    return {
        "global_champion": global_champ,
        "best_at_160": best_at_160,
        "n_evals": int(n_evals),
        "opt_seconds": float(opt_seconds),
        "convergence_trace": trace,
        "switch_log": [],
    }


def _preseed_pmg_sgo_imb_only(
    root: Path,
    out_csv: Path,
    out_160_csv: Path,
    classifiers: Sequence[str],
    datasets: Sequence[str],
    max_evals: int = 200,
) -> int:
    """Copy exact-budget Small-dataset seed=42 V4 Imb-Only rows into Q1 ablation CSV."""
    added = 0
    for src_name, dst_csv, is_160 in [
        ("v4_exp0_imb_only.csv", out_csv, False),
        ("v4_exp0_imb_only_at160.csv", out_160_csv, True),
    ]:
        src_p = root / src_name
        if not src_p.exists():
            continue
        src_df = _load_existing_df(src_p)
        if src_df.empty:
            continue
        sub = src_df[
            (src_df["seed"] == 42)
            & (src_df["dataset"].isin(list(datasets)))
            & (src_df["dataset"].isin(SMALL_DATASETS))
            & (src_df["classifier"].isin(list(classifiers)))
            & (src_df["n_evals"] <= max_evals)
        ].copy()
        if sub.empty:
            continue
        sub["optimizer"] = "pmg_sgo"
        sub["exp_id"] = "Q1_OPT_PMG_SGO_at160" if is_160 else "Q1_OPT_PMG_SGO"
        existing = _load_existing_df(dst_csv)
        done = _done_keys(existing, key_cols=OPT_KEY_COLS)
        to_add = [
            rec
            for rec in sub.to_dict("records")
            if ("pmg_sgo", rec["dataset"], rec["classifier"], int(rec["seed"])) not in done
        ]
        if to_add:
            _upsert_rows(dst_csv, to_add, OPT_KEY_COLS)
            if not is_160:
                added += len(to_add)
    return added


def run_imb_optimizer_ablation(
    root_dir: str | Path = ".",
    workers: int = 8,
    seeds: Sequence[int] = (42, 52, 62),
    classifiers: Sequence[str] = ("cat", "svm", "stack"),
    datasets: Sequence[str] = DATASETS6,
    optimizers: Sequence[str] = ("pmg_sgo", "std_sgo", "optuna_tpe"),
    max_evals: int = 200,
    snapshot_eval: int = 160,
) -> pd.DataFrame:
    """Run controlled Imb-Only optimizer ablation (PMG-SGO vs Standard SGO vs Optuna TPE)."""
    root = Path(root_dir)
    out_csv = root / "q1_exp1_imb_optimizer_ablation.csv"
    out_160_csv = root / "q1_exp1_imb_optimizer_ablation_at160.csv"
    ckpt_dir = root / "q1_checkpoints"
    data_dir = root / "data"

    if "pmg_sgo" in optimizers:
        n_pre = _preseed_pmg_sgo_imb_only(root, out_csv, out_160_csv, classifiers, datasets, max_evals=max_evals)
        if n_pre > 0:
            print(f"[Q1-OPT] Pre-seeded {n_pre} exact Small-dataset seed=42 rows for pmg_sgo.")

    df_main = _load_existing_df(out_csv)
    done = _done_keys(df_main, key_cols=OPT_KEY_COLS)
    total = len(optimizers) * len(seeds) * len(classifiers) * len(datasets)
    idx = 0

    for opt_name in optimizers:
        if opt_name not in {"pmg_sgo", "std_sgo", "optuna_tpe"}:
            raise ValueError(f"Unsupported optimizer: {opt_name}")
        for seed in seeds:
            for clf_name in classifiers:
                for ds_name in datasets:
                    idx += 1
                    key = (opt_name, ds_name, clf_name, int(seed))
                    if key in done:
                        print(f"[Q1-OPT {idx:3d}/{total}] SKIP (sudah ada): {opt_name:10s} | {ds_name:10s} | {clf_name:5s} | seed={seed}")
                        continue

                    print(f"[Q1-OPT {idx:3d}/{total}] RUN  : {opt_name:10s} | {ds_name:10s} | {clf_name:5s} | seed={seed} ...", flush=True)
                    data = load_dataset(ds_name, data_dir=data_dir)
                    exp_id = f"Q1_OPT_{opt_name.upper()}"
                    arch = f"q1_imb_only_{opt_name}"

                    if opt_name == "pmg_sgo":
                        eff_p = 2 if ds_name in SMALL_DATASETS else 3
                        ckpt_p = ckpt_dir / f"opt_{opt_name}_{ds_name}_{clf_name}_s{seed}.json"
                        res = run_pmg_sgo(
                            data=data,
                            clf_name=clf_name,
                            mode="imb_only",
                            n_groups=4,
                            n_per_group=5,
                            t_iter=6,
                            patience_limit=eff_p,
                            improve_eps=0.005,
                            snapshot_eval=snapshot_eval,
                            seed=int(seed),
                            workers=workers,
                            checkpoint_path=ckpt_p,
                            fitness_weights=V4_WEIGHTS,
                            max_evals=max_evals,
                        )
                        if ckpt_p.exists():
                            ckpt_p.unlink()
                    elif opt_name == "std_sgo":
                        res = run_std_sgo_imb_only(
                            data=data,
                            clf_name=clf_name,
                            max_evals=max_evals,
                            pop_size=20,
                            snapshot_eval=snapshot_eval,
                            seed=int(seed),
                            workers=workers,
                            fitness_weights=V4_WEIGHTS,
                        )
                    else:
                        res = run_optuna_tpe_imb_only(
                            data=data,
                            clf_name=clf_name,
                            max_evals=max_evals,
                            snapshot_eval=snapshot_eval,
                            seed=int(seed),
                            workers=workers,
                            fitness_weights=V4_WEIGHTS,
                        )

                    main_row = _build_full_row(
                        res["global_champion"],
                        data,
                        clf_name,
                        exp_id,
                        arch,
                        "none",
                        int(seed),
                        res["n_evals"],
                        res["opt_seconds"],
                        res["convergence_trace"],
                        res["switch_log"],
                    )
                    main_row["optimizer"] = opt_name
                    main_row["fitness_mode"] = "ap495_ba495_f01"
                    _upsert_rows(out_csv, [main_row], OPT_KEY_COLS)

                    snap_row = _build_full_row(
                        res["best_at_160"],
                        data,
                        clf_name,
                        f"{exp_id}_at160",
                        f"{arch}_at160",
                        "none",
                        int(seed),
                        min(snapshot_eval, res["n_evals"]),
                        res["opt_seconds"],
                        res["convergence_trace"],
                        res["switch_log"],
                    )
                    snap_row["optimizer"] = opt_name
                    snap_row["fitness_mode"] = "ap495_ba495_f01"
                    _upsert_rows(out_160_csv, [snap_row], OPT_KEY_COLS)
                    done.add(key)
                    print(
                        f"    DONE -> winner={main_row['imb_group']}/{main_row['imb_method']} "
                        f"| fit={main_row['best_fit']:.4f} | AP={main_row['test_average_precision']:.4f} "
                        f"BA={main_row['test_balanced_accuracy']:.4f} RecP={main_row['test_recall']:.4f} ({main_row['opt_seconds']:.1f}s)",
                        flush=True,
                    )

    return _load_existing_df(out_csv)


# ---------------------------------------------------------------------------
# Sub-Experiment B: Causal Fitness-Swap (F_AP+BA) on 4 Reference Papers
# ---------------------------------------------------------------------------


def _f_ap_ba_loss(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
    n_sel: int,
    n_tot: int,
    weights: Tuple[float, float, float] = V4_WEIGHTS,
) -> float:
    """Compute minimization loss matching PMG-SGO V4: w_ap*(1-AP) + w_ba*(1-BA) + w_f*(|m|/p)."""
    ap = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    ba = float(balanced_accuracy_score(y_true, y_pred))
    ratio = float(n_sel) / float(max(1, n_tot))
    return float(weights[0] * (1.0 - ap) + weights[1] * (1.0 - ba) + weights[2] * ratio)


def _ap_ba_grid_scorer(estimator: Any, X: np.ndarray, y: np.ndarray) -> float:
    """Version-safe sklearn scorer maximizing 0.5*AP + 0.5*BA for Paper2 Table 8 HPO."""
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=float)
    else:
        scores = _predict_pos_proba(estimator, X)
    y_pred = estimator.predict(X).astype(int)
    ap = float(average_precision_score(y, scores)) if len(np.unique(y)) > 1 else 0.0
    ba = float(balanced_accuracy_score(y, y_pred))
    return float(0.5 * ap + 0.5 * ba)


def _eval_paper1_bee_fapba(data: Dict[str, Any], u: np.ndarray, seed: int) -> float:
    """Paper 1 (CatBoost + in-fold RO) evaluated with F_AP+BA."""
    if not HAS_CATBOOST:
        raise ImportError("catboost is required for Paper1_BEE_CatBoost")
    max_depth_hi = 10 if data["name"] in SMALL_DATASETS else 8
    hp = _decode_paper1_bee_hp(u, max_depth_hi=max_depth_hi)
    X_tr, y_tr = data["trx"], data["tryy"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    oof_probs = np.zeros(len(y_tr), dtype=float)

    for f_i, (tr_i, va_i) in enumerate(skf.split(X_tr, y_tr)):
        X_f_tr, y_f_tr = _safe_ros(X_tr[tr_i], y_tr[tr_i], seed=int(seed) * 31 + f_i)
        clf = CatBoostClassifier(
            learning_rate=hp["learning_rate"],
            depth=hp["depth"],
            iterations=hp["iterations"],
            subsample=hp["subsample"],
            l2_leaf_reg=hp["l2_leaf_reg"],
            bootstrap_type="Bernoulli",
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
            random_state=int(seed) + f_i,
        )
        clf.fit(X_f_tr, y_f_tr)
        oof_probs[va_i] = _predict_pos_proba(clf, X_tr[va_i])

    oof_pred = (oof_probs >= 0.5).astype(int)
    n_tot = len(data["features"])
    return _f_ap_ba_loss(y_tr, oof_probs, oof_pred, n_tot, n_tot)


def _eval_paper2_masvm_fapba(data: Dict[str, Any], mask: np.ndarray, seed: int) -> float:
    """Paper 2 MA-SVM FS evaluated with F_AP+BA (No Imbalance, fast RBF decision_function)."""
    mask_b = np.asarray(mask, dtype=bool)
    if not np.any(mask_b):
        mask_b[0] = True
    X_sub = data["trx"][:, mask_b]
    y_tr = data["tryy"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    oof_scores = np.zeros(len(y_tr), dtype=float)
    oof_pred = np.zeros(len(y_tr), dtype=int)

    for f_i, (tr_i, va_i) in enumerate(skf.split(X_sub, y_tr)):
        clf = SVC(C=1.0, kernel="rbf", gamma="scale", probability=False, random_state=int(seed) + f_i)
        clf.fit(X_sub[tr_i], y_tr[tr_i])
        sc = np.asarray(clf.decision_function(X_sub[va_i]), dtype=float)
        oof_scores[va_i] = sc
        oof_pred[va_i] = (sc >= 0.0).astype(int)

    return _f_ap_ba_loss(y_tr, oof_scores, oof_pred, int(np.sum(mask_b)), len(data["features"]))


def _eval_paper3_ibssa_fapba(data: Dict[str, Any], mask: np.ndarray, seed: int) -> float:
    """Paper 3 IBSSA KNN(k=5) wrapper evaluated with F_AP+BA (No Imbalance)."""
    mask_b = np.asarray(mask, dtype=bool)
    if not np.any(mask_b):
        mask_b[0] = True
    X_sub = data["trx"][:, mask_b]
    y_tr = data["tryy"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    oof_probs = np.zeros(len(y_tr), dtype=float)
    oof_pred = np.zeros(len(y_tr), dtype=int)

    for _, (tr_i, va_i) in enumerate(skf.split(X_sub, y_tr)):
        k_eff = max(1, min(5, len(tr_i)))
        clf = KNeighborsClassifier(n_neighbors=k_eff, metric="euclidean", n_jobs=1)
        clf.fit(X_sub[tr_i], y_tr[tr_i])
        oof_probs[va_i] = _predict_pos_proba(clf, X_sub[va_i])
        oof_pred[va_i] = clf.predict(X_sub[va_i]).astype(int)

    return _f_ap_ba_loss(y_tr, oof_probs, oof_pred, int(np.sum(mask_b)), len(data["features"]))


def _eval_paper4_sgorf_fapba(data: Dict[str, Any], u: np.ndarray, seed: int) -> float:
    """Paper 4 SGO-RF (8D HPO) evaluated with F_AP+BA (No Imbalance)."""
    hp = _decode_paper4_hp(u, "rf", len(data["features"]))
    X_tr, y_tr = data["trx"], data["tryy"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    oof_probs = np.zeros(len(y_tr), dtype=float)
    oof_pred = np.zeros(len(y_tr), dtype=int)

    for f_i, (tr_i, va_i) in enumerate(skf.split(X_tr, y_tr)):
        clf = _build_paper4_clf("rf", hp, seed=int(seed) + f_i)
        clf.fit(X_tr[tr_i], y_tr[tr_i])
        oof_probs[va_i] = _predict_pos_proba(clf, X_tr[va_i])
        oof_pred[va_i] = clf.predict(X_tr[va_i]).astype(int)

    n_tot = len(data["features"])
    return _f_ap_ba_loss(y_tr, oof_probs, oof_pred, n_tot, n_tot)


def _run_paper1_fswap(data: Dict[str, Any], seed: int, workers: int, max_evals: int, pop_size: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    t_opt0 = time.perf_counter()
    max_depth_hi = 10 if data["name"] in SMALL_DATASETS else 8

    def _batch(pctx: Any, cands: List[np.ndarray]) -> List[float]:
        if pctx is not None and workers > 1 and len(cands) > 1:
            return list(pctx(delayed(_eval_paper1_bee_fapba)(data, v, seed) for v in cands))
        return [_eval_paper1_bee_fapba(data, v, seed) for v in cands]

    pop = _latin_hypercube_block(pop_size, 5, rng)
    n_evals = 0
    pctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if pctx is not None:
            pctx.__enter__()
        init_vecs = [pop[i] for i in range(min(pop_size, max_evals))]
        fits = np.array(_batch(pctx, init_vecs), dtype=float)
        n_evals += len(init_vecs)
        pop = pop[: len(init_vecs)]
        stagnation = np.zeros(len(pop), dtype=int)
        best_idx = int(np.argmin(fits))
        best_u = pop[best_idx].copy()
        best_fit = float(fits[best_idx])

        while n_evals < max_evals:
            order = np.argsort(fits)
            n_sites = min(4, len(pop))
            elite_n = min(2, n_sites)
            candidates: List[Tuple[int, np.ndarray]] = []
            for rank_i in range(n_sites):
                idx = int(order[rank_i])
                n_rec = 3 if rank_i < elite_n else 2
                radius = 0.12 if rank_i < elite_n else 0.22
                for _ in range(n_rec):
                    if n_evals + len(candidates) >= max_evals:
                        break
                    candidates.append((idx, np.clip(pop[idx] + rng.uniform(-radius, radius, size=5), 0.0, 1.0)))
            if n_evals + len(candidates) < max_evals:
                for idx in order[n_sites:]:
                    if stagnation[idx] >= 2 and (n_evals + len(candidates) < max_evals):
                        candidates.append((int(idx), rng.random(5)))
                        stagnation[idx] = 0
            if not candidates:
                break
            cand_fits = _batch(pctx, [c[1] for c in candidates])
            n_evals += len(candidates)
            improved: set[int] = set()
            for (site_idx, cand_u), fv in zip(candidates, cand_fits):
                if fv < fits[site_idx]:
                    fits[site_idx] = float(fv)
                    pop[site_idx] = cand_u
                    improved.add(site_idx)
                if fv < best_fit:
                    best_fit = float(fv)
                    best_u = cand_u.copy()
            for i in range(len(pop)):
                stagnation[i] = 0 if i in improved else stagnation[i] + 1
    finally:
        if pctx is not None:
            pctx.__exit__(None, None, None)

    opt_seconds = time.perf_counter() - t_opt0
    best_hp = _decode_paper1_bee_hp(best_u, max_depth_hi=max_depth_hi)
    t_fit0 = time.perf_counter()
    X_res, y_res = _safe_ros(data["trx"], data["tryy"], seed=seed)
    clf = CatBoostClassifier(
        learning_rate=best_hp["learning_rate"],
        depth=best_hp["depth"],
        iterations=best_hp["iterations"],
        subsample=best_hp["subsample"],
        l2_leaf_reg=best_hp["l2_leaf_reg"],
        bootstrap_type="Bernoulli",
        thread_count=1,
        verbose=0,
        allow_writing_files=False,
        random_state=seed,
    )
    clf.fit(X_res, y_res)
    va_prob = _predict_pos_proba(clf, data["vax"])
    te_prob = _predict_pos_proba(clf, data["fte"])
    fit_seconds = time.perf_counter() - t_fit0
    return {
        "mask": np.ones(len(data["features"]), dtype=bool),
        "best_params": best_hp,
        "best_fit": best_fit,
        "n_evals": n_evals,
        "opt_seconds": opt_seconds,
        "fit_seconds": fit_seconds,
        "va_prob": va_prob,
        "va_pred": (va_prob >= 0.5).astype(int),
        "te_prob": te_prob,
        "te_pred": (te_prob >= 0.5).astype(int),
    }


def _run_paper2_fswap(data: Dict[str, Any], seed: int, workers: int, pop_size: int, t_iter: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    p = len(data["features"])
    non_const = np.ptp(data["trx"], axis=0) > 1e-12
    t_opt0 = time.perf_counter()
    max_evals = pop_size * t_iter

    def _batch(pctx: Any, masks: List[np.ndarray]) -> List[float]:
        if pctx is not None and workers > 1 and len(masks) > 1:
            return list(pctx(delayed(_eval_paper2_masvm_fapba)(data, m, seed) for m in masks))
        return [_eval_paper2_masvm_fapba(data, m, seed) for m in masks]

    X_pop = rng.uniform(-2.0, 2.0, size=(pop_size, p))
    masks = [_binarize_sigmoid(X_pop[i], rng, non_const, stochastic=False) for i in range(pop_size)]
    pctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    n_evals = 0
    try:
        if pctx is not None:
            pctx.__enter__()
        fits = np.array(_batch(pctx, masks), dtype=float)
        n_evals += len(masks)
        best_idx = int(np.argmin(fits))
        gbest_x = X_pop[best_idx].copy()
        gbest_mask = masks[best_idx].copy()
        best_fit = float(fits[best_idx])

        alpha, beta, gamma = 1.0, 1.5, 0.05
        half = pop_size // 2
        for t in range(1, t_iter):
            if n_evals >= max_evals:
                break
            order = np.argsort(fits)
            males_idx = order[:half]
            females_idx = order[half:]
            new_X = X_pop.copy()
            for idx in males_idx:
                rand_k = int(rng.choice(males_idx))
                step = alpha * rng.random(p) * (gbest_x - X_pop[idx]) + beta * rng.random(p) * (X_pop[rand_k] - X_pop[idx])
                mut = gamma * rng.standard_normal(p) * (1.0 - t / max(1, t_iter))
                new_X[idx] = np.clip(X_pop[idx] + step + mut, -4.0, 4.0)
            for k, f_idx in enumerate(females_idx):
                m_idx = males_idx[k % len(males_idx)]
                dist = max(float(np.linalg.norm(X_pop[m_idx] - X_pop[f_idx])), 1e-6)
                force = np.clip((fits[f_idx] - fits[m_idx]) / dist, 0.0, 2.0)
                mut = gamma * rng.standard_normal(p) * (1.0 - t / max(1, t_iter))
                new_X[f_idx] = np.clip(X_pop[f_idx] + alpha * rng.random(p) * (1.0 + force) * (X_pop[m_idx] - X_pop[f_idx]) + mut, -4.0, 4.0)

            cand_idx = list(range(min(pop_size, max_evals - n_evals)))
            cand_masks = [_binarize_sigmoid(new_X[i], rng, non_const, stochastic=False) for i in cand_idx]
            cand_fits = _batch(pctx, cand_masks)
            n_evals += len(cand_masks)
            for i, fv, mv in zip(cand_idx, cand_fits, cand_masks):
                if fv <= fits[i]:
                    fits[i] = float(fv)
                    X_pop[i] = new_X[i]
                    masks[i] = mv
                if fv < best_fit:
                    best_fit = float(fv)
                    gbest_x = new_X[i].copy()
                    gbest_mask = mv.copy()
    finally:
        if pctx is not None:
            pctx.__exit__(None, None, None)

    opt_seconds = time.perf_counter() - t_opt0
    t_fit0 = time.perf_counter()
    X_tr_s, y_tr = data["trx"][:, gbest_mask], data["tryy"]
    X_va_s, X_te_s = data["vax"][:, gbest_mask], data["fte"][:, gbest_mask]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs = GridSearchCV(
            SVC(kernel="rbf", probability=True, random_state=seed),
            {"C": [0.1, 1.0, 10.0], "gamma": [0.1, 1.0]},
            cv=5,
            scoring=_ap_ba_grid_scorer,
            n_jobs=workers,
        )
        gs.fit(X_tr_s, y_tr)
        clf = gs.best_estimator_
        hp_best = {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in gs.best_params_.items()}
        va_prob = _predict_pos_proba(clf, X_va_s)
        va_pred = clf.predict(X_va_s).astype(int)
        te_prob = _predict_pos_proba(clf, X_te_s)
        te_pred = clf.predict(X_te_s).astype(int)
    fit_seconds = time.perf_counter() - t_fit0
    return {
        "mask": gbest_mask,
        "best_params": hp_best,
        "best_fit": best_fit,
        "n_evals": n_evals,
        "opt_seconds": opt_seconds,
        "fit_seconds": fit_seconds,
        "va_prob": va_prob,
        "va_pred": va_pred,
        "te_prob": te_prob,
        "te_pred": te_pred,
    }


def _run_paper3_fswap(data: Dict[str, Any], seed: int, workers: int, n_salps: int, t_iter: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    p = len(data["features"])
    non_const = np.ptp(data["trx"], axis=0) > 1e-12
    t_opt0 = time.perf_counter()

    def _batch(pctx: Any, masks: List[np.ndarray]) -> List[float]:
        if pctx is not None and workers > 1 and len(masks) > 1:
            return list(pctx(delayed(_eval_paper3_ibssa_fapba)(data, m, seed) for m in masks))
        return [_eval_paper3_ibssa_fapba(data, m, seed) for m in masks]

    pctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    n_evals = 0
    try:
        if pctx is not None:
            pctx.__enter__()
        Y_init = rng.random((n_salps, p))
        pool_Y = np.vstack([Y_init, 1.0 - Y_init])
        pool_masks = [_binarize_sigmoid(pool_Y[i], rng, non_const, stochastic=True, complement_prob=True) for i in range(len(pool_Y))]
        pool_fits = np.array(_batch(pctx, pool_masks), dtype=float)
        n_evals += len(pool_masks)

        top_idx = np.argsort(pool_fits)[:n_salps]
        Y = pool_Y[top_idx].copy()
        masks = [pool_masks[i] for i in top_idx]
        fits = pool_fits[top_idx].copy()
        best_idx = int(np.argmin(fits))
        food_pos = Y[best_idx].copy()
        gbest_mask = masks[best_idx].copy()
        best_fit = float(fits[best_idx])

        for it in range(1, t_iter + 1):
            c1 = 2.0 * math.exp(-((4.0 * it / max(1, t_iter)) ** 2))
            order = np.argsort(fits)
            a_i, b_i, d_i = order[0], order[min(1, n_salps - 1)], order[min(2, n_salps - 1)]
            y_leader_gwo = (Y[a_i] + Y[b_i] + Y[d_i]) / 3.0
            new_Y = Y.copy()
            for i in range(n_salps):
                if i == 0:
                    step = c1 * rng.random(p)
                    new_Y[i] = np.where(rng.random(p) < 0.5, food_pos - step, food_pos + step)
                else:
                    new_Y[i] = 0.5 * (Y[i] + y_leader_gwo)
            new_Y = np.clip(new_Y, 0.0, 1.0)
            new_masks = [_binarize_sigmoid(new_Y[i], rng, non_const, stochastic=True, complement_prob=True) for i in range(n_salps)]
            new_fits = _batch(pctx, new_masks)
            n_evals += len(new_masks)
            for i in range(n_salps):
                if new_fits[i] < fits[i]:
                    fits[i] = float(new_fits[i])
                    Y[i] = new_Y[i]
                    masks[i] = new_masks[i]
                if new_fits[i] < best_fit:
                    best_fit = float(new_fits[i])
                    food_pos = new_Y[i].copy()
                    gbest_mask = new_masks[i].copy()
    finally:
        if pctx is not None:
            pctx.__exit__(None, None, None)

    opt_seconds = time.perf_counter() - t_opt0
    t_fit0 = time.perf_counter()
    X_tr_s, y_tr = data["trx"][:, gbest_mask], data["tryy"]
    X_va_s, X_te_s = data["vax"][:, gbest_mask], data["fte"][:, gbest_mask]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimators = [
            ("rf", RandomForestClassifier(n_estimators=555, max_depth=14, max_leaf_nodes=6, random_state=seed, n_jobs=1)),
            ("svm", SVC(C=2.59, kernel="rbf", gamma=0.1, probability=True, random_state=seed)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32, 16), learning_rate_init=0.053, max_iter=300, random_state=seed)),
        ]
        clf = StackingClassifier(
            estimators=estimators,
            final_estimator=SVC(kernel="rbf", probability=True, random_state=seed),
            cv=3,
            n_jobs=1,
        )
        clf.fit(X_tr_s, y_tr)
        va_prob = _predict_pos_proba(clf, X_va_s)
        va_pred = clf.predict(X_va_s).astype(int)
        te_prob = _predict_pos_proba(clf, X_te_s)
        te_pred = clf.predict(X_te_s).astype(int)
    fit_seconds = time.perf_counter() - t_fit0
    return {
        "mask": gbest_mask,
        "best_params": {"level0": ["RF(555,d=14,leaves=6)", "SVM(C=2.59,rbf,g=0.1)", "MLP(64-32-16,lr=0.053)"], "meta": "SVC(rbf)"},
        "best_fit": best_fit,
        "n_evals": n_evals,
        "opt_seconds": opt_seconds,
        "fit_seconds": fit_seconds,
        "va_prob": va_prob,
        "va_pred": va_pred,
        "te_prob": te_prob,
        "te_pred": te_pred,
    }


def _run_paper4_fswap(data: Dict[str, Any], seed: int, workers: int, pop_size: int, max_evals: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    t_opt0 = time.perf_counter()

    def _batch(pctx: Any, vecs: List[np.ndarray]) -> List[float]:
        if pctx is not None and workers > 1 and len(vecs) > 1:
            return list(pctx(delayed(_eval_paper4_sgorf_fapba)(data, v, seed) for v in vecs))
        return [_eval_paper4_sgorf_fapba(data, v, seed) for v in vecs]

    pop = _latin_hypercube_block(pop_size, 8, rng)
    n_evals = 0
    pctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if pctx is not None:
            pctx.__enter__()
        init_vecs = [pop[i] for i in range(min(pop_size, max_evals))]
        fits = np.array(_batch(pctx, init_vecs), dtype=float)
        n_evals += len(init_vecs)
        pop = pop[: len(init_vecs)]
        best_idx = int(np.argmin(fits))
        gbest_u = pop[best_idx].copy()
        best_fit = float(fits[best_idx])

        while n_evals < max_evals:
            k_p1 = min(len(pop), max_evals - n_evals)
            p1_vecs = [_sgo_improving_update(pop[i], gbest_u, rng, c=0.2) for i in range(k_p1)]
            if not p1_vecs:
                break
            p1_fits = _batch(pctx, p1_vecs)
            n_evals += len(p1_vecs)
            for i in range(k_p1):
                if p1_fits[i] < fits[i]:
                    fits[i] = float(p1_fits[i])
                    pop[i] = p1_vecs[i]
                if fits[i] < best_fit:
                    best_fit = float(fits[i])
                    gbest_u = pop[i].copy()
            if n_evals >= max_evals:
                break
            k_p2 = min(len(pop), max_evals - n_evals)
            p2_vecs = []
            for i in range(k_p2):
                peers = [idx for idx in range(len(pop)) if idx != i]
                j = int(rng.choice(peers)) if peers else i
                p2_vecs.append(_sgo_acquiring_update(pop[i], pop[j], gbest_u, bool(fits[j] < fits[i]), rng))
            if not p2_vecs:
                break
            p2_fits = _batch(pctx, p2_vecs)
            n_evals += len(p2_vecs)
            for i in range(k_p2):
                if p2_fits[i] < fits[i]:
                    fits[i] = float(p2_fits[i])
                    pop[i] = p2_vecs[i]
                if fits[i] < best_fit:
                    best_fit = float(fits[i])
                    gbest_u = pop[i].copy()
    finally:
        if pctx is not None:
            pctx.__exit__(None, None, None)

    opt_seconds = time.perf_counter() - t_opt0
    best_hp = _decode_paper4_hp(gbest_u, "rf", len(data["features"]))
    t_fit0 = time.perf_counter()
    clf = _build_paper4_clf("rf", best_hp, seed=seed)
    clf.fit(data["trx"], data["tryy"])
    va_prob = _predict_pos_proba(clf, data["vax"])
    va_pred = clf.predict(data["vax"]).astype(int)
    te_prob = _predict_pos_proba(clf, data["fte"])
    te_pred = clf.predict(data["fte"]).astype(int)
    fit_seconds = time.perf_counter() - t_fit0
    return {
        "mask": np.ones(len(data["features"]), dtype=bool),
        "best_params": best_hp,
        "best_fit": best_fit,
        "n_evals": n_evals,
        "opt_seconds": opt_seconds,
        "fit_seconds": fit_seconds,
        "va_prob": va_prob,
        "va_pred": va_pred,
        "te_prob": te_prob,
        "te_pred": te_pred,
    }


def run_single_paper_fitness_swap(
    data: Dict[str, Any], orig_paper_model: str, seed: int = 42, workers: int = 8, smoke: bool = False
) -> Dict[str, Any]:
    """Run one reference paper model keeping its original algorithm/imbalance, swapping fitness to F_AP+BA."""
    if orig_paper_model == "Paper1_BEE_CatBoost":
        out = _run_paper1_fswap(data, seed=seed, workers=workers, max_evals=8 if smoke else 160, pop_size=4 if smoke else 10)
    elif orig_paper_model == "Paper2_MA_SVM":
        out = _run_paper2_fswap(data, seed=seed, workers=workers, pop_size=4 if smoke else 16, t_iter=2 if smoke else 10)
    elif orig_paper_model == "Paper3_IBSSA_Stack":
        out = _run_paper3_fswap(data, seed=seed, workers=workers, n_salps=4 if smoke else 13, t_iter=2 if smoke else 30)
    elif orig_paper_model == "Paper4_SGO_RF":
        out = _run_paper4_fswap(data, seed=seed, workers=workers, pop_size=4 if smoke else 10, max_evals=8 if smoke else 160)
    else:
        raise ValueError(f"Unsupported paper model for fitness swap: {orig_paper_model}")

    spec = SPEC_BY_ID[orig_paper_model]
    mask = np.asarray(out["mask"], dtype=bool)
    sel_feats = [f for f, m in zip(data["features"], mask) if m]
    n_tot = len(data["features"])
    n_sel = len(sel_feats)

    row: Dict[str, Any] = {
        "paper_model": f"{orig_paper_model}_FAPBA",
        "orig_paper_model": orig_paper_model,
        "paper_ref": spec["paper_ref"],
        "matched_classifier": spec["matched_classifier"],
        "classifier": spec["matched_classifier"],
        "dataset": data["name"],
        "regime": "Balance" if data["name"] in BALANCE_GROUP else "Imbalance",
        "seed": int(seed),
        "opt_task": spec["opt_task"],
        "orig_fitness": spec["fitness_type"],
        "fitness_type": "F_AP+BA (0.495/0.495/0.01)",
        "imbalance_type": spec["imbalance_type"],
        "n_features_total": n_tot,
        "n_selected": n_sel,
        "feature_reduction_ratio": float(1.0 - n_sel / float(n_tot)),
        "selected_features": json.dumps(sel_feats),
        "best_params": json.dumps(out["best_params"]),
        "n_evals": int(out["n_evals"]),
        "best_fit": float(out["best_fit"]),
        "opt_seconds": float(out["opt_seconds"]),
        "fit_seconds": float(out["fit_seconds"]),
    }
    row.update(compute_metrics(data["vay"], out["va_prob"], out["va_pred"], "val"))
    row.update(compute_metrics(data["yte"], out["te_prob"], out["te_pred"], "test"))
    return row


def run_4paper_fitness_swap(
    root_dir: str | Path = ".",
    workers: int = 8,
    seeds: Sequence[int] = (42, 52, 62),
    datasets: Sequence[str] = DATASETS6,
    models: Sequence[str] = FSWAP_BASE_MODELS,
) -> pd.DataFrame:
    """Run causal fitness-swap (Original -> F_AP+BA) across 4 individual papers & 3 seeds."""
    root = Path(root_dir)
    out_csv = root / "q1_exp2_4papers_fitness_swap.csv"
    data_dir = root / "data"

    existing = _load_existing_df(out_csv)
    done = _done_keys(existing, key_cols=FSWAP_KEY_COLS)
    total = len(seeds) * len(models) * len(datasets)
    idx = 0

    for seed in seeds:
        for orig_pm in models:
            swapped_id = f"{orig_pm}_FAPBA"
            for ds_name in datasets:
                idx += 1
                key = (swapped_id, ds_name, int(seed))
                if key in done:
                    print(f"[Q1-FSWAP {idx:2d}/{total}] SKIP (sudah ada): {swapped_id:27s} | {ds_name:10s} | seed={seed}")
                    continue

                print(f"[Q1-FSWAP {idx:2d}/{total}] RUN  : {swapped_id:27s} | {ds_name:10s} | seed={seed} ...", flush=True)
                data = load_dataset(ds_name, data_dir=data_dir)
                row = run_single_paper_fitness_swap(data, orig_paper_model=orig_pm, seed=int(seed), workers=workers, smoke=False)
                _upsert_rows(out_csv, [row], FSWAP_KEY_COLS)
                done.add(key)
                print(
                    f"    DONE -> AP={row['test_average_precision']:.4f} BA={row['test_balanced_accuracy']:.4f} "
                    f"RecP={row['test_recall']:.4f} RecN={row['test_specificity']:.4f} "
                    f"Feat={row['n_selected']}/{row['n_features_total']} ({row['opt_seconds']:.1f}s)",
                    flush=True,
                )

    return _load_existing_df(out_csv)


# ---------------------------------------------------------------------------
# Reporting & Publication Figures (300 DPI)
# ---------------------------------------------------------------------------


def _analyze_part_a(
    root: Path, opt_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Part A summary, 3-way Friedman, Nemenyi, Wilcoxon+Holm, and group distribution."""
    ordered_opts = [o for o in ["pmg_sgo", "std_sgo", "optuna_tpe"] if o in set(opt_df["optimizer"])]
    strata = [
        ("all_6_datasets", set(DATASETS6)),
        ("data_balance", set(BALANCE_GROUP)),
        ("data_imbalance", set(IMBALANCE_GROUP)),
    ]

    sum_rows: List[Dict[str, Any]] = []
    fr_rows: List[Dict[str, Any]] = []
    nem_rows: List[Dict[str, Any]] = []
    pw_rows: List[Dict[str, Any]] = []
    dist_rows: List[Dict[str, Any]] = []

    for opt_name in ordered_opts:
        sub_o = opt_df[opt_df["optimizer"] == opt_name]
        vc = sub_o["imb_group"].value_counts() if "imb_group" in sub_o.columns else pd.Series(dtype=int)
        row_d: Dict[str, Any] = {"Optimizer": opt_name, "N_Runs": len(sub_o)}
        for gname in ["oversampling", "undersampling", "hybrid", "algorithm_level"]:
            cnt = int(vc.get(gname, 0))
            row_d[gname] = f"{cnt} ({cnt / max(1, len(sub_o)) * 100:.1f}%)"
        dist_rows.append(row_d)

    for stratum, ds_set in strata:
        key_sets = [
            set(
                zip(
                    opt_df[(opt_df["optimizer"] == o) & (opt_df["dataset"].isin(ds_set))]["dataset"],
                    opt_df[(opt_df["optimizer"] == o) & (opt_df["dataset"].isin(ds_set))]["classifier"],
                    opt_df[(opt_df["optimizer"] == o) & (opt_df["dataset"].isin(ds_set))]["seed"],
                )
            )
            for o in ordered_opts
        ]
        common = sorted(set.intersection(*key_sets)) if key_sets else []
        for o in ordered_opts:
            sub = opt_df[(opt_df["optimizer"] == o) & (opt_df["dataset"].isin(ds_set))]
            if common:
                sub = sub.set_index(["dataset", "classifier", "seed"]).loc[common].reset_index()
            sum_rows.append(
                {
                    "Stratum": stratum,
                    "Optimizer": o,
                    "N_Blocks": len(sub),
                    "Val_BestFit": float(sub["best_fit"].mean()),
                    "AP": float(sub["test_average_precision"].mean()),
                    "BA": float(sub["test_balanced_accuracy"].mean()),
                    "Recall_Pos": float(sub["test_recall"].mean()),
                    "Recall_Neg(Spec)": float(sub["test_specificity"].mean()),
                    "F1": float(sub["test_f1"].mean()),
                    "MCC": float(sub["test_mcc"].mean()),
                    "Opt_Sec": float(sub["opt_seconds"].mean()),
                }
            )

        if len(ordered_opts) >= 3 and len(common) >= 3:
            k = len(ordered_opts)
            n_b = len(common)
            cd = 2.343 * math.sqrt(k * (k + 1) / (6.0 * n_b))
            for metric in Q1_METRICS + ["best_fit"]:
                mat = np.zeros((n_b, k), dtype=float)
                for j, o in enumerate(ordered_opts):
                    sub = opt_df[(opt_df["optimizer"] == o) & (opt_df["dataset"].isin(ds_set))].set_index(["dataset", "classifier", "seed"])
                    mat[:, j] = [float(sub.loc[key, metric]) for key in common]
                try:
                    _, p_fr = stats.friedmanchisquare(*[mat[:, j] for j in range(k)])
                except Exception:
                    p_fr = 1.0
                fr_rows.append({"stratum": stratum, "metric": metric, "n_blocks": n_b, "k": k, "p": float(p_fr) if np.isfinite(p_fr) else 1.0})

                if metric in {"test_average_precision", "test_balanced_accuracy", "test_recall", "best_fit"}:
                    rank_input = mat if metric == "best_fit" else -mat
                    mean_ranks = np.array([stats.rankdata(row) for row in rank_input]).mean(axis=0)
                    for j, o in enumerate(ordered_opts):
                        nem_rows.append({"stratum": stratum, "metric": metric, "optimizer": o, "mean_rank": float(mean_ranks[j]), "n_blocks": n_b, "cd": float(cd)})

                pairs = [(ordered_opts[i], ordered_opts[j]) for i in range(k) for j in range(i + 1, k)]
                raw: List[Dict[str, Any]] = []
                pvals: List[float] = []
                subs = {
                    o: opt_df[(opt_df["optimizer"] == o) & (opt_df["dataset"].isin(ds_set))].set_index(["dataset", "classifier", "seed"])
                    for o in ordered_opts
                }
                for oa, ob in pairs:
                    a = np.array([float(subs[oa].loc[key, metric]) for key in common])
                    b = np.array([float(subs[ob].loc[key, metric]) for key in common])
                    pw = _safe_wilcoxon(a, b)
                    pvals.append(pw)
                    raw.append(
                        {
                            "stratum": stratum,
                            "comparison": f"{oa}_vs_{ob}",
                            "metric": metric,
                            "n": n_b,
                            "mean_a": float(np.mean(a)),
                            "mean_b": float(np.mean(b)),
                            "mean_diff": float(np.mean(a - b)),
                            "p_wilcoxon": pw,
                        }
                    )
                for r, ph in zip(raw, _holm_bonferroni(pvals)):
                    r["p_holm"] = ph
                    r["sig_holm"] = bool(ph < 0.05)
                    pw_rows.append(r)

    sum_df = pd.DataFrame(sum_rows)
    fr_df = pd.DataFrame(fr_rows)
    nem_df = pd.DataFrame(nem_rows)
    pw_df = pd.DataFrame(pw_rows)
    dist_df = pd.DataFrame(dist_rows)
    fr_df.to_csv(root / "q1_opt_friedman.csv", index=False)
    nem_df.to_csv(root / "q1_opt_nemenyi.csv", index=False)
    pw_df.to_csv(root / "q1_opt_pairwise.csv", index=False)
    return sum_df, fr_df, nem_df, pw_df, dist_df


def _analyze_part_b(
    root: Path, fswap_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-paper 3-stage causal chain: Original -> F_AP+BA Swap -> Our Best PMG-SGO."""
    lit_p = root / "lit_exp_replicated_4papers.csv"
    our_p = root / "v4_exp4_multiseed_imb_hpo.csv"
    lit_df = pd.read_csv(lit_p) if lit_p.exists() else pd.DataFrame()
    our_df = pd.read_csv(our_p) if our_p.exists() else pd.DataFrame()
    if not our_df.empty:
        our_df = our_df[our_df["classifier"] == "stack"].copy()

    causal_rows: List[Dict[str, Any]] = []
    pw_rows: List[Dict[str, Any]] = []
    cm_rows: List[Dict[str, Any]] = []

    strata = [
        ("all_6_datasets", set(DATASETS6)),
        ("data_balance", set(BALANCE_GROUP)),
        ("data_imbalance", set(IMBALANCE_GROUP)),
    ]

    for orig_pm in FSWAP_BASE_MODELS:
        sw_sub = fswap_df[fswap_df["orig_paper_model"] == orig_pm].copy()
        if sw_sub.empty:
            continue
        orig_sub = lit_df[lit_df["paper_model"] == orig_pm].copy() if not lit_df.empty else pd.DataFrame()

        for stratum, ds_set in strata:
            sw_s = sw_sub[sw_sub["dataset"].isin(ds_set)].set_index(["dataset", "seed"])
            or_s = orig_sub[orig_sub["dataset"].isin(ds_set)].set_index(["dataset", "seed"]) if not orig_sub.empty else pd.DataFrame()
            our_s = our_df[our_df["dataset"].isin(ds_set)].set_index(["dataset", "seed"]) if not our_df.empty else pd.DataFrame()

            keys = sorted(set(sw_s.index) & (set(or_s.index) if not or_s.empty else set(sw_s.index)))
            if not keys:
                continue

            sw_k = sw_s.loc[keys]
            row: Dict[str, Any] = {"Stratum": stratum, "Paper_Model": orig_pm, "N": len(keys)}
            if not or_s.empty:
                or_k = or_s.loc[keys]
                row["Orig_AP"] = float(or_k["test_average_precision"].mean())
                row["Orig_BA"] = float(or_k["test_balanced_accuracy"].mean())
                row["Orig_RecP"] = float(or_k["test_recall"].mean())
                row["Orig_RecN"] = float(or_k["test_specificity"].mean())
            row["Swap_AP"] = float(sw_k["test_average_precision"].mean())
            row["Swap_BA"] = float(sw_k["test_balanced_accuracy"].mean())
            row["Swap_RecP"] = float(sw_k["test_recall"].mean())
            row["Swap_RecN"] = float(sw_k["test_specificity"].mean())
            if not or_s.empty:
                row["dFit_BA"] = row["Swap_BA"] - row["Orig_BA"]
                row["dFit_RecP"] = row["Swap_RecP"] - row["Orig_RecP"]
            if not our_s.empty and all(k in our_s.index for k in keys):
                ok = our_s.loc[keys]
                row["OurBest_AP"] = float(ok["test_average_precision"].mean())
                row["OurBest_BA"] = float(ok["test_balanced_accuracy"].mean())
                row["OurBest_RecP"] = float(ok["test_recall"].mean())
                row["OurBest_RecN"] = float(ok["test_specificity"].mean())
                row["dImb_BA"] = row["OurBest_BA"] - row["Swap_BA"]
                row["dImb_RecP"] = row["OurBest_RecP"] - row["Swap_RecP"]
            causal_rows.append(row)

            if not or_s.empty and len(keys) >= 5:
                for metric in Q1_METRICS:
                    a_sw = np.array([float(sw_s.loc[k, metric]) for k in keys])
                    b_or = np.array([float(or_s.loc[k, metric]) for k in keys])
                    pw_rows.append(
                        {
                            "stratum": stratum,
                            "paper_model": orig_pm,
                            "comparison": "Swap_FAPBA_vs_Original",
                            "metric": metric,
                            "n": len(keys),
                            "mean_a": float(np.mean(a_sw)),
                            "mean_b": float(np.mean(b_or)),
                            "mean_diff": float(np.mean(a_sw - b_or)),
                            "p_wilcoxon": _safe_wilcoxon(a_sw, b_or),
                        }
                    )
                    if not our_s.empty and all(k in our_s.index for k in keys):
                        a_our = np.array([float(our_s.loc[k, metric]) for k in keys])
                        pw_rows.append(
                            {
                                "stratum": stratum,
                                "paper_model": orig_pm,
                                "comparison": "OurBest_vs_Swap_FAPBA",
                                "metric": metric,
                                "n": len(keys),
                                "mean_a": float(np.mean(a_our)),
                                "mean_b": float(np.mean(a_sw)),
                                "mean_diff": float(np.mean(a_our - a_sw)),
                                "p_wilcoxon": _safe_wilcoxon(a_our, a_sw),
                            }
                        )

        # Extreme Imbalance CM counts (3-seed mean) on Framingham & BRFSS
        for ds in ["framingham", "brfss", "hungarian"]:
            s_sw = sw_sub[sw_sub["dataset"] == ds]
            s_or = orig_sub[orig_sub["dataset"] == ds] if not orig_sub.empty else pd.DataFrame()
            s_our = our_df[our_df["dataset"] == ds] if not our_df.empty else pd.DataFrame()
            if s_sw.empty:
                continue
            cm_rows.append(
                {
                    "Dataset": ds,
                    "Paper_Model": orig_pm,
                    "Orig_TP": float(s_or["test_tp"].mean()) if not s_or.empty else np.nan,
                    "Orig_FN": float(s_or["test_fn"].mean()) if not s_or.empty else np.nan,
                    "Orig_FP": float(s_or["test_fp"].mean()) if not s_or.empty else np.nan,
                    "Orig_TN": float(s_or["test_tn"].mean()) if not s_or.empty else np.nan,
                    "Swap_TP": float(s_sw["test_tp"].mean()),
                    "Swap_FN": float(s_sw["test_fn"].mean()),
                    "Swap_FP": float(s_sw["test_fp"].mean()),
                    "Swap_TN": float(s_sw["test_tn"].mean()),
                    "OurBest_TP": float(s_our["test_tp"].mean()) if not s_our.empty else np.nan,
                    "OurBest_FN": float(s_our["test_fn"].mean()) if not s_our.empty else np.nan,
                    "OurBest_FP": float(s_our["test_fp"].mean()) if not s_our.empty else np.nan,
                    "OurBest_TN": float(s_our["test_tn"].mean()) if not s_our.empty else np.nan,
                }
            )

    causal_df = pd.DataFrame(causal_rows)
    pw_df = pd.DataFrame(pw_rows)
    cm_df = pd.DataFrame(cm_rows)
    causal_df.to_csv(root / "q1_fswap_causal_summary.csv", index=False)
    pw_df.to_csv(root / "q1_fswap_pairwise.csv", index=False)
    return causal_df, pw_df, cm_df


def _generate_q1_figures(
    fig_dir: Path,
    opt_df: pd.DataFrame,
    opt_sum_df: pd.DataFrame,
    causal_df: pd.DataFrame,
    fswap_cm_df: pd.DataFrame,
) -> List[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    figs: List[str] = []

    # Part A Figures
    if not opt_sum_df.empty and not opt_df.empty:
        fig, axes = plt.subplots(3, 2, figsize=(13.5, 12.0))
        opt_labels = {"pmg_sgo": "PMG-SGO (Multi-Group+Patience)", "std_sgo": "Standard SGO (Single-Group)", "optuna_tpe": "Optuna (TPE)"}
        for r_i, (st, st_lbl) in enumerate([
            ("all_6_datasets", "All 6 Datasets"),
            ("data_balance", "Data Balance"),
            ("data_imbalance", "Data Imbalance"),
        ]):
            sub = opt_sum_df[opt_sum_df["Stratum"] == st].copy()
            sub["Label"] = sub["Optimizer"].map(lambda x: opt_labels.get(x, x))
            tdf = sub.set_index("Label")
            for c_i, (cols, colors, title) in enumerate([
                (["AP", "BA"], ["#1b9e77", "#386cb0"], f"{st_lbl} — AP & Balanced Accuracy"),
                (["Recall_Pos", "Recall_Neg(Spec)"], ["#e7298a", "#7570b3"], f"{st_lbl} — Positive vs Negative Recall"),
            ]):
                ax = axes[r_i, c_i]
                tdf[cols].plot(kind="bar", ax=ax, rot=10, color=colors, width=0.62)
                ax.set_title(title, fontsize=10, fontweight="bold")
                ax.set_ylim(0.0, 1.08)
                ax.set_xlabel("")
                ax.grid(axis="y", alpha=0.3)
                for cont in ax.containers:
                    ax.bar_label(cont, fmt="%.3f", fontsize=8, padding=2)
        plt.suptitle("Ablasi Optimizer Murni pada Ruang Imbalance (Imb-Only, max_evals=200, 3 Seeds)", fontsize=12.5, fontweight="bold", y=0.992)
        plt.tight_layout(rect=[0, 0, 1, 0.975])
        p1 = fig_dir / "fig1_optimizer_ablation_3strata.png"
        plt.savefig(p1, dpi=300)
        plt.close(fig)
        figs.append(p1.name)

        # Fig 2: Convergence & Imbalance Group Diversity
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
        grid_x = np.linspace(20.0, 200.0, 10)
        color_map = {"pmg_sgo": "#1b9e77", "std_sgo": "#d95f02", "optuna_tpe": "#386cb0"}
        for o in ["pmg_sgo", "std_sgo", "optuna_tpe"]:
            sub = opt_df[opt_df["optimizer"] == o]
            if sub.empty or "convergence_trace" not in sub.columns:
                continue
            curves = []
            for s in sub["convergence_trace"].dropna():
                try:
                    arr = np.asarray(json.loads(s), dtype=float)
                    if len(arr) >= 2:
                        xp = np.linspace(20.0, 200.0, len(arr))
                        curves.append(np.interp(grid_x, xp, arr))
                except Exception:
                    pass
            if curves:
                mat = np.vstack(curves)
                axes[0].plot(grid_x, mat.mean(axis=0), marker="o", linewidth=2.2, label=opt_labels.get(o, o), color=color_map.get(o))
        axes[0].set_title("Kurva Konvergensi Fitness (Lebih Kecil = Lebih Baik)", fontsize=10.5, fontweight="bold")
        axes[0].set_xlabel("Jumlah Evaluasi")
        axes[0].set_ylabel("Mean Best Loss F_AP+BA")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8.5)

        groups_order = ["oversampling", "undersampling", "hybrid", "algorithm_level"]
        g_rows = []
        for o in ["pmg_sgo", "std_sgo", "optuna_tpe"]:
            sub = opt_df[opt_df["optimizer"] == o]
            if sub.empty:
                continue
            vc = sub["imb_group"].value_counts(normalize=True) * 100.0
            g_rows.append({"Optimizer": opt_labels.get(o, o), **{g: float(vc.get(g, 0.0)) for g in groups_order}})
        if g_rows:
            gdf = pd.DataFrame(g_rows).set_index("Optimizer")
            gdf.plot(kind="bar", stacked=True, ax=axes[1], rot=12, color=["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3"])
            axes[1].set_title("Distribusi Paradigma Imbalance Pemenang (%)", fontsize=10.5, fontweight="bold")
            axes[1].set_ylabel("Persentase Pemenang (%)")
            axes[1].set_ylim(0, 105)
            axes[1].grid(axis="y", alpha=0.3)
            axes[1].legend(loc="upper right", fontsize=8)
        plt.tight_layout()
        p2 = fig_dir / "fig2_optimizer_convergence_and_diversity.png"
        plt.savefig(p2, dpi=300)
        plt.close(fig)
        figs.append(p2.name)

    # Part B Figures
    if not causal_df.empty:
        imb_c = causal_df[causal_df["Stratum"] == "data_imbalance"].copy()
        if not imb_c.empty:
            fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
            for ax, col_pre, title in [
                (axes[0], "BA", "Dekomposisi Kausal Balanced Accuracy (Data Imbalance)"),
                (axes[1], "RecP", "Dekomposisi Kausal Positive Recall (Data Imbalance)"),
            ]:
                p_df = imb_c[["Paper_Model", f"Orig_{col_pre}", f"Swap_{col_pre}", f"OurBest_{col_pre}"]].rename(
                    columns={f"Orig_{col_pre}": "1_Paper_Original", f"Swap_{col_pre}": "2_Paper+F_AP+BA", f"OurBest_{col_pre}": "3_OurBest_PMG_SGO"}
                ).set_index("Paper_Model")
                p_df.plot(kind="bar", ax=ax, rot=16, color=["#999999", "#fc8d62", "#1b9e77"], width=0.72)
                ax.set_title(title, fontsize=10.5, fontweight="bold")
                ax.set_ylim(0, 1.08)
                ax.set_xlabel("")
                ax.grid(axis="y", alpha=0.3)
                ax.legend(fontsize=8.5)
                for cont in ax.containers:
                    ax.bar_label(cont, fmt="%.3f", fontsize=7.5, padding=2)
            plt.tight_layout()
            p3 = fig_dir / "fig3_fitness_swap_causal_chain.png"
            plt.savefig(p3, dpi=300)
            plt.close(fig)
            figs.append(p3.name)

    if not fswap_cm_df.empty:
        sub_ex = fswap_cm_df[fswap_cm_df["Dataset"].isin(["framingham", "brfss"])].copy()
        if not sub_ex.empty:
            fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))
            for ax, ds_name, tot_pos, title in [
                (axes[0], "framingham", 96, "Framingham (96 Pasien Sakit): Pasien Gagal Terdeteksi (FN)"),
                (axes[1], "brfss", 60, "BRFSS (60 Pasien Sakit): Pasien Gagal Terdeteksi (FN)"),
            ]:
                s = sub_ex[sub_ex["Dataset"] == ds_name].set_index("Paper_Model")
                if s.empty:
                    continue
                plot_df = s[["Orig_FN", "Swap_FN", "OurBest_FN"]].rename(
                    columns={"Orig_FN": "1_Original_FN", "Swap_FN": "2_Swap_FAPBA_FN", "OurBest_FN": "3_OurBest_FN"}
                )
                plot_df.plot(kind="bar", ax=ax, rot=16, color=["#d95f02", "#7570b3", "#1b9e77"], width=0.72)
                ax.axhline(tot_pos, color="red", linestyle="--", linewidth=1.0, alpha=0.6, label=f"Total Pos={tot_pos}")
                ax.set_title(f"{title}\n(Lebih Kecil = Lebih Baik)", fontsize=10, fontweight="bold")
                ax.set_ylabel("Rata-Rata False Negative (3 Seeds)")
                ax.set_xlabel("")
                ax.set_ylim(0, tot_pos * 1.15)
                ax.grid(axis="y", alpha=0.3)
                ax.legend(fontsize=8)
                for cont in ax.containers:
                    ax.bar_label(cont, fmt="%.1f", fontsize=7.8, padding=2)
            plt.tight_layout()
            p4 = fig_dir / "fig4_fitness_swap_cm_extreme_imbalance.png"
            plt.savefig(p4, dpi=300)
            plt.close(fig)
            figs.append(p4.name)

    return figs


def generate_q1_ablation_report(root_dir: str | Path = ".") -> str:
    """Generate REPORT_Q1_ABLATIONS.md, CSV stat tables, and 300 DPI figures."""
    root = Path(root_dir)
    opt_p = root / "q1_exp1_imb_optimizer_ablation.csv"
    fswap_p = root / "q1_exp2_4papers_fitness_swap.csv"
    opt_df = pd.read_csv(opt_p) if opt_p.exists() else pd.DataFrame()
    fswap_df = pd.read_csv(fswap_p) if fswap_p.exists() else pd.DataFrame()

    opt_sum_df = pd.DataFrame()
    opt_fr_df = pd.DataFrame()
    opt_nem_df = pd.DataFrame()
    opt_pw_df = pd.DataFrame()
    opt_dist_df = pd.DataFrame()
    if not opt_df.empty:
        opt_sum_df, opt_fr_df, opt_nem_df, opt_pw_df, opt_dist_df = _analyze_part_a(root, opt_df)

    causal_df = pd.DataFrame()
    fswap_pw_df = pd.DataFrame()
    fswap_cm_df = pd.DataFrame()
    if not fswap_df.empty:
        causal_df, fswap_pw_df, fswap_cm_df = _analyze_part_b(root, fswap_df)

    figs = _generate_q1_figures(root / "figures_q1_ablations", opt_df, opt_sum_df, causal_df, fswap_cm_df)

    lines: List[str] = [
        "# REPORT_Q1_ABLATIONS — Pembuktian Kausal PMG-SGO & Fitness `F_AP+BA` (3-Seed Parity)",
        "",
        "**Tujuan Ilmiah:**",
        "1. **Sub-Eksperimen A (`Imb-Only`, budget identik `200 eval`, `F_AP+BA`, `cat/svm/stack`, 3 seed):** Memisahkan kontribusi **murni algoritma `PMG-SGO`** (*Multi-Group + Patience*) vs **`Standard SGO`** (*Single-Group*) vs **`Optuna (TPE)`** pada ruang pencarian kategorikal-kontinu *imbalance*.",
        "2. **Sub-Eksperimen B (Causal *Fitness-Swap* pada 4 Paper Referensi, 3 seed):** Menguji apa yang terjadi bila keempat paper referensi dijalankan ulang dengan **algoritma & skema imbalance aslinya**, hanya mengganti *fitness* ke `F_AP+BA`, lalu memisahkan efek `Delta_Fitness` vs `Delta_Imbalance+Calibration`.",
        "",
    ]

    if not opt_sum_df.empty:
        lines.extend([
            "## 1. Sub-Eksperimen A: Ablasi Optimizer Murni pada `Imb-Only`",
            "",
            "### 1A. Ringkasan Performa Lintas 3 Strata",
            "",
            _df_to_markdown(opt_sum_df),
            "",
            "### 1B. Distribusi Paradigma Imbalance Pemenang",
            "",
            _df_to_markdown(opt_dist_df),
            "",
            "### 1C. Uji Friedman 3-Way (`PMG-SGO` vs `Standard SGO` vs `Optuna TPE`)",
            "",
            _df_to_markdown(opt_fr_df),
            "",
            "### 1D. Peringkat Rata-Rata Nemenyi",
            "",
            _df_to_markdown(opt_nem_df),
            "",
            "### 1E. Uji Wilcoxon + Holm-Bonferroni (`Opt_A` vs `Opt_B`)",
            "",
            _df_to_markdown(opt_pw_df),
            "",
        ])
    else:
        lines.extend(["## 1. Sub-Eksperimen A: *(Belum dijalankan — `q1_exp1_imb_optimizer_ablation.csv` tidak ditemukan)*", ""])

    if not causal_df.empty:
        lines.extend([
            "## 2. Sub-Eksperimen B: Dekomposisi Kausal *Fitness-Swap* pada 4 Paper Referensi",
            "",
            "### 2A. Rantai Kausal Per Paper (`Original` -> `Paper + F_AP+BA` -> `Our Best V4 Imb+HPO Stack`)",
            "",
            _df_to_markdown(causal_df),
            "",
            "### 2B. Uji Wilcoxon Berpasangan (`Swap vs Original` & `Our Best vs Swap`)",
            "",
            _df_to_markdown(fswap_pw_df),
            "",
            "### 2C. Dampak Confusion Matrix pada Dataset Imbalance (Rata-Rata 3 Seed)",
            "",
            _df_to_markdown(fswap_cm_df),
            "",
        ])
    else:
        lines.extend(["## 2. Sub-Eksperimen B: *(Belum dijalankan — `q1_exp2_4papers_fitness_swap.csv` tidak ditemukan)*", ""])

    lines.extend(["## 3. Daftar Figur", ""])
    for f in figs:
        lines.append(f"- `figures_q1_ablations/{f}`")

    txt = "\n".join(lines) + "\n"
    (root / "REPORT_Q1_ABLATIONS.md").write_text(txt, encoding="utf-8")
    return txt
