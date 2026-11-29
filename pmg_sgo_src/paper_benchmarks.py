"""Faithful leakage-free replication of the 4 comparison papers and statistical benchmark.

Papers replicated under our exact 70/15/15 leakage-free splits (seed=42):
  1. Sen & Bhattacharya (2025), Sci. Rep.  -> Paper1_BEE_CatBoost (cat, RO in-fold, LogLoss)
  2. Deepika & Bharathi (2026), BSPC       -> Paper2_MA_SVM, Paper2_MA_RF, Paper2_MA_KNN (MA-Sigmoid FS + Acc + Table 8 HPO)
  3. Sowmiya et al. (2025), Comput. Biol. Med. -> Paper3_IBSSA_Stack (IBSSA-OBL-GWO FS + Eq.11 Acc + Stacking)
  4. Naik et al. (2025), Sci. Rep.         -> Paper4_SGO_RF, Paper4_SGO_XGB (Standard SGO HPO + Pure Accuracy)

Statistical comparison across 3 strata (All 6 DS, Data Balance, Data Imbalance)
on AP, BA, Positive Recall (Sensitivity), and Negative Recall (Specificity)
against V2.1 Joint-2 (FS+HPO), V3 (Imb_only/Imb+FS/Imb+HPO/Joint-3),
and V4 (Imb_only/Imb+FS/Imb+HPO/Joint-3).
"""

from __future__ import annotations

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
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    CatBoostClassifier = None
    HAS_CATBOOST = False

from .models_and_eval import DATASETS6, compute_metrics, load_dataset
from .optimizers import _latin_hypercube_block, _sgo_acquiring_update, _sgo_improving_update
from .reporting import _df_to_markdown, _holm_bonferroni, _safe_wilcoxon
from .runner import _atomic_save_df, _done_keys, _load_existing_df, _upsert_rows
from .v4_controlled import BALANCE_GROUP, IMBALANCE_GROUP, SMALL_DATASETS

PAPER_MODEL_SPECS: List[Dict[str, str]] = [
    {
        "paper_model": "Paper1_BEE_CatBoost",
        "paper_ref": "Sen & Bhattacharya (2025, Sci. Rep.)",
        "matched_classifier": "cat",
        "opt_task": "HPO (Bees Algorithm, 5D)",
        "fitness_type": "LogLoss (Cross-Entropy)",
        "imbalance_type": "RandomOverSampler (in-fold)",
    },
    {
        "paper_model": "Paper2_MA_SVM",
        "paper_ref": "Deepika & Bharathi (2026, BSPC)",
        "matched_classifier": "svm",
        "opt_task": "FS (MA+Sigmoid) + GridSearchCV",
        "fitness_type": "Accuracy (Pure)",
        "imbalance_type": "None",
    },
    {
        "paper_model": "Paper2_MA_RF",
        "paper_ref": "Deepika & Bharathi (2026, BSPC)",
        "matched_classifier": "rf",
        "opt_task": "FS (MA+Sigmoid) + RandomizedSearchCV",
        "fitness_type": "Accuracy (Pure)",
        "imbalance_type": "None",
    },
    {
        "paper_model": "Paper2_MA_KNN",
        "paper_ref": "Deepika & Bharathi (2026, BSPC)",
        "matched_classifier": "knn",
        "opt_task": "FS (MA+Sigmoid) + Default KNN(k=5)",
        "fitness_type": "Accuracy (Pure)",
        "imbalance_type": "None",
    },
    {
        "paper_model": "Paper3_IBSSA_Stack",
        "paper_ref": "Sowmiya et al. (2025, CBM)",
        "matched_classifier": "stack",
        "opt_task": "FS (IBSSA-OBL-GWO) + Fixed Stacking",
        "fitness_type": "Accuracy + 0.01*Sparsity",
        "imbalance_type": "None",
    },
    {
        "paper_model": "Paper4_SGO_RF",
        "paper_ref": "Naik et al. (2025, Sci. Rep.)",
        "matched_classifier": "rf",
        "opt_task": "HPO (Standard SGO, 8D)",
        "fitness_type": "Accuracy (Pure)",
        "imbalance_type": "None",
    },
    {
        "paper_model": "Paper4_SGO_XGB",
        "paper_ref": "Naik et al. (2025, Sci. Rep.)",
        "matched_classifier": "xgb",
        "opt_task": "HPO (Standard SGO, 9D)",
        "fitness_type": "Accuracy (Pure)",
        "imbalance_type": "None",
    },
]
SPEC_BY_ID: Dict[str, Dict[str, str]] = {s["paper_model"]: s for s in PAPER_MODEL_SPECS}

PER_PAPER_REPRESENTATIVES: List[Tuple[str, str, str]] = [
    ("Paper1_Sen2025", "Paper1_BEE_CatBoost", "Paper 1: Sen (2025)\nBEE-CatBoost"),
    ("Paper2_Deepika2026", "Paper2_MA_SVM", "Paper 2: Deepika (2026)\nMA-SVM"),
    ("Paper3_Sowmiya2025", "Paper3_IBSSA_Stack", "Paper 3: Sowmiya (2025)\nIBSSA-Stack"),
    ("Paper4_Naik2025", "Paper4_SGO_RF", "Paper 4: Naik (2025)\nSGO-RF"),
]
PER_PAPER_EXTRAS: List[Tuple[str, str, str]] = [
    ("Paper4_Naik2025_XGB", "Paper4_SGO_XGB", "Paper 4: Naik (2025)\nSGO-XGB"),
    ("Paper2_Deepika2026_RF", "Paper2_MA_RF", "Paper 2: Deepika (2026)\nMA-RF"),
    ("Paper2_Deepika2026_KNN", "Paper2_MA_KNN", "Paper 2: Deepika (2026)\nMA-KNN"),
]
OUR_BEST_LABEL = "Our_Best_V4_ImbHPO_Stack"
OUR_BEST_DISPLAY = "Our Best (PMG-SGO)\nV4 Imb+HPO Stack"
DS_DISPLAY_META: List[Tuple[str, str]] = [
    ("cleveland", "Cleveland (Balance)"),
    ("statlog", "Statlog (Balance)"),
    ("cardio", "Cardio (Balance)"),
    ("hungarian", "Hungarian (Imbalance)"),
    ("framingham", "Framingham (Imbalance)"),
    ("brfss", "BRFSS (Imbalance)"),
]

LIT_KEY_COLS = ["paper_model", "dataset", "seed"]
COMP_METRICS = [
    "test_average_precision",
    "test_balanced_accuracy",
    "test_recall",
    "test_specificity",
    "test_f1",
    "test_mcc",
]


def _predict_pos_proba(model: Any, X: np.ndarray) -> np.ndarray:
    """Safely extract positive class probability vector."""
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        cls0 = int(model.classes_[0])
        return np.ones(len(X), dtype=float) if cls0 == 1 else np.zeros(len(X), dtype=float)
    pos_col = int(np.where(model.classes_ == 1)[0][0])
    return np.clip(proba[:, pos_col].astype(float), 1e-7, 1.0 - 1e-7)


def _binarize_sigmoid(
    x: np.ndarray,
    rng: np.random.Generator,
    non_const_mask: np.ndarray,
    stochastic: bool = True,
    complement_prob: bool = False,
) -> np.ndarray:
    """Sigmoid transfer mapping continuous vector -> binary mask with non-constant guard."""
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -10.0, 10.0)))
    if stochastic:
        r = rng.random(len(x))
        mask = (r >= sig) if complement_prob else (r < sig)
    else:
        mask = sig >= 0.5
    if np.any(non_const_mask):
        if not np.any(mask & non_const_mask):
            valid = np.where(non_const_mask)[0]
            score = (1.0 - sig[valid]) if complement_prob else sig[valid]
            mask[valid[int(np.argmax(score))]] = True
    elif not np.any(mask):
        mask[int(np.argmax(sig))] = True
    return mask.astype(bool)


def _safe_ros(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Apply in-fold RandomOverSampler safely when both classes exist and differ in count."""
    u, counts = np.unique(y, return_counts=True)
    if len(u) < 2 or len(set(counts)) <= 1:
        return X.copy(), y.copy()
    ros = RandomOverSampler(random_state=int(seed))
    return ros.fit_resample(X, y)


def _eval_paper1_bee_candidate(data: Dict[str, Any], u: np.ndarray, seed: int) -> float:
    """Inner 3-fold CV cross-entropy loss for Paper 1 (CatBoost + in-fold RandomOverSampler)."""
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
            random_seed=int(seed) + f_i,
        )
        clf.fit(X_f_tr, y_f_tr)
        oof_probs[va_i] = _predict_pos_proba(clf, X_tr[va_i])

    return float(log_loss(y_tr, oof_probs, labels=[0, 1]))


def _decode_paper1_bee_hp(u: Sequence[float], max_depth_hi: int = 10) -> Dict[str, Any]:
    u_arr = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    lr = float(np.exp(np.log(0.01) + u_arr[0] * (np.log(0.30) - np.log(0.01))))
    depth = int(round(3 + u_arr[1] * (max_depth_hi - 3)))
    depth = max(3, min(max_depth_hi, depth))
    iters = int(round(60 + u_arr[2] * (500 - 60)))
    iters = max(60, min(500, iters))
    subsample = float(0.5 + u_arr[3] * 0.5)
    l2_reg = float(1.0 + u_arr[4] * 9.0)
    return {
        "learning_rate": lr,
        "depth": depth,
        "iterations": iters,
        "subsample": subsample,
        "l2_leaf_reg": l2_reg,
    }


def _run_paper1_bee_catboost(
    data: Dict[str, Any], seed: int = 42, workers: int = 8, max_evals: int = 160, pop_size: int = 10
) -> Dict[str, Any]:
    """Replicate Sen & Bhattacharya (2025): Bees Algorithm + CatBoost + in-fold RO."""
    rng = np.random.default_rng(seed)
    t_opt0 = time.perf_counter()
    max_depth_hi = 10 if data["name"] in SMALL_DATASETS else 8

    def _batch_eval(parallel_ctx: Any, cand_vecs: List[np.ndarray]) -> List[float]:
        if parallel_ctx is not None and workers > 1 and len(cand_vecs) > 1:
            return list(parallel_ctx(delayed(_eval_paper1_bee_candidate)(data, v, seed) for v in cand_vecs))
        return [_eval_paper1_bee_candidate(data, v, seed) for v in cand_vecs]

    pop = _latin_hypercube_block(pop_size, 5, rng)
    n_evals = 0
    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        init_vecs = [pop[i] for i in range(min(pop_size, max_evals))]
        fits = np.array(_batch_eval(parallel_ctx, init_vecs), dtype=float)
        n_evals += len(init_vecs)
        pop = pop[: len(init_vecs)]
        stagnation = np.zeros(len(pop), dtype=int)
        best_idx = int(np.argmin(fits))
        best_u = pop[best_idx].copy()
        best_fit = float(fits[best_idx])

        while n_evals < max_evals:
            # Sort bees (best sites first)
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
                    cand = np.clip(pop[idx] + rng.uniform(-radius, radius, size=5), 0.0, 1.0)
                    candidates.append((idx, cand))
            # Scout bees for worst stagnant sites
            if n_evals + len(candidates) < max_evals:
                for idx in order[n_sites:]:
                    if stagnation[idx] >= 2 and (n_evals + len(candidates) < max_evals):
                        candidates.append((int(idx), rng.random(5)))
                        stagnation[idx] = 0
            if not candidates:
                break

            cand_fits = _batch_eval(parallel_ctx, [c[1] for c in candidates])
            n_evals += len(candidates)
            improved_sites: set[int] = set()
            for (site_idx, cand_u), f_val in zip(candidates, cand_fits):
                if f_val < fits[site_idx]:
                    fits[site_idx] = float(f_val)
                    pop[site_idx] = cand_u
                    improved_sites.add(site_idx)
                if f_val < best_fit:
                    best_fit = float(f_val)
                    best_u = cand_u.copy()
            for i in range(len(pop)):
                stagnation[i] = 0 if i in improved_sites else stagnation[i] + 1
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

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
        random_seed=seed,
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


def _eval_fs_accuracy_candidate(
    data: Dict[str, Any], mask: np.ndarray, clf_factory_tag: str, seed: int, penalty_w: float = 0.0
) -> float:
    """Inner 3-fold CV accuracy fitness (no imbalance mitigation) for Paper 2 / Paper 3."""
    mask_b = np.asarray(mask, dtype=bool)
    if not np.any(mask_b):
        mask_b[0] = True
    X_sub = data["trx"][:, mask_b]
    y_tr = data["tryy"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    oof_pred = np.zeros(len(y_tr), dtype=int)

    for f_i, (tr_i, va_i) in enumerate(skf.split(X_sub, y_tr)):
        X_f_tr, y_f_tr = X_sub[tr_i], y_tr[tr_i]
        X_f_va = X_sub[va_i]
        if clf_factory_tag == "svm":
            clf = SVC(C=1.0, kernel="rbf", gamma="scale", probability=False, random_state=int(seed) + f_i)
        elif clf_factory_tag == "rf":
            clf = RandomForestClassifier(n_estimators=100, random_state=int(seed) + f_i, n_jobs=1)
        else:
            k_eff = max(1, min(5, len(y_f_tr)))
            clf = KNeighborsClassifier(n_neighbors=k_eff, metric="euclidean", n_jobs=1)
        clf.fit(X_f_tr, y_f_tr)
        oof_pred[va_i] = clf.predict(X_f_va)

    acc = float(accuracy_score(y_tr, oof_pred))
    ratio = float(np.sum(mask_b)) / float(len(data["features"]))
    return (1.0 - float(penalty_w)) * (1.0 - acc) + float(penalty_w) * ratio


def _run_paper2_ma_cvd(
    data: Dict[str, Any],
    variant: str,
    seed: int = 42,
    workers: int = 8,
    pop_size: int = 16,
    t_iter: int = 10,
) -> Dict[str, Any]:
    """Replicate Deepika & Bharathi (2026): Mayfly FS (Sigmoid, pure Accuracy) + Table 8 HPO."""
    if variant not in {"svm", "rf", "knn"}:
        raise ValueError(f"Unsupported Paper 2 variant: {variant}")
    rng = np.random.default_rng(seed)
    p = len(data["features"])
    non_const = np.ptp(data["trx"], axis=0) > 1e-12
    t_opt0 = time.perf_counter()
    max_evals = pop_size * t_iter  # 160 eval budget parity

    def _batch_eval(parallel_ctx: Any, masks: List[np.ndarray]) -> List[float]:
        if parallel_ctx is not None and workers > 1 and len(masks) > 1:
            return list(parallel_ctx(delayed(_eval_fs_accuracy_candidate)(data, m, variant, seed, 0.0) for m in masks))
        return [_eval_fs_accuracy_candidate(data, m, variant, seed, 0.0) for m in masks]

    X_pop = rng.uniform(-2.0, 2.0, size=(pop_size, p))
    masks = [_binarize_sigmoid(X_pop[i], rng, non_const, stochastic=False) for i in range(pop_size)]

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    n_evals = 0
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()
        fits = np.array(_batch_eval(parallel_ctx, masks), dtype=float)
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

            # Males (Eq. 7-8 style attraction toward gbest & random mate + mutation)
            for idx in males_idx:
                rand_k = int(rng.choice(males_idx))
                r1, r2 = rng.random(p), rng.random(p)
                step = alpha * r1 * (gbest_x - X_pop[idx]) + beta * r2 * (X_pop[rand_k] - X_pop[idx])
                mut = gamma * rng.standard_normal(p) * (1.0 - t / max(1, t_iter))
                new_X[idx] = np.clip(X_pop[idx] + step + mut, -4.0, 4.0)

            # Females attracted to paired rank-matched male (Eq. 5-8)
            for k, f_idx in enumerate(females_idx):
                m_idx = males_idx[k % len(males_idx)]
                r = rng.random(p)
                dist = max(float(np.linalg.norm(X_pop[m_idx] - X_pop[f_idx])), 1e-6)
                force = np.clip((fits[f_idx] - fits[m_idx]) / dist, 0.0, 2.0)
                mut = gamma * rng.standard_normal(p) * (1.0 - t / max(1, t_iter))
                new_X[f_idx] = np.clip(X_pop[f_idx] + alpha * r * (1.0 + force) * (X_pop[m_idx] - X_pop[f_idx]) + mut, -4.0, 4.0)

            cand_idx = list(range(min(pop_size, max_evals - n_evals)))
            cand_masks = [_binarize_sigmoid(new_X[i], rng, non_const, stochastic=False) for i in cand_idx]
            cand_fits = _batch_eval(parallel_ctx, cand_masks)
            n_evals += len(cand_masks)
            for i, f_val, m_val in zip(cand_idx, cand_fits, cand_masks):
                if f_val <= fits[i]:
                    fits[i] = float(f_val)
                    X_pop[i] = new_X[i]
                    masks[i] = m_val
                if f_val < best_fit:
                    best_fit = float(f_val)
                    gbest_x = new_X[i].copy()
                    gbest_mask = m_val.copy()
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    opt_seconds = time.perf_counter() - t_opt0

    # Downstream classifier + exact Paper 2 Table 8 HPO strictly on training split
    t_fit0 = time.perf_counter()
    X_tr_s = data["trx"][:, gbest_mask]
    y_tr = data["tryy"]
    X_va_s = data["vax"][:, gbest_mask]
    X_te_s = data["fte"][:, gbest_mask]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if variant == "svm":
            gs = GridSearchCV(
                SVC(kernel="rbf", probability=True, random_state=seed),
                {"C": [0.1, 1.0, 10.0], "gamma": [0.1, 1.0]},
                cv=5,
                scoring="accuracy",
                n_jobs=workers,
            )
            gs.fit(X_tr_s, y_tr)
            clf = gs.best_estimator_
            hp_best = {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in gs.best_params_.items()}
        elif variant == "rf":
            rs = RandomizedSearchCV(
                RandomForestClassifier(random_state=seed, n_jobs=1),
                {"n_estimators": stats.randint(50, 200), "max_depth": stats.randint(3, 10)},
                n_iter=15,
                cv=5,
                scoring="accuracy",
                random_state=seed,
                n_jobs=workers,
            )
            rs.fit(X_tr_s, y_tr)
            clf = rs.best_estimator_
            hp_best = {k: int(v) for k, v in rs.best_params_.items()}
        else:
            hp_best = {"n_neighbors": 5, "metric": "euclidean"}
            clf = KNeighborsClassifier(n_neighbors=5, metric="euclidean", n_jobs=1)
            clf.fit(X_tr_s, y_tr)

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


def _run_paper3_ibssa_stack(
    data: Dict[str, Any], seed: int = 42, workers: int = 8, n_salps: int = 13, t_iter: int = 30
) -> Dict[str, Any]:
    """Replicate Sowmiya et al. (2025): IBSSA-OBL-GWO FS (KNN, Eq.11) + Fixed Stacking."""
    rng = np.random.default_rng(seed)
    p = len(data["features"])
    non_const = np.ptp(data["trx"], axis=0) > 1e-12
    t_opt0 = time.perf_counter()

    def _batch_eval(parallel_ctx: Any, masks: List[np.ndarray]) -> List[float]:
        if parallel_ctx is not None and workers > 1 and len(masks) > 1:
            return list(parallel_ctx(delayed(_eval_fs_accuracy_candidate)(data, m, "knn", seed, 0.01) for m in masks))
        return [_eval_fs_accuracy_candidate(data, m, "knn", seed, 0.01) for m in masks]

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    n_evals = 0
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        # Eq. 1-4: Opposition-Based Initialization in [0, 1]^p
        Y_init = rng.random((n_salps, p))
        OY_init = 1.0 - Y_init
        pool_Y = np.vstack([Y_init, OY_init])
        pool_masks = [_binarize_sigmoid(pool_Y[i], rng, non_const, stochastic=True, complement_prob=True) for i in range(len(pool_Y))]
        pool_fits = np.array(_batch_eval(parallel_ctx, pool_masks), dtype=float)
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
            # Eq. 6: c1 = 2 * exp(-(4 * a / A)^2)
            c1 = 2.0 * math.exp(-((4.0 * it / max(1, t_iter)) ** 2))
            order = np.argsort(fits)
            a_i, b_i, d_i = order[0], order[min(1, n_salps - 1)], order[min(2, n_salps - 1)]
            y_leader_gwo = (Y[a_i] + Y[b_i] + Y[d_i]) / 3.0  # Eq. 7

            new_Y = Y.copy()
            for i in range(n_salps):
                if i == 0:
                    c2 = rng.random(p)
                    c3 = rng.random(p)
                    step = c1 * c2
                    new_Y[i] = np.where(c3 < 0.5, food_pos - step, food_pos + step)
                else:
                    # Eq. 8: GWO 3-leader modified follower
                    new_Y[i] = 0.5 * (Y[i] + y_leader_gwo)
            new_Y = np.clip(new_Y, 0.0, 1.0)
            new_masks = [_binarize_sigmoid(new_Y[i], rng, non_const, stochastic=True, complement_prob=True) for i in range(n_salps)]
            new_fits = _batch_eval(parallel_ctx, new_masks)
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
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    opt_seconds = time.perf_counter() - t_opt0

    # Downstream Stacking exact Paper 3 Sec. 3.3 & 4.2
    t_fit0 = time.perf_counter()
    X_tr_s = data["trx"][:, gbest_mask]
    y_tr = data["tryy"]
    X_va_s = data["vax"][:, gbest_mask]
    X_te_s = data["fte"][:, gbest_mask]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimators = [
            ("rf", RandomForestClassifier(n_estimators=555, max_depth=14, max_leaf_nodes=6, random_state=seed, n_jobs=1)),
            ("svm", SVC(C=2.59, kernel="rbf", gamma=0.1, probability=True, random_state=seed)),
            ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32, 16), learning_rate_init=0.053, max_iter=300, random_state=seed)),
        ]
        meta_svm = SVC(kernel="rbf", probability=True, random_state=seed)
        clf = StackingClassifier(estimators=estimators, final_estimator=meta_svm, cv=3, n_jobs=1)
        clf.fit(X_tr_s, y_tr)
        va_prob = _predict_pos_proba(clf, X_va_s)
        va_pred = clf.predict(X_va_s).astype(int)
        te_prob = _predict_pos_proba(clf, X_te_s)
        te_pred = clf.predict(X_te_s).astype(int)
    fit_seconds = time.perf_counter() - t_fit0

    hp_desc = {
        "level0": ["RF(555,d=14,leaves=6)", "SVM(C=2.59,rbf,g=0.1)", "MLP(64-32-16,lr=0.053)"],
        "meta": "SVC(rbf)",
    }
    return {
        "mask": gbest_mask,
        "best_params": hp_desc,
        "best_fit": best_fit,
        "n_evals": n_evals,
        "opt_seconds": opt_seconds,
        "fit_seconds": fit_seconds,
        "va_prob": va_prob,
        "va_pred": va_pred,
        "te_prob": te_prob,
        "te_pred": te_pred,
    }


def _decode_paper4_hp(u: np.ndarray, variant: str, n_features: int) -> Dict[str, Any]:
    """Decode normalized vector -> exact Paper 4 (Naik et al., 2025) RF (8D) or XGB (9D) HP."""
    x = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    if variant == "rf":
        bootstrap = bool(x[5] >= 0.5)
        leaf = max(1, min(n_features, int(round(1 + x[3] * max(0, n_features - 1)))))
        max_feat = max(1, min(n_features, int(round(1 + x[4] * max(0, n_features - 1)))))
        return {
            "n_estimators": max(10, min(1000, int(round(10 + x[0] * 990)))),
            "max_depth": max(5, min(50, int(round(5 + x[1] * 45)))),
            "min_samples_split": max(2, min(10, int(round(2 + x[2] * 8)))),
            "min_samples_leaf": leaf,
            "max_features": max_feat,
            "bootstrap": bootstrap,
            "criterion": "entropy" if x[6] >= 0.5 else "gini",
            "max_samples": float(0.25 + x[7] * 0.50) if bootstrap else None,
        }
    return {
        "n_estimators": max(50, min(500, int(round(50 + x[0] * 450)))),
        "max_depth": max(3, min(15, int(round(3 + x[1] * 12)))),
        "subsample": float(0.1 + x[2] * 0.8),
        "learning_rate": float(np.exp(np.log(0.0001) + x[3] * (np.log(0.2) - np.log(0.0001)))),
        "gamma": float(0.0 + x[4] * 10.0),
        "colsample_bytree": float(0.1 + x[5] * 0.9),
        "min_child_weight": float(1.0 + x[6] * 9.0),
        "reg_alpha": float(np.exp(np.log(0.001) + x[7] * (np.log(10.0) - np.log(0.001)))),
        "colsample_bylevel": float(0.1 + x[8] * 0.9),
    }


def _build_paper4_clf(variant: str, hp: Dict[str, Any], seed: int) -> Any:
    if variant == "rf":
        return RandomForestClassifier(
            n_estimators=int(hp["n_estimators"]),
            max_depth=int(hp["max_depth"]),
            min_samples_split=int(hp["min_samples_split"]),
            min_samples_leaf=int(hp["min_samples_leaf"]),
            max_features=int(hp["max_features"]),
            bootstrap=bool(hp["bootstrap"]),
            criterion=str(hp["criterion"]),
            max_samples=hp["max_samples"] if hp["bootstrap"] else None,
            n_jobs=1,
            random_state=int(seed),
        )
    return XGBClassifier(
        n_estimators=int(hp["n_estimators"]),
        max_depth=int(hp["max_depth"]),
        subsample=float(hp["subsample"]),
        learning_rate=float(hp["learning_rate"]),
        gamma=float(hp["gamma"]),
        colsample_bytree=float(hp["colsample_bytree"]),
        min_child_weight=float(hp["min_child_weight"]),
        reg_alpha=float(hp["reg_alpha"]),
        colsample_bylevel=float(hp["colsample_bylevel"]),
        tree_method="hist",
        eval_metric="logloss",
        verbosity=0,
        n_jobs=1,
        random_state=int(seed),
    )


def _eval_paper4_sgo_candidate(data: Dict[str, Any], variant: str, u: np.ndarray, seed: int) -> float:
    """Inner 3-fold CV (1 - Accuracy) for Paper 4 SGO-RF / SGO-XGB (no imbalance)."""
    hp = _decode_paper4_hp(u, variant, len(data["features"]))
    X_tr, y_tr = data["trx"], data["tryy"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    oof_pred = np.zeros(len(y_tr), dtype=int)
    for f_i, (tr_i, va_i) in enumerate(skf.split(X_tr, y_tr)):
        clf = _build_paper4_clf(variant, hp, seed=int(seed) + f_i)
        clf.fit(X_tr[tr_i], y_tr[tr_i])
        oof_pred[va_i] = clf.predict(X_tr[va_i])
    return 1.0 - float(accuracy_score(y_tr, oof_pred))


def _run_paper4_sgo_tree(
    data: Dict[str, Any], variant: str, seed: int = 42, workers: int = 8, pop_size: int = 10, max_evals: int = 160
) -> Dict[str, Any]:
    """Replicate Naik et al. (2025): Standard Single-Group SGO + Pure Accuracy on RF/XGB."""
    if variant not in {"rf", "xgb"}:
        raise ValueError(f"Unsupported Paper 4 variant: {variant}")
    dim = 8 if variant == "rf" else 9
    rng = np.random.default_rng(seed)
    t_opt0 = time.perf_counter()

    def _batch_eval(parallel_ctx: Any, vecs: List[np.ndarray]) -> List[float]:
        if parallel_ctx is not None and workers > 1 and len(vecs) > 1:
            return list(parallel_ctx(delayed(_eval_paper4_sgo_candidate)(data, variant, v, seed) for v in vecs))
        return [_eval_paper4_sgo_candidate(data, variant, v, seed) for v in vecs]

    pop = _latin_hypercube_block(pop_size, dim, rng)
    n_evals = 0
    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()
        init_vecs = [pop[i] for i in range(min(pop_size, max_evals))]
        fits = np.array(_batch_eval(parallel_ctx, init_vecs), dtype=float)
        n_evals += len(init_vecs)
        pop = pop[: len(init_vecs)]
        best_idx = int(np.argmin(fits))
        gbest_u = pop[best_idx].copy()
        best_fit = float(fits[best_idx])

        while n_evals < max_evals:
            # Phase 1: Improving (Eq. 1, c=0.2)
            k_p1 = min(len(pop), max_evals - n_evals)
            p1_vecs = [_sgo_improving_update(pop[i], gbest_u, rng, c=0.2) for i in range(k_p1)]
            if not p1_vecs:
                break
            p1_fits = _batch_eval(parallel_ctx, p1_vecs)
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

            # Phase 2: Acquiring (Eq. 2)
            k_p2 = min(len(pop), max_evals - n_evals)
            p2_vecs: List[np.ndarray] = []
            for i in range(k_p2):
                peers = [idx for idx in range(len(pop)) if idx != i]
                j = int(rng.choice(peers)) if peers else i
                p2_vecs.append(_sgo_acquiring_update(pop[i], pop[j], gbest_u, bool(fits[j] < fits[i]), rng))
            if not p2_vecs:
                break
            p2_fits = _batch_eval(parallel_ctx, p2_vecs)
            n_evals += len(p2_vecs)
            for i in range(k_p2):
                if p2_fits[i] < fits[i]:
                    fits[i] = float(p2_fits[i])
                    pop[i] = p2_vecs[i]
                if fits[i] < best_fit:
                    best_fit = float(fits[i])
                    gbest_u = pop[i].copy()
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    opt_seconds = time.perf_counter() - t_opt0
    best_hp = _decode_paper4_hp(gbest_u, variant, len(data["features"]))

    t_fit0 = time.perf_counter()
    clf = _build_paper4_clf(variant, best_hp, seed=seed)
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


def run_single_paper_model(
    data: Dict[str, Any], paper_model: str, seed: int = 42, workers: int = 8, smoke: bool = False
) -> Dict[str, Any]:
    """Dispatch exact replicated pipeline for any of the 7 paper benchmark models."""
    if paper_model == "Paper1_BEE_CatBoost":
        out = _run_paper1_bee_catboost(data, seed=seed, workers=workers, max_evals=8 if smoke else 160, pop_size=4 if smoke else 10)
    elif paper_model.startswith("Paper2_MA_"):
        variant = paper_model.replace("Paper2_MA_", "").lower()
        out = _run_paper2_ma_cvd(data, variant=variant, seed=seed, workers=workers, pop_size=4 if smoke else 16, t_iter=2 if smoke else 10)
    elif paper_model == "Paper3_IBSSA_Stack":
        out = _run_paper3_ibssa_stack(data, seed=seed, workers=workers, n_salps=4 if smoke else 13, t_iter=2 if smoke else 30)
    elif paper_model.startswith("Paper4_SGO_"):
        variant = paper_model.replace("Paper4_SGO_", "").lower()
        out = _run_paper4_sgo_tree(data, variant=variant, seed=seed, workers=workers, pop_size=4 if smoke else 10, max_evals=8 if smoke else 160)
    else:
        raise ValueError(f"Unknown paper_model: {paper_model}")

    spec = SPEC_BY_ID[paper_model]
    mask = np.asarray(out["mask"], dtype=bool)
    sel_feats = [f for f, m in zip(data["features"], mask) if m]
    n_tot = len(data["features"])
    n_sel = len(sel_feats)
    row: Dict[str, Any] = {
        "paper_model": paper_model,
        "paper_ref": spec["paper_ref"],
        "matched_classifier": spec["matched_classifier"],
        "classifier": spec["matched_classifier"],
        "dataset": data["name"],
        "regime": "Balance" if data["name"] in BALANCE_GROUP else "Imbalance",
        "seed": int(seed),
        "opt_task": spec["opt_task"],
        "fitness_type": spec["fitness_type"],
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


def run_4paper_benchmarks(
    root_dir: str | Path = ".",
    workers: int = 8,
    seeds: Sequence[int] = (42, 52, 62),
    datasets: Sequence[str] = DATASETS6,
    models: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Run all requested replicated comparison paper models resume-safely."""
    root = Path(root_dir)
    out_csv = root / "lit_exp_replicated_4papers.csv"
    data_dir = root / "data"
    model_ids = list(models) if models is not None else [s["paper_model"] for s in PAPER_MODEL_SPECS]

    existing = _load_existing_df(out_csv)
    done = _done_keys(existing, key_cols=LIT_KEY_COLS)
    total = len(seeds) * len(model_ids) * len(datasets)
    idx = 0

    for seed in seeds:
        for pm_id in model_ids:
            for ds_name in datasets:
                idx += 1
                key = (pm_id, ds_name, int(seed))
                if key in done:
                    print(f"[LIT {idx:2d}/{total}] SKIP (sudah ada): {pm_id:20s} | {ds_name:10s} | seed={seed}")
                    continue

                print(f"[LIT {idx:2d}/{total}] RUN  : {pm_id:20s} | {ds_name:10s} | seed={seed} ...", flush=True)
                data = load_dataset(ds_name, data_dir=data_dir)
                row = run_single_paper_model(data, paper_model=pm_id, seed=int(seed), workers=workers, smoke=False)
                _upsert_rows(out_csv, [row], LIT_KEY_COLS)
                done.add(key)
                print(
                    f"    DONE -> AP={row['test_average_precision']:.4f} BA={row['test_balanced_accuracy']:.4f} "
                    f"RecPos={row['test_recall']:.4f} RecNeg(Spec)={row['test_specificity']:.4f} "
                    f"Feat={row['n_selected']}/{row['n_features_total']} (opt={row['opt_seconds']:.1f}s, fit={row['fit_seconds']:.1f}s)",
                    flush=True,
                )

    return _load_existing_df(out_csv)


def _load_matched_comparison_frames(root: Path, lit_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Aggregate lit_df over seeds and align 1-to-1 to the 42 (dataset, paper_model) blocks."""
    group_cols = ["dataset", "paper_model", "matched_classifier", "paper_ref", "fitness_type", "regime"]
    num_cols = [c for c in COMP_METRICS + ["n_selected", "n_features_total", "opt_seconds", "fit_seconds"] if c in lit_df.columns]
    lit_agg = lit_df.groupby(group_cols, as_index=False)[num_cols].mean()
    base_keys = lit_agg[group_cols].drop_duplicates()

    sources = [
        ("V2.1_Joint2_FS_HPO", "rj2_exp3b_joint.csv", "bmao"),
        ("V3_Imb_only", "pg_exp0_imb_only.csv", None),
        ("V3_Imb_FS", "pg_exp1_imb_fs.csv", None),
        ("V3_Imb_HPO", "pg_exp2_imb_hpo.csv", None),
        ("V3_Joint3", "pg_exp3_joint3.csv", None),
        ("V4_Imb_only", "v4_exp0_imb_only.csv", None),
        ("V4_Imb_FS", "v4_exp1_imb_fs.csv", None),
        ("V4_Imb_HPO", "v4_exp2_imb_hpo.csv", None),
        ("V4_Joint3", "v4_exp3_joint3.csv", None),
    ]

    frames: Dict[str, pd.DataFrame] = {"Prior_4Papers": lit_agg}
    for lbl, fname, fs_filter in sources:
        p = root / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if fs_filter is not None and "fs_optimizer" in df.columns:
            df = df[df["fs_optimizer"] == fs_filter].copy()
        if "seed" in df.columns and (df["seed"] == 42).any():
            df = df[df["seed"] == 42].copy()
        merged = base_keys.merge(
            df,
            left_on=["dataset", "matched_classifier"],
            right_on=["dataset", "classifier"],
            how="inner",
        )
        if not merged.empty:
            frames[lbl] = merged
    return frames


def _compute_lit_statistics(
    root: Path, frames: Dict[str, pd.DataFrame]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Friedman, Nemenyi CD, and Wilcoxon+Holm across All 6 DS, Data Balance, and Data Imbalance."""
    ordered = list(frames.keys())
    fr_rows: List[Dict[str, Any]] = []
    nem_rows: List[Dict[str, Any]] = []
    pw_rows: List[Dict[str, Any]] = []

    if len(ordered) < 3:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    strata = [
        ("all_6_datasets", set(DATASETS6)),
        ("data_balance", set(BALANCE_GROUP)),
        ("data_imbalance", set(IMBALANCE_GROUP)),
    ]

    for stratum, ds_set in strata:
        key_sets = [
            set(zip(frames[m][frames[m]["dataset"].isin(ds_set)]["dataset"], frames[m][frames[m]["dataset"].isin(ds_set)]["paper_model"]))
            for m in ordered
        ]
        common_keys = sorted(set.intersection(*key_sets)) if key_sets else []
        if len(common_keys) < 3:
            continue

        for metric in COMP_METRICS:
            mat = np.zeros((len(common_keys), len(ordered)), dtype=float)
            for j, m in enumerate(ordered):
                sub = frames[m][frames[m]["dataset"].isin(ds_set)].set_index(["dataset", "paper_model"])
                mat[:, j] = [float(sub.loc[k, metric]) for k in common_keys]

            try:
                _, p_fr = stats.friedmanchisquare(*[mat[:, j] for j in range(len(ordered))])
            except Exception:
                p_fr = 1.0
            fr_rows.append(
                {
                    "stratum": stratum,
                    "metric": metric,
                    "n_blocks": len(common_keys),
                    "k": len(ordered),
                    "p": float(p_fr) if np.isfinite(p_fr) else 1.0,
                }
            )

            if metric in {"test_average_precision", "test_balanced_accuracy", "test_recall", "test_specificity"}:
                ranks = np.array([stats.rankdata(-row) for row in mat])
                mean_ranks = ranks.mean(axis=0)
                k = len(ordered)
                n_b = len(common_keys)
                q_alpha = {
                    3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
                    8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
                }.get(k, 3.268)
                cd = q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_b))
                for j, m in enumerate(ordered):
                    nem_rows.append(
                        {
                            "stratum": stratum,
                            "metric": metric,
                            "method": m,
                            "mean_rank": float(mean_ranks[j]),
                            "n_blocks": n_b,
                            "cd": float(cd),
                        }
                    )

        # Pairwise Wilcoxon + Holm: anchor Prior_4Papers vs all 9 methods + V4_Joint3 vs all others
        for anchor in [a for a in ["V4_Joint3", "V4_Imb_HPO", "Prior_4Papers"] if a in ordered]:
            others = [m for m in ordered if m != anchor]
            sub_a = frames[anchor][frames[anchor]["dataset"].isin(ds_set)].set_index(["dataset", "paper_model"])
            for metric in COMP_METRICS:
                a = np.array([float(sub_a.loc[k, metric]) for k in common_keys])
                raw: List[Dict[str, Any]] = []
                pvals: List[float] = []
                for other in others:
                    sub_b = frames[other][frames[other]["dataset"].isin(ds_set)].set_index(["dataset", "paper_model"])
                    b = np.array([float(sub_b.loc[k, metric]) for k in common_keys])
                    p_w = _safe_wilcoxon(a, b)
                    pvals.append(p_w)
                    raw.append(
                        {
                            "stratum": stratum,
                            "anchor": anchor,
                            "comparison": f"{anchor}_vs_{other}",
                            "metric": metric,
                            "n": len(common_keys),
                            "mean_a": float(np.mean(a)),
                            "mean_b": float(np.mean(b)),
                            "mean_diff": float(np.mean(a - b)),
                            "p_wilcoxon": p_w,
                        }
                    )
                for row, ph in zip(raw, _holm_bonferroni(pvals)):
                    row["p_holm"] = ph
                    row["sig_holm"] = bool(ph < 0.05)
                    pw_rows.append(row)

    fr_df = pd.DataFrame(fr_rows)
    nem_df = pd.DataFrame(nem_rows)
    pw_df = pd.DataFrame(pw_rows)
    fr_df.to_csv(root / "lit_comp_friedman.csv", index=False)
    nem_df.to_csv(root / "lit_comp_nemenyi.csv", index=False)
    pw_df.to_csv(root / "lit_comp_pairwise.csv", index=False)
    return fr_df, nem_df, pw_df


def _generate_4paper_figures(
    fig_dir: Path, frames: Dict[str, pd.DataFrame], nem_df: pd.DataFrame
) -> List[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    # Fig 1: 3-Strata Bar Comparison (All 6 DS, Balance, Imbalance)
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 13))
    for r_i, (lbl, ds_list) in enumerate([
        ("Overall — All 6 Datasets (42 Matched Blocks)", DATASETS6),
        ("Data Balance — Cleveland, Statlog, Cardio (21 Blocks)", BALANCE_GROUP),
        ("Data Imbalance — BRFSS, Framingham, Hungarian (21 Blocks)", IMBALANCE_GROUP),
    ]):
        rows = []
        for m, df in frames.items():
            sub = df[df["dataset"].isin(ds_list)]
            rows.append(
                {
                    "Method": m,
                    "AP": sub["test_average_precision"].mean(),
                    "BA": sub["test_balanced_accuracy"].mean(),
                    "RecPos": sub["test_recall"].mean(),
                    "RecNeg(Spec)": sub["test_specificity"].mean(),
                }
            )
        tdf = pd.DataFrame(rows).set_index("Method")
        tdf[["AP", "BA"]].plot(kind="bar", ax=axes[r_i, 0], rot=25, color=["#1b9e77", "#386cb0"])
        axes[r_i, 0].set_title(f"{lbl} — AP & BA")
        axes[r_i, 0].set_ylim(0, 1.0)
        axes[r_i, 0].grid(axis="y", alpha=0.3)

        tdf[["RecPos", "RecNeg(Spec)"]].plot(kind="bar", ax=axes[r_i, 1], rot=25, color=["#e7298a", "#7570b3"])
        axes[r_i, 1].set_title(f"{lbl} — Positive Recall vs Negative Recall")
        axes[r_i, 1].set_ylim(0, 1.0)
        axes[r_i, 1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p1 = fig_dir / "fig1_4papers_vs_pmgsgo_3strata.png"
    plt.savefig(p1, dpi=300)
    plt.close(fig)
    generated.append(p1.name)

    # Fig 2: Fitness Audit Scatter (RecPos vs RecNeg on Data Imbalance)
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    lit_df = frames["Prior_4Papers"]
    lit_imb = lit_df[lit_df["dataset"].isin(IMBALANCE_GROUP)]
    for pm, grp in lit_imb.groupby("paper_model"):
        x = grp["test_recall"].mean()
        y = grp["test_specificity"].mean()
        ap = grp["test_average_precision"].mean()
        is_ce = "LogLoss" in str(grp["fitness_type"].iloc[0])
        ax.scatter(x, y, s=150, marker="X" if not is_ce else "^", color="#d95f02" if not is_ce else "#e6ab02", alpha=0.9)
        ax.annotate(f"{pm}\n(AP={ap:.3f})", (x, y), xytext=(6, -4), textcoords="offset points", fontsize=8)

    for m, col, mk in [
        ("V2.1_Joint2_FS_HPO", "#7570b3", "s"),
        ("V3_Joint3", "#66a61e", "D"),
        ("V4_Imb_HPO", "#386cb0", "P"),
        ("V4_Joint3", "#1b9e77", "*"),
    ]:
        if m not in frames:
            continue
        sub = frames[m][frames[m]["dataset"].isin(IMBALANCE_GROUP)]
        x = sub["test_recall"].mean()
        y = sub["test_specificity"].mean()
        ap = sub["test_average_precision"].mean()
        ax.scatter(x, y, s=260 if m == "V4_Joint3" else 170, marker=mk, color=col, edgecolor="black", linewidth=0.7, label=f"{m} (AP={ap:.3f})")
        ax.annotate(m, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold" if "V4" in m else "normal")

    ax.set_xlabel("Recall Kelas Positif / Sensitivity (Sakit)", fontsize=10.5)
    ax.set_ylabel("Recall Kelas Negatif / Specificity (Sehat)", fontsize=10.5)
    ax.set_title("Audit Efektivitas Fitness pada Data Imbalance: Accuracy-Only Papers vs F_AP+BA (PMG-SGO)", fontsize=11)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.5, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    p2 = fig_dir / "fig2_fitness_audit_pos_vs_neg_recall.png"
    plt.savefig(p2, dpi=300)
    plt.close(fig)
    generated.append(p2.name)

    # Fig 3: Per-Paper Head-to-Head on Data Imbalance
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    pms = [s["paper_model"] for s in PAPER_MODEL_SPECS]
    comp_keys = [k for k in ["Prior_4Papers", "V2.1_Joint2_FS_HPO", "V3_Joint3", "V4_Imb_HPO", "V4_Joint3"] if k in frames]
    for ax, metric, title in [
        (axes[0], "test_balanced_accuracy", "Head-to-Head Balanced Accuracy (Data Imbalance)"),
        (axes[1], "test_recall", "Head-to-Head Positive Recall (Data Imbalance)"),
    ]:
        hrows = []
        for pm in pms:
            r: Dict[str, Any] = {"Paper_Model": pm}
            for k in comp_keys:
                sub = frames[k][(frames[k]["paper_model"] == pm) & (frames[k]["dataset"].isin(IMBALANCE_GROUP))]
                r[k] = sub[metric].mean() if not sub.empty else np.nan
            hrows.append(r)
        hdf = pd.DataFrame(hrows).set_index("Paper_Model")
        hdf.plot(kind="bar", ax=ax, rot=22)
        ax.set_title(title)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7.5)
    plt.tight_layout()
    p3 = fig_dir / "fig3_per_paper_head_to_head.png"
    plt.savefig(p3, dpi=300)
    plt.close(fig)
    generated.append(p3.name)

    # Fig 4: Nemenyi Ranks across 3 Strata (AP, BA, RecPos)
    if not nem_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
        for ax, st_name, title in zip(
            axes,
            ["all_6_datasets", "data_balance", "data_imbalance"],
            ["All 6 Datasets", "Data Balance", "Data Imbalance"],
        ):
            sub = nem_df[(nem_df["stratum"] == st_name) & (nem_df["metric"].isin(["test_average_precision", "test_balanced_accuracy", "test_recall"]))]
            if sub.empty:
                continue
            piv = sub.pivot(index="method", columns="metric", values="mean_rank")
            piv = piv.rename(columns={"test_average_precision": "AP", "test_balanced_accuracy": "BA", "test_recall": "RecPos"})
            piv = piv.sort_values("BA")
            piv.plot(kind="barh", ax=ax)
            ax.invert_yaxis()
            ax.set_xlabel("Nemenyi Mean Rank (Lebih Kecil = Lebih Baik)")
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.3)
        plt.suptitle("Perbandingan Peringkat Rata-Rata Nemenyi (4 Paper vs V2.1, V3, & V4)", fontsize=12)
        plt.tight_layout()
        p4 = fig_dir / "fig4_nemenyi_ranks_comparison.png"
        plt.savefig(p4, dpi=300)
        plt.close(fig)
        generated.append(p4.name)

    return generated


def _compute_multiseed_lit_comparison(
    root: Path, lit_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute 3-seed stability (all 7 paper models) + exact 3-seed matched stats on cat/stack/svm."""
    if lit_df.empty or lit_df["seed"].nunique() < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # Table A: 3-seed stability across all 7 paper models (mean +- within-dataset SD)
    stab_rows: List[Dict[str, Any]] = []
    per_ds = (
        lit_df.groupby(["paper_model", "matched_classifier", "regime", "dataset"])
        .agg(
            ap_m=("test_average_precision", "mean"),
            ap_s=("test_average_precision", "std"),
            ba_m=("test_balanced_accuracy", "mean"),
            ba_s=("test_balanced_accuracy", "std"),
            rp_m=("test_recall", "mean"),
            rp_s=("test_recall", "std"),
            rn_m=("test_specificity", "mean"),
            rn_s=("test_specificity", "std"),
        )
        .reset_index()
    )
    for st_lbl, ds_set in [("All_6_DS", set(DATASETS6)), ("Data_Balance", set(BALANCE_GROUP)), ("Data_Imbalance", set(IMBALANCE_GROUP))]:
        sub = per_ds[per_ds["dataset"].isin(ds_set)]
        for pm, grp in sub.groupby("paper_model"):
            stab_rows.append(
                {
                    "Stratum": st_lbl,
                    "Paper_Model": pm,
                    "Clf": grp["matched_classifier"].iloc[0],
                    "AP_Mean": grp["ap_m"].mean(),
                    "AP_SD": grp["ap_s"].mean(),
                    "BA_Mean": grp["ba_m"].mean(),
                    "BA_SD": grp["ba_s"].mean(),
                    "RecPos_Mean": grp["rp_m"].mean(),
                    "RecPos_SD": grp["rp_s"].mean(),
                    "RecNeg_Mean": grp["rn_m"].mean(),
                    "RecNeg_SD": grp["rn_s"].mean(),
                }
            )
    stab_df = pd.DataFrame(stab_rows)

    # Table B: Exact 3-seed (dataset, paper_model, seed) match on cat/svm/stack vs V3 & V4 Multi-Seed
    ms_clfs = {"cat", "svm", "stack"}
    lit_ms = lit_df[lit_df["matched_classifier"].isin(ms_clfs)].copy()
    base_keys = lit_ms[["dataset", "paper_model", "matched_classifier", "seed", "regime"]].drop_duplicates()

    ms_frames: Dict[str, pd.DataFrame] = {"Prior_Papers_3Seed": lit_ms}
    for lbl, fname in [
        ("V3_MS_Joint3", "pg_exp4_multiseed.csv"),
        ("V4_MS_Imb_HPO", "v4_exp4_multiseed_imb_hpo.csv"),
        ("V4_MS_Joint3", "v4_exp4_multiseed_joint3.csv"),
    ]:
        p = root / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        merged = base_keys.merge(
            df,
            left_on=["dataset", "matched_classifier", "seed"],
            right_on=["dataset", "classifier", "seed"],
            how="inner",
        )
        if not merged.empty:
            ms_frames[lbl] = merged

    ms_summary_rows: List[Dict[str, Any]] = []
    ms_fr_rows: List[Dict[str, Any]] = []
    ms_pw_rows: List[Dict[str, Any]] = []
    ordered_ms = list(ms_frames.keys())
    if len(ordered_ms) >= 2:
        for stratum, ds_set in [("all_6_datasets", set(DATASETS6)), ("data_balance", set(BALANCE_GROUP)), ("data_imbalance", set(IMBALANCE_GROUP))]:
            key_sets = [
                set(zip(
                    ms_frames[m][ms_frames[m]["dataset"].isin(ds_set)]["dataset"],
                    ms_frames[m][ms_frames[m]["dataset"].isin(ds_set)]["paper_model"],
                    ms_frames[m][ms_frames[m]["dataset"].isin(ds_set)]["seed"],
                ))
                for m in ordered_ms
            ]
            common_keys = sorted(set.intersection(*key_sets)) if key_sets else []
            if len(common_keys) < 3:
                continue

            for m in ordered_ms:
                sub_m = ms_frames[m][ms_frames[m]["dataset"].isin(ds_set)].set_index(["dataset", "paper_model", "seed"]).loc[common_keys].reset_index()
                ms_summary_rows.append(
                    {
                        "Stratum": stratum,
                        "Metode": m,
                        "N_Blok": len(sub_m),
                        "AP": sub_m["test_average_precision"].mean(),
                        "BA": sub_m["test_balanced_accuracy"].mean(),
                        "Recall_Pos": sub_m["test_recall"].mean(),
                        "Recall_Neg(Spec)": sub_m["test_specificity"].mean(),
                        "F1": sub_m["test_f1"].mean(),
                        "MCC": sub_m["test_mcc"].mean(),
                    }
                )

            if len(ordered_ms) >= 3:
                for metric in COMP_METRICS:
                    mat = np.zeros((len(common_keys), len(ordered_ms)), dtype=float)
                    for j, m in enumerate(ordered_ms):
                        sub = ms_frames[m][ms_frames[m]["dataset"].isin(ds_set)].set_index(["dataset", "paper_model", "seed"])
                        mat[:, j] = [float(sub.loc[k, metric]) for k in common_keys]
                    try:
                        _, p_fr = stats.friedmanchisquare(*[mat[:, j] for j in range(len(ordered_ms))])
                    except Exception:
                        p_fr = 1.0
                    ms_fr_rows.append(
                        {"stratum": stratum, "metric": metric, "n_blocks": len(common_keys), "k": len(ordered_ms), "p": float(p_fr) if np.isfinite(p_fr) else 1.0}
                    )

            for anchor in [a for a in ["V4_MS_Joint3", "V4_MS_Imb_HPO"] if a in ordered_ms]:
                others = [m for m in ordered_ms if m != anchor]
                sub_a = ms_frames[anchor][ms_frames[anchor]["dataset"].isin(ds_set)].set_index(["dataset", "paper_model", "seed"])
                for metric in COMP_METRICS:
                    a = np.array([float(sub_a.loc[k, metric]) for k in common_keys])
                    raw: List[Dict[str, Any]] = []
                    pvals: List[float] = []
                    for other in others:
                        sub_b = ms_frames[other][ms_frames[other]["dataset"].isin(ds_set)].set_index(["dataset", "paper_model", "seed"])
                        b = np.array([float(sub_b.loc[k, metric]) for k in common_keys])
                        p_w = _safe_wilcoxon(a, b)
                        pvals.append(p_w)
                        raw.append(
                            {
                                "stratum": stratum,
                                "anchor": anchor,
                                "comparison": f"{anchor}_vs_{other}",
                                "metric": metric,
                                "n": len(common_keys),
                                "mean_a": float(np.mean(a)),
                                "mean_b": float(np.mean(b)),
                                "mean_diff": float(np.mean(a - b)),
                                "p_wilcoxon": p_w,
                            }
                        )
                    for row, ph in zip(raw, _holm_bonferroni(pvals)):
                        row["p_holm"] = ph
                        row["sig_holm"] = bool(ph < 0.05)
                        ms_pw_rows.append(row)

    ms_fr_df = pd.DataFrame(ms_fr_rows)
    ms_pw_df = pd.DataFrame(ms_pw_rows)
    ms_fr_df.to_csv(root / "lit_comp_multiseed_friedman.csv", index=False)
    ms_pw_df.to_csv(root / "lit_comp_multiseed_pairwise.csv", index=False)
    return stab_df, pd.DataFrame(ms_summary_rows), ms_fr_df, ms_pw_df


def _run_paired_entity_stats(
    entity_frames: Dict[str, pd.DataFrame],
    primary_names: List[str],
    extra_names: List[str],
    anchor: str,
    ds_set: set[str],
    stratum: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute k-way Friedman, Nemenyi ranks, and pairwise Wilcoxon+Holm on exact (dataset, seed) blocks."""
    key_sets = [
        set(zip(entity_frames[m][entity_frames[m]["dataset"].isin(ds_set)]["dataset"], entity_frames[m][entity_frames[m]["dataset"].isin(ds_set)]["seed"]))
        for m in primary_names
    ]
    common_keys = sorted(set.intersection(*key_sets)) if key_sets else []
    if len(common_keys) < 3:
        return [], [], []

    fr_rows: List[Dict[str, Any]] = []
    nem_rows: List[Dict[str, Any]] = []
    pw_rows: List[Dict[str, Any]] = []
    q_map = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}
    k = len(primary_names)
    n_b = len(common_keys)
    cd = q_map.get(k, 2.728) * math.sqrt(k * (k + 1) / (6.0 * n_b))

    sub_a = entity_frames[anchor][entity_frames[anchor]["dataset"].isin(ds_set)].set_index(["dataset", "seed"])
    others_primary = [m for m in primary_names if m != anchor]

    for metric in COMP_METRICS:
        mat = np.zeros((n_b, k), dtype=float)
        for j, m in enumerate(primary_names):
            sub_m = entity_frames[m][entity_frames[m]["dataset"].isin(ds_set)].set_index(["dataset", "seed"])
            mat[:, j] = [float(sub_m.loc[key, metric]) for key in common_keys]
        try:
            _, p_fr = stats.friedmanchisquare(*[mat[:, j] for j in range(k)])
        except Exception:
            p_fr = 1.0
        fr_rows.append(
            {
                "stratum": stratum,
                "metric": metric,
                "n_blocks": n_b,
                "k": k,
                "p": float(p_fr) if np.isfinite(p_fr) else 1.0,
            }
        )
        if metric in {"test_average_precision", "test_balanced_accuracy", "test_recall", "test_specificity"}:
            mean_ranks = np.array([stats.rankdata(-row) for row in mat]).mean(axis=0)
            for j, m in enumerate(primary_names):
                nem_rows.append(
                    {
                        "stratum": stratum,
                        "metric": metric,
                        "method": m,
                        "mean_rank": float(mean_ranks[j]),
                        "n_blocks": n_b,
                        "cd": float(cd),
                    }
                )

        a = np.array([float(sub_a.loc[key, metric]) for key in common_keys])
        raw: List[Dict[str, Any]] = []
        pvals: List[float] = []
        for other in others_primary:
            sub_b = entity_frames[other][entity_frames[other]["dataset"].isin(ds_set)].set_index(["dataset", "seed"])
            b = np.array([float(sub_b.loc[key, metric]) for key in common_keys])
            p_w = _safe_wilcoxon(a, b)
            pvals.append(p_w)
            raw.append(
                {
                    "stratum": stratum,
                    "is_primary_4paper": True,
                    "anchor": anchor,
                    "comparison": f"{anchor}_vs_{other}",
                    "competitor": other,
                    "metric": metric,
                    "n": n_b,
                    "mean_a": float(np.mean(a)),
                    "mean_b": float(np.mean(b)),
                    "mean_diff": float(np.mean(a - b)),
                    "p_wilcoxon": p_w,
                }
            )
        for row, ph in zip(raw, _holm_bonferroni(pvals)):
            row["p_holm"] = ph
            row["sig_holm"] = bool(ph < 0.05)
            pw_rows.append(row)

        for other in extra_names:
            sub_b = entity_frames[other][entity_frames[other]["dataset"].isin(ds_set)].set_index(["dataset", "seed"])
            if not all(key in sub_b.index for key in common_keys):
                continue
            b = np.array([float(sub_b.loc[key, metric]) for key in common_keys])
            p_w = _safe_wilcoxon(a, b)
            pw_rows.append(
                {
                    "stratum": stratum,
                    "is_primary_4paper": False,
                    "anchor": anchor,
                    "comparison": f"{anchor}_vs_{other}",
                    "competitor": other,
                    "metric": metric,
                    "n": n_b,
                    "mean_a": float(np.mean(a)),
                    "mean_b": float(np.mean(b)),
                    "mean_diff": float(np.mean(a - b)),
                    "p_wilcoxon": p_w,
                    "p_holm": np.nan,
                    "sig_holm": bool(p_w < 0.05),
                }
            )
    return fr_rows, nem_rows, pw_rows


def _build_confusion_matrix_df(
    entity_frames: Dict[str, pd.DataFrame], ordered_models: List[str]
) -> pd.DataFrame:
    """Build per-dataset and aggregated Balance/Imbalance confusion matrix table (seed=42 & 3-seed mean)."""
    cm_rows: List[Dict[str, Any]] = []
    for ds_name, _ in DS_DISPLAY_META:
        regime = "Balance" if ds_name in BALANCE_GROUP else "Imbalance"
        for m_name in ordered_models:
            sub = entity_frames[m_name][entity_frames[m_name]["dataset"] == ds_name].sort_values("seed")
            if sub.empty:
                continue
            s42 = sub[sub["seed"] == 42].iloc[0] if (sub["seed"] == 42).any() else sub.iloc[0]
            tp_3s = float(sub["test_tp"].mean())
            fn_3s = float(sub["test_fn"].mean())
            fp_3s = float(sub["test_fp"].mean())
            tn_3s = float(sub["test_tn"].mean())
            n_pos = int(round(s42["test_tp"] + s42["test_fn"]))
            n_neg = int(round(s42["test_tn"] + s42["test_fp"]))
            cm_rows.append(
                {
                    "dataset": ds_name,
                    "regime": regime,
                    "model": m_name,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "tp_s42": int(round(s42["test_tp"])),
                    "fn_s42": int(round(s42["test_fn"])),
                    "fp_s42": int(round(s42["test_fp"])),
                    "tn_s42": int(round(s42["test_tn"])),
                    "rec_pos_s42": float(s42["test_recall"]),
                    "rec_neg_s42": float(s42["test_specificity"]),
                    "ba_s42": float(s42["test_balanced_accuracy"]),
                    "ap_s42": float(s42["test_average_precision"]),
                    "tp_3s": tp_3s,
                    "fn_3s": fn_3s,
                    "fp_3s": fp_3s,
                    "tn_3s": tn_3s,
                    "rec_pos_3s": float(sub["test_recall"].mean()),
                    "rec_neg_3s": float(sub["test_specificity"].mean()),
                    "ba_3s": float(sub["test_balanced_accuracy"].mean()),
                    "ap_3s": float(sub["test_average_precision"].mean()),
                    "fn_rate_3s": float(fn_3s / n_pos) if n_pos > 0 else 0.0,
                    "fp_rate_3s": float(fp_3s / n_neg) if n_neg > 0 else 0.0,
                }
            )

    base_df = pd.DataFrame(cm_rows)
    agg_rows: List[Dict[str, Any]] = []
    for tag, reg_filter in [
        ("SUM_Data_Balance", {"Balance"}),
        ("SUM_Data_Imbalance", {"Imbalance"}),
        ("SUM_All_6_Datasets", {"Balance", "Imbalance"}),
    ]:
        for m_name in ordered_models:
            sub = base_df[(base_df["model"] == m_name) & (base_df["regime"].isin(reg_filter))]
            if sub.empty:
                continue
            n_pos = int(sub["n_pos"].sum())
            n_neg = int(sub["n_neg"].sum())
            tp_3s = float(sub["tp_3s"].sum())
            fn_3s = float(sub["fn_3s"].sum())
            fp_3s = float(sub["fp_3s"].sum())
            tn_3s = float(sub["tn_3s"].sum())
            tp_s42 = int(sub["tp_s42"].sum())
            fn_s42 = int(sub["fn_s42"].sum())
            fp_s42 = int(sub["fp_s42"].sum())
            tn_s42 = int(sub["tn_s42"].sum())
            rec_p_s42 = tp_s42 / n_pos if n_pos > 0 else 0.0
            rec_n_s42 = tn_s42 / n_neg if n_neg > 0 else 0.0
            rec_p_3s = tp_3s / n_pos if n_pos > 0 else 0.0
            rec_n_3s = tn_3s / n_neg if n_neg > 0 else 0.0
            agg_rows.append(
                {
                    "dataset": tag,
                    "regime": tag.replace("SUM_", ""),
                    "model": m_name,
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "tp_s42": tp_s42,
                    "fn_s42": fn_s42,
                    "fp_s42": fp_s42,
                    "tn_s42": tn_s42,
                    "rec_pos_s42": float(rec_p_s42),
                    "rec_neg_s42": float(rec_n_s42),
                    "ba_s42": 0.5 * (rec_p_s42 + rec_n_s42),
                    "ap_s42": float(sub["ap_s42"].mean()),
                    "tp_3s": tp_3s,
                    "fn_3s": fn_3s,
                    "fp_3s": fp_3s,
                    "tn_3s": tn_3s,
                    "rec_pos_3s": float(rec_p_3s),
                    "rec_neg_3s": float(rec_n_3s),
                    "ba_3s": 0.5 * (rec_p_3s + rec_n_3s),
                    "ap_3s": float(sub["ap_3s"].mean()),
                    "fn_rate_3s": float(fn_3s / n_pos) if n_pos > 0 else 0.0,
                    "fp_rate_3s": float(fp_3s / n_neg) if n_neg > 0 else 0.0,
                }
            )
    return pd.concat([base_df, pd.DataFrame(agg_rows)], ignore_index=True)


def _compute_per_paper_individual_analysis(
    root: Path, lit_df: pd.DataFrame
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare Our Best (V4 Imb+HPO Stack) individually against each of the 4 papers (never pooled)."""
    ms_hpo_p = root / "v4_exp4_multiseed_imb_hpo.csv"
    if ms_hpo_p.exists():
        our_df = pd.read_csv(ms_hpo_p)
    else:
        our_df = pd.read_csv(root / "v4_exp2_imb_hpo.csv")
    our_df = our_df[our_df["classifier"] == "stack"].copy()

    entity_frames: Dict[str, pd.DataFrame] = {OUR_BEST_LABEL: our_df}
    for ent_name, pm_id, _ in PER_PAPER_REPRESENTATIVES + PER_PAPER_EXTRAS:
        sub = lit_df[lit_df["paper_model"] == pm_id].copy()
        if not sub.empty:
            entity_frames[ent_name] = sub

    primary_names = [OUR_BEST_LABEL] + [e[0] for e in PER_PAPER_REPRESENTATIVES if e[0] in entity_frames]
    extra_names = [e[0] for e in PER_PAPER_EXTRAS if e[0] in entity_frames]
    all_names = primary_names + extra_names

    # Summary table (3 strata: Mean +/- within-dataset SD across 3 seeds)
    sum_rows: List[Dict[str, Any]] = []
    for stratum, ds_set in [
        ("all_6_datasets", set(DATASETS6)),
        ("data_balance", set(BALANCE_GROUP)),
        ("data_imbalance", set(IMBALANCE_GROUP)),
    ]:
        for ent_name in all_names:
            sub = entity_frames[ent_name][entity_frames[ent_name]["dataset"].isin(ds_set)]
            if sub.empty:
                continue
            per_ds = sub.groupby("dataset").agg(
                ap_m=("test_average_precision", "mean"), ap_s=("test_average_precision", "std"),
                ba_m=("test_balanced_accuracy", "mean"), ba_s=("test_balanced_accuracy", "std"),
                rp_m=("test_recall", "mean"), rp_s=("test_recall", "std"),
                rn_m=("test_specificity", "mean"), rn_s=("test_specificity", "std"),
                f1_m=("test_f1", "mean"), mcc_m=("test_mcc", "mean"),
            )
            sum_rows.append(
                {
                    "Stratum": stratum,
                    "Model": ent_name,
                    "Role": "Our Best" if ent_name == OUR_BEST_LABEL else ("Primary_4Paper" if ent_name in primary_names else "Alt_Variant"),
                    "N_Eval": len(sub),
                    "AP": float(per_ds["ap_m"].mean()),
                    "AP_SD": float(per_ds["ap_s"].fillna(0.0).mean()),
                    "BA": float(per_ds["ba_m"].mean()),
                    "BA_SD": float(per_ds["ba_s"].fillna(0.0).mean()),
                    "Recall_Pos": float(per_ds["rp_m"].mean()),
                    "RecPos_SD": float(per_ds["rp_s"].fillna(0.0).mean()),
                    "Recall_Neg(Spec)": float(per_ds["rn_m"].mean()),
                    "RecNeg_SD": float(per_ds["rn_s"].fillna(0.0).mean()),
                    "F1": float(per_ds["f1_m"].mean()),
                    "MCC": float(per_ds["mcc_m"].mean()),
                }
            )
    summary_df = pd.DataFrame(sum_rows)

    fr_all: List[Dict[str, Any]] = []
    nem_all: List[Dict[str, Any]] = []
    pw_all: List[Dict[str, Any]] = []
    for stratum, ds_set in [
        ("all_6_datasets", set(DATASETS6)),
        ("data_balance", set(BALANCE_GROUP)),
        ("data_imbalance", set(IMBALANCE_GROUP)),
    ]:
        fr_r, nem_r, pw_r = _run_paired_entity_stats(
            entity_frames, primary_names, extra_names, OUR_BEST_LABEL, ds_set, stratum
        )
        fr_all.extend(fr_r)
        nem_all.extend(nem_r)
        pw_all.extend(pw_r)

    fr_df = pd.DataFrame(fr_all)
    nem_df = pd.DataFrame(nem_all)
    pw_df = pd.DataFrame(pw_all)
    cm_models = primary_names + ([extra_names[0]] if extra_names else [])
    cm_df = _build_confusion_matrix_df(entity_frames, cm_models)

    summary_df.to_csv(root / "lit_comp_per_paper_summary.csv", index=False)
    fr_df.to_csv(root / "lit_comp_per_paper_friedman.csv", index=False)
    nem_df.to_csv(root / "lit_comp_per_paper_nemenyi.csv", index=False)
    pw_df.to_csv(root / "lit_comp_per_paper_pairwise.csv", index=False)
    cm_df.to_csv(root / "lit_comp_confusion_matrices.csv", index=False)
    return entity_frames, summary_df, fr_df, nem_df, pw_df, cm_df


def _plot_cm_panel(
    ax: plt.Axes,
    tn: float,
    fp: float,
    fn: float,
    tp: float,
    is_int: bool,
    title: str,
    show_ylabel: bool,
    show_xlabel: bool,
    highlight_fn: bool = False,
) -> None:
    """Render one 2x2 row-normalized Confusion Matrix with raw counts and true-class percentages."""
    mat = np.array([[tn, fp], [fn, tp]], dtype=float)
    row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
    norm = mat / row_sums
    ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")

    tags = [["TN", "FP"], ["FN", "TP"]]
    for r in range(2):
        for c in range(2):
            cnt_str = f"{int(round(mat[r, c]))}" if is_int else f"{mat[r, c]:.1f}"
            pct_str = f"{norm[r, c] * 100.0:.1f}%"
            txt_col = "white" if norm[r, c] > 0.55 else "#111827"
            if r == 1 and c == 0 and highlight_fn and norm[r, c] >= 0.50:
                txt_col = "#991b1b" if norm[r, c] <= 0.55 else "#fecaca"
            ax.text(
                c, r, f"{tags[r][c]}={cnt_str}\n({pct_str})",
                ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col,
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Neg", "Pred Pos"] if show_xlabel else ["", ""], fontsize=8)
    ax.set_yticklabels(["Actual Neg", "Actual Pos"] if show_ylabel else ["", ""], fontsize=8)
    if title:
        ax.set_title(title, fontsize=8.5, pad=4)


def _generate_per_paper_and_cm_figures(
    fig_dir: Path,
    summary_df: pd.DataFrame,
    cm_df: pd.DataFrame,
) -> List[str]:
    """Generate fig5 (per-paper 3-strata bar), fig6 (6x5 CM grid), and fig7 (Imbalance vs Balance CM)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    primary_order = [OUR_BEST_LABEL] + [e[0] for e in PER_PAPER_REPRESENTATIVES]
    disp_map = {OUR_BEST_LABEL: "Our Best\n(V4 Imb+HPO\nStack)"}
    for ent, _, lbl in PER_PAPER_REPRESENTATIVES:
        disp_map[ent] = lbl

    # Fig 5: Non-Pooled Per-Paper 3-Strata Bar Comparison (5 distinct entities)
    fig, axes = plt.subplots(3, 2, figsize=(15.5, 13.5))
    for r_i, (st_key, st_title) in enumerate([
        ("all_6_datasets", "Overall — All 6 Datasets (3-Seed Mean, n=18 blocks/model)"),
        ("data_balance", "Data Balance — Cleveland, Statlog, Cardio (3-Seed Mean, n=9 blocks/model)"),
        ("data_imbalance", "Data Imbalance — Hungarian, Framingham, BRFSS (3-Seed Mean, n=9 blocks/model)"),
    ]):
        sub = summary_df[(summary_df["Stratum"] == st_key) & (summary_df["Model"].isin(primary_order))].copy()
        sub["ord"] = sub["Model"].map({m: i for i, m in enumerate(primary_order)})
        sub = sub.sort_values("ord")
        sub["Label"] = sub["Model"].map(disp_map)
        tdf = sub.set_index("Label")

        for c_i, (cols, colors, sub_title) in enumerate([
            (["AP", "BA"], ["#1b9e77", "#386cb0"], f"{st_title}\nAP & Balanced Accuracy"),
            (["Recall_Pos", "Recall_Neg(Spec)"], ["#e7298a", "#7570b3"], f"{st_title}\nPositive Recall (Sensitivity) vs Negative Recall (Specificity)"),
        ]):
            ax = axes[r_i, c_i]
            tdf[cols].plot(kind="bar", ax=ax, rot=12, color=colors, width=0.72)
            ax.set_title(sub_title, fontsize=10, fontweight="bold")
            ax.set_ylim(0.0, 1.08)
            ax.set_xlabel("")
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8.5, loc="lower left")
            for container in ax.containers:
                ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
    plt.suptitle("Komparasi Individual Per Paper (Tidak Digabung): Our Best PMG-SGO vs 4 Paper Referensi", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    p5 = fig_dir / "fig5_per_paper_individual_3strata.png"
    plt.savefig(p5, dpi=300)
    plt.close(fig)
    generated.append(p5.name)

    # Fig 6: 6 Datasets x 5 Models Confusion Matrix Grid (exact seed=42 integer counts + row %)
    col_headers = [OUR_BEST_DISPLAY] + [e[2] for e in PER_PAPER_REPRESENTATIVES]
    col_keys = [OUR_BEST_LABEL] + [e[0] for e in PER_PAPER_REPRESENTATIVES]
    fig, axes = plt.subplots(6, 5, figsize=(19.0, 21.5))
    for r_i, (ds_name, ds_lbl) in enumerate(DS_DISPLAY_META):
        for c_i, m_key in enumerate(col_keys):
            ax = axes[r_i, c_i]
            row = cm_df[(cm_df["dataset"] == ds_name) & (cm_df["model"] == m_key)]
            if row.empty:
                ax.axis("off")
                continue
            r = row.iloc[0]
            sub_hdr = f"BA={r['ba_s42']:.3f} | RecP={r['rec_pos_s42']*100:.1f}%"
            top_hdr = f"{col_headers[c_i]}\n{sub_hdr}" if r_i == 0 else sub_hdr
            _plot_cm_panel(
                ax=ax,
                tn=r["tn_s42"], fp=r["fp_s42"], fn=r["fn_s42"], tp=r["tp_s42"],
                is_int=True,
                title=top_hdr,
                show_ylabel=(c_i == 0),
                show_xlabel=(r_i == 5),
                highlight_fn=True,
            )
            if c_i == 0:
                ax.set_ylabel(f"{ds_lbl}\n(Pos={int(r['n_pos'])}, Neg={int(r['n_neg'])})\nActual", fontsize=9, fontweight="bold")
    fig.suptitle(
        "Perbandingan Confusion Matrix pada 6 Dataset (Seed=42, Skema Leakage-Free 70/15/15)\n"
        "Our Best (PMG-SGO V4 Imb+HPO Stacking) vs Masing-Masing 4 Paper Referensi (Warna = Normalisasi Baris)",
        fontsize=13.5, fontweight="bold", y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    p6 = fig_dir / "fig6_confusion_matrix_6datasets_5models.png"
    plt.savefig(p6, dpi=300)
    plt.close(fig)
    generated.append(p6.name)

    # Fig 7: 2x5 Aggregated Data Imbalance vs Data Balance Confusion Matrices (3-Seed Mean Sum)
    fig, axes = plt.subplots(2, 5, figsize=(19.0, 8.2))
    for r_i, (tag, row_lbl) in enumerate([
        ("SUM_Data_Imbalance", "Data Imbalance (3 DS)\nHung.+Fram.+BRFSS"),
        ("SUM_Data_Balance", "Data Balance (3 DS)\nClev.+Stat.+Cardio"),
    ]):
        for c_i, m_key in enumerate(col_keys):
            ax = axes[r_i, c_i]
            row = cm_df[(cm_df["dataset"] == tag) & (cm_df["model"] == m_key)]
            if row.empty:
                ax.axis("off")
                continue
            r = row.iloc[0]
            sub_hdr = f"BA={r['ba_3s']:.3f} | RecP={r['rec_pos_3s']*100:.1f}% | FN={r['fn_3s']:.1f}"
            top_hdr = f"{col_headers[c_i]}\n{sub_hdr}" if r_i == 0 else sub_hdr
            _plot_cm_panel(
                ax=ax,
                tn=r["tn_3s"], fp=r["fp_3s"], fn=r["fn_3s"], tp=r["tp_3s"],
                is_int=False,
                title=top_hdr,
                show_ylabel=(c_i == 0),
                show_xlabel=(r_i == 1),
                highlight_fn=True,
            )
            if c_i == 0:
                ax.set_ylabel(f"{row_lbl}\n(Pos={int(r['n_pos'])}, Neg={int(r['n_neg'])})\nActual", fontsize=9.5, fontweight="bold")
    fig.suptitle(
        "Agregat Confusion Matrix (Rata-Rata 3 Seed: 42, 52, 62): Data Imbalance vs Data Balance\n"
        "Fokus Klinis: Penurunan Kasus Gagal Terdeteksi (False Negative / FN) oleh Our Best PMG-SGO",
        fontsize=13, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    p7 = fig_dir / "fig7_confusion_matrix_imbalance_vs_balance_agg.png"
    plt.savefig(p7, dpi=300)
    plt.close(fig)
    generated.append(p7.name)

    return generated


def generate_4paper_comparison_report(root_dir: str | Path = ".") -> str:
    """Compare replicated 4-paper benchmarks (individual & pooled) against V2.1 Joint-2, V3, and V4 across 3 strata."""
    root = Path(root_dir)
    lit_p = root / "lit_exp_replicated_4papers.csv"
    if not lit_p.exists():
        raise FileNotFoundError(f"Benchmark file not found: {lit_p}. Jalankan run_4paper_benchmarks terlebih dahulu.")
    lit_df = pd.read_csv(lit_p)
    frames = _load_matched_comparison_frames(root, lit_df)
    fr_df, nem_df, pw_df = _compute_lit_statistics(root, frames)
    stab_df, ms_sum_df, ms_fr_df, ms_pw_df = _compute_multiseed_lit_comparison(root, lit_df)
    _, pp_sum_df, pp_fr_df, pp_nem_df, pp_pw_df, cm_df = _compute_per_paper_individual_analysis(root, lit_df)

    figs = _generate_4paper_figures(root / "figures_benchmark_4papers", frames, nem_df)
    figs.extend(_generate_per_paper_and_cm_figures(root / "figures_benchmark_4papers", pp_sum_df, cm_df))

    lines: List[str] = [
        "# REPORT_COMPARISON_4PAPERS — Analisis Individual Per Paper & Confusion Matrix vs PMG-SGO",
        "",
        "**Protokol Adil & Bebas Kebocoran (*Leakage-Free Parity*):**",
        "- Seluruh 7 model dari 4 paper referensi dijalankan 3 seed (`42, 52, 62`, total 126 sel) pada **6 dataset & split identik 70/15/15** (`data/*.npz`) tanpa *pre-split oversampling/FS leakage* dan tanpa evaluasi test set saat optimasi.",
        "- Untuk menjawab komparasi **tiap paper berdiri sendiri (tidak digabung)** dan **Confusion Matrix**, dipilih **1 model terbaik dari kita**: **`PMG-SGO V4 Imb+HPO (Stacking)`** (`v4_exp4_multiseed_imb_hpo.csv`, rata-rata 3 seed `Composite 0.5*AP + 0.5*BA = 0.7326`, tertinggi dari seluruh kandidat V2.1/V3/V4), lalu dibandingkan langsung 1-vs-1 terhadap masing-masing dari 4 paper referensi:",
        "  1. **Paper 1 — Sen & Bhattacharya (2025, *Sci. Rep.*)**: `Paper1_BEE_CatBoost` (`cat`, in-fold `RandomOverSampler`, LogLoss)",
        "  2. **Paper 2 — Deepika & Bharathi (2026, *BSPC*)**: `Paper2_MA_SVM` (`svm` — terbaik di antara `MA_SVM/RF/KNN`, Accuracy-only, No Imbalance)",
        "  3. **Paper 3 — Sowmiya et al. (2025, *CBM*)**: `Paper3_IBSSA_Stack` (`stack`, Accuracy + 0.01*Sparsity, No Imbalance)",
        "  4. **Paper 4 — Naik et al. (2025, *Sci. Rep.*)**: `Paper4_SGO_RF` (`rf` — BA/RecPos/MCC terbaik Paper 4; plus varian `Paper4_SGO_XGB`, Accuracy-only, No Imbalance)",
        "",
        "## 1. Spesifikasi Replikasi 4 Paper Referensi",
        "",
        _df_to_markdown(pd.DataFrame(PAPER_MODEL_SPECS)),
        "",
        "## 2. Komparasi Individual Per Paper (Tiap Paper Terpisah, 3-Seed `42, 52, 62`)",
        "",
        "### 2A. Ringkasan Performa 5-Way Lintas 3 Strata (`Our Best` vs Masing-Masing 4 Paper)",
        "",
        _df_to_markdown(pp_sum_df),
        "",
        "### 2B. Uji Friedman 5-Way (`n=18` All 6 DS, `n=9` Balance, `n=9` Imbalance)",
        "",
        _df_to_markdown(pp_fr_df),
        "",
        "### 2C. Peringkat Nemenyi 5-Way (`Our Best` vs 4 Paper Terpisah)",
        "",
        _df_to_markdown(pp_nem_df),
        "",
        "### 2D. Uji Wilcoxon Signed-Rank + Holm-Bonferroni: `Our Best` vs Masing-Masing Paper",
        "",
        _df_to_markdown(pp_pw_df),
        "",
        "## 3. Perbandingan Confusion Matrix (`Our Best` vs 4 Paper Pada 6 Dataset & Agregat)",
        "",
        "- Konvensi: `TP` = sakit terdeteksi benar, `FN` = sakit gagal terdeteksi (**risiko klinis utama**), `FP` = sehat terprediksi sakit, `TN` = sehat terdeteksi benar.",
        "- Kolom `*_s42` adalah bilangan bulat eksak pada `seed=42`; kolom `*_3s` adalah rata-rata 3 seed (`42, 52, 62`).",
        "",
        "### 3A. Confusion Matrix Agregat (`Data Balance` vs `Data Imbalance` vs `All 6 Datasets`)",
        "",
        _df_to_markdown(cm_df[cm_df["dataset"].str.startswith("SUM_")]),
        "",
        "### 3B. Confusion Matrix Eksak Per Dataset (6 Dataset)",
        "",
        _df_to_markdown(cm_df[~cm_df["dataset"].str.startswith("SUM_")]),
        "",
        "## 4. Perbandingan Sekunder Matched 1-to-1 Agregat (Seluruh Tahap V2.1, V3, & V4)",
        "",
    ]

    for s_title, ds_list in [
        ("4A. KESELURUHAN — All 6 Datasets (42 Blok Pasangan)", DATASETS6),
        ("4B. DATA BALANCE — Cleveland, Statlog, Cardio (21 Blok Pasangan)", BALANCE_GROUP),
        ("4C. DATA IMBALANCE — BRFSS, Framingham, Hungarian (21 Blok Pasangan)", IMBALANCE_GROUP),
    ]:
        s_rows = []
        for name, df in frames.items():
            sub = df[df["dataset"].isin(ds_list)]
            if sub.empty:
                continue
            s_rows.append(
                {
                    "Metode": name,
                    "N_Blok": len(sub),
                    "AP": sub["test_average_precision"].mean(),
                    "BA": sub["test_balanced_accuracy"].mean(),
                    "Recall_Pos": sub["test_recall"].mean(),
                    "Recall_Neg(Spec)": sub["test_specificity"].mean(),
                    "F1": sub["test_f1"].mean(),
                    "MCC": sub["test_mcc"].mean(),
                    "Avg_Fitur": sub["n_selected"].mean(),
                }
            )
        lines.extend([f"### {s_title}", "", _df_to_markdown(pd.DataFrame(s_rows)), ""])

    # Section 5: Per-paper head-to-head
    lines.extend(["## 5. Komparasi Head-to-Head Per Model Paper vs Tahapan V2.1, V3, V4", ""])
    for s_lbl, ds_list in [("All 6 DS", DATASETS6), ("Data Balance", BALANCE_GROUP), ("Data Imbalance", IMBALANCE_GROUP)]:
        hh_rows = []
        for spec in PAPER_MODEL_SPECS:
            pm = spec["paper_model"]
            row: Dict[str, Any] = {
                "Paper_Model": pm,
                "Clf": spec["matched_classifier"],
                "Fitness_Paper": spec["fitness_type"],
            }
            for key_lbl, col_pre in [
                ("Prior_4Papers", "Paper"),
                ("V2.1_Joint2_FS_HPO", "V2.1_J2"),
                ("V3_Joint3", "V3_J3"),
                ("V4_Imb_HPO", "V4_ImbHPO"),
                ("V4_Joint3", "V4_J3"),
            ]:
                if key_lbl not in frames:
                    continue
                sub = frames[key_lbl][(frames[key_lbl]["paper_model"] == pm) & (frames[key_lbl]["dataset"].isin(ds_list))]
                if sub.empty:
                    continue
                row[f"{col_pre}_AP"] = sub["test_average_precision"].mean()
                row[f"{col_pre}_BA"] = sub["test_balanced_accuracy"].mean()
                row[f"{col_pre}_RecP"] = sub["test_recall"].mean()
                row[f"{col_pre}_RecN"] = sub["test_specificity"].mean()
            hh_rows.append(row)
        lines.extend([f"### {s_lbl}", "", _df_to_markdown(pd.DataFrame(hh_rows)), ""])

    # Section 6: Fitness function effectiveness audit on imbalanced cohorts
    lines.extend(["## 6. Audit Efektivitas Fitness Function (`Accuracy-only` vs `Cross-Entropy+RO` vs `F_AP+BA` pada Data Imbalance)", ""])
    fit_rows = []
    for lbl, sub_df in [
        ("Paper_Accuracy_Only (P2 MA, P3 IBSSA, P4 SGO)", lit_df[(lit_df["dataset"].isin(IMBALANCE_GROUP)) & (lit_df["paper_model"] != "Paper1_BEE_CatBoost")]),
        ("Paper1_LogLoss_ROS (BEE-CatBoost)", lit_df[(lit_df["dataset"].isin(IMBALANCE_GROUP)) & (lit_df["paper_model"] == "Paper1_BEE_CatBoost")]),
    ] + [
        (f"{m} (F_AP+BA)", frames[m][frames[m]["dataset"].isin(IMBALANCE_GROUP)])
        for m in ["V2.1_Joint2_FS_HPO", "V3_Imb_only", "V3_Imb_HPO", "V3_Joint3", "V4_Imb_only", "V4_Imb_FS", "V4_Imb_HPO", "V4_Joint3"]
        if m in frames
    ]:
        if sub_df.empty:
            continue
        for ds_tag, ds_f in [("Imbalance_3DS", set(IMBALANCE_GROUP)), ("BRFSS_8pct", {"brfss"}), ("Framingham_15pct", {"framingham"})]:
            s = sub_df[sub_df["dataset"].isin(ds_f)]
            if s.empty:
                continue
            fit_rows.append(
                {
                    "Kelompok_Fitness": lbl,
                    "Cohort": ds_tag,
                    "N": len(s),
                    "AP": s["test_average_precision"].mean(),
                    "BA": s["test_balanced_accuracy"].mean(),
                    "Recall_Pos": s["test_recall"].mean(),
                    "Recall_Neg(Spec)": s["test_specificity"].mean(),
                    "Gap_RecNeg_RecPos": s["test_specificity"].mean() - s["test_recall"].mean(),
                }
            )
    lines.extend([_df_to_markdown(pd.DataFrame(fit_rows)), ""])

    # Section 7: Non-parametric tests
    lines.extend(["## 7. Uji Statistik Non-Parametrik Sekunder Matched 1-to-1", ""])
    if not fr_df.empty:
        lines.extend(["### Friedman Omnibus Test", "", _df_to_markdown(fr_df), ""])
    if not nem_df.empty:
        nem_sub = nem_df[nem_df["metric"].isin(["test_average_precision", "test_balanced_accuracy", "test_recall", "test_specificity"])]
        lines.extend(["### Nemenyi Mean Ranks (`AP`, `BA`, `Recall_Pos`, `Recall_Neg`)", "", _df_to_markdown(nem_sub), ""])
    if not pw_df.empty:
        pw_sig = pw_df[(pw_df["anchor"].isin(["V4_Joint3", "V4_Imb_HPO"])) & (pw_df["comparison"].str.endswith("Prior_4Papers"))]
        lines.extend(["### Kontras Utama: `V4_Joint3` & `V4_Imb_HPO` vs `Prior_4Papers` (Wilcoxon + Holm)", "", _df_to_markdown(pw_sig), ""])
        pw_other = pw_df[(pw_df["anchor"] == "Prior_4Papers") & (pw_df["p_wilcoxon"] < 0.05)]
        lines.extend(["### Kontras Lain `Prior_4Papers` yang Signifikan (`p_wilcoxon < 0.05`)", "", _df_to_markdown(pw_other), ""])

    if not stab_df.empty:
        lines.extend(["## 8. Stabilitas 3-Seed (`42, 52, 62`) & Uji Statistik Exact Multi-Seed", ""])
        lines.extend(["### 8A. Stabilitas 7 Model Paper (`Mean ± Within-Dataset SD`, 3 Seeds)", "", _df_to_markdown(stab_df), ""])
        if not ms_sum_df.empty:
            lines.extend(["### 8B. Komparasi Exact Multi-Seed pada Klasifier Irisan (`cat, svm, stack` × 3 Seeds)", "", _df_to_markdown(ms_sum_df), ""])
        if not ms_fr_df.empty:
            lines.extend(["### 8C. Friedman Multi-Seed (3 Strata)", "", _df_to_markdown(ms_fr_df), ""])
        if not ms_pw_df.empty:
            lines.extend(["### 8D. Wilcoxon + Holm Multi-Seed vs `Prior_Papers_3Seed`", "", _df_to_markdown(ms_pw_df[ms_pw_df["comparison"].str.endswith("Prior_Papers_3Seed")]), ""])

    lines.extend(["## 9. Daftar Figur", ""])
    for f in figs:
        lines.append(f"- `figures_benchmark_4papers/{f}`")

    txt = "\n".join(lines) + "\n"
    (root / "REPORT_COMPARISON_4PAPERS.md").write_text(txt, encoding="utf-8")
    return txt
