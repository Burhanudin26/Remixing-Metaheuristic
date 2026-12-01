"""Models, hyperparameter spaces, dataset loading, and evaluation matching V2.1."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .imbalance_methods import apply_imbalance_method, detect_feature_regime

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except Exception:
    CatBoostClassifier = None
    HAS_CATBOOST = False

DATASETS6: List[str] = ["cleveland", "statlog", "hungarian", "cardio", "framingham", "brfss"]
NEW_DATASETS4: List[str] = ["arrhythmia", "myocardial", "spectf", "heart_2020"]
DATASETS10: List[str] = DATASETS6 + NEW_DATASETS4
CLASSIFIERS6: List[str] = ["cat", "xgb", "rf", "svm", "knn", "stack"]
FAST_CLASSIFIERS5: List[str] = ["cat", "xgb", "rf", "svm", "knn"]
# Execution order: fast classifiers finish and checkpoint first; heavy stack runs last.
EXEC_ORDER_CLASSIFIERS: List[str] = ["xgb", "knn", "cat", "svm", "rf", "stack"]

HP_SPACES: Dict[str, Dict[str, Tuple[float, float, str]]] = {
    "svm": {
        "C": (0.01, 100.0, "log"),
        "gamma": (0.001, 1.0, "log"),
    },
    "knn": {
        "k": (1, 25, "int"),
    },
    "rf": {
        "n_estimators": (30, 200, "int"),
        "max_depth": (2, 20, "int"),
        "min_samples_leaf": (1, 10, "int"),
    },
    "xgb": {
        "n_estimators": (40, 250, "int"),
        "max_depth": (2, 10, "int"),
        "learning_rate": (0.01, 0.3, "log"),
        "subsample": (0.6, 1.0, "float"),
        "colsample_bytree": (0.6, 1.0, "float"),
    },
    "cat": {
        "iterations": (60, 300, "int"),
        "depth": (2, 10, "int"),
        "learning_rate": (0.01, 0.3, "log"),
        "l2_leaf_reg": (1.0, 10.0, "float"),
    },
    "stack": {
        "rf_n_estimators": (30, 150, "int"),
        "svm_C": (0.1, 10.0, "log"),
        "meta_C": (0.1, 10.0, "log"),
    },
}

DEFAULT_HPS: Dict[str, Dict[str, Any]] = {
    "cat": {"iterations": 150, "depth": 4, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
    "knn": {"k": 5},
    "rf": {"n_estimators": 120, "max_depth": 8, "min_samples_leaf": 1},
    "stack": {"rf_n_estimators": 60, "svm_C": 1.0, "meta_C": 1.0},
    "svm": {"C": 1.0, "gamma": 0.1},
    "xgb": {
        "n_estimators": 120,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
    },
}


def decode_hp(clf_name: str, u_hp: Sequence[float]) -> Dict[str, Any]:
    """Map normalized [0, 1]^d vector to exact classifier hyperparameter dictionary."""
    spec = HP_SPACES[clf_name]
    u = np.clip(np.asarray(u_hp, dtype=float), 0.0, 1.0)
    out: Dict[str, Any] = {}
    for idx, (pname, (lo, hi, kind)) in enumerate(spec.items()):
        v = float(u[idx]) if idx < len(u) else 0.5
        if kind == "int":
            out[pname] = int(round(lo + v * (hi - lo)))
            out[pname] = max(int(lo), min(int(hi), out[pname]))
        elif kind == "log":
            out[pname] = float(np.exp(np.log(lo) + v * (np.log(hi) - np.log(lo))))
        else:
            out[pname] = float(lo + v * (hi - lo))
    return out


def encode_default_hp(clf_name: str) -> np.ndarray:
    """Encode teammate's default HP into normalized [0, 1]^d vector."""
    spec = HP_SPACES[clf_name]
    defaults = DEFAULT_HPS[clf_name]
    vec = np.zeros(len(spec), dtype=float)
    for idx, (pname, (lo, hi, kind)) in enumerate(spec.items()):
        val = float(defaults[pname])
        if kind == "log":
            vec[idx] = (np.log(val) - np.log(lo)) / (np.log(hi) - np.log(lo))
        else:
            vec[idx] = (val - lo) / (hi - lo)
    return np.clip(vec, 0.0, 1.0)


def load_dataset(dataset_name: str, data_dir: str | Path = "data") -> Dict[str, Any]:
    """Load preprocessed 70/15/15 .npz dataset matching teammate's exact splits."""
    path = Path(data_dir) / f"{dataset_name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Dataset cache not found: {path}")
    d = np.load(path, allow_pickle=True)
    return {
        "name": dataset_name,
        "trx": d["trx"].astype(float),
        "tryy": d["tryy"].astype(int),
        "vax": d["vax"].astype(float),
        "vay": d["vay"].astype(int),
        "fte": d["fte"].astype(float),
        "yte": d["yte"].astype(int),
        "features": [str(f) for f in d["features"].tolist()],
    }


def build_classifier(
    clf_name: str, hp: Dict[str, Any], pos_weight: float = 1.0, seed: int = 42
) -> Any:
    """Construct CPU-only classifier matching teammate V2.1 definitions."""
    cw = {0: 1.0, 1: float(pos_weight)} if abs(pos_weight - 1.0) > 1e-6 else None

    if clf_name == "svm":
        return SVC(
            C=float(hp["C"]),
            gamma=float(hp["gamma"]),
            kernel="rbf",
            probability=True,
            class_weight=cw,
            random_state=seed,
        )
    if clf_name == "knn":
        return KNeighborsClassifier(n_neighbors=int(hp["k"]), n_jobs=1)
    if clf_name == "rf":
        return RandomForestClassifier(
            n_estimators=int(hp["n_estimators"]),
            max_depth=int(hp["max_depth"]),
            min_samples_leaf=int(hp["min_samples_leaf"]),
            class_weight=cw,
            n_jobs=1,
            random_state=seed,
        )
    if clf_name == "xgb":
        return XGBClassifier(
            n_estimators=int(hp["n_estimators"]),
            max_depth=int(hp["max_depth"]),
            learning_rate=float(hp["learning_rate"]),
            subsample=float(hp["subsample"]),
            colsample_bytree=float(hp["colsample_bytree"]),
            scale_pos_weight=float(pos_weight),
            n_jobs=1,
            tree_method="hist",
            eval_metric="logloss",
            verbosity=0,
            random_state=seed,
        )
    if clf_name == "cat":
        if not HAS_CATBOOST:
            raise ImportError("catboost is not installed. Run: pip install catboost")
        return CatBoostClassifier(
            iterations=int(hp["iterations"]),
            depth=int(hp["depth"]),
            learning_rate=float(hp["learning_rate"]),
            l2_leaf_reg=float(hp["l2_leaf_reg"]),
            scale_pos_weight=float(pos_weight),
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
            random_seed=seed,
        )
    if clf_name == "stack":
        rf_est = RandomForestClassifier(
            n_estimators=int(hp["rf_n_estimators"]),
            max_depth=8,
            min_samples_leaf=1,
            class_weight=cw,
            n_jobs=1,
            random_state=seed,
        )
        svm_est = SVC(
            C=float(hp["svm_C"]),
            gamma=0.1,
            kernel="rbf",
            probability=True,
            class_weight=cw,
            random_state=seed,
        )
        meta_est = LogisticRegression(C=float(hp["meta_C"]), max_iter=500, random_state=seed)
        return StackingClassifier(
            estimators=[("rf", rf_est), ("svm", svm_est)],
            final_estimator=meta_est,
            cv=3,
            n_jobs=1,
        )
    raise ValueError(f"Unknown classifier: {clf_name}")


def predict_proba_calibrated(
    model: Any,
    X: np.ndarray,
    clf_name: str,
    pos_weight: float = 1.0,
    threshold: float = 0.5,
    prob_temp: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict calibrated positive probabilities and thresholded binary labels."""
    proba = model.predict_proba(X)
    if proba.shape[1] == 1:
        cls0 = int(model.classes_[0])
        p = np.ones(len(X), dtype=float) if cls0 == 1 else np.zeros(len(X), dtype=float)
    else:
        pos_col = int(np.where(model.classes_ == 1)[0][0])
        p = proba[:, pos_col].astype(float)

    # Apply Bayes posterior shift for KNN when cost-sensitive weighting is active
    if clf_name == "knn" and abs(pos_weight - 1.0) > 1e-6:
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        p = (pos_weight * p) / (pos_weight * p + (1.0 - p))

    if abs(prob_temp - 1.0) > 1e-6:
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        logits = np.log(p_clip / (1.0 - p_clip)) / float(prob_temp)
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    p = np.clip(p, 0.0, 1.0)
    y_pred = (p >= float(threshold)).astype(int)
    return p, y_pred


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, Any]:
    """Compute all 9 evaluation metrics + confusion counts matching V2.1 CSV schema."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    try:
        roc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc = 0.5
    try:
        ap = float(average_precision_score(y_true, y_prob))
    except Exception:
        ap = float(np.mean(y_true))

    return {
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        f"{prefix}_average_precision": ap,
        f"{prefix}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_specificity": spec,
        f"{prefix}_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_roc_auc": roc,
        f"{prefix}_mcc": float(matthews_corrcoef(y_true, y_pred)),
        f"{prefix}_tp": int(tp),
        f"{prefix}_fp": int(fp),
        f"{prefix}_fn": int(fn),
        f"{prefix}_tn": int(tn),
    }


def _fit_and_predict_safe(
    clf_name: str,
    hp: Dict[str, Any],
    X_res: np.ndarray,
    y_res: np.ndarray,
    eval_arrays: Sequence[np.ndarray],
    pos_weight: float,
    threshold: float,
    prob_temp: float,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Fit classifier safely; fall back to prior prediction if all features/labels are degenerate."""
    hp_eff = dict(hp)
    if clf_name == "knn":
        hp_eff["k"] = max(1, min(int(hp_eff["k"]), len(y_res)))

    prior = float(np.mean(y_res)) if len(y_res) > 0 else 0.5
    is_degenerate = (
        X_res.shape[0] == 0
        or X_res.shape[1] == 0
        or len(np.unique(y_res)) < 2
        or bool(np.all(np.ptp(X_res, axis=0) <= 1e-12))
    )

    if not is_degenerate:
        try:
            clf = build_classifier(clf_name, hp_eff, pos_weight=pos_weight, seed=seed)
            clf.fit(X_res, y_res)
            return [
                predict_proba_calibrated(
                    clf,
                    X_eval,
                    clf_name=clf_name,
                    pos_weight=pos_weight,
                    threshold=threshold,
                    prob_temp=prob_temp,
                )
                for X_eval in eval_arrays
            ]
        except Exception as exc:
            msg = str(exc).lower()
            if "constant or ignored" not in msg and "at least 2 classes" not in msg and "0 feature" not in msg:
                raise

    # Degenerate subset fallback (e.g. only constant column `ca` on hungarian)
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for X_eval in eval_arrays:
        p = np.full(len(X_eval), prior, dtype=float)
        pred = (p >= float(threshold)).astype(int)
        out.append((p, pred))
    return out


def evaluate_candidate_cv(
    data: Dict[str, Any],
    mask: np.ndarray,
    clf_name: str,
    hp: Dict[str, Any],
    group_id: int,
    method_slot: int,
    u_imb: Sequence[float],
    seed: int = 42,
    audit_hook: Callable[[int], None] | None = None,
    fitness_weights: Tuple[float, float, float] = (0.55, 0.40, 0.05),
) -> Tuple[float, float, float, Dict[str, Any]]:
    """Run strict FS -> In-Fold Imbalance -> HPO evaluation via inner 3-fold CV.

    Default weights match V2.1 (0.55, 0.40, 0.05); V4 controlled uses (0.495, 0.495, 0.01).
    """
    mask_bool = np.asarray(mask, dtype=bool)
    if not np.any(mask_bool):
        mask_bool[0] = True

    X_tr_sub = data["trx"][:, mask_bool]
    y_tr = data["tryy"]
    sel_names = [f for f, m in zip(data["features"], mask_bool) if m]
    reg_info = detect_feature_regime(sel_names, data["name"], X_tr_sub)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(y_tr), dtype=float)
    oof_preds = np.zeros(len(y_tr), dtype=int)
    last_meta: Dict[str, Any] = {}

    for f_i, (tr_idx, va_idx) in enumerate(skf.split(X_tr_sub, y_tr)):
        X_f_tr, y_f_tr = X_tr_sub[tr_idx], y_tr[tr_idx]
        X_f_va = X_tr_sub[va_idx]
        if audit_hook is not None:
            audit_hook(len(X_f_tr))

        X_res, y_res, meta = apply_imbalance_method(
            X_f_tr,
            y_f_tr,
            group_id=group_id,
            method_slot=method_slot,
            u_imb=u_imb,
            cat_idx=reg_info["cat_idx"],
            num_idx=reg_info["num_idx"],
            seed=seed * 31 + f_i,
            feature_regime=reg_info["regime"],
        )
        last_meta = meta

        [(p, pred)] = _fit_and_predict_safe(
            clf_name=clf_name,
            hp=hp,
            X_res=X_res,
            y_res=y_res,
            eval_arrays=[X_f_va],
            pos_weight=meta["pos_weight"],
            threshold=meta["threshold"],
            prob_temp=meta["prob_temp"],
            seed=seed + f_i,
        )
        oof_probs[va_idx] = p
        oof_preds[va_idx] = pred

    try:
        cv_ap = float(average_precision_score(y_tr, oof_probs))
    except Exception:
        cv_ap = float(np.mean(y_tr))
    cv_ba = float(balanced_accuracy_score(y_tr, oof_preds))
    cv_rec = float(recall_score(y_tr, oof_preds, zero_division=0))
    last_meta = dict(last_meta)
    last_meta["cv_recall"] = cv_rec
    n_total = len(data["features"])
    n_sel = int(np.sum(mask_bool))
    w_ap, w_ba, w_feat = fitness_weights
    fitness = float(w_ap) * (1.0 - cv_ap) + float(w_ba) * (1.0 - cv_ba) + float(w_feat) * (n_sel / float(n_total))
    return float(fitness), float(cv_ap), float(cv_ba), last_meta


def evaluate_final_model(
    data: Dict[str, Any],
    mask: np.ndarray,
    clf_name: str,
    hp: Dict[str, Any],
    group_id: int,
    method_slot: int,
    u_imb: Sequence[float],
    seed: int = 42,
    params_override: Dict[str, Any] | None = None,
    return_fitted: bool = False,
) -> Dict[str, Any]:
    """Train winning configuration on full train split and evaluate on val & test."""
    mask_bool = np.asarray(mask, dtype=bool)
    if not np.any(mask_bool):
        mask_bool[0] = True

    X_tr_sub = data["trx"][:, mask_bool]
    y_tr = data["tryy"]
    X_va_sub = data["vax"][:, mask_bool]
    y_va = data["vay"]
    X_te_sub = data["fte"][:, mask_bool]
    y_te = data["yte"]

    sel_names = [f for f, m in zip(data["features"], mask_bool) if m]
    reg_info = detect_feature_regime(sel_names, data["name"], X_tr_sub)

    t0 = time.perf_counter()
    X_res, y_res, meta = apply_imbalance_method(
        X_tr_sub,
        y_tr,
        group_id=group_id,
        method_slot=method_slot,
        u_imb=u_imb,
        cat_idx=reg_info["cat_idx"],
        num_idx=reg_info["num_idx"],
        seed=seed,
        feature_regime=reg_info["regime"],
        params_override=params_override,
    )
    hp_eff = dict(hp)
    if clf_name == "knn":
        hp_eff["k"] = max(1, min(int(hp_eff["k"]), len(y_res)))
    fitted_model = None
    if return_fitted:
        fitted_model = build_classifier(clf_name, hp_eff, pos_weight=meta["pos_weight"], seed=seed)
        fitted_model.fit(X_res, y_res)
        va_prob, va_pred = predict_proba_calibrated(
            fitted_model, X_va_sub, clf_name=clf_name, pos_weight=meta["pos_weight"],
            threshold=meta["threshold"], prob_temp=meta["prob_temp"],
        )
        te_prob, te_pred = predict_proba_calibrated(
            fitted_model, X_te_sub, clf_name=clf_name, pos_weight=meta["pos_weight"],
            threshold=meta["threshold"], prob_temp=meta["prob_temp"],
        )
    else:
        [(va_prob, va_pred), (te_prob, te_pred)] = _fit_and_predict_safe(
            clf_name=clf_name,
            hp=hp_eff,
            X_res=X_res,
            y_res=y_res,
            eval_arrays=[X_va_sub, X_te_sub],
            pos_weight=meta["pos_weight"],
            threshold=meta["threshold"],
            prob_temp=meta["prob_temp"],
            seed=seed,
        )
    fit_sec = time.perf_counter() - t0

    n_total = len(data["features"])
    n_sel = len(sel_names)
    pos_after = int(np.sum(y_res == 1))
    neg_after = int(np.sum(y_res == 0))

    row: Dict[str, Any] = {
        "n_features_total": n_total,
        "n_selected": n_sel,
        "feature_reduction_ratio": float(1.0 - n_sel / float(n_total)),
        "fit_seconds": float(fit_sec),
        "train_pos_after": pos_after,
        "train_neg_after": neg_after,
        "class_weight_pos": float(meta["pos_weight"]),
        "imb_eff_ratio": float(pos_after / max(1, neg_after)),
        "selected_features": json.dumps(sel_names),
        "best_params": json.dumps(hp_eff),
        "hp": json.dumps(hp_eff),
        "selected": json.dumps(sel_names),
        "imb_group": meta["group_name"],
        "imb_group_id": int(group_id),
        "imb_method": meta["method_name"],
        "imb_method_slot": int(method_slot),
        "imb_method_params": json.dumps(meta["params"]),
        "feature_regime": meta["regime"],
        "n_cat_selected": len(reg_info["cat_idx"]),
        "n_num_selected": len(reg_info["num_idx"]),
        "decision_threshold": float(meta["threshold"]),
        "prob_temp": float(meta["prob_temp"]),
    }
    row.update(compute_metrics(y_va, va_prob, va_pred, "val"))
    row.update(compute_metrics(y_te, te_prob, te_pred, "test"))
    if return_fitted:
        row["_fitted_model"] = fitted_model
        row["_X_res"] = X_res
        row["_y_res"] = y_res
        row["_X_tr_sub"] = X_tr_sub
        row["_X_te_sub"] = X_te_sub
        row["_sel_names"] = sel_names
        row["_meta"] = meta
    return row


def leakage_guard_test(
    dataset_name: str = "framingham", clf_name: str = "rf", seed: int = 42
) -> Dict[str, Any]:
    """Verify resampler only ever receives inner-fold training rows (< n_train)."""
    data = load_dataset(dataset_name)
    seen_rows: List[int] = []
    mask = np.ones(len(data["features"]), dtype=bool)
    evaluate_candidate_cv(
        data,
        mask=mask,
        clf_name=clf_name,
        hp=DEFAULT_HPS[clf_name],
        group_id=2,
        method_slot=0,
        u_imb=[0.5, 0.7, 0.3, 0.4],
        seed=seed,
        audit_hook=seen_rows.append,
    )
    n_train = len(data["tryy"])
    return {
        "n_train": n_train,
        "resampler_rows_seen": seen_rows,
        "pass_resampler_infold": bool(seen_rows and max(seen_rows) < n_train),
    }
