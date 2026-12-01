"""Feature-type-aware class imbalance methods for PMG-SGO.

Supports 4 symmetric groups x 2 flexible methods (1 Primary + 1 Backup),
each parameterized by 4 normalized genes u in [0, 1]^4:
  Group 0 (oversampling):    0=smote_enc, 1=native_smote_routed
  Group 1 (undersampling):   0=cluster_under, 1=fast_iht
  Group 2 (hybrid):          0=smote_enc_cluster, 1=smote_enc_gower_enn
  Group 3 (algorithm_level): 0=adaptive_cost_sensitive, 1=threshold_calibration
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from imblearn.over_sampling import SMOTE, SMOTEN, SMOTENC, SVMSMOTE
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

FEATURE_SCHEMAS: Dict[str, Dict[str, List[str]]] = {
    "cleveland": {
        "categorical": ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        "numeric": ["age", "trestbps", "chol", "thalach", "oldpeak"],
    },
    "statlog": {
        "categorical": ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        "numeric": ["age", "trestbps", "chol", "thalach", "oldpeak"],
    },
    "hungarian": {
        "categorical": ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"],
        "numeric": ["age", "trestbps", "chol", "thalach", "oldpeak"],
    },
    "cardio": {
        "categorical": ["gender", "cholesterol", "gluc", "smoke", "alco", "active"],
        "numeric": ["age", "height", "weight", "ap_hi", "ap_lo"],
    },
    "framingham": {
        "categorical": [
            "male",
            "education",
            "currentSmoker",
            "BPMeds",
            "prevalentStroke",
            "prevalentHyp",
            "diabetes",
        ],
        "numeric": [
            "age",
            "cigsPerDay",
            "totChol",
            "sysBP",
            "diaBP",
            "BMI",
            "heartRate",
            "glucose",
        ],
    },
    "brfss": {
        "categorical": [
            "General_Health",
            "Checkup",
            "Exercise",
            "Skin_Cancer",
            "Other_Cancer",
            "Depression",
            "Diabetes",
            "Arthritis",
            "Sex",
            "Age_Category",
            "Smoking_History",
        ],
        "numeric": [
            "Height_(cm)",
            "Weight_(kg)",
            "BMI",
            "Alcohol_Consumption",
            "Fruit_Consumption",
            "Green_Vegetables_Consumption",
            "FriedPotato_Consumption",
        ],
    },
    "spectf": {
        "categorical": [],
        "numeric": [f"F{roi}{phase}" for roi in range(1, 23) for phase in ("R", "S")],
    },
    "heart_2020": {
        "categorical": [
            "Smoking",
            "AlcoholDrinking",
            "Stroke",
            "DiffWalking",
            "Sex",
            "AgeCategory",
            "Race",
            "Diabetic",
            "PhysicalActivity",
            "GenHealth",
            "Asthma",
            "KidneyDisease",
            "SkinCancer",
        ],
        "numeric": ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"],
    },
}


def _register_schemas_from_info() -> None:
    """Populate FEATURE_SCHEMAS for datasets whose metadata specifies cat/num lists."""
    info_path = Path(__file__).resolve().parent.parent / "data" / "info.json"
    if not info_path.exists():
        return
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        for ds_name, meta in info.items():
            if ds_name not in FEATURE_SCHEMAS and (
                "categorical_features" in meta or "numeric_features" in meta
            ):
                FEATURE_SCHEMAS[ds_name] = {
                    "categorical": list(meta.get("categorical_features", [])),
                    "numeric": list(meta.get("numeric_features", [])),
                }
    except Exception:
        pass


_register_schemas_from_info()

GROUP_NAMES: Dict[int, str] = {
    0: "oversampling",
    1: "undersampling",
    2: "hybrid",
    3: "algorithm_level",
}

GROUP_SPECS: Dict[int, Dict[int, Dict[str, Any]]] = {
    0: {
        0: {
            "name": "smote_enc",
            "label": "SMOTE-ENC (Primary)",
            "params": ["sampling_strategy", "k_neighbors", "assoc_scale", "safe_ratio_min"],
        },
        1: {
            "name": "native_smote_routed",
            "label": "Type-Routed Native SMOTE (Backup)",
            "params": ["sampling_strategy", "k_neighbors", "m_neighbors", "out_step"],
        },
    },
    1: {
        0: {
            "name": "cluster_under",
            "label": "Cluster-Based Undersampling (Primary)",
            "params": ["sampling_strategy", "n_clusters", "selection_mode", "cat_weight"],
        },
        1: {
            "name": "fast_iht",
            "label": "Fast IHT (Backup)",
            "params": ["sampling_strategy", "estimator", "hardness_mix", "cv_folds"],
        },
    },
    2: {
        0: {
            "name": "smote_enc_cluster",
            "label": "SMOTE-ENC + Cluster Downsampling (Primary)",
            "params": ["over_strength", "final_ratio", "k_neighbors", "n_clusters"],
        },
        1: {
            "name": "smote_enc_gower_enn",
            "label": "SMOTE-ENC + Gower-ENN (Backup)",
            "params": ["over_strength", "final_ratio", "k_smote", "k_enn"],
        },
    },
    3: {
        0: {
            "name": "adaptive_cost_sensitive",
            "label": "Adaptive Cost-Sensitive (Primary)",
            "params": ["weight_mode", "pos_weight_mult", "max_weight_cap", "prior_smooth"],
        },
        1: {
            "name": "threshold_calibration",
            "label": "Threshold + Calibration (Backup)",
            "params": ["decision_threshold", "weight_mode", "prob_temp", "pos_weight_mult"],
        },
    },
}


def detect_feature_regime(
    selected_feature_names: Sequence[str],
    dataset_name: str,
    X: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Identify categorical vs numeric indices and regime for a feature subset."""
    schema = FEATURE_SCHEMAS.get(dataset_name, {})
    cat_set = set(schema.get("categorical", []))
    num_set = set(schema.get("numeric", []))

    cat_idx: List[int] = []
    num_idx: List[int] = []
    for i, name in enumerate(selected_feature_names):
        if name in cat_set:
            cat_idx.append(i)
        elif name in num_set:
            num_idx.append(i)
        elif X is not None:
            n_uniq = len(np.unique(np.round(X[:, i], 6)))
            if n_uniq <= 15:
                cat_idx.append(i)
            else:
                num_idx.append(i)
        else:
            num_idx.append(i)

    if cat_idx and num_idx:
        regime = "mixed"
    elif num_idx and not cat_idx:
        regime = "all_numeric"
    else:
        regime = "all_categorical"

    return {"regime": regime, "cat_idx": cat_idx, "num_idx": num_idx}


def _lerp(u: float, lo: float, hi: float) -> float:
    return float(lo + np.clip(u, 0.0, 1.0) * (hi - lo))


def _lerp_int(u: float, lo: int, hi: int) -> int:
    val = int(round(lo + np.clip(u, 0.0, 1.0) * (hi - lo)))
    return max(lo, min(hi, val))


def _pick_choice(u: float, choices: Sequence[Any]) -> Any:
    idx = int(np.floor(np.clip(u, 0.0, 0.999999) * len(choices)))
    return choices[idx]


def decode_imbalance_params(
    group_id: int, method_slot: int, u_imb: Sequence[float]
) -> Dict[str, Any]:
    """Decode normalized [0, 1]^4 genes into concrete method hyperparameters."""
    u = np.clip(np.asarray(u_imb, dtype=float), 0.0, 1.0)
    if len(u) < 4:
        u = np.pad(u, (0, 4 - len(u)), constant_values=0.5)

    if group_id == 0 and method_slot == 0:
        return {
            "sampling_strategy": _lerp(u[0], 0.25, 1.0),
            "k_neighbors": _lerp_int(u[1], 3, 15),
            "assoc_scale": _lerp(u[2], 0.5, 2.0),
            "safe_ratio_min": _lerp(u[3], 0.0, 0.5),
        }
    if group_id == 0 and method_slot == 1:
        return {
            "sampling_strategy": _lerp(u[0], 0.25, 1.0),
            "k_neighbors": _lerp_int(u[1], 3, 15),
            "m_neighbors": _lerp_int(u[2], 5, 20),
            "out_step": _lerp(u[3], 0.1, 1.0),
        }
    if group_id == 1 and method_slot == 0:
        return {
            "sampling_strategy": _lerp(u[0], 0.25, 1.0),
            "n_clusters": _lerp_int(u[1], 3, 20),
            "selection_mode": _pick_choice(
                u[2], ["proportional_random", "medoid_core", "boundary_aware"]
            ),
            "cat_weight": _lerp(u[3], 0.2, 2.0),
        }
    if group_id == 1 and method_slot == 1:
        return {
            "sampling_strategy": _lerp(u[0], 0.25, 1.0),
            "estimator": _pick_choice(u[1], ["LR", "DT", "ET"]),
            "hardness_mix": _lerp(u[2], 0.0, 1.0),
            "cv_folds": _pick_choice(u[3], [2, 3]),
        }
    if group_id == 2 and method_slot == 0:
        return {
            "over_strength": _lerp(u[0], 0.05, 0.75),
            "final_ratio": _lerp(u[1], 0.50, 1.0),
            "k_neighbors": _lerp_int(u[2], 3, 15),
            "n_clusters": _lerp_int(u[3], 3, 20),
        }
    if group_id == 2 and method_slot == 1:
        return {
            "over_strength": _lerp(u[0], 0.05, 0.75),
            "final_ratio": _lerp(u[1], 0.50, 1.0),
            "k_smote": _lerp_int(u[2], 3, 15),
            "k_enn": _lerp_int(u[3], 3, 9),
        }
    if group_id == 3 and method_slot == 0:
        return {
            "weight_mode": _pick_choice(u[0], ["none", "sqrt_ir", "linear_ir"]),
            "pos_weight_mult": _lerp(u[1], 0.5, 2.5),
            "max_weight_cap": _lerp(u[2], 2.0, 15.0),
            "prior_smooth": _lerp(u[3], 0.0, 0.3),
        }
    return {
        "decision_threshold": _lerp(u[0], 0.20, 0.80),
        "weight_mode": _pick_choice(u[1], ["none", "sqrt_ir"]),
        "prob_temp": _lerp(u[2], 0.5, 2.0),
        "pos_weight_mult": _lerp(u[3], 0.7, 1.8),
    }


def compute_meet_in_the_middle_targets(
    n_min: int, n_maj: int, over_strength: float, final_ratio: float
) -> Tuple[int, int]:
    """Compute intermediate minority upsampling and majority downsampling targets."""
    if n_min >= n_maj:
        return n_min, n_maj
    n_min_t = int(round(n_min + np.clip(over_strength, 0.0, 1.0) * (n_maj - n_min)))
    n_min_t = max(n_min, min(n_maj, n_min_t))
    n_maj_t = int(round(n_min_t / max(float(final_ratio), 1e-6)))
    n_maj_t = min(n_maj, max(n_min_t, n_maj_t))
    return n_min_t, n_maj_t


def _encode_discrete_columns(
    X: np.ndarray, cat_idx: Sequence[int]
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Map float-scaled discrete columns to integer IDs and keep reverse lookup."""
    X_int = np.zeros((X.shape[0], len(cat_idx)), dtype=np.int64)
    uniques: Dict[int, np.ndarray] = {}
    for pos, col_i in enumerate(cat_idx):
        col = np.round(X[:, col_i], 6)
        u_vals, inv = np.unique(col, return_inverse=True)
        # Map back to exact original float representatives
        orig_u = np.array([X[inv == k, col_i][0] for k in range(len(u_vals))], dtype=float)
        X_int[:, pos] = inv
        uniques[col_i] = orig_u
    return X_int, uniques


def _build_mixed_embedding(
    X: np.ndarray, cat_idx: Sequence[int], num_idx: Sequence[int], cat_weight: float = 1.0
) -> np.ndarray:
    """Create a scaled numeric+one-hot representation for fast clustering."""
    parts: List[np.ndarray] = []
    if num_idx:
        X_num = X[:, num_idx].astype(float)
        std = np.std(X_num, axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        parts.append((X_num - np.mean(X_num, axis=0)) / std)
    if cat_idx:
        X_int, _ = _encode_discrete_columns(X, cat_idx)
        for pos in range(X_int.shape[1]):
            n_cat = int(X_int[:, pos].max()) + 1
            if n_cat <= 1:
                continue
            oh = np.eye(n_cat, dtype=float)[X_int[:, pos]] * float(cat_weight) / np.sqrt(max(1, n_cat))
            parts.append(oh)
    if not parts:
        return np.zeros((X.shape[0], 1), dtype=float)
    return np.hstack(parts)


def compute_mixed_distance_matrix(
    A: np.ndarray,
    B: np.ndarray,
    cat_idx: Sequence[int],
    num_idx: Sequence[int],
    cat_weight: float = 1.0,
) -> np.ndarray:
    """Vectorized Gower-style distance matrix between rows of A and rows of B."""
    n_a, n_b = A.shape[0], B.shape[0]
    total_dist = np.zeros((n_a, n_b), dtype=float)
    total_weight = 0.0

    if num_idx:
        A_num = A[:, num_idx].astype(float)
        B_num = B[:, num_idx].astype(float)
        combined = np.vstack([A_num, B_num])
        rng = np.ptp(combined, axis=0)
        valid = rng > 1e-9
        if np.any(valid):
            A_v = A_num[:, valid] / rng[valid]
            B_v = B_num[:, valid] / rng[valid]
            # Sum of absolute normalized differences
            num_d = np.abs(A_v[:, None, :] - B_v[None, :, :]).sum(axis=2)
            total_dist += num_d
            total_weight += float(np.sum(valid))

    if cat_idx:
        A_cat = np.round(A[:, cat_idx], 6)
        B_cat = np.round(B[:, cat_idx], 6)
        # Simple matching mismatch (0 if equal, 1 if different)
        cat_d = (np.abs(A_cat[:, None, :] - B_cat[None, :, :]) > 1e-6).sum(axis=2).astype(float)
        total_dist += float(cat_weight) * cat_d
        total_weight += float(cat_weight) * len(cat_idx)

    if total_weight <= 1e-12:
        return total_dist
    return total_dist / total_weight


def smote_enc_resample(
    X: np.ndarray,
    y: np.ndarray,
    cat_idx: Sequence[int],
    num_idx: Sequence[int],
    target_n_min: int,
    k_neighbors: int = 5,
    assoc_scale: float = 1.0,
    safe_ratio_min: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """SMOTE-ENC (Mukherjee & Khushi, ASI 2021) with optional safe-level filtering.

    Preserves exact discrete values on categorical features (never creates fractional
    categories) and supports all_numeric, mixed, and all_categorical regimes.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    min_mask = y == 1
    X_min = X[min_mask]
    n_min = X_min.shape[0]
    n_to_gen = int(target_n_min) - n_min
    if n_to_gen <= 0 or n_min == 0:
        return X.copy(), y.copy()

    if n_min == 1:
        synth = np.repeat(X_min, n_to_gen, axis=0)
        return np.vstack([X, synth]), np.concatenate([y, np.ones(n_to_gen, dtype=y.dtype)])

    # Build SMOTE-ENC encoded feature space for distance calculation
    X_enc = np.zeros_like(X, dtype=float)
    if num_idx:
        X_num = X[:, num_idx].astype(float)
        X_enc[:, num_idx] = X_num
        num_stds = np.std(X_num[min_mask], axis=0)
        pos_stds = num_stds[num_stds > 1e-9]
        med_std = float(np.median(pos_stds)) if len(pos_stds) > 0 else 1.0
    else:
        med_std = 1.0

    cat_uniques: Dict[int, np.ndarray] = {}
    if cat_idx:
        p_min_global = float(np.mean(y == 1))
        ir_total = float(len(y))
        X_int, cat_uniques = _encode_discrete_columns(X, cat_idx)
        for pos, col_i in enumerate(cat_idx):
            col_codes = X_int[:, pos]
            n_cats = len(cat_uniques[col_i])
            code_scores = np.zeros(n_cats, dtype=float)
            for c_val in range(n_cats):
                c_mask = col_codes == c_val
                t_c = float(np.sum(c_mask))
                if t_c <= 0:
                    continue
                o_c = float(np.sum(c_mask & min_mask))
                e_c = t_c * p_min_global
                chi = (o_c - e_c) / np.sqrt(max(e_c * (1.0 - p_min_global), 1e-9))
                code_scores[c_val] = (o_c / ir_total + 0.1 * chi) * med_std * float(assoc_scale)
            X_enc[:, col_i] = code_scores[col_codes]

    X_enc_min = X_enc[min_mask]
    k_eff = max(1, min(int(k_neighbors), n_min - 1))

    # Optional safe-level seed filtering (checks fraction of minority neighbors in full X_enc)
    seed_indices = np.arange(n_min)
    if safe_ratio_min > 1e-6 and X.shape[0] > k_eff + 1:
        k_check = min(max(k_eff, 5), X.shape[0] - 1)
        d_all = np.linalg.norm(X_enc_min[:, None, :] - X_enc[None, :, :], axis=2)
        nn_all = np.argsort(d_all, axis=1)[:, 1 : k_check + 1]
        min_frac = np.mean(y[nn_all] == 1, axis=1)
        safe_idx = np.where(min_frac >= float(safe_ratio_min))[0]
        if len(safe_idx) >= 2:
            seed_indices = safe_idx

    # Minority-to-minority kNN in SMOTE-ENC space
    d_min = np.linalg.norm(X_enc_min[:, None, :] - X_enc_min[None, :, :], axis=2)
    np.fill_diagonal(d_min, np.inf)
    nn_min = np.argsort(d_min, axis=1)[:, :k_eff]

    chosen_seeds = rng.choice(seed_indices, size=n_to_gen, replace=True)
    chosen_nbr_pos = rng.integers(0, k_eff, size=n_to_gen)
    chosen_nbrs = nn_min[chosen_seeds, chosen_nbr_pos]
    alphas = rng.uniform(0.0, 1.0, size=(n_to_gen, 1))

    synth = np.zeros((n_to_gen, X.shape[1]), dtype=float)
    if num_idx:
        x_a = X_min[chosen_seeds][:, num_idx]
        x_b = X_min[chosen_nbrs][:, num_idx]
        synth[:, num_idx] = x_a + alphas * (x_b - x_a)

    if cat_idx:
        # Majority vote across seed's k_eff minority neighbors for each categorical column
        for pos, col_i in enumerate(cat_idx):
            orig_vals = cat_uniques[col_i]
            if len(orig_vals) == 1:
                synth[:, col_i] = orig_vals[0]
                continue
            # Gather integer codes of seed + its k_eff neighbors
            nbr_codes = X_int[min_mask, pos][nn_min[chosen_seeds]]  # (n_to_gen, k_eff)
            seed_codes = X_int[min_mask, pos][chosen_seeds][:, None]
            pool = np.hstack([seed_codes, nbr_codes])  # (n_to_gen, k_eff + 1)
            n_cats = len(orig_vals)
            counts = np.zeros((n_to_gen, n_cats), dtype=np.int64)
            for c_val in range(n_cats):
                counts[:, c_val] = np.sum(pool == c_val, axis=1)
            # Break ties slightly randomly to avoid degenerate bias
            tie_noise = rng.uniform(0.0, 1e-3, size=counts.shape)
            best_codes = np.argmax(counts + tie_noise, axis=1)
            synth[:, col_i] = orig_vals[best_codes]

    X_res = np.vstack([X, synth])
    y_res = np.concatenate([y, np.ones(n_to_gen, dtype=y.dtype)])
    return X_res, y_res


def _native_smote_routed(
    X: np.ndarray,
    y: np.ndarray,
    cat_idx: Sequence[int],
    num_idx: Sequence[int],
    regime: str,
    params: Dict[str, Any],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Type-routed native imbalanced-learn oversampler (SVMSMOTE / SMOTENC / SMOTEN)."""
    n_min = int(np.sum(y == 1))
    n_maj = int(np.sum(y == 0))
    target_n_min = max(n_min, int(round(float(params["sampling_strategy"]) * n_maj)))
    if target_n_min <= n_min or n_min < 2:
        return X.copy(), y.copy()

    k_eff = max(1, min(int(params["k_neighbors"]), n_min - 1))
    m_eff = max(1, min(int(params["m_neighbors"]), len(y) - 1))
    strategy = {1: target_n_min}
    rng = np.random.default_rng(seed)

    try:
        if regime == "all_numeric":
            sampler = SVMSMOTE(
                sampling_strategy=strategy,
                k_neighbors=k_eff,
                m_neighbors=m_eff,
                out_step=float(params["out_step"]),
                random_state=seed,
            )
            return sampler.fit_resample(X, y)

        if regime == "mixed":
            X_work = X.copy()
            X_int, cat_uniques = _encode_discrete_columns(X, cat_idx)
            for pos, col_i in enumerate(cat_idx):
                X_work[:, col_i] = X_int[:, pos]
            sampler = SMOTENC(
                categorical_features=list(cat_idx),
                sampling_strategy=strategy,
                k_neighbors=k_eff,
                random_state=seed,
            )
            X_res, y_res = sampler.fit_resample(X_work, y)
            for pos, col_i in enumerate(cat_idx):
                codes = np.clip(np.round(X_res[:, col_i]).astype(int), 0, len(cat_uniques[col_i]) - 1)
                X_res[:, col_i] = cat_uniques[col_i][codes]
            return X_res, y_res

        # all_categorical
        X_int, cat_uniques = _encode_discrete_columns(X, cat_idx)
        sampler = SMOTEN(
            sampling_strategy=strategy,
            k_neighbors=k_eff,
            random_state=seed,
        )
        X_res_int, y_res = sampler.fit_resample(X_int, y)
        X_res = np.zeros((X_res_int.shape[0], X.shape[1]), dtype=float)
        for pos, col_i in enumerate(cat_idx):
            codes = np.clip(np.round(X_res_int[:, pos]).astype(int), 0, len(cat_uniques[col_i]) - 1)
            X_res[:, col_i] = cat_uniques[col_i][codes]
        return X_res, y_res
    except Exception:
        # Safe fallback for extreme edge cases (e.g., SVMSMOTE finds 0 support vectors)
        return smote_enc_resample(
            X, y, cat_idx, num_idx, target_n_min=target_n_min, k_neighbors=k_eff, rng=rng
        )


def _cluster_undersample(
    X: np.ndarray,
    y: np.ndarray,
    cat_idx: Sequence[int],
    num_idx: Sequence[int],
    target_n_maj: int,
    n_clusters: int,
    selection_mode: str,
    cat_weight: float,
    rng: np.random.Generator,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Feature-type-aware cluster-based majority undersampling."""
    maj_idx = np.where(y == 0)[0]
    min_idx = np.where(y == 1)[0]
    n_maj = len(maj_idx)
    target_n_maj = max(1, min(n_maj, int(target_n_maj)))
    if target_n_maj >= n_maj:
        return X.copy(), y.copy()

    emb = _build_mixed_embedding(X, cat_idx, num_idx, cat_weight=cat_weight)
    emb_maj = emb[maj_idx]
    emb_min = emb[min_idx]
    k_c = max(1, min(int(n_clusters), n_maj))

    if k_c == 1:
        labels = np.zeros(n_maj, dtype=int)
        centers = np.mean(emb_maj, axis=0, keepdims=True)
    else:
        km_cls = MiniBatchKMeans if n_maj > 1500 else KMeans
        km = km_cls(n_clusters=k_c, random_state=seed, n_init=3)
        labels = km.fit_predict(emb_maj)
        centers = km.cluster_centers_

    # Proportional quota allocation per cluster (largest remainder method)
    counts = np.bincount(labels, minlength=k_c)
    raw_quota = counts * (float(target_n_maj) / float(n_maj))
    quotas = np.floor(raw_quota).astype(int)
    quotas = np.minimum(quotas, counts)
    rem = target_n_maj - int(np.sum(quotas))
    if rem > 0:
        remainders = raw_quota - quotas
        for cid in np.argsort(-remainders):
            if rem <= 0:
                break
            if quotas[cid] < counts[cid]:
                quotas[cid] += 1
                rem -= 1

    min_centroid = np.mean(emb_min, axis=0) if len(emb_min) else np.zeros(emb.shape[1])
    chosen_maj: List[np.ndarray] = []
    for cid in range(k_c):
        q = int(quotas[cid])
        if q <= 0:
            continue
        members = np.where(labels == cid)[0]
        if q >= len(members):
            chosen_maj.append(maj_idx[members])
            continue
        if selection_mode == "medoid_core":
            d = np.linalg.norm(emb_maj[members] - centers[cid], axis=1)
            pick = members[np.argsort(d)[:q]]
        elif selection_mode == "boundary_aware":
            d = np.linalg.norm(emb_maj[members] - min_centroid, axis=1)
            pick = members[np.argsort(d)[:q]]
        else:
            pick = rng.choice(members, size=q, replace=False)
        chosen_maj.append(maj_idx[pick])

    keep_idx = np.sort(np.concatenate([min_idx] + chosen_maj))
    return X[keep_idx], y[keep_idx]


def _fast_iht_undersample(
    X: np.ndarray,
    y: np.ndarray,
    params: Dict[str, Any],
    rng: np.random.Generator,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast Instance Hardness Threshold (Smith et al., ML 2014) majority undersampling."""
    maj_idx = np.where(y == 0)[0]
    min_idx = np.where(y == 1)[0]
    n_maj = len(maj_idx)
    n_min = len(min_idx)
    target_n_maj = max(1, min(n_maj, int(round(n_min / max(float(params["sampling_strategy"]), 1e-6)))))
    if target_n_maj >= n_maj:
        return X.copy(), y.copy()

    cv_folds = min(int(params["cv_folds"]), max(2, min(n_min, n_maj)))
    est_name = str(params["estimator"])
    probs_maj = np.full(len(y), 0.5, dtype=float)

    if cv_folds >= 2 and n_min >= 2 and n_maj >= 2:
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        for tr_i, va_i in skf.split(X, y):
            if est_name == "LR":
                est = LogisticRegression(max_iter=200, random_state=seed)
            elif est_name == "DT":
                est = DecisionTreeClassifier(max_depth=5, random_state=seed)
            else:
                est = ExtraTreesClassifier(n_estimators=20, max_depth=6, n_jobs=1, random_state=seed)
            est.fit(X[tr_i], y[tr_i])
            p = est.predict_proba(X[va_i])
            if p.shape[1] == 2:
                probs_maj[va_i] = p[:, 0]

    # Higher prob of class 0 = easier / cleaner majority; lower prob = high instance hardness
    ease_scores = probs_maj[maj_idx]
    mix = float(params["hardness_mix"])
    # mix=0 -> deterministic easiest-kept (drop hardest); mix=1 -> probabilistic weighted sampling
    if mix <= 0.15:
        keep_local = np.argsort(-ease_scores)[:target_n_maj]
    else:
        weights = np.power(np.clip(ease_scores, 0.02, 1.0), 1.0 + 2.0 * (1.0 - mix))
        weights /= np.sum(weights)
        keep_local = rng.choice(len(maj_idx), size=target_n_maj, replace=False, p=weights)

    keep_idx = np.sort(np.concatenate([min_idx, maj_idx[keep_local]]))
    return X[keep_idx], y[keep_idx]


def _gower_enn_clean_and_trim(
    X: np.ndarray,
    y: np.ndarray,
    cat_idx: Sequence[int],
    num_idx: Sequence[int],
    target_n_maj: int,
    k_enn: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gower/mixed-distance ENN cleaning on majority + controlled trim to target_n_maj."""
    maj_idx = np.where(y == 0)[0]
    min_idx = np.where(y == 1)[0]
    n_maj = len(maj_idx)
    if n_maj <= target_n_maj or len(y) < 4:
        return X.copy(), y.copy()

    k_eff = max(1, min(int(k_enn), len(y) - 1))
    # Compute mixed distances from majority samples to all samples (chunked if large)
    n_all = X.shape[0]
    majority_support = np.zeros(n_maj, dtype=float)
    chunk = 512
    for start in range(0, n_maj, chunk):
        end = min(n_maj, start + chunk)
        d = compute_mixed_distance_matrix(X[maj_idx[start:end]], X, cat_idx, num_idx, cat_weight=1.0)
        # Exclude self-match
        for r_i, orig_i in enumerate(maj_idx[start:end]):
            d[r_i, orig_i] = np.inf
        nn = np.argpartition(d, kth=min(k_eff, n_all - 1) - 1, axis=1)[:, :k_eff]
        # Fraction of neighbors that are majority (0)
        majority_support[start:end] = np.mean(y[nn] == 0, axis=1)

    # ENN 'mode': keep majority points with >= 0.5 majority neighbor support, respecting target floor
    clean_mask = majority_support >= 0.5
    n_clean = int(np.sum(clean_mask))
    if n_clean > target_n_maj:
        clean_members = maj_idx[clean_mask]
        pick = rng.choice(clean_members, size=target_n_maj, replace=False)
    elif n_clean == target_n_maj:
        pick = maj_idx[clean_mask]
    else:
        # Keep highest-support majority samples up to target_n_maj
        noise = rng.uniform(0.0, 1e-4, size=n_maj)
        order = np.argsort(-(majority_support + noise))
        pick = maj_idx[order[:target_n_maj]]

    keep_idx = np.sort(np.concatenate([min_idx, pick]))
    return X[keep_idx], y[keep_idx]


def _compute_ir_weight(
    y: np.ndarray, weight_mode: str, pos_weight_mult: float, max_weight_cap: float, prior_smooth: float = 0.0
) -> float:
    n_pos = max(1, int(np.sum(y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))
    ir = float(n_neg) / float(n_pos)
    if weight_mode == "none":
        base = 1.0
    elif weight_mode == "sqrt_ir":
        base = float(np.sqrt(max(ir, 1.0)))
    else:
        base = float(max(ir, 1.0))
    w = base * float(pos_weight_mult)
    w = (1.0 - float(prior_smooth)) * w + float(prior_smooth) * 1.0
    return float(np.clip(w, 0.25, float(max_weight_cap)))


def apply_imbalance_method(
    X: np.ndarray,
    y: np.ndarray,
    group_id: int,
    method_slot: int,
    u_imb: Sequence[float],
    cat_idx: Sequence[int],
    num_idx: Sequence[int],
    seed: int = 42,
    feature_regime: str | None = None,
    params_override: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Apply the selected flexible imbalance method inside a CV fold."""
    params = dict(params_override) if params_override is not None else decode_imbalance_params(group_id, method_slot, u_imb)
    if feature_regime is None:
        if cat_idx and num_idx:
            feature_regime = "mixed"
        elif num_idx:
            feature_regime = "all_numeric"
        else:
            feature_regime = "all_categorical"

    rng = np.random.default_rng(seed)
    n_min = int(np.sum(y == 1))
    n_maj = int(np.sum(y == 0))
    method_name = GROUP_SPECS[group_id][method_slot]["name"]
    group_name = GROUP_NAMES[group_id]

    pos_weight = 1.0
    threshold = 0.5
    prob_temp = 1.0

    if group_id == 0 and method_slot == 0:
        # SMOTE-ENC
        target_n_min = max(n_min, int(round(float(params["sampling_strategy"]) * n_maj)))
        X_res, y_res = smote_enc_resample(
            X,
            y,
            cat_idx=cat_idx,
            num_idx=num_idx,
            target_n_min=target_n_min,
            k_neighbors=int(params["k_neighbors"]),
            assoc_scale=float(params["assoc_scale"]),
            safe_ratio_min=float(params["safe_ratio_min"]),
            rng=rng,
        )
    elif group_id == 0 and method_slot == 1:
        # Type-routed native SMOTE (SVMSMOTE / SMOTENC / SMOTEN)
        X_res, y_res = _native_smote_routed(
            X, y, cat_idx=cat_idx, num_idx=num_idx, regime=feature_regime, params=params, seed=seed
        )
    elif group_id == 1 and method_slot == 0:
        # Cluster-based undersampling
        target_n_maj = max(1, min(n_maj, int(round(n_min / max(float(params["sampling_strategy"]), 1e-6)))))
        X_res, y_res = _cluster_undersample(
            X,
            y,
            cat_idx=cat_idx,
            num_idx=num_idx,
            target_n_maj=target_n_maj,
            n_clusters=int(params["n_clusters"]),
            selection_mode=str(params["selection_mode"]),
            cat_weight=float(params["cat_weight"]),
            rng=rng,
            seed=seed,
        )
    elif group_id == 1 and method_slot == 1:
        # Fast IHT undersampling
        X_res, y_res = _fast_iht_undersample(X, y, params=params, rng=rng, seed=seed)
    elif group_id == 2 and method_slot == 0:
        # Hybrid Meet-in-the-Middle: SMOTE-ENC + Cluster Downsampling
        n_min_t, n_maj_t = compute_meet_in_the_middle_targets(
            n_min, n_maj, float(params["over_strength"]), float(params["final_ratio"])
        )
        X_over, y_over = smote_enc_resample(
            X,
            y,
            cat_idx=cat_idx,
            num_idx=num_idx,
            target_n_min=n_min_t,
            k_neighbors=int(params["k_neighbors"]),
            rng=rng,
        )
        X_res, y_res = _cluster_undersample(
            X_over,
            y_over,
            cat_idx=cat_idx,
            num_idx=num_idx,
            target_n_maj=n_maj_t,
            n_clusters=int(params["n_clusters"]),
            selection_mode="proportional_random",
            cat_weight=1.0,
            rng=rng,
            seed=seed,
        )
    elif group_id == 2 and method_slot == 1:
        # Hybrid Meet-in-the-Middle: SMOTE-ENC + Gower-ENN + Controlled Downsampling
        n_min_t, n_maj_t = compute_meet_in_the_middle_targets(
            n_min, n_maj, float(params["over_strength"]), float(params["final_ratio"])
        )
        X_over, y_over = smote_enc_resample(
            X,
            y,
            cat_idx=cat_idx,
            num_idx=num_idx,
            target_n_min=n_min_t,
            k_neighbors=int(params["k_smote"]),
            rng=rng,
        )
        X_res, y_res = _gower_enn_clean_and_trim(
            X_over,
            y_over,
            cat_idx=cat_idx,
            num_idx=num_idx,
            target_n_maj=n_maj_t,
            k_enn=int(params["k_enn"]),
            rng=rng,
        )
    elif group_id == 3 and method_slot == 0:
        # Algorithm-level: Adaptive Cost-Sensitive Weighting
        X_res, y_res = X.copy(), y.copy()
        pos_weight = _compute_ir_weight(
            y,
            weight_mode=str(params["weight_mode"]),
            pos_weight_mult=float(params["pos_weight_mult"]),
            max_weight_cap=float(params["max_weight_cap"]),
            prior_smooth=float(params["prior_smooth"]),
        )
    else:
        # Algorithm-level: Threshold Moving + Temperature Calibration
        X_res, y_res = X.copy(), y.copy()
        pos_weight = _compute_ir_weight(
            y,
            weight_mode=str(params["weight_mode"]),
            pos_weight_mult=float(params["pos_weight_mult"]),
            max_weight_cap=12.0,
            prior_smooth=0.0,
        )
        threshold = float(params["decision_threshold"])
        prob_temp = float(params["prob_temp"])

    meta = {
        "group_id": int(group_id),
        "group_name": group_name,
        "method_slot": int(method_slot),
        "method_name": method_name,
        "regime": feature_regime,
        "params": params,
        "pos_weight": float(pos_weight),
        "threshold": float(threshold),
        "prob_temp": float(prob_temp),
    }
    return X_res, y_res, meta
