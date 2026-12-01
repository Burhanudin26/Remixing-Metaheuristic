"""Self-contained BMAO V3 core (Canonical Mayfly + Bit-Flip V-Shape + M1-M4).

Ported directly from `Percobaan Final KK/bmao_v3/{transfer.py, mechanisms.py, bmao_v3.py}`
with zero external path dependencies, plus optional `non_const_mask` guards so constant
features are never the sole selected features.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score

MIN_FEATURES = 2
BITFLIP_MODES = {"vshape_tanh_flip", "vshape_arctan_flip"}
LEGACY_MODES = {"vshape_tanh_legacy", "vshape_arctan_legacy"}
ALL_MODES = [
    "sigmoid_s",
    "vshape_tanh_flip",
    "vshape_arctan_flip",
    "vshape_tanh_legacy",
    "vshape_arctan_legacy",
]

# Canonical Mayfly constants (Zervoudakis & Tsafarakis, 2020)
A1, A2, BETA = 1.0, 1.5, 0.5
G0, G1 = 0.9, 0.4
D0, DELTA = 0.1, 0.9
FL0 = 0.1
VMAX = 6.0


# --------------------------------------------------------------------------- transfer
def transfer_value(mode: str, value: np.ndarray | Sequence[float]) -> np.ndarray:
    """Compute transfer probability; `value` is velocity (bit-flip) or position (legacy/sigmoid)."""
    arr = np.asarray(value, dtype=float)
    if mode == "vshape_tanh_flip":
        return np.abs(np.tanh(arr))
    if mode == "vshape_arctan_flip":
        return np.abs((2.0 / np.pi) * np.arctan((np.pi / 2.0) * arr))
    if mode == "vshape_tanh_legacy":
        z = (arr - 0.5) * 12.0
        return np.abs(np.tanh(z))
    if mode == "vshape_arctan_legacy":
        z = (arr - 0.5) * 12.0
        return np.abs((2.0 / np.pi) * np.arctan((np.pi / 2.0) * z))
    if mode == "sigmoid_s":
        return 1.0 / (1.0 + np.exp(-6.0 * (arr - 0.5)))
    raise ValueError(f"Unknown transfer mode: {mode}")


def repair_mask(
    mask: np.ndarray,
    score: np.ndarray,
    min_features: int = MIN_FEATURES,
    non_const_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Activate highest-scoring valid features if fewer than `min_features` are active."""
    out = np.asarray(mask, dtype=int).copy()
    sc = np.asarray(score, dtype=float).copy()
    if non_const_mask is not None:
        nc = np.asarray(non_const_mask, dtype=bool)
        if np.any(nc):
            out[~nc] = 0
            sc[~nc] = -1e9
            eff_min = min(int(min_features), int(np.sum(nc)))
        else:
            eff_min = min(int(min_features), len(out))
    else:
        eff_min = min(int(min_features), len(out))

    if int(out.sum()) < eff_min:
        top = np.argsort(-sc)[:eff_min]
        out[:] = 0
        out[top] = 1
    return out


def mask_from_transfer(
    mode: str,
    x: np.ndarray,
    v: np.ndarray,
    parent_mask: np.ndarray,
    rng: np.random.Generator,
    prior: np.ndarray | None = None,
    min_features: int = MIN_FEATURES,
    non_const_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute binary mask from position/velocity according to the transfer mode."""
    parent = np.asarray(parent_mask, dtype=int)
    if mode in BITFLIP_MODES:
        flip_p = transfer_value(mode, v)
        flips = (rng.random(len(parent)) < flip_p).astype(int)
        mask = parent ^ flips
        score = np.abs(np.asarray(v, dtype=float))
    elif mode in LEGACY_MODES or mode == "sigmoid_s":
        p = transfer_value(mode, x)
        mask = (rng.random(len(p)) < p).astype(int)
        score = np.abs(np.asarray(x, dtype=float) - 0.5)
    else:
        raise ValueError(mode)
    if prior is not None:
        score = score + np.asarray(prior, dtype=float)
    return repair_mask(mask, score, min_features=min_features, non_const_mask=non_const_mask)


def initial_mask(
    mode: str,
    x: np.ndarray,
    rng: np.random.Generator,
    prior: np.ndarray | None = None,
    min_features: int = MIN_FEATURES,
    non_const_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Initial binary mask: prior-biased for M1, or Bernoulli(0.5) / transfer-based."""
    if prior is not None:
        p = np.clip(np.asarray(prior, dtype=float), 0.05, 0.95)
        mask = (rng.random(len(p)) < p).astype(int)
        score = p
    elif mode in LEGACY_MODES or mode == "sigmoid_s":
        mask = (rng.random(len(x)) < transfer_value(mode, x)).astype(int)
        score = np.abs(np.asarray(x) - 0.5)
    else:
        mask = (rng.random(len(x)) < 0.5).astype(int)
        score = np.abs(np.asarray(x) - 0.5)
    return repair_mask(mask, score, min_features=min_features, non_const_mask=non_const_mask)


def positions_from_mask(
    mask: np.ndarray, rng: np.random.Generator, jitter: float = 0.05
) -> np.ndarray:
    """Continuous positions in [0, 1] consistent with a binary mask."""
    m = np.asarray(mask, dtype=int)
    x = np.where(m == 1, 0.75, 0.25)
    return np.clip(x + jitter * rng.standard_normal(len(m)), 0.0, 1.0)


# --------------------------------------------------------------------------- M1-M4
def compute_feature_prior(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Leakage-free minority-class relevance prior rho_j in [0.1, 0.9].

    Uses ONLY the provided inner-train X and y:
      AP_j = max(AP(y, x_j), AP(y, -x_j))
      rho_j = clip((AP_j - pi1) / (1 - pi1 + eps), 0, 1), min-max scaled to [0.1, 0.9].
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    if X_arr.ndim != 2 or len(X_arr) != len(y_arr):
        raise ValueError("X/y shape mismatch")
    pi1 = float(np.mean(y_arr == 1)) if len(y_arr) else 0.0
    denom = max(1.0 - pi1, 1e-9)
    rho = np.zeros(X_arr.shape[1], dtype=float)
    has_both = len(np.unique(y_arr)) >= 2
    for j in range(X_arr.shape[1]):
        xj = X_arr[:, j]
        if not has_both or not np.isfinite(xj).any() or np.nanstd(xj) < 1e-12:
            continue
        x_clean = np.nan_to_num(xj)
        ap_pos = average_precision_score(y_arr, x_clean)
        ap_neg = average_precision_score(y_arr, -x_clean)
        ap = max(float(ap_pos), float(ap_neg))
        rho[j] = np.clip((ap - pi1) / denom, 0.0, 1.0)
    lo, hi = float(rho.min()), float(rho.max())
    if hi - lo < 1e-12:
        return np.full(X_arr.shape[1], 0.5)
    return 0.1 + 0.8 * (rho - lo) / (hi - lo)


def feature_prior_for_fold(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: Any = None, Xte: Any = None
) -> np.ndarray:
    """Leakage-free contract: validation and test splits are intentionally ignored."""
    del Xva, Xte
    return compute_feature_prior(Xtr, ytr)


def minority_recovery_mask(
    best_mask: np.ndarray,
    rho: np.ndarray,
    rng: np.random.Generator,
    max_flip_frac: float = 0.30,
    min_features: int = MIN_FEATURES,
    non_const_mask: np.ndarray | None = None,
) -> np.ndarray:
    """M2 directed mutation: activate high-prior features, deactivate low-prior noise."""
    m = np.asarray(best_mask, dtype=int).copy()
    rho_arr = np.asarray(rho, dtype=float)
    p_on = 0.5 * rho_arr
    p_off = 0.5 * (1.0 - rho_arr)
    flip = ((m == 0) & (rng.random(len(m)) < p_on)) | (
        (m == 1) & (rng.random(len(m)) < p_off)
    )
    idx = np.where(flip)[0]
    cap = max(1, int(np.floor(max_flip_frac * len(m))))
    if len(idx) > cap:
        strength = np.where(m[idx] == 0, rho_arr[idx], 1.0 - rho_arr[idx])
        keep = idx[np.argsort(-strength)[:cap]]
        flip[:] = False
        flip[keep] = True
    m[flip] = 1 - m[flip]
    return repair_mask(
        m,
        np.abs(m - np.asarray(best_mask, dtype=int)) + rho_arr,
        min_features=min_features,
        non_const_mask=non_const_mask,
    )


def anchored_opposition(
    best_mask: np.ndarray,
    rho: np.ndarray,
    rng: np.random.Generator,
    keep_frac: float = 0.20,
    anchor_prob: float = 0.70,
    mutation: float = 0.10,
    min_features: int = MIN_FEATURES,
    non_const_mask: np.ndarray | None = None,
) -> np.ndarray:
    """M4 true bit-flip opposition anchored on top minority-relevant features."""
    g = np.asarray(best_mask, dtype=int)
    rho_arr = np.asarray(rho, dtype=float)
    opp = 1 - g
    n_anchor = max(1, int(np.floor(keep_frac * len(g))))
    anchors = np.argsort(-rho_arr)[:n_anchor]
    keep = rng.random(len(anchors)) < anchor_prob
    opp[anchors[keep]] = g[anchors[keep]]
    mut = rng.random(len(g)) < mutation
    opp[mut] = 1 - opp[mut]
    return repair_mask(opp, rho_arr, min_features=min_features, non_const_mask=non_const_mask)


def _dominates(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def _archive_obj(cand: Dict[str, Any]) -> Tuple[float, float, float] | None:
    aux = cand.get("aux") or {}
    ap = aux.get("AP", aux.get("ap", cand.get("cv_ap", np.nan)))
    rec = aux.get("sens", aux.get("recall", aux.get("Recall", cand.get("cv_recall", np.nan))))
    p = int(cand.get("p", max(int(np.asarray(cand["mask"]).size), 1)))
    n_sel = int(np.asarray(cand["mask"]).sum())
    if not (np.isfinite(ap) and np.isfinite(rec)):
        return None
    return (1.0 - float(ap), 1.0 - float(rec), n_sel / float(max(p, 1)))


def update_archive(archive: List[Dict[str, Any]], cand: Dict[str, Any], k: int = 3) -> List[Dict[str, Any]]:
    """M3 update non-dominated Pareto archive of size <= k on (1-AP, 1-Recall, n_sel/p)."""
    obj = _archive_obj(cand)
    if obj is None:
        return list(archive)
    item = dict(cand)
    item["mask"] = np.asarray(cand["mask"], dtype=int).tolist()
    item["obj"] = list(obj)
    pool = list(archive) + [item]
    uniq: Dict[bytes, Dict[str, Any]] = {}
    for it in pool:
        key = np.asarray(it["mask"], dtype=int).tobytes()
        if key not in uniq or float(it["fit"]) < float(uniq[key]["fit"]):
            uniq[key] = it
    pool = list(uniq.values())
    non = [
        it
        for it in pool
        if not any(_dominates(tuple(o["obj"]), tuple(it["obj"])) for o in pool if o is not it)
    ]
    non.sort(key=lambda t: (sum(t["obj"]), float(t["fit"])))
    return non[:k]


def archive_parent(archive: Sequence[Dict[str, Any]], rng: np.random.Generator | None) -> Dict[str, Any] | None:
    """M3 select an archive parent using binary tournament on scalar fitness."""
    if not archive:
        return None
    if len(archive) == 1 or rng is None:
        return min(archive, key=lambda t: float(t["fit"]))
    i, j = rng.choice(len(archive), size=2, replace=False)
    a, b = archive[int(i)], archive[int(j)]
    return a if float(a["fit"]) <= float(b["fit"]) else b


def plan_stagnation_slots(
    N: int, order: Sequence[int], n_regen: int, stagn: int, patience: int
) -> Dict[str, set[int]]:
    """Plan mutually disjoint elite / regen / repro / recovery slot sets."""
    ord_list = [int(i) for i in order]
    elite = set(ord_list[:2])
    regen = (set(ord_list[-n_regen:]) - elite) if stagn >= patience else set()
    available = [i for i in ord_list if i not in elite and i not in regen]
    repro = set(available[-2:]) if len(available) >= 2 else set(available)
    recovery: set[int] = set()
    if 2 <= stagn < patience:
        cand = [i for i in available if i not in repro]
        n_rec = max(1, min(len(cand), N // 2 - len(repro)))
        recovery = set(cand[-n_rec:]) if n_rec > 0 else set()
    return {"elite": elite, "regen": regen, "repro": repro, "recovery": recovery}


# --------------------------------------------------------------------------- velocity & standalone runners
def _male_velocity(
    x_i: np.ndarray,
    v_i: np.ndarray,
    pbest_x: np.ndarray,
    gbest_x: np.ndarray,
    g_t: float,
    d_t: float,
    rng: np.random.Generator,
    p: int,
    best_male: bool = False,
    vmax: float = VMAX,
) -> np.ndarray:
    rp2 = float(np.sum((x_i - pbest_x) ** 2))
    rg2 = float(np.sum((x_i - gbest_x) ** 2))
    v = (
        g_t * v_i
        + A1 * np.exp(-BETA * rp2) * (pbest_x - x_i)
        + A2 * np.exp(-BETA * rg2) * (gbest_x - x_i)
    )
    if best_male and d_t > 0:
        v = v + d_t * rng.uniform(-1.0, 1.0, p)
    return np.clip(v, -vmax, vmax)


def _female_velocity(
    x_i: np.ndarray,
    v_i: np.ndarray,
    male_x: np.ndarray,
    male_fit: float,
    female_fit: float,
    g_t: float,
    fl_t: float,
    rng: np.random.Generator,
    p: int,
    vmax: float = VMAX,
) -> np.ndarray:
    if male_fit < female_fit:
        rmf2 = float(np.sum((x_i - male_x) ** 2))
        v = g_t * v_i + A2 * np.exp(-BETA * rmf2) * (male_x - x_i)
    else:
        v = g_t * v_i + fl_t * rng.uniform(-1.0, 1.0, p)
    return np.clip(v, -vmax, vmax)


def _eval_masks(
    objective: Any,
    masks: Sequence[np.ndarray],
    counter: List[int],
    budget: int,
    cache: Dict[bytes, Tuple[float, Dict[str, Any]]],
    unique_keys: set[bytes],
    archive: List[Dict[str, Any]],
    use_archive: bool,
    p: int,
    min_features: int,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    fits, auxs = [], []
    for mask in masks:
        if counter[0] >= budget:
            break
        m = np.asarray(mask, dtype=int)
        if m.sum() < min_features:
            m = repair_mask(m, np.arange(len(m))[::-1].astype(float), min_features)
        key = m.tobytes()
        if key in cache:
            f, aux = cache[key]
        else:
            out = objective(m)
            if isinstance(out, tuple):
                f, aux = out
            else:
                f, aux = out, {}
            f = float(f)
            aux = dict(aux or {})
            cache[key] = (f, aux)
            unique_keys.add(key)
            if use_archive:
                archive[:] = update_archive(archive, {"mask": m, "fit": f, "aux": aux, "p": p}, k=3)
        counter[0] += 1
        fits.append(f)
        auxs.append(aux)
    return np.asarray(fits, dtype=float), auxs


def _inject_gbest(
    X: np.ndarray,
    V: np.ndarray,
    M: np.ndarray,
    F: np.ndarray,
    AUX: List[Dict[str, Any]],
    PBX: np.ndarray,
    PBM: np.ndarray,
    PBF: np.ndarray,
    PBA: List[Dict[str, Any]],
    gb: Dict[str, Any],
):
    if np.any((F <= gb["fit"] + 1e-12) & np.all(M == gb["mask"], axis=1)):
        return X, V, M, F, AUX, PBX, PBM, PBF, PBA
    worst = int(np.argmax(F))
    X[worst] = gb["x"]
    V[worst] = 0.0
    M[worst] = gb["mask"]
    F[worst] = gb["fit"]
    AUX[worst] = gb["aux"]
    PBX[worst] = gb["x"]
    PBM[worst] = gb["mask"]
    PBF[worst] = gb["fit"]
    PBA[worst] = gb["aux"]
    return X, V, M, F, AUX, PBX, PBM, PBF, PBA


def _run_standalone(
    objective: Any,
    p: int,
    budget: int,
    seed: int,
    counter: List[int],
    transfer: str,
    n_pop: int,
    patience: int,
    feature_prior: np.ndarray | None,
    min_features: int,
    vmax: float,
    use_recovery: bool,
    use_regeneration: bool,
    use_elitist_repro: bool,
    use_minority_prior: bool,
    use_minority_recovery: bool,
    use_pareto_archive: bool,
    use_anchored_opp: bool,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    budget = int(budget)
    n_pop = max(2, int(n_pop))
    rho = (
        np.asarray(feature_prior, dtype=float)
        if (use_minority_prior and feature_prior is not None)
        else None
    )
    cache: Dict[bytes, Tuple[float, Dict[str, Any]]] = {}
    unique_keys: set[bytes] = set()
    archive: List[Dict[str, Any]] = []
    hist: List[float] = []
    diagnostics: Dict[str, Any] = {"slot_overlap": [], "regen_masks": [], "generations": 0}

    n0 = min(n_pop, budget)
    X = rng.random((n0, p))
    V = rng.uniform(-vmax, vmax, (n0, p))
    M = np.zeros((n0, p), dtype=int)
    n_prior = n0 // 2 if rho is not None else 0
    for i in range(n0):
        prior_i = rho if i < n_prior else None
        M[i] = initial_mask(transfer, X[i], rng, prior=prior_i, min_features=min_features)
    F, AUX = _eval_masks(
        objective, M, counter, budget, cache, unique_keys, archive, use_pareto_archive, p, min_features
    )
    n0 = len(F)
    X, V, M = X[:n0], V[:n0], M[:n0]
    PBX, PBM, PBF, PBA = X.copy(), M.copy(), F.copy(), list(AUX)
    bi = int(np.argmin(F))
    gb = {"x": X[bi].copy(), "v": V[bi].copy(), "mask": M[bi].copy(), "fit": float(F[bi]), "aux": AUX[bi]}
    hist.append(gb["fit"])
    stagn, gen = 0, 0

    while counter[0] < budget:
        n = len(F)
        if n == 0:
            break
        order = np.argsort(F)
        nm = n // 2
        males, females = order[:nm], order[nm:]
        prog = min(1.0, counter[0] / max(budget, 1))
        g_t = G0 + (G1 - G0) * prog
        d_t = D0 * (DELTA**gen)
        fl_t = FL0 * (1.0 - prog) + 0.01

        CX, CV, CM, CPBX, CPBM, CPBF, CPBA = [], [], [], [], [], [], []
        for rank, i in enumerate(males):
            v = _male_velocity(X[i], V[i], PBX[i], gb["x"], g_t, d_t, rng, p, best_male=(rank == 0), vmax=vmax)
            x = np.clip(X[i] + v, 0.0, 1.0)
            m = mask_from_transfer(transfer, x, v, M[i], rng, prior=rho, min_features=min_features)
            CX.append(x); CV.append(v); CM.append(m)
            CPBX.append(PBX[i]); CPBM.append(PBM[i]); CPBF.append(PBF[i]); CPBA.append(PBA[i])
        for rank, i in enumerate(females):
            j = males[rank % max(len(males), 1)]
            v = _female_velocity(X[i], V[i], X[j], F[j], F[i], g_t, fl_t, rng, p, vmax=vmax)
            x = np.clip(X[i] + v, 0.0, 1.0)
            m = mask_from_transfer(transfer, x, v, M[i], rng, prior=rho, min_features=min_features)
            CX.append(x); CV.append(v); CM.append(m)
            CPBX.append(PBX[i]); CPBM.append(PBM[i]); CPBF.append(PBF[i]); CPBA.append(PBA[i])

        n_off = max(1, n // 2)
        for k in range(n_off):
            mi = males[k % max(len(males), 1)]
            fi = females[k % max(len(females), 1)]
            p1_x, p1_v, p1_m = X[mi], V[mi], M[mi]
            p2_x, p2_v, p2_m = X[fi], V[fi], M[fi]
            if use_pareto_archive and archive and rng.random() < 0.35:
                ap = archive_parent(archive, rng)
                if ap is not None:
                    p2_m = np.asarray(ap["mask"], dtype=int)
                    p2_x = positions_from_mask(p2_m, rng)
                    p2_v = rng.uniform(-1.0, 1.0, p)
            coin = rng.random(p) < 0.5
            cx = np.clip(np.where(coin, p1_x, p2_x), 0.0, 1.0)
            cv = 0.5 * np.where(coin, p1_v, p2_v)
            cm = np.where(coin, p1_m, p2_m)
            cm = mask_from_transfer(transfer, cx, cv, cm, rng, prior=rho, min_features=min_features)
            CX.append(cx); CV.append(cv); CM.append(cm)
            CPBX.append(cx); CPBM.append(cm); CPBF.append(np.inf); CPBA.append({})

        CX_arr, CV_arr, CM_arr = np.asarray(CX), np.asarray(CV), np.asarray(CM)
        cf, caux = _eval_masks(
            objective, CM_arr, counter, budget, cache, unique_keys, archive, use_pareto_archive, p, min_features
        )
        m = len(cf)
        if m == 0:
            break
        allX = np.vstack([X, CX_arr[:m]])
        allV = np.vstack([V, CV_arr[:m]])
        allM = np.vstack([M, CM_arr[:m]])
        allF = np.concatenate([F, cf])
        allAUX = list(AUX) + list(caux)
        allPBX = np.vstack([PBX, np.asarray(CPBX[:m])])
        allPBM = np.vstack([PBM, np.asarray(CPBM[:m])])
        allPBF = np.concatenate([PBF, np.asarray(CPBF[:m], dtype=float)])
        allPBA = list(PBA) + list(CPBA[:m])
        keep = np.argsort(allF)[:n_pop]
        X, V, M = allX[keep], allV[keep], allM[keep]
        F, AUX = allF[keep], [allAUX[i] for i in keep]
        PBX, PBM = allPBX[keep], allPBM[keep]
        PBF, PBA = allPBF[keep], [allPBA[i] for i in keep]
        for i in range(len(F)):
            if F[i] < PBF[i] - 1e-12:
                PBX[i], PBM[i] = X[i].copy(), M[i].copy()
                PBF[i], PBA[i] = F[i], AUX[i]

        bi = int(np.argmin(F))
        if F[bi] < gb["fit"] - 1e-12:
            gb = {"x": X[bi].copy(), "v": V[bi].copy(), "mask": M[bi].copy(), "fit": float(F[bi]), "aux": AUX[bi]}
            stagn = 0
        else:
            stagn += 1

        order = np.argsort(F)
        n_regen = max(2, len(F) // 3)
        slots = plan_stagnation_slots(len(F), order, n_regen, stagn, patience)
        sets = [slots["regen"], slots["repro"], slots["recovery"]]
        overlap = (sets[0] & sets[1]) | (sets[0] & sets[2]) | (sets[1] & sets[2])
        if overlap:
            diagnostics["slot_overlap"].append(sorted(overlap))
        diagnostics["last_slots"] = {k: sorted(v) for k, v in slots.items()}

        repro_slots = sorted(slots["repro"])
        if use_elitist_repro and repro_slots and counter[0] < budget:
            p1, p2 = int(order[0]), int(order[1])
            rmasks, rx, rv = [], [], []
            for k, slot in enumerate(repro_slots):
                a, b = (p1, p2) if k % 2 == 0 else (p2, p1)
                if use_pareto_archive and archive and rng.random() < 0.35:
                    ap = archive_parent(archive, rng)
                    if ap is not None:
                        b_mask = np.asarray(ap["mask"], dtype=int)
                        b_x = positions_from_mask(b_mask, rng)
                        b_v = rng.uniform(-1.0, 1.0, p)
                    else:
                        b_mask, b_x, b_v = M[b], X[b], V[b]
                else:
                    b_mask, b_x, b_v = M[b], X[b], V[b]
                coin = rng.random(p) < 0.5
                child_x = np.clip(np.where(coin, X[a], b_x) + 0.02 * rng.standard_normal(p), 0, 1)
                child_v = 0.5 * np.where(coin, V[a], b_v)
                child_m = np.where(coin, M[a], b_mask)
                child_m = mask_from_transfer(transfer, child_x, child_v, child_m, rng, prior=rho, min_features=min_features)
                rmasks.append(child_m); rx.append(child_x); rv.append(child_v)
            cf, caux = _eval_masks(
                objective, rmasks, counter, budget, cache, unique_keys, archive, use_pareto_archive, p, min_features
            )
            for j, f in enumerate(cf):
                slot = repro_slots[j]
                if f < F[slot] - 1e-12:
                    X[slot], V[slot], M[slot] = rx[j], rv[j], rmasks[j]
                    F[slot], AUX[slot] = float(f), caux[j]
                    PBX[slot], PBM[slot] = rx[j].copy(), rmasks[j].copy()
                    PBF[slot], PBA[slot] = float(f), caux[j]

        rec_slots = sorted(slots["recovery"])
        if use_recovery and rec_slots and counter[0] < budget:
            rmasks, rx, rv = [], [], []
            for slot in rec_slots:
                if use_minority_recovery and rho is not None:
                    cmask = minority_recovery_mask(gb["mask"], rho, rng, min_features=min_features)
                    cx = positions_from_mask(cmask, rng)
                    cv = 0.1 * rng.standard_normal(p)
                else:
                    cx = np.clip(gb["x"] + 0.10 * rng.standard_normal(p), 0, 1)
                    cv = 0.10 * rng.standard_normal(p)
                    cmask = mask_from_transfer(transfer, cx, cv, gb["mask"], rng, prior=rho, min_features=min_features)
                rmasks.append(cmask); rx.append(cx); rv.append(cv)
            cf, caux = _eval_masks(
                objective, rmasks, counter, budget, cache, unique_keys, archive, use_pareto_archive, p, min_features
            )
            for j, f in enumerate(cf):
                slot = rec_slots[j]
                if f < F[slot] - 1e-12:
                    X[slot], V[slot], M[slot] = rx[j], rv[j], rmasks[j]
                    F[slot], AUX[slot] = float(f), caux[j]
                    PBX[slot], PBM[slot] = rx[j].copy(), rmasks[j].copy()
                    PBF[slot], PBA[slot] = float(f), caux[j]

        regen_slots = sorted(slots["regen"])
        if use_regeneration and regen_slots and counter[0] < budget:
            rmasks, rx, rv = [], [], []
            for r, slot in enumerate(regen_slots):
                if r % 2 == 0:
                    if use_anchored_opp and rho is not None:
                        cmask = anchored_opposition(gb["mask"], rho, rng, min_features=min_features)
                    else:
                        cmask = 1 - gb["mask"]
                        mut = rng.random(p) < 0.10
                        cmask = cmask ^ mut.astype(int)
                        cmask = repair_mask(cmask, np.abs(cmask - gb["mask"]), min_features)
                    diagnostics["regen_masks"].append(cmask.copy())
                    cx = positions_from_mask(cmask, rng)
                    cv = 0.1 * rng.standard_normal(p)
                else:
                    cmask = (rng.random(p) < 0.5).astype(int)
                    cmask = repair_mask(cmask, rng.random(p), min_features)
                    diagnostics["regen_masks"].append(cmask.copy())
                    cx = rng.random(p)
                    cv = rng.uniform(-vmax, vmax, p)
                rmasks.append(cmask); rx.append(cx); rv.append(cv)
            cf, caux = _eval_masks(
                objective, rmasks, counter, budget, cache, unique_keys, archive, use_pareto_archive, p, min_features
            )
            for j, f in enumerate(cf):
                slot = regen_slots[j]
                if f < F[slot] - 1e-12:
                    X[slot], V[slot], M[slot] = rx[j], rv[j], rmasks[j]
                    F[slot], AUX[slot] = float(f), caux[j]
                    PBX[slot], PBM[slot] = rx[j].copy(), rmasks[j].copy()
                    PBF[slot], PBA[slot] = float(f), caux[j]
            stagn = 0

        X, V, M, F, AUX, PBX, PBM, PBF, PBA = _inject_gbest(
            X, V, M, F, AUX, PBX, PBM, PBF, PBA, gb
        )
        bi = int(np.argmin(F))
        if F[bi] < gb["fit"] - 1e-12:
            gb = {"x": X[bi].copy(), "v": V[bi].copy(), "mask": M[bi].copy(), "fit": float(F[bi]), "aux": AUX[bi]}
            stagn = 0
        hist.append(gb["fit"])
        diagnostics["generations"] += 1
        gen += 1

    diagnostics["n_unique"] = len(unique_keys)
    diagnostics["archive_size"] = len(archive)
    return {
        "mask": gb["mask"].copy(),
        "fit": float(gb["fit"]),
        "pos": gb["x"].copy(),
        "history": hist,
        "n_evals": int(counter[0]),
        "n_unique": len(unique_keys),
        "aux": gb["aux"],
        "archive": archive,
        "diagnostics": diagnostics,
    }


def run_bmao_fixed(
    objective: Any,
    p: int,
    budget: int,
    seed: int,
    counter: List[int],
    transfer: str = "vshape_tanh_flip",
    n_pop: int = 10,
    patience: int = 4,
    feature_prior: np.ndarray | None = None,
    min_features: int = MIN_FEATURES,
    vmax: float = VMAX,
) -> Dict[str, Any]:
    """BMAO-Fixed: canonical MA + bit-flip + disjoint stagnation + hard elitism."""
    return _run_standalone(
        objective, p, budget, seed, counter, transfer, n_pop, patience,
        feature_prior, min_features, vmax,
        use_recovery=True, use_regeneration=True, use_elitist_repro=True,
        use_minority_prior=False, use_minority_recovery=False,
        use_pareto_archive=False, use_anchored_opp=False,
    )


def run_ma_canonical(
    objective: Any,
    p: int,
    budget: int,
    seed: int,
    counter: List[int],
    transfer: str = "vshape_tanh_flip",
    n_pop: int = 10,
    min_features: int = MIN_FEATURES,
    vmax: float = VMAX,
) -> Dict[str, Any]:
    """Canonical MA without BMAO stagnation modules (ablation baseline)."""
    return _run_standalone(
        objective, p, budget, seed, counter, transfer, n_pop, 4,
        None, min_features, vmax,
        use_recovery=False, use_regeneration=False, use_elitist_repro=False,
        use_minority_prior=False, use_minority_recovery=False,
        use_pareto_archive=False, use_anchored_opp=False,
    )


def run_bmao_v3(
    objective: Any,
    p: int,
    budget: int,
    seed: int,
    counter: List[int],
    transfer: str = "vshape_tanh_flip",
    n_pop: int = 10,
    patience: int = 4,
    feature_prior: np.ndarray | None = None,
    use_minority_prior: bool = True,
    use_minority_recovery: bool = True,
    use_pareto_archive: bool = True,
    use_anchored_opp: bool = True,
    min_features: int = MIN_FEATURES,
    vmax: float = VMAX,
) -> Dict[str, Any]:
    """BMAO v3: BMAO-Fixed + M1 minority_prior + M2 minority_recovery + M3 pareto_archive + M4 anchored_opposition."""
    return _run_standalone(
        objective, p, budget, seed, counter, transfer, n_pop, patience,
        feature_prior, min_features, vmax,
        use_recovery=True, use_regeneration=True, use_elitist_repro=True,
        use_minority_prior=use_minority_prior,
        use_minority_recovery=use_minority_recovery,
        use_pareto_archive=use_pareto_archive,
        use_anchored_opp=use_anchored_opp,
    )
