"""Patience-Guided Multi-Group Social Group Optimization (PMG-SGO) with BMAO/BMAO-V3 FS and SGO HPO."""

from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from .bmao_v3_core import (
    D0,
    DELTA,
    FL0,
    G0,
    G1,
    MIN_FEATURES,
    VMAX,
    _female_velocity,
    _male_velocity,
    anchored_opposition,
    archive_parent,
    compute_feature_prior,
    initial_mask,
    mask_from_transfer,
    minority_recovery_mask,
    plan_stagnation_slots,
    positions_from_mask,
    update_archive,
)
from .imbalance_methods import GROUP_NAMES, GROUP_SPECS
from .models_and_eval import DEFAULT_HPS, HP_SPACES, decode_hp, encode_default_hp, evaluate_candidate_cv


def _binarize_tanh(
    x_fs: np.ndarray, rng: np.random.Generator, non_const_mask: np.ndarray | None = None
) -> np.ndarray:
    """Apply V-shaped/tanh transfer function matching V2.1 best transfer."""
    probs = np.abs(np.tanh(np.clip(x_fs, -4.0, 4.0)))
    mask = rng.random(len(x_fs)) < probs
    if non_const_mask is not None and np.any(non_const_mask):
        if not np.any(mask & non_const_mask):
            valid_idx = np.where(non_const_mask)[0]
            best_valid = valid_idx[int(np.argmax(probs[valid_idx]))]
            mask[best_valid] = True
    elif not np.any(mask):
        mask[int(np.argmax(probs))] = True
    return mask.astype(bool)


def _eval_single_candidate(
    data: Dict[str, Any],
    clf_name: str,
    mask: np.ndarray,
    group_id: int,
    method_slot: int,
    u_imb: np.ndarray,
    hp: Dict[str, Any],
    seed: int,
    fitness_weights: Tuple[float, float, float] = (0.55, 0.40, 0.05),
) -> Tuple[float, float, float, Dict[str, Any]]:
    """Top-level picklable evaluation wrapper for joblib loky workers."""
    return evaluate_candidate_cv(
        data=data,
        mask=mask,
        clf_name=clf_name,
        hp=hp,
        group_id=group_id,
        method_slot=method_slot,
        u_imb=u_imb,
        seed=seed,
        fitness_weights=fitness_weights,
    )


def _bmao_update_continuous(
    x_cur: np.ndarray,
    x_gbest: np.ndarray,
    x_global: np.ndarray,
    t: int,
    t_max: int,
    rng: np.random.Generator,
    phase: str,
    x_peer: np.ndarray | None = None,
    peer_better: bool = False,
) -> np.ndarray:
    """Continuous-space BMAO (Modified Aquila Optimizer) update for FS before tanh binarization."""
    dim = len(x_cur)
    # Time-decaying exploration-to-exploitation factor
    alpha = 0.1
    g1 = 2.0 * rng.random() - 1.0
    g2 = 2.0 * (1.0 - float(t) / max(1, t_max))
    if phase == "improving":
        if t <= max(1, int(0.66 * t_max)):
            # Expanded exploration / narrowed exploitation toward best
            qf = float(t) ** ((2.0 * rng.random() - 1.0) / max(1.0, (1.0 - t_max) ** 2))
            levy_step = rng.standard_normal(dim) * (0.25 * max(0.2, 1.0 - t / max(1, t_max)))
            x_mean = 0.5 * (x_gbest + x_global)
            if rng.random() < 0.5:
                x_new = x_gbest * (1.0 - t / max(1, t_max)) + (x_mean - x_cur) * rng.random()
            else:
                x_new = qf * x_gbest - (g2 * x_cur * rng.random()) + levy_step * alpha
        else:
            r1 = rng.random(dim)
            x_new = (x_gbest - x_cur) * alpha - rng.random() + r1 * g1 * 0.25
    else:
        # Acquiring / peer-interaction phase
        assert x_peer is not None
        r = rng.random(dim)
        if peer_better:
            x_new = x_cur + r * (x_peer - x_cur) + 0.1 * g2 * (x_gbest - x_cur)
        else:
            x_new = x_cur + r * (x_cur - x_peer) + 0.1 * g2 * (x_gbest - x_cur)
    return np.clip(x_new, -4.0, 4.0)


def _sgo_improving_update(
    x_cur: np.ndarray, x_gbest: np.ndarray, rng: np.random.Generator, c: float = 0.2
) -> np.ndarray:
    """Original SGO Phase 1 (Improving): Xnew = c * X + rand * (gbest - X)."""
    r = rng.random(len(x_cur))
    return np.clip(c * x_cur + r * (x_gbest - x_cur), 0.0, 1.0)


def _sgo_acquiring_update(
    x_cur: np.ndarray,
    x_peer: np.ndarray,
    x_gbest: np.ndarray,
    peer_better: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Original SGO Phase 2 (Acquiring) toward peer & group best."""
    r1 = rng.random(len(x_cur))
    r2 = rng.random(len(x_cur))
    if peer_better:
        x_new = x_cur + r1 * (x_peer - x_cur) + r2 * (x_gbest - x_cur)
    else:
        x_new = x_cur + r1 * (x_cur - x_peer) + r2 * (x_gbest - x_cur)
    return np.clip(x_new, 0.0, 1.0)


def _latin_hypercube_block(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Generate LHS samples in [0, 1]^(n x dim) for fair initial parameter coverage."""
    out = np.zeros((n, dim), dtype=float)
    for d in range(dim):
        perm = rng.permutation(n)
        out[:, d] = (perm + rng.random(n)) / float(n)
    return np.clip(out, 0.0, 1.0)


def _make_candidate_dict(
    group_id: int,
    method_slot: int,
    x_fs: np.ndarray,
    mask: np.ndarray,
    x_imb: np.ndarray,
    x_hp: np.ndarray,
    hp_dict: Dict[str, Any],
    fit: float,
    cv_ap: float,
    cv_ba: float,
    meta: Dict[str, Any],
    v_fs: np.ndarray | None = None,
    pbest_x_fs: np.ndarray | None = None,
    pbest_mask: np.ndarray | None = None,
    pbest_fit: float | None = None,
) -> Dict[str, Any]:
    cand: Dict[str, Any] = {
        "group_id": int(group_id),
        "method_slot": int(method_slot),
        "x_fs": x_fs.tolist(),
        "mask": mask.astype(int).tolist(),
        "x_imb": x_imb.tolist(),
        "x_hp": x_hp.tolist(),
        "hp": hp_dict,
        "fit": float(fit),
        "cv_ap": float(cv_ap),
        "cv_ba": float(cv_ba),
        "meta": meta,
    }
    if v_fs is not None:
        cand["v_fs"] = np.asarray(v_fs, dtype=float).tolist()
    if pbest_x_fs is not None:
        cand["pbest_x_fs"] = np.asarray(pbest_x_fs, dtype=float).tolist()
    if pbest_mask is not None:
        cand["pbest_mask"] = np.asarray(pbest_mask, dtype=int).tolist()
    if pbest_fit is not None:
        cand["pbest_fit"] = float(pbest_fit)
    return cand


def _compute_leakage_free_prior(
    data: Dict[str, Any], seed: int, non_const_mask: np.ndarray
) -> np.ndarray:
    """Compute M1 minority feature prior strictly on inner 3-fold training splits."""
    X_tr = data["trx"]
    y_tr = data["tryy"]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    priors = [compute_feature_prior(X_tr[tr], y_tr[tr]) for tr, _ in skf.split(X_tr, y_tr)]
    rho = np.mean(priors, axis=0)
    if np.any(non_const_mask):
        rho = np.where(non_const_mask, rho, 0.0)
    return rho


def _update_fs_archive(
    archive: List[Dict[str, Any]],
    mask: np.ndarray,
    fit: float,
    cv_ap: float,
    cv_ba: float,
    meta: Dict[str, Any],
    p_feats: int,
) -> List[Dict[str, Any]]:
    cv_rec = float(meta.get("cv_recall", cv_ba))
    return update_archive(
        archive,
        {
            "mask": np.asarray(mask, dtype=int),
            "fit": float(fit),
            "aux": {"AP": float(cv_ap), "recall": cv_rec},
            "p": int(p_feats),
        },
        k=3,
    )


def _atomic_save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def run_pmg_sgo(
    data: Dict[str, Any],
    clf_name: str,
    mode: str = "joint3",
    n_groups: int = 4,
    n_per_group: int = 5,
    t_iter: int = 10,
    patience_limit: int = 3,
    improve_eps: float = 0.005,
    snapshot_eval: int = 160,
    seed: int = 42,
    workers: int = 8,
    checkpoint_path: str | Path | None = None,
    fitness_weights: Tuple[float, float, float] = (0.55, 0.40, 0.05),
    max_evals: int | None = None,
    fs_optimizer: str = "bmao",
) -> Dict[str, Any]:
    """Run Patience-Guided Multi-Group Social Group Optimization (PMG-SGO).

    Modes:
      - 'imb_only': Imbalance (PMG-SGO) only; all features active, HP fixed to default
      - 'imb_fs'  : FS (BMAO/BMAO-V3) + Imbalance (PMG-SGO), HP fixed to teammate default
      - 'imb_hpo' : Imbalance (PMG-SGO) + HPO (SGO), all features active
      - 'joint3'  : FS (BMAO/BMAO-V3) -> Imbalance (PMG-SGO) -> HPO (SGO) in single fitness

    fs_optimizer:
      - 'bmao'    : Baseline continuous BMAO + tanh binarization
      - 'bmao_v3' : Improved BMAO V3 (Canonical Mayfly + vshape_tanh_flip + M1-M4 + disjoint slots)
    """
    if mode not in {"imb_only", "imb_fs", "imb_hpo", "joint3"}:
        raise ValueError(f"Unsupported mode: {mode}")
    if fs_optimizer not in {"bmao", "bmao_v3"}:
        raise ValueError(f"Unsupported fs_optimizer: {fs_optimizer}")

    use_fs = mode in {"imb_fs", "joint3"}
    use_hpo = mode in {"imb_hpo", "joint3"}
    use_bmao_v3 = use_fs and (fs_optimizer == "bmao_v3")

    p_feats = len(data["features"])
    non_const_mask = np.ptp(data["trx"], axis=0) > 1e-12
    min_feat = min(MIN_FEATURES, max(1, int(np.sum(non_const_mask)) if np.any(non_const_mask) else p_feats))
    rho = _compute_leakage_free_prior(data, seed, non_const_mask) if use_bmao_v3 else None
    d_hp = len(HP_SPACES[clf_name])
    default_x_hp = encode_default_hp(clf_name)
    default_hp_dict = dict(DEFAULT_HPS[clf_name])
    all_ones_fs = np.full(p_feats, 4.0, dtype=float)
    all_ones_mask = np.ones(p_feats, dtype=bool)

    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    t_wall_start = time.perf_counter()
    eff_t_iter = t_iter
    if max_evals is not None:
        eff_t_iter = min(
            t_iter,
            max(2, (int(max_evals) - n_groups * n_per_group) // max(1, 2 * n_groups * n_per_group)),
        )
    est_budget = (
        int(max_evals)
        if max_evals is not None
        else (n_groups * n_per_group * (1 + 2 * eff_t_iter))
    )

    # Helper to batch-evaluate candidates via persistent joblib pool or sequential fallback
    def _eval_batch(
        parallel_ctx: Any, items: List[Dict[str, Any]], cur_evals: int
    ) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float, float, Dict[str, Any]]]]:
        if max_evals is not None:
            rem = int(max_evals) - int(cur_evals)
            if rem <= 0:
                return [], []
            if len(items) > rem:
                items = items[:rem]
        if parallel_ctx is not None and workers > 1 and len(items) > 1:
            res = parallel_ctx(
                delayed(_eval_single_candidate)(
                    data,
                    clf_name,
                    it["mask"],
                    it["group_id"],
                    it["method_slot"],
                    it["x_imb"],
                    it["hp"],
                    seed,
                    fitness_weights,
                )
                for it in items
            )
            return items, res
        res = [
            _eval_single_candidate(
                data,
                clf_name,
                it["mask"],
                it["group_id"],
                it["method_slot"],
                it["x_imb"],
                it["hp"],
                seed,
                fitness_weights,
            )
            for it in items
        ]
        return items, res

    # Resume from intra-cell checkpoint if present
    resumed = False
    if ckpt_file is not None and ckpt_file.exists():
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                st = json.load(f)
            rng = np.random.default_rng()
            rng.bit_generator.state = st["rng_state"]
            start_iter = int(st["last_iter"]) + 1
            groups = st["groups"]
            active_slot = {int(k): int(v) for k, v in st["active_slot"].items()}
            switched = {int(k): bool(v) for k, v in st["switched"].items()}
            patience = {int(k): int(v) for k, v in st["patience"].items()}
            archive_primary = {int(k): v for k, v in st["archive_primary"].items()}
            prev_best = {int(k): float(v) for k, v in st["prev_best"].items()}
            n_evals = int(st["n_evals"])
            best_at_160 = st["best_at_160"]
            convergence_trace = list(st["convergence_trace"])
            switch_log = list(st["switch_log"])
            elapsed_prior = float(st["elapsed_prior"])
            fs_archive = {int(k): list(v) for k, v in st.get("fs_archive", {}).items()}
            for _g in range(n_groups):
                fs_archive.setdefault(_g, [])
            fs_stagn = {int(k): int(v) for k, v in st.get("fs_stagn", {}).items()}
            for _g in range(n_groups):
                fs_stagn.setdefault(_g, 0)
            fs_gbest_fit = {int(k): float(v) for k, v in st.get("fs_gbest_fit", {}).items()}
            for _g in range(n_groups):
                fs_gbest_fit.setdefault(_g, math.inf)
            resumed = True
            print(f"    [ckpt-resume] Resuming {data['name']}/{clf_name}/{mode}/{fs_optimizer} from iter {start_iter}/{t_iter} (n_evals={n_evals})")
        except Exception:
            resumed = False

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        if not resumed:
            rng = np.random.default_rng(seed)
            start_iter = 1
            active_slot = {g: 0 for g in range(n_groups)}
            switched = {g: False for g in range(n_groups)}
            patience = {g: 0 for g in range(n_groups)}
            archive_primary: Dict[int, Optional[Dict[str, Any]]] = {g: None for g in range(n_groups)}
            fs_archive: Dict[int, List[Dict[str, Any]]] = {g: [] for g in range(n_groups)}
            fs_stagn: Dict[int, int] = {g: 0 for g in range(n_groups)}
            fs_gbest_fit: Dict[int, float] = {g: math.inf for g in range(n_groups)}
            n_evals = 0
            best_at_160 = None
            convergence_trace: List[float] = []
            switch_log: List[Dict[str, Any]] = []
            elapsed_prior = 0.0

            # Initialize 4 groups x n_per_group individuals
            init_items: List[Dict[str, Any]] = []
            for g in range(n_groups):
                imb_lhs = _latin_hypercube_block(n_per_group, 4, rng)
                hp_lhs = _latin_hypercube_block(n_per_group, d_hp, rng) if use_hpo else None
                n_prior = n_per_group // 2
                for i in range(n_per_group):
                    if use_bmao_v3:
                        prior_i = rho if i < n_prior else None
                        x_raw = rng.random(p_feats)
                        mask = initial_mask(
                            "vshape_tanh_flip",
                            x_raw,
                            rng,
                            prior=prior_i,
                            min_features=min_feat,
                            non_const_mask=non_const_mask,
                        )
                        x_fs = positions_from_mask(mask, rng)
                        v_fs = rng.uniform(-VMAX, VMAX, size=p_feats)
                    elif use_fs:
                        x_fs = rng.uniform(-1.5, 1.5, size=p_feats)
                        mask = _binarize_tanh(x_fs, rng, non_const_mask)
                        v_fs = None
                    else:
                        x_fs = all_ones_fs.copy()
                        mask = all_ones_mask.copy()
                        v_fs = None
                    x_imb = imb_lhs[i]
                    x_hp = hp_lhs[i] if use_hpo else default_x_hp.copy()
                    hp_dict = decode_hp(clf_name, x_hp) if use_hpo else dict(default_hp_dict)
                    init_items.append(
                        {
                            "group_id": g,
                            "method_slot": 0,
                            "x_fs": x_fs,
                            "v_fs": v_fs,
                            "mask": mask,
                            "x_imb": x_imb,
                            "x_hp": x_hp,
                            "hp": hp_dict,
                        }
                    )

            init_items, init_res = _eval_batch(parallel_ctx, init_items, n_evals)
            groups: Dict[int, List[Dict[str, Any]]] = {g: [] for g in range(n_groups)}
            global_best_fit = math.inf
            global_best_cand = None
            for item, (fit, cv_ap, cv_ba, meta) in zip(init_items, init_res):
                cand = _make_candidate_dict(
                    item["group_id"],
                    item["method_slot"],
                    item["x_fs"],
                    item["mask"],
                    item["x_imb"],
                    item["x_hp"],
                    item["hp"],
                    fit,
                    cv_ap,
                    cv_ba,
                    meta,
                    v_fs=item["v_fs"] if use_bmao_v3 else None,
                    pbest_x_fs=item["x_fs"] if use_bmao_v3 else None,
                    pbest_mask=item["mask"] if use_bmao_v3 else None,
                    pbest_fit=fit if use_bmao_v3 else None,
                )
                groups[item["group_id"]].append(cand)
                if use_bmao_v3:
                    fs_archive[item["group_id"]] = _update_fs_archive(
                        fs_archive[item["group_id"]],
                        item["mask"],
                        fit,
                        cv_ap,
                        cv_ba,
                        meta,
                        p_feats,
                    )
                n_evals += 1
                if fit < global_best_fit:
                    global_best_fit = fit
                    global_best_cand = copy.deepcopy(cand)
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(global_best_cand)

            prev_best = {g: min(c["fit"] for c in groups[g]) for g in range(n_groups)}
            fs_gbest_fit = dict(prev_best)
            convergence_trace.append(float(global_best_fit))

            if ckpt_file is not None:
                _atomic_save_json(
                    ckpt_file,
                    {
                        "last_iter": 0,
                        "groups": groups,
                        "active_slot": active_slot,
                        "switched": switched,
                        "patience": patience,
                        "archive_primary": archive_primary,
                        "prev_best": prev_best,
                        "fs_archive": fs_archive,
                        "fs_stagn": fs_stagn,
                        "fs_gbest_fit": fs_gbest_fit,
                        "n_evals": n_evals,
                        "best_at_160": best_at_160,
                        "convergence_trace": convergence_trace,
                        "switch_log": switch_log,
                        "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall_start),
                        "rng_state": rng.bit_generator.state,
                    },
                )
        else:
            groups = {int(k): v for k, v in groups.items()}

        def _get_global_best_cand() -> Dict[str, Any]:
            all_c = [c for g in range(n_groups) for c in groups[g]]
            for g in range(n_groups):
                if archive_primary[g] is not None:
                    all_c.append(archive_primary[g])  # type: ignore[arg-type]
            return min(all_c, key=lambda c: c["fit"])

        # Main PMG-SGO Iterations (1 .. t_iter)
        for t in range(start_iter, t_iter + 1):
            if max_evals is not None and n_evals >= int(max_evals):
                break
            gbest_cands = {g: min(groups[g], key=lambda c: c["fit"]) for g in range(n_groups)}
            glob_cand = _get_global_best_cand()
            x_glob_fs = np.asarray(glob_cand["x_fs"], dtype=float)

            # ---- Phase 1: Improving Phase (SGO c=0.2 + BMAO/BMAO-V3 FS) ----
            p1_items: List[Dict[str, Any]] = []
            prog = min(1.0, n_evals / max(est_budget, 1))
            g_t = G0 + (G1 - G0) * prog
            d_t = D0 * (DELTA ** max(0, t - 1))
            fl_t = FL0 * (1.0 - prog) + 0.01
            for g in range(n_groups):
                gb = gbest_cands[g]
                x_gb_fs = np.asarray(gb["x_fs"], dtype=float)
                x_gb_imb = np.asarray(gb["x_imb"], dtype=float)
                x_gb_hp = np.asarray(gb["x_hp"], dtype=float)
                if use_bmao_v3:
                    order_g = np.argsort([c["fit"] for c in groups[g]])
                    nm_g = max(1, n_per_group // 2)
                    males_g = order_g[:nm_g]
                    male_rank = {int(idx): rk for rk, idx in enumerate(males_g)}
                    female_rank = {int(idx): rk for rk, idx in enumerate(order_g[nm_g:])}
                else:
                    males_g = np.array([], dtype=int)
                    male_rank, female_rank = {}, {}
                for i in range(n_per_group):
                    cur = groups[g][i]
                    x_imb = _sgo_improving_update(np.asarray(cur["x_imb"], dtype=float), x_gb_imb, rng, c=0.2)
                    if use_hpo:
                        x_hp = _sgo_improving_update(np.asarray(cur["x_hp"], dtype=float), x_gb_hp, rng, c=0.2)
                        hp_dict = decode_hp(clf_name, x_hp)
                    else:
                        x_hp = default_x_hp.copy()
                        hp_dict = dict(default_hp_dict)
                    if use_bmao_v3:
                        cur_x = np.asarray(cur["x_fs"], dtype=float)
                        cur_v = np.asarray(cur.get("v_fs", np.zeros(p_feats)), dtype=float)
                        cur_m = np.asarray(cur["mask"], dtype=int)
                        pb_x = np.asarray(cur.get("pbest_x_fs", cur_x), dtype=float)
                        if i in male_rank:
                            v_fs = _male_velocity(
                                cur_x, cur_v, pb_x, x_gb_fs, g_t, d_t, rng, p_feats,
                                best_male=(male_rank[i] == 0), vmax=VMAX,
                            )
                        else:
                            rk = female_rank.get(i, 0)
                            m_idx = int(males_g[rk % len(males_g)])
                            m_cand = groups[g][m_idx]
                            v_fs = _female_velocity(
                                cur_x, cur_v, np.asarray(m_cand["x_fs"], dtype=float),
                                float(m_cand["fit"]), float(cur["fit"]), g_t, fl_t, rng, p_feats, vmax=VMAX,
                            )
                        x_fs = np.clip(cur_x + v_fs, 0.0, 1.0)
                        mask = mask_from_transfer(
                            "vshape_tanh_flip", x_fs, v_fs, cur_m, rng,
                            prior=rho, min_features=min_feat, non_const_mask=non_const_mask,
                        )
                    elif use_fs:
                        x_fs = _bmao_update_continuous(
                            np.asarray(cur["x_fs"], dtype=float), x_gb_fs, x_glob_fs, t, t_iter, rng, "improving"
                        )
                        mask = _binarize_tanh(x_fs, rng, non_const_mask)
                        v_fs = None
                    else:
                        x_fs = all_ones_fs.copy()
                        mask = all_ones_mask.copy()
                        v_fs = None
                    p1_items.append(
                        {
                            "g": g,
                            "i": i,
                            "group_id": g,
                            "method_slot": active_slot[g],
                            "x_fs": x_fs,
                            "v_fs": v_fs,
                            "mask": mask,
                            "x_imb": x_imb,
                            "x_hp": x_hp,
                            "hp": hp_dict,
                        }
                    )

            p1_items, p1_res = _eval_batch(parallel_ctx, p1_items, n_evals)
            for item, (fit, cv_ap, cv_ba, meta) in zip(p1_items, p1_res):
                g, i = item["g"], item["i"]
                n_evals += 1
                if use_bmao_v3:
                    fs_archive[g] = _update_fs_archive(
                        fs_archive[g], item["mask"], fit, cv_ap, cv_ba, meta, p_feats
                    )
                if fit < groups[g][i]["fit"]:
                    groups[g][i] = _make_candidate_dict(
                        g,
                        active_slot[g],
                        item["x_fs"],
                        item["mask"],
                        item["x_imb"],
                        item["x_hp"],
                        item["hp"],
                        fit,
                        cv_ap,
                        cv_ba,
                        meta,
                        v_fs=item["v_fs"] if use_bmao_v3 else None,
                        pbest_x_fs=item["x_fs"] if use_bmao_v3 else None,
                        pbest_mask=item["mask"] if use_bmao_v3 else None,
                        pbest_fit=fit if use_bmao_v3 else None,
                    )
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(_get_global_best_cand())

            # ---- Phase 2: Acquiring Phase (SGO peer + BMAO/BMAO-V3 FS) ----
            gbest_cands = {g: min(groups[g], key=lambda c: c["fit"]) for g in range(n_groups)}
            glob_cand = _get_global_best_cand()
            x_glob_fs = np.asarray(glob_cand["x_fs"], dtype=float)
            p2_items: List[Dict[str, Any]] = []
            fs_patience = min(patience_limit + 1, 4)
            regen_groups: set[int] = set()
            for g in range(n_groups):
                gb = gbest_cands[g]
                x_gb_fs = np.asarray(gb["x_fs"], dtype=float)
                m_gb_fs = np.asarray(gb["mask"], dtype=int)
                x_gb_imb = np.asarray(gb["x_imb"], dtype=float)
                x_gb_hp = np.asarray(gb["x_hp"], dtype=float)
                if use_bmao_v3:
                    order_g = np.argsort([c["fit"] for c in groups[g]])
                    slots_g = plan_stagnation_slots(
                        n_per_group, order_g, max(1, n_per_group // 3), fs_stagn[g], fs_patience
                    )
                    regen_list = sorted(slots_g["regen"])
                    if regen_list:
                        regen_groups.add(g)
                else:
                    order_g = np.array([], dtype=int)
                    slots_g = {"elite": set(), "regen": set(), "repro": set(), "recovery": set()}
                    regen_list = []

                for i in range(n_per_group):
                    cur = groups[g][i]
                    peers = [k for k in range(n_per_group) if k != i]
                    j = int(rng.choice(peers)) if peers else i
                    peer = groups[g][j]
                    peer_better = peer["fit"] < cur["fit"]

                    x_imb = _sgo_acquiring_update(
                        np.asarray(cur["x_imb"], dtype=float),
                        np.asarray(peer["x_imb"], dtype=float),
                        x_gb_imb,
                        peer_better,
                        rng,
                    )
                    if use_hpo:
                        x_hp = _sgo_acquiring_update(
                            np.asarray(cur["x_hp"], dtype=float),
                            np.asarray(peer["x_hp"], dtype=float),
                            x_gb_hp,
                            peer_better,
                            rng,
                        )
                        hp_dict = decode_hp(clf_name, x_hp)
                    else:
                        x_hp = default_x_hp.copy()
                        hp_dict = dict(default_hp_dict)
                    if use_bmao_v3:
                        assert rho is not None
                        if i in slots_g["regen"]:
                            r_idx = regen_list.index(i)
                            if r_idx % 2 == 0:
                                mask = anchored_opposition(
                                    m_gb_fs, rho, rng, min_features=min_feat, non_const_mask=non_const_mask
                                )
                                x_fs = positions_from_mask(mask, rng)
                                v_fs = 0.1 * rng.standard_normal(p_feats)
                            else:
                                mask = initial_mask(
                                    "vshape_tanh_flip", rng.random(p_feats), rng,
                                    prior=rho, min_features=min_feat, non_const_mask=non_const_mask,
                                )
                                x_fs = positions_from_mask(mask, rng)
                                v_fs = rng.uniform(-VMAX, VMAX, size=p_feats)
                        elif i in slots_g["recovery"]:
                            mask = minority_recovery_mask(
                                m_gb_fs, rho, rng, min_features=min_feat, non_const_mask=non_const_mask
                            )
                            x_fs = positions_from_mask(mask, rng)
                            v_fs = 0.1 * rng.standard_normal(p_feats)
                        else:
                            if i in slots_g["repro"] and len(order_g) >= 2:
                                repro_list = sorted(slots_g["repro"])
                                rk = repro_list.index(i)
                                p1_idx = int(order_g[0]) if rk % 2 == 0 else int(order_g[1])
                                p2_idx = int(order_g[1]) if rk % 2 == 0 else int(order_g[0])
                                p1_c, p2_c = groups[g][p1_idx], groups[g][p2_idx]
                                p1_x = np.asarray(p1_c["x_fs"], dtype=float)
                                p1_v = np.asarray(p1_c.get("v_fs", np.zeros(p_feats)), dtype=float)
                                p1_m = np.asarray(p1_c["mask"], dtype=int)
                                noise_std = 0.02
                            else:
                                p1_c, p2_c = cur, peer
                                p1_x = np.asarray(p1_c["x_fs"], dtype=float)
                                p1_v = np.asarray(p1_c.get("v_fs", np.zeros(p_feats)), dtype=float)
                                p1_m = np.asarray(p1_c["mask"], dtype=int)
                                noise_std = 0.0

                            p2_x = np.asarray(p2_c["x_fs"], dtype=float)
                            p2_v = np.asarray(p2_c.get("v_fs", np.zeros(p_feats)), dtype=float)
                            p2_m = np.asarray(p2_c["mask"], dtype=int)
                            if fs_archive[g] and rng.random() < 0.35:
                                ap = archive_parent(fs_archive[g], rng)
                                if ap is not None:
                                    p2_m = np.asarray(ap["mask"], dtype=int)
                                    p2_x = positions_from_mask(p2_m, rng)
                                    p2_v = rng.uniform(-1.0, 1.0, size=p_feats)

                            coin = rng.random(p_feats) < 0.5
                            x_fs = np.where(coin, p1_x, p2_x)
                            if noise_std > 0:
                                x_fs = x_fs + noise_std * rng.standard_normal(p_feats)
                            x_fs = np.clip(x_fs, 0.0, 1.0)
                            v_fs = 0.5 * np.where(coin, p1_v, p2_v)
                            base_m = np.where(coin, p1_m, p2_m)
                            mask = mask_from_transfer(
                                "vshape_tanh_flip", x_fs, v_fs, base_m, rng,
                                prior=rho, min_features=min_feat, non_const_mask=non_const_mask,
                            )
                    elif use_fs:
                        x_fs = _bmao_update_continuous(
                            np.asarray(cur["x_fs"], dtype=float),
                            x_gb_fs,
                            x_glob_fs,
                            t,
                            t_iter,
                            rng,
                            "acquiring",
                            x_peer=np.asarray(peer["x_fs"], dtype=float),
                            peer_better=peer_better,
                        )
                        mask = _binarize_tanh(x_fs, rng, non_const_mask)
                        v_fs = None
                    else:
                        x_fs = all_ones_fs.copy()
                        mask = all_ones_mask.copy()
                        v_fs = None
                    p2_items.append(
                        {
                            "g": g,
                            "i": i,
                            "group_id": g,
                            "method_slot": active_slot[g],
                            "x_fs": x_fs,
                            "v_fs": v_fs,
                            "mask": mask,
                            "x_imb": x_imb,
                            "x_hp": x_hp,
                            "hp": hp_dict,
                        }
                    )

            p2_items, p2_res = _eval_batch(parallel_ctx, p2_items, n_evals)
            for item, (fit, cv_ap, cv_ba, meta) in zip(p2_items, p2_res):
                g, i = item["g"], item["i"]
                n_evals += 1
                if use_bmao_v3:
                    fs_archive[g] = _update_fs_archive(
                        fs_archive[g], item["mask"], fit, cv_ap, cv_ba, meta, p_feats
                    )
                if fit < groups[g][i]["fit"]:
                    groups[g][i] = _make_candidate_dict(
                        g,
                        active_slot[g],
                        item["x_fs"],
                        item["mask"],
                        item["x_imb"],
                        item["x_hp"],
                        item["hp"],
                        fit,
                        cv_ap,
                        cv_ba,
                        meta,
                        v_fs=item["v_fs"] if use_bmao_v3 else None,
                        pbest_x_fs=item["x_fs"] if use_bmao_v3 else None,
                        pbest_mask=item["mask"] if use_bmao_v3 else None,
                        pbest_fit=fit if use_bmao_v3 else None,
                    )
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(_get_global_best_cand())

            if use_bmao_v3:
                for g in range(n_groups):
                    cur_g_best = min(c["fit"] for c in groups[g])
                    if g in regen_groups:
                        fs_stagn[g] = 0
                        fs_gbest_fit[g] = min(fs_gbest_fit[g], cur_g_best)
                    elif cur_g_best < fs_gbest_fit[g] - 1e-12:
                        fs_stagn[g] = 0
                        fs_gbest_fit[g] = cur_g_best
                    else:
                        fs_stagn[g] += 1

            # ---- End of Iteration: Patience-Guided Substitution Check ----
            cur_best_fit = {g: min(c["fit"] for c in groups[g]) for g in range(n_groups)}
            ranked_groups = sorted(range(n_groups), key=lambda g: cur_best_fit[g])
            rank_map = {g: r + 1 for r, g in enumerate(ranked_groups)}

            groups_to_switch: List[int] = []
            for g in range(n_groups):
                if rank_map[g] == 1:
                    patience[g] = 0
                elif (prev_best[g] - cur_best_fit[g]) >= improve_eps:
                    # Progress-pause guardrail: significant improvement pauses patience
                    pass
                else:
                    patience[g] += 1

                if (
                    patience[g] >= patience_limit
                    and (not switched[g])
                    and (t <= eff_t_iter - patience_limit)
                    and (max_evals is None or (int(max_evals) - n_evals) >= n_per_group)
                ):
                    groups_to_switch.append(g)

            if groups_to_switch:
                sw_items: List[Dict[str, Any]] = []
                for g in groups_to_switch:
                    best_primary = copy.deepcopy(min(groups[g], key=lambda c: c["fit"]))
                    archive_primary[g] = best_primary
                    active_slot[g] = 1
                    switched[g] = True
                    patience[g] = 0
                    switch_log.append(
                        {
                            "iter": int(t),
                            "group_id": int(g),
                            "group_name": GROUP_NAMES[g],
                            "from_method": GROUP_SPECS[g][0]["name"],
                            "to_method": GROUP_SPECS[g][1]["name"],
                            "primary_best_fit": float(best_primary["fit"]),
                            "rank_at_switch": int(rank_map[g]),
                        }
                    )
                    # Warm-start FS & HP from primary best; re-init 4 imbalance genes via LHS
                    imb_lhs = _latin_hypercube_block(n_per_group, 4, rng)
                    base_fs = np.asarray(best_primary["x_fs"], dtype=float)
                    base_mask = np.asarray(best_primary["mask"], dtype=bool)
                    base_hp = np.asarray(best_primary["x_hp"], dtype=float)
                    for i in range(n_per_group):
                        if use_bmao_v3:
                            assert rho is not None
                            if i == 0:
                                x_fs = base_fs.copy()
                                mask = base_mask.copy()
                                v_fs = np.zeros(p_feats, dtype=float)
                            else:
                                mask = minority_recovery_mask(
                                    base_mask.astype(int),
                                    rho,
                                    rng,
                                    min_features=min_feat,
                                    non_const_mask=non_const_mask,
                                )
                                x_fs = positions_from_mask(mask, rng)
                                v_fs = 0.1 * rng.standard_normal(p_feats)
                        elif use_fs:
                            if i == 0:
                                x_fs = base_fs.copy()
                                mask = base_mask.copy()
                            else:
                                x_fs = np.clip(base_fs + rng.normal(0.0, 0.35, size=p_feats), -4.0, 4.0)
                                mask = _binarize_tanh(x_fs, rng, non_const_mask)
                            v_fs = None
                        else:
                            x_fs = all_ones_fs.copy()
                            mask = all_ones_mask.copy()
                            v_fs = None
                        if use_hpo:
                            x_hp = base_hp.copy() if i == 0 else np.clip(base_hp + rng.normal(0.0, 0.08, size=d_hp), 0.0, 1.0)
                            hp_dict = decode_hp(clf_name, x_hp)
                        else:
                            x_hp = default_x_hp.copy()
                            hp_dict = dict(default_hp_dict)
                        sw_items.append(
                            {
                                "g": g,
                                "i": i,
                                "group_id": g,
                                "method_slot": 1,
                                "x_fs": x_fs,
                                "v_fs": v_fs,
                                "mask": mask,
                                "x_imb": imb_lhs[i],
                                "x_hp": x_hp,
                                "hp": hp_dict,
                            }
                        )

                sw_items, sw_res = _eval_batch(parallel_ctx, sw_items, n_evals)
                for item, (fit, cv_ap, cv_ba, meta) in zip(sw_items, sw_res):
                    g, i = item["g"], item["i"]
                    n_evals += 1
                    groups[g][i] = _make_candidate_dict(
                        g,
                        1,
                        item["x_fs"],
                        item["mask"],
                        item["x_imb"],
                        item["x_hp"],
                        item["hp"],
                        fit,
                        cv_ap,
                        cv_ba,
                        meta,
                        v_fs=item["v_fs"] if use_bmao_v3 else None,
                        pbest_x_fs=item["x_fs"] if use_bmao_v3 else None,
                        pbest_mask=item["mask"] if use_bmao_v3 else None,
                        pbest_fit=fit if use_bmao_v3 else None,
                    )
                    if use_bmao_v3:
                        fs_archive[g] = _update_fs_archive(
                            fs_archive[g], item["mask"], fit, cv_ap, cv_ba, meta, p_feats
                        )
                    if best_at_160 is None and n_evals >= snapshot_eval:
                        best_at_160 = copy.deepcopy(_get_global_best_cand())
                cur_best_fit = {g: min(c["fit"] for c in groups[g]) for g in range(n_groups)}
                if use_bmao_v3:
                    for g in groups_to_switch:
                        fs_stagn[g] = 0
                        fs_gbest_fit[g] = cur_best_fit[g]

            prev_best = dict(cur_best_fit)
            convergence_trace.append(float(_get_global_best_cand()["fit"]))

            if ckpt_file is not None:
                _atomic_save_json(
                    ckpt_file,
                    {
                        "last_iter": int(t),
                        "groups": groups,
                        "active_slot": active_slot,
                        "switched": switched,
                        "patience": patience,
                        "archive_primary": archive_primary,
                        "prev_best": prev_best,
                        "fs_archive": fs_archive,
                        "fs_stagn": fs_stagn,
                        "fs_gbest_fit": fs_gbest_fit,
                        "n_evals": n_evals,
                        "best_at_160": best_at_160,
                        "convergence_trace": convergence_trace,
                        "switch_log": switch_log,
                        "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall_start),
                        "rng_state": rng.bit_generator.state,
                    },
                )

    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    opt_seconds = elapsed_prior + (time.perf_counter() - t_wall_start)

    # Finalize 4 Group Champions (anti-regression: best of archive_primary vs active group)
    group_champions: Dict[int, Dict[str, Any]] = {}
    for g in range(n_groups):
        active_best = min(groups[g], key=lambda c: c["fit"])
        if archive_primary[g] is not None and archive_primary[g]["fit"] <= active_best["fit"]:  # type: ignore[index]
            champ = copy.deepcopy(archive_primary[g])  # type: ignore[arg-type]
            champ["champion_source"] = "primary_archive"
        else:
            champ = copy.deepcopy(active_best)
            champ["champion_source"] = "backup" if switched[g] else "primary"
        champ["switched"] = bool(switched[g])
        group_champions[g] = champ

    global_champion = copy.deepcopy(min(group_champions.values(), key=lambda c: c["fit"]))
    if best_at_160 is None:
        best_at_160 = copy.deepcopy(global_champion)

    return {
        "global_champion": global_champion,
        "best_at_160": best_at_160,
        "group_champions": group_champions,
        "switch_log": switch_log,
        "n_evals": int(n_evals),
        "opt_seconds": float(opt_seconds),
        "convergence_trace": convergence_trace,
    }


# Backwards-compatible alias
run_pg_msgo = run_pmg_sgo
