"""Controlled Joint-3 Optimizer Ablation Suite (PMG-SGO vs Standard SGO vs Optuna TPE).

Specifically designed and instrumented to empirically test three structural hypotheses
on the exact same Joint-3 (FS -> Imbalance -> Classifier HPO) search space under
regime-matched equal evaluation budgets:
  - Small datasets (cleveland, statlog, hungarian): max_evals = 200 (PMG-SGO P = 2)
  - Large datasets (cardio, framingham, brfss):   max_evals = 420 (PMG-SGO T = 10, P = 3)

Mechanistic diagnostics logged per evaluation & generation:
  1. Dimension / Type Mismatch Rate (%): vector updates crossing incompatible parameter
     types (float vs int vs categorical) between source agent and leader/peer.
  2. Parameter Aliasing Rate (%) & L2 Magnitude: vector updates crossing incompatible
     semantic meanings on the same positional u_imb[k] coordinate across distinct methods.
  3. Premature Paradigm Collapse: active paradigm count (1..4), normalized Shannon
     entropy (%) of paradigm allocation over evaluations, collapse rate & collapse eval.
  4. Hold-out predictive performance (%) & Friedman/Nemenyi/Wilcoxon-Holm tests.

All outputs are isolated to dedicated j3_opt_* artifacts so existing V4/Q1 results are untouched.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.samplers import TPESampler
from optuna.trial import TrialState, create_trial
from scipy import stats

from .imbalance_methods import GROUP_NAMES, GROUP_SPECS
from .models_and_eval import (
    DATASETS6,
    DEFAULT_HPS,
    HP_SPACES,
    decode_hp,
    encode_default_hp,
    evaluate_final_model,
    load_dataset,
)
from .optimizers import (
    _atomic_save_json,
    _binarize_tanh,
    _bmao_update_continuous,
    _eval_single_candidate,
    _latin_hypercube_block,
    _make_candidate_dict,
    _sgo_acquiring_update,
    _sgo_improving_update,
)
from .reporting import _df_to_markdown, _holm_bonferroni, _safe_wilcoxon
from .runner import _build_full_row, _done_keys, _load_existing_df, _upsert_rows
from .v4_controlled import BALANCE_GROUP, IMBALANCE_GROUP, LARGE_DATASETS, SMALL_DATASETS, V4_WEIGHTS

optuna.logging.set_verbosity(optuna.logging.WARNING)

OPT_KEY_COLS = ["optimizer", "dataset", "classifier", "seed"]
ORDERED_OPTIMIZERS = ("pmg_sgo", "std_sgo", "optuna_tpe")
ALL_METHOD_KEYS = [f"g{g}_s{s}" for g in range(4) for s in range(2)]

# Exact coordinate semantics and primitive types for u_imb[0..3] across the 8 methods
# (verified directly against pmg_sgo_src/imbalance_methods.py decode_imbalance_params).
PARAM_SEMANTIC_TAGS: Dict[Tuple[int, int], Tuple[str, str, str, str]] = {
    (0, 0): ("sampling_ratio", "k_neighbors", "assoc_scale", "safe_ratio_min"),        # smote_enc
    (0, 1): ("sampling_ratio", "k_neighbors", "m_neighbors", "out_step"),              # native_smote_routed
    (1, 0): ("sampling_ratio", "n_clusters", "selection_mode", "cat_weight"),          # cluster_under
    (1, 1): ("sampling_ratio", "iht_estimator", "hardness_mix", "cv_folds"),           # fast_iht
    (2, 0): ("over_strength", "final_ratio", "k_neighbors", "n_clusters"),             # smote_enc_cluster
    (2, 1): ("over_strength", "final_ratio", "k_neighbors", "k_enn"),                  # smote_enc_gower_enn
    (3, 0): ("weight_mode", "pos_weight_mult", "max_weight_cap", "prior_smooth"),      # adaptive_cost_sensitive
    (3, 1): ("decision_threshold", "weight_mode", "prob_temp", "pos_weight_mult"),     # threshold_calibration
}

PARAM_TYPE_TAGS: Dict[Tuple[int, int], Tuple[str, str, str, str]] = {
    (0, 0): ("float", "int", "float", "float"),
    (0, 1): ("float", "int", "int", "float"),
    (1, 0): ("float", "int", "cat", "float"),
    (1, 1): ("float", "cat", "float", "cat"),
    (2, 0): ("float", "float", "int", "int"),
    (2, 1): ("float", "float", "int", "int"),
    (3, 0): ("cat", "float", "float", "float"),
    (3, 1): ("float", "cat", "float", "float"),
}

PCT_METRICS = [
    ("test_average_precision", "Average Precision (%)"),
    ("test_balanced_accuracy", "Balanced Accuracy (%)"),
    ("test_recall", "Positive Recall (%)"),
    ("test_specificity", "Specificity (%)"),
    ("test_f1", "F1-Score (%)"),
    ("test_mcc", "MCC (%)"),
]


def _joint3_regime_params(ds_name: str) -> Tuple[str, int, int, int, int]:
    """Return (regime_tag, max_evals, t_iter, patience_limit, snapshot_eval) matching V4 parity."""
    if ds_name in SMALL_DATASETS:
        return ("small_200eval", 200, 6, 2, 160)
    return ("large_420eval", 420, 10, 3, 160)


def _decode_flat_method_genes(g_gene: float, s_gene: float) -> Tuple[int, int]:
    """Decode continuous group/slot genes in [0, 1] into discrete (group_id, method_slot)."""
    g_val = float(np.clip(g_gene, 0.0, 0.999999))
    s_val = float(np.clip(s_gene, 0.0, 1.0))
    group_id = min(3, max(0, int(g_val * 4.0)))
    method_slot = 0 if s_val < 0.5 else 1
    return group_id, method_slot


def _measure_update_aliasing(
    m_cur: Tuple[int, int],
    m_refs: Sequence[Tuple[int, int]],
    u_cur: np.ndarray,
    u_new: np.ndarray,
) -> Tuple[bool, bool, int, bool, int, float]:
    """Measure cross-method interaction, semantic aliasing, and type mismatch on u_imb update."""
    is_cross = any(mr != m_cur for mr in m_refs)
    if not is_cross:
        return False, False, 0, False, 0, 0.0

    sem_cur = PARAM_SEMANTIC_TAGS[m_cur]
    typ_cur = PARAM_TYPE_TAGS[m_cur]
    n_sem = 0
    n_typ = 0
    alias_sq = 0.0
    for k in range(4):
        if any(PARAM_SEMANTIC_TAGS[mr][k] != sem_cur[k] for mr in m_refs):
            n_sem += 1
            alias_sq += (float(u_new[k]) - float(u_cur[k])) ** 2
        if any(PARAM_TYPE_TAGS[mr][k] != typ_cur[k] for mr in m_refs):
            n_typ += 1
    return True, (n_sem > 0), n_sem, (n_typ > 0), n_typ, float(math.sqrt(alias_sq))


def _compute_paradigm_stats(group_ids: Sequence[int]) -> Tuple[int, float, float]:
    """Return (alive_paradigms, normalized_entropy_pct, dominant_share_pct) over group_ids in 0..3."""
    if not group_ids:
        return 0, 0.0, 0.0
    counts = np.bincount(np.asarray(group_ids, dtype=int), minlength=4)[:4]
    total = float(counts.sum())
    if total <= 0:
        return 0, 0.0, 0.0
    probs = counts / total
    alive = int(np.sum(counts > 0))
    nonzero = probs[probs > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))
    norm_entropy_pct = (entropy / 2.0) * 100.0
    dom_pct = float(np.max(probs) * 100.0)
    return alive, float(norm_entropy_pct), dom_pct


def _run_eval_batch(
    parallel_ctx: Any,
    items: List[Dict[str, Any]],
    cur_evals: int,
    max_evals: int,
    data: Dict[str, Any],
    clf_name: str,
    seed: int,
    fitness_weights: Tuple[float, float, float],
    workers: int,
) -> Tuple[List[Dict[str, Any]], List[Tuple[float, float, float, Dict[str, Any]]]]:
    """Evaluate a batch truncated strictly to remaining max_evals budget."""
    rem = int(max_evals) - int(cur_evals)
    if rem <= 0 or not items:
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
        return items, list(res)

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


def _finalize_diagnostics(
    diag_counters: Dict[str, Any],
    eval_points: List[int],
    alive_trace: List[int],
    entropy_trace: List[float],
    dom_trace: List[float],
    eval_history: List[Tuple[int, int]],
    max_evals: int,
) -> Dict[str, Any]:
    """Summarize mechanistic diagnostics into scalar and JSON-serializable columns."""
    n_upd = max(1, int(diag_counters["n_updates"]))
    n_slot_upd = n_upd * 4
    n_cross = int(diag_counters["n_cross_updates"])

    collapse_eval = None
    for ev, alv, ent, dom in zip(eval_points, alive_trace, entropy_trace, dom_trace):
        if ev >= 40 and (alv <= 2 or ent < 50.0 or dom >= 75.0):
            collapse_eval = int(ev)
            break

    total_ev = max(1, len(eval_history))
    p_counts = {g: 0 for g in range(4)}
    unique_methods = set()
    unique_paradigms = set()
    for g, s in eval_history:
        p_counts[int(g)] = p_counts.get(int(g), 0) + 1
        unique_methods.add((int(g), int(s)))
        unique_paradigms.add(int(g))

    p_shares = {GROUP_NAMES[g]: round(100.0 * p_counts[g] / total_ev, 2) for g in range(4)}
    mean_alias_l2 = (
        float(diag_counters["sum_alias_l2"] / max(1, int(diag_counters["n_semantic_alias_updates"])))
        if int(diag_counters["n_semantic_alias_updates"]) > 0
        else 0.0
    )

    return {
        "n_vector_updates": int(diag_counters["n_updates"]),
        "cross_method_update_pct": round(100.0 * n_cross / n_upd, 2),
        "semantic_aliasing_update_pct": round(100.0 * int(diag_counters["n_semantic_alias_updates"]) / n_upd, 2),
        "semantic_aliasing_slot_pct": round(100.0 * int(diag_counters["n_semantic_alias_slots"]) / n_slot_upd, 2),
        "type_mismatch_update_pct": round(100.0 * int(diag_counters["n_type_mismatch_updates"]) / n_upd, 2),
        "type_mismatch_slot_pct": round(100.0 * int(diag_counters["n_type_mismatch_slots"]) / n_slot_upd, 2),
        "aliasing_l2": round(mean_alias_l2, 6),
        "cross_method_waste_pct": round(100.0 * int(diag_counters["n_cross_waste"]) / n_upd, 2),
        "final_alive_paradigms": int(alive_trace[-1]) if alive_trace else 0,
        "min_alive_paradigms": int(min(alive_trace)) if alive_trace else 0,
        "final_paradigm_entropy_pct": round(float(entropy_trace[-1]), 2) if entropy_trace else 0.0,
        "min_paradigm_entropy_pct": round(float(min(entropy_trace)), 2) if entropy_trace else 0.0,
        "mean_paradigm_entropy_pct": round(float(np.mean(entropy_trace)), 2) if entropy_trace else 0.0,
        "collapsed_flag": bool(collapse_eval is not None),
        "collapse_eval": float(collapse_eval) if collapse_eval is not None else np.nan,
        "collapse_or_budget_eval": int(collapse_eval) if collapse_eval is not None else int(max_evals),
        "unique_methods_explored": int(len(unique_methods)),
        "unique_paradigms_explored": int(len(unique_paradigms)),
        "eval_points_trace": json.dumps([int(x) for x in eval_points]),
        "alive_paradigms_trace": json.dumps([int(x) for x in alive_trace]),
        "paradigm_entropy_trace": json.dumps([round(float(x), 2) for x in entropy_trace]),
        "dominant_share_trace": json.dumps([round(float(x), 2) for x in dom_trace]),
        "paradigm_eval_shares": json.dumps(p_shares),
    }


def _new_diag_counters() -> Dict[str, Any]:
    return {
        "n_updates": 0,
        "n_cross_updates": 0,
        "n_semantic_alias_updates": 0,
        "n_semantic_alias_slots": 0,
        "n_type_mismatch_updates": 0,
        "n_type_mismatch_slots": 0,
        "sum_alias_l2": 0.0,
        "n_cross_waste": 0,
    }


def _accum_diag(
    diag: Dict[str, Any],
    aliasing_tuple: Tuple[bool, bool, int, bool, int, float],
    old_fit: float,
    new_fit: float,
) -> None:
    is_cross, has_sem, n_sem, has_typ, n_typ, l2_val = aliasing_tuple
    diag["n_updates"] += 1
    if is_cross:
        diag["n_cross_updates"] += 1
        if float(new_fit) >= float(old_fit):
            diag["n_cross_waste"] += 1
    if has_sem:
        diag["n_semantic_alias_updates"] += 1
        diag["n_semantic_alias_slots"] += int(n_sem)
        diag["sum_alias_l2"] += float(l2_val)
    if has_typ:
        diag["n_type_mismatch_updates"] += 1
        diag["n_type_mismatch_slots"] += int(n_typ)


# ---------------------------------------------------------------------------
# Optimizer 1: PMG-SGO (Multi-Group Isolated + Patience Backup Switching)
# ---------------------------------------------------------------------------


def run_pmg_sgo_joint3_instrumented(
    data: Dict[str, Any],
    clf_name: str,
    max_evals: int = 200,
    t_iter: int = 6,
    patience_limit: int = 2,
    n_groups: int = 4,
    n_per_group: int = 5,
    improve_eps: float = 0.005,
    snapshot_eval: int = 160,
    seed: int = 42,
    workers: int = 8,
    checkpoint_path: str | Path | None = None,
    fitness_weights: Tuple[float, float, float] = V4_WEIGHTS,
) -> Dict[str, Any]:
    """Instrumented PMG-SGO on full Joint-3 space matching Algorithm 1 with strict max_evals parity."""
    p_feats = len(data["features"])
    non_const_mask = np.ptp(data["trx"], axis=0) > 1e-12
    d_hp = len(HP_SPACES[clf_name])
    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    t_wall_start = time.perf_counter()

    eff_t_iter = min(
        int(t_iter),
        max(2, (int(max_evals) - n_groups * n_per_group) // max(1, 2 * n_groups * n_per_group)),
    )
    max_iters_loop = max(eff_t_iter + 2, int(math.ceil(max_evals / max(1, 2 * n_groups * n_per_group))) + 1)

    resumed = False
    if ckpt_file is not None and ckpt_file.exists():
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                st = json.load(f)
            rng = np.random.default_rng()
            rng.bit_generator.state = st["rng_state"]
            start_iter = int(st["last_iter"]) + 1
            groups = {int(k): v for k, v in st["groups"].items()}
            active_slot = {int(k): int(v) for k, v in st["active_slot"].items()}
            switched = {int(k): bool(v) for k, v in st["switched"].items()}
            patience = {int(k): int(v) for k, v in st["patience"].items()}
            archive_primary = {int(k): v for k, v in st["archive_primary"].items()}
            prev_best = {int(k): float(v) for k, v in st["prev_best"].items()}
            n_evals = int(st["n_evals"])
            best_at_160 = st["best_at_160"]
            convergence_trace = list(st["convergence_trace"])
            eval_points = list(st["eval_points"])
            alive_trace = list(st["alive_trace"])
            entropy_trace = list(st["entropy_trace"])
            dom_trace = list(st["dom_trace"])
            switch_log = list(st["switch_log"])
            diag = dict(st["diag"])
            eval_history = [tuple(x) for x in st["eval_history"]]
            elapsed_prior = float(st["elapsed_prior"])
            resumed = True
            print(f"    [ckpt-resume] PMG-SGO {data['name']}/{clf_name} from iter {start_iter} (evals={n_evals}/{max_evals})")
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
            n_evals = 0
            best_at_160 = None
            convergence_trace: List[float] = []
            eval_points: List[int] = []
            alive_trace: List[int] = []
            entropy_trace: List[float] = []
            dom_trace: List[float] = []
            switch_log: List[Dict[str, Any]] = []
            diag = _new_diag_counters()
            eval_history: List[Tuple[int, int]] = []
            elapsed_prior = 0.0

            init_items: List[Dict[str, Any]] = []
            for g in range(n_groups):
                imb_lhs = _latin_hypercube_block(n_per_group, 4, rng)
                hp_lhs = _latin_hypercube_block(n_per_group, d_hp, rng)
                for i in range(n_per_group):
                    x_fs = rng.uniform(-1.5, 1.5, size=p_feats)
                    mask = _binarize_tanh(x_fs, rng, non_const_mask)
                    init_items.append(
                        {
                            "group_id": g,
                            "method_slot": 0,
                            "x_fs": x_fs,
                            "mask": mask,
                            "x_imb": imb_lhs[i],
                            "x_hp": hp_lhs[i],
                            "hp": decode_hp(clf_name, hp_lhs[i]),
                        }
                    )

            init_items, init_res = _run_eval_batch(
                parallel_ctx, init_items, n_evals, max_evals, data, clf_name, seed, fitness_weights, workers
            )
            groups: Dict[int, List[Dict[str, Any]]] = {g: [] for g in range(n_groups)}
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
                )
                groups[item["group_id"]].append(cand)
                eval_history.append((int(item["group_id"]), int(item["method_slot"])))
                n_evals += 1
                if best_at_160 is None and n_evals >= snapshot_eval:
                    all_so_far = [c for g in range(n_groups) for c in groups[g]]
                    if all_so_far:
                        best_at_160 = copy.deepcopy(min(all_so_far, key=lambda c: c["fit"]))

            prev_best = {g: min(c["fit"] for c in groups[g]) for g in range(n_groups)}
            pop_gids = [c["group_id"] for g in range(n_groups) for c in groups[g]]
            alv, ent, dom = _compute_paradigm_stats(pop_gids)
            eval_points.append(int(n_evals))
            alive_trace.append(alv)
            entropy_trace.append(ent)
            dom_trace.append(dom)
            convergence_trace.append(float(min(prev_best.values())))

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
                        "n_evals": n_evals,
                        "best_at_160": best_at_160,
                        "convergence_trace": convergence_trace,
                        "eval_points": eval_points,
                        "alive_trace": alive_trace,
                        "entropy_trace": entropy_trace,
                        "dom_trace": dom_trace,
                        "switch_log": switch_log,
                        "diag": diag,
                        "eval_history": eval_history,
                        "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall_start),
                        "rng_state": rng.bit_generator.state,
                    },
                )

        def _get_global_best_cand() -> Dict[str, Any]:
            all_c = [c for g in range(n_groups) for c in groups[g]]
            for g in range(n_groups):
                if archive_primary[g] is not None:
                    all_c.append(archive_primary[g])  # type: ignore[arg-type]
            return min(all_c, key=lambda c: c["fit"])

        def _record_step() -> None:
            pop_gids = [c["group_id"] for g in range(n_groups) for c in groups[g]]
            alv, ent, dom = _compute_paradigm_stats(pop_gids)
            eval_points.append(int(n_evals))
            alive_trace.append(alv)
            entropy_trace.append(ent)
            dom_trace.append(dom)
            convergence_trace.append(float(_get_global_best_cand()["fit"]))

        for t in range(start_iter, max_iters_loop + 1):
            if n_evals >= max_evals:
                break

            # ---- Phase 1: Improving Phase ----
            gbest_cands = {g: min(groups[g], key=lambda c: c["fit"]) for g in range(n_groups)}
            glob_cand = _get_global_best_cand()
            x_glob_fs = np.asarray(glob_cand["x_fs"], dtype=float)
            p1_items: List[Dict[str, Any]] = []
            for g in range(n_groups):
                gb = gbest_cands[g]
                m_gb = (int(gb["group_id"]), int(gb["method_slot"]))
                x_gb_fs = np.asarray(gb["x_fs"], dtype=float)
                x_gb_imb = np.asarray(gb["x_imb"], dtype=float)
                x_gb_hp = np.asarray(gb["x_hp"], dtype=float)
                for i in range(n_per_group):
                    cur = groups[g][i]
                    m_cur = (int(cur["group_id"]), int(cur["method_slot"]))
                    x_imb_cur = np.asarray(cur["x_imb"], dtype=float)
                    x_imb = _sgo_improving_update(x_imb_cur, x_gb_imb, rng, c=0.2)
                    al_tup = _measure_update_aliasing(m_cur, [m_gb], x_imb_cur, x_imb)
                    x_hp = _sgo_improving_update(np.asarray(cur["x_hp"], dtype=float), x_gb_hp, rng, c=0.2)
                    x_fs = _bmao_update_continuous(
                        np.asarray(cur["x_fs"], dtype=float), x_gb_fs, x_glob_fs, t, max(t, eff_t_iter), rng, "improving"
                    )
                    mask = _binarize_tanh(x_fs, rng, non_const_mask)
                    p1_items.append(
                        {
                            "g": g,
                            "i": i,
                            "group_id": g,
                            "method_slot": active_slot[g],
                            "x_fs": x_fs,
                            "mask": mask,
                            "x_imb": x_imb,
                            "x_hp": x_hp,
                            "hp": decode_hp(clf_name, x_hp),
                            "al_tup": al_tup,
                            "old_fit": float(cur["fit"]),
                        }
                    )

            p1_items, p1_res = _run_eval_batch(
                parallel_ctx, p1_items, n_evals, max_evals, data, clf_name, seed, fitness_weights, workers
            )
            for item, (fit, cv_ap, cv_ba, meta) in zip(p1_items, p1_res):
                g, i = item["g"], item["i"]
                _accum_diag(diag, item["al_tup"], item["old_fit"], fit)
                eval_history.append((int(g), int(item["method_slot"])))
                n_evals += 1
                if fit < groups[g][i]["fit"]:
                    groups[g][i] = _make_candidate_dict(
                        g,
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
                    )
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(_get_global_best_cand())
            if p1_items:
                _record_step()

            if n_evals >= max_evals:
                break

            # ---- Phase 2: Acquiring Phase ----
            gbest_cands = {g: min(groups[g], key=lambda c: c["fit"]) for g in range(n_groups)}
            glob_cand = _get_global_best_cand()
            x_glob_fs = np.asarray(glob_cand["x_fs"], dtype=float)
            p2_items: List[Dict[str, Any]] = []
            for g in range(n_groups):
                gb = gbest_cands[g]
                m_gb = (int(gb["group_id"]), int(gb["method_slot"]))
                x_gb_fs = np.asarray(gb["x_fs"], dtype=float)
                x_gb_imb = np.asarray(gb["x_imb"], dtype=float)
                x_gb_hp = np.asarray(gb["x_hp"], dtype=float)
                for i in range(n_per_group):
                    cur = groups[g][i]
                    m_cur = (int(cur["group_id"]), int(cur["method_slot"]))
                    peers = [k for k in range(n_per_group) if k != i]
                    j = int(rng.choice(peers)) if peers else i
                    peer = groups[g][j]
                    m_peer = (int(peer["group_id"]), int(peer["method_slot"]))
                    peer_better = peer["fit"] < cur["fit"]

                    x_imb_cur = np.asarray(cur["x_imb"], dtype=float)
                    x_imb = _sgo_acquiring_update(x_imb_cur, np.asarray(peer["x_imb"], dtype=float), x_gb_imb, peer_better, rng)
                    al_tup = _measure_update_aliasing(m_cur, [m_peer, m_gb], x_imb_cur, x_imb)
                    x_hp = _sgo_acquiring_update(np.asarray(cur["x_hp"], dtype=float), np.asarray(peer["x_hp"], dtype=float), x_gb_hp, peer_better, rng)
                    x_fs = _bmao_update_continuous(
                        np.asarray(cur["x_fs"], dtype=float),
                        x_gb_fs,
                        x_glob_fs,
                        t,
                        max(t, eff_t_iter),
                        rng,
                        "acquiring",
                        x_peer=np.asarray(peer["x_fs"], dtype=float),
                        peer_better=peer_better,
                    )
                    mask = _binarize_tanh(x_fs, rng, non_const_mask)
                    p2_items.append(
                        {
                            "g": g,
                            "i": i,
                            "group_id": g,
                            "method_slot": active_slot[g],
                            "x_fs": x_fs,
                            "mask": mask,
                            "x_imb": x_imb,
                            "x_hp": x_hp,
                            "hp": decode_hp(clf_name, x_hp),
                            "al_tup": al_tup,
                            "old_fit": float(cur["fit"]),
                        }
                    )

            p2_items, p2_res = _run_eval_batch(
                parallel_ctx, p2_items, n_evals, max_evals, data, clf_name, seed, fitness_weights, workers
            )
            for item, (fit, cv_ap, cv_ba, meta) in zip(p2_items, p2_res):
                g, i = item["g"], item["i"]
                _accum_diag(diag, item["al_tup"], item["old_fit"], fit)
                eval_history.append((int(g), int(item["method_slot"])))
                n_evals += 1
                if fit < groups[g][i]["fit"]:
                    groups[g][i] = _make_candidate_dict(
                        g,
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
                    )
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(_get_global_best_cand())

            # ---- End-of-Iteration Patience-Guided Backup Switch ----
            cur_best_fit = {g: min(c["fit"] for c in groups[g]) for g in range(n_groups)}
            ranked_groups = sorted(range(n_groups), key=lambda g: cur_best_fit[g])
            rank_map = {g: r + 1 for r, g in enumerate(ranked_groups)}
            groups_to_switch: List[int] = []
            for g in range(n_groups):
                if rank_map[g] == 1:
                    patience[g] = 0
                elif (prev_best[g] - cur_best_fit[g]) >= improve_eps:
                    pass
                else:
                    patience[g] += 1

                if (
                    patience[g] >= patience_limit
                    and (not switched[g])
                    and (t <= eff_t_iter - patience_limit)
                    and ((int(max_evals) - n_evals) >= n_per_group)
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
                    imb_lhs = _latin_hypercube_block(n_per_group, 4, rng)
                    base_fs = np.asarray(best_primary["x_fs"], dtype=float)
                    base_mask = np.asarray(best_primary["mask"], dtype=bool)
                    base_hp = np.asarray(best_primary["x_hp"], dtype=float)
                    for i in range(n_per_group):
                        if i == 0:
                            x_fs = base_fs.copy()
                            mask = base_mask.copy()
                            x_hp = base_hp.copy()
                        else:
                            x_fs = np.clip(base_fs + rng.normal(0.0, 0.35, size=p_feats), -4.0, 4.0)
                            mask = _binarize_tanh(x_fs, rng, non_const_mask)
                            x_hp = np.clip(base_hp + rng.normal(0.0, 0.08, size=d_hp), 0.0, 1.0)
                        sw_items.append(
                            {
                                "g": g,
                                "i": i,
                                "group_id": g,
                                "method_slot": 1,
                                "x_fs": x_fs,
                                "mask": mask,
                                "x_imb": imb_lhs[i],
                                "x_hp": x_hp,
                                "hp": decode_hp(clf_name, x_hp),
                            }
                        )

                sw_items, sw_res = _run_eval_batch(
                    parallel_ctx, sw_items, n_evals, max_evals, data, clf_name, seed, fitness_weights, workers
                )
                for item, (fit, cv_ap, cv_ba, meta) in zip(sw_items, sw_res):
                    g, i = item["g"], item["i"]
                    eval_history.append((int(g), 1))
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
                    )
                    if best_at_160 is None and n_evals >= snapshot_eval:
                        best_at_160 = copy.deepcopy(_get_global_best_cand())
                cur_best_fit = {g: min(c["fit"] for c in groups[g]) for g in range(n_groups)}

            prev_best = dict(cur_best_fit)
            if p2_items:
                _record_step()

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
                        "n_evals": n_evals,
                        "best_at_160": best_at_160,
                        "convergence_trace": convergence_trace,
                        "eval_points": eval_points,
                        "alive_trace": alive_trace,
                        "entropy_trace": entropy_trace,
                        "dom_trace": dom_trace,
                        "switch_log": switch_log,
                        "diag": diag,
                        "eval_history": eval_history,
                        "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall_start),
                        "rng_state": rng.bit_generator.state,
                    },
                )
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    global_champion = _get_global_best_cand()
    if best_at_160 is None:
        best_at_160 = copy.deepcopy(global_champion)

    return {
        "global_champion": global_champion,
        "best_at_160": best_at_160,
        "n_evals": int(n_evals),
        "opt_seconds": float(elapsed_prior + (time.perf_counter() - t_wall_start)),
        "convergence_trace": convergence_trace,
        "switch_log": switch_log,
        "diagnostics": _finalize_diagnostics(diag, eval_points, alive_trace, entropy_trace, dom_trace, eval_history, max_evals),
    }


# ---------------------------------------------------------------------------
# Optimizer 2: Standard SGO (Single-Group Flat Mixed Vector)
# ---------------------------------------------------------------------------


def run_std_sgo_joint3_instrumented(
    data: Dict[str, Any],
    clf_name: str,
    max_evals: int = 200,
    pop_size: int = 40,
    snapshot_eval: int = 160,
    seed: int = 42,
    workers: int = 8,
    checkpoint_path: str | Path | None = None,
    fitness_weights: Tuple[float, float, float] = V4_WEIGHTS,
) -> Dict[str, Any]:
    """Single-group flat Standard SGO (8x5=40 agents, +BMAO FS) on full Joint-3 space."""
    p_feats = len(data["features"])
    non_const_mask = np.ptp(data["trx"], axis=0) > 1e-12
    d_hp = len(HP_SPACES[clf_name])
    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    t_wall_start = time.perf_counter()
    eff_t_max = max(2, (int(max_evals) - pop_size) // max(1, 2 * pop_size))
    max_iters_loop = max(eff_t_max + 2, int(math.ceil(max_evals / max(1, 2 * pop_size))) + 2)

    resumed = False
    if ckpt_file is not None and ckpt_file.exists():
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                st = json.load(f)
            rng = np.random.default_rng()
            rng.bit_generator.state = st["rng_state"]
            start_iter = int(st["last_iter"]) + 1
            pop = list(st["pop"])
            n_evals = int(st["n_evals"])
            best_cand = st["best_cand"]
            best_at_160 = st["best_at_160"]
            convergence_trace = list(st["convergence_trace"])
            eval_points = list(st["eval_points"])
            alive_trace = list(st["alive_trace"])
            entropy_trace = list(st["entropy_trace"])
            dom_trace = list(st["dom_trace"])
            diag = dict(st["diag"])
            eval_history = [tuple(x) for x in st["eval_history"]]
            elapsed_prior = float(st["elapsed_prior"])
            resumed = True
            print(f"    [ckpt-resume] Std-SGO {data['name']}/{clf_name} from iter {start_iter} (evals={n_evals}/{max_evals})")
        except Exception:
            resumed = False

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        if not resumed:
            rng = np.random.default_rng(seed)
            start_iter = 1
            n_evals = 0
            best_cand = None
            best_at_160 = None
            convergence_trace = []
            eval_points = []
            alive_trace = []
            entropy_trace = []
            dom_trace = []
            diag = _new_diag_counters()
            eval_history = []
            elapsed_prior = 0.0

            # Stratified 8-method initialization (default 8 methods x 5 agents = 40)
            n_methods = 8
            base_per_m = pop_size // n_methods
            rem_m = pop_size % n_methods
            init_items: List[Dict[str, Any]] = []
            for m_idx in range(n_methods):
                g_id, s_id = m_idx // 2, m_idx % 2
                cnt_m = base_per_m + (1 if m_idx < rem_m else 0)
                if cnt_m <= 0:
                    continue
                imb_lhs = _latin_hypercube_block(cnt_m, 4, rng)
                hp_lhs = _latin_hypercube_block(cnt_m, d_hp, rng)
                for i in range(cnt_m):
                    g_gene = float(rng.uniform(g_id * 0.25 + 0.01, (g_id + 1) * 0.25 - 0.01))
                    s_gene = float(rng.uniform(0.02, 0.48) if s_id == 0 else rng.uniform(0.52, 0.98))
                    x_imb = imb_lhs[i].copy()
                    x_hp = hp_lhs[i].copy()
                    x_fs = rng.uniform(-1.5, 1.5, size=p_feats)
                    mask = _binarize_tanh(x_fs, rng, non_const_mask)
                    init_items.append(
                        {
                            "g_gene": g_gene,
                            "s_gene": s_gene,
                            "group_id": g_id,
                            "method_slot": s_id,
                            "x_fs": x_fs,
                            "mask": mask,
                            "x_imb": x_imb,
                            "x_hp": x_hp,
                            "hp": decode_hp(clf_name, x_hp),
                        }
                    )

            init_items, init_res = _run_eval_batch(
                parallel_ctx, init_items, n_evals, max_evals, data, clf_name, seed, fitness_weights, workers
            )
            pop = []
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
                )
                cand["g_gene"] = float(item["g_gene"])
                cand["s_gene"] = float(item["s_gene"])
                pop.append(cand)
                eval_history.append((int(item["group_id"]), int(item["method_slot"])))
                n_evals += 1
                if best_cand is None or fit < best_cand["fit"]:
                    best_cand = copy.deepcopy(cand)
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(best_cand)

            alv, ent, dom = _compute_paradigm_stats([c["group_id"] for c in pop])
            eval_points.append(int(n_evals))
            alive_trace.append(alv)
            entropy_trace.append(ent)
            dom_trace.append(dom)
            convergence_trace.append(float(best_cand["fit"]))

            if ckpt_file is not None:
                _atomic_save_json(
                    ckpt_file,
                    {
                        "last_iter": 0,
                        "pop": pop,
                        "n_evals": n_evals,
                        "best_cand": best_cand,
                        "best_at_160": best_at_160,
                        "convergence_trace": convergence_trace,
                        "eval_points": eval_points,
                        "alive_trace": alive_trace,
                        "entropy_trace": entropy_trace,
                        "dom_trace": dom_trace,
                        "diag": diag,
                        "eval_history": eval_history,
                        "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall_start),
                        "rng_state": rng.bit_generator.state,
                    },
                )

        def _record_step() -> None:
            alv, ent, dom = _compute_paradigm_stats([c["group_id"] for c in pop])
            eval_points.append(int(n_evals))
            alive_trace.append(alv)
            entropy_trace.append(ent)
            dom_trace.append(dom)
            convergence_trace.append(float(best_cand["fit"]))

        for t in range(start_iter, max_iters_loop + 1):
            if n_evals >= max_evals:
                break

            # ---- Phase 1: Improving Phase (all 20 agents move toward single flat gbest) ----
            gb = min(pop, key=lambda c: c["fit"])
            m_gb = (int(gb["group_id"]), int(gb["method_slot"]))
            v_gb = np.asarray([gb["g_gene"], gb["s_gene"], *gb["x_imb"]], dtype=float)
            x_gb_fs = np.asarray(gb["x_fs"], dtype=float)
            x_gb_hp = np.asarray(gb["x_hp"], dtype=float)

            p1_items: List[Dict[str, Any]] = []
            for i, cur in enumerate(pop):
                m_cur = (int(cur["group_id"]), int(cur["method_slot"]))
                v_cur = np.asarray([cur["g_gene"], cur["s_gene"], *cur["x_imb"]], dtype=float)
                v_new = _sgo_improving_update(v_cur, v_gb, rng, c=0.2)
                al_tup = _measure_update_aliasing(m_cur, [m_gb], v_cur[2:], v_new[2:])
                g_id, s_id = _decode_flat_method_genes(v_new[0], v_new[1])
                x_hp = _sgo_improving_update(np.asarray(cur["x_hp"], dtype=float), x_gb_hp, rng, c=0.2)
                x_fs = _bmao_update_continuous(
                    np.asarray(cur["x_fs"], dtype=float), x_gb_fs, x_gb_fs, t, max(t, eff_t_max), rng, "improving"
                )
                mask = _binarize_tanh(x_fs, rng, non_const_mask)
                p1_items.append(
                    {
                        "i": i,
                        "g_gene": float(v_new[0]),
                        "s_gene": float(v_new[1]),
                        "group_id": g_id,
                        "method_slot": s_id,
                        "x_fs": x_fs,
                        "mask": mask,
                        "x_imb": v_new[2:].copy(),
                        "x_hp": x_hp,
                        "hp": decode_hp(clf_name, x_hp),
                        "al_tup": al_tup,
                        "old_fit": float(cur["fit"]),
                    }
                )

            p1_items, p1_res = _run_eval_batch(
                parallel_ctx, p1_items, n_evals, max_evals, data, clf_name, seed, fitness_weights, workers
            )
            for item, (fit, cv_ap, cv_ba, meta) in zip(p1_items, p1_res):
                i = item["i"]
                _accum_diag(diag, item["al_tup"], item["old_fit"], fit)
                eval_history.append((int(item["group_id"]), int(item["method_slot"])))
                n_evals += 1
                if fit < pop[i]["fit"]:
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
                    )
                    cand["g_gene"] = float(item["g_gene"])
                    cand["s_gene"] = float(item["s_gene"])
                    pop[i] = cand
                    if fit < best_cand["fit"]:
                        best_cand = copy.deepcopy(cand)
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(best_cand)
            if p1_items:
                _record_step()

            if n_evals >= max_evals:
                break

            # ---- Phase 2: Acquiring Phase (single flat population peer + gbest) ----
            gb = min(pop, key=lambda c: c["fit"])
            m_gb = (int(gb["group_id"]), int(gb["method_slot"]))
            v_gb = np.asarray([gb["g_gene"], gb["s_gene"], *gb["x_imb"]], dtype=float)
            x_gb_fs = np.asarray(gb["x_fs"], dtype=float)
            x_gb_hp = np.asarray(gb["x_hp"], dtype=float)

            p2_items: List[Dict[str, Any]] = []
            for i, cur in enumerate(pop):
                m_cur = (int(cur["group_id"]), int(cur["method_slot"]))
                peers = [k for k in range(len(pop)) if k != i]
                j = int(rng.choice(peers)) if peers else i
                peer = pop[j]
                m_peer = (int(peer["group_id"]), int(peer["method_slot"]))
                peer_better = peer["fit"] < cur["fit"]

                v_cur = np.asarray([cur["g_gene"], cur["s_gene"], *cur["x_imb"]], dtype=float)
                v_peer = np.asarray([peer["g_gene"], peer["s_gene"], *peer["x_imb"]], dtype=float)
                v_new = _sgo_acquiring_update(v_cur, v_peer, v_gb, peer_better, rng)
                al_tup = _measure_update_aliasing(m_cur, [m_peer, m_gb], v_cur[2:], v_new[2:])
                g_id, s_id = _decode_flat_method_genes(v_new[0], v_new[1])
                x_hp = _sgo_acquiring_update(np.asarray(cur["x_hp"], dtype=float), np.asarray(peer["x_hp"], dtype=float), x_gb_hp, peer_better, rng)
                x_fs = _bmao_update_continuous(
                    np.asarray(cur["x_fs"], dtype=float),
                    x_gb_fs,
                    x_gb_fs,
                    t,
                    max(t, eff_t_max),
                    rng,
                    "acquiring",
                    x_peer=np.asarray(peer["x_fs"], dtype=float),
                    peer_better=peer_better,
                )
                mask = _binarize_tanh(x_fs, rng, non_const_mask)
                p2_items.append(
                    {
                        "i": i,
                        "g_gene": float(v_new[0]),
                        "s_gene": float(v_new[1]),
                        "group_id": g_id,
                        "method_slot": s_id,
                        "x_fs": x_fs,
                        "mask": mask,
                        "x_imb": v_new[2:].copy(),
                        "x_hp": x_hp,
                        "hp": decode_hp(clf_name, x_hp),
                        "al_tup": al_tup,
                        "old_fit": float(cur["fit"]),
                    }
                )

            p2_items, p2_res = _run_eval_batch(
                parallel_ctx, p2_items, n_evals, max_evals, data, clf_name, seed, fitness_weights, workers
            )
            for item, (fit, cv_ap, cv_ba, meta) in zip(p2_items, p2_res):
                i = item["i"]
                _accum_diag(diag, item["al_tup"], item["old_fit"], fit)
                eval_history.append((int(item["group_id"]), int(item["method_slot"])))
                n_evals += 1
                if fit < pop[i]["fit"]:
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
                    )
                    cand["g_gene"] = float(item["g_gene"])
                    cand["s_gene"] = float(item["s_gene"])
                    pop[i] = cand
                    if fit < best_cand["fit"]:
                        best_cand = copy.deepcopy(cand)
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(best_cand)
            if p2_items:
                _record_step()

            if ckpt_file is not None:
                _atomic_save_json(
                    ckpt_file,
                    {
                        "last_iter": int(t),
                        "pop": pop,
                        "n_evals": n_evals,
                        "best_cand": best_cand,
                        "best_at_160": best_at_160,
                        "convergence_trace": convergence_trace,
                        "eval_points": eval_points,
                        "alive_trace": alive_trace,
                        "entropy_trace": entropy_trace,
                        "dom_trace": dom_trace,
                        "diag": diag,
                        "eval_history": eval_history,
                        "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall_start),
                        "rng_state": rng.bit_generator.state,
                    },
                )
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    if best_at_160 is None:
        best_at_160 = copy.deepcopy(best_cand)

    return {
        "global_champion": best_cand,
        "best_at_160": best_at_160,
        "n_evals": int(n_evals),
        "opt_seconds": float(elapsed_prior + (time.perf_counter() - t_wall_start)),
        "convergence_trace": convergence_trace,
        "switch_log": [],
        "diagnostics": _finalize_diagnostics(diag, eval_points, alive_trace, entropy_trace, dom_trace, eval_history, max_evals),
    }


# ---------------------------------------------------------------------------
# Optimizer 3: Optuna Multivariate TPE (Conditional Mixed Space)
# ---------------------------------------------------------------------------


def _parse_method_key(mkey: str) -> Tuple[int, int]:
    parts = mkey.split("_")
    return int(parts[0][1:]), int(parts[1][1:])


def _build_optuna_distributions(mkey: str, p_feats: int, d_hp: int) -> Dict[str, Any]:
    dists: Dict[str, Any] = {"imb_method_key": CategoricalDistribution(ALL_METHOD_KEYS)}
    for j in range(p_feats):
        dists[f"fs_{j}"] = FloatDistribution(-2.5, 2.5)
    for j in range(d_hp):
        dists[f"hp_{j}"] = FloatDistribution(0.0, 1.0)
    for j in range(4):
        dists[f"m_{mkey}_p{j}"] = FloatDistribution(0.0, 1.0)
    return dists


def run_optuna_tpe_joint3_instrumented(
    data: Dict[str, Any],
    clf_name: str,
    max_evals: int = 200,
    n_startup_trials: int = 40,
    batch_size: int = 20,
    snapshot_eval: int = 160,
    seed: int = 42,
    workers: int = 8,
    checkpoint_path: str | Path | None = None,
    fitness_weights: Tuple[float, float, float] = V4_WEIGHTS,
) -> Dict[str, Any]:
    """Conditional Multivariate TPE (Optuna, 8x5=40 stratified startup) on Joint-3 space."""
    p_feats = len(data["features"])
    non_const_mask = np.ptp(data["trx"], axis=0) > 1e-12
    d_hp = len(HP_SPACES[clf_name])
    ckpt_file = Path(checkpoint_path) if checkpoint_path is not None else None
    t_wall_start = time.perf_counter()

    sampler = TPESampler(
        seed=int(seed),
        n_startup_trials=min(int(n_startup_trials), int(max_evals)),
        multivariate=True,
        constant_liar=True,
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)

    n_evals = 0
    best_cand = None
    best_at_160 = None
    convergence_trace: List[float] = []
    eval_points: List[int] = []
    alive_trace: List[int] = []
    entropy_trace: List[float] = []
    dom_trace: List[float] = []
    eval_history: List[Tuple[int, int]] = []
    trial_records: List[Dict[str, Any]] = []
    elapsed_prior = 0.0

    if ckpt_file is not None and ckpt_file.exists():
        try:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                st = json.load(f)
            trial_records = list(st["trial_records"])
            for tr in trial_records:
                mkey = tr["params"]["imb_method_key"]
                study.add_trial(
                    create_trial(
                        params=tr["params"],
                        distributions=_build_optuna_distributions(mkey, p_feats, d_hp),
                        value=float(tr["value"]),
                        state=TrialState.COMPLETE,
                    )
                )
            n_evals = int(st["n_evals"])
            best_cand = st["best_cand"]
            best_at_160 = st["best_at_160"]
            convergence_trace = list(st["convergence_trace"])
            eval_points = list(st["eval_points"])
            alive_trace = list(st["alive_trace"])
            entropy_trace = list(st["entropy_trace"])
            dom_trace = list(st["dom_trace"])
            eval_history = [tuple(x) for x in st["eval_history"]]
            elapsed_prior = float(st["elapsed_prior"])
            print(f"    [ckpt-resume] Optuna-TPE {data['name']}/{clf_name} (evals={n_evals}/{max_evals})")
        except Exception:
            trial_records = []
            n_evals = 0

    parallel_ctx = Parallel(n_jobs=workers, backend="loky") if workers > 1 else None
    try:
        if parallel_ctx is not None:
            parallel_ctx.__enter__()

        # Stratified 8 methods x 5 initial trials (=40) on fresh run before TPE modeling
        if n_evals == 0 and max_evals > 0:
            startup_rng = np.random.default_rng(int(seed) * 1009 + 7)
            startup_target = min(int(n_startup_trials), int(max_evals))
            base_per_m = startup_target // 8
            rem_m = startup_target % 8
            startup_items: List[Dict[str, Any]] = []
            for m_idx in range(8):
                g_id, s_id = m_idx // 2, m_idx % 2
                mkey = f"g{g_id}_s{s_id}"
                cnt_m = base_per_m + (1 if m_idx < rem_m else 0)
                if cnt_m <= 0:
                    continue
                imb_lhs = _latin_hypercube_block(cnt_m, 4, startup_rng)
                hp_lhs = _latin_hypercube_block(cnt_m, d_hp, startup_rng)
                for i in range(cnt_m):
                    x_fs = startup_rng.uniform(-1.5, 1.5, size=p_feats)
                    mask = _binarize_tanh(x_fs, startup_rng, non_const_mask)
                    x_imb = imb_lhs[i].copy()
                    x_hp = hp_lhs[i].copy()
                    params: Dict[str, Any] = {"imb_method_key": mkey}
                    for j in range(p_feats):
                        params[f"fs_{j}"] = float(x_fs[j])
                    for j in range(d_hp):
                        params[f"hp_{j}"] = float(x_hp[j])
                    for j in range(4):
                        params[f"m_{mkey}_p{j}"] = float(x_imb[j])
                    startup_items.append(
                        {
                            "group_id": g_id,
                            "method_slot": s_id,
                            "mkey": mkey,
                            "x_fs": x_fs,
                            "mask": mask,
                            "x_imb": x_imb,
                            "x_hp": x_hp,
                            "hp": decode_hp(clf_name, x_hp),
                            "params": params,
                        }
                    )

            startup_items, st_res = _run_eval_batch(
                parallel_ctx, startup_items, n_evals, max_evals, data, clf_name, seed, fitness_weights, workers
            )
            st_gids: List[int] = []
            for item, (fit, cv_ap, cv_ba, meta) in zip(startup_items, st_res):
                study.add_trial(
                    create_trial(
                        params=item["params"],
                        distributions=_build_optuna_distributions(item["mkey"], p_feats, d_hp),
                        value=float(fit),
                        state=TrialState.COMPLETE,
                    )
                )
                trial_records.append({"params": dict(item["params"]), "value": float(fit)})
                eval_history.append((int(item["group_id"]), int(item["method_slot"])))
                st_gids.append(int(item["group_id"]))
                n_evals += 1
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
                )
                if best_cand is None or fit < best_cand["fit"]:
                    best_cand = copy.deepcopy(cand)
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(best_cand)

            if st_gids:
                alv, ent, dom = _compute_paradigm_stats(st_gids)
                eval_points.append(int(n_evals))
                alive_trace.append(alv)
                entropy_trace.append(ent)
                dom_trace.append(dom)
                convergence_trace.append(float(best_cand["fit"]))

            if ckpt_file is not None:
                _atomic_save_json(
                    ckpt_file,
                    {
                        "trial_records": trial_records,
                        "n_evals": n_evals,
                        "best_cand": best_cand,
                        "best_at_160": best_at_160,
                        "convergence_trace": convergence_trace,
                        "eval_points": eval_points,
                        "alive_trace": alive_trace,
                        "entropy_trace": entropy_trace,
                        "dom_trace": dom_trace,
                        "eval_history": eval_history,
                        "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall_start),
                    },
                )

        while n_evals < max_evals:
            cur_bs = min(int(batch_size), int(max_evals) - int(n_evals))
            asked: List[Tuple[optuna.Trial, Dict[str, Any]]] = []
            for b_i in range(cur_bs):
                trial = study.ask()
                trial_rng = np.random.default_rng(int(seed) * 10007 + n_evals + b_i)
                mkey = trial.suggest_categorical("imb_method_key", ALL_METHOD_KEYS)
                g_id, s_id = _parse_method_key(mkey)
                x_fs = np.asarray([trial.suggest_float(f"fs_{j}", -2.5, 2.5) for j in range(p_feats)], dtype=float)
                mask = _binarize_tanh(x_fs, trial_rng, non_const_mask)
                x_imb = np.asarray([trial.suggest_float(f"m_{mkey}_p{j}", 0.0, 1.0) for j in range(4)], dtype=float)
                x_hp = np.asarray([trial.suggest_float(f"hp_{j}", 0.0, 1.0) for j in range(d_hp)], dtype=float)
                asked.append(
                    (
                        trial,
                        {
                            "group_id": g_id,
                            "method_slot": s_id,
                            "x_fs": x_fs,
                            "mask": mask,
                            "x_imb": x_imb,
                            "x_hp": x_hp,
                            "hp": decode_hp(clf_name, x_hp),
                        },
                    )
                )

            items_only = [it for _, it in asked]
            items_only, batch_res = _run_eval_batch(
                parallel_ctx, items_only, n_evals, max_evals, data, clf_name, seed, fitness_weights, workers
            )

            batch_gids: List[int] = []
            for (trial, item), (fit, cv_ap, cv_ba, meta) in zip(asked[: len(items_only)], batch_res):
                study.tell(trial, float(fit))
                trial_records.append({"params": dict(trial.params), "value": float(fit)})
                eval_history.append((int(item["group_id"]), int(item["method_slot"])))
                batch_gids.append(int(item["group_id"]))
                n_evals += 1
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
                )
                if best_cand is None or fit < best_cand["fit"]:
                    best_cand = copy.deepcopy(cand)
                if best_at_160 is None and n_evals >= snapshot_eval:
                    best_at_160 = copy.deepcopy(best_cand)

            if batch_gids:
                alv, ent, dom = _compute_paradigm_stats(batch_gids)
                eval_points.append(int(n_evals))
                alive_trace.append(alv)
                entropy_trace.append(ent)
                dom_trace.append(dom)
                convergence_trace.append(float(best_cand["fit"]))

            if ckpt_file is not None:
                _atomic_save_json(
                    ckpt_file,
                    {
                        "trial_records": trial_records,
                        "n_evals": n_evals,
                        "best_cand": best_cand,
                        "best_at_160": best_at_160,
                        "convergence_trace": convergence_trace,
                        "eval_points": eval_points,
                        "alive_trace": alive_trace,
                        "entropy_trace": entropy_trace,
                        "dom_trace": dom_trace,
                        "eval_history": eval_history,
                        "elapsed_prior": elapsed_prior + (time.perf_counter() - t_wall_start),
                    },
                )
    finally:
        if parallel_ctx is not None:
            parallel_ctx.__exit__(None, None, None)

    if best_at_160 is None:
        best_at_160 = copy.deepcopy(best_cand)

    # Conditional sampling performs zero vector updates across distinct methods
    zero_diag = _new_diag_counters()
    return {
        "global_champion": best_cand,
        "best_at_160": best_at_160,
        "n_evals": int(n_evals),
        "opt_seconds": float(elapsed_prior + (time.perf_counter() - t_wall_start)),
        "convergence_trace": convergence_trace,
        "switch_log": [],
        "diagnostics": _finalize_diagnostics(zero_diag, eval_points, alive_trace, entropy_trace, dom_trace, eval_history, max_evals),
    }


# ---------------------------------------------------------------------------
# Controlled Runner (Small-first, Crash-safe Checkpointed)
# ---------------------------------------------------------------------------


def run_joint3_optimizer_ablation(
    root_dir: str | Path = ".",
    workers: int = 8,
    seeds: Sequence[int] = (42, 52, 62),
    classifiers: Sequence[str] = ("cat", "svm", "stack"),
    datasets: Sequence[str] = tuple(SMALL_DATASETS) + tuple(LARGE_DATASETS),
    optimizers: Sequence[str] = ORDERED_OPTIMIZERS,
    max_evals_override: Optional[int] = None,
) -> pd.DataFrame:
    """Run controlled Joint-3 optimizer ablation (PMG-SGO vs Std SGO vs Optuna TPE)."""
    root = Path(root_dir)
    out_csv = root / "j3_opt_ablation_results.csv"
    ckpt_dir = root / "j3_opt_checkpoints"
    data_dir = root / "data"

    df_main = _load_existing_df(out_csv)
    done = _done_keys(df_main, key_cols=OPT_KEY_COLS)
    total = len(datasets) * len(classifiers) * len(seeds) * len(optimizers)
    idx = 0

    for ds_name in datasets:
        regime_tag, reg_max_ev, reg_t, reg_p, snap_ev = _joint3_regime_params(ds_name)
        eff_max_evals = int(max_evals_override) if max_evals_override is not None else reg_max_ev
        data = load_dataset(ds_name, data_dir=data_dir)
        for seed in seeds:
            for clf_name in classifiers:
                for opt_name in optimizers:
                    if opt_name not in {"pmg_sgo", "std_sgo", "optuna_tpe"}:
                        raise ValueError(f"Unsupported optimizer: {opt_name}")
                    idx += 1
                    key = (opt_name, ds_name, clf_name, int(seed))
                    if key in done:
                        print(f"[J3-OPT {idx:3d}/{total}] SKIP (done): {opt_name:10s} | {ds_name:10s} | {clf_name:5s} | seed={seed}")
                        continue

                    print(
                        f"[J3-OPT {idx:3d}/{total}] RUN  : {opt_name:10s} | {ds_name:10s} ({regime_tag}, max_evals={eff_max_evals}) | {clf_name:5s} | seed={seed} ...",
                        flush=True,
                    )
                    ckpt_p = ckpt_dir / f"j3_{opt_name}_{ds_name}_{clf_name}_s{seed}.json"
                    if opt_name == "pmg_sgo":
                        res = run_pmg_sgo_joint3_instrumented(
                            data=data,
                            clf_name=clf_name,
                            max_evals=eff_max_evals,
                            t_iter=reg_t,
                            patience_limit=reg_p,
                            snapshot_eval=snap_ev,
                            seed=int(seed),
                            workers=workers,
                            checkpoint_path=ckpt_p,
                            fitness_weights=V4_WEIGHTS,
                        )
                    elif opt_name == "std_sgo":
                        res = run_std_sgo_joint3_instrumented(
                            data=data,
                            clf_name=clf_name,
                            max_evals=eff_max_evals,
                            pop_size=40,
                            snapshot_eval=snap_ev,
                            seed=int(seed),
                            workers=workers,
                            checkpoint_path=ckpt_p,
                            fitness_weights=V4_WEIGHTS,
                        )
                    else:
                        res = run_optuna_tpe_joint3_instrumented(
                            data=data,
                            clf_name=clf_name,
                            max_evals=eff_max_evals,
                            n_startup_trials=40,
                            batch_size=20,
                            snapshot_eval=snap_ev,
                            seed=int(seed),
                            workers=workers,
                            checkpoint_path=ckpt_p,
                            fitness_weights=V4_WEIGHTS,
                        )

                    exp_id = f"J3_OPT_{opt_name.upper()}"
                    main_row = _build_full_row(
                        res["global_champion"],
                        data,
                        clf_name,
                        exp_id,
                        f"joint3_{opt_name}",
                        "bmao_tanh" if opt_name != "optuna_tpe" else "tpe_tanh",
                        int(seed),
                        res["n_evals"],
                        res["opt_seconds"],
                        res["convergence_trace"],
                        res["switch_log"],
                    )
                    main_row["optimizer"] = opt_name
                    main_row["dataset_size_group"] = regime_tag
                    main_row["fitness_mode"] = "ap495_ba495_f01"
                    main_row.update(res["diagnostics"])

                    _upsert_rows(out_csv, [main_row], OPT_KEY_COLS)
                    if ckpt_p.exists():
                        ckpt_p.unlink()
                    done.add(key)

                    print(
                        f"    DONE -> winner={main_row['imb_group']}/{main_row['imb_method']} | "
                        f"BA={main_row['test_balanced_accuracy']*100:.2f}% AP={main_row['test_average_precision']*100:.2f}% "
                        f"Rec+={main_row['test_recall']*100:.2f}% | Alias={main_row['semantic_aliasing_update_pct']:.1f}% "
                        f"TypMis={main_row['type_mismatch_update_pct']:.1f}% Ent={main_row['mean_paradigm_entropy_pct']:.1f}% "
                        f"({main_row['opt_seconds']:.1f}s)",
                        flush=True,
                    )

    return _load_existing_df(out_csv)


# ---------------------------------------------------------------------------
# Statistical Analysis, Diagnostics Summary, Figures (300 DPI) & MD Report
# ---------------------------------------------------------------------------


def _strata_definitions(df: pd.DataFrame) -> List[Tuple[str, pd.DataFrame]]:
    strata: List[Tuple[str, pd.DataFrame]] = [("all_datasets", df)]
    if not df.empty:
        s_small = df[df["dataset"].isin(SMALL_DATASETS)]
        if not s_small.empty:
            strata.append(("small_200eval", s_small))
        s_large = df[df["dataset"].isin(LARGE_DATASETS)]
        if not s_large.empty:
            strata.append(("large_420eval", s_large))
        s_bal = df[df["dataset"].isin(BALANCE_GROUP)]
        if not s_bal.empty:
            strata.append(("data_balance", s_bal))
        s_imb = df[df["dataset"].isin(IMBALANCE_GROUP)]
        if not s_imb.empty:
            strata.append(("data_imbalance", s_imb))
    return strata


def _compute_ablation_tables(
    root: Path, df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    opts = [o for o in ORDERED_OPTIMIZERS if o in set(df["optimizer"])]
    diag_rows: List[Dict[str, Any]] = []
    fr_rows: List[Dict[str, Any]] = []
    nem_rows: List[Dict[str, Any]] = []
    pw_rows: List[Dict[str, Any]] = []

    stat_metrics = [m for m, _ in PCT_METRICS] + [
        "best_fit",
        "semantic_aliasing_update_pct",
        "type_mismatch_update_pct",
        "mean_paradigm_entropy_pct",
    ]

    for stratum, sub_df in _strata_definitions(df):
        key_sets = [
            set(zip(sub_df[sub_df["optimizer"] == o]["dataset"], sub_df[sub_df["optimizer"] == o]["classifier"], sub_df[sub_df["optimizer"] == o]["seed"]))
            for o in opts
        ]
        common = sorted(set.intersection(*key_sets)) if key_sets else []
        for o in opts:
            so = sub_df[sub_df["optimizer"] == o]
            if common:
                so = so.set_index(["dataset", "classifier", "seed"]).loc[common].reset_index()
            diag_rows.append(
                {
                    "Stratum": stratum,
                    "Optimizer": o,
                    "N_Blocks": len(so),
                    "Mean_Evals": round(float(so["n_evals"].mean()), 1),
                    "AP (%)": round(float(so["test_average_precision"].mean() * 100.0), 2),
                    "BA (%)": round(float(so["test_balanced_accuracy"].mean() * 100.0), 2),
                    "Rec+ (%)": round(float(so["test_recall"].mean() * 100.0), 2),
                    "Spec (%)": round(float(so["test_specificity"].mean() * 100.0), 2),
                    "F1 (%)": round(float(so["test_f1"].mean() * 100.0), 2),
                    "MCC (%)": round(float(so["test_mcc"].mean() * 100.0), 2),
                    "CrossMethod_Upd (%)": round(float(so["cross_method_update_pct"].mean()), 2),
                    "Semantic_Alias_Upd (%)": round(float(so["semantic_aliasing_update_pct"].mean()), 2),
                    "Type_Mismatch_Upd (%)": round(float(so["type_mismatch_update_pct"].mean()), 2),
                    "Cross_Waste (%)": round(float(so["cross_method_waste_pct"].mean()), 2),
                    "Alias_L2": round(float(so["aliasing_l2"].mean()), 4),
                    "Mean_Entropy (%)": round(float(so["mean_paradigm_entropy_pct"].mean()), 2),
                    "Final_Entropy (%)": round(float(so["final_paradigm_entropy_pct"].mean()), 2),
                    "Final_Alive (/4)": round(float(so["final_alive_paradigms"].mean()), 2),
                    "Collapse_Rate (%)": round(float(so["collapsed_flag"].astype(float).mean() * 100.0), 1),
                    "Unique_Methods (/8)": round(float(so["unique_methods_explored"].mean()), 2),
                    "Opt_Sec": round(float(so["opt_seconds"].mean()), 1),
                }
            )

        if len(opts) >= 3 and len(common) >= 3:
            k = len(opts)
            n_b = len(common)
            cd = 2.343 * math.sqrt(k * (k + 1) / (6.0 * n_b))
            subs = {o: sub_df[sub_df["optimizer"] == o].set_index(["dataset", "classifier", "seed"]) for o in opts}
            for metric in stat_metrics:
                if not all(metric in subs[o].columns for o in opts):
                    continue
                mat = np.zeros((n_b, k), dtype=float)
                for j, o in enumerate(opts):
                    mat[:, j] = [float(subs[o].loc[key, metric]) for key in common]
                try:
                    _, p_fr = stats.friedmanchisquare(*[mat[:, j] for j in range(k)])
                except Exception:
                    p_fr = 1.0
                fr_rows.append(
                    {"stratum": stratum, "metric": metric, "n_blocks": n_b, "k": k, "p": float(p_fr) if np.isfinite(p_fr) else 1.0}
                )

                if metric in {"test_average_precision", "test_balanced_accuracy", "test_recall", "best_fit", "mean_paradigm_entropy_pct"}:
                    rank_input = mat if metric == "best_fit" else -mat
                    mean_ranks = np.array([stats.rankdata(row) for row in rank_input]).mean(axis=0)
                    for j, o in enumerate(opts):
                        nem_rows.append(
                            {
                                "stratum": stratum,
                                "metric": metric,
                                "optimizer": o,
                                "mean_rank": float(mean_ranks[j]),
                                "n_blocks": n_b,
                                "cd": float(cd),
                            }
                        )

                pairs = [(opts[i], opts[j]) for i in range(k) for j in range(i + 1, k)]
                raw_pw: List[Dict[str, Any]] = []
                pvals: List[float] = []
                scale = 100.0 if metric.startswith("test_") else 1.0
                for oa, ob in pairs:
                    a = np.array([float(subs[oa].loc[key, metric]) * scale for key in common])
                    b = np.array([float(subs[ob].loc[key, metric]) * scale for key in common])
                    pw = _safe_wilcoxon(a, b)
                    pvals.append(pw)
                    raw_pw.append(
                        {
                            "stratum": stratum,
                            "comparison": f"{oa}_vs_{ob}",
                            "metric": metric,
                            "n": n_b,
                            "mean_a": round(float(np.mean(a)), 3),
                            "mean_b": round(float(np.mean(b)), 3),
                            "mean_diff": round(float(np.mean(a - b)), 3),
                            "p_wilcoxon": pw,
                        }
                    )
                for r, ph in zip(raw_pw, _holm_bonferroni(pvals)):
                    r["p_holm"] = ph
                    r["sig_holm"] = bool(ph < 0.05)
                    pw_rows.append(r)

    diag_df = pd.DataFrame(diag_rows)
    fr_df = pd.DataFrame(fr_rows)
    nem_df = pd.DataFrame(nem_rows)
    pw_df = pd.DataFrame(pw_rows)
    diag_df.to_csv(root / "j3_opt_ablation_diagnostics_summary.csv", index=False)
    fr_df.to_csv(root / "j3_opt_ablation_friedman.csv", index=False)
    nem_df.to_csv(root / "j3_opt_ablation_nemenyi.csv", index=False)
    pw_df.to_csv(root / "j3_opt_ablation_pairwise.csv", index=False)
    return diag_df, fr_df, nem_df, pw_df


def _generate_figures(
    fig_dir: Path,
    df: pd.DataFrame,
    diag_df: pd.DataFrame,
    nem_df: pd.DataFrame,
) -> List[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    figs: List[str] = []
    opt_labels = {"pmg_sgo": "PMG-SGO", "std_sgo": "Standard SGO", "optuna_tpe": "Optuna (TPE)"}
    opt_colors = {"pmg_sgo": "#1b9e77", "std_sgo": "#d95f02", "optuna_tpe": "#386cb0"}
    opts = [o for o in ORDERED_OPTIMIZERS if o in set(df["optimizer"])]
    if diag_df.empty:
        return figs

    # Fig 1: Predictive Performance (%) across Strata
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    strata_order = [s for s in ["all_datasets", "small_200eval", "large_420eval", "data_balance", "data_imbalance"] if s in set(diag_df["Stratum"])]
    for ax, col_name, title in [
        (axes[0, 0], "BA (%)", "Balanced Accuracy (%)"),
        (axes[0, 1], "AP (%)", "Average Precision (%)"),
        (axes[1, 0], "Rec+ (%)", "Positive Recall (%)"),
        (axes[1, 1], "F1 (%)", "F1-Score (%)"),
    ]:
        piv = diag_df.pivot(index="Stratum", columns="Optimizer", values=col_name)
        piv = piv.reindex(index=strata_order, columns=opts).rename(columns=opt_labels)
        piv.plot(kind="bar", ax=ax, rot=15, color=[opt_colors[o] for o in opts], width=0.72)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        ax.set_xlabel("")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")
        for cont in ax.containers:
            ax.bar_label(cont, fmt="%.1f", fontsize=7.5, padding=2)
    plt.suptitle("Joint-3 (FS + Imbalance + HPO) Controlled Performance Comparison (%)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = fig_dir / "fig1_joint3_performance_comparison.png"
    plt.savefig(p1, dpi=300)
    plt.close(fig)
    figs.append(p1.name)

    # Fig 2: Dimension / Type Mismatch & Parameter Aliasing Proof
    all_sub = diag_df[diag_df["Stratum"] == "all_datasets"].set_index("Optimizer").reindex(opts)
    if not all_sub.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5))
        alias_cols = ["CrossMethod_Upd (%)", "Semantic_Alias_Upd (%)", "Type_Mismatch_Upd (%)", "Cross_Waste (%)"]
        a_plot = all_sub[alias_cols].rename(
            index=opt_labels,
            columns={
                "CrossMethod_Upd (%)": "Cross-Method Updates",
                "Semantic_Alias_Upd (%)": "Semantic Aliasing",
                "Type_Mismatch_Upd (%)": "Type Mismatch",
                "Cross_Waste (%)": "Wasted Cross Steps",
            },
        )
        a_plot.plot(kind="bar", ax=axes[0], rot=10, color=["#66c2a5", "#fc8d62", "#e78ac3", "#a6d854"], width=0.72)
        axes[0].set_title("Vector Operator Structural Hazards Across Joint-3 (%)", fontsize=10.5, fontweight="bold")
        axes[0].set_ylabel("Percentage of Vector Updates (%)")
        axes[0].set_xlabel("")
        axes[0].set_ylim(0, max(105.0, float(a_plot.max().max()) * 1.15))
        axes[0].grid(axis="y", alpha=0.3)
        axes[0].legend(fontsize=8.5)
        for cont in axes[0].containers:
            axes[0].bar_label(cont, fmt="%.1f", fontsize=8, padding=2)

        ax2 = axes[1]
        x = np.arange(len(opts))
        w = 0.35
        b1 = ax2.bar(x - w / 2, all_sub["Unique_Methods (/8)"].values, width=w, color="#1b9e77", label="Unique Methods Explored (/8)")
        ax2.set_ylabel("Unique Imbalance Methods Explored (max 8)", color="#1b9e77")
        ax2.set_ylim(0, 9.2)
        ax2.set_xticks(x)
        ax2.set_xticklabels([opt_labels[o] for o in opts])
        ax2.grid(axis="y", alpha=0.3)
        ax2_r = ax2.twinx()
        b2 = ax2_r.bar(x + w / 2, all_sub["Alias_L2"].values, width=w, color="#d95f02", label="Mean Aliasing L2 Magnitude")
        ax2_r.set_ylabel("Mean Aliasing Perturbation (L2)", color="#d95f02")
        ax2_r.set_ylim(0, max(0.5, float(all_sub["Alias_L2"].max()) * 1.25))
        ax2.bar_label(b1, fmt="%.2f", fontsize=8.5, padding=2)
        ax2_r.bar_label(b2, fmt="%.3f", fontsize=8.5, padding=2)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)
        axes[1].set_title("Exploration Coverage vs Semantic Aliasing Magnitude", fontsize=10.5, fontweight="bold")

        plt.tight_layout()
        p2 = fig_dir / "fig2_dimension_mismatch_and_aliasing.png"
        plt.savefig(p2, dpi=300)
        plt.close(fig)
        figs.append(p2.name)

    # Fig 3: Premature Paradigm Collapse (Entropy vs Evals + Alive Paradigms + Allocation Shares)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    for ax_i, ds_filter, panel_title in [
        (0, SMALL_DATASETS, "Small Datasets: Paradigm Entropy (%) [200 Evals]"),
        (1, LARGE_DATASETS, "Large Datasets: Paradigm Entropy (%) [420 Evals]"),
    ]:
        ax = axes[ax_i]
        sub_reg = df[df["dataset"].isin(ds_filter)]
        if sub_reg.empty:
            ax.text(0.5, 0.5, "Pending Cohort Data", ha="center", va="center", transform=ax.transAxes, fontsize=10, color="gray")
            ax.set_title(panel_title, fontsize=10, fontweight="bold")
            continue
        eff_max_x = max(60.0, float(sub_reg["n_evals"].max()))
        grid_x = np.linspace(40.0, eff_max_x, 12)
        for o in opts:
            so = sub_reg[sub_reg["optimizer"] == o]
            curves = []
            for _, r in so.iterrows():
                try:
                    pts = np.asarray(json.loads(r["eval_points_trace"]), dtype=float)
                    ent = np.asarray(json.loads(r["paradigm_entropy_trace"]), dtype=float)
                    if len(pts) >= 2 and len(pts) == len(ent):
                        curves.append(np.interp(grid_x, pts, ent))
                except Exception:
                    pass
            if curves:
                mat = np.vstack(curves)
                mean_c = mat.mean(axis=0)
                std_c = mat.std(axis=0)
                ax.plot(grid_x, mean_c, marker="o", linewidth=2.2, label=opt_labels[o], color=opt_colors[o])
                ax.fill_between(grid_x, np.clip(mean_c - std_c, 0, 100), np.clip(mean_c + std_c, 0, 100), alpha=0.14, color=opt_colors[o])
        ax.axhline(50.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.65, label="Collapse Threshold (50%)")
        ax.set_title(panel_title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Evaluations")
        ax.set_ylabel("Normalized Shannon Entropy (%)")
        ax.set_ylim(0, 108)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")

    share_rows = []
    g_order = ["oversampling", "undersampling", "hybrid", "algorithm_level"]
    for o in opts:
        so = df[df["optimizer"] == o]
        agg = {g: [] for g in g_order}
        for s in so["paradigm_eval_shares"].dropna():
            try:
                d = json.loads(s)
                for g in g_order:
                    agg[g].append(float(d.get(g, 0.0)))
            except Exception:
                pass
        share_rows.append({"Optimizer": opt_labels[o], **{g: float(np.mean(agg[g])) if agg[g] else 0.0 for g in g_order}})
    if share_rows:
        sdf = pd.DataFrame(share_rows).set_index("Optimizer")
        sdf.plot(kind="bar", stacked=True, ax=axes[2], rot=12, color=["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3"])
        axes[2].set_title("Evaluation Budget Share by Paradigm (%)", fontsize=10, fontweight="bold")
        axes[2].set_ylabel("Share of Total Evaluations (%)")
        axes[2].set_ylim(0, 108)
        axes[2].grid(axis="y", alpha=0.3)
        axes[2].legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    p3 = fig_dir / "fig3_premature_paradigm_collapse.png"
    plt.savefig(p3, dpi=300)
    plt.close(fig)
    figs.append(p3.name)

    # Fig 4: Regime-Separated Convergence Curves & Nemenyi Average Ranks
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    for ax_i, ds_filter, panel_title in [
        (0, SMALL_DATASETS, "Small Datasets: Convergence (F_AP+BA) [200 Evals]"),
        (1, LARGE_DATASETS, "Large Datasets: Convergence (F_AP+BA) [420 Evals]"),
    ]:
        ax = axes[ax_i]
        sub_reg = df[df["dataset"].isin(ds_filter)]
        if sub_reg.empty:
            ax.text(0.5, 0.5, "Pending Cohort Data", ha="center", va="center", transform=ax.transAxes, fontsize=10, color="gray")
            ax.set_title(panel_title, fontsize=10, fontweight="bold")
            continue
        eff_max_x = max(60.0, float(sub_reg["n_evals"].max()))
        grid_x = np.linspace(40.0, eff_max_x, 12)
        for o in opts:
            so = sub_reg[sub_reg["optimizer"] == o]
            curves = []
            for _, r in so.iterrows():
                try:
                    pts = np.asarray(json.loads(r["eval_points_trace"]), dtype=float)
                    tr = np.asarray(json.loads(r["convergence_trace"]), dtype=float)
                    if len(pts) >= 2 and len(pts) == len(tr):
                        curves.append(np.interp(grid_x, pts, tr))
                except Exception:
                    pass
            if curves:
                mat = np.vstack(curves)
                ax.plot(grid_x, mat.mean(axis=0), marker="o", linewidth=2.2, label=opt_labels[o], color=opt_colors[o])
        ax.set_title(panel_title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Evaluations")
        ax.set_ylabel("Mean Best Loss F_AP+BA")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    if not nem_df.empty:
        nsub = nem_df[(nem_df["stratum"] == "all_datasets") & (nem_df["metric"].isin(["test_average_precision", "test_balanced_accuracy", "test_recall", "best_fit"]))]
        if not nsub.empty:
            cd_val = float(nsub["cd"].iloc[0])
            npiv = nsub.pivot(index="metric", columns="optimizer", values="mean_rank").reindex(columns=opts).rename(columns=opt_labels)
            npiv.plot(kind="bar", ax=axes[2], rot=14, color=[opt_colors[o] for o in opts], width=0.72)
            axes[2].set_title(f"Nemenyi Average Ranks (Lower = Better | CD={cd_val:.3f})", fontsize=10, fontweight="bold")
            axes[2].set_ylabel("Mean Rank (1 = Best)")
            axes[2].set_xlabel("")
            axes[2].set_ylim(0, 3.6)
            axes[2].grid(axis="y", alpha=0.3)
            axes[2].legend(fontsize=8)
            for cont in axes[2].containers:
                axes[2].bar_label(cont, fmt="%.2f", fontsize=7.5, padding=2)
    plt.tight_layout()
    p4 = fig_dir / "fig4_convergence_and_nemenyi_ranks.png"
    plt.savefig(p4, dpi=300)
    plt.close(fig)
    figs.append(p4.name)

    return figs


def analyze_joint3_optimizer_ablation(root_dir: str | Path = ".") -> str:
    """Compute Friedman/Nemenyi/Wilcoxon tests, mechanistic summary, 4 figures, and MD report."""
    root = Path(root_dir)
    res_p = root / "j3_opt_ablation_results.csv"
    if not res_p.exists():
        raise FileNotFoundError(f"{res_p} not found. Run run_joint3_optimizer_ablation() first.")

    df = pd.read_csv(res_p)
    diag_df, fr_df, nem_df, pw_df = _compute_ablation_tables(root, df)
    figs = _generate_figures(root / "figures_joint3_opt_ablation", df, diag_df, nem_df)

    lines: List[str] = [
        "# REPORT_JOINT3_OPTIMIZER_ABLATION — Controlled Joint-3 Comparison (`PMG-SGO` vs `Standard SGO` vs `Optuna TPE`)",
        "",
        "## 1. Experimental Parity Setup",
        "- **Shared Search Space**: Full Joint-3 (`FS [BMAO/Tanh] + 8 Heterogeneous Imbalance Methods + Classifier HPO`) using identical 3-fold CV objective $F_{\\text{AP+BA}} = 0.495(1 - \\text{AP}) + 0.495(1 - \\text{BA}) + 0.01(|m|/p)$.",
        "- **Fair Initial Resolution (5 Agents/Trials per Method)**: `PMG-SGO` (4 active paradigm groups × 5 agents = 20 active + patience-guided backup switching), `Standard SGO` (8 methods × 5 agents = 40 stratified flat agents), and `Optuna TPE` (8 methods × 5 stratified LHS startup trials = 40 before multivariate TPE).",
        "- **Regime-Matched Evaluation Budgets**: Small cohorts (`cleveland`, `statlog`, `hungarian`) = `200` evaluations (`P = 2`); Large cohorts (`cardio`, `framingham`, `brfss`) = `420` evaluations (`T = 10`, `P = 3`).",
        f"- **Completed Experimental Runs**: `{len(df)}` cells across optimizers `{sorted(df['optimizer'].unique().tolist())}`.",
        "",
        "## 2. Hold-Out Performance (%) & Mechanistic Structural Diagnostics",
        "",
        _df_to_markdown(diag_df, float_fmt=".2f"),
        "",
        "## 3. 3-Way Friedman Significance Tests",
        "",
        _df_to_markdown(fr_df, float_fmt=".4e"),
        "",
        "## 4. Nemenyi Mean Ranks",
        "",
        _df_to_markdown(nem_df, float_fmt=".3f"),
        "",
        "## 5. Pairwise Wilcoxon Signed-Rank + Holm-Bonferroni (`%` / raw difference)",
        "",
        _df_to_markdown(pw_df, float_fmt=".4f"),
        "",
        "## 6. Generated Publication Figures (300 DPI)",
        "",
    ]
    for f in figs:
        lines.append(f"- `figures_joint3_opt_ablation/{f}`")

    txt = "\n".join(lines) + "\n"
    (root / "REPORT_JOINT3_OPTIMIZER_ABLATION.md").write_text(txt, encoding="utf-8")
    return txt
