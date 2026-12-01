"""Controlled Comparison Runner & Statistical Reporter: Baseline BMAO vs Improved BMAO V3.

Evaluates PMG-SGO with Baseline BMAO (`fs_optimizer="bmao"`) vs Improved BMAO V3
(`fs_optimizer="bmao_v3"`) across 10 CVD datasets (6 legacy + 4 new), 6 classifiers,
5 seeds, and 2 FS-active modes (`imb_fs`, `joint3`) under identical V4 budgets and
fitness weights (0.495 / 0.495 / 0.01).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from .models_and_eval import (
    DATASETS6,
    DATASETS10,
    EXEC_ORDER_CLASSIFIERS,
    NEW_DATASETS4,
    load_dataset,
)
from .optimizers import run_pmg_sgo
from .runner import _build_full_row, _done_keys, _load_existing_df, _upsert_rows

V4_WEIGHTS: Tuple[float, float, float] = (0.495, 0.495, 0.01)

SMALL_DATASETS10: List[str] = ["cleveland", "statlog", "hungarian", "spectf", "arrhythmia"]
LARGE_DATASETS10: List[str] = ["cardio", "framingham", "brfss", "myocardial", "heart_2020"]

BALANCE_GROUP10: List[str] = ["cleveland", "statlog", "cardio", "arrhythmia"]
IMBALANCE_GROUP10: List[str] = ["hungarian", "spectf", "myocardial", "framingham", "heart_2020", "brfss"]

SEEDS_5: List[int] = [42, 52, 62, 72, 82]
FS_OPTIMIZERS: Tuple[str, str] = ("bmao", "bmao_v3")
COMP_MODES: List[Tuple[str, str, str]] = [
    ("COMP_IMB_FS", "imb_fs", "v4_joint_imb_fs"),
    ("COMP_JOINT3", "joint3", "v4_joint3_pmg_sgo"),
]
COMP_KEY_COLS: List[str] = ["exp_id", "dataset", "classifier", "fs_optimizer", "seed"]

STAT_METRICS: List[str] = [
    "test_average_precision",
    "test_balanced_accuracy",
    "test_recall",
    "test_specificity",
    "test_f1",
    "test_mcc",
    "n_selected",
    "opt_seconds",
]


def _init_worker() -> None:
    """Enforce single-threaded BLAS/OpenMP and suppress noisy warnings inside each worker."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    os.environ["PYTHONWARNINGS"] = "ignore"
    warnings.filterwarnings("ignore")


def _regime_params(ds_name: str, profile: str) -> Tuple[str, int, int, int, int, int]:
    """Return (size_tag, t_iter, patience, n_per_group, max_evals, snapshot_eval)."""
    if profile == "smoke":
        return "smoke_40eval", 2, 1, 5, 40, 40
    if ds_name in SMALL_DATASETS10:
        return "small_200eval", 6, 2, 5, 200, 160
    return "large_420eval", 10, 3, 5, 420, 160


def _run_single_cell(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """Top-level picklable worker executing one (mode, dataset, clf, fs_opt, seed) cell."""
    _init_worker()
    root = Path(task["root_dir"])
    data_dir = root / "data"
    ckpt_path = Path(task["ckpt_path"])
    ds_name = str(task["dataset"])
    clf_name = str(task["classifier"])
    exp_id = str(task["exp_id"])
    mode = str(task["mode"])
    arch = str(task["arch"])
    fs_opt = str(task["fs_optimizer"])
    seed = int(task["seed"])
    size_tag = str(task["size_tag"])
    t_iter = int(task["t_iter"])
    patience = int(task["patience"])
    n_per_group = int(task["n_per_group"])
    max_evals = int(task["max_evals"])
    snapshot_eval = int(task["snapshot_eval"])

    data = load_dataset(ds_name, data_dir=data_dir)
    res = run_pmg_sgo(
        data=data,
        clf_name=clf_name,
        mode=mode,
        n_groups=4,
        n_per_group=n_per_group,
        t_iter=t_iter,
        patience_limit=patience,
        improve_eps=0.005,
        snapshot_eval=snapshot_eval,
        seed=seed,
        workers=1,
        checkpoint_path=ckpt_path,
        fitness_weights=V4_WEIGHTS,
        max_evals=max_evals,
        fs_optimizer=fs_opt,
    )

    main_row = _build_full_row(
        res["global_champion"],
        data,
        clf_name,
        exp_id,
        arch,
        fs_opt,
        seed,
        res["n_evals"],
        res["opt_seconds"],
        res["convergence_trace"],
        res["switch_log"],
    )
    main_row["dataset_size_group"] = size_tag
    main_row["dataset_balance_group"] = "balance" if ds_name in BALANCE_GROUP10 else "imbalance"
    main_row["dataset_origin"] = "new_4" if ds_name in NEW_DATASETS4 else "old_6"
    main_row["fitness_mode"] = "ap495_ba495_f01"
    main_row["mode"] = mode

    snap_row = _build_full_row(
        res["best_at_160"],
        data,
        clf_name,
        f"{exp_id}_at160",
        f"{arch}_at160",
        fs_opt,
        seed,
        min(snapshot_eval, res["n_evals"]),
        res["opt_seconds"],
        res["convergence_trace"],
        res["switch_log"],
    )
    snap_row["dataset_size_group"] = size_tag
    snap_row["dataset_balance_group"] = main_row["dataset_balance_group"]
    snap_row["dataset_origin"] = main_row["dataset_origin"]
    snap_row["fitness_mode"] = "ap495_ba495_f01"
    snap_row["mode"] = mode

    return main_row, snap_row, str(ckpt_path)


def _profile_grid(profile: str) -> Tuple[List[str], List[str], List[int]]:
    if profile == "smoke":
        return ["spectf", "heart_2020"], ["xgb", "rf"], [42]
    if profile == "fast":
        return list(NEW_DATASETS4), ["xgb", "knn", "cat", "svm", "rf"], [42]
    if profile == "full":
        # Order small datasets before large datasets, and faster classifiers before stack
        ordered_ds = [d for d in SMALL_DATASETS10] + [d for d in LARGE_DATASETS10]
        return ordered_ds, list(EXEC_ORDER_CLASSIFIERS), list(SEEDS_5)
    raise ValueError(f"Unknown profile: {profile}")


def run_bmao_v3_comparison(
    root_dir: str | Path = ".",
    profile: str = "full",
    outer_workers: int = 6,
    resume: bool = True,
) -> pd.DataFrame:
    """Run controlled BMAO vs BMAO V3 comparison with outer process pool & atomic CSV resume."""
    root = Path(root_dir).resolve()
    out_csv = root / "bmao_v3_comp_results.csv"
    out_160_csv = root / "bmao_v3_comp_at160.csv"
    ckpt_dir = root / "bmao_v3_comp_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    datasets, classifiers, seeds = _profile_grid(profile)
    df_existing = _load_existing_df(out_csv) if resume else pd.DataFrame()
    done = _done_keys(df_existing, key_cols=COMP_KEY_COLS)

    snap_key_cols = COMP_KEY_COLS
    tasks: List[Dict[str, Any]] = []
    total_grid = len(datasets) * len(classifiers) * len(seeds) * len(COMP_MODES) * len(FS_OPTIMIZERS)

    for ds_name in datasets:
        size_tag, t_iter, patience, n_per_group, max_evals, snapshot_eval = _regime_params(ds_name, profile)
        for clf_name in classifiers:
            for seed in seeds:
                for exp_id, mode, arch in COMP_MODES:
                    for fs_opt in FS_OPTIMIZERS:
                        key = (exp_id, ds_name, clf_name, fs_opt, int(seed))
                        if key in done:
                            continue
                        ckpt_file = ckpt_dir / f"{exp_id}_{ds_name}_{clf_name}_{fs_opt}_s{seed}.json"
                        tasks.append(
                            {
                                "root_dir": str(root),
                                "exp_id": exp_id,
                                "mode": mode,
                                "arch": arch,
                                "dataset": ds_name,
                                "classifier": clf_name,
                                "fs_optimizer": fs_opt,
                                "seed": int(seed),
                                "size_tag": size_tag,
                                "t_iter": t_iter,
                                "patience": patience,
                                "n_per_group": n_per_group,
                                "max_evals": max_evals,
                                "snapshot_eval": snapshot_eval,
                                "ckpt_path": str(ckpt_file),
                            }
                        )

    print(
        f"[bmao-v3-comp] profile={profile} | grid={total_grid} | already_done={len(done)} | "
        f"pending={len(tasks)} | outer_workers={outer_workers}",
        flush=True,
    )
    if not tasks:
        return _load_existing_df(out_csv)

    t0 = time.perf_counter()
    completed = 0
    if outer_workers <= 1:
        for task in tasks:
            main_row, snap_row, ckpt_str = _run_single_cell(task)
            _upsert_rows(out_csv, [main_row], COMP_KEY_COLS)
            _upsert_rows(out_160_csv, [snap_row], snap_key_cols)
            ckpt_p = Path(ckpt_str)
            if ckpt_p.exists():
                ckpt_p.unlink()
            completed += 1
            print(
                f"  [{completed:4d}/{len(tasks)}] {main_row['mode']:6s} | {main_row['dataset']:10s} | "
                f"{main_row['classifier']:5s} | {main_row['fs_optimizer']:7s} | s={main_row['seed']} | "
                f"AP={main_row['test_average_precision']:.4f} BA={main_row['test_balanced_accuracy']:.4f} "
                f"feats={main_row['n_selected']}/{main_row['n_features_total']} ({main_row['opt_seconds']:.1f}s)",
                flush=True,
            )
    else:
        max_in_flight = max(outer_workers * 2, outer_workers)
        task_iter = iter(tasks)
        with ProcessPoolExecutor(
            max_workers=outer_workers,
            max_tasks_per_child=25,
            initializer=_init_worker,
        ) as pool:
            in_flight = set()
            for _ in range(min(max_in_flight, len(tasks))):
                in_flight.add(pool.submit(_run_single_cell, next(task_iter)))

            while in_flight:
                done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    main_row, snap_row, ckpt_str = fut.result()
                    _upsert_rows(out_csv, [main_row], COMP_KEY_COLS)
                    _upsert_rows(out_160_csv, [snap_row], snap_key_cols)
                    ckpt_p = Path(ckpt_str)
                    if ckpt_p.exists():
                        ckpt_p.unlink()
                    completed += 1
                    if completed <= 20 or completed % 20 == 0 or completed == len(tasks):
                        elapsed = time.perf_counter() - t0
                        rate = completed / max(elapsed, 1e-6)
                        eta_min = (len(tasks) - completed) / max(rate, 1e-9) / 60.0
                        print(
                            f"  [{completed:4d}/{len(tasks)} | {elapsed/60:.1f}m | ETA {eta_min:.1f}m] "
                            f"{main_row['mode']:6s} | {main_row['dataset']:10s} | {main_row['classifier']:5s} | "
                            f"{main_row['fs_optimizer']:7s} | s={main_row['seed']} | "
                            f"AP={main_row['test_average_precision']:.4f} BA={main_row['test_balanced_accuracy']:.4f} "
                            f"feats={main_row['n_selected']}/{main_row['n_features_total']}",
                            flush=True,
                        )
                    nxt = next(task_iter, None)
                    if nxt is not None:
                        in_flight.add(pool.submit(_run_single_cell, nxt))

    return _load_existing_df(out_csv)


# --------------------------------------------------------------------------- statistics & reporting
def _subset_masks(df: pd.DataFrame) -> List[Tuple[str, pd.Series]]:
    return [
        ("All_10", pd.Series(True, index=df.index)),
        ("Balance_4", df["dataset"].isin(BALANCE_GROUP10)),
        ("Imbalance_6", df["dataset"].isin(IMBALANCE_GROUP10)),
        ("Old_6", df["dataset"].isin(DATASETS6)),
        ("New_4", df["dataset"].isin(NEW_DATASETS4)),
    ]


def _block_aggregate(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """Aggregate across seeds per independent (dataset, classifier) block."""
    num_cols = [
        c for c in STAT_METRICS + ["feature_reduction_ratio", "val_ap", "val_ba", "best_fit", "n_features_total"]
        if c in df.columns
    ]
    return df.groupby(list(group_cols), as_index=False)[num_cols].mean()


def _nemenyi_cd(k: int, n_blocks: int, alpha: float = 0.05) -> float:
    """Exact Studentized range critical value / sqrt(2) * sqrt(k*(k+1)/(6*N))."""
    from scipy import stats

    if n_blocks <= 0 or k < 2:
        return math.nan
    try:
        q_alpha = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))
    except Exception:
        q_table = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}
        q_alpha = q_table.get(k, 2.569)
    return float(q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_blocks)))


def _compute_comparison_stats(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from scipy import stats
    from .reporting import _holm_bonferroni, _safe_wilcoxon

    summary_rows: List[Dict[str, Any]] = []
    wilcoxon_rows: List[Dict[str, Any]] = []
    friedman_rows: List[Dict[str, Any]] = []

    for subset_name, mask in _subset_masks(df):
        sub = df[mask].copy()
        if sub.empty:
            continue
        blk = _block_aggregate(sub, ["mode", "fs_optimizer", "dataset", "classifier"])

        for (mode, fs_opt), g in blk.groupby(["mode", "fs_optimizer"]):
            row: Dict[str, Any] = {
                "subset": subset_name,
                "mode": mode,
                "fs_optimizer": fs_opt,
                "n_blocks": int(len(g)),
            }
            for col in STAT_METRICS + ["feature_reduction_ratio", "val_ap", "best_fit"]:
                if col in g.columns:
                    row[f"{col}_mean"] = float(g[col].mean())
                    row[f"{col}_std"] = float(g[col].std(ddof=1)) if len(g) > 1 else 0.0
            summary_rows.append(row)

        # Paired Wilcoxon: bmao_v3 vs bmao within each mode
        for mode in ("imb_fs", "joint3"):
            b_base = blk[(blk["mode"] == mode) & (blk["fs_optimizer"] == "bmao")].set_index(["dataset", "classifier"])
            b_v3 = blk[(blk["mode"] == mode) & (blk["fs_optimizer"] == "bmao_v3")].set_index(["dataset", "classifier"])
            common = sorted(set(b_base.index).intersection(set(b_v3.index)))
            if len(common) < 3:
                continue
            raw_pvals: List[float] = []
            temp_rows: List[Dict[str, Any]] = []
            for metric in STAT_METRICS:
                a = np.array([float(b_v3.loc[k, metric]) for k in common])
                b = np.array([float(b_base.loc[k, metric]) for k in common])
                p_raw = _safe_wilcoxon(a, b)
                raw_pvals.append(p_raw)
                temp_rows.append(
                    {
                        "subset": subset_name,
                        "mode": mode,
                        "metric": metric,
                        "n_blocks": len(common),
                        "bmao_mean": float(np.mean(b)),
                        "bmao_v3_mean": float(np.mean(a)),
                        "delta_v3_minus_base": float(np.mean(a - b)),
                        "wins_v3": int(np.sum(a > b + 1e-12)),
                        "ties": int(np.sum(np.abs(a - b) <= 1e-12)),
                        "losses_v3": int(np.sum(a < b - 1e-12)),
                        "p_raw": p_raw,
                    }
                )
            p_holm = _holm_bonferroni(raw_pvals)
            for tr, ph in zip(temp_rows, p_holm):
                tr["p_holm"] = float(ph)
                tr["sig_005"] = bool(ph < 0.05)
                wilcoxon_rows.append(tr)

        # 4-way Friedman + Nemenyi across (mode, fs_optimizer)
        cfg_order = [("imb_fs", "bmao"), ("imb_fs", "bmao_v3"), ("joint3", "bmao"), ("joint3", "bmao_v3")]
        cfg_frames = {
            f"{m}|{o}": blk[(blk["mode"] == m) & (blk["fs_optimizer"] == o)].set_index(["dataset", "classifier"])
            for m, o in cfg_order
        }
        if all(not f.empty for f in cfg_frames.values()):
            common_4 = sorted(set.intersection(*(set(f.index) for f in cfg_frames.values())))
            if len(common_4) >= 3:
                for metric in STAT_METRICS:
                    mat = np.column_stack(
                        [[float(cfg_frames[f"{m}|{o}"].loc[k, metric]) for k in common_4] for m, o in cfg_order]
                    )
                    try:
                        chi2, p_fr = stats.friedmanchisquare(*[mat[:, j] for j in range(4)])
                    except Exception:
                        chi2, p_fr = 0.0, 1.0
                    # Higher is better for predictive metrics; lower is better for n_selected / opt_seconds
                    higher_better = metric not in {"n_selected", "opt_seconds"}
                    rank_mat = np.array([
                        stats.rankdata(-row if higher_better else row, method="average") for row in mat
                    ])
                    mean_ranks = np.mean(rank_mat, axis=0)
                    cd = _nemenyi_cd(4, len(common_4), alpha=0.05)
                    friedman_rows.append(
                        {
                            "subset": subset_name,
                            "metric": metric,
                            "n_blocks": len(common_4),
                            "chi2": float(chi2) if np.isfinite(chi2) else 0.0,
                            "p_value": float(p_fr) if np.isfinite(p_fr) else 1.0,
                            "nemenyi_cd": cd,
                            "rank_imb_fs_bmao": float(mean_ranks[0]),
                            "rank_imb_fs_bmao_v3": float(mean_ranks[1]),
                            "rank_joint3_bmao": float(mean_ranks[2]),
                            "rank_joint3_bmao_v3": float(mean_ranks[3]),
                        }
                    )

    return pd.DataFrame(summary_rows), pd.DataFrame(wilcoxon_rows), pd.DataFrame(friedman_rows)


def _generate_figures(df: pd.DataFrame, fig_dir: Path) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []
    blk = _block_aggregate(df, ["mode", "fs_optimizer", "dataset", "classifier"])

    # Fig 1: Balance vs Imbalance & Old-6 vs New-4 (Joint-3 AP, BA, Recall, F1, MCC)
    j3 = blk[blk["mode"] == "joint3"].copy()
    if not j3.empty:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
        groups_cfg = [
            ("Balance (4 Datasets)", BALANCE_GROUP10, axes[0, 0]),
            ("Imbalance (6 Datasets)", IMBALANCE_GROUP10, axes[0, 1]),
            ("Legacy (6 Datasets)", DATASETS6, axes[1, 0]),
            ("New (4 Datasets)", NEW_DATASETS4, axes[1, 1]),
        ]
        m_list = [
            ("test_average_precision", "AP"),
            ("test_balanced_accuracy", "BA"),
            ("test_recall", "Recall"),
            ("test_f1", "F1"),
            ("test_mcc", "MCC"),
        ]
        x = np.arange(len(m_list))
        w = 0.36
        for title, ds_set, ax in groups_cfg:
            sub = j3[j3["dataset"].isin(ds_set)]
            b_vals = [float(sub[sub["fs_optimizer"] == "bmao"][m].mean()) for m, _ in m_list]
            v3_vals = [float(sub[sub["fs_optimizer"] == "bmao_v3"][m].mean()) for m, _ in m_list]
            ax.bar(x - w / 2, b_vals, width=w, label="Baseline BMAO", color="#5B7C99")
            ax.bar(x + w / 2, v3_vals, width=w, label="Improved BMAO V3", color="#D95F02")
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl in m_list])
            ax.set_ylim(0, 1.05)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            for xi, (bv, vv) in enumerate(zip(b_vals, v3_vals)):
                ax.text(xi - w / 2, bv + 0.015, f"{bv:.3f}", ha="center", va="bottom", fontsize=7.5)
                ax.text(xi + w / 2, vv + 0.015, f"{vv:.3f}", ha="center", va="bottom", fontsize=7.5)
        axes[0, 0].legend(loc="upper right", fontsize=9)
        fig.suptitle("PMG-SGO Joint-3: Baseline BMAO vs Improved BMAO V3 Across Dataset Regimes", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        p1 = fig_dir / "fig1_bmao_vs_bmaov3_balance_vs_imbalance.png"
        fig.savefig(p1)
        plt.close(fig)
        generated.append(p1.name)

    # Fig 2: Per-Dataset x Classifier Delta Heatmap (BMAO V3 - BMAO on Joint-3)
    if not j3.empty:
        ds_order = [d for d in DATASETS10 if d in set(j3["dataset"])]
        clf_order = [c for c in EXEC_ORDER_CLASSIFIERS if c in set(j3["classifier"])]
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
        for ax, (metric, label) in zip(
            axes,
            [("test_average_precision", "Delta AP (BMAO V3 - BMAO)"), ("test_balanced_accuracy", "Delta BA (BMAO V3 - BMAO)")],
        ):
            piv_b = j3[j3["fs_optimizer"] == "bmao"].pivot(index="dataset", columns="classifier", values=metric).reindex(index=ds_order, columns=clf_order)
            piv_v3 = j3[j3["fs_optimizer"] == "bmao_v3"].pivot(index="dataset", columns="classifier", values=metric).reindex(index=ds_order, columns=clf_order)
            delta = (piv_v3 - piv_b).to_numpy(dtype=float)
            vmax = max(0.05, float(np.nanmax(np.abs(delta))))
            im = ax.imshow(delta, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(np.arange(len(clf_order)))
            ax.set_xticklabels([c.upper() for c in clf_order])
            ax.set_yticks(np.arange(len(ds_order)))
            ax.set_yticklabels(ds_order)
            ax.set_title(label, fontsize=11, fontweight="bold")
            for r in range(len(ds_order)):
                for c in range(len(clf_order)):
                    val = delta[r, c]
                    if np.isfinite(val):
                        ax.text(c, r, f"{val:+.3f}", ha="center", va="center", fontsize=8,
                                color="white" if abs(val) > 0.55 * vmax else "black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle("Per-Dataset & Classifier Improvement Heatmap (Joint-3)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        p2 = fig_dir / "fig2_per_dataset_delta_heatmap.png"
        fig.savefig(p2)
        plt.close(fig)
        generated.append(p2.name)

    # Fig 3: Feature Reduction & Pareto Comparison
    if not blk.empty:
        ds_order = [d for d in DATASETS10 if d in set(blk["dataset"])]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
        j3_ds = j3.groupby(["dataset", "fs_optimizer"], as_index=False)[["feature_reduction_ratio", "test_average_precision", "test_balanced_accuracy", "n_selected"]].mean()
        x = np.arange(len(ds_order))
        w = 0.36
        b_red = [float(j3_ds[(j3_ds["dataset"] == d) & (j3_ds["fs_optimizer"] == "bmao")]["feature_reduction_ratio"].mean()) * 100 for d in ds_order]
        v3_red = [float(j3_ds[(j3_ds["dataset"] == d) & (j3_ds["fs_optimizer"] == "bmao_v3")]["feature_reduction_ratio"].mean()) * 100 for d in ds_order]
        axes[0].bar(x - w / 2, b_red, width=w, label="Baseline BMAO", color="#5B7C99")
        axes[0].bar(x + w / 2, v3_red, width=w, label="Improved BMAO V3", color="#D95F02")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(ds_order, rotation=30, ha="right")
        axes[0].set_ylabel("Feature Reduction (%)")
        axes[0].set_title("Feature Reduction Rate by Dataset (Joint-3)", fontweight="bold")
        axes[0].legend()
        axes[0].grid(axis="y", alpha=0.25)

        for opt_name, col, marker in [("bmao", "#5B7C99", "o"), ("bmao_v3", "#D95F02", "^")]:
            sub = j3_ds[j3_ds["fs_optimizer"] == opt_name]
            axes[1].scatter(
                sub["feature_reduction_ratio"] * 100,
                sub["test_average_precision"],
                s=90, c=col, marker=marker, label=opt_name.upper(), alpha=0.85,
            )
            for _, r in sub.iterrows():
                axes[1].annotate(r["dataset"], (r["feature_reduction_ratio"] * 100, r["test_average_precision"]),
                                 fontsize=7.5, xytext=(4, 3), textcoords="offset points")
        axes[1].set_xlabel("Feature Reduction (%)")
        axes[1].set_ylabel("Test Average Precision (AP)")
        axes[1].set_title("AP vs Feature Reduction Trade-off (Joint-3)", fontweight="bold")
        axes[1].legend()
        axes[1].grid(alpha=0.25)
        fig.tight_layout()
        p3 = fig_dir / "fig3_feature_reduction_pareto.png"
        fig.savefig(p3)
        plt.close(fig)
        generated.append(p3.name)

    # Fig 4: Multi-seed Stability & Convergence Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    j3_raw = df[df["mode"] == "joint3"].copy()
    if not j3_raw.empty:
        seed_std = j3_raw.groupby(["fs_optimizer", "dataset", "classifier"], as_index=False)[["test_average_precision", "test_balanced_accuracy"]].std()
        data_box = [
            seed_std[seed_std["fs_optimizer"] == "bmao"]["test_average_precision"].dropna().to_numpy(),
            seed_std[seed_std["fs_optimizer"] == "bmao_v3"]["test_average_precision"].dropna().to_numpy(),
            seed_std[seed_std["fs_optimizer"] == "bmao"]["test_balanced_accuracy"].dropna().to_numpy(),
            seed_std[seed_std["fs_optimizer"] == "bmao_v3"]["test_balanced_accuracy"].dropna().to_numpy(),
        ]
        if all(len(arr) > 0 for arr in data_box):
            bp = axes[0].boxplot(data_box, patch_artist=True)
            axes[0].set_xticks([1, 2, 3, 4])
            axes[0].set_xticklabels(["BMAO\n(AP std)", "BMAO V3\n(AP std)", "BMAO\n(BA std)", "BMAO V3\n(BA std)"])
            for patch, c in zip(bp["boxes"], ["#5B7C99", "#D95F02", "#5B7C99", "#D95F02"]):
                patch.set_facecolor(c)
                patch.set_alpha(0.75)
        else:
            axes[0].text(0.5, 0.5, "Multi-seed (>=2 seeds)\nrequired for std boxplot", ha="center", va="center")
        axes[0].set_ylabel("Across-Seed Std Dev")
        axes[0].set_title("Multi-Seed Stability (Lower Std = More Stable)", fontweight="bold")
        axes[0].grid(axis="y", alpha=0.25)

        # Normalized convergence traces for large datasets (T=10 -> length 11) and small datasets (length 7)
        for opt_name, col, ls in [("bmao", "#5B7C99", "--"), ("bmao_v3", "#D95F02", "-")]:
            sub = j3_raw[j3_raw["fs_optimizer"] == opt_name]
            traces = []
            for s in sub["convergence_trace"].dropna():
                try:
                    arr = json.loads(s)
                    if len(arr) >= 2:
                        x_norm = np.linspace(0.0, 1.0, len(arr))
                        traces.append(np.interp(np.linspace(0.0, 1.0, 11), x_norm, arr))
                except Exception:
                    pass
            if traces:
                mat = np.vstack(traces)
                mean_tr = np.mean(mat, axis=0)
                se_tr = np.std(mat, axis=0) / np.sqrt(len(mat))
                xs = np.linspace(0, 100, 11)
                axes[1].plot(xs, mean_tr, color=col, linestyle=ls, linewidth=2.2, label=opt_name.upper())
                axes[1].fill_between(xs, mean_tr - se_tr, mean_tr + se_tr, color=col, alpha=0.15)
        axes[1].set_xlabel("Optimization Progress (%)")
        axes[1].set_ylabel("Best Fitness F(AP, BA, Sparsity) (Lower = Better)")
        axes[1].set_title("Average Joint-3 Convergence Trajectory", fontweight="bold")
        axes[1].legend()
        axes[1].grid(alpha=0.25)
    fig.tight_layout()
    p4 = fig_dir / "fig4_multiseed_stability_and_convergence.png"
    fig.savefig(p4)
    plt.close(fig)
    generated.append(p4.name)

    return generated


def generate_bmao_v3_comparison_report(root_dir: str | Path = ".") -> Path:
    """Compute summary tables, statistical tests, 4 figures, and write REPORT_BMAO_V3_COMPARISON.md."""
    from .reporting import _df_to_markdown

    root = Path(root_dir).resolve()
    res_csv = root / "bmao_v3_comp_results.csv"
    if not res_csv.exists():
        raise FileNotFoundError(f"Results CSV not found: {res_csv}")
    df = pd.read_csv(res_csv)

    df_sum, df_wil, df_fri = _compute_comparison_stats(df)
    df_sum.to_csv(root / "bmao_v3_comp_summary.csv", index=False)
    df_wil.to_csv(root / "bmao_v3_comp_wilcoxon.csv", index=False)
    df_fri.to_csv(root / "bmao_v3_comp_friedman.csv", index=False)

    figs = _generate_figures(df, root / "figures_bmao_v3_comp")

    # Build per-dataset summary table (Joint-3 & IMB-FS)
    blk = _block_aggregate(df, ["mode", "fs_optimizer", "dataset", "classifier"])
    ds_rows = []
    for ds in [d for d in DATASETS10 if d in set(df["dataset"])]:
        for mode in ("imb_fs", "joint3"):
            sub_b = blk[(blk["dataset"] == ds) & (blk["mode"] == mode) & (blk["fs_optimizer"] == "bmao")]
            sub_v = blk[(blk["dataset"] == ds) & (blk["mode"] == mode) & (blk["fs_optimizer"] == "bmao_v3")]
            if sub_b.empty or sub_v.empty:
                continue
            ds_rows.append(
                {
                    "dataset": ds,
                    "group": "Balance" if ds in BALANCE_GROUP10 else "Imbalance",
                    "origin": "New-4" if ds in NEW_DATASETS4 else "Old-6",
                    "mode": mode,
                    "AP_BMAO": float(sub_b["test_average_precision"].mean()),
                    "AP_V3": float(sub_v["test_average_precision"].mean()),
                    "dAP": float(sub_v["test_average_precision"].mean() - sub_b["test_average_precision"].mean()),
                    "BA_BMAO": float(sub_b["test_balanced_accuracy"].mean()),
                    "BA_V3": float(sub_v["test_balanced_accuracy"].mean()),
                    "dBA": float(sub_v["test_balanced_accuracy"].mean() - sub_b["test_balanced_accuracy"].mean()),
                    "Rec_BMAO": float(sub_b["test_recall"].mean()),
                    "Rec_V3": float(sub_v["test_recall"].mean()),
                    "Feat_BMAO": float(sub_b["n_selected"].mean()),
                    "Feat_V3": float(sub_v["n_selected"].mean()),
                }
            )
    df_ds_tbl = pd.DataFrame(ds_rows)

    # Compact overall summary view
    sum_view = df_sum[
        [
            "subset", "mode", "fs_optimizer", "n_blocks",
            "test_average_precision_mean", "test_balanced_accuracy_mean",
            "test_recall_mean", "test_specificity_mean", "test_f1_mean", "test_mcc_mean",
            "n_selected_mean", "feature_reduction_ratio_mean", "opt_seconds_mean",
        ]
    ].rename(
        columns={
            "test_average_precision_mean": "AP",
            "test_balanced_accuracy_mean": "BA",
            "test_recall_mean": "Recall",
            "test_specificity_mean": "Spec",
            "test_f1_mean": "F1",
            "test_mcc_mean": "MCC",
            "n_selected_mean": "Avg_Feat",
            "feature_reduction_ratio_mean": "Red_Ratio",
            "opt_seconds_mean": "Sec",
        }
    )

    lines: List[str] = [
        "# REPORT_BMAO_V3_COMPARISON — Baseline BMAO vs Improved BMAO V3 (10 Dataset CVD)",
        "",
        "Laporan ini dihasilkan otomatis oleh `pmg_sgo_src/bmao_v3_comparison.py` dari hasil eksperimen aktual (`bmao_v3_comp_results.csv`). Tidak ada angka yang di-hardcode.",
        "",
        "## 1. Ringkasan Eksekusi & Protokol",
        "",
        f"- **Total Baris Hasil:** `{len(df)}` sel",
        f"- **Dataset ({df['dataset'].nunique()}):** `{', '.join(sorted(df['dataset'].unique()))}`",
        f"- **Dataset Baru (4):** `arrhythmia` (261 fitur, Balance), `myocardial` (107 fitur, Imbalance), `spectf` (44 fitur, minoritas kelas 0 -> `y=1`, Imbalance), `heart_2020` (17 fitur, 5.000 baris stratifikasi, Imbalance)",
        f"- **Klasifier ({df['classifier'].nunique()}):** `{', '.join(sorted(df['classifier'].unique()))}`",
        f"- **Seed ({df['seed'].nunique()}):** `{sorted(df['seed'].unique().tolist())}`",
        "- **Bobot Fitness:** `F = 0.495*(1-AP) + 0.495*(1-BA) + 0.01*(|m|/p)`",
        "- **Anggaran Evaluasi:** `200` evaluasi (`cleveland`, `statlog`, `hungarian`, `spectf`, `arrhythmia`); `420` evaluasi (`cardio`, `framingham`, `brfss`, `myocardial`, `heart_2020`).",
        f"- **Rentang `n_evals` Teramati:** min=`{int(df['n_evals'].min())}`, max=`{int(df['n_evals'].max())}`",
        "",
        "## 2. Ringkasan Perbandingan Keseluruhan (Agregasi Blok Dataset × Klasifier)",
        "",
        _df_to_markdown(sum_view),
        "",
        "## 3. Uji Statistik Berpasangan — Wilcoxon Signed-Rank + Holm-Bonferroni (`BMAO V3` vs `BMAO`)",
        "",
        _df_to_markdown(df_wil),
        "",
        "## 4. Uji 4-Konfigurasi — Friedman & Nemenyi CD (`imb_fs|bmao`, `imb_fs|bmao_v3`, `joint3|bmao`, `joint3|bmao_v3`)",
        "",
        _df_to_markdown(df_fri),
        "",
        "## 5. Rincian Per Dataset (BMAO Baseline vs BMAO V3)",
        "",
        _df_to_markdown(df_ds_tbl),
        "",
        "## 6. Artefak Visualisasi (`figures_bmao_v3_comp/`)",
        "",
    ]
    for fn in figs:
        lines.append(f"- `figures_bmao_v3_comp/{fn}`")

    report_path = root / "REPORT_BMAO_V3_COMPARISON.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled BMAO vs BMAO V3 Comparison on 10 CVD Datasets")
    parser.add_argument("--root-dir", type=str, default=".", help="Repository root directory")
    parser.add_argument("--profile", choices=["smoke", "fast", "full"], default="full")
    parser.add_argument("--outer-workers", type=int, default=6)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()

    if not args.report_only:
        run_bmao_v3_comparison(
            root_dir=args.root_dir,
            profile=args.profile,
            outer_workers=args.outer_workers,
            resume=args.resume,
        )
    report_path = generate_bmao_v3_comparison_report(root_dir=args.root_dir)
    print(f"[bmao-v3-comp] Report written to {report_path}")


if __name__ == "__main__":
    main()
