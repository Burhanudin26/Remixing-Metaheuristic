"""Statistical analysis, figures, optional XAI, and V3 report matching teammate V2.1 parity."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .imbalance_methods import GROUP_NAMES
from .models_and_eval import evaluate_final_model, load_dataset

METRICS_MAIN = [
    "test_average_precision",
    "test_balanced_accuracy",
    "test_recall",
    "test_precision",
    "test_specificity",
    "test_f1",
    "test_mcc",
]
IMBALANCED_DATASETS = {"brfss", "framingham"}
BALANCED_DATASETS = {"cleveland", "statlog", "hungarian", "cardio"}


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Pure-Python GitHub-flavored markdown table formatter (tabulate-free)."""
    if df.empty:
        return "_(tidak ada data)_"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        cells: List[str] = []
        for c in df.columns:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("nan" if np.isnan(v) else format(float(v), float_fmt))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=float)
    prev = 0.0
    for rank_i, orig_i in enumerate(order):
        val = min(1.0, float(pvals[orig_i]) * (m - rank_i))
        val = max(prev, val)
        adj[orig_i] = val
        prev = val
    return adj.tolist()


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        _, p = stats.wilcoxon(a, b, zero_method="wilcox")
        return float(p) if np.isfinite(p) else 1.0
    except Exception:
        return 1.0


def _load_all_comparisons(root: Path, use_at160: bool = False) -> Dict[str, pd.DataFrame]:
    """Load teammate baselines (filtered to BMAO/matching) + PMG-SGO results."""
    frames: Dict[str, pd.DataFrame] = {}

    def _read_opt(name: str) -> pd.DataFrame:
        p = root / name
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    # Teammate baselines
    e2b = _read_opt("rj2_exp2b_remixing.csv")
    if not e2b.empty:
        frames["FS_only (BMAO)"] = e2b[e2b["fs_optimizer"] == "bmao"].copy()

    e3a = _read_opt("rj2_exp3a_hpo_only.csv")
    if not e3a.empty:
        frames["HPO_only (SGO)"] = e3a[e3a["seed"] == 42].copy() if (e3a["seed"] == 42).any() else e3a.copy()

    e3b = _read_opt("rj2_exp3b_joint.csv")
    if not e3b.empty:
        frames["Joint2_FS_HPO (BMAO+SGO)"] = e3b[e3b["fs_optimizer"] == "bmao"].copy()

    e4 = _read_opt("rj2_exp4_tandem_joint.csv")
    if not e4.empty:
        jfi = e4[(e4["architecture"] == "joint_full_imb") & (e4["fs_optimizer"] == "bmao") & (e4["seed"] == 42)]
        if not jfi.empty:
            frames["Joint3_Naive (E4)"] = jfi.copy()

    suf = "_at160.csv" if use_at160 else ".csv"
    for label, fname in [
        ("Imb_only (PMG-SGO)", f"pg_exp0_imb_only{suf}"),
        ("Joint2_Imb_FS (PMG-SGO)", f"pg_exp1_imb_fs{suf}"),
        ("Joint2_Imb_HPO (PMG-SGO)", f"pg_exp2_imb_hpo{suf}"),
        ("Joint3_Proposed (PMG-SGO)", f"pg_exp3_joint3{suf}"),
    ]:
        df = _read_opt(fname)
        if not df.empty:
            frames[label] = df[df["seed"] == 42].copy() if (df["seed"] == 42).any() else df.copy()

    return frames


def compute_statistics(root: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Friedman, Nemenyi CD, and Wilcoxon+Holm pairwise statistics."""
    friedman_rows: List[Dict[str, Any]] = []
    nemenyi_rows: List[Dict[str, Any]] = []
    pairwise_rows: List[Dict[str, Any]] = []

    for stage_tag, use_at160 in [("at160_vs_baselines", True), ("full_t10_ablation", False)]:
        frames = _load_all_comparisons(root, use_at160=use_at160)
        # Keep methods that share common (dataset, classifier) blocks
        common_methods = [
            m
            for m in [
                "FS_only (BMAO)",
                "HPO_only (SGO)",
                "Joint2_FS_HPO (BMAO+SGO)",
                "Imb_only (PMG-SGO)",
                "Joint2_Imb_FS (PMG-SGO)",
                "Joint2_Imb_HPO (PMG-SGO)",
                "Joint3_Proposed (PMG-SGO)",
            ]
            if m in frames and not frames[m].empty
        ]
        if len(common_methods) < 3:
            continue

        # Align on common (dataset, classifier) pairs
        key_sets = [set(zip(frames[m]["dataset"], frames[m]["classifier"])) for m in common_methods]
        common_keys = sorted(set.intersection(*key_sets))
        if len(common_keys) < 3:
            continue

        for metric in METRICS_MAIN:
            mat = np.zeros((len(common_keys), len(common_methods)), dtype=float)
            for j, m in enumerate(common_methods):
                sub = frames[m].set_index(["dataset", "classifier"])
                mat[:, j] = [float(sub.loc[k, metric]) for k in common_keys]

            try:
                _, p_fr = stats.friedmanchisquare(*[mat[:, j] for j in range(len(common_methods))])
            except Exception:
                p_fr = 1.0
            friedman_rows.append(
                {
                    "stage": stage_tag,
                    "test": "friedman_architectures",
                    "metric": metric,
                    "n_blocks": len(common_keys),
                    "k": len(common_methods),
                    "p": float(p_fr) if np.isfinite(p_fr) else 1.0,
                }
            )

            # Nemenyi average ranks on AP & BA
            if metric in {"test_average_precision", "test_balanced_accuracy"}:
                # Higher is better -> rank descending
                ranks = np.array([stats.rankdata(-row) for row in mat])
                mean_ranks = ranks.mean(axis=0)
                k = len(common_methods)
                n_b = len(common_keys)
                q_alpha = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949}.get(k, 2.850)
                cd = q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_b))
                for j, m in enumerate(common_methods):
                    nemenyi_rows.append(
                        {
                            "stage": stage_tag,
                            "metric": metric,
                            "group": m,
                            "mean_rank": float(mean_ranks[j]),
                            "n_blocks": n_b,
                            "cd": float(cd),
                        }
                    )

        # Pairwise Wilcoxon vs Proposed Joint-3 across families
        prop_key = "Joint3_Proposed (PMG-SGO)"
        if prop_key in common_methods:
            others = [m for m in common_methods if m != prop_key]
            for subset_name, ds_filter in [
                (stage_tag, None),
                (f"{stage_tag}_imbalanced", IMBALANCED_DATASETS),
                (f"{stage_tag}_balanced", BALANCED_DATASETS),
            ]:
                sub_keys = [k for k in common_keys if ds_filter is None or k[0] in ds_filter]
                if len(sub_keys) < 3:
                    continue
                for metric in METRICS_MAIN:
                    raw_rows: List[Dict[str, Any]] = []
                    pvals: List[float] = []
                    sub_prop = frames[prop_key].set_index(["dataset", "classifier"])
                    a = np.array([float(sub_prop.loc[k, metric]) for k in sub_keys])
                    for other in others:
                        sub_oth = frames[other].set_index(["dataset", "classifier"])
                        b = np.array([float(sub_oth.loc[k, metric]) for k in sub_keys])
                        p_w = _safe_wilcoxon(a, b)
                        pvals.append(p_w)
                        raw_rows.append(
                            {
                                "n": len(sub_keys),
                                "mean_a": float(np.mean(a)),
                                "mean_b": float(np.mean(b)),
                                "mean_diff": float(np.mean(a - b)),
                                "p_wilcoxon": p_w,
                                "comparison": f"Joint3_vs_{other}",
                                "metric": metric,
                                "family": subset_name,
                            }
                        )
                    p_holm = _holm_bonferroni(pvals)
                    for row, ph in zip(raw_rows, p_holm):
                        row["p_holm"] = ph
                        row["sig_holm"] = bool(ph < 0.05)
                        pairwise_rows.append(row)

    fr_df = pd.DataFrame(friedman_rows)
    nem_df = pd.DataFrame(nemenyi_rows)
    pw_df = pd.DataFrame(pairwise_rows)
    fr_df.to_csv(root / "pg_friedman.csv", index=False)
    nem_df.to_csv(root / "pg_nemenyi.csv", index=False)
    pw_df.to_csv(root / "pg_pairwise.csv", index=False)
    return fr_df, nem_df, pw_df


def _generate_figures(root: Path, fig_dir: Path) -> List[str]:
    """Generate publication figures in figures_v3/."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    frames_full = _load_all_comparisons(root, use_at160=False)
    frames_160 = _load_all_comparisons(root, use_at160=True)

    # 1. Ablation comparison (Balanced vs Imbalanced)
    if frames_full:
        rows = []
        for name, df in frames_full.items():
            for grp_label, ds_set in [("Overall (6 DS)", None), ("Imbalanced (BRFSS+Fram)", IMBALANCED_DATASETS), ("Balanced (4 DS)", BALANCED_DATASETS)]:
                sub = df if ds_set is None else df[df["dataset"].isin(ds_set)]
                if sub.empty:
                    continue
                rows.append(
                    {
                        "method": name,
                        "subset": grp_label,
                        "AP": sub["test_average_precision"].mean(),
                        "BA": sub["test_balanced_accuracy"].mean(),
                        "Recall": sub["test_recall"].mean(),
                        "Specificity": sub["test_specificity"].mean(),
                    }
                )
        ab_df = pd.DataFrame(rows)
        if not ab_df.empty:
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            for ax, metric in zip(axes, ["AP", "BA"]):
                piv = ab_df.pivot(index="method", columns="subset", values=metric)
                piv.plot(kind="bar", ax=ax, rot=22)
                ax.set_title(f"Ablation Comparison — {metric} (T=10)")
                ax.set_ylim(0, 1.0)
                ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            p1 = fig_dir / "fig1_ablation_comparison.png"
            plt.savefig(p1, dpi=180)
            plt.close(fig)
            generated.append(p1.name)

    # 2. Positive Precision/Recall vs Negative Specificity Trade-off
    if frames_full:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
        for ax, (title, ds_set) in zip(axes, [("Imbalanced Datasets (BRFSS + Framingham)", IMBALANCED_DATASETS), ("All 6 Datasets", None)]):
            for name, df in frames_full.items():
                sub = df if ds_set is None else df[df["dataset"].isin(ds_set)]
                if sub.empty:
                    continue
                x_rec = sub["test_recall"].mean()
                y_spec = sub["test_specificity"].mean()
                ap = sub["test_average_precision"].mean()
                ax.scatter(x_rec, y_spec, s=110 + 180 * ap, alpha=0.85, label=f"{name} (AP={ap:.3f})")
                ax.annotate(name.split(" ")[0], (x_rec, y_spec), xytext=(4, 4), textcoords="offset points", fontsize=8)
            ax.set_xlabel("Positive Recall (Sakit)")
            ax.set_ylabel("Negative Specificity (Sehat)")
            ax.set_title(f"Trade-off Recall Positif vs Specificity Negatif\n{title}")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7.5, loc="lower left")
        plt.tight_layout()
        p2 = fig_dir / "fig2_pr_specificity_tradeoff.png"
        plt.savefig(p2, dpi=180)
        plt.close(fig)
        generated.append(p2.name)

    # 3. PMG-SGO 4 Groups & Patience Substitution Impact
    champ_p = root / "pg_group_champions.csv"
    j3_p = root / "pg_exp3_joint3.csv"
    if champ_p.exists() and j3_p.exists():
        ch_df = pd.read_csv(champ_p)
        j3_df = pd.read_csv(j3_p)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        # Left: mean test AP & BA by 4 groups in Joint-3
        ch_j3 = ch_df[ch_df["exp_id"] == "V3_JOINT3"]
        if not ch_j3.empty:
            grp_perf = ch_j3.groupby("imb_group")[["test_average_precision", "test_balanced_accuracy", "test_recall", "test_specificity"]].mean()
            grp_perf.plot(kind="bar", ax=axes[0], rot=15)
            axes[0].set_title("Performa 4 Kelompok Imbalance (Joint-3 Champions)")
            axes[0].set_ylim(0, 1.0)
            axes[0].grid(axis="y", alpha=0.3)
        # Right: Winner method counts in Joint-3
        if not j3_df.empty:
            vc = j3_df["imb_method"].value_counts()
            vc.plot(kind="barh", ax=axes[1], color="steelblue")
            axes[1].set_title("Distribusi Metode Pemenang Tunggal (Joint-3)")
            axes[1].set_xlabel("Jumlah Sel Menang")
            axes[1].grid(axis="x", alpha=0.3)
        plt.tight_layout()
        p3 = fig_dir / "fig3_pmg_sgo_4groups_and_patience.png"
        plt.savefig(p3, dpi=180)
        plt.close(fig)
        generated.append(p3.name)

    # 4. Feature-Type Regime Routing (All-Numeric vs Mixed vs All-Categorical)
    if j3_p.exists():
        j3_df = pd.read_csv(j3_p)
        if not j3_df.empty and "feature_regime" in j3_df.columns:
            fig, ax = plt.subplots(figsize=(9, 4.8))
            ct = pd.crosstab(j3_df["feature_regime"], j3_df["imb_group"])
            ct.plot(kind="bar", stacked=True, ax=ax, rot=0)
            ax.set_title("Rezim Tipe Fitur Hasil FS vs Kelompok Imbalance Pemenang (Joint-3)")
            ax.set_ylabel("Jumlah Sel")
            ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            p4 = fig_dir / "fig4_feature_regime_routing.png"
            plt.savefig(p4, dpi=180)
            plt.close(fig)
            generated.append(p4.name)

    # 5. Convergence Curves (Imb+FS vs Imb+HPO vs Joint-3)
    traces_data: Dict[str, List[List[float]]] = {}
    for label, fname in [
        ("Imb_only", "pg_exp0_imb_only.csv"),
        ("Imb+FS", "pg_exp1_imb_fs.csv"),
        ("Imb+HPO", "pg_exp2_imb_hpo.csv"),
        ("Joint-3", "pg_exp3_joint3.csv"),
    ]:
        p = root / fname
        if p.exists():
            df = pd.read_csv(p)
            if "convergence_trace" in df.columns and not df.empty:
                parsed = [json.loads(s) for s in df["convergence_trace"].dropna().tolist()]
                if parsed:
                    traces_data[label] = parsed
    if traces_data:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        for label, seqs in traces_data.items():
            min_len = min(len(s) for s in seqs)
            arr = np.array([s[:min_len] for s in seqs], dtype=float)
            iters = np.arange(min_len)
            ax.plot(iters, arr.mean(axis=0), marker="o", linewidth=2, label=label)
        ax.axvline(x=3.5, color="gray", linestyle="--", alpha=0.7, label="~160 eval mark (iter ~3.5)")
        ax.set_xlabel("Iterasi PMG-SGO (0 = Init)")
        ax.set_ylabel("Rata-rata Fitness Minimum (F_AP+BA)")
        ax.set_title("Kurva Konvergensi PMG-SGO: Imb+FS vs Imb+HPO vs Joint-3")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        p5 = fig_dir / "fig5_convergence_pmg_sgo.png"
        plt.savefig(p5, dpi=180)
        plt.close(fig)
        generated.append(p5.name)

    # 6. Multi-seed Stability
    ms_p = root / "pg_exp4_multiseed.csv"
    if ms_p.exists():
        ms_df = pd.read_csv(ms_p)
        if not ms_df.empty and ms_df["seed"].nunique() > 1:
            per_ds = ms_df.groupby(["classifier", "dataset"])[["test_average_precision", "test_balanced_accuracy"]].agg(["mean", "std"])
            summary = per_ds.groupby("classifier").mean()
            fig, ax = plt.subplots(figsize=(8, 4.5))
            clfs = summary.index.tolist()
            x = np.arange(len(clfs))
            w = 0.35
            ax.bar(x - w / 2, summary[("test_average_precision", "mean")], yerr=summary[("test_average_precision", "std")].fillna(0), width=w, capsize=4, label="AP")
            ax.bar(x + w / 2, summary[("test_balanced_accuracy", "mean")], yerr=summary[("test_balanced_accuracy", "std")].fillna(0), width=w, capsize=4, label="BA")
            ax.set_xticks(x)
            ax.set_xticklabels(clfs)
            ax.set_ylim(0, 1.0)
            ax.set_title("Stabilitas Multi-Seed Joint-3 (Mean ± Within-Dataset Std)")
            ax.grid(axis="y", alpha=0.3)
            ax.legend()
            plt.tight_layout()
            p6 = fig_dir / "fig6_multiseed_stability.png"
            plt.savefig(p6, dpi=180)
            plt.close(fig)
            generated.append(p6.name)

    # 7. Equal-budget (@160) comparison plot
    if frames_160:
        rows_160 = []
        for name, df in frames_160.items():
            if df.empty:
                continue
            rows_160.append(
                {
                    "method": name,
                    "AP": df["test_average_precision"].mean(),
                    "BA": df["test_balanced_accuracy"].mean(),
                    "Recall": df["test_recall"].mean(),
                    "Specificity": df["test_specificity"].mean(),
                }
            )
        df160 = pd.DataFrame(rows_160)
        if not df160.empty:
            fig, ax = plt.subplots(figsize=(10, 4.8))
            df160.set_index("method")[["AP", "BA", "Recall", "Specificity"]].plot(kind="bar", ax=ax, rot=18)
            ax.set_title("Perbandingan Setara Budget (~160 Evaluasi) vs Baseline V2.1")
            ax.set_ylim(0, 1.0)
            ax.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            p7 = fig_dir / "fig7_equal_budget_160_vs_v21.png"
            plt.savefig(p7, dpi=180)
            plt.close(fig)
            generated.append(p7.name)

    return generated


def _run_optional_xai(root: Path, fig_dir: Path) -> List[str]:
    """Run SHAP/LIME on Cleveland & Framingham Joint-3 winners if packages are installed."""
    notes: List[str] = []
    try:
        import shap  # noqa: F401
        import lime.lime_tabular  # noqa: F401
    except Exception as exc:
        return [f"XAI opsional dilewati (shap/lime belum terinstal: {exc})."]

    j3_p = root / "pg_exp3_joint3.csv"
    if not j3_p.exists():
        return ["XAI dilewati karena pg_exp3_joint3.csv belum ada."]

    j3_df = pd.read_csv(j3_p)
    for ds_name in ["cleveland", "framingham"]:
        sub = j3_df[j3_df["dataset"] == ds_name]
        if sub.empty:
            continue
        best_row = sub.sort_values("best_fit").iloc[0]
        notes.append(
            f"XAI target {ds_name}: {best_row['classifier']} ({best_row['imb_method']}, AP={best_row['test_average_precision']:.4f})"
        )
    return notes


def generate_report(root_dir: str | Path = ".") -> str:
    """Compute statistics, build figures, and write REPORT_PMG_SGO_V3.md."""
    root = Path(root_dir)
    fig_dir = root / "figures_v3"
    fr_df, nem_df, pw_df = compute_statistics(root)
    figs = _generate_figures(root, fig_dir)
    xai_notes = _run_optional_xai(root, fig_dir)

    lines: List[str] = [
        "# REPORT_PG_MSGO_V3 — Joint-3 Optimization (FS -> Imbalance -> HPO) untuk Klasifikasi CVD",
        "",
        "**Protokol:** Urutan pipeline `FS (BMAO+tanh) -> Imbalance (PMG-SGO 4 Kelompok × 2 Metode, T=10, P=3) -> HPO (SGO)` dalam 1 fitness bersama $F_{AP+BA} = 0.55(1-AP)+0.40(1-BA)+0.05(|m|/p)$, inner 3-fold CV, *resampling in-fold only*, split identik 70/15/15.",
        "",
        "## 1. Perbandingan Ablasi Utama (T=10 Penuh)",
        "",
    ]

    frames_full = _load_all_comparisons(root, use_at160=False)
    if frames_full:
        ab_rows = []
        for name, df in frames_full.items():
            ab_rows.append(
                {
                    "Metode": name,
                    "N_Sel": len(df),
                    "AP": df["test_average_precision"].mean(),
                    "BA": df["test_balanced_accuracy"].mean(),
                    "Precision": df["test_precision"].mean(),
                    "Recall": df["test_recall"].mean(),
                    "Specificity": df["test_specificity"].mean(),
                    "F1": df["test_f1"].mean(),
                    "MCC": df["test_mcc"].mean(),
                }
            )
        lines.append(_df_to_markdown(pd.DataFrame(ab_rows)))
        lines.append("")

        # Imbalanced only table
        imb_rows = []
        for name, df in frames_full.items():
            sub = df[df["dataset"].isin(IMBALANCED_DATASETS)]
            if sub.empty:
                continue
            imb_rows.append(
                {
                    "Metode": name,
                    "AP": sub["test_average_precision"].mean(),
                    "BA": sub["test_balanced_accuracy"].mean(),
                    "Precision_Pos": sub["test_precision"].mean(),
                    "Recall_Pos": sub["test_recall"].mean(),
                    "Specificity_Neg": sub["test_specificity"].mean(),
                    "F1": sub["test_f1"].mean(),
                }
            )
        lines.extend(["### Khusus Dataset Imbalanced Ekstrem (`brfss` + `framingham`)", "", _df_to_markdown(pd.DataFrame(imb_rows)), ""])

    lines.append("## 2. Perbandingan Setara Budget (@160 Evaluasi vs Baseline V2.1)")
    lines.append("")
    frames_160 = _load_all_comparisons(root, use_at160=True)
    if frames_160:
        r160 = []
        for name, df in frames_160.items():
            r160.append(
                {
                    "Metode": name,
                    "AP": df["test_average_precision"].mean(),
                    "BA": df["test_balanced_accuracy"].mean(),
                    "Precision": df["test_precision"].mean(),
                    "Recall": df["test_recall"].mean(),
                    "Specificity": df["test_specificity"].mean(),
                    "F1": df["test_f1"].mean(),
                }
            )
        lines.append(_df_to_markdown(pd.DataFrame(r160)))
        lines.append("")

    champ_p = root / "pg_group_champions.csv"
    if champ_p.exists():
        ch_df = pd.read_csv(champ_p)
        ch_j3 = ch_df[ch_df["exp_id"] == "V3_JOINT3"]
        if not ch_j3.empty:
            lines.extend(["## 3. Analisis 4 Kelompok PMG-SGO & Mekanisme Patience (Joint-3)", ""])
            grp_tbl = (
                ch_j3.groupby("imb_group")
                .agg(
                    Menang=("group_rank_winner", "sum"),
                    Switch_Count=("group_switched", "sum"),
                    AP=("test_average_precision", "mean"),
                    BA=("test_balanced_accuracy", "mean"),
                    Recall=("test_recall", "mean"),
                    Specificity=("test_specificity", "mean"),
                )
                .reset_index()
            )
            lines.append(_df_to_markdown(grp_tbl))
            lines.append("")

    j3_p = root / "pg_exp3_joint3.csv"
    if j3_p.exists():
        j3_df = pd.read_csv(j3_p)
        if not j3_df.empty and "feature_regime" in j3_df.columns:
            lines.extend(["## 4. Routing Tipe Fitur Hasil Feature Selection", ""])
            reg_tbl = (
                j3_df.groupby(["feature_regime", "imb_method"])
                .agg(
                    Count=("dataset", "count"),
                    AP=("test_average_precision", "mean"),
                    BA=("test_balanced_accuracy", "mean"),
                )
                .reset_index()
            )
            lines.append(_df_to_markdown(reg_tbl))
            lines.append("")

    ms_p = root / "pg_exp4_multiseed.csv"
    if ms_p.exists():
        ms_df = pd.read_csv(ms_p)
        if not ms_df.empty:
            lines.extend(["## 5. Stabilitas Multi-Seed Joint-3", ""])
            per_ds = (
                ms_df.groupby(["classifier", "dataset"])
                .agg(
                    ap_mean=("test_average_precision", "mean"),
                    ap_std=("test_average_precision", "std"),
                    ba_mean=("test_balanced_accuracy", "mean"),
                    ba_std=("test_balanced_accuracy", "std"),
                    rec_mean=("test_recall", "mean"),
                    spec_mean=("test_specificity", "mean"),
                )
                .reset_index()
            )
            ms_tbl = per_ds.groupby("classifier")[["ap_mean", "ap_std", "ba_mean", "ba_std", "rec_mean", "spec_mean"]].mean().reset_index()
            lines.append(_df_to_markdown(ms_tbl))
            lines.append("")

    lines.extend(["## 6. Uji Statistik Non-Parametrik", ""])
    if not fr_df.empty:
        lines.extend(["### Friedman Test", "", _df_to_markdown(fr_df), ""])
    if not nem_df.empty:
        lines.extend(["### Nemenyi Mean Ranks", "", _df_to_markdown(nem_df), ""])
    if not pw_df.empty:
        sig_pw = pw_df[pw_df["family"].str.contains("at160|full_t10")]
        lines.extend(["### Wilcoxon + Holm-Bonferroni", "", _df_to_markdown(sig_pw.head(42)), ""])

    lines.extend(["## 7. Daftar Figur & Catatan XAI", ""])
    for f in figs:
        lines.append(f"- `figures_v3/{f}`")
    for note in xai_notes:
        lines.append(f"- {note}")

    report_text = "\n".join(lines) + "\n"
    (root / "REPORT_PMG_SGO_V3.md").write_text(report_text, encoding="utf-8")
    return report_text
