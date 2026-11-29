"""Controlled V4 runner, Multi-Seed, Full-Scale + XAI, and Paper-V2 reporting for PMG-SGO.

Standardized algorithm name:
  PMG-SGO = Patience-Guided Multi-Group Social Group Optimization
  (Distinct from Naik et al., 2020 Modified Social Group Optimization / MSGO).

Controlled V4 design (over V3):
  1. Final-Project fitness weights: F = 0.495*(1-AP) + 0.495*(1-BA) + 0.01*(|m|/p)
  2. Small datasets (cleveland, statlog, hungarian): max_evals=200, patience=2
  3. Large datasets (cardio, framingham, brfss): t_iter=10, patience=3
  4. Strict statistical separation:
       - Data Balance   : cleveland, statlog, cardio
       - Data Imbalance : brfss, framingham, hungarian
"""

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
from sklearn.model_selection import StratifiedShuffleSplit

from .models_and_eval import (
    EXEC_ORDER_CLASSIFIERS,
    evaluate_final_model,
    load_dataset,
    predict_proba_calibrated,
)
from .optimizers import run_pmg_sgo
from .reporting import _df_to_markdown, _holm_bonferroni, _safe_wilcoxon
from .runner import KEY_COLS, _build_full_row, _done_keys, _load_existing_df, _upsert_rows

V4_WEIGHTS: Tuple[float, float, float] = (0.495, 0.495, 0.01)

SMALL_DATASETS: List[str] = ["cleveland", "statlog", "hungarian"]
LARGE_DATASETS: List[str] = ["cardio", "framingham", "brfss"]

BALANCE_GROUP: List[str] = ["cleveland", "statlog", "cardio"]
IMBALANCE_GROUP: List[str] = ["brfss", "framingham", "hungarian"]

V4_STAGES: List[Tuple[str, str, str, str, str, str]] = [
    ("V4_IMB_ONLY", "imb_only", "v4_imb_only_pmg_sgo", "none", "v4_exp0_imb_only.csv", "v4_exp0_imb_only_at160.csv"),
    ("V4_IMB_FS", "imb_fs", "v4_joint_imb_fs", "bmao", "v4_exp1_imb_fs.csv", "v4_exp1_imb_fs_at160.csv"),
    ("V4_IMB_HPO", "imb_hpo", "v4_joint_imb_hpo", "none", "v4_exp2_imb_hpo.csv", "v4_exp2_imb_hpo_at160.csv"),
    ("V4_JOINT3", "joint3", "v4_joint3_pmg_sgo", "bmao", "v4_exp3_joint3.csv", "v4_exp3_joint3_at160.csv"),
]

METRICS_V4 = [
    "test_average_precision",
    "test_balanced_accuracy",
    "test_precision",
    "test_recall",
    "test_specificity",
    "test_f1",
    "test_mcc",
]

DEFAULT_CARDIO_CANDIDATES: Tuple[str, ...] = (
    "../Final Project/Dataset/kaggle_cardiovascular.csv",
    "data/cardio_train.csv",
    "data/kaggle_cardiovascular.csv",
)


def _dataset_regime_params(ds_name: str) -> Tuple[str, int, int, int | None]:
    """Return (size_tag, t_iter, patience, max_evals) for a dataset under V4."""
    if ds_name in SMALL_DATASETS:
        return "small_200eval", 6, 2, 200
    return "large_T10", 10, 3, None


def _run_v4_group(
    datasets: Sequence[str],
    size_tag: str,
    t_iter: int,
    patience: int,
    n_per_group: int,
    max_evals: int | None,
    snapshot_eval: int,
    root_dir: str | Path = ".",
    workers: int = 8,
    seeds: Sequence[int] = (42,),
    classifiers: Sequence[str] = EXEC_ORDER_CLASSIFIERS,
    stages: Sequence[str] = ("imb_only", "imb_fs", "imb_hpo", "joint3"),
    stage_defs: Sequence[Tuple[str, str, str, str, str, str]] = V4_STAGES,
) -> Dict[str, pd.DataFrame]:
    """Run requested V4 stages with full per-cell CSV & per-iteration JSON resume."""
    root = Path(root_dir)
    ckpt_dir = root / "v4_checkpoints"
    champ_csv = root / "v4_group_champions.csv"
    data_dir = root / "data"

    results: Dict[str, pd.DataFrame] = {}
    active_stages = [s for s in stage_defs if s[1] in set(stages)]

    for exp_id, mode, arch, fs_opt, main_name, snap_name in active_stages:
        out_csv = root / main_name
        out_160_csv = root / snap_name
        df_main = _load_existing_df(out_csv)
        done = _done_keys(df_main)

        total = len(seeds) * len(classifiers) * len(datasets)
        idx = 0
        for seed in seeds:
            for clf_name in classifiers:
                for ds_name in datasets:
                    idx += 1
                    key = (exp_id, ds_name, clf_name, int(seed))
                    if key in done:
                        print(f"[{exp_id}|{size_tag} {idx:2d}/{total}] SKIP (sudah ada): {ds_name} | {clf_name} | seed={seed}")
                        continue

                    eff_tag, eff_t, eff_pat, eff_max_ev = (
                        _dataset_regime_params(ds_name)
                        if size_tag == "auto"
                        else (size_tag, t_iter, patience, max_evals)
                    )
                    print(
                        f"[{exp_id}|{eff_tag} {idx:2d}/{total}] RUN  : {ds_name} | {clf_name} | seed={seed} "
                        f"(weights=0.495/0.495/0.01, max_evals={eff_max_ev or 'T='+str(eff_t)}) ...",
                        flush=True,
                    )
                    data = load_dataset(ds_name, data_dir=data_dir)
                    ckpt_path = ckpt_dir / f"{exp_id}_{ds_name}_{clf_name}_s{seed}.json"

                    res = run_pmg_sgo(
                        data=data,
                        clf_name=clf_name,
                        mode=mode,
                        n_groups=4,
                        n_per_group=n_per_group,
                        t_iter=eff_t,
                        patience_limit=eff_pat,
                        improve_eps=0.005,
                        snapshot_eval=snapshot_eval,
                        seed=int(seed),
                        workers=workers,
                        checkpoint_path=ckpt_path,
                        fitness_weights=V4_WEIGHTS,
                        max_evals=eff_max_ev,
                    )

                    main_row = _build_full_row(
                        res["global_champion"],
                        data,
                        clf_name,
                        exp_id,
                        arch,
                        fs_opt,
                        int(seed),
                        res["n_evals"],
                        res["opt_seconds"],
                        res["convergence_trace"],
                        res["switch_log"],
                    )
                    main_row["dataset_size_group"] = eff_tag
                    main_row["fitness_mode"] = "ap495_ba495_f01"
                    df_main = _upsert_rows(out_csv, [main_row], KEY_COLS)

                    snap_row = _build_full_row(
                        res["best_at_160"],
                        data,
                        clf_name,
                        f"{exp_id}_at160",
                        f"{arch}_at160",
                        fs_opt,
                        int(seed),
                        min(snapshot_eval, res["n_evals"]),
                        res["opt_seconds"],
                        res["convergence_trace"],
                        res["switch_log"],
                    )
                    snap_row["dataset_size_group"] = eff_tag
                    snap_row["fitness_mode"] = "ap495_ba495_f01"
                    _upsert_rows(out_160_csv, [snap_row], KEY_COLS)

                    champ_rows: List[Dict[str, Any]] = []
                    winner_gid = int(res["global_champion"]["group_id"])
                    for gid, ch in res["group_champions"].items():
                        cr = _build_full_row(
                            ch,
                            data,
                            clf_name,
                            exp_id,
                            arch,
                            fs_opt,
                            int(seed),
                            res["n_evals"],
                            res["opt_seconds"],
                            res["convergence_trace"],
                            res["switch_log"],
                        )
                        cr["dataset_size_group"] = eff_tag
                        cr["fitness_mode"] = "ap495_ba495_f01"
                        cr["group_rank_winner"] = int(gid == winner_gid)
                        cr["champion_source"] = ch.get("champion_source", "primary")
                        cr["group_switched"] = bool(ch.get("switched", False))
                        champ_rows.append(cr)
                    _upsert_rows(champ_csv, champ_rows, ["exp_id", "dataset", "classifier", "seed", "imb_group_id"])

                    if ckpt_path.exists():
                        ckpt_path.unlink()

                    print(
                        f"    DONE -> winner={main_row['imb_group']}/{main_row['imb_method']} "
                        f"| evals={main_row['n_evals']} | AP={main_row['test_average_precision']:.4f} "
                        f"BA={main_row['test_balanced_accuracy']:.4f} Rec={main_row['test_recall']:.4f} "
                        f"Spec={main_row['test_specificity']:.4f} ({main_row['opt_seconds']:.1f}s)",
                        flush=True,
                    )
                    done.add(key)

        results[exp_id] = _load_existing_df(out_csv)
    return results


def run_v4_small_datasets(
    root_dir: str | Path = ".",
    workers: int = 8,
    seeds: Sequence[int] = (42,),
    classifiers: Sequence[str] = EXEC_ORDER_CLASSIFIERS,
    stages: Sequence[str] = ("imb_only", "imb_fs", "imb_hpo", "joint3"),
    datasets: Sequence[str] = SMALL_DATASETS,
    max_evals: int = 200,
    t_iter: int = 6,
    patience: int = 2,
    n_per_group: int = 5,
    snapshot_eval: int = 160,
) -> Dict[str, pd.DataFrame]:
    """Run V4 controlled experiments on SMALL datasets (200 evals, P=2, weights 0.495/0.495/0.01)."""
    return _run_v4_group(
        datasets=datasets,
        size_tag="small_200eval",
        t_iter=t_iter,
        patience=patience,
        n_per_group=n_per_group,
        max_evals=max_evals,
        snapshot_eval=snapshot_eval,
        root_dir=root_dir,
        workers=workers,
        seeds=seeds,
        classifiers=classifiers,
        stages=stages,
    )


def run_v4_large_datasets(
    root_dir: str | Path = ".",
    workers: int = 8,
    seeds: Sequence[int] = (42,),
    classifiers: Sequence[str] = EXEC_ORDER_CLASSIFIERS,
    stages: Sequence[str] = ("imb_only", "imb_fs", "imb_hpo", "joint3"),
    datasets: Sequence[str] = LARGE_DATASETS,
    t_iter: int = 10,
    patience: int = 3,
    n_per_group: int = 5,
    snapshot_eval: int = 160,
) -> Dict[str, pd.DataFrame]:
    """Run V4 controlled experiments on LARGE datasets (T=10, P=3, weights 0.495/0.495/0.01)."""
    return _run_v4_group(
        datasets=datasets,
        size_tag="large_T10",
        t_iter=t_iter,
        patience=patience,
        n_per_group=n_per_group,
        max_evals=None,
        snapshot_eval=snapshot_eval,
        root_dir=root_dir,
        workers=workers,
        seeds=seeds,
        classifiers=classifiers,
        stages=stages,
    )


def _preseed_multiseed_from_seed42(
    src_path: Path,
    dst_path: Path,
    exp_id_target: str,
    classifiers: Sequence[str],
    is_at160: bool = False,
) -> None:
    """Copy completed seed=42 rows into multi-seed CSV only where missing."""
    if not src_path.exists():
        return
    src_df = _load_existing_df(src_path)
    if src_df.empty:
        return
    s42 = src_df[(src_df["seed"] == 42) & (src_df["classifier"].isin(list(classifiers)))].copy()
    if s42.empty:
        return
    s42["exp_id"] = f"{exp_id_target}_at160" if is_at160 else exp_id_target
    existing = _load_existing_df(dst_path)
    done = _done_keys(existing)
    to_add = [
        rec
        for rec in s42.to_dict("records")
        if (rec["exp_id"], rec["dataset"], rec["classifier"], int(rec["seed"])) not in done
    ]
    if to_add:
        _upsert_rows(dst_path, to_add, KEY_COLS)


def run_v4_multiseed(
    root_dir: str | Path = ".",
    workers: int = 8,
    seeds: Sequence[int] = (42, 52, 62),
    classifiers: Sequence[str] = ("cat", "stack", "svm"),
    stages: Sequence[str] = ("joint3", "imb_hpo"),
    datasets: Sequence[str] = SMALL_DATASETS + LARGE_DATASETS,
    n_per_group: int = 5,
    snapshot_eval: int = 160,
) -> Dict[str, pd.DataFrame]:
    """Run controlled PMG-SGO V4 multi-seed stability (3 seeds on cat/stack/svm).

    Automatically pre-seeds seed=42 from completed V4 single-seed CSVs so only new
    seeds (52, 62) execute, respecting small (200 eval, P=2) vs large (T=10, P=3).
    """
    root = Path(root_dir)
    ms_defs: List[Tuple[str, str, str, str, str, str, str, str]] = [
        (
            "V4_MS_JOINT3",
            "joint3",
            "v4_joint3_pmg_sgo",
            "bmao",
            "v4_exp4_multiseed_joint3.csv",
            "v4_exp4_multiseed_joint3_at160.csv",
            "v4_exp3_joint3.csv",
            "v4_exp3_joint3_at160.csv",
        ),
        (
            "V4_MS_IMB_HPO",
            "imb_hpo",
            "v4_joint_imb_hpo",
            "none",
            "v4_exp4_multiseed_imb_hpo.csv",
            "v4_exp4_multiseed_imb_hpo_at160.csv",
            "v4_exp2_imb_hpo.csv",
            "v4_exp2_imb_hpo_at160.csv",
        ),
    ]

    selected_defs: List[Tuple[str, str, str, str, str, str]] = []
    for exp_id, mode, arch, fs_opt, dst_main, dst_160, src_main, src_160 in ms_defs:
        if mode not in set(stages):
            continue
        _preseed_multiseed_from_seed42(root / src_main, root / dst_main, exp_id, classifiers, is_at160=False)
        _preseed_multiseed_from_seed42(root / src_160, root / dst_160, exp_id, classifiers, is_at160=True)
        selected_defs.append((exp_id, mode, arch, fs_opt, dst_main, dst_160))

    return _run_v4_group(
        datasets=datasets,
        size_tag="auto",
        t_iter=10,
        patience=3,
        n_per_group=n_per_group,
        max_evals=None,
        snapshot_eval=snapshot_eval,
        root_dir=root_dir,
        workers=workers,
        seeds=seeds,
        classifiers=classifiers,
        stages=stages,
        stage_defs=selected_defs,
    )


def _load_fullscale_raw(
    ds_name: str,
    root: Path,
    cardio_csv_candidates: Sequence[str | Path] = DEFAULT_CARDIO_CANDIDATES,
) -> Tuple[np.ndarray, np.ndarray, List[str], int]:
    """Load raw full-scale feature matrix, target vector, feature names, and raw row count."""
    if ds_name == "cardio":
        feat_cols = [
            "age", "gender", "height", "weight", "ap_hi",
            "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active",
        ]
        for cand in cardio_csv_candidates:
            p = Path(cand)
            if not p.is_absolute():
                p = (root / cand).resolve()
            if p.exists():
                df = pd.read_csv(p, sep=";")
                if df.shape[1] == 1:
                    df = pd.read_csv(p, sep=",")
                if "id" in df.columns:
                    df = df.drop(columns=["id"])
                rows_raw = len(df)
                if df["age"].median() > 200:
                    df["age"] = (df["age"] / 365.25).round().astype(int)
                bp_ok = (
                    df["ap_hi"].between(50, 260)
                    & df["ap_lo"].between(30, 200)
                    & (df["ap_hi"] > df["ap_lo"])
                )
                df = df[bp_ok].drop_duplicates().reset_index(drop=True)
                X = df[feat_cols].to_numpy(dtype=float)
                y = df["cardio"].to_numpy(dtype=int)
                print(f"[FullScale] Loaded {p.name}: raw={rows_raw}, cleaned_unique={len(y)}, pos={y.mean()*100:.2f}%")
                return X, y, feat_cols, len(y)
        print("[FullScale] WARNING: Full Cardio CSV not found; falling back to data/full_cardio.npz (4,240 rows).")
        d = np.load(root / "data" / "full_cardio.npz", allow_pickle=True)
        return d["X"].astype(float), d["y"].astype(int), [str(f) for f in d["features"].tolist()], len(d["y"])

    npz_name = f"full_{ds_name}.npz"
    d = np.load(root / "data" / npz_name, allow_pickle=True)
    X, y = d["X"].astype(float), d["y"].astype(int)
    feats = [str(f) for f in d["features"].tolist()]
    return X, y, feats, len(y)


def _preprocess_split_leakfree(
    X_raw: np.ndarray, y_raw: np.ndarray, features: List[str], name: str, seed: int
) -> Dict[str, Any]:
    """Stratified 70/15/15 split with strictly train-fitted imputation, IQR clipping, and MinMax [0, 1]."""
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=int(seed))
    tr_idx, tmp_idx = next(sss1.split(X_raw, y_raw))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=int(seed))
    va_rel, te_rel = next(sss2.split(X_raw[tmp_idx], y_raw[tmp_idx]))
    va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]

    X_tr = X_raw[tr_idx].copy()
    X_va = X_raw[va_idx].copy()
    X_te = X_raw[te_idx].copy()

    # Train-only median imputation
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for arr in (X_tr, X_va, X_te):
        nan_mask = ~np.isfinite(arr)
        if np.any(nan_mask):
            rows_n, cols_n = np.where(nan_mask)
            arr[rows_n, cols_n] = med[cols_n]

    # Train-only IQR clipping (only on continuous/non-degenerate spread columns)
    q1 = np.percentile(X_tr, 25, axis=0)
    q3 = np.percentile(X_tr, 75, axis=0)
    iqr = q3 - q1
    clip_cols = iqr > 1e-12
    lo = np.where(clip_cols, q1 - 1.5 * iqr, -np.inf)
    hi = np.where(clip_cols, q3 + 1.5 * iqr, np.inf)
    X_tr = np.clip(X_tr, lo, hi)
    X_va = np.clip(X_va, lo, hi)
    X_te = np.clip(X_te, lo, hi)

    # Train-only MinMax scaling
    xmin = X_tr.min(axis=0)
    xspan = X_tr.max(axis=0) - xmin
    xspan = np.where(xspan > 1e-12, xspan, 1.0)
    X_tr = np.clip((X_tr - xmin) / xspan, 0.0, 1.0)
    X_va = np.clip((X_va - xmin) / xspan, 0.0, 1.0)
    X_te = np.clip((X_te - xmin) / xspan, 0.0, 1.0)

    return {
        "name": name,
        "trx": X_tr,
        "tryy": y_raw[tr_idx],
        "vax": X_va,
        "vay": y_raw[va_idx],
        "fte": X_te,
        "yte": y_raw[te_idx],
        "features": features,
    }


def _select_fullscale_configs(df_stage: pd.DataFrame, ds_name: str, top_n: int = 2) -> List[pd.Series]:
    """Select top-N winning rows for a dataset plus fastest GBDT ('cat') if absent."""
    if df_stage.empty:
        return []
    sub = df_stage[df_stage["dataset"] == ds_name].sort_values("test_average_precision", ascending=False)
    chosen: List[pd.Series] = []
    seen_clfs: set[str] = set()
    for _, row in sub.head(top_n).iterrows():
        chosen.append(row)
        seen_clfs.add(str(row["classifier"]))
    if "cat" not in seen_clfs:
        cat_rows = sub[sub["classifier"] == "cat"]
        if not cat_rows.empty:
            chosen.append(cat_rows.iloc[0])
    return chosen


def _compute_shap_vector(
    fitted_model: Any,
    clf_name: str,
    X_tr_sub: np.ndarray,
    X_te_sub: np.ndarray,
    seed: int = 42,
    max_explain: int = 80,
) -> np.ndarray:
    """Compute mean |SHAP| per feature cleanly for both tree and kernel/stacking models."""
    import shap

    rng = np.random.default_rng(seed)
    n_te = len(X_te_sub)
    if n_te > max_explain:
        idx = rng.choice(n_te, size=max_explain, replace=False)
        X_eval = X_te_sub[idx]
    else:
        X_eval = X_te_sub

    def _reduce_vals(sv: Any) -> np.ndarray:
        if hasattr(sv, "values"):
            sv = sv.values
        if isinstance(sv, list):
            arr = np.asarray(sv[1] if len(sv) > 1 else sv[0], dtype=float)
        else:
            arr = np.asarray(sv, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        return np.mean(np.abs(arr), axis=0)

    if clf_name in {"xgb", "cat", "rf"}:
        try:
            explainer = shap.TreeExplainer(fitted_model)
            sv = explainer.shap_values(X_eval)
            return _reduce_vals(sv)
        except Exception:
            pass

    bg_n = min(35, len(X_tr_sub))
    bg = shap.kmeans(X_tr_sub, bg_n) if len(X_tr_sub) > bg_n else X_tr_sub
    predict_pos = lambda X_in: fitted_model.predict_proba(X_in)[:, 1]
    explainer = shap.KernelExplainer(predict_pos, bg)
    sv = explainer.shap_values(X_eval, nsamples=120, silent=True)
    return _reduce_vals(sv)


def _run_clinical_xai_audit(root: Path, fig_dir_paper: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute global SHAP & local LIME audits on V4 winners (cleveland, framingham, brfss)."""
    try:
        import shap  # noqa: F401
        import lime.lime_tabular
    except Exception as exc:
        print(f"[XAI] Dilewati karena shap/lime belum tersedia: {exc}")
        return pd.DataFrame(), pd.DataFrame()

    targets: List[Tuple[str, str, Path]] = [
        ("cleveland", "V4_IMB_HPO", root / "v4_exp2_imb_hpo.csv"),
        ("cleveland", "V4_JOINT3", root / "v4_exp3_joint3.csv"),
        ("framingham", "V4_JOINT3", root / "v4_exp3_joint3.csv"),
        ("brfss", "V4_JOINT3", root / "v4_exp3_joint3.csv"),
    ]

    all_shap: List[pd.DataFrame] = []
    all_lime: List[pd.DataFrame] = []

    for ds_name, stage_name, csv_p in targets:
        if not csv_p.exists():
            continue
        df_s = pd.read_csv(csv_p)
        sub = df_s[df_s["dataset"] == ds_name]
        if sub.empty:
            continue
        best = sub.sort_values("test_average_precision", ascending=False).iloc[0]
        clf_name = str(best["classifier"])

        shap_out = root / f"v4_shap_{ds_name}_{stage_name.lower()}.csv"
        lime_out = root / f"v4_lime_{ds_name}_{stage_name.lower()}.csv"
        if shap_out.exists() and lime_out.exists():
            print(f"[XAI] SKIP (sudah ada): {ds_name} | {stage_name}")
            all_shap.append(pd.read_csv(shap_out))
            all_lime.append(pd.read_csv(lime_out))
            continue

        print(f"[XAI] RUN : {ds_name} | {stage_name} | clf={clf_name} | imb={best['imb_method']} ...", flush=True)
        data = load_dataset(ds_name, root / "data")
        sel_feats = json.loads(best["selected_features"])
        mask = np.array([f in set(sel_feats) for f in data["features"]], dtype=bool)
        hp = json.loads(best["best_params"])
        imb_params = json.loads(best["imb_method_params"])

        res = evaluate_final_model(
            data=data,
            mask=mask,
            clf_name=clf_name,
            hp=hp,
            group_id=int(best["imb_group_id"]),
            method_slot=int(best["imb_method_slot"]),
            u_imb=[0.5, 0.5, 0.5, 0.5],
            seed=42,
            params_override=imb_params,
            return_fitted=True,
        )
        fitted_model = res["_fitted_model"]
        sel_names = res["_sel_names"]
        X_tr_sub = res["_X_tr_sub"]
        X_te_sub = res["_X_te_sub"]
        meta = res["_meta"]

        mean_shap = _compute_shap_vector(fitted_model, clf_name, X_tr_sub, X_te_sub, seed=42)
        shap_df = (
            pd.DataFrame(
                {
                    "dataset": ds_name,
                    "regime": "Balance" if ds_name in BALANCE_GROUP else "Imbalance",
                    "stage": stage_name,
                    "classifier": clf_name,
                    "imb_method": meta["method_name"],
                    "feature": sel_names,
                    "mean_abs_shap": mean_shap,
                }
            )
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )
        shap_df["rank"] = np.arange(1, len(shap_df) + 1)
        shap_df.to_csv(shap_out, index=False)
        all_shap.append(shap_df)

        # Local LIME for 1 TP and 1 FN on test set
        _, y_pred_te = predict_proba_calibrated(
            fitted_model,
            X_te_sub,
            clf_name=clf_name,
            pos_weight=meta["pos_weight"],
            threshold=meta["threshold"],
            prob_temp=meta["prob_temp"],
        )
        y_te = data["yte"]
        tp_idx = np.where((y_te == 1) & (y_pred_te == 1))[0]
        fn_idx = np.where((y_te == 1) & (y_pred_te == 0))[0]
        explainer_lime = lime.lime_tabular.LimeTabularExplainer(
            X_tr_sub,
            feature_names=sel_names,
            class_names=["NoCVD", "CVD"],
            mode="classification",
            random_state=42,
        )
        lime_rows: List[Dict[str, Any]] = []
        for inst_lbl, idx_arr in [("TP", tp_idx), ("FN", fn_idx)]:
            if len(idx_arr) == 0:
                continue
            exp = explainer_lime.explain_instance(
                X_te_sub[int(idx_arr[0])],
                fitted_model.predict_proba,
                num_features=min(8, len(sel_names)),
                num_samples=800,
            )
            for feat_rule, weight in exp.as_list():
                lime_rows.append(
                    {
                        "dataset": ds_name,
                        "stage": stage_name,
                        "classifier": clf_name,
                        "instance": inst_lbl,
                        "feature_rule": feat_rule,
                        "weight": float(weight),
                    }
                )
        lime_df = pd.DataFrame(lime_rows)
        lime_df.to_csv(lime_out, index=False)
        all_lime.append(lime_df)

    # Also save consolidated CSVs
    shap_all_df = pd.concat(all_shap, ignore_index=True) if all_shap else pd.DataFrame()
    lime_all_df = pd.concat(all_lime, ignore_index=True) if all_lime else pd.DataFrame()
    if not shap_all_df.empty:
        shap_all_df.to_csv(root / "v4_shap_summary.csv", index=False)
        _plot_shap_audit(shap_all_df, fig_dir_paper)
    if not lime_all_df.empty:
        lime_all_df.to_csv(root / "v4_lime_summary.csv", index=False)
    return shap_all_df, lime_all_df


def _plot_shap_audit(shap_all_df: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    panels = [("cleveland", "V4_JOINT3"), ("framingham", "V4_JOINT3"), ("brfss", "V4_JOINT3")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    plotted = 0
    for ax, (ds, stg) in zip(axes, panels):
        sub = shap_all_df[(shap_all_df["dataset"] == ds) & (shap_all_df["stage"] == stg)].head(8).iloc[::-1]
        if sub.empty:
            ax.set_visible(False)
            continue
        plotted += 1
        clf = sub["classifier"].iloc[0]
        imb = sub["imb_method"].iloc[0]
        ax.barh(sub["feature"], sub["mean_abs_shap"], color="#1b9e77" if ds in IMBALANCE_GROUP else "#386cb0")
        ax.set_title(f"{ds.title()} ({'Imb' if ds in IMBALANCE_GROUP else 'Bal'})\n{clf} + {imb}", fontsize=9.5)
        ax.set_xlabel("Mean |SHAP|")
        ax.grid(axis="x", alpha=0.3)
    if plotted > 0:
        plt.suptitle("PMG-SGO V4 Clinical Explainability Audit — Global SHAP Top Predictors", fontsize=11.5)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig6_paper_shap_clinical_audit.png", dpi=300)
    plt.close(fig)


def run_v4_fullscale_and_xai(
    root_dir: str | Path = ".",
    seeds: Sequence[int] = (42, 52, 62),
    cardio_csv_candidates: Sequence[str | Path] = DEFAULT_CARDIO_CANDIDATES,
    heavy_train_cap: int = 20000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run PMG-SGO V4 full-scale generalization (Cardio 64k+, Framingham, BRFSS) + SHAP/LIME."""
    root = Path(root_dir)
    out_csv = root / "v4_exp5_fullscale.csv"
    df_existing = _load_existing_df(out_csv)
    done = _done_keys(df_existing)

    stage_sources = [
        ("V4_JOINT3_FULLSCALE", "V4_JOINT3", root / "v4_exp3_joint3.csv"),
        ("V4_IMB_HPO_FULLSCALE", "V4_IMB_HPO", root / "v4_exp2_imb_hpo.csv"),
    ]

    for ds_base in ["cardio", "framingham", "brfss"]:
        X_raw, y_raw, feat_names, n_rows_full = _load_fullscale_raw(ds_base, root, cardio_csv_candidates)
        ds_label = f"{ds_base}_full"

        for exp_id, stage_lbl, src_p in stage_sources:
            if not src_p.exists():
                continue
            df_src = pd.read_csv(src_p)
            cfgs = _select_fullscale_configs(df_src, ds_base, top_n=2)
            for row in cfgs:
                clf_name = str(row["classifier"])
                mask = np.array([f in set(json.loads(row["selected_features"])) for f in feat_names], dtype=bool)
                hp = json.loads(row["best_params"])
                imb_params = json.loads(row["imb_method_params"])
                gid = int(row["imb_group_id"])
                mslot = int(row["imb_method_slot"])

                for seed in seeds:
                    key = (exp_id, ds_label, clf_name, int(seed))
                    if key in done:
                        print(f"[{exp_id}] SKIP (sudah ada): {ds_label} | {clf_name} | seed={seed}")
                        continue

                    print(
                        f"[{exp_id}] RUN : {ds_label} (N={n_rows_full}) | {clf_name} | imb={row['imb_method']} | seed={seed} ...",
                        flush=True,
                    )
                    data_full = _preprocess_split_leakfree(X_raw, y_raw, feat_names, ds_base, seed=int(seed))
                    train_rows_full = len(data_full["tryy"])
                    fit_rows = train_rows_full
                    if clf_name in {"svm", "stack"} and train_rows_full > heavy_train_cap:
                        sss_cap = StratifiedShuffleSplit(
                            n_splits=1, train_size=heavy_train_cap, random_state=int(seed)
                        )
                        cap_idx, _ = next(sss_cap.split(data_full["trx"], data_full["tryy"]))
                        data_full["trx"] = data_full["trx"][cap_idx]
                        data_full["tryy"] = data_full["tryy"][cap_idx]
                        fit_rows = len(data_full["tryy"])

                    res = evaluate_final_model(
                        data=data_full,
                        mask=mask,
                        clf_name=clf_name,
                        hp=hp,
                        group_id=gid,
                        method_slot=mslot,
                        u_imb=[0.5, 0.5, 0.5, 0.5],
                        seed=int(seed),
                        params_override=imb_params,
                    )
                    res.update(
                        {
                            "exp_id": exp_id,
                            "source_stage": stage_lbl,
                            "dataset": ds_label,
                            "base_dataset": ds_base,
                            "regime": "Balance" if ds_base in BALANCE_GROUP else "Imbalance",
                            "classifier": clf_name,
                            "seed": int(seed),
                            "n_rows_full": int(n_rows_full),
                            "train_rows": int(train_rows_full),
                            "fit_rows": int(fit_rows),
                            "architecture": "v4_fullscale_pmg_sgo",
                            "fitness_mode": "ap495_ba495_f01",
                        }
                    )
                    _upsert_rows(out_csv, [res], KEY_COLS)
                    done.add(key)
                    print(
                        f"    DONE -> AP={res['test_average_precision']:.4f} "
                        f"BA={res['test_balanced_accuracy']:.4f} Rec={res['test_recall']:.4f} "
                        f"({res['fit_seconds']:.2f}s)"
                    )

    shap_df, _ = _run_clinical_xai_audit(root, root / "figures_paper_v2")
    return _load_existing_df(out_csv), shap_df


def _load_v4_comparisons(root: Path, use_at160: bool = False) -> Dict[str, pd.DataFrame]:
    """Load V2.1 (BMAO/SGO), V3, and V4 configs on seed=42 for controlled comparisons."""
    frames: Dict[str, pd.DataFrame] = {}

    def _read(fname: str) -> pd.DataFrame:
        p = root / fname
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    e2b = _read("rj2_exp2b_remixing.csv")
    if not e2b.empty:
        frames["V2.1_FS_only"] = e2b[e2b["fs_optimizer"] == "bmao"].copy()

    e3a = _read("rj2_exp3a_hpo_only.csv")
    if not e3a.empty:
        frames["V2.1_HPO_only"] = e3a[e3a["seed"] == 42].copy() if (e3a["seed"] == 42).any() else e3a.copy()

    e3b = _read("rj2_exp3b_joint.csv")
    if not e3b.empty:
        frames["V2.1_Joint2_FS_HPO"] = e3b[e3b["fs_optimizer"] == "bmao"].copy()

    suf = "_at160.csv" if use_at160 else ".csv"
    for label, fname in [
        ("V3_Imb_only", f"pg_exp0_imb_only{suf}"),
        ("V3_Imb_FS", f"pg_exp1_imb_fs{suf}"),
        ("V3_Imb_HPO", f"pg_exp2_imb_hpo{suf}"),
        ("V3_Joint3", f"pg_exp3_joint3{suf}"),
        ("V4_Imb_only", f"v4_exp0_imb_only{suf}"),
        ("V4_Imb_FS", f"v4_exp1_imb_fs{suf}"),
        ("V4_Imb_HPO", f"v4_exp2_imb_hpo{suf}"),
        ("V4_Joint3", f"v4_exp3_joint3{suf}"),
    ]:
        df = _read(fname)
        if not df.empty:
            frames[label] = df[df["seed"] == 42].copy() if (df["seed"] == 42).any() else df.copy()
    return frames


def _compute_separated_stats_for_frames(
    frames: Dict[str, pd.DataFrame],
    ordered_methods: List[str],
    anchors: Sequence[str],
    block_cols: Sequence[str] = ("dataset", "classifier"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Friedman, Nemenyi CD, and Wilcoxon+Holm strictly separated by Balance vs Imbalance."""
    friedman_rows: List[Dict[str, Any]] = []
    nemenyi_rows: List[Dict[str, Any]] = []
    pairwise_rows: List[Dict[str, Any]] = []

    if len(ordered_methods) < 3:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    bcols = list(block_cols)
    for regime_tag, ds_set in [("data_balance", set(BALANCE_GROUP)), ("data_imbalance", set(IMBALANCE_GROUP))]:
        key_sets = [
            set(frames[m][frames[m]["dataset"].isin(ds_set)][bcols].itertuples(index=False, name=None))
            for m in ordered_methods
        ]
        common_keys = sorted(set.intersection(*key_sets)) if key_sets else []
        if len(common_keys) < 3:
            continue

        for metric in METRICS_V4:
            mat = np.zeros((len(common_keys), len(ordered_methods)), dtype=float)
            for j, m in enumerate(ordered_methods):
                sub = frames[m][frames[m]["dataset"].isin(ds_set)].set_index(bcols)
                mat[:, j] = [float(sub.loc[k, metric]) for k in common_keys]

            try:
                _, p_fr = stats.friedmanchisquare(*[mat[:, j] for j in range(len(ordered_methods))])
            except Exception:
                p_fr = 1.0
            friedman_rows.append(
                {
                    "regime_group": regime_tag,
                    "metric": metric,
                    "n_blocks": len(common_keys),
                    "k": len(ordered_methods),
                    "p": float(p_fr) if np.isfinite(p_fr) else 1.0,
                }
            )

            if metric in {"test_average_precision", "test_balanced_accuracy", "test_f1"}:
                ranks = np.array([stats.rankdata(-row) for row in mat])
                mean_ranks = ranks.mean(axis=0)
                k = len(ordered_methods)
                n_b = len(common_keys)
                q_alpha = {3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219}.get(k, 3.219)
                cd = q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_b))
                for j, m in enumerate(ordered_methods):
                    nemenyi_rows.append(
                        {
                            "regime_group": regime_tag,
                            "metric": metric,
                            "method": m,
                            "mean_rank": float(mean_ranks[j]),
                            "n_blocks": n_b,
                            "cd": float(cd),
                        }
                    )

        for anchor in [a for a in anchors if a in ordered_methods]:
            others = [m for m in ordered_methods if m != anchor]
            sub_anchor = frames[anchor][frames[anchor]["dataset"].isin(ds_set)].set_index(bcols)
            for metric in METRICS_V4:
                a = np.array([float(sub_anchor.loc[k, metric]) for k in common_keys])
                raw_rows: List[Dict[str, Any]] = []
                pvals: List[float] = []
                for other in others:
                    sub_oth = frames[other][frames[other]["dataset"].isin(ds_set)].set_index(bcols)
                    b = np.array([float(sub_oth.loc[k, metric]) for k in common_keys])
                    p_w = _safe_wilcoxon(a, b)
                    pvals.append(p_w)
                    raw_rows.append(
                        {
                            "regime_group": regime_tag,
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
                for row, ph in zip(raw_rows, _holm_bonferroni(pvals)):
                    row["p_holm"] = ph
                    row["sig_holm"] = bool(ph < 0.05)
                    pairwise_rows.append(row)

    return pd.DataFrame(friedman_rows), pd.DataFrame(nemenyi_rows), pd.DataFrame(pairwise_rows)


def compute_v4_statistics(root: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Friedman, Nemenyi, and Wilcoxon+Holm SEPARATELY for Balance vs Imbalance."""
    frames = _load_v4_comparisons(root, use_at160=False)
    ordered_methods = [
        m
        for m in [
            "V2.1_FS_only",
            "V2.1_HPO_only",
            "V2.1_Joint2_FS_HPO",
            "V3_Imb_only",
            "V3_Imb_FS",
            "V3_Imb_HPO",
            "V3_Joint3",
            "V4_Imb_only",
            "V4_Imb_FS",
            "V4_Imb_HPO",
            "V4_Joint3",
        ]
        if m in frames and not frames[m].empty
    ]
    fr_df, nem_df, pw_df = _compute_separated_stats_for_frames(
        frames, ordered_methods, anchors=("V4_Joint3", "V4_Imb_HPO"), block_cols=("dataset", "classifier")
    )
    fr_df.to_csv(root / "v4_friedman.csv", index=False)
    nem_df.to_csv(root / "v4_nemenyi.csv", index=False)
    pw_df.to_csv(root / "v4_pairwise.csv", index=False)
    return fr_df, nem_df, pw_df


def _generate_v4_figures(root: Path, fig_dir: Path, frames: Dict[str, pd.DataFrame], dpi: int = 180, prefix: str = "fig") -> List[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []
    if not frames:
        return generated

    # 1. Data Balance vs Data Imbalance side-by-side comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for r_i, (r_title, ds_list) in enumerate([
        ("Data Balance (Cleveland, Statlog, Cardio)", BALANCE_GROUP),
        ("Data Imbalance (BRFSS, Framingham, Hungarian)", IMBALANCE_GROUP),
    ]):
        rows = []
        for name, df in frames.items():
            sub = df[df["dataset"].isin(ds_list)]
            if sub.empty:
                continue
            rows.append(
                {
                    "Config": name,
                    "AP": sub["test_average_precision"].mean(),
                    "BA": sub["test_balanced_accuracy"].mean(),
                    "Recall": sub["test_recall"].mean(),
                    "Specificity": sub["test_specificity"].mean(),
                }
            )
        rdf = pd.DataFrame(rows).set_index("Config")
        if not rdf.empty:
            rdf[["AP", "BA"]].plot(kind="bar", ax=axes[r_i, 0], rot=25)
            axes[r_i, 0].set_title(f"{r_title} — AP & BA")
            axes[r_i, 0].set_ylim(0, 1.0)
            axes[r_i, 0].grid(axis="y", alpha=0.3)

            rdf[["Recall", "Specificity"]].plot(kind="bar", ax=axes[r_i, 1], rot=25)
            axes[r_i, 1].set_title(f"{r_title} — Recall (Pos) vs Specificity (Neg)")
            axes[r_i, 1].set_ylim(0, 1.0)
            axes[r_i, 1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    p1 = fig_dir / f"{prefix}1_v4_balance_vs_imbalance_ablation.png"
    plt.savefig(p1, dpi=dpi)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Trade-off scatter Recall vs Specificity separately for Balance and Imbalance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (r_title, ds_list) in zip(axes, [
        ("Data Balance (Cleveland, Statlog, Cardio)", BALANCE_GROUP),
        ("Data Imbalance (BRFSS, Framingham, Hungarian)", IMBALANCE_GROUP),
    ]):
        for name, df in frames.items():
            sub = df[df["dataset"].isin(ds_list)]
            if sub.empty:
                continue
            x = sub["test_recall"].mean()
            y = sub["test_specificity"].mean()
            ap = sub["test_average_precision"].mean()
            marker = "*" if name.startswith("V4") else ("s" if name.startswith("V3") else "o")
            ax.scatter(x, y, s=160 if name.startswith("V4") else 100, marker=marker, alpha=0.88, label=f"{name} (AP={ap:.3f})")
            ax.annotate(name, (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
        ax.set_xlabel("Positive Recall (Sakit)")
        ax.set_ylabel("Negative Specificity (Sehat)")
        ax.set_title(r_title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    plt.tight_layout()
    p2 = fig_dir / f"{prefix}2_v4_pr_specificity_tradeoff.png"
    plt.savefig(p2, dpi=dpi)
    plt.close(fig)
    generated.append(p2.name)

    # 3. V4 vs V3 Controlled Overfitting Gap & Test AP
    cmp_pairs = [
        ("Imb-Only", "V3_Imb_only", "V4_Imb_only"),
        ("Imb+FS", "V3_Imb_FS", "V4_Imb_FS"),
        ("Imb+HPO", "V3_Imb_HPO", "V4_Imb_HPO"),
        ("Joint-3", "V3_Joint3", "V4_Joint3"),
    ]
    gap_rows = []
    for stage_lbl, k3, k4 in cmp_pairs:
        if k3 in frames and k4 in frames:
            for sz_lbl, ds_list in [("Small (200eval vs 430)", SMALL_DATASETS), ("Large (T=10, g=0.01 vs 0.05)", LARGE_DATASETS)]:
                s3 = frames[k3][frames[k3]["dataset"].isin(ds_list)]
                s4 = frames[k4][frames[k4]["dataset"].isin(ds_list)]
                if s3.empty or s4.empty:
                    continue
                gap_rows.append(
                    {
                        "label": f"{stage_lbl}\n{sz_lbl}",
                        "V3_Test_AP": s3["test_average_precision"].mean(),
                        "V4_Test_AP": s4["test_average_precision"].mean(),
                        "V3_CV_Test_Gap": (s3["val_ap"] - s3["test_average_precision"]).mean(),
                        "V4_CV_Test_Gap": (s4["val_ap"] - s4["test_average_precision"]).mean(),
                    }
                )
    if gap_rows:
        gdf = pd.DataFrame(gap_rows).set_index("label")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        gdf[["V3_Test_AP", "V4_Test_AP"]].plot(kind="bar", ax=axes[0], rot=18)
        axes[0].set_title("PMG-SGO V4 Controlled vs V3 — Test AP (Small vs Large)")
        axes[0].grid(axis="y", alpha=0.3)
        gdf[["V3_CV_Test_Gap", "V4_CV_Test_Gap"]].plot(kind="bar", ax=axes[1], rot=18, color=["#d95f02", "#1b9e77"])
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_title("PMG-SGO V4 Controlled vs V3 — Overfitting Gap (cvAP - testAP)")
        axes[1].grid(axis="y", alpha=0.3)
        plt.tight_layout()
        p3 = fig_dir / f"{prefix}3_v4_vs_v3_overfitting_gap.png"
        plt.savefig(p3, dpi=dpi)
        plt.close(fig)
        generated.append(p3.name)

    # 4. 4-Group Winners separately for Data Balance vs Data Imbalance (V4_JOINT3)
    if "V4_Joint3" in frames:
        j4 = frames["V4_Joint3"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, (r_title, ds_list) in zip(axes, [
            ("Data Balance (Cleveland, Statlog, Cardio)", BALANCE_GROUP),
            ("Data Imbalance (BRFSS, Framingham, Hungarian)", IMBALANCE_GROUP),
        ]):
            sub = j4[j4["dataset"].isin(ds_list)]
            if not sub.empty:
                ct = pd.crosstab(sub["dataset"], sub["imb_group"])
                ct.plot(kind="bar", stacked=True, ax=ax, rot=0)
            ax.set_title(f"Pemenang 4 Kelompok PMG-SGO V4 Joint-3 — {r_title}")
            ax.set_ylabel("Jumlah Klasifier (dari 6)")
            ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        p4 = fig_dir / f"{prefix}4_v4_4groups_balance_vs_imbalance.png"
        plt.savefig(p4, dpi=dpi)
        plt.close(fig)
        generated.append(p4.name)

    # 5. Per-dataset AP summary across all methods
    ds_order = BALANCE_GROUP + IMBALANCE_GROUP
    ds_rows = []
    for ds in ds_order:
        r: Dict[str, Any] = {"dataset": ds}
        for name, df in frames.items():
            sub = df[df["dataset"] == ds]
            r[name] = sub["test_average_precision"].mean() if not sub.empty else np.nan
        ds_rows.append(r)
    hm_df = pd.DataFrame(ds_rows).set_index("dataset")
    if not hm_df.empty:
        fig, ax = plt.subplots(figsize=(12, 4.8))
        im = ax.imshow(hm_df.values, aspect="auto", cmap="YlGnBu")
        ax.set_yticks(np.arange(len(hm_df.index)))
        ax.set_yticklabels([f"{d} ({'Bal' if d in BALANCE_GROUP else 'Imb'})" for d in hm_df.index])
        ax.set_xticks(np.arange(len(hm_df.columns)))
        ax.set_xticklabels(hm_df.columns, rotation=28, ha="right", fontsize=8.5)
        for i in range(hm_df.shape[0]):
            for j in range(hm_df.shape[1]):
                val = hm_df.values[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7.5, color="black")
        fig.colorbar(im, ax=ax, label="Mean Test AP")
        ax.set_title("PMG-SGO: Perbandingan Test AP per Dataset (Balance vs Imbalance)")
        plt.tight_layout()
        p5 = fig_dir / f"{prefix}5_v4_per_dataset_heatmap.png"
        plt.savefig(p5, dpi=dpi)
        plt.close(fig)
        generated.append(p5.name)

    return generated


def _build_group_summary_table(frames: Dict[str, pd.DataFrame], ds_list: Sequence[str], include_runtime: bool = False) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for name, df in frames.items():
        sub = df[df["dataset"].isin(ds_list)]
        if sub.empty:
            continue
        sec_col = next((c for c in ["opt_seconds", "elapsed_sec", "time_sec"] if c in sub.columns), None)
        row: Dict[str, Any] = {
            "Metode": name,
            "N_Sel": len(sub),
            "AP": sub["test_average_precision"].mean(),
            "BA": sub["test_balanced_accuracy"].mean(),
            "Recall": sub["test_recall"].mean(),
            "F1": sub["test_f1"].mean(),
            "MCC": sub["test_mcc"].mean(),
            "Precision": sub["test_precision"].mean(),
            "Specificity": sub["test_specificity"].mean(),
            "Avg_Fitur": sub["n_selected"].mean(),
            "Red_%": 100.0 * sub["feature_reduction_ratio"].mean() if "feature_reduction_ratio" in sub.columns else np.nan,
            "Gap_cvAP_testAP": (sub["val_ap"] - sub["test_average_precision"]).mean() if "val_ap" in sub.columns else np.nan,
        }
        if include_runtime:
            row["Avg_Eval"] = sub["n_evals"].mean() if "n_evals" in sub.columns else np.nan
            row["Avg_Time_s"] = sub[sec_col].mean() if sec_col else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def generate_v4_report(root_dir: str | Path = ".") -> str:
    """Compute separated Balance/Imbalance statistics, figures, and REPORT_PMG_SGO_V4.md."""
    root = Path(root_dir)
    fig_dir = root / "figures_v4"
    frames = _load_v4_comparisons(root, use_at160=False)
    fr_df, nem_df, pw_df = compute_v4_statistics(root)
    figs = _generate_v4_figures(root, fig_dir, frames, dpi=180, prefix="fig")

    lines: List[str] = [
        "# REPORT_PMG_SGO_V4 — PMG-SGO Terkontrol (`AP 0.495 / BA 0.495 / Fitur 0.01`, Budget Adaptif)",
        "",
        "**Algoritma Usulan:** **PMG-SGO** (*Patience-Guided Multi-Group Social Group Optimization*) — kerangka multi-kelompok dengan pergantian cadangan adaptif berbasis *Patience* terintegrasi langsung di dalamnya *(berbeda dari MSGO Naik et al., 2020)*.",
        "",
        "**Perubahan Terkontrol V4 vs V3:**",
        "- Bobot fitness disamakan dengan `Final Project`: $F = 0.495(1-AP) + 0.495(1-BA) + 0.01(|m|/p)$.",
        "- Dataset Kecil (`cleveland`, `statlog`, `hungarian`): hard budget **`200` evaluasi**, `Patience = 2`.",
        "- Dataset Besar (`cardio`, `framingham`, `brfss`): penuh **`T = 10` iterasi**, `Patience = 3`.",
        "- **Pemisahan Statistik Ketat**: **Data Balance** (`cleveland, statlog, cardio`) vs **Data Imbalance** (`brfss, framingham, hungarian`).",
        "",
        "## 1A. Hasil Terpisah — DATA BALANCE (`cleveland`, `statlog`, `cardio`)",
        "",
        _df_to_markdown(_build_group_summary_table(frames, BALANCE_GROUP)),
        "",
        "## 1B. Hasil Terpisah — DATA IMBALANCE (`brfss`, `framingham`, `hungarian`)",
        "",
        _df_to_markdown(_build_group_summary_table(frames, IMBALANCE_GROUP)),
        "",
        "## 2. Perbandingan Terkontrol V4 vs V3 per Ukuran Dataset (`Small 200eval` vs `Large T=10`)",
        "",
    ]

    cmp_rows = []
    for stage_lbl, k3, k4 in [("Imb-Only", "V3_Imb_only", "V4_Imb_only"), ("Imb+FS", "V3_Imb_FS", "V4_Imb_FS"), ("Imb+HPO", "V3_Imb_HPO", "V4_Imb_HPO"), ("Joint-3", "V3_Joint3", "V4_Joint3")]:
        if k3 in frames and k4 in frames:
            for sz_lbl, ds_list in [("Small (clev/stat/hung)", SMALL_DATASETS), ("Large (card/fram/brfss)", LARGE_DATASETS)]:
                s3 = frames[k3][frames[k3]["dataset"].isin(ds_list)]
                s4 = frames[k4][frames[k4]["dataset"].isin(ds_list)]
                if s3.empty or s4.empty:
                    continue
                cmp_rows.append(
                    {
                        "Tahap": stage_lbl,
                        "Grup_Ukuran": sz_lbl,
                        "V3_AP": s3["test_average_precision"].mean(),
                        "V4_AP": s4["test_average_precision"].mean(),
                        "Delta_AP": s4["test_average_precision"].mean() - s3["test_average_precision"].mean(),
                        "V3_BA": s3["test_balanced_accuracy"].mean(),
                        "V4_BA": s4["test_balanced_accuracy"].mean(),
                        "Delta_BA": s4["test_balanced_accuracy"].mean() - s3["test_balanced_accuracy"].mean(),
                        "V3_GapAP": (s3["val_ap"] - s3["test_average_precision"]).mean(),
                        "V4_GapAP": (s4["val_ap"] - s4["test_average_precision"]).mean(),
                        "V3_Fitur": s3["n_selected"].mean(),
                        "V4_Fitur": s4["n_selected"].mean(),
                    }
                )
    lines.append(_df_to_markdown(pd.DataFrame(cmp_rows)))
    lines.append("")

    ds_rows = []
    for ds in BALANCE_GROUP + IMBALANCE_GROUP:
        grp_lbl = "Balance" if ds in BALANCE_GROUP else "Imbalance"
        for k in ["V2.1_HPO_only", "V2.1_Joint2_FS_HPO", "V4_Imb_only", "V4_Imb_FS", "V4_Imb_HPO", "V4_Joint3"]:
            if k not in frames:
                continue
            sub = frames[k][frames[k]["dataset"] == ds]
            if sub.empty:
                continue
            ds_rows.append(
                {
                    "Dataset": ds,
                    "Kelompok": grp_lbl,
                    "Metode": k,
                    "AP": sub["test_average_precision"].mean(),
                    "BA": sub["test_balanced_accuracy"].mean(),
                    "Precision": sub["test_precision"].mean(),
                    "Recall": sub["test_recall"].mean(),
                    "Specificity": sub["test_specificity"].mean(),
                    "Avg_Fitur": sub["n_selected"].mean(),
                }
            )
    lines.extend(["## 3. Rincian Per Dataset (V4 vs V2.1)", "", _df_to_markdown(pd.DataFrame(ds_rows)), ""])

    if "V4_Joint3" in frames:
        j4 = frames["V4_Joint3"]
        lines.extend(["## 4. Pemenang Kelompok Imbalance & Metode pada PMG-SGO V4 Joint-3", ""])
        for r_lbl, ds_list in [("Data Balance", BALANCE_GROUP), ("Data Imbalance", IMBALANCE_GROUP)]:
            sub = j4[j4["dataset"].isin(ds_list)]
            if sub.empty:
                continue
            grp_tbl = (
                sub.groupby(["imb_group", "imb_method"])
                .agg(
                    Menang=("dataset", "count"),
                    AP=("test_average_precision", "mean"),
                    BA=("test_balanced_accuracy", "mean"),
                    Recall=("test_recall", "mean"),
                    Specificity=("test_specificity", "mean"),
                )
                .reset_index()
            )
            lines.extend([f"### {r_lbl}", "", _df_to_markdown(grp_tbl), ""])

    lines.extend(["## 5. Uji Statistik Non-Parametrik Terpisah (Data Balance vs Data Imbalance)", ""])
    if not fr_df.empty:
        lines.extend(["### Friedman Test", "", _df_to_markdown(fr_df), ""])
    if not nem_df.empty:
        lines.extend(["### Nemenyi Mean Ranks (AP, BA, F1)", "", _df_to_markdown(nem_df), ""])
    if not pw_df.empty:
        sig_or_main = pw_df[pw_df["metric"].isin(["test_average_precision", "test_balanced_accuracy", "test_recall", "test_specificity"])]
        lines.extend(["### Wilcoxon + Holm-Bonferroni", "", _df_to_markdown(sig_or_main), ""])

    lines.extend(["## 6. Figur", ""])
    for f in figs:
        lines.append(f"- `figures_v4/{f}`")

    txt = "\n".join(lines) + "\n"
    (root / "REPORT_PMG_SGO_V4.md").write_text(txt, encoding="utf-8")
    return txt


def _load_multiseed_frames(root: Path) -> Dict[str, pd.DataFrame]:
    """Load 3-seed (42, 52, 62) frames on overlapping classifiers (cat, stack, svm)."""
    target_clfs = {"cat", "stack", "svm"}
    target_seeds = {42, 52, 62}
    ms_frames: Dict[str, pd.DataFrame] = {}

    r3c = root / "rj2_exp3c_multiseed.csv"
    if r3c.exists():
        d = pd.read_csv(r3c)
        d = d[(d["fs_optimizer"] == "bmao") & (d["classifier"].isin(target_clfs)) & (d["seed"].isin(target_seeds))].copy()
        if not d.empty:
            ms_frames["V2.1_BMAO_Joint2"] = d

    for label, fname in [
        ("V3_PMG_SGO_Joint3", "pg_exp4_multiseed.csv"),
        ("V4_PMG_SGO_ImbHPO", "v4_exp4_multiseed_imb_hpo.csv"),
        ("V4_PMG_SGO_Joint3", "v4_exp4_multiseed_joint3.csv"),
    ]:
        p = root / fname
        if p.exists():
            d = pd.read_csv(p)
            d = d[(d["classifier"].isin(target_clfs)) & (d["seed"].isin(target_seeds))].copy()
            if not d.empty:
                ms_frames[label] = d
    return ms_frames


def _summarize_multiseed_within_ds(df: pd.DataFrame, ds_set: Sequence[str] | None = None) -> pd.DataFrame:
    sub = df if ds_set is None else df[df["dataset"].isin(ds_set)]
    if sub.empty:
        return pd.DataFrame()
    per_ds = (
        sub.groupby(["classifier", "dataset"])
        .agg(
            ap_mean=("test_average_precision", "mean"),
            ap_sd=("test_average_precision", "std"),
            ba_mean=("test_balanced_accuracy", "mean"),
            ba_sd=("test_balanced_accuracy", "std"),
            rec_mean=("test_recall", "mean"),
            rec_sd=("test_recall", "std"),
            f1_mean=("test_f1", "mean"),
            mcc_mean=("test_mcc", "mean"),
        )
        .reset_index()
    )
    return per_ds


def _generate_paper_v2_figures(
    root: Path,
    fig_dir: Path,
    frames: Dict[str, pd.DataFrame],
    frames_160: Dict[str, pd.DataFrame],
    ms_frames: Dict[str, pd.DataFrame],
    shap_df: pd.DataFrame,
) -> List[str]:
    """Generate 300 DPI publication-quality figures for Paper V2 in figures_paper_v2/."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    # Fig 1: Data Balance vs Data Imbalance side-by-side
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
    for r_i, (r_title, ds_list) in enumerate([
        ("Data Balance (Cleveland, Statlog, Cardio)", BALANCE_GROUP),
        ("Data Imbalance (BRFSS, Framingham, Hungarian)", IMBALANCE_GROUP),
    ]):
        tbl = _build_group_summary_table(frames, ds_list).set_index("Metode")
        if not tbl.empty:
            tbl[["AP", "BA"]].plot(kind="bar", ax=axes[r_i, 0], rot=25, color=["#1b9e77", "#386cb0"])
            axes[r_i, 0].set_title(f"{r_title} — Test AP & BA")
            axes[r_i, 0].set_ylim(0, 1.0)
            axes[r_i, 0].grid(axis="y", alpha=0.3)
            tbl[["Recall", "Specificity"]].plot(kind="bar", ax=axes[r_i, 1], rot=25, color=["#e7298a", "#7570b3"])
            axes[r_i, 1].set_title(f"{r_title} — Recall (Pos) vs Specificity (Neg)")
            axes[r_i, 1].set_ylim(0, 1.0)
            axes[r_i, 1].grid(axis="y", alpha=0.3)
    plt.suptitle("PMG-SGO Framework: Balanced vs Imbalanced CVD Cohorts", fontsize=12.5)
    plt.tight_layout()
    p1 = fig_dir / "fig1_paper_balance_vs_imbalance.png"
    plt.savefig(p1, dpi=300)
    plt.close(fig)
    generated.append(p1.name)

    # Fig 2: Controlled V3 -> V4 Overfitting Gap & AP (Small 200eval vs Large T=10)
    gap_rows = []
    for stage_lbl, k3, k4 in [("Imb-Only", "V3_Imb_only", "V4_Imb_only"), ("Imb+FS", "V3_Imb_FS", "V4_Imb_FS"), ("Imb+HPO", "V3_Imb_HPO", "V4_Imb_HPO"), ("Joint-3", "V3_Joint3", "V4_Joint3")]:
        if k3 in frames and k4 in frames:
            for sz_lbl, ds_list in [("Small (200eval)", SMALL_DATASETS), ("Large (T=10, g=0.01)", LARGE_DATASETS)]:
                s3 = frames[k3][frames[k3]["dataset"].isin(ds_list)]
                s4 = frames[k4][frames[k4]["dataset"].isin(ds_list)]
                if not s3.empty and not s4.empty:
                    gap_rows.append(
                        {
                            "label": f"{stage_lbl}\n{sz_lbl}",
                            "V3_AP": s3["test_average_precision"].mean(),
                            "V4_AP": s4["test_average_precision"].mean(),
                            "V3_Gap": (s3["val_ap"] - s3["test_average_precision"]).mean(),
                            "V4_Gap": (s4["val_ap"] - s4["test_average_precision"]).mean(),
                        }
                    )
    if gap_rows:
        gdf = pd.DataFrame(gap_rows).set_index("label")
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
        gdf[["V3_AP", "V4_AP"]].plot(kind="bar", ax=axes[0], rot=18, color=["#d95f02", "#1b9e77"])
        axes[0].set_title("PMG-SGO Controlled V4 vs V3 — Mean Test AP")
        axes[0].grid(axis="y", alpha=0.3)
        gdf[["V3_Gap", "V4_Gap"]].plot(kind="bar", ax=axes[1], rot=18, color=["#d95f02", "#1b9e77"])
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_title("Overfitting Gap Reduction (CV AP - Test AP)")
        axes[1].grid(axis="y", alpha=0.3)
        plt.tight_layout()
        p2 = fig_dir / "fig2_paper_v3_vs_v4_controlled_gap.png"
        plt.savefig(p2, dpi=300)
        plt.close(fig)
        generated.append(p2.name)

    # Fig 3: Budget Parity (@160) & Runtime Comparison
    parity_rows = []
    for lbl, src_map, key in [
        ("V2.1_HPO(160)", frames, "V2.1_HPO_only"),
        ("V2.1_Joint2(160)", frames, "V2.1_Joint2_FS_HPO"),
        ("V4_ImbHPO(@160)", frames_160, "V4_Imb_HPO"),
        ("V4_ImbHPO(Full)", frames, "V4_Imb_HPO"),
        ("V4_Joint3(@160)", frames_160, "V4_Joint3"),
        ("V4_Joint3(Full)", frames, "V4_Joint3"),
    ]:
        if key not in src_map:
            continue
        df = src_map[key]
        for reg, ds_list in [("Balance", BALANCE_GROUP), ("Imbalance", IMBALANCE_GROUP)]:
            sub = df[df["dataset"].isin(ds_list)]
            sec_col = "opt_seconds" if "opt_seconds" in sub.columns else "elapsed_sec"
            parity_rows.append(
                {
                    "Config": lbl,
                    "Regime": reg,
                    "AP": sub["test_average_precision"].mean(),
                    "BA": sub["test_balanced_accuracy"].mean(),
                    "Time_s": sub[sec_col].mean() if sec_col in sub.columns else np.nan,
                }
            )
    if parity_rows:
        pdf = pd.DataFrame(parity_rows)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
        for ax, (reg, val_col, title) in zip(
            axes,
            [
                ("Balance", "AP", "Data Balance — AP (@160 vs Full)"),
                ("Imbalance", "BA", "Data Imbalance — BA (@160 vs Full)"),
                ("Imbalance", "Time_s", "Data Imbalance — Runtime / Cell (s)"),
            ],
        ):
            sub = pdf[pdf["Regime"] == reg].set_index("Config")[val_col]
            sub.plot(kind="bar", ax=ax, rot=24, color="#386cb0" if val_col != "Time_s" else "#7570b3")
            ax.set_title(title, fontsize=10)
            ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        p3 = fig_dir / "fig3_paper_budget_parity_160_runtime.png"
        plt.savefig(p3, dpi=300)
        plt.close(fig)
        generated.append(p3.name)

    # Fig 4: PMG-SGO 4-Group Winners & Patience Backup Impact
    champ_p = root / "v4_group_champions.csv"
    if "V4_Joint3" in frames and champ_p.exists():
        j4 = frames["V4_Joint3"]
        ch4 = pd.read_csv(champ_p)
        ch4_j3 = ch4[ch4["exp_id"] == "V4_JOINT3"]
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
        reg_rows = []
        for reg_lbl, ds_list in [("Data Balance", BALANCE_GROUP), ("Data Imbalance", IMBALANCE_GROUP)]:
            sub = j4[j4["dataset"].isin(ds_list)]
            vc = sub["imb_group"].value_counts()
            for g in ["undersampling", "algorithm_level", "hybrid", "oversampling"]:
                reg_rows.append({"Regime": reg_lbl, "Group": g, "Wins": int(vc.get(g, 0))})
        rdf = pd.DataFrame(reg_rows).pivot(index="Group", columns="Regime", values="Wins")
        rdf.plot(kind="bar", ax=axes[0], rot=15, color=["#386cb0", "#1b9e77"])
        axes[0].set_title("PMG-SGO V4 Joint-3: Distribusi Pemenang 4 Kelompok")
        axes[0].set_ylabel("Jumlah Sel Menang (dari 18/Rezim)")
        axes[0].grid(axis="y", alpha=0.3)

        if not ch4_j3.empty and "champion_source" in ch4_j3.columns:
            ct = pd.crosstab(ch4_j3["imb_group"], ch4_j3["champion_source"])
            ct.plot(kind="bar", stacked=True, ax=axes[1], rot=15)
            axes[1].set_title("Audit Patience Substitution (Primary vs Backup vs Archive)")
            axes[1].set_ylabel("Jumlah Kelompok (dari 36 Sel)")
            axes[1].grid(axis="y", alpha=0.3)
        plt.tight_layout()
        p4 = fig_dir / "fig4_paper_pmgsgo_4groups_patience.png"
        plt.savefig(p4, dpi=300)
        plt.close(fig)
        generated.append(p4.name)

    # Fig 5: Multi-seed stability (only if V4 multi-seed exists)
    if any(k.startswith("V4_") for k in ms_frames):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
        for ax, (r_title, ds_list) in zip(axes, [("Data Balance (3 Seeds)", BALANCE_GROUP), ("Data Imbalance (3 Seeds)", IMBALANCE_GROUP)]):
            labels, ap_m, ap_s, ba_m, ba_s = [], [], [], [], []
            for k, df in ms_frames.items():
                pds = _summarize_multiseed_within_ds(df, ds_list)
                if pds.empty:
                    continue
                labels.append(k)
                ap_m.append(pds["ap_mean"].mean())
                ap_s.append(pds["ap_sd"].fillna(0).mean())
                ba_m.append(pds["ba_mean"].mean())
                ba_s.append(pds["ba_sd"].fillna(0).mean())
            if labels:
                x = np.arange(len(labels))
                w = 0.35
                ax.bar(x - w / 2, ap_m, yerr=ap_s, width=w, capsize=4, label="Test AP", color="#1b9e77")
                ax.bar(x + w / 2, ba_m, yerr=ba_s, width=w, capsize=4, label="Test BA", color="#386cb0")
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
                ax.set_ylim(0, 1.0)
                ax.set_title(r_title)
                ax.grid(axis="y", alpha=0.3)
                ax.legend()
        plt.suptitle("Stabilitas Multi-Seed (Mean ± Within-Dataset SD, Seeds 42/52/62)", fontsize=12)
        plt.tight_layout()
        p5 = fig_dir / "fig5_paper_multiseed_stability.png"
        plt.savefig(p5, dpi=300)
        plt.close(fig)
        generated.append(p5.name)

    # Fig 6: SHAP audit if computed
    if not shap_df.empty:
        _plot_shap_audit(shap_df, fig_dir)
        if (fig_dir / "fig6_paper_shap_clinical_audit.png").exists():
            generated.append("fig6_paper_shap_clinical_audit.png")

    return generated


def generate_paper_v2_report(root_dir: str | Path = ".") -> str:
    """Build unified Paper-V2 markdown report & figures aligning V2.1, V3, and V4 under PMG-SGO."""
    root = Path(root_dir)
    fig_dir = root / "figures_paper_v2"
    frames = _load_v4_comparisons(root, use_at160=False)
    frames_160 = _load_v4_comparisons(root, use_at160=True)
    fr_df, nem_df, pw_df = compute_v4_statistics(root)
    ms_frames = _load_multiseed_frames(root)
    shap_p = root / "v4_shap_summary.csv"
    shap_df = pd.read_csv(shap_p) if shap_p.exists() else pd.DataFrame()

    figs = _generate_paper_v2_figures(root, fig_dir, frames, frames_160, ms_frames, shap_df)

    lines: List[str] = [
        "# REPORT_PMG_SGO_PAPER_V2 — Integrasi Terpadu Protokol V2.1, V3, dan V4 (PMG-SGO)",
        "",
        "**Identitas Metode Usulan:** **PMG-SGO** (*Patience-Guided Multi-Group Social Group Optimization*), yakni pengembangan SGO dengan 4 kelompok sosial paralel, pasangan perwakilan utama–cadangan, arsip anti-regresi (`primary_archive`), *feature-type-aware routing*, serta pergantian berbasis *Patience* yang terintegrasi penuh di dalam satu siklus optimasi (dibedakan secara eksplisit dari *Modified SGO / MSGO*, Naik et al. 2020).",
        "- **Feature Selection terkunci pada pemenang V2.1**: `BMAO + tanh` (`FS -> Imbalance -> HPO` dalam 1 fitness bersama).",
        "- **Pemisahan Rezim Statistik**: **Data Balance** (`cleveland, statlog, cardio`) vs **Data Imbalance** (`brfss, framingham, hungarian`).",
        "",
        "## 1. Perbandingan Ablasi Utama (V2.1 vs V3 vs V4) — Terpisah Balance vs Imbalance",
        "",
        "### 1A. DATA BALANCE (`cleveland`, `statlog`, `cardio` — 18 Sel/Metode)",
        "",
        _df_to_markdown(_build_group_summary_table(frames, BALANCE_GROUP, include_runtime=True)),
        "",
        "### 1B. DATA IMBALANCE (`brfss`, `framingham`, `hungarian` — 18 Sel/Metode)",
        "",
        _df_to_markdown(_build_group_summary_table(frames, IMBALANCE_GROUP, include_runtime=True)),
        "",
        "## 2. Diagnostik Terkontrol V3 → V4 per Ukuran Dataset (`Small 200eval` vs `Large T=10`)",
        "",
    ]

    cmp_rows = []
    for stage_lbl, k3, k4 in [("Imb-Only", "V3_Imb_only", "V4_Imb_only"), ("Imb+FS", "V3_Imb_FS", "V4_Imb_FS"), ("Imb+HPO", "V3_Imb_HPO", "V4_Imb_HPO"), ("Joint-3", "V3_Joint3", "V4_Joint3")]:
        if k3 in frames and k4 in frames:
            for sz_lbl, ds_list in [("Small (200eval vs 430)", SMALL_DATASETS), ("Large (T=10, g=0.01 vs 0.05)", LARGE_DATASETS)]:
                s3 = frames[k3][frames[k3]["dataset"].isin(ds_list)]
                s4 = frames[k4][frames[k4]["dataset"].isin(ds_list)]
                if not s3.empty and not s4.empty:
                    cmp_rows.append(
                        {
                            "Tahap": stage_lbl,
                            "Grup_Ukuran": sz_lbl,
                            "V3_AP": s3["test_average_precision"].mean(),
                            "V4_AP": s4["test_average_precision"].mean(),
                            "Delta_AP": s4["test_average_precision"].mean() - s3["test_average_precision"].mean(),
                            "V3_BA": s3["test_balanced_accuracy"].mean(),
                            "V4_BA": s4["test_balanced_accuracy"].mean(),
                            "Delta_BA": s4["test_balanced_accuracy"].mean() - s3["test_balanced_accuracy"].mean(),
                            "V3_GapAP": (s3["val_ap"] - s3["test_average_precision"]).mean(),
                            "V4_GapAP": (s4["val_ap"] - s4["test_average_precision"]).mean(),
                            "V3_Fitur": s3["n_selected"].mean(),
                            "V4_Fitur": s4["n_selected"].mean(),
                        }
                    )
    lines.extend([_df_to_markdown(pd.DataFrame(cmp_rows)), ""])

    # Section 3: Equal-Budget Parity @160 evals & Runtime
    lines.extend(["## 3. Audit Budget Parity (`@160 Evaluasi` vs Full) & Efisiensi Waktu Komputasi", ""])
    parity_rows = []
    for reg_lbl, ds_list in [("Balance", BALANCE_GROUP), ("Imbalance", IMBALANCE_GROUP)]:
        for lbl, src_map, key in [
            ("V2.1_HPO_only (160)", frames, "V2.1_HPO_only"),
            ("V2.1_Joint2_FS_HPO (160)", frames, "V2.1_Joint2_FS_HPO"),
            ("V3_Imb_only (@160)", frames_160, "V3_Imb_only"),
            ("V3_Imb_HPO (@160)", frames_160, "V3_Imb_HPO"),
            ("V3_Joint3 (@160)", frames_160, "V3_Joint3"),
            ("V4_Imb_only (@160)", frames_160, "V4_Imb_only"),
            ("V4_Imb_only (Full)", frames, "V4_Imb_only"),
            ("V4_Imb_HPO (@160)", frames_160, "V4_Imb_HPO"),
            ("V4_Imb_HPO (Full)", frames, "V4_Imb_HPO"),
            ("V4_Joint3 (@160)", frames_160, "V4_Joint3"),
            ("V4_Joint3 (Full)", frames, "V4_Joint3"),
        ]:
            if key not in src_map or src_map[key].empty:
                continue
            sub = src_map[key][src_map[key]["dataset"].isin(ds_list)]
            sec_col = "opt_seconds" if "opt_seconds" in sub.columns else "elapsed_sec"
            parity_rows.append(
                {
                    "Rezim": reg_lbl,
                    "Konfigurasi": lbl,
                    "Avg_Eval": sub["n_evals"].mean() if "n_evals" in sub.columns else np.nan,
                    "AP": sub["test_average_precision"].mean(),
                    "BA": sub["test_balanced_accuracy"].mean(),
                    "Recall": sub["test_recall"].mean(),
                    "F1": sub["test_f1"].mean(),
                    "MCC": sub["test_mcc"].mean(),
                    "Avg_Time_s": sub[sec_col].mean() if sec_col in sub.columns else np.nan,
                }
            )
    lines.extend([_df_to_markdown(pd.DataFrame(parity_rows)), ""])

    # Section 4: Failure rate & 4-Group Patience audit
    lines.extend(["## 4. Audit Keandalan (`0% Failure Rate`) & Dinamika 4 Kelompok PMG-SGO", ""])
    lines.append("- **V2.1 `joint_full_imb` (`rj2_exp4_tandem_joint.csv`)**: mengalami kegagalan *sampling-strategy infeasibility* pada **22/81 sel (27,2%)**.")
    lines.append("- **PMG-SGO (`V3` + `V4`)**: **0% kegagalan (seluruh tahap V3 & V4: `Imb_only`, `Imb_FS`, `Imb_HPO`, `Joint-3` berjalan tanpa error)** berkat *bounded feasibility guards*, *feature-type-aware routing*, dan *constant-feature fallback*.")
    lines.append("")
    if "V4_Joint3" in frames:
        j4 = frames["V4_Joint3"]
        for reg_lbl, ds_list in [("Data Balance", BALANCE_GROUP), ("Data Imbalance", IMBALANCE_GROUP)]:
            sub = j4[j4["dataset"].isin(ds_list)]
            grp_tbl = (
                sub.groupby(["imb_group", "imb_method"])
                .agg(
                    Menang=("dataset", "count"),
                    AP=("test_average_precision", "mean"),
                    BA=("test_balanced_accuracy", "mean"),
                    Recall=("test_recall", "mean"),
                    Specificity=("test_specificity", "mean"),
                )
                .reset_index()
            )
            lines.extend([f"### Pemenang `V4_Joint3` — {reg_lbl}", "", _df_to_markdown(grp_tbl), ""])

    champ_p = root / "v4_group_champions.csv"
    if champ_p.exists():
        ch4 = pd.read_csv(champ_p)
        ch4_j3 = ch4[ch4["exp_id"] == "V4_JOINT3"]
        if not ch4_j3.empty and "champion_source" in ch4_j3.columns:
            sw_tbl = (
                pd.crosstab(ch4_j3["imb_group"], ch4_j3["champion_source"])
                .reset_index()
            )
            lines.extend(["### Audit Sumber Juara Kelompok (`Patience` Backup vs `Primary Archive` pada V4 Joint-3)", "", _df_to_markdown(sw_tbl), ""])

    # Section 5: Non-parametric stats
    lines.extend(["## 5. Uji Statistik Non-Parametrik Terpisah (Data Balance vs Data Imbalance)", ""])
    if not fr_df.empty:
        lines.extend(["### Friedman Test", "", _df_to_markdown(fr_df), ""])
    if not nem_df.empty:
        lines.extend(["### Nemenyi Mean Ranks (`AP`, `BA`, `F1`)", "", _df_to_markdown(nem_df), ""])
    if not pw_df.empty:
        sig_pw = pw_df[pw_df["p_wilcoxon"] < 0.05]
        lines.extend(["### Kontras Pairwise Wilcoxon + Holm (`p_wilcoxon < 0.05`)", "", _df_to_markdown(sig_pw), ""])

    # Section 6: Per-Classifier comparison
    lines.extend(["## 6. Performa Per-Klasifier (Data Balance vs Data Imbalance)", ""])
    clf_rows = []
    for reg_lbl, ds_list in [("Balance", BALANCE_GROUP), ("Imbalance", IMBALANCE_GROUP)]:
        for clf in ["cat", "xgb", "rf", "svm", "knn", "stack"]:
            row: Dict[str, Any] = {"Rezim": reg_lbl, "Classifier": clf}
            for k in ["V2.1_HPO_only", "V2.1_Joint2_FS_HPO", "V4_Imb_HPO", "V4_Joint3"]:
                if k in frames and not frames[k].empty:
                    sub = frames[k][(frames[k]["dataset"].isin(ds_list)) & (frames[k]["classifier"] == clf)]
                    row[f"{k}_AP"] = sub["test_average_precision"].mean() if not sub.empty else np.nan
                    row[f"{k}_BA"] = sub["test_balanced_accuracy"].mean() if not sub.empty else np.nan
            clf_rows.append(row)
    lines.extend([_df_to_markdown(pd.DataFrame(clf_rows)), ""])

    # Section 7: Multi-seed stability
    lines.extend(["## 7. Uji Stabilitas Multi-Seed (`Seeds = 42, 52, 62` pada `cat, stack, svm`)", ""])
    has_v4_ms = any(k.startswith("V4_") for k in ms_frames)
    if not has_v4_ms:
        lines.append("_(Data multi-seed V4 belum tersedia; jalankan cell Multi-Seed pada `PMG_SGO_Controlled_V4.ipynb` lalu generate ulang laporan.)_")
        lines.append("")
    else:
        for reg_lbl, ds_list in [("Data Balance", BALANCE_GROUP), ("Data Imbalance", IMBALANCE_GROUP), ("Overall (6 Dataset)", None)]:
            ms_rows = []
            for m_lbl, df in ms_frames.items():
                pds = _summarize_multiseed_within_ds(df, ds_list)
                if pds.empty:
                    continue
                ms_rows.append(
                    {
                        "Metode": m_lbl,
                        "N_Cells": len(df if ds_list is None else df[df["dataset"].isin(ds_list)]),
                        "AP_Mean": pds["ap_mean"].mean(),
                        "AP_WithinSD": pds["ap_sd"].mean(),
                        "BA_Mean": pds["ba_mean"].mean(),
                        "BA_WithinSD": pds["ba_sd"].mean(),
                        "Recall_Mean": pds["rec_mean"].mean(),
                        "Recall_WithinSD": pds["rec_sd"].mean(),
                        "F1_Mean": pds["f1_mean"].mean(),
                        "MCC_Mean": pds["mcc_mean"].mean(),
                    }
                )
            lines.extend([f"### Stabilitas Multi-Seed — {reg_lbl}", "", _df_to_markdown(pd.DataFrame(ms_rows)), ""])

        # Also per-(Metode, Classifier) table
        clf_ms_rows = []
        for reg_lbl, ds_list in [("Balance", BALANCE_GROUP), ("Imbalance", IMBALANCE_GROUP)]:
            for m_lbl, df in ms_frames.items():
                pds = _summarize_multiseed_within_ds(df, ds_list)
                if pds.empty:
                    continue
                for clf, grp in pds.groupby("classifier"):
                    clf_ms_rows.append(
                        {
                            "Rezim": reg_lbl,
                            "Metode": m_lbl,
                            "Classifier": clf,
                            "AP_Mean": grp["ap_mean"].mean(),
                            "AP_SD": grp["ap_sd"].mean(),
                            "BA_Mean": grp["ba_mean"].mean(),
                            "BA_SD": grp["ba_sd"].mean(),
                            "Recall_Mean": grp["rec_mean"].mean(),
                        }
                    )
        lines.extend(["### Rincian Multi-Seed per Klasifier", "", _df_to_markdown(pd.DataFrame(clf_ms_rows)), ""])

        ms_fr, _, ms_pw = _compute_separated_stats_for_frames(
            ms_frames,
            list(ms_frames.keys()),
            anchors=("V4_PMG_SGO_Joint3", "V4_PMG_SGO_ImbHPO"),
            block_cols=("dataset", "classifier", "seed"),
        )
        if not ms_fr.empty:
            lines.extend(["### Uji Statistik Multi-Seed (Friedman per Blok `(Dataset, Classifier, Seed)`)", "", _df_to_markdown(ms_fr), ""])
        if not ms_pw.empty:
            lines.extend(["### Uji Pairwise Multi-Seed (`p_wilcoxon < 0.05`)", "", _df_to_markdown(ms_pw[ms_pw["p_wilcoxon"] < 0.05]), ""])

    # Section 8: Full-scale generalization & XAI
    lines.extend(["## 8. Validasi Skala Penuh (`Cardio 64k+`, `Framingham`, `BRFSS`) & Audit XAI (SHAP/LIME)", ""])
    fs_p = root / "v4_exp5_fullscale.csv"
    if not fs_p.exists():
        lines.append("_(Validasi skala penuh & audit SHAP/LIME V4 belum dijalankan; jalankan cell Full-Scale + XAI pada `PMG_SGO_Controlled_V4.ipynb`.)_")
        lines.append("")
    else:
        fs_df = pd.read_csv(fs_p)
        if not fs_df.empty:
            fs_tbl = (
                fs_df.groupby(["dataset", "source_stage", "classifier", "imb_method", "n_rows_full", "fit_rows"])
                .agg(
                    AP_Mean=("test_average_precision", "mean"),
                    AP_Min=("test_average_precision", "min"),
                    AP_Max=("test_average_precision", "max"),
                    BA_Mean=("test_balanced_accuracy", "mean"),
                    Recall_Mean=("test_recall", "mean"),
                    Fit_Time_s=("fit_seconds", "mean"),
                    Avg_Fitur=("n_selected", "mean"),
                )
                .reset_index()
            )
            lines.extend(["### 8A. Performa Skala Penuh (Mean across Seeds 42/52/62)", "", _df_to_markdown(fs_tbl), ""])

    if not shap_df.empty:
        top_shap = shap_df[shap_df["rank"] <= 5][["dataset", "regime", "stage", "classifier", "imb_method", "rank", "feature", "mean_abs_shap"]]
        lines.extend(["### 8B. Top-5 Prediktor Klinis Global (SHAP)", "", _df_to_markdown(top_shap), ""])

    lime_p = root / "v4_lime_summary.csv"
    if lime_p.exists():
        lime_df = pd.read_csv(lime_p)
        if not lime_df.empty:
            lines.extend(["### 8C. Penjelasan Lokal LIME (Sampel TP & FN)", "", _df_to_markdown(lime_df.head(24)), ""])

    lines.extend(["## 9. Daftar Figur Paper V2", ""])
    for f in figs:
        lines.append(f"- `figures_paper_v2/{f}`")

    txt = "\n".join(lines) + "\n"
    (root / "REPORT_PMG_SGO_PAPER_V2.md").write_text(txt, encoding="utf-8")
    return txt
