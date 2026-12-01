"""Resume-safe experiment orchestrator for PMG-SGO Joint-3 and ablation stages."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .imbalance_methods import GROUP_NAMES
from .models_and_eval import (
    CLASSIFIERS6,
    DATASETS6,
    EXEC_ORDER_CLASSIFIERS,
    FAST_CLASSIFIERS5,
    evaluate_final_model,
    load_dataset,
)
from .optimizers import run_pmg_sgo

PROFILES: Dict[str, Dict[str, Any]] = {
    "smoke": {
        "datasets": ["cleveland", "framingham"],
        "classifiers": ["xgb", "rf"],
        "t_iter": 4,
        "patience": 1,
        "n_per_group": 2,
        "snapshot_eval": 16,
        "seeds_multi": [42, 52],
    },
    "fast": {
        "datasets": DATASETS6,
        "classifiers": [c for c in EXEC_ORDER_CLASSIFIERS if c != "stack"],
        "t_iter": 10,
        "patience": 3,
        "n_per_group": 5,
        "snapshot_eval": 160,
        "seeds_multi": [42, 52, 62],
    },
    "full": {
        "datasets": DATASETS6,
        "classifiers": EXEC_ORDER_CLASSIFIERS,
        "t_iter": 10,
        "patience": 3,
        "n_per_group": 5,
        "snapshot_eval": 160,
        "seeds_multi": [42, 52, 62],
    },
}

KEY_COLS = ["exp_id", "dataset", "classifier", "seed"]


def _atomic_save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _load_existing_df(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _upsert_rows(path: Path, new_rows: List[Dict[str, Any]], key_cols: Sequence[str]) -> pd.DataFrame:
    existing = _load_existing_df(path)
    new_df = pd.DataFrame(new_rows)
    if existing.empty:
        combined = new_df
    else:
        combined = pd.concat([existing, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=list(key_cols), keep="last").reset_index(drop=True)
    _atomic_save_df(combined, path)
    return combined


def _done_keys(df: pd.DataFrame, key_cols: Sequence[str] = KEY_COLS) -> set[Tuple[Any, ...]]:
    if df.empty or not all(c in df.columns for c in key_cols):
        return set()
    return set(tuple(r) for r in df[list(key_cols)].itertuples(index=False, name=None))


def _build_full_row(
    cand: Dict[str, Any],
    data: Dict[str, Any],
    clf_name: str,
    exp_id: str,
    architecture: str,
    fs_optimizer: str,
    seed: int,
    n_evals: int,
    opt_seconds: float,
    convergence_trace: List[float],
    switch_log: List[Dict[str, Any]],
) -> Dict[str, Any]:
    mask = np.asarray(cand["mask"], dtype=bool)
    row = evaluate_final_model(
        data=data,
        mask=mask,
        clf_name=clf_name,
        hp=cand["hp"],
        group_id=int(cand["group_id"]),
        method_slot=int(cand["method_slot"]),
        u_imb=cand["x_imb"],
        seed=seed,
    )
    row.update(
        {
            "exp_id": exp_id,
            "dataset": data["name"],
            "classifier": clf_name,
            "fs_optimizer": fs_optimizer,
            "transfer": (
                "vshape_tanh_flip"
                if fs_optimizer == "bmao_v3"
                else ("tanh" if fs_optimizer != "none" else "none")
            ),
            "fitness_mode": "ap_ba",
            "architecture": architecture,
            "seed": int(seed),
            "n_evals": int(n_evals),
            "best_fit": float(cand["fit"]),
            "val_ap": float(cand["cv_ap"]),
            "val_ba": float(cand["cv_ba"]),
            "opt_seconds": float(opt_seconds),
            "convergence_trace": json.dumps([round(float(x), 6) for x in convergence_trace]),
            "switch_log": json.dumps(switch_log),
            "n_switches": int(len(switch_log)),
            "variant": f"{exp_id}|{fs_optimizer}|{row['imb_method']}",
        }
    )
    return row


def _run_stage(
    exp_id: str,
    mode: str,
    architecture: str,
    fs_optimizer: str,
    out_csv: Path,
    out_160_csv: Path,
    champ_csv: Path,
    ckpt_dir: Path,
    datasets: Sequence[str],
    classifiers: Sequence[str],
    seeds: Sequence[int],
    t_iter: int,
    patience: int,
    n_per_group: int,
    snapshot_eval: int,
    workers: int,
    data_dir: Path,
) -> pd.DataFrame:
    df_main = _load_existing_df(out_csv)
    done = _done_keys(df_main)
    total = len(datasets) * len(classifiers) * len(seeds)
    idx = 0

    for seed in seeds:
        for clf_name in classifiers:
            for ds_name in datasets:
                idx += 1
                key = (exp_id, ds_name, clf_name, int(seed))
                if key in done:
                    print(f"[{exp_id} {idx:2d}/{total}] SKIP (sudah ada): {ds_name} | {clf_name} | seed={seed}")
                    continue

                print(f"[{exp_id} {idx:2d}/{total}] RUN  : {ds_name} | {clf_name} | seed={seed} ...", flush=True)
                data = load_dataset(ds_name, data_dir=data_dir)
                ckpt_path = ckpt_dir / f"{exp_id}_{ds_name}_{clf_name}_s{seed}.json"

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
                    seed=int(seed),
                    workers=workers,
                    checkpoint_path=ckpt_path,
                )

                main_row = _build_full_row(
                    res["global_champion"],
                    data,
                    clf_name,
                    exp_id,
                    architecture,
                    fs_optimizer,
                    int(seed),
                    res["n_evals"],
                    res["opt_seconds"],
                    res["convergence_trace"],
                    res["switch_log"],
                )
                df_main = _upsert_rows(out_csv, [main_row], KEY_COLS)

                snap_row = _build_full_row(
                    res["best_at_160"],
                    data,
                    clf_name,
                    f"{exp_id}_at160",
                    f"{architecture}_at160",
                    fs_optimizer,
                    int(seed),
                    min(snapshot_eval, res["n_evals"]),
                    res["opt_seconds"],
                    res["convergence_trace"],
                    res["switch_log"],
                )
                _upsert_rows(out_160_csv, [snap_row], KEY_COLS)

                champ_rows: List[Dict[str, Any]] = []
                winner_gid = int(res["global_champion"]["group_id"])
                for gid, ch in res["group_champions"].items():
                    cr = _build_full_row(
                        ch,
                        data,
                        clf_name,
                        exp_id,
                        architecture,
                        fs_optimizer,
                        int(seed),
                        res["n_evals"],
                        res["opt_seconds"],
                        res["convergence_trace"],
                        res["switch_log"],
                    )
                    cr["group_rank_winner"] = int(gid == winner_gid)
                    cr["champion_source"] = ch.get("champion_source", "primary")
                    cr["group_switched"] = bool(ch.get("switched", False))
                    champ_rows.append(cr)
                _upsert_rows(champ_csv, champ_rows, ["exp_id", "dataset", "classifier", "seed", "imb_group_id"])

                if ckpt_path.exists():
                    ckpt_path.unlink()

                print(
                    f"    DONE -> winner={main_row['imb_group']}/{main_row['imb_method']} "
                    f"| regime={main_row['feature_regime']} | AP={main_row['test_average_precision']:.4f} "
                    f"BA={main_row['test_balanced_accuracy']:.4f} Rec={main_row['test_recall']:.4f} "
                    f"Spec={main_row['test_specificity']:.4f} ({main_row['opt_seconds']:.1f}s)",
                    flush=True,
                )
                done.add(key)

    return _load_existing_df(out_csv)


def stage_imb_only(
    root_dir: str | Path = ".",
    profile: str = "full",
    workers: int = 8,
    seeds: Sequence[int] = (42,),
) -> pd.DataFrame:
    """Stage V3-0: Imbalance Only (PMG-SGO, all features active, default HP)."""
    root = Path(root_dir)
    cfg = PROFILES[profile]
    return _run_stage(
        exp_id="V3_IMB_ONLY",
        mode="imb_only",
        architecture="imb_only_pmg_sgo",
        fs_optimizer="none",
        out_csv=root / "pg_exp0_imb_only.csv",
        out_160_csv=root / "pg_exp0_imb_only_at160.csv",
        champ_csv=root / "pg_group_champions.csv",
        ckpt_dir=root / "pg_checkpoints",
        datasets=cfg["datasets"],
        classifiers=cfg["classifiers"],
        seeds=seeds,
        t_iter=cfg["t_iter"],
        patience=cfg["patience"],
        n_per_group=cfg["n_per_group"],
        snapshot_eval=cfg["snapshot_eval"],
        workers=workers,
        data_dir=root / "data",
    )


def stage_imb_fs(
    root_dir: str | Path = ".",
    profile: str = "full",
    workers: int = 8,
    seeds: Sequence[int] = (42,),
) -> pd.DataFrame:
    """Stage V3-1: Joint-2B (FS [BMAO+tanh] + Imbalance [PMG-SGO], default HP)."""
    root = Path(root_dir)
    cfg = PROFILES[profile]
    return _run_stage(
        exp_id="V3_IMB_FS",
        mode="imb_fs",
        architecture="joint_imb_fs",
        fs_optimizer="bmao",
        out_csv=root / "pg_exp1_imb_fs.csv",
        out_160_csv=root / "pg_exp1_imb_fs_at160.csv",
        champ_csv=root / "pg_group_champions.csv",
        ckpt_dir=root / "pg_checkpoints",
        datasets=cfg["datasets"],
        classifiers=cfg["classifiers"],
        seeds=seeds,
        t_iter=cfg["t_iter"],
        patience=cfg["patience"],
        n_per_group=cfg["n_per_group"],
        snapshot_eval=cfg["snapshot_eval"],
        workers=workers,
        data_dir=root / "data",
    )


def stage_imb_hpo(
    root_dir: str | Path = ".",
    profile: str = "full",
    workers: int = 8,
    seeds: Sequence[int] = (42,),
) -> pd.DataFrame:
    """Stage V3-2: Joint-2C (All features + Imbalance [PMG-SGO] + HPO [SGO])."""
    root = Path(root_dir)
    cfg = PROFILES[profile]
    return _run_stage(
        exp_id="V3_IMB_HPO",
        mode="imb_hpo",
        architecture="joint_imb_hpo",
        fs_optimizer="none",
        out_csv=root / "pg_exp2_imb_hpo.csv",
        out_160_csv=root / "pg_exp2_imb_hpo_at160.csv",
        champ_csv=root / "pg_group_champions.csv",
        ckpt_dir=root / "pg_checkpoints",
        datasets=cfg["datasets"],
        classifiers=cfg["classifiers"],
        seeds=seeds,
        t_iter=cfg["t_iter"],
        patience=cfg["patience"],
        n_per_group=cfg["n_per_group"],
        snapshot_eval=cfg["snapshot_eval"],
        workers=workers,
        data_dir=root / "data",
    )


def stage_joint3(
    root_dir: str | Path = ".",
    profile: str = "full",
    workers: int = 8,
    seeds: Sequence[int] = (42,),
) -> pd.DataFrame:
    """Stage V3-3: Proposed Joint-3 (FS [BMAO+tanh] -> Imbalance [PMG-SGO] -> HPO [SGO])."""
    root = Path(root_dir)
    cfg = PROFILES[profile]
    return _run_stage(
        exp_id="V3_JOINT3",
        mode="joint3",
        architecture="joint3_pmg_sgo",
        fs_optimizer="bmao",
        out_csv=root / "pg_exp3_joint3.csv",
        out_160_csv=root / "pg_exp3_joint3_at160.csv",
        champ_csv=root / "pg_group_champions.csv",
        ckpt_dir=root / "pg_checkpoints",
        datasets=cfg["datasets"],
        classifiers=cfg["classifiers"],
        seeds=seeds,
        t_iter=cfg["t_iter"],
        patience=cfg["patience"],
        n_per_group=cfg["n_per_group"],
        snapshot_eval=cfg["snapshot_eval"],
        workers=workers,
        data_dir=root / "data",
    )


def select_top_classifiers(joint3_csv: Path, available_clfs: Sequence[str], top_k: int = 3) -> List[str]:
    """Select Top-K classifiers from Joint-3 results (balanced AP+BA rank)."""
    df = _load_existing_df(joint3_csv)
    if df.empty:
        return list(available_clfs)[:top_k]
    sub = df[df["classifier"].isin(available_clfs)]
    if sub.empty:
        return list(available_clfs)[:top_k]
    agg = sub.groupby("classifier")[["test_average_precision", "test_balanced_accuracy"]].mean()
    agg["score"] = 0.55 * agg["test_average_precision"] + 0.45 * agg["test_balanced_accuracy"]
    ordered = agg.sort_values("score", ascending=False).index.tolist()
    return ordered[: min(top_k, len(ordered))]


def stage_multiseed(
    root_dir: str | Path = ".",
    profile: str = "full",
    workers: int = 8,
    top_k: int = 3,
) -> pd.DataFrame:
    """Stage V3-4: Multi-seed stability on Top-K Joint-3 classifiers (seeds 42, 52, 62)."""
    root = Path(root_dir)
    cfg = PROFILES[profile]
    j3_path = root / "pg_exp3_joint3.csv"
    ms_path = root / "pg_exp4_multiseed.csv"
    ms_160_path = root / "pg_exp4_multiseed_at160.csv"
    champ_path = root / "pg_group_champions.csv"

    top_clfs = select_top_classifiers(j3_path, cfg["classifiers"], top_k=top_k)
    print(f"[V3_MULTISEED] Top-{len(top_clfs)} classifiers selected: {top_clfs} | seeds={cfg['seeds_multi']}")

    # Pre-seed pg_exp4_multiseed.csv with already completed seed=42 rows from pg_exp3_joint3.csv
    j3_df = _load_existing_df(j3_path)
    if not j3_df.empty:
        s42 = j3_df[(j3_df["seed"] == 42) & (j3_df["classifier"].isin(top_clfs))].copy()
        if not s42.empty:
            s42["exp_id"] = "V3_MULTISEED"
            _upsert_rows(ms_path, s42.to_dict("records"), KEY_COLS)

    return _run_stage(
        exp_id="V3_MULTISEED",
        mode="joint3",
        architecture="joint3_pmg_sgo",
        fs_optimizer="bmao",
        out_csv=ms_path,
        out_160_csv=ms_160_path,
        champ_csv=champ_path,
        ckpt_dir=root / "pg_checkpoints",
        datasets=cfg["datasets"],
        classifiers=top_clfs,
        seeds=cfg["seeds_multi"],
        t_iter=cfg["t_iter"],
        patience=cfg["patience"],
        n_per_group=cfg["n_per_group"],
        snapshot_eval=cfg["snapshot_eval"],
        workers=workers,
        data_dir=root / "data",
    )
