"""Prepare leakage-free 70/15/15 .npz caches for the 4 new CVD benchmark datasets.

Datasets added:
  1. arrhythmia (UCI id=5): 452 rows, 261 predictors (after >50% NaN & constant removal),
     binary target y = (class != 1) [45.796% positive -> Balance group, Small regime].
  2. myocardial (UCI id=579): 1700 rows, 107 predictors (after ID, >50% NaN, and target-leakage
     complication columns 112..122 removed), binary target y = (LET_IS > 0) [15.941% positive ->
     Imbalance group, Large regime].
  3. spectf (UCI id=96, SPECTF.train + SPECTF.test; SPECTFincorrect.test excluded): 267 rows,
     44 continuous numeric predictors, binary target mapped so minority class (0, 55/267 = 20.60%)
     is y = 1 [Imbalance group, Small regime].
  4. heart_2020 (Kaggle Personal Key Indicators of Heart Disease 2020): deduplicated then
     stratified subsample of 5000 rows (matching BRFSS protocol), 17 predictors, binary target
     HeartDisease == 'Yes' (~9.07% positive -> Imbalance group, Large regime).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

SEED = 42
HEART_2020_MAX_ROWS = 5000


def _clip_iqr(
    xtr: np.ndarray, xva: np.ndarray, xte: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IQR clipping bounds estimated strictly from the training split."""
    q1 = np.nanpercentile(xtr, 25, axis=0)
    q3 = np.nanpercentile(xtr, 75, axis=0)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    same = ~np.isfinite(iqr) | (iqr <= 1e-12)
    lo[same] = -np.inf
    hi[same] = np.inf
    return np.clip(xtr, lo, hi), np.clip(xva, lo, hi), np.clip(xte, lo, hi)


def _save_dataset_npz(
    name: str,
    X_df: pd.DataFrame,
    y_arr: np.ndarray,
    rows_raw: int,
    duplicates_removed: int,
    cat_cols: List[str],
    num_cols: List[str],
    data_dir: Path,
    extra_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Perform leakage-free 70/15/15 split, train-only preprocessing, and save .npz caches."""
    data_dir.mkdir(parents=True, exist_ok=True)
    feats = list(X_df.columns)
    X = X_df.astype(float).to_numpy()
    y = np.asarray(y_arr, dtype=int)

    np.savez_compressed(
        data_dir / f"full_{name}.npz",
        X=X,
        y=y,
        features=np.array(feats),
    )

    Xtr, Xrest, ytr, yrest = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    Xva, Xte, yva, yte = train_test_split(
        Xrest, yrest, test_size=0.50, random_state=SEED, stratify=yrest
    )

    Xtr, Xva, Xte = _clip_iqr(Xtr, Xva, Xte)
    imp = SimpleImputer(strategy="median").fit(Xtr)
    Xtr_i = imp.transform(Xtr)
    Xva_i = imp.transform(Xva)
    Xte_i = imp.transform(Xte)

    sc = MinMaxScaler().fit(Xtr_i)
    Xtr_s = sc.transform(Xtr_i)
    Xva_s = sc.transform(Xva_i)
    Xte_s = sc.transform(Xte_i)

    for arr_name, arr in (("trx", Xtr_s), ("vax", Xva_s), ("fte", Xte_s)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name}: non-finite values in {arr_name}")

    meta: Dict[str, Any] = {
        "name": name,
        "rows_raw": int(rows_raw),
        "rows_used": int(len(y)),
        "duplicates_removed": int(duplicates_removed),
        "d_features": int(X.shape[1]),
        "class_pos_frac": float((y == 1).mean()),
        "features": feats,
        "categorical_features": list(cat_cols),
        "numeric_features": list(num_cols),
        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),
        "n_test": int(len(yte)),
        "preproc_fit_rows": int(len(ytr)),
    }
    if extra_meta:
        meta.update(extra_meta)

    np.savez_compressed(
        data_dir / f"{name}.npz",
        trx=Xtr_s,
        tryy=ytr,
        vax=Xva_s,
        vay=yva,
        fte=Xte_s,
        yte=yte,
        features=np.array(feats),
        info=json.dumps(meta),
    )
    return meta


def _build_arrhythmia(raw_dir: Path) -> Tuple[pd.DataFrame, np.ndarray, int, int, List[str], List[str], Dict[str, Any]]:
    df = pd.read_csv(raw_dir / "arrhythmia" / "arrhythmia.data", header=None, na_values="?")
    rows_raw = int(len(df))

    global_names = [
        "age", "sex", "height", "weight", "qrs_duration", "pr_interval",
        "qt_interval", "t_interval", "p_interval", "qrs_angle", "t_angle",
        "p_angle", "qrst_angle", "j_angle", "heart_rate",
    ]
    channels = ["DI", "DII", "DIII", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    wave_lin = ["q_width", "r_width", "s_width", "rp_width", "sp_width", "n_intrinsic_defl"]
    wave_nom = ["ragged_r", "diphasic_r", "ragged_p", "diphasic_p", "ragged_t", "diphasic_t"]
    amp_lin = ["jj_amp", "q_amp", "r_amp", "s_amp", "rp_amp", "sp_amp", "p_amp", "t_amp", "qrsa", "qrsta"]

    feat_names: List[str] = list(global_names)
    nom_set = {"sex"}
    for ch in channels:
        for w in wave_lin:
            feat_names.append(f"{ch}_{w}")
        for w in wave_nom:
            cname = f"{ch}_{w}"
            feat_names.append(cname)
            nom_set.add(cname)
    for ch in channels:
        for a in amp_lin:
            feat_names.append(f"{ch}_{a}")
    assert len(feat_names) == 279

    X_all = df.iloc[:, :279].copy()
    X_all.columns = feat_names
    y = (df.iloc[:, 279].astype(int) != 1).astype(int).to_numpy()

    # Drop >50% missing (j_angle = 83.2% NaN) and constant columns
    keep_cols = [
        c for c in feat_names
        if X_all[c].isna().mean() <= 0.50 and X_all[c].nunique(dropna=True) > 1
    ]
    X_df = X_all[keep_cols].astype(float)
    cat_cols = [c for c in keep_cols if c in nom_set]
    num_cols = [c for c in keep_cols if c not in nom_set]
    extra = {
        "target_note": "y=1 if Arrhythmia class != 1 (any arrhythmia), y=0 if Normal (class 1)",
        "dropped_cols_count": 279 - len(keep_cols),
    }
    return X_df, y, rows_raw, 0, cat_cols, num_cols, extra


def _build_myocardial(raw_dir: Path) -> Tuple[pd.DataFrame, np.ndarray, int, int, List[str], List[str], Dict[str, Any]]:
    df = pd.read_csv(raw_dir / "myocardial" / "MI.data", header=None, na_values="?")
    rows_raw = int(len(df))

    # Col 0 is ID; cols 1..111 are admission/clinical predictors; cols 112..122 are secondary targets (dropped!)
    X_raw = df.iloc[:, 1:112].copy()
    X_raw.columns = [f"mi_f{c:03d}" for c in range(1, 112)]
    y = (df.iloc[:, 123].astype(int) > 0).astype(int).to_numpy()

    keep_cols = [
        c for c in X_raw.columns
        if X_raw[c].isna().mean() <= 0.50 and X_raw[c].nunique(dropna=True) > 1
    ]
    X_df = X_raw[keep_cols].astype(float)
    cat_cols = [c for c in keep_cols if X_df[c].nunique(dropna=True) <= 10]
    num_cols = [c for c in keep_cols if c not in set(cat_cols)]
    extra = {
        "target_note": "y=1 if LET_IS (col 124, lethal outcome) > 0; cols 113..123 complication targets excluded",
        "dropped_cols_count": 111 - len(keep_cols),
    }
    return X_df, y, rows_raw, 0, cat_cols, num_cols, extra


def _build_spectf(raw_dir: Path) -> Tuple[pd.DataFrame, np.ndarray, int, int, List[str], List[str], Dict[str, Any]]:
    # Explicitly use SPECTF.train + SPECTF.test (SPECTFincorrect.test excluded per DonorNote.txt)
    tr = pd.read_csv(raw_dir / "spectf" / "SPECTF.train", header=None)
    te = pd.read_csv(raw_dir / "spectf" / "SPECTF.test", header=None)
    df = pd.concat([tr, te], ignore_index=True)
    rows_raw = int(len(df))

    feats = []
    for roi in range(1, 23):
        feats.append(f"F{roi}R")
        feats.append(f"F{roi}S")
    X_df = df.iloc[:, 1:].copy()
    X_df.columns = feats
    X_df = X_df.astype(float)

    # Raw SPECTF has 55 class-0 (20.6%) and 212 class-1 (79.4%); map minority class 0 -> y=1
    y = (df.iloc[:, 0].astype(int) == 0).astype(int).to_numpy()
    extra = {
        "target_note": "Minority class (raw OVERALL_DIAGNOSIS == 0, 55/267 = 20.60%) mapped to y=1 for imbalance-aware minority detection",
    }
    return X_df, y, rows_raw, 0, [], list(feats), extra


def _build_heart_2020(raw_dir: Path) -> Tuple[pd.DataFrame, np.ndarray, int, int, List[str], List[str], Dict[str, Any]]:
    csv_path = raw_dir / "heart_2020" / "heart_2020_cleaned.csv"
    df_raw = pd.read_csv(csv_path)
    rows_raw = int(len(df_raw))
    df = df_raw.drop_duplicates().reset_index(drop=True)
    dup_removed = rows_raw - int(len(df))

    ord_maps = {
        "AgeCategory": {
            "18-24": 0, "25-29": 1, "30-34": 2, "35-39": 3,
            "40-44": 4, "45-49": 5, "50-54": 6, "55-59": 7,
            "60-64": 8, "65-69": 9, "70-74": 10, "75-79": 11,
            "80 or older": 12,
        },
        "GenHealth": {"Poor": 0, "Fair": 1, "Good": 2, "Very good": 3, "Excellent": 4},
        "Diabetic": {
            "No": 0,
            "No, borderline diabetes": 1,
            "Yes (during pregnancy)": 2,
            "Yes": 3,
        },
        "Race": {
            "American Indian/Alaskan Native": 0,
            "Asian": 1,
            "Black": 2,
            "Hispanic": 3,
            "Other": 4,
            "White": 5,
        },
    }
    bin_cols = [
        "Smoking", "AlcoholDrinking", "Stroke", "DiffWalking",
        "PhysicalActivity", "Asthma", "KidneyDisease", "SkinCancer",
    ]
    for col in bin_cols:
        df[col] = df[col].map({"No": 0, "Yes": 1}).astype(float)
    df["Sex"] = df["Sex"].map({"Female": 0, "Male": 1}).astype(float)
    for col, mp in ord_maps.items():
        df[col] = df[col].map(mp).astype(float)

    y_all = (df["HeartDisease"] == "Yes").astype(int).to_numpy()
    feats = [c for c in df.columns if c != "HeartDisease"]
    X_all = df[feats].astype(float)

    if len(y_all) > HEART_2020_MAX_ROWS:
        idx, _ = train_test_split(
            np.arange(len(y_all)),
            train_size=HEART_2020_MAX_ROWS,
            random_state=SEED,
            stratify=y_all,
        )
        X_all = X_all.iloc[idx].reset_index(drop=True)
        y_all = y_all[idx]

    num_cols = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]
    cat_cols = [c for c in feats if c not in set(num_cols)]
    extra = {
        "target_note": "y=1 if HeartDisease == 'Yes'; deduplicated then stratified subsample 5000 rows (parity with BRFSS)",
    }
    return X_all, y_all, rows_raw, dup_removed, cat_cols, num_cols, extra


def prepare_all_new_datasets(root_dir: str | Path = ".") -> Dict[str, Any]:
    """Generate .npz caches for all 4 new datasets and merge into data/info.json."""
    root = Path(root_dir)
    raw_dir = root / "raw"
    data_dir = root / "data"
    info_path = data_dir / "info.json"

    info: Dict[str, Any] = {}
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))

    builders = {
        "arrhythmia": _build_arrhythmia,
        "myocardial": _build_myocardial,
        "spectf": _build_spectf,
        "heart_2020": _build_heart_2020,
    }

    for name, fn in builders.items():
        X_df, y_arr, rows_raw, dup_rem, cat_cols, num_cols, extra = fn(raw_dir)
        meta = _save_dataset_npz(
            name=name,
            X_df=X_df,
            y_arr=y_arr,
            rows_raw=rows_raw,
            duplicates_removed=dup_rem,
            cat_cols=cat_cols,
            num_cols=num_cols,
            data_dir=data_dir,
            extra_meta=extra,
        )
        info[name] = meta
        print(
            f"[new-data] {name:11s}: rows={meta['rows_used']:4d} (raw={meta['rows_raw']}), "
            f"d={meta['d_features']:3d} (cat={len(cat_cols)}, num={len(num_cols)}), "
            f"pos={meta['class_pos_frac']:.4f}, split={meta['n_train']}/{meta['n_val']}/{meta['n_test']}"
        )

    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    prepare_all_new_datasets(Path(__file__).resolve().parent.parent)
