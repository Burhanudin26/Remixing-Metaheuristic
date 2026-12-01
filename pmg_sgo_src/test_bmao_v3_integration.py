"""Verification suite for BMAO V3 integration and 4 new CVD datasets."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from pmg_sgo_src.bmao_v3_core import (
    anchored_opposition,
    feature_prior_for_fold,
    plan_stagnation_slots,
    run_bmao_v3,
)
from pmg_sgo_src.imbalance_methods import FEATURE_SCHEMAS, detect_feature_regime
from pmg_sgo_src.models_and_eval import (
    DATASETS10,
    NEW_DATASETS4,
    evaluate_final_model,
    load_dataset,
)
from pmg_sgo_src.optimizers import run_pmg_sgo


def test_10_datasets_integrity(data_dir: Path) -> None:
    info = json.loads((data_dir / "info.json").read_text(encoding="utf-8"))
    for ds in DATASETS10:
        assert ds in info, f"Missing {ds} in info.json"
        assert ds in FEATURE_SCHEMAS, f"Missing {ds} in FEATURE_SCHEMAS"
        d = load_dataset(ds, data_dir=data_dir)
        for key in ("trx", "vax", "fte"):
            assert np.all(np.isfinite(d[key])), f"Non-finite in {ds}:{key}"
        n_total = len(d["tryy"]) + len(d["vay"]) + len(d["yte"])
        assert abs(len(d["tryy"]) / n_total - 0.70) < 0.02, f"Bad train split {ds}"
        reg = detect_feature_regime(d["features"], ds, d["trx"])
        assert len(reg["cat_idx"]) + len(reg["num_idx"]) == len(d["features"])

    for ds in ("hungarian", "spectf", "myocardial", "framingham", "heart_2020", "brfss"):
        d = load_dataset(ds, data_dir=data_dir)
        pos_frac = float(np.mean(d["tryy"] == 1))
        assert 0.0 < pos_frac < 0.45, f"Expected minority y==1 for {ds}, got {pos_frac}"
    print("[PASS] test_10_datasets_integrity")


def test_bmao_v3_core_invariants() -> None:
    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(80, 12))
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 1] > 0.7).astype(int)
    X_va1 = rng.normal(size=(20, 12))
    X_va2 = rng.normal(size=(20, 12)) * 100.0 + 50.0
    p1 = feature_prior_for_fold(X_tr, y_tr, Xva=X_va1, Xte=X_va1)
    p2 = feature_prior_for_fold(X_tr, y_tr, Xva=X_va2, Xte=X_va2)
    assert np.allclose(p1, p2), "M1 prior must ignore val/test"
    assert np.all((p1 >= 0.1 - 1e-9) & (p1 <= 0.9 + 1e-9))

    # Disjoint stagnation slots
    for stagn in (0, 2, 3, 4, 5):
        slots = plan_stagnation_slots(5, [0, 1, 2, 3, 4], 1, stagn, 4)
        used = slots["elite"] | slots["regen"] | slots["repro"] | slots["recovery"]
        assert len(used) == len(slots["elite"]) + len(slots["regen"]) + len(slots["repro"]) + len(slots["recovery"])

    # M4 anchored opposition differs from gbest
    gb = np.array([1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0], dtype=int)
    opp = anchored_opposition(gb, p1, np.random.default_rng(11))
    assert not np.array_equal(gb, opp)

    # Standalone budget & determinism
    def toy_obj(mask):
        m = np.asarray(mask, dtype=float)
        return float(1.0 - 0.1 * m[0] - 0.1 * m[1] + 0.02 * m.sum()), {"AP": 0.8, "recall": 0.8}

    c1, c2 = [0], [0]
    r1 = run_bmao_v3(toy_obj, 12, budget=60, seed=42, counter=c1, feature_prior=p1)
    r2 = run_bmao_v3(toy_obj, 12, budget=60, seed=42, counter=c2, feature_prior=p1)
    assert c1[0] == 60 and c2[0] == 60
    assert abs(r1["fit"] - r2["fit"]) < 1e-12
    assert np.array_equal(r1["mask"], r2["mask"])
    print("[PASS] test_bmao_v3_core_invariants")


def test_pmg_sgo_parity_and_checkpoint(data_dir: Path) -> None:
    data = load_dataset("spectf", data_dir=data_dir)
    res_base = run_pmg_sgo(
        data=data, clf_name="rf", mode="joint3",
        n_groups=4, n_per_group=5, t_iter=3, patience_limit=2,
        snapshot_eval=40, seed=42, workers=1, max_evals=50, fs_optimizer="bmao",
    )
    res_v3_a = run_pmg_sgo(
        data=data, clf_name="rf", mode="joint3",
        n_groups=4, n_per_group=5, t_iter=3, patience_limit=2,
        snapshot_eval=40, seed=42, workers=1, max_evals=50, fs_optimizer="bmao_v3",
    )
    res_v3_b = run_pmg_sgo(
        data=data, clf_name="rf", mode="joint3",
        n_groups=4, n_per_group=5, t_iter=3, patience_limit=2,
        snapshot_eval=40, seed=42, workers=1, max_evals=50, fs_optimizer="bmao_v3",
    )
    assert res_base["n_evals"] == res_v3_a["n_evals"] == 50
    assert abs(res_v3_a["global_champion"]["fit"] - res_v3_b["global_champion"]["fit"]) < 1e-12
    assert res_v3_a["global_champion"]["mask"] == res_v3_b["global_champion"]["mask"]

    # Checkpoint resume equivalence (run 1 iter, then resume up to 2 iters)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "ckpt.json"
        _ = run_pmg_sgo(
            data=data, clf_name="rf", mode="imb_fs",
            n_groups=4, n_per_group=5, t_iter=1, patience_limit=2,
            snapshot_eval=40, seed=42, workers=1, checkpoint_path=ckpt, fs_optimizer="bmao_v3",
        )
        assert ckpt.exists()
        res_resumed = run_pmg_sgo(
            data=data, clf_name="rf", mode="imb_fs",
            n_groups=4, n_per_group=5, t_iter=2, patience_limit=2,
            snapshot_eval=40, seed=42, workers=1, checkpoint_path=ckpt, fs_optimizer="bmao_v3",
        )
        res_fresh = run_pmg_sgo(
            data=data, clf_name="rf", mode="imb_fs",
            n_groups=4, n_per_group=5, t_iter=2, patience_limit=2,
            snapshot_eval=40, seed=42, workers=1, fs_optimizer="bmao_v3",
        )
        assert res_resumed["n_evals"] == res_fresh["n_evals"]
        assert abs(res_resumed["global_champion"]["fit"] - res_fresh["global_champion"]["fit"]) < 1e-12
        assert res_resumed["global_champion"]["mask"] == res_fresh["global_champion"]["mask"]
    print("[PASS] test_pmg_sgo_parity_and_checkpoint")


def test_smoke_4_new_datasets(data_dir: Path) -> None:
    for ds in NEW_DATASETS4:
        data = load_dataset(ds, data_dir=data_dir)
        for mode in ("imb_fs", "joint3"):
            for opt_name in ("bmao", "bmao_v3"):
                t0 = time.perf_counter()
                res = run_pmg_sgo(
                    data=data, clf_name="xgb", mode=mode,
                    n_groups=4, n_per_group=5, t_iter=2, patience_limit=2,
                    snapshot_eval=40, seed=42, workers=1,
                    fitness_weights=(0.495, 0.495, 0.01),
                    max_evals=40, fs_optimizer=opt_name,
                )
                dt = time.perf_counter() - t0
                champ = res["global_champion"]
                eval_row = evaluate_final_model(
                    data=data,
                    mask=np.asarray(champ["mask"], dtype=bool),
                    clf_name="xgb",
                    hp=champ["hp"],
                    group_id=int(champ["group_id"]),
                    method_slot=int(champ["method_slot"]),
                    u_imb=champ["x_imb"],
                    seed=42,
                )
                assert res["n_evals"] == 40
                assert np.isfinite(eval_row["test_average_precision"])
                assert np.isfinite(eval_row["test_balanced_accuracy"])
                assert 1 <= eval_row["n_selected"] <= len(data["features"])
                print(
                    f"  [smoke] {ds:11s} | {mode:6s} | {opt_name:7s} | "
                    f"AP={eval_row['test_average_precision']:.3f} BA={eval_row['test_balanced_accuracy']:.3f} "
                    f"feats={eval_row['n_selected']}/{len(data['features'])} ({dt:.2f}s)"
                )
    print("[PASS] test_smoke_4_new_datasets")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    test_10_datasets_integrity(data_dir)
    test_bmao_v3_core_invariants()
    test_pmg_sgo_parity_and_checkpoint(data_dir)
    test_smoke_4_new_datasets(data_dir)
    print("\nALL BMAO V3 INTEGRATION TESTS PASSED.")


if __name__ == "__main__":
    main()
