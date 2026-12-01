"""PMG-SGO Joint-3 (FS -> Imbalance -> HPO) package for CVD classification."""

__version__ = "3.0.0"

from .imbalance_methods import (
    FEATURE_SCHEMAS,
    GROUP_NAMES,
    GROUP_SPECS,
    apply_imbalance_method,
    decode_imbalance_params,
    detect_feature_regime,
)
from .bmao_v3_comparison import (
    generate_bmao_v3_comparison_report,
    run_bmao_v3_comparison,
)
from .bmao_v3_core import (
    compute_feature_prior,
    feature_prior_for_fold,
    run_bmao_fixed,
    run_bmao_v3,
    run_ma_canonical,
)
from .models_and_eval import (
    CLASSIFIERS6,
    DATASETS6,
    DATASETS10,
    DEFAULT_HPS,
    FAST_CLASSIFIERS5,
    HP_SPACES,
    NEW_DATASETS4,
    compute_metrics,
    decode_hp,
    evaluate_candidate_cv,
    evaluate_final_model,
    leakage_guard_test,
    load_dataset,
)
from .optimizers import run_pg_msgo, run_pmg_sgo
from .paper_benchmarks import generate_4paper_comparison_report, run_4paper_benchmarks
try:
    from .q1_ablations import (
        generate_q1_ablation_report,
        run_4paper_fitness_swap,
        run_imb_optimizer_ablation,
    )
    _HAS_Q1_ABLATIONS = True
except ImportError:
    _HAS_Q1_ABLATIONS = False
    generate_q1_ablation_report = None  # type: ignore[assignment]
    run_4paper_fitness_swap = None  # type: ignore[assignment]
    run_imb_optimizer_ablation = None  # type: ignore[assignment]
from .v4_controlled import (
    generate_paper_v2_report,
    generate_v4_report,
    run_v4_fullscale_and_xai,
    run_v4_large_datasets,
    run_v4_multiseed,
    run_v4_small_datasets,
)

__all__ = [
    "FEATURE_SCHEMAS",
    "GROUP_NAMES",
    "GROUP_SPECS",
    "apply_imbalance_method",
    "decode_imbalance_params",
    "detect_feature_regime",
    "CLASSIFIERS6",
    "DATASETS6",
    "NEW_DATASETS4",
    "DATASETS10",
    "DEFAULT_HPS",
    "FAST_CLASSIFIERS5",
    "HP_SPACES",
    "compute_feature_prior",
    "feature_prior_for_fold",
    "run_bmao_fixed",
    "run_bmao_v3",
    "run_ma_canonical",
    "run_bmao_v3_comparison",
    "generate_bmao_v3_comparison_report",
    "compute_metrics",
    "decode_hp",
    "evaluate_candidate_cv",
    "evaluate_final_model",
    "leakage_guard_test",
    "load_dataset",
    "run_pmg_sgo",
    "run_pg_msgo",
    "run_v4_small_datasets",
    "run_v4_large_datasets",
    "run_v4_multiseed",
    "run_v4_fullscale_and_xai",
    "generate_v4_report",
    "generate_paper_v2_report",
    "run_4paper_benchmarks",
    "generate_4paper_comparison_report",
    "run_imb_optimizer_ablation",
    "run_4paper_fitness_swap",
    "generate_q1_ablation_report",
]
