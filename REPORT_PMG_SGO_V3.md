# REPORT_PG_MSGO_V3 — Joint-3 Optimization (FS -> Imbalance -> HPO) untuk Klasifikasi CVD

**Protokol:** Urutan pipeline `FS (BMAO+tanh) -> Imbalance (PMG-SGO 4 Kelompok × 2 Metode, T=10, P=3) -> HPO (SGO)` dalam 1 fitness bersama $F_{AP+BA} = 0.55(1-AP)+0.40(1-BA)+0.05(|m|/p)$, inner 3-fold CV, *resampling in-fold only*, split identik 70/15/15.

## 1. Perbandingan Ablasi Utama (T=10 Penuh)

| Metode | N_Sel | AP | BA | Precision | Recall | Specificity | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FS_only (BMAO) | 36 | 0.6425 | 0.7642 | 0.5786 | 0.7588 | 0.7696 | 0.6306 | 0.4837 |
| HPO_only (SGO) | 36 | 0.6660 | 0.7873 | 0.6073 | 0.7763 | 0.7982 | 0.6561 | 0.5285 |
| Joint2_FS_HPO (BMAO+SGO) | 36 | 0.6613 | 0.7727 | 0.5860 | 0.7715 | 0.7739 | 0.6393 | 0.4985 |
| Joint3_Naive (E4) | 10 | 0.6364 | 0.7741 | 0.5356 | 0.8040 | 0.7443 | 0.6161 | 0.4866 |
| Imb_only (PMG-SGO) | 36 | 0.6478 | 0.7715 | 0.5798 | 0.7793 | 0.7637 | 0.6382 | 0.4971 |
| Joint2_Imb_FS (PMG-SGO) | 36 | 0.6339 | 0.7512 | 0.5711 | 0.7422 | 0.7601 | 0.6224 | 0.4629 |
| Joint2_Imb_HPO (PMG-SGO) | 36 | 0.6639 | 0.7776 | 0.5848 | 0.7852 | 0.7701 | 0.6426 | 0.5066 |
| Joint3_Proposed (PMG-SGO) | 36 | 0.6489 | 0.7621 | 0.5786 | 0.7604 | 0.7638 | 0.6281 | 0.4807 |

### Khusus Dataset Imbalanced Ekstrem (`brfss` + `framingham`)

| Metode | AP | BA | Precision_Pos | Recall_Pos | Specificity_Neg | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| FS_only (BMAO) | 0.2864 | 0.6817 | 0.2254 | 0.6380 | 0.7254 | 0.3287 |
| HPO_only (SGO) | 0.3141 | 0.6899 | 0.2355 | 0.6375 | 0.7423 | 0.3367 |
| Joint2_FS_HPO (BMAO+SGO) | 0.2927 | 0.6919 | 0.2336 | 0.6503 | 0.7335 | 0.3359 |
| Joint3_Naive (E4) | 0.3137 | 0.7003 | 0.2289 | 0.6932 | 0.7074 | 0.3416 |
| Imb_only (PMG-SGO) | 0.2991 | 0.6873 | 0.2289 | 0.6465 | 0.7281 | 0.3332 |
| Joint2_Imb_FS (PMG-SGO) | 0.2862 | 0.6799 | 0.2336 | 0.6165 | 0.7434 | 0.3340 |
| Joint2_Imb_HPO (PMG-SGO) | 0.3128 | 0.6882 | 0.2257 | 0.6493 | 0.7271 | 0.3271 |
| Joint3_Proposed (PMG-SGO) | 0.2911 | 0.6832 | 0.2216 | 0.6557 | 0.7107 | 0.3260 |

## 2. Perbandingan Setara Budget (@160 Evaluasi vs Baseline V2.1)

| Metode | AP | BA | Precision | Recall | Specificity | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| FS_only (BMAO) | 0.6425 | 0.7642 | 0.5786 | 0.7588 | 0.7696 | 0.6306 |
| HPO_only (SGO) | 0.6660 | 0.7873 | 0.6073 | 0.7763 | 0.7982 | 0.6561 |
| Joint2_FS_HPO (BMAO+SGO) | 0.6613 | 0.7727 | 0.5860 | 0.7715 | 0.7739 | 0.6393 |
| Joint3_Naive (E4) | 0.6364 | 0.7741 | 0.5356 | 0.8040 | 0.7443 | 0.6161 |
| Imb_only (PMG-SGO) | 0.6472 | 0.7772 | 0.5975 | 0.7668 | 0.7877 | 0.6448 |
| Joint2_Imb_FS (PMG-SGO) | 0.6306 | 0.7437 | 0.5691 | 0.7241 | 0.7633 | 0.6153 |
| Joint2_Imb_HPO (PMG-SGO) | 0.6712 | 0.7813 | 0.6129 | 0.7594 | 0.8031 | 0.6480 |
| Joint3_Proposed (PMG-SGO) | 0.6511 | 0.7606 | 0.5789 | 0.7474 | 0.7737 | 0.6307 |

## 3. Analisis 4 Kelompok PMG-SGO & Mekanisme Patience (Joint-3)

| imb_group | Menang | Switch_Count | AP | BA | Recall | Specificity |
| --- | --- | --- | --- | --- | --- | --- |
| algorithm_level | 13 | 24 | 0.6521 | 0.7500 | 0.7228 | 0.7771 |
| hybrid | 9 | 27 | 0.6315 | 0.7431 | 0.7221 | 0.7640 |
| oversampling | 7 | 32 | 0.6466 | 0.7509 | 0.7000 | 0.8017 |
| undersampling | 7 | 33 | 0.6533 | 0.7651 | 0.7557 | 0.7746 |

## 4. Routing Tipe Fitur Hasil Feature Selection

| feature_regime | imb_method | Count | AP | BA |
| --- | --- | --- | --- | --- |
| all_numeric | smote_enc | 1 | 0.7434 | 0.7013 |
| all_numeric | smote_enc_cluster | 1 | 0.7766 | 0.7235 |
| mixed | adaptive_cost_sensitive | 10 | 0.5960 | 0.7491 |
| mixed | cluster_under | 2 | 0.5658 | 0.7940 |
| mixed | fast_iht | 5 | 0.5450 | 0.7321 |
| mixed | native_smote_routed | 3 | 0.6069 | 0.7120 |
| mixed | smote_enc | 3 | 0.8541 | 0.8278 |
| mixed | smote_enc_cluster | 4 | 0.8293 | 0.8109 |
| mixed | smote_enc_gower_enn | 4 | 0.8452 | 0.8237 |
| mixed | threshold_calibration | 3 | 0.3143 | 0.7044 |

## 5. Stabilitas Multi-Seed Joint-3

| classifier | ap_mean | ap_std | ba_mean | ba_std | rec_mean | spec_mean |
| --- | --- | --- | --- | --- | --- | --- |
| cat | 0.6637 | 0.0163 | 0.7636 | 0.0125 | 0.7733 | 0.7540 |
| stack | 0.6554 | 0.0240 | 0.7783 | 0.0166 | 0.7582 | 0.7985 |
| svm | 0.6597 | 0.0242 | 0.7507 | 0.0269 | 0.7609 | 0.7405 |

## 6. Uji Statistik Non-Parametrik

### Friedman Test

| stage | test | metric | n_blocks | k | p |
| --- | --- | --- | --- | --- | --- |
| at160_vs_baselines | friedman_architectures | test_average_precision | 36 | 7 | 0.0000 |
| at160_vs_baselines | friedman_architectures | test_balanced_accuracy | 36 | 7 | 0.0000 |
| at160_vs_baselines | friedman_architectures | test_recall | 36 | 7 | 0.0441 |
| at160_vs_baselines | friedman_architectures | test_precision | 36 | 7 | 0.0030 |
| at160_vs_baselines | friedman_architectures | test_specificity | 36 | 7 | 0.0269 |
| at160_vs_baselines | friedman_architectures | test_f1 | 36 | 7 | 0.0002 |
| at160_vs_baselines | friedman_architectures | test_mcc | 36 | 7 | 0.0000 |
| full_t10_ablation | friedman_architectures | test_average_precision | 36 | 7 | 0.0000 |
| full_t10_ablation | friedman_architectures | test_balanced_accuracy | 36 | 7 | 0.0009 |
| full_t10_ablation | friedman_architectures | test_recall | 36 | 7 | 0.1218 |
| full_t10_ablation | friedman_architectures | test_precision | 36 | 7 | 0.0151 |
| full_t10_ablation | friedman_architectures | test_specificity | 36 | 7 | 0.0399 |
| full_t10_ablation | friedman_architectures | test_f1 | 36 | 7 | 0.0070 |
| full_t10_ablation | friedman_architectures | test_mcc | 36 | 7 | 0.0026 |

### Nemenyi Mean Ranks

| stage | metric | group | mean_rank | n_blocks | cd |
| --- | --- | --- | --- | --- | --- |
| at160_vs_baselines | test_average_precision | FS_only (BMAO) | 4.8333 | 36 | 1.5016 |
| at160_vs_baselines | test_average_precision | HPO_only (SGO) | 3.0417 | 36 | 1.5016 |
| at160_vs_baselines | test_average_precision | Joint2_FS_HPO (BMAO+SGO) | 3.5833 | 36 | 1.5016 |
| at160_vs_baselines | test_average_precision | Imb_only (PMG-SGO) | 4.2500 | 36 | 1.5016 |
| at160_vs_baselines | test_average_precision | Joint2_Imb_FS (PMG-SGO) | 5.0000 | 36 | 1.5016 |
| at160_vs_baselines | test_average_precision | Joint2_Imb_HPO (PMG-SGO) | 2.7917 | 36 | 1.5016 |
| at160_vs_baselines | test_average_precision | Joint3_Proposed (PMG-SGO) | 4.5000 | 36 | 1.5016 |
| at160_vs_baselines | test_balanced_accuracy | FS_only (BMAO) | 4.1944 | 36 | 1.5016 |
| at160_vs_baselines | test_balanced_accuracy | HPO_only (SGO) | 2.9306 | 36 | 1.5016 |
| at160_vs_baselines | test_balanced_accuracy | Joint2_FS_HPO (BMAO+SGO) | 3.5833 | 36 | 1.5016 |
| at160_vs_baselines | test_balanced_accuracy | Imb_only (PMG-SGO) | 3.7222 | 36 | 1.5016 |
| at160_vs_baselines | test_balanced_accuracy | Joint2_Imb_FS (PMG-SGO) | 5.4583 | 36 | 1.5016 |
| at160_vs_baselines | test_balanced_accuracy | Joint2_Imb_HPO (PMG-SGO) | 3.1944 | 36 | 1.5016 |
| at160_vs_baselines | test_balanced_accuracy | Joint3_Proposed (PMG-SGO) | 4.9167 | 36 | 1.5016 |
| full_t10_ablation | test_average_precision | FS_only (BMAO) | 4.6944 | 36 | 1.5016 |
| full_t10_ablation | test_average_precision | HPO_only (SGO) | 3.0139 | 36 | 1.5016 |
| full_t10_ablation | test_average_precision | Joint2_FS_HPO (BMAO+SGO) | 3.3889 | 36 | 1.5016 |
| full_t10_ablation | test_average_precision | Imb_only (PMG-SGO) | 4.1944 | 36 | 1.5016 |
| full_t10_ablation | test_average_precision | Joint2_Imb_FS (PMG-SGO) | 5.1944 | 36 | 1.5016 |
| full_t10_ablation | test_average_precision | Joint2_Imb_HPO (PMG-SGO) | 3.0694 | 36 | 1.5016 |
| full_t10_ablation | test_average_precision | Joint3_Proposed (PMG-SGO) | 4.4444 | 36 | 1.5016 |
| full_t10_ablation | test_balanced_accuracy | FS_only (BMAO) | 4.3056 | 36 | 1.5016 |
| full_t10_ablation | test_balanced_accuracy | HPO_only (SGO) | 2.9444 | 36 | 1.5016 |
| full_t10_ablation | test_balanced_accuracy | Joint2_FS_HPO (BMAO+SGO) | 3.6944 | 36 | 1.5016 |
| full_t10_ablation | test_balanced_accuracy | Imb_only (PMG-SGO) | 4.0139 | 36 | 1.5016 |
| full_t10_ablation | test_balanced_accuracy | Joint2_Imb_FS (PMG-SGO) | 4.9444 | 36 | 1.5016 |
| full_t10_ablation | test_balanced_accuracy | Joint2_Imb_HPO (PMG-SGO) | 3.4583 | 36 | 1.5016 |
| full_t10_ablation | test_balanced_accuracy | Joint3_Proposed (PMG-SGO) | 4.6389 | 36 | 1.5016 |

### Wilcoxon + Holm-Bonferroni

| n | mean_a | mean_b | mean_diff | p_wilcoxon | comparison | metric | family | p_holm | sig_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 36 | 0.6511 | 0.6425 | 0.0086 | 0.3707 | Joint3_vs_FS_only (BMAO) | test_average_precision | at160_vs_baselines | 0.7415 | 0 |
| 36 | 0.6511 | 0.6660 | -0.0149 | 0.0074 | Joint3_vs_HPO_only (SGO) | test_average_precision | at160_vs_baselines | 0.0369 | 1 |
| 36 | 0.6511 | 0.6613 | -0.0102 | 0.0348 | Joint3_vs_Joint2_FS_HPO (BMAO+SGO) | test_average_precision | at160_vs_baselines | 0.1393 | 0 |
| 36 | 0.6511 | 0.6472 | 0.0039 | 0.6694 | Joint3_vs_Imb_only (PMG-SGO) | test_average_precision | at160_vs_baselines | 0.7415 | 0 |
| 36 | 0.6511 | 0.6306 | 0.0205 | 0.0825 | Joint3_vs_Joint2_Imb_FS (PMG-SGO) | test_average_precision | at160_vs_baselines | 0.2476 | 0 |
| 36 | 0.6511 | 0.6712 | -0.0201 | 0.0005 | Joint3_vs_Joint2_Imb_HPO (PMG-SGO) | test_average_precision | at160_vs_baselines | 0.0031 | 1 |
| 36 | 0.7606 | 0.7642 | -0.0036 | 0.6151 | Joint3_vs_FS_only (BMAO) | test_balanced_accuracy | at160_vs_baselines | 0.6151 | 0 |
| 36 | 0.7606 | 0.7873 | -0.0267 | 0.0003 | Joint3_vs_HPO_only (SGO) | test_balanced_accuracy | at160_vs_baselines | 0.0015 | 1 |
| 36 | 0.7606 | 0.7727 | -0.0121 | 0.0144 | Joint3_vs_Joint2_FS_HPO (BMAO+SGO) | test_balanced_accuracy | at160_vs_baselines | 0.0575 | 0 |
| 36 | 0.7606 | 0.7772 | -0.0167 | 0.0478 | Joint3_vs_Imb_only (PMG-SGO) | test_balanced_accuracy | at160_vs_baselines | 0.1433 | 0 |
| 36 | 0.7606 | 0.7437 | 0.0169 | 0.0690 | Joint3_vs_Joint2_Imb_FS (PMG-SGO) | test_balanced_accuracy | at160_vs_baselines | 0.1433 | 0 |
| 36 | 0.7606 | 0.7813 | -0.0207 | 0.0033 | Joint3_vs_Joint2_Imb_HPO (PMG-SGO) | test_balanced_accuracy | at160_vs_baselines | 0.0164 | 1 |
| 36 | 0.7474 | 0.7588 | -0.0114 | 0.7611 | Joint3_vs_FS_only (BMAO) | test_recall | at160_vs_baselines | 1.0000 | 0 |
| 36 | 0.7474 | 0.7763 | -0.0289 | 0.1079 | Joint3_vs_HPO_only (SGO) | test_recall | at160_vs_baselines | 0.6473 | 0 |
| 36 | 0.7474 | 0.7715 | -0.0241 | 0.1586 | Joint3_vs_Joint2_FS_HPO (BMAO+SGO) | test_recall | at160_vs_baselines | 0.7928 | 0 |
| 36 | 0.7474 | 0.7668 | -0.0194 | 0.3426 | Joint3_vs_Imb_only (PMG-SGO) | test_recall | at160_vs_baselines | 1.0000 | 0 |
| 36 | 0.7474 | 0.7241 | 0.0233 | 0.1588 | Joint3_vs_Joint2_Imb_FS (PMG-SGO) | test_recall | at160_vs_baselines | 0.7928 | 0 |
| 36 | 0.7474 | 0.7594 | -0.0120 | 0.6264 | Joint3_vs_Joint2_Imb_HPO (PMG-SGO) | test_recall | at160_vs_baselines | 1.0000 | 0 |
| 36 | 0.5789 | 0.5786 | 0.0003 | 0.5497 | Joint3_vs_FS_only (BMAO) | test_precision | at160_vs_baselines | 1.0000 | 0 |
| 36 | 0.5789 | 0.6073 | -0.0283 | 0.0041 | Joint3_vs_HPO_only (SGO) | test_precision | at160_vs_baselines | 0.0247 | 1 |
| 36 | 0.5789 | 0.5860 | -0.0071 | 0.2248 | Joint3_vs_Joint2_FS_HPO (BMAO+SGO) | test_precision | at160_vs_baselines | 0.6744 | 0 |
| 36 | 0.5789 | 0.5975 | -0.0185 | 0.0209 | Joint3_vs_Imb_only (PMG-SGO) | test_precision | at160_vs_baselines | 0.0837 | 0 |
| 36 | 0.5789 | 0.5691 | 0.0098 | 0.5776 | Joint3_vs_Joint2_Imb_FS (PMG-SGO) | test_precision | at160_vs_baselines | 1.0000 | 0 |
| 36 | 0.5789 | 0.6129 | -0.0340 | 0.0071 | Joint3_vs_Joint2_Imb_HPO (PMG-SGO) | test_precision | at160_vs_baselines | 0.0354 | 1 |
| 36 | 0.7737 | 0.7696 | 0.0042 | 0.9851 | Joint3_vs_FS_only (BMAO) | test_specificity | at160_vs_baselines | 1.0000 | 0 |
| 36 | 0.7737 | 0.7982 | -0.0245 | 0.0715 | Joint3_vs_HPO_only (SGO) | test_specificity | at160_vs_baselines | 0.3577 | 0 |
| 36 | 0.7737 | 0.7739 | -0.0002 | 0.8663 | Joint3_vs_Joint2_FS_HPO (BMAO+SGO) | test_specificity | at160_vs_baselines | 1.0000 | 0 |
| 36 | 0.7737 | 0.7877 | -0.0139 | 0.2519 | Joint3_vs_Imb_only (PMG-SGO) | test_specificity | at160_vs_baselines | 1.0000 | 0 |
| 36 | 0.7737 | 0.7633 | 0.0104 | 0.5495 | Joint3_vs_Joint2_Imb_FS (PMG-SGO) | test_specificity | at160_vs_baselines | 1.0000 | 0 |
| 36 | 0.7737 | 0.8031 | -0.0294 | 0.0507 | Joint3_vs_Joint2_Imb_HPO (PMG-SGO) | test_specificity | at160_vs_baselines | 0.3041 | 0 |
| 36 | 0.6307 | 0.6306 | 0.0001 | 0.9567 | Joint3_vs_FS_only (BMAO) | test_f1 | at160_vs_baselines | 0.9567 | 0 |
| 36 | 0.6307 | 0.6561 | -0.0255 | 0.0016 | Joint3_vs_HPO_only (SGO) | test_f1 | at160_vs_baselines | 0.0098 | 1 |
| 36 | 0.6307 | 0.6393 | -0.0087 | 0.0699 | Joint3_vs_Joint2_FS_HPO (BMAO+SGO) | test_f1 | at160_vs_baselines | 0.2798 | 0 |
| 36 | 0.6307 | 0.6448 | -0.0141 | 0.1079 | Joint3_vs_Imb_only (PMG-SGO) | test_f1 | at160_vs_baselines | 0.3238 | 0 |
| 36 | 0.6307 | 0.6153 | 0.0154 | 0.1318 | Joint3_vs_Joint2_Imb_FS (PMG-SGO) | test_f1 | at160_vs_baselines | 0.3238 | 0 |
| 36 | 0.6307 | 0.6480 | -0.0174 | 0.0394 | Joint3_vs_Joint2_Imb_HPO (PMG-SGO) | test_f1 | at160_vs_baselines | 0.1969 | 0 |
| 36 | 0.4814 | 0.4837 | -0.0023 | 0.8015 | Joint3_vs_FS_only (BMAO) | test_mcc | at160_vs_baselines | 0.8015 | 0 |
| 36 | 0.4814 | 0.5285 | -0.0470 | 0.0005 | Joint3_vs_HPO_only (SGO) | test_mcc | at160_vs_baselines | 0.0031 | 1 |
| 36 | 0.4814 | 0.4985 | -0.0170 | 0.0386 | Joint3_vs_Joint2_FS_HPO (BMAO+SGO) | test_mcc | at160_vs_baselines | 0.1543 | 0 |
| 36 | 0.4814 | 0.5103 | -0.0289 | 0.0644 | Joint3_vs_Imb_only (PMG-SGO) | test_mcc | at160_vs_baselines | 0.1856 | 0 |
| 36 | 0.4814 | 0.4486 | 0.0329 | 0.0619 | Joint3_vs_Joint2_Imb_FS (PMG-SGO) | test_mcc | at160_vs_baselines | 0.1856 | 0 |
| 36 | 0.4814 | 0.5175 | -0.0360 | 0.0075 | Joint3_vs_Joint2_Imb_HPO (PMG-SGO) | test_mcc | at160_vs_baselines | 0.0373 | 1 |

## 7. Daftar Figur & Catatan XAI

- `figures_v3/fig1_ablation_comparison.png`
- `figures_v3/fig2_pr_specificity_tradeoff.png`
- `figures_v3/fig3_pmg_sgo_4groups_and_patience.png`
- `figures_v3/fig4_feature_regime_routing.png`
- `figures_v3/fig5_convergence_pmg_sgo.png`
- `figures_v3/fig6_multiseed_stability.png`
- `figures_v3/fig7_equal_budget_160_vs_v21.png`
- XAI target cleveland: rf (smote_enc, AP=0.9300)
- XAI target framingham: cat (threshold_calibration, AP=0.3240)
