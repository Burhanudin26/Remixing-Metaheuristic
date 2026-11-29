# REPORT_Q1_ABLATIONS — Pembuktian Kausal PMG-SGO & Fitness `F_AP+BA` (3-Seed Parity)

**Tujuan Ilmiah:**
1. **Sub-Eksperimen A (`Imb-Only`, budget identik `200 eval`, `F_AP+BA`, `cat/svm/stack`, 3 seed):** Memisahkan kontribusi **murni algoritma `PMG-SGO`** (*Multi-Group + Patience*) vs **`Standard SGO`** (*Single-Group*) vs **`Optuna (TPE)`** pada ruang pencarian kategorikal-kontinu *imbalance*.
2. **Sub-Eksperimen B (Causal *Fitness-Swap* pada 4 Paper Referensi, 3 seed):** Menguji apa yang terjadi bila keempat paper referensi dijalankan ulang dengan **algoritma & skema imbalance aslinya**, hanya mengganti *fitness* ke `F_AP+BA`, lalu memisahkan efek `Delta_Fitness` vs `Delta_Imbalance+Calibration`.

## 1. Sub-Eksperimen A: Ablasi Optimizer Murni pada `Imb-Only`

### 1A. Ringkasan Performa Lintas 3 Strata

| Stratum | Optimizer | N_Blocks | Val_BestFit | AP | BA | Recall_Pos | Recall_Neg(Spec) | F1 | MCC | Opt_Sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | pmg_sgo | 54 | 0.2902 | 0.6603 | 0.7832 | 0.7811 | 0.7853 | 0.6525 | 0.5211 | 60.3188 |
| all_6_datasets | std_sgo | 54 | 0.2886 | 0.6702 | 0.7860 | 0.7974 | 0.7747 | 0.6533 | 0.5221 | 58.5714 |
| all_6_datasets | optuna_tpe | 54 | 0.2859 | 0.6666 | 0.7844 | 0.8003 | 0.7685 | 0.6506 | 0.5187 | 56.2128 |
| data_balance | pmg_sgo | 27 | 0.1852 | 0.8363 | 0.8267 | 0.8325 | 0.8208 | 0.8172 | 0.6532 | 47.5820 |
| data_balance | std_sgo | 27 | 0.1867 | 0.8401 | 0.8284 | 0.8404 | 0.8164 | 0.8196 | 0.6556 | 37.0477 |
| data_balance | optuna_tpe | 27 | 0.1850 | 0.8406 | 0.8260 | 0.8362 | 0.8159 | 0.8175 | 0.6513 | 39.2539 |
| data_imbalance | pmg_sgo | 27 | 0.3952 | 0.4843 | 0.7398 | 0.7297 | 0.7498 | 0.4878 | 0.3890 | 73.0556 |
| data_imbalance | std_sgo | 27 | 0.3905 | 0.5002 | 0.7436 | 0.7544 | 0.7329 | 0.4870 | 0.3885 | 80.0951 |
| data_imbalance | optuna_tpe | 27 | 0.3868 | 0.4925 | 0.7427 | 0.7644 | 0.7211 | 0.4837 | 0.3860 | 73.1716 |

### 1B. Distribusi Paradigma Imbalance Pemenang

| Optimizer | N_Runs | oversampling | undersampling | hybrid | algorithm_level |
| --- | --- | --- | --- | --- | --- |
| pmg_sgo | 54 | 4 (7.4%) | 21 (38.9%) | 7 (13.0%) | 22 (40.7%) |
| std_sgo | 54 | 2 (3.7%) | 24 (44.4%) | 13 (24.1%) | 15 (27.8%) |
| optuna_tpe | 54 | 2 (3.7%) | 15 (27.8%) | 14 (25.9%) | 23 (42.6%) |

### 1C. Uji Friedman 3-Way (`PMG-SGO` vs `Standard SGO` vs `Optuna TPE`)

| stratum | metric | n_blocks | k | p |
| --- | --- | --- | --- | --- |
| all_6_datasets | test_average_precision | 54 | 3 | 0.0011 |
| all_6_datasets | test_balanced_accuracy | 54 | 3 | 0.3790 |
| all_6_datasets | test_recall | 54 | 3 | 0.1660 |
| all_6_datasets | test_specificity | 54 | 3 | 0.0883 |
| all_6_datasets | test_f1 | 54 | 3 | 0.7470 |
| all_6_datasets | test_mcc | 54 | 3 | 0.4640 |
| all_6_datasets | best_fit | 54 | 3 | 0.0000 |
| data_balance | test_average_precision | 27 | 3 | 0.0599 |
| data_balance | test_balanced_accuracy | 27 | 3 | 0.3510 |
| data_balance | test_recall | 27 | 3 | 0.2448 |
| data_balance | test_specificity | 27 | 3 | 0.3342 |
| data_balance | test_f1 | 27 | 3 | 0.1375 |
| data_balance | test_mcc | 27 | 3 | 0.3510 |
| data_balance | best_fit | 27 | 3 | 0.0037 |
| data_imbalance | test_average_precision | 27 | 3 | 0.0073 |
| data_imbalance | test_balanced_accuracy | 27 | 3 | 0.6873 |
| data_imbalance | test_recall | 27 | 3 | 0.4466 |
| data_imbalance | test_specificity | 27 | 3 | 0.2574 |
| data_imbalance | test_f1 | 27 | 3 | 0.8330 |
| data_imbalance | test_mcc | 27 | 3 | 0.8825 |
| data_imbalance | best_fit | 27 | 3 | 0.0001 |

### 1D. Peringkat Rata-Rata Nemenyi

| stratum | metric | optimizer | mean_rank | n_blocks | cd |
| --- | --- | --- | --- | --- | --- |
| all_6_datasets | test_average_precision | pmg_sgo | 2.3796 | 54 | 0.4509 |
| all_6_datasets | test_average_precision | std_sgo | 1.7037 | 54 | 0.4509 |
| all_6_datasets | test_average_precision | optuna_tpe | 1.9167 | 54 | 0.4509 |
| all_6_datasets | test_balanced_accuracy | pmg_sgo | 2.1296 | 54 | 0.4509 |
| all_6_datasets | test_balanced_accuracy | std_sgo | 1.8981 | 54 | 0.4509 |
| all_6_datasets | test_balanced_accuracy | optuna_tpe | 1.9722 | 54 | 0.4509 |
| all_6_datasets | test_recall | pmg_sgo | 2.1574 | 54 | 0.4509 |
| all_6_datasets | test_recall | std_sgo | 1.9907 | 54 | 0.4509 |
| all_6_datasets | test_recall | optuna_tpe | 1.8519 | 54 | 0.4509 |
| all_6_datasets | best_fit | pmg_sgo | 2.2130 | 54 | 0.4509 |
| all_6_datasets | best_fit | std_sgo | 2.2870 | 54 | 0.4509 |
| all_6_datasets | best_fit | optuna_tpe | 1.5000 | 54 | 0.4509 |
| data_balance | test_average_precision | pmg_sgo | 2.3519 | 27 | 0.6377 |
| data_balance | test_average_precision | std_sgo | 1.8519 | 27 | 0.6377 |
| data_balance | test_average_precision | optuna_tpe | 1.7963 | 27 | 0.6377 |
| data_balance | test_balanced_accuracy | pmg_sgo | 2.1296 | 27 | 0.6377 |
| data_balance | test_balanced_accuracy | std_sgo | 1.8333 | 27 | 0.6377 |
| data_balance | test_balanced_accuracy | optuna_tpe | 2.0370 | 27 | 0.6377 |
| data_balance | test_recall | pmg_sgo | 2.1852 | 27 | 0.6377 |
| data_balance | test_recall | std_sgo | 1.9259 | 27 | 0.6377 |
| data_balance | test_recall | optuna_tpe | 1.8889 | 27 | 0.6377 |
| data_balance | best_fit | pmg_sgo | 1.8704 | 27 | 0.6377 |
| data_balance | best_fit | std_sgo | 2.5000 | 27 | 0.6377 |
| data_balance | best_fit | optuna_tpe | 1.6296 | 27 | 0.6377 |
| data_imbalance | test_average_precision | pmg_sgo | 2.4074 | 27 | 0.6377 |
| data_imbalance | test_average_precision | std_sgo | 1.5556 | 27 | 0.6377 |
| data_imbalance | test_average_precision | optuna_tpe | 2.0370 | 27 | 0.6377 |
| data_imbalance | test_balanced_accuracy | pmg_sgo | 2.1296 | 27 | 0.6377 |
| data_imbalance | test_balanced_accuracy | std_sgo | 1.9630 | 27 | 0.6377 |
| data_imbalance | test_balanced_accuracy | optuna_tpe | 1.9074 | 27 | 0.6377 |
| data_imbalance | test_recall | pmg_sgo | 2.1296 | 27 | 0.6377 |
| data_imbalance | test_recall | std_sgo | 2.0556 | 27 | 0.6377 |
| data_imbalance | test_recall | optuna_tpe | 1.8148 | 27 | 0.6377 |
| data_imbalance | best_fit | pmg_sgo | 2.5556 | 27 | 0.6377 |
| data_imbalance | best_fit | std_sgo | 2.0741 | 27 | 0.6377 |
| data_imbalance | best_fit | optuna_tpe | 1.3704 | 27 | 0.6377 |

### 1E. Uji Wilcoxon + Holm-Bonferroni (`Opt_A` vs `Opt_B`)

| stratum | comparison | metric | n | mean_a | mean_b | mean_diff | p_wilcoxon | p_holm | sig_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | pmg_sgo_vs_std_sgo | test_average_precision | 54 | 0.6603 | 0.6702 | -0.0099 | 0.0076 | 0.0227 | 1 |
| all_6_datasets | pmg_sgo_vs_optuna_tpe | test_average_precision | 54 | 0.6603 | 0.6666 | -0.0063 | 0.0316 | 0.0632 | 0 |
| all_6_datasets | std_sgo_vs_optuna_tpe | test_average_precision | 54 | 0.6702 | 0.6666 | 0.0036 | 0.0899 | 0.0899 | 0 |
| all_6_datasets | pmg_sgo_vs_std_sgo | test_balanced_accuracy | 54 | 0.7832 | 0.7860 | -0.0028 | 0.3357 | 1.0000 | 0 |
| all_6_datasets | pmg_sgo_vs_optuna_tpe | test_balanced_accuracy | 54 | 0.7832 | 0.7844 | -0.0012 | 0.6891 | 1.0000 | 0 |
| all_6_datasets | std_sgo_vs_optuna_tpe | test_balanced_accuracy | 54 | 0.7860 | 0.7844 | 0.0016 | 0.4897 | 1.0000 | 0 |
| all_6_datasets | pmg_sgo_vs_std_sgo | test_recall | 54 | 0.7811 | 0.7974 | -0.0163 | 0.1895 | 0.3790 | 0 |
| all_6_datasets | pmg_sgo_vs_optuna_tpe | test_recall | 54 | 0.7811 | 0.8003 | -0.0192 | 0.0835 | 0.2504 | 0 |
| all_6_datasets | std_sgo_vs_optuna_tpe | test_recall | 54 | 0.7974 | 0.8003 | -0.0029 | 0.6112 | 0.6112 | 0 |
| all_6_datasets | pmg_sgo_vs_std_sgo | test_specificity | 54 | 0.7853 | 0.7747 | 0.0107 | 0.1991 | 0.3983 | 0 |
| all_6_datasets | pmg_sgo_vs_optuna_tpe | test_specificity | 54 | 0.7853 | 0.7685 | 0.0168 | 0.0457 | 0.1370 | 0 |
| all_6_datasets | std_sgo_vs_optuna_tpe | test_specificity | 54 | 0.7747 | 0.7685 | 0.0062 | 0.2944 | 0.3983 | 0 |
| all_6_datasets | pmg_sgo_vs_std_sgo | test_f1 | 54 | 0.6525 | 0.6533 | -0.0008 | 0.5779 | 1.0000 | 0 |
| all_6_datasets | pmg_sgo_vs_optuna_tpe | test_f1 | 54 | 0.6525 | 0.6506 | 0.0019 | 0.8074 | 1.0000 | 0 |
| all_6_datasets | std_sgo_vs_optuna_tpe | test_f1 | 54 | 0.6533 | 0.6506 | 0.0027 | 0.3534 | 1.0000 | 0 |
| all_6_datasets | pmg_sgo_vs_std_sgo | test_mcc | 54 | 0.5211 | 0.5221 | -0.0010 | 0.6126 | 1.0000 | 0 |
| all_6_datasets | pmg_sgo_vs_optuna_tpe | test_mcc | 54 | 0.5211 | 0.5187 | 0.0024 | 0.8268 | 1.0000 | 0 |
| all_6_datasets | std_sgo_vs_optuna_tpe | test_mcc | 54 | 0.5221 | 0.5187 | 0.0034 | 0.2672 | 0.8017 | 0 |
| all_6_datasets | pmg_sgo_vs_std_sgo | best_fit | 54 | 0.2902 | 0.2886 | 0.0017 | 0.5861 | 0.5861 | 0 |
| all_6_datasets | pmg_sgo_vs_optuna_tpe | best_fit | 54 | 0.2902 | 0.2859 | 0.0043 | 0.0001 | 0.0003 | 1 |
| all_6_datasets | std_sgo_vs_optuna_tpe | best_fit | 54 | 0.2886 | 0.2859 | 0.0027 | 0.0003 | 0.0006 | 1 |
| data_balance | pmg_sgo_vs_std_sgo | test_average_precision | 27 | 0.8363 | 0.8401 | -0.0038 | 0.1985 | 0.3971 | 0 |
| data_balance | pmg_sgo_vs_optuna_tpe | test_average_precision | 27 | 0.8363 | 0.8406 | -0.0043 | 0.0693 | 0.2080 | 0 |
| data_balance | std_sgo_vs_optuna_tpe | test_average_precision | 27 | 0.8401 | 0.8406 | -0.0004 | 0.8583 | 0.8583 | 0 |
| data_balance | pmg_sgo_vs_std_sgo | test_balanced_accuracy | 27 | 0.8267 | 0.8284 | -0.0017 | 0.3604 | 1.0000 | 0 |
| data_balance | pmg_sgo_vs_optuna_tpe | test_balanced_accuracy | 27 | 0.8267 | 0.8260 | 0.0006 | 1.0000 | 1.0000 | 0 |
| data_balance | std_sgo_vs_optuna_tpe | test_balanced_accuracy | 27 | 0.8284 | 0.8260 | 0.0023 | 0.3819 | 1.0000 | 0 |
| data_balance | pmg_sgo_vs_std_sgo | test_recall | 27 | 0.8325 | 0.8404 | -0.0079 | 0.1978 | 0.5934 | 0 |
| data_balance | pmg_sgo_vs_optuna_tpe | test_recall | 27 | 0.8325 | 0.8362 | -0.0037 | 0.3295 | 0.6589 | 0 |
| data_balance | std_sgo_vs_optuna_tpe | test_recall | 27 | 0.8404 | 0.8362 | 0.0042 | 0.6456 | 0.6589 | 0 |
| data_balance | pmg_sgo_vs_std_sgo | test_specificity | 27 | 0.8208 | 0.8164 | 0.0044 | 0.4600 | 0.9201 | 0 |
| data_balance | pmg_sgo_vs_optuna_tpe | test_specificity | 27 | 0.8208 | 0.8159 | 0.0049 | 0.1381 | 0.4144 | 0 |
| data_balance | std_sgo_vs_optuna_tpe | test_specificity | 27 | 0.8164 | 0.8159 | 0.0005 | 0.6653 | 0.9201 | 0 |
| data_balance | pmg_sgo_vs_std_sgo | test_f1 | 27 | 0.8172 | 0.8196 | -0.0023 | 0.2860 | 0.8579 | 0 |
| data_balance | pmg_sgo_vs_optuna_tpe | test_f1 | 27 | 0.8172 | 0.8175 | -0.0002 | 0.5321 | 1.0000 | 0 |
| data_balance | std_sgo_vs_optuna_tpe | test_f1 | 27 | 0.8196 | 0.8175 | 0.0021 | 0.7267 | 1.0000 | 0 |
| data_balance | pmg_sgo_vs_std_sgo | test_mcc | 27 | 0.6532 | 0.6556 | -0.0023 | 0.5277 | 1.0000 | 0 |
| data_balance | pmg_sgo_vs_optuna_tpe | test_mcc | 27 | 0.6532 | 0.6513 | 0.0019 | 0.8647 | 1.0000 | 0 |
| data_balance | std_sgo_vs_optuna_tpe | test_mcc | 27 | 0.6556 | 0.6513 | 0.0042 | 0.4015 | 1.0000 | 0 |
| data_balance | pmg_sgo_vs_std_sgo | best_fit | 27 | 0.1852 | 0.1867 | -0.0015 | 0.0059 | 0.0176 | 1 |
| data_balance | pmg_sgo_vs_optuna_tpe | best_fit | 27 | 0.1852 | 0.1850 | 0.0002 | 0.7496 | 0.7496 | 0 |
| data_balance | std_sgo_vs_optuna_tpe | best_fit | 27 | 0.1867 | 0.1850 | 0.0017 | 0.0149 | 0.0298 | 1 |
| data_imbalance | pmg_sgo_vs_std_sgo | test_average_precision | 27 | 0.4843 | 0.5002 | -0.0159 | 0.0245 | 0.0643 | 0 |
| data_imbalance | pmg_sgo_vs_optuna_tpe | test_average_precision | 27 | 0.4843 | 0.4925 | -0.0083 | 0.2198 | 0.2198 | 0 |
| data_imbalance | std_sgo_vs_optuna_tpe | test_average_precision | 27 | 0.5002 | 0.4925 | 0.0077 | 0.0214 | 0.0643 | 0 |
| data_imbalance | pmg_sgo_vs_std_sgo | test_balanced_accuracy | 27 | 0.7398 | 0.7436 | -0.0039 | 0.5111 | 1.0000 | 0 |
| data_imbalance | pmg_sgo_vs_optuna_tpe | test_balanced_accuracy | 27 | 0.7398 | 0.7427 | -0.0029 | 0.6223 | 1.0000 | 0 |
| data_imbalance | std_sgo_vs_optuna_tpe | test_balanced_accuracy | 27 | 0.7436 | 0.7427 | 0.0009 | 0.7413 | 1.0000 | 0 |
| data_imbalance | pmg_sgo_vs_std_sgo | test_recall | 27 | 0.7297 | 0.7544 | -0.0247 | 0.3463 | 0.6926 | 0 |
| data_imbalance | pmg_sgo_vs_optuna_tpe | test_recall | 27 | 0.7297 | 0.7644 | -0.0346 | 0.1216 | 0.3648 | 0 |
| data_imbalance | std_sgo_vs_optuna_tpe | test_recall | 27 | 0.7544 | 0.7644 | -0.0100 | 0.4106 | 0.6926 | 0 |
| data_imbalance | pmg_sgo_vs_std_sgo | test_specificity | 27 | 0.7498 | 0.7329 | 0.0170 | 0.2530 | 0.5060 | 0 |
| data_imbalance | pmg_sgo_vs_optuna_tpe | test_specificity | 27 | 0.7498 | 0.7211 | 0.0288 | 0.0653 | 0.1958 | 0 |
| data_imbalance | std_sgo_vs_optuna_tpe | test_specificity | 27 | 0.7329 | 0.7211 | 0.0118 | 0.2939 | 0.5060 | 0 |
| data_imbalance | pmg_sgo_vs_std_sgo | test_f1 | 27 | 0.4878 | 0.4870 | 0.0008 | 0.9090 | 1.0000 | 0 |
| data_imbalance | pmg_sgo_vs_optuna_tpe | test_f1 | 27 | 0.4878 | 0.4837 | 0.0040 | 0.5805 | 1.0000 | 0 |
| data_imbalance | std_sgo_vs_optuna_tpe | test_f1 | 27 | 0.4870 | 0.4837 | 0.0032 | 0.4692 | 1.0000 | 0 |
| data_imbalance | pmg_sgo_vs_std_sgo | test_mcc | 27 | 0.3890 | 0.3885 | 0.0004 | 0.8639 | 1.0000 | 0 |
| data_imbalance | pmg_sgo_vs_optuna_tpe | test_mcc | 27 | 0.3890 | 0.3860 | 0.0030 | 0.8223 | 1.0000 | 0 |
| data_imbalance | std_sgo_vs_optuna_tpe | test_mcc | 27 | 0.3885 | 0.3860 | 0.0025 | 0.4091 | 1.0000 | 0 |
| data_imbalance | pmg_sgo_vs_std_sgo | best_fit | 27 | 0.3952 | 0.3905 | 0.0048 | 0.0082 | 0.0082 | 1 |
| data_imbalance | pmg_sgo_vs_optuna_tpe | best_fit | 27 | 0.3952 | 0.3868 | 0.0084 | 0.0000 | 0.0000 | 1 |
| data_imbalance | std_sgo_vs_optuna_tpe | best_fit | 27 | 0.3905 | 0.3868 | 0.0037 | 0.0036 | 0.0071 | 1 |

## 2. Sub-Eksperimen B: Dekomposisi Kausal *Fitness-Swap* pada 4 Paper Referensi

### 2A. Rantai Kausal Per Paper (`Original` -> `Paper + F_AP+BA` -> `Our Best V4 Imb+HPO Stack`)

| Stratum | Paper_Model | N | Orig_AP | Orig_BA | Orig_RecP | Orig_RecN | Swap_AP | Swap_BA | Swap_RecP | Swap_RecN | dFit_BA | dFit_RecP | OurBest_AP | OurBest_BA | OurBest_RecP | OurBest_RecN | dImb_BA | dImb_RecP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | Paper1_BEE_CatBoost | 18 | 0.6613 | 0.7495 | 0.6667 | 0.8324 | 0.6686 | 0.7819 | 0.7959 | 0.7679 | 0.0324 | 0.1292 | 0.6752 | 0.7901 | 0.7910 | 0.7891 | 0.0082 | -0.0049 |
| data_balance | Paper1_BEE_CatBoost | 9 | 0.8399 | 0.8109 | 0.8254 | 0.7963 | 0.8358 | 0.8206 | 0.8362 | 0.8049 | 0.0097 | 0.0108 | 0.8520 | 0.8300 | 0.8174 | 0.8426 | 0.0094 | -0.0188 |
| data_imbalance | Paper1_BEE_CatBoost | 9 | 0.4826 | 0.6882 | 0.5079 | 0.8685 | 0.5014 | 0.7432 | 0.7556 | 0.7308 | 0.0550 | 0.2477 | 0.4983 | 0.7501 | 0.7646 | 0.7356 | 0.0069 | 0.0090 |
| all_6_datasets | Paper2_MA_SVM | 18 | 0.6295 | 0.7076 | 0.5218 | 0.8935 | 0.6487 | 0.7057 | 0.5306 | 0.8808 | -0.0019 | 0.0088 | 0.6752 | 0.7901 | 0.7910 | 0.7891 | 0.0844 | 0.2604 |
| data_balance | Paper2_MA_SVM | 9 | 0.8519 | 0.8093 | 0.7982 | 0.8203 | 0.8321 | 0.7855 | 0.7681 | 0.8029 | -0.0238 | -0.0301 | 0.8520 | 0.8300 | 0.8174 | 0.8426 | 0.0445 | 0.0493 |
| data_imbalance | Paper2_MA_SVM | 9 | 0.4071 | 0.6060 | 0.2454 | 0.9666 | 0.4654 | 0.6259 | 0.2931 | 0.9587 | 0.0199 | 0.0477 | 0.4983 | 0.7501 | 0.7646 | 0.7356 | 0.1242 | 0.4715 |
| all_6_datasets | Paper3_IBSSA_Stack | 18 | 0.5409 | 0.6879 | 0.4933 | 0.8825 | 0.6127 | 0.7023 | 0.5067 | 0.8978 | 0.0144 | 0.0134 | 0.6752 | 0.7901 | 0.7910 | 0.7891 | 0.0878 | 0.2843 |
| data_balance | Paper3_IBSSA_Stack | 9 | 0.7616 | 0.7949 | 0.7852 | 0.8047 | 0.8193 | 0.8091 | 0.7820 | 0.8362 | 0.0141 | -0.0033 | 0.8520 | 0.8300 | 0.8174 | 0.8426 | 0.0209 | 0.0354 |
| data_imbalance | Paper3_IBSSA_Stack | 9 | 0.3202 | 0.5809 | 0.2014 | 0.9603 | 0.4062 | 0.5955 | 0.2315 | 0.9595 | 0.0146 | 0.0301 | 0.4983 | 0.7501 | 0.7646 | 0.7356 | 0.1546 | 0.5331 |
| all_6_datasets | Paper4_SGO_RF | 18 | 0.6647 | 0.7233 | 0.5535 | 0.8931 | 0.6546 | 0.7234 | 0.5502 | 0.8965 | 0.0000 | -0.0033 | 0.6752 | 0.7901 | 0.7910 | 0.7891 | 0.0667 | 0.2408 |
| data_balance | Paper4_SGO_RF | 9 | 0.8479 | 0.8159 | 0.8085 | 0.8233 | 0.8342 | 0.8247 | 0.8180 | 0.8314 | 0.0088 | 0.0096 | 0.8520 | 0.8300 | 0.8174 | 0.8426 | 0.0053 | -0.0006 |
| data_imbalance | Paper4_SGO_RF | 9 | 0.4815 | 0.6308 | 0.2986 | 0.9630 | 0.4750 | 0.6220 | 0.2824 | 0.9616 | -0.0088 | -0.0162 | 0.4983 | 0.7501 | 0.7646 | 0.7356 | 0.1281 | 0.4822 |

### 2B. Uji Wilcoxon Berpasangan (`Swap vs Original` & `Our Best vs Swap`)

| stratum | paper_model | comparison | metric | n | mean_a | mean_b | mean_diff | p_wilcoxon |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_average_precision | 18 | 0.6686 | 0.6613 | 0.0073 | 0.3927 |
| all_6_datasets | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_average_precision | 18 | 0.6752 | 0.6686 | 0.0066 | 0.2837 |
| all_6_datasets | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_balanced_accuracy | 18 | 0.7819 | 0.7495 | 0.0324 | 0.0395 |
| all_6_datasets | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 18 | 0.7901 | 0.7819 | 0.0082 | 0.3794 |
| all_6_datasets | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_recall | 18 | 0.7959 | 0.6667 | 0.1292 | 0.0636 |
| all_6_datasets | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_recall | 18 | 0.7910 | 0.7959 | -0.0049 | 0.6908 |
| all_6_datasets | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_specificity | 18 | 0.7679 | 0.8324 | -0.0645 | 0.0787 |
| all_6_datasets | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_specificity | 18 | 0.7891 | 0.7679 | 0.0212 | 0.2330 |
| all_6_datasets | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_f1 | 18 | 0.6465 | 0.6374 | 0.0092 | 0.4348 |
| all_6_datasets | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_f1 | 18 | 0.6564 | 0.6465 | 0.0098 | 0.1627 |
| all_6_datasets | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_mcc | 18 | 0.5108 | 0.4965 | 0.0143 | 0.4925 |
| all_6_datasets | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_mcc | 18 | 0.5303 | 0.5108 | 0.0195 | 0.2343 |
| data_balance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_average_precision | 9 | 0.8358 | 0.8399 | -0.0041 | 0.8203 |
| data_balance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_average_precision | 9 | 0.8520 | 0.8358 | 0.0162 | 0.0742 |
| data_balance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_balanced_accuracy | 9 | 0.8206 | 0.8109 | 0.0097 | 0.9102 |
| data_balance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 9 | 0.8300 | 0.8206 | 0.0094 | 0.5469 |
| data_balance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_recall | 9 | 0.8362 | 0.8254 | 0.0108 | 0.7188 |
| data_balance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_recall | 9 | 0.8174 | 0.8362 | -0.0188 | 0.1875 |
| data_balance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_specificity | 9 | 0.8049 | 0.7963 | 0.0086 | 0.7344 |
| data_balance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_specificity | 9 | 0.8426 | 0.8049 | 0.0377 | 0.2188 |
| data_balance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_f1 | 9 | 0.8108 | 0.8001 | 0.0107 | 0.9102 |
| data_balance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_f1 | 9 | 0.8207 | 0.8108 | 0.0099 | 0.1953 |
| data_balance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_mcc | 9 | 0.6405 | 0.6202 | 0.0203 | 0.9102 |
| data_balance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_mcc | 9 | 0.6612 | 0.6405 | 0.0208 | 0.5469 |
| data_imbalance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_average_precision | 9 | 0.5014 | 0.4826 | 0.0188 | 0.1641 |
| data_imbalance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_average_precision | 9 | 0.4983 | 0.5014 | -0.0031 | 1.0000 |
| data_imbalance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_balanced_accuracy | 9 | 0.7432 | 0.6882 | 0.0550 | 0.0234 |
| data_imbalance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 9 | 0.7501 | 0.7432 | 0.0069 | 0.8438 |
| data_imbalance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_recall | 9 | 0.7556 | 0.5079 | 0.2477 | 0.0391 |
| data_imbalance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_recall | 9 | 0.7646 | 0.7556 | 0.0090 | 0.8203 |
| data_imbalance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_specificity | 9 | 0.7308 | 0.8685 | -0.1377 | 0.0312 |
| data_imbalance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_specificity | 9 | 0.7356 | 0.7308 | 0.0048 | 0.9453 |
| data_imbalance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_f1 | 9 | 0.4823 | 0.4746 | 0.0076 | 0.7422 |
| data_imbalance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_f1 | 9 | 0.4921 | 0.4823 | 0.0098 | 0.5469 |
| data_imbalance | Paper1_BEE_CatBoost | Swap_FAPBA_vs_Original | test_mcc | 9 | 0.3811 | 0.3728 | 0.0082 | 0.3828 |
| data_imbalance | Paper1_BEE_CatBoost | OurBest_vs_Swap_FAPBA | test_mcc | 9 | 0.3994 | 0.3811 | 0.0183 | 0.5469 |
| all_6_datasets | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_average_precision | 18 | 0.6487 | 0.6295 | 0.0192 | 0.4951 |
| all_6_datasets | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_average_precision | 18 | 0.6752 | 0.6487 | 0.0264 | 0.1297 |
| all_6_datasets | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_balanced_accuracy | 18 | 0.7057 | 0.7076 | -0.0019 | 0.6874 |
| all_6_datasets | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 18 | 0.7901 | 0.7057 | 0.0844 | 0.0003 |
| all_6_datasets | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_recall | 18 | 0.5306 | 0.5218 | 0.0088 | 0.6415 |
| all_6_datasets | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_recall | 18 | 0.7910 | 0.5306 | 0.2604 | 0.0007 |
| all_6_datasets | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_specificity | 18 | 0.8808 | 0.8935 | -0.0127 | 0.4953 |
| all_6_datasets | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_specificity | 18 | 0.7891 | 0.8808 | -0.0917 | 0.0552 |
| all_6_datasets | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_f1 | 18 | 0.5535 | 0.5326 | 0.0208 | 0.7946 |
| all_6_datasets | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_f1 | 18 | 0.6564 | 0.5535 | 0.1029 | 0.0003 |
| all_6_datasets | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_mcc | 18 | 0.4437 | 0.4270 | 0.0167 | 0.7583 |
| all_6_datasets | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_mcc | 18 | 0.5303 | 0.4437 | 0.0866 | 0.0003 |
| data_balance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_average_precision | 9 | 0.8321 | 0.8519 | -0.0198 | 0.0977 |
| data_balance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_average_precision | 9 | 0.8520 | 0.8321 | 0.0199 | 0.2031 |
| data_balance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_balanced_accuracy | 9 | 0.7855 | 0.8093 | -0.0238 | 0.0078 |
| data_balance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 9 | 0.8300 | 0.7855 | 0.0445 | 0.0078 |
| data_balance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_recall | 9 | 0.7681 | 0.7982 | -0.0301 | 0.2031 |
| data_balance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_recall | 9 | 0.8174 | 0.7681 | 0.0493 | 0.0312 |
| data_balance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_specificity | 9 | 0.8029 | 0.8203 | -0.0174 | 0.6562 |
| data_balance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_specificity | 9 | 0.8426 | 0.8029 | 0.0397 | 0.2500 |
| data_balance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_f1 | 9 | 0.7699 | 0.7966 | -0.0266 | 0.0078 |
| data_balance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_f1 | 9 | 0.8207 | 0.7699 | 0.0507 | 0.0078 |
| data_balance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_mcc | 9 | 0.5726 | 0.6217 | -0.0491 | 0.0156 |
| data_balance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_mcc | 9 | 0.6612 | 0.5726 | 0.0887 | 0.0078 |
| data_imbalance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_average_precision | 9 | 0.4654 | 0.4071 | 0.0583 | 0.0391 |
| data_imbalance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_average_precision | 9 | 0.4983 | 0.4654 | 0.0330 | 0.3594 |
| data_imbalance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_balanced_accuracy | 9 | 0.6259 | 0.6060 | 0.0199 | 0.2031 |
| data_imbalance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 9 | 0.7501 | 0.6259 | 0.1242 | 0.0039 |
| data_imbalance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_recall | 9 | 0.2931 | 0.2454 | 0.0477 | 0.1562 |
| data_imbalance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_recall | 9 | 0.7646 | 0.2931 | 0.4715 | 0.0039 |
| data_imbalance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_specificity | 9 | 0.9587 | 0.9666 | -0.0079 | 0.6172 |
| data_imbalance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_specificity | 9 | 0.7356 | 0.9587 | -0.2231 | 0.0039 |
| data_imbalance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_f1 | 9 | 0.3370 | 0.2687 | 0.0683 | 0.1289 |
| data_imbalance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_f1 | 9 | 0.4921 | 0.3370 | 0.1551 | 0.0039 |
| data_imbalance | Paper2_MA_SVM | Swap_FAPBA_vs_Original | test_mcc | 9 | 0.3149 | 0.2323 | 0.0826 | 0.0742 |
| data_imbalance | Paper2_MA_SVM | OurBest_vs_Swap_FAPBA | test_mcc | 9 | 0.3994 | 0.3149 | 0.0845 | 0.0039 |
| all_6_datasets | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_average_precision | 18 | 0.6127 | 0.5409 | 0.0719 | 0.0016 |
| all_6_datasets | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_average_precision | 18 | 0.6752 | 0.6127 | 0.0624 | 0.0008 |
| all_6_datasets | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_balanced_accuracy | 18 | 0.7023 | 0.6879 | 0.0144 | 0.0962 |
| all_6_datasets | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 18 | 0.7901 | 0.7023 | 0.0878 | 0.0004 |
| all_6_datasets | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_recall | 18 | 0.5067 | 0.4933 | 0.0134 | 0.4845 |
| all_6_datasets | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_recall | 18 | 0.7910 | 0.5067 | 0.2843 | 0.0004 |
| all_6_datasets | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_specificity | 18 | 0.8978 | 0.8825 | 0.0154 | 0.2357 |
| all_6_datasets | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_specificity | 18 | 0.7891 | 0.8978 | -0.1087 | 0.0106 |
| all_6_datasets | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_f1 | 18 | 0.5254 | 0.5000 | 0.0254 | 0.0843 |
| all_6_datasets | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_f1 | 18 | 0.6564 | 0.5254 | 0.1309 | 0.0004 |
| all_6_datasets | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_mcc | 18 | 0.4242 | 0.3837 | 0.0405 | 0.0736 |
| all_6_datasets | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_mcc | 18 | 0.5303 | 0.4242 | 0.1061 | 0.0004 |
| data_balance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_average_precision | 9 | 0.8193 | 0.7616 | 0.0577 | 0.0781 |
| data_balance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_average_precision | 9 | 0.8520 | 0.8193 | 0.0327 | 0.0078 |
| data_balance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_balanced_accuracy | 9 | 0.8091 | 0.7949 | 0.0141 | 0.2500 |
| data_balance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 9 | 0.8300 | 0.8091 | 0.0209 | 0.0156 |
| data_balance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_recall | 9 | 0.7820 | 0.7852 | -0.0033 | 0.9375 |
| data_balance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_recall | 9 | 0.8174 | 0.7820 | 0.0354 | 0.0156 |
| data_balance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_specificity | 9 | 0.8362 | 0.8047 | 0.0315 | 0.1875 |
| data_balance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_specificity | 9 | 0.8426 | 0.8362 | 0.0064 | 0.6875 |
| data_balance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_f1 | 9 | 0.7959 | 0.7786 | 0.0173 | 0.4609 |
| data_balance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_f1 | 9 | 0.8207 | 0.7959 | 0.0247 | 0.0156 |
| data_balance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_mcc | 9 | 0.6212 | 0.5970 | 0.0242 | 0.5469 |
| data_balance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_mcc | 9 | 0.6612 | 0.6212 | 0.0400 | 0.0156 |
| data_imbalance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_average_precision | 9 | 0.4062 | 0.3202 | 0.0861 | 0.0078 |
| data_imbalance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_average_precision | 9 | 0.4983 | 0.4062 | 0.0921 | 0.0273 |
| data_imbalance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_balanced_accuracy | 9 | 0.5955 | 0.5809 | 0.0146 | 0.3125 |
| data_imbalance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 9 | 0.7501 | 0.5955 | 0.1546 | 0.0039 |
| data_imbalance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_recall | 9 | 0.2315 | 0.2014 | 0.0301 | 0.2500 |
| data_imbalance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_recall | 9 | 0.7646 | 0.2315 | 0.5331 | 0.0039 |
| data_imbalance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_specificity | 9 | 0.9595 | 0.9603 | -0.0008 | 0.7500 |
| data_imbalance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_specificity | 9 | 0.7356 | 0.9595 | -0.2239 | 0.0039 |
| data_imbalance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_f1 | 9 | 0.2549 | 0.2214 | 0.0335 | 0.2188 |
| data_imbalance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_f1 | 9 | 0.4921 | 0.2549 | 0.2371 | 0.0039 |
| data_imbalance | Paper3_IBSSA_Stack | Swap_FAPBA_vs_Original | test_mcc | 9 | 0.2272 | 0.1704 | 0.0568 | 0.2188 |
| data_imbalance | Paper3_IBSSA_Stack | OurBest_vs_Swap_FAPBA | test_mcc | 9 | 0.3994 | 0.2272 | 0.1722 | 0.0039 |
| all_6_datasets | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_average_precision | 18 | 0.6546 | 0.6647 | -0.0101 | 0.2288 |
| all_6_datasets | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_average_precision | 18 | 0.6752 | 0.6546 | 0.0206 | 0.0182 |
| all_6_datasets | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_balanced_accuracy | 18 | 0.7234 | 0.7233 | 0.0000 | 0.5321 |
| all_6_datasets | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 18 | 0.7901 | 0.7234 | 0.0667 | 0.0124 |
| all_6_datasets | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_recall | 18 | 0.5502 | 0.5535 | -0.0033 | 0.8784 |
| all_6_datasets | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_recall | 18 | 0.7910 | 0.5502 | 0.2408 | 0.0107 |
| all_6_datasets | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_specificity | 18 | 0.8965 | 0.8931 | 0.0034 | 0.3281 |
| all_6_datasets | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_specificity | 18 | 0.7891 | 0.8965 | -0.1074 | 0.0110 |
| all_6_datasets | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_f1 | 18 | 0.5604 | 0.5592 | 0.0012 | 0.6496 |
| all_6_datasets | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_f1 | 18 | 0.6564 | 0.5604 | 0.0960 | 0.0090 |
| all_6_datasets | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_mcc | 18 | 0.4681 | 0.4693 | -0.0012 | 0.9547 |
| all_6_datasets | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_mcc | 18 | 0.5303 | 0.4681 | 0.0622 | 0.0267 |
| data_balance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_average_precision | 9 | 0.8342 | 0.8479 | -0.0137 | 0.2031 |
| data_balance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_average_precision | 9 | 0.8520 | 0.8342 | 0.0178 | 0.0273 |
| data_balance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_balanced_accuracy | 9 | 0.8247 | 0.8159 | 0.0088 | 0.2500 |
| data_balance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 9 | 0.8300 | 0.8247 | 0.0053 | 0.3594 |
| data_balance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_recall | 9 | 0.8180 | 0.8085 | 0.0096 | 0.3125 |
| data_balance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_recall | 9 | 0.8174 | 0.8180 | -0.0006 | 0.8750 |
| data_balance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_specificity | 9 | 0.8314 | 0.8233 | 0.0081 | 0.2969 |
| data_balance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_specificity | 9 | 0.8426 | 0.8314 | 0.0112 | 0.7812 |
| data_balance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_f1 | 9 | 0.8142 | 0.8052 | 0.0090 | 0.3125 |
| data_balance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_f1 | 9 | 0.8207 | 0.8142 | 0.0064 | 0.2031 |
| data_balance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_mcc | 9 | 0.6519 | 0.6323 | 0.0196 | 0.2500 |
| data_balance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_mcc | 9 | 0.6612 | 0.6519 | 0.0093 | 0.3594 |
| data_imbalance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_average_precision | 9 | 0.4750 | 0.4815 | -0.0065 | 0.7344 |
| data_imbalance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_average_precision | 9 | 0.4983 | 0.4750 | 0.0233 | 0.2500 |
| data_imbalance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_balanced_accuracy | 9 | 0.6220 | 0.6308 | -0.0088 | 0.8125 |
| data_imbalance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_balanced_accuracy | 9 | 0.7501 | 0.6220 | 0.1281 | 0.0156 |
| data_imbalance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_recall | 9 | 0.2824 | 0.2986 | -0.0162 | 0.6250 |
| data_imbalance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_recall | 9 | 0.7646 | 0.2824 | 0.4822 | 0.0156 |
| data_imbalance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_specificity | 9 | 0.9616 | 0.9630 | -0.0014 | 0.6250 |
| data_imbalance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_specificity | 9 | 0.7356 | 0.9616 | -0.2260 | 0.0078 |
| data_imbalance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_f1 | 9 | 0.3065 | 0.3132 | -0.0067 | 0.8125 |
| data_imbalance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_f1 | 9 | 0.4921 | 0.3065 | 0.1856 | 0.0156 |
| data_imbalance | Paper4_SGO_RF | Swap_FAPBA_vs_Original | test_mcc | 9 | 0.2843 | 0.3063 | -0.0220 | 0.1094 |
| data_imbalance | Paper4_SGO_RF | OurBest_vs_Swap_FAPBA | test_mcc | 9 | 0.3994 | 0.2843 | 0.1151 | 0.0547 |

### 2C. Dampak Confusion Matrix pada Dataset Imbalance (Rata-Rata 3 Seed)

| Dataset | Paper_Model | Orig_TP | Orig_FN | Orig_FP | Orig_TN | Swap_TP | Swap_FN | Swap_FP | Swap_TN | OurBest_TP | OurBest_FN | OurBest_FP | OurBest_TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| framingham | Paper1_BEE_CatBoost | 26.6667 | 69.3333 | 53.6667 | 486.3333 | 56.6667 | 39.3333 | 178.6667 | 361.3333 | 59.0000 | 37.0000 | 172.6667 | 367.3333 |
| brfss | Paper1_BEE_CatBoost | 21.0000 | 39.0000 | 39.3333 | 650.6667 | 49.3333 | 10.6667 | 181.0000 | 509.0000 | 47.0000 | 13.0000 | 187.0000 | 503.0000 |
| hungarian | Paper1_BEE_CatBoost | 14.3333 | 1.6667 | 6.6667 | 21.3333 | 13.6667 | 2.3333 | 6.0000 | 22.0000 | 14.3333 | 1.6667 | 5.6667 | 22.3333 |
| framingham | Paper2_MA_SVM | 2.6667 | 93.3333 | 2.6667 | 537.3333 | 4.6667 | 91.3333 | 2.6667 | 537.3333 | 59.0000 | 37.0000 | 172.6667 | 367.3333 |
| brfss | Paper2_MA_SVM | 0.0000 | 60.0000 | 0.0000 | 690.0000 | 7.3333 | 52.6667 | 16.3333 | 673.6667 | 47.0000 | 13.0000 | 187.0000 | 503.0000 |
| hungarian | Paper2_MA_SVM | 11.3333 | 4.6667 | 2.6667 | 25.3333 | 11.3333 | 4.6667 | 2.6667 | 25.3333 | 14.3333 | 1.6667 | 5.6667 | 22.3333 |
| framingham | Paper3_IBSSA_Stack | 0.0000 | 96.0000 | 0.0000 | 540.0000 | 2.6667 | 93.3333 | 1.3333 | 538.6667 | 59.0000 | 37.0000 | 172.6667 | 367.3333 |
| brfss | Paper3_IBSSA_Stack | 0.0000 | 60.0000 | 0.0000 | 690.0000 | 0.0000 | 60.0000 | 0.0000 | 690.0000 | 47.0000 | 13.0000 | 187.0000 | 503.0000 |
| hungarian | Paper3_IBSSA_Stack | 9.6667 | 6.3333 | 3.3333 | 24.6667 | 10.6667 | 5.3333 | 3.3333 | 24.6667 | 14.3333 | 1.6667 | 5.6667 | 22.3333 |
| framingham | Paper4_SGO_RF | 6.0000 | 90.0000 | 1.3333 | 538.6667 | 7.3333 | 88.6667 | 4.3333 | 535.6667 | 59.0000 | 37.0000 | 172.6667 | 367.3333 |
| brfss | Paper4_SGO_RF | 0.0000 | 60.0000 | 1.0000 | 689.0000 | 0.0000 | 60.0000 | 0.0000 | 690.0000 | 47.0000 | 13.0000 | 187.0000 | 503.0000 |
| hungarian | Paper4_SGO_RF | 13.3333 | 2.6667 | 3.0000 | 25.0000 | 12.3333 | 3.6667 | 3.0000 | 25.0000 | 14.3333 | 1.6667 | 5.6667 | 22.3333 |

## 3. Daftar Figur

- `figures_q1_ablations/fig1_optimizer_ablation_3strata.png`
- `figures_q1_ablations/fig2_optimizer_convergence_and_diversity.png`
- `figures_q1_ablations/fig3_fitness_swap_causal_chain.png`
- `figures_q1_ablations/fig4_fitness_swap_cm_extreme_imbalance.png`
