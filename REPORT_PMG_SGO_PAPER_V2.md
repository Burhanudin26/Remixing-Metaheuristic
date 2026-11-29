# REPORT_PMG_SGO_PAPER_V2 — Integrasi Terpadu Protokol V2.1, V3, dan V4 (PMG-SGO)

**Identitas Metode Usulan:** **PMG-SGO** (*Patience-Guided Multi-Group Social Group Optimization*), yakni pengembangan SGO dengan 4 kelompok sosial paralel, pasangan perwakilan utama–cadangan, arsip anti-regresi (`primary_archive`), *feature-type-aware routing*, serta pergantian berbasis *Patience* yang terintegrasi penuh di dalam satu siklus optimasi (dibedakan secara eksplisit dari *Modified SGO / MSGO*, Naik et al. 2020).
- **Feature Selection terkunci pada pemenang V2.1**: `BMAO + tanh` (`FS -> Imbalance -> HPO` dalam 1 fitness bersama).
- **Pemisahan Rezim Statistik**: **Data Balance** (`cleveland, statlog, cardio`) vs **Data Imbalance** (`brfss, framingham, hungarian`).

## 1. Perbandingan Ablasi Utama (V2.1 vs V3 vs V4) — Terpisah Balance vs Imbalance

### 1A. DATA BALANCE (`cleveland`, `statlog`, `cardio` — 18 Sel/Metode)

| Metode | N_Sel | AP | BA | Recall | F1 | MCC | Precision | Specificity | Avg_Fitur | Red_% | Gap_cvAP_testAP | Avg_Eval | Avg_Time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2.1_FS_only | 18 | 0.8153 | 0.8085 | 0.8076 | 0.7966 | 0.6165 | 0.7893 | 0.8095 | 7.1111 | 42.8904 | 0.0316 | 80.0000 | 86.8699 |
| V2.1_HPO_only | 18 | 0.8450 | 0.8329 | 0.8360 | 0.8228 | 0.6652 | 0.8139 | 0.8298 | 12.3333 | 0.0000 | 0.0123 | 160.0000 | 154.3279 |
| V2.1_Joint2_FS_HPO | 18 | 0.8412 | 0.8132 | 0.8177 | 0.8024 | 0.6264 | 0.7923 | 0.8087 | 7.8333 | 37.4126 | 0.0166 | 160.0000 | 165.8970 |
| V3_Imb_only | 18 | 0.8316 | 0.8136 | 0.8115 | 0.8027 | 0.6277 | 0.7978 | 0.8157 | 12.3333 | 0.0000 | 0.0099 | 435.2778 | 49.1926 |
| V3_Imb_FS | 18 | 0.7966 | 0.7774 | 0.8061 | 0.7701 | 0.5557 | 0.7433 | 0.7488 | 5.6111 | 55.7498 | 0.0500 | 435.8333 | 45.3083 |
| V3_Imb_HPO | 18 | 0.8470 | 0.8214 | 0.8215 | 0.8109 | 0.6418 | 0.8035 | 0.8213 | 12.3333 | 0.0000 | 0.0075 | 436.6667 | 49.8161 |
| V3_Joint3 | 18 | 0.8202 | 0.8031 | 0.8163 | 0.7923 | 0.6071 | 0.7762 | 0.7899 | 5.6111 | 55.4390 | 0.0333 | 436.1111 | 42.5255 |
| V4_Imb_only | 18 | 0.8254 | 0.8187 | 0.8136 | 0.8082 | 0.6372 | 0.8057 | 0.8237 | 12.3333 | 0.0000 | 0.0131 | 278.3333 | 44.1558 |
| V4_Imb_FS | 18 | 0.8107 | 0.7869 | 0.8066 | 0.7797 | 0.5732 | 0.7580 | 0.7672 | 7.5000 | 39.5882 | 0.0393 | 278.8889 | 38.2782 |
| V4_Imb_HPO | 18 | 0.8490 | 0.8271 | 0.8159 | 0.8169 | 0.6546 | 0.8203 | 0.8384 | 12.3333 | 0.0000 | 0.0041 | 278.3333 | 44.3817 |
| V4_Joint3 | 18 | 0.8330 | 0.8152 | 0.8333 | 0.8065 | 0.6290 | 0.7843 | 0.7971 | 8.3889 | 32.5952 | 0.0194 | 279.1667 | 39.2501 |

### 1B. DATA IMBALANCE (`brfss`, `framingham`, `hungarian` — 18 Sel/Metode)

| Metode | N_Sel | AP | BA | Recall | F1 | MCC | Precision | Specificity | Avg_Fitur | Red_% | Gap_cvAP_testAP | Avg_Eval | Avg_Time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2.1_FS_only | 18 | 0.4697 | 0.7199 | 0.7101 | 0.4645 | 0.3510 | 0.3679 | 0.7296 | 8.4444 | 44.7198 | 0.0003 | 80.0000 | 90.6698 |
| V2.1_HPO_only | 18 | 0.4871 | 0.7417 | 0.7167 | 0.4895 | 0.3917 | 0.4006 | 0.7667 | 15.3333 | 0.0000 | -0.0114 | 160.0000 | 189.9138 |
| V2.1_Joint2_FS_HPO | 18 | 0.4814 | 0.7321 | 0.7252 | 0.4762 | 0.3705 | 0.3798 | 0.7390 | 9.0556 | 40.6600 | 0.0029 | 160.0000 | 183.4067 |
| V3_Imb_only | 18 | 0.4640 | 0.7293 | 0.7470 | 0.4738 | 0.3665 | 0.3618 | 0.7116 | 15.3333 | 0.0000 | 0.0038 | 437.2222 | 104.4212 |
| V3_Imb_FS | 18 | 0.4713 | 0.7249 | 0.6784 | 0.4747 | 0.3701 | 0.3989 | 0.7714 | 7.1667 | 52.9060 | -0.0035 | 436.9444 | 82.2341 |
| V3_Imb_HPO | 18 | 0.4808 | 0.7339 | 0.7488 | 0.4742 | 0.3714 | 0.3661 | 0.7189 | 15.3333 | 0.0000 | 0.0005 | 436.1111 | 120.9695 |
| V3_Joint3 | 18 | 0.4776 | 0.7211 | 0.7045 | 0.4638 | 0.3542 | 0.3810 | 0.7377 | 8.5000 | 43.5802 | 0.0048 | 436.1111 | 78.1773 |
| V4_Imb_only | 18 | 0.4702 | 0.7406 | 0.7326 | 0.4847 | 0.3876 | 0.3893 | 0.7486 | 15.3333 | 0.0000 | -0.0061 | 357.7778 | 109.5539 |
| V4_Imb_FS | 18 | 0.4799 | 0.7194 | 0.6870 | 0.4645 | 0.3514 | 0.3830 | 0.7517 | 8.8333 | 42.3789 | -0.0110 | 356.6667 | 74.3623 |
| V4_Imb_HPO | 18 | 0.4924 | 0.7397 | 0.7550 | 0.4774 | 0.3791 | 0.3823 | 0.7244 | 15.3333 | 0.0000 | -0.0165 | 357.2222 | 123.4087 |
| V4_Joint3 | 18 | 0.4925 | 0.7429 | 0.7494 | 0.4844 | 0.3871 | 0.3874 | 0.7364 | 9.6667 | 36.6714 | -0.0115 | 357.7778 | 85.3482 |

## 2. Diagnostik Terkontrol V3 → V4 per Ukuran Dataset (`Small 200eval` vs `Large T=10`)

| Tahap | Grup_Ukuran | V3_AP | V4_AP | Delta_AP | V3_BA | V4_BA | Delta_BA | V3_GapAP | V4_GapAP | V3_Fitur | V4_Fitur |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Imb-Only | Small (200eval vs 430) | 0.8417 | 0.8416 | -0.0001 | 0.8413 | 0.8571 | 0.0158 | 0.0185 | 0.0122 | 13.0000 | 13.0000 |
| Imb-Only | Large (T=10, g=0.01 vs 0.05) | 0.4538 | 0.4540 | 0.0002 | 0.7016 | 0.7022 | 0.0006 | -0.0047 | -0.0052 | 14.6667 | 14.6667 |
| Imb+FS | Small (200eval vs 430) | 0.8280 | 0.8399 | 0.0119 | 0.8166 | 0.8127 | -0.0039 | 0.0402 | 0.0270 | 7.0556 | 8.1111 |
| Imb+FS | Large (T=10, g=0.01 vs 0.05) | 0.4398 | 0.4507 | 0.0108 | 0.6857 | 0.6936 | 0.0079 | 0.0062 | 0.0013 | 5.7222 | 8.2222 |
| Imb+HPO | Small (200eval vs 430) | 0.8616 | 0.8698 | 0.0083 | 0.8515 | 0.8566 | 0.0051 | 0.0114 | -0.0011 | 13.0000 | 13.0000 |
| Imb+HPO | Large (T=10, g=0.01 vs 0.05) | 0.4662 | 0.4715 | 0.0054 | 0.7038 | 0.7102 | 0.0065 | -0.0034 | -0.0112 | 14.6667 | 14.6667 |
| Joint-3 | Small (200eval vs 430) | 0.8477 | 0.8613 | 0.0136 | 0.8280 | 0.8470 | 0.0191 | 0.0308 | 0.0100 | 7.5000 | 9.2778 |
| Joint-3 | Large (T=10, g=0.01 vs 0.05) | 0.4501 | 0.4643 | 0.0142 | 0.6962 | 0.7110 | 0.0148 | 0.0072 | -0.0020 | 6.6111 | 8.7778 |

## 3. Audit Budget Parity (`@160 Evaluasi` vs Full) & Efisiensi Waktu Komputasi

| Rezim | Konfigurasi | Avg_Eval | AP | BA | Recall | F1 | MCC | Avg_Time_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Balance | V2.1_HPO_only (160) | 160.0000 | 0.8450 | 0.8329 | 0.8360 | 0.8228 | 0.6652 | 154.3279 |
| Balance | V2.1_Joint2_FS_HPO (160) | 160.0000 | 0.8412 | 0.8132 | 0.8177 | 0.8024 | 0.6264 | 165.8970 |
| Balance | V3_Imb_only (@160) | 160.0000 | 0.8260 | 0.8183 | 0.8122 | 0.8078 | 0.6371 | 49.1926 |
| Balance | V3_Imb_HPO (@160) | 160.0000 | 0.8509 | 0.8263 | 0.8160 | 0.8161 | 0.6532 | 49.8161 |
| Balance | V3_Joint3 (@160) | 160.0000 | 0.8284 | 0.8064 | 0.8211 | 0.7967 | 0.6128 | 42.5255 |
| Balance | V4_Imb_only (@160) | 160.0000 | 0.8296 | 0.8178 | 0.8095 | 0.8070 | 0.6359 | 44.1558 |
| Balance | V4_Imb_only (Full) | 278.3333 | 0.8254 | 0.8187 | 0.8136 | 0.8082 | 0.6372 | 44.1558 |
| Balance | V4_Imb_HPO (@160) | 160.0000 | 0.8499 | 0.8236 | 0.8130 | 0.8131 | 0.6477 | 44.3817 |
| Balance | V4_Imb_HPO (Full) | 278.3333 | 0.8490 | 0.8271 | 0.8159 | 0.8169 | 0.6546 | 44.3817 |
| Balance | V4_Joint3 (@160) | 160.0000 | 0.8327 | 0.8146 | 0.8270 | 0.8048 | 0.6278 | 39.2501 |
| Balance | V4_Joint3 (Full) | 279.1667 | 0.8330 | 0.8152 | 0.8333 | 0.8065 | 0.6290 | 39.2501 |
| Imbalance | V2.1_HPO_only (160) | 160.0000 | 0.4871 | 0.7417 | 0.7167 | 0.4895 | 0.3917 | 189.9138 |
| Imbalance | V2.1_Joint2_FS_HPO (160) | 160.0000 | 0.4814 | 0.7321 | 0.7252 | 0.4762 | 0.3705 | 183.4067 |
| Imbalance | V3_Imb_only (@160) | 160.0000 | 0.4684 | 0.7362 | 0.7214 | 0.4818 | 0.3836 | 104.4212 |
| Imbalance | V3_Imb_HPO (@160) | 160.0000 | 0.4915 | 0.7362 | 0.7029 | 0.4800 | 0.3817 | 120.9695 |
| Imbalance | V3_Joint3 (@160) | 160.0000 | 0.4738 | 0.7147 | 0.6737 | 0.4646 | 0.3500 | 78.1773 |
| Imbalance | V4_Imb_only (@160) | 160.0000 | 0.4692 | 0.7305 | 0.7304 | 0.4738 | 0.3705 | 109.5539 |
| Imbalance | V4_Imb_only (Full) | 357.7778 | 0.4702 | 0.7406 | 0.7326 | 0.4847 | 0.3876 | 109.5539 |
| Imbalance | V4_Imb_HPO (@160) | 160.0000 | 0.4892 | 0.7328 | 0.7156 | 0.4741 | 0.3717 | 123.4087 |
| Imbalance | V4_Imb_HPO (Full) | 357.2222 | 0.4924 | 0.7397 | 0.7550 | 0.4774 | 0.3791 | 123.4087 |
| Imbalance | V4_Joint3 (@160) | 160.0000 | 0.4775 | 0.7190 | 0.6851 | 0.4647 | 0.3539 | 85.3482 |
| Imbalance | V4_Joint3 (Full) | 357.7778 | 0.4925 | 0.7429 | 0.7494 | 0.4844 | 0.3871 | 85.3482 |

## 4. Audit Keandalan (`0% Failure Rate`) & Dinamika 4 Kelompok PMG-SGO

- **V2.1 `joint_full_imb` (`rj2_exp4_tandem_joint.csv`)**: mengalami kegagalan *sampling-strategy infeasibility* pada **22/81 sel (27,2%)**.
- **PMG-SGO (`V3` + `V4`)**: **0% kegagalan (seluruh tahap V3 & V4: `Imb_only`, `Imb_FS`, `Imb_HPO`, `Joint-3` berjalan tanpa error)** berkat *bounded feasibility guards*, *feature-type-aware routing*, dan *constant-feature fallback*.

### Pemenang `V4_Joint3` — Data Balance

| imb_group | imb_method | Menang | AP | BA | Recall | Specificity |
| --- | --- | --- | --- | --- | --- | --- |
| algorithm_level | adaptive_cost_sensitive | 6 | 0.8002 | 0.8098 | 0.8120 | 0.8076 |
| hybrid | smote_enc_cluster | 3 | 0.8110 | 0.8647 | 0.8889 | 0.8406 |
| hybrid | smote_enc_gower_enn | 1 | 0.7757 | 0.7379 | 0.7090 | 0.7668 |
| oversampling | smote_enc | 3 | 0.8781 | 0.8245 | 0.8478 | 0.8012 |
| undersampling | cluster_under | 2 | 0.9348 | 0.8543 | 0.9286 | 0.7800 |
| undersampling | fast_iht | 3 | 0.8267 | 0.7668 | 0.7835 | 0.7502 |

### Pemenang `V4_Joint3` — Data Imbalance

| imb_group | imb_method | Menang | AP | BA | Recall | Specificity |
| --- | --- | --- | --- | --- | --- | --- |
| algorithm_level | adaptive_cost_sensitive | 6 | 0.5799 | 0.7506 | 0.7979 | 0.7032 |
| algorithm_level | threshold_calibration | 1 | 0.3645 | 0.6730 | 0.6146 | 0.7315 |
| hybrid | smote_enc_cluster | 2 | 0.8521 | 0.8170 | 0.8125 | 0.8214 |
| hybrid | smote_enc_gower_enn | 1 | 0.3189 | 0.7790 | 0.8333 | 0.7246 |
| oversampling | smote_enc | 1 | 0.9006 | 0.8527 | 0.8125 | 0.8929 |
| undersampling | fast_iht | 7 | 0.2997 | 0.7043 | 0.6881 | 0.7205 |

### Audit Sumber Juara Kelompok (`Patience` Backup vs `Primary Archive` pada V4 Joint-3)

| imb_group | backup | primary | primary_archive |
| --- | --- | --- | --- |
| algorithm_level | 10 | 23 | 3 |
| hybrid | 14 | 13 | 9 |
| oversampling | 16 | 15 | 5 |
| undersampling | 20 | 15 | 1 |

## 5. Uji Statistik Non-Parametrik Terpisah (Data Balance vs Data Imbalance)

### Friedman Test

| regime_group | metric | n_blocks | k | p |
| --- | --- | --- | --- | --- |
| data_balance | test_average_precision | 18 | 11 | 0.0000 |
| data_balance | test_balanced_accuracy | 18 | 11 | 0.0005 |
| data_balance | test_precision | 18 | 11 | 0.0000 |
| data_balance | test_recall | 18 | 11 | 0.5661 |
| data_balance | test_specificity | 18 | 11 | 0.0000 |
| data_balance | test_f1 | 18 | 11 | 0.0004 |
| data_balance | test_mcc | 18 | 11 | 0.0005 |
| data_imbalance | test_average_precision | 18 | 11 | 0.1334 |
| data_imbalance | test_balanced_accuracy | 18 | 11 | 0.1025 |
| data_imbalance | test_precision | 18 | 11 | 0.3279 |
| data_imbalance | test_recall | 18 | 11 | 0.0532 |
| data_imbalance | test_specificity | 18 | 11 | 0.0783 |
| data_imbalance | test_f1 | 18 | 11 | 0.2708 |
| data_imbalance | test_mcc | 18 | 11 | 0.1671 |

### Nemenyi Mean Ranks (`AP`, `BA`, `F1`)

| regime_group | metric | method | mean_rank | n_blocks | cd |
| --- | --- | --- | --- | --- | --- |
| data_balance | test_average_precision | V2.1_FS_only | 7.4167 | 18 | 3.5587 |
| data_balance | test_average_precision | V2.1_HPO_only | 4.0000 | 18 | 3.5587 |
| data_balance | test_average_precision | V2.1_Joint2_FS_HPO | 4.7778 | 18 | 3.5587 |
| data_balance | test_average_precision | V3_Imb_only | 5.6944 | 18 | 3.5587 |
| data_balance | test_average_precision | V3_Imb_FS | 9.3333 | 18 | 3.5587 |
| data_balance | test_average_precision | V3_Imb_HPO | 4.1667 | 18 | 3.5587 |
| data_balance | test_average_precision | V3_Joint3 | 6.8889 | 18 | 3.5587 |
| data_balance | test_average_precision | V4_Imb_only | 6.6389 | 18 | 3.5587 |
| data_balance | test_average_precision | V4_Imb_FS | 7.8611 | 18 | 3.5587 |
| data_balance | test_average_precision | V4_Imb_HPO | 3.8889 | 18 | 3.5587 |
| data_balance | test_average_precision | V4_Joint3 | 5.3333 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V2.1_FS_only | 6.4444 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V2.1_HPO_only | 4.1667 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V2.1_Joint2_FS_HPO | 6.2778 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V3_Imb_only | 6.0833 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V3_Imb_FS | 8.7500 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V3_Imb_HPO | 4.6667 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V3_Joint3 | 7.3056 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V4_Imb_only | 5.4444 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V4_Imb_FS | 6.8889 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V4_Imb_HPO | 4.3889 | 18 | 3.5587 |
| data_balance | test_balanced_accuracy | V4_Joint3 | 5.5833 | 18 | 3.5587 |
| data_balance | test_f1 | V2.1_FS_only | 6.7778 | 18 | 3.5587 |
| data_balance | test_f1 | V2.1_HPO_only | 4.1111 | 18 | 3.5587 |
| data_balance | test_f1 | V2.1_Joint2_FS_HPO | 6.3889 | 18 | 3.5587 |
| data_balance | test_f1 | V3_Imb_only | 6.0278 | 18 | 3.5587 |
| data_balance | test_f1 | V3_Imb_FS | 8.8056 | 18 | 3.5587 |
| data_balance | test_f1 | V3_Imb_HPO | 5.0000 | 18 | 3.5587 |
| data_balance | test_f1 | V3_Joint3 | 7.3611 | 18 | 3.5587 |
| data_balance | test_f1 | V4_Imb_only | 5.3333 | 18 | 3.5587 |
| data_balance | test_f1 | V4_Imb_FS | 6.5556 | 18 | 3.5587 |
| data_balance | test_f1 | V4_Imb_HPO | 4.3889 | 18 | 3.5587 |
| data_balance | test_f1 | V4_Joint3 | 5.2500 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V2.1_FS_only | 7.2778 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V2.1_HPO_only | 5.1667 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V2.1_Joint2_FS_HPO | 5.9444 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V3_Imb_only | 7.0278 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V3_Imb_FS | 6.5556 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V3_Imb_HPO | 5.2778 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V3_Joint3 | 6.9167 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V4_Imb_only | 6.4722 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V4_Imb_FS | 5.8889 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V4_Imb_HPO | 4.1667 | 18 | 3.5587 |
| data_imbalance | test_average_precision | V4_Joint3 | 5.3056 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V2.1_FS_only | 7.3611 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V2.1_HPO_only | 5.2500 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V2.1_Joint2_FS_HPO | 5.5278 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V3_Imb_only | 6.6111 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V3_Imb_FS | 6.4722 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V3_Imb_HPO | 6.2778 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V3_Joint3 | 7.3333 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V4_Imb_only | 5.1667 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V4_Imb_FS | 6.5833 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V4_Imb_HPO | 5.0000 | 18 | 3.5587 |
| data_imbalance | test_balanced_accuracy | V4_Joint3 | 4.4167 | 18 | 3.5587 |
| data_imbalance | test_f1 | V2.1_FS_only | 7.1944 | 18 | 3.5587 |
| data_imbalance | test_f1 | V2.1_HPO_only | 4.8611 | 18 | 3.5587 |
| data_imbalance | test_f1 | V2.1_Joint2_FS_HPO | 6.0278 | 18 | 3.5587 |
| data_imbalance | test_f1 | V3_Imb_only | 6.1667 | 18 | 3.5587 |
| data_imbalance | test_f1 | V3_Imb_FS | 5.1667 | 18 | 3.5587 |
| data_imbalance | test_f1 | V3_Imb_HPO | 6.8333 | 18 | 3.5587 |
| data_imbalance | test_f1 | V3_Joint3 | 7.2222 | 18 | 3.5587 |
| data_imbalance | test_f1 | V4_Imb_only | 5.3611 | 18 | 3.5587 |
| data_imbalance | test_f1 | V4_Imb_FS | 6.2222 | 18 | 3.5587 |
| data_imbalance | test_f1 | V4_Imb_HPO | 6.0833 | 18 | 3.5587 |
| data_imbalance | test_f1 | V4_Joint3 | 4.8611 | 18 | 3.5587 |

### Kontras Pairwise Wilcoxon + Holm (`p_wilcoxon < 0.05`)

| regime_group | anchor | comparison | metric | n | mean_a | mean_b | mean_diff | p_wilcoxon | p_holm | sig_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_average_precision | 18 | 0.8330 | 0.7966 | 0.0364 | 0.0139 | 0.1387 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_average_precision | 18 | 0.8330 | 0.8470 | -0.0140 | 0.0385 | 0.3081 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_average_precision | 18 | 0.8330 | 0.8107 | 0.0223 | 0.0342 | 0.3081 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_balanced_accuracy | 18 | 0.8152 | 0.7774 | 0.0377 | 0.0158 | 0.1576 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_precision | 18 | 0.7843 | 0.8139 | -0.0296 | 0.0132 | 0.1315 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_precision | 18 | 0.7843 | 0.7433 | 0.0411 | 0.0287 | 0.2299 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_precision | 18 | 0.7843 | 0.8203 | -0.0359 | 0.0168 | 0.1514 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_specificity | 18 | 0.7971 | 0.8298 | -0.0327 | 0.0099 | 0.0890 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_specificity | 18 | 0.7971 | 0.7488 | 0.0483 | 0.0437 | 0.3058 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_specificity | 18 | 0.7971 | 0.8213 | -0.0242 | 0.0172 | 0.1375 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_specificity | 18 | 0.7971 | 0.8384 | -0.0413 | 0.0029 | 0.0285 | 1 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_f1 | 18 | 0.8065 | 0.7701 | 0.0364 | 0.0135 | 0.1347 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_mcc | 18 | 0.6290 | 0.6652 | -0.0362 | 0.0413 | 0.3719 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_mcc | 18 | 0.6290 | 0.5557 | 0.0733 | 0.0158 | 0.1576 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_average_precision | 18 | 0.8490 | 0.8153 | 0.0336 | 0.0034 | 0.0269 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_average_precision | 18 | 0.8490 | 0.8316 | 0.0174 | 0.0483 | 0.2414 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_average_precision | 18 | 0.8490 | 0.7966 | 0.0524 | 0.0001 | 0.0008 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_average_precision | 18 | 0.8490 | 0.8202 | 0.0288 | 0.0056 | 0.0392 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_only | test_average_precision | 18 | 0.8490 | 0.8254 | 0.0235 | 0.0237 | 0.1420 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_average_precision | 18 | 0.8490 | 0.8107 | 0.0383 | 0.0019 | 0.0174 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_balanced_accuracy | 18 | 0.8271 | 0.7774 | 0.0497 | 0.0028 | 0.0281 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_balanced_accuracy | 18 | 0.8271 | 0.8031 | 0.0241 | 0.0168 | 0.1345 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_balanced_accuracy | 18 | 0.8271 | 0.7869 | 0.0402 | 0.0120 | 0.1083 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_precision | 18 | 0.8203 | 0.7893 | 0.0310 | 0.0442 | 0.2210 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_precision | 18 | 0.8203 | 0.7923 | 0.0280 | 0.0331 | 0.1986 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_precision | 18 | 0.8203 | 0.7433 | 0.0770 | 0.0003 | 0.0025 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_precision | 18 | 0.8203 | 0.7762 | 0.0440 | 0.0113 | 0.0905 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_precision | 18 | 0.8203 | 0.7580 | 0.0623 | 0.0008 | 0.0076 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_precision | 18 | 0.8203 | 0.7843 | 0.0359 | 0.0168 | 0.1178 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_specificity | 18 | 0.8384 | 0.8095 | 0.0289 | 0.0353 | 0.1413 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_specificity | 18 | 0.8384 | 0.8087 | 0.0296 | 0.0278 | 0.1391 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_specificity | 18 | 0.8384 | 0.8157 | 0.0227 | 0.0230 | 0.1379 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_specificity | 18 | 0.8384 | 0.7488 | 0.0896 | 0.0010 | 0.0088 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_specificity | 18 | 0.8384 | 0.7899 | 0.0485 | 0.0104 | 0.0731 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_specificity | 18 | 0.8384 | 0.7672 | 0.0712 | 0.0006 | 0.0065 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_specificity | 18 | 0.8384 | 0.7971 | 0.0413 | 0.0029 | 0.0228 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_f1 | 18 | 0.8169 | 0.7701 | 0.0469 | 0.0023 | 0.0233 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_f1 | 18 | 0.8169 | 0.7923 | 0.0246 | 0.0217 | 0.1733 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_f1 | 18 | 0.8169 | 0.7797 | 0.0372 | 0.0182 | 0.1641 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_mcc | 18 | 0.6546 | 0.5557 | 0.0989 | 0.0028 | 0.0281 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_mcc | 18 | 0.6546 | 0.6071 | 0.0476 | 0.0168 | 0.1345 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_mcc | 18 | 0.6546 | 0.5732 | 0.0814 | 0.0104 | 0.0937 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_average_precision | 18 | 0.4925 | 0.4697 | 0.0228 | 0.0385 | 0.3849 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_only | test_average_precision | 18 | 0.4925 | 0.4640 | 0.0286 | 0.0385 | 0.3849 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_balanced_accuracy | 18 | 0.7429 | 0.7199 | 0.0230 | 0.0168 | 0.1514 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_balanced_accuracy | 18 | 0.7429 | 0.7211 | 0.0218 | 0.0049 | 0.0485 | 1 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_balanced_accuracy | 18 | 0.7429 | 0.7194 | 0.0235 | 0.0245 | 0.1963 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_Joint2_FS_HPO | test_recall | 18 | 0.7494 | 0.7252 | 0.0242 | 0.0442 | 0.3097 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_recall | 18 | 0.7494 | 0.6784 | 0.0711 | 0.0197 | 0.1838 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_recall | 18 | 0.7494 | 0.7045 | 0.0449 | 0.0238 | 0.1900 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_recall | 18 | 0.7494 | 0.6870 | 0.0624 | 0.0184 | 0.1838 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_f1 | 18 | 0.4844 | 0.4638 | 0.0206 | 0.0065 | 0.0649 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_mcc | 18 | 0.3871 | 0.3510 | 0.0360 | 0.0277 | 0.2495 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_mcc | 18 | 0.3871 | 0.3542 | 0.0328 | 0.0075 | 0.0748 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_mcc | 18 | 0.3871 | 0.3514 | 0.0357 | 0.0442 | 0.3539 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_average_precision | 18 | 0.4924 | 0.4697 | 0.0227 | 0.0304 | 0.2429 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_average_precision | 18 | 0.4924 | 0.4640 | 0.0284 | 0.0056 | 0.0560 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_HPO | test_average_precision | 18 | 0.4924 | 0.4808 | 0.0116 | 0.0237 | 0.2131 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_balanced_accuracy | 18 | 0.7397 | 0.7199 | 0.0198 | 0.0099 | 0.0888 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_balanced_accuracy | 18 | 0.7397 | 0.7211 | 0.0186 | 0.0047 | 0.0475 | 1 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_balanced_accuracy | 18 | 0.7397 | 0.7194 | 0.0203 | 0.0352 | 0.2813 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_precision | 18 | 0.3823 | 0.4006 | -0.0183 | 0.0208 | 0.2081 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_recall | 18 | 0.7550 | 0.7101 | 0.0449 | 0.0499 | 0.3688 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_recall | 18 | 0.7550 | 0.6784 | 0.0766 | 0.0150 | 0.1353 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_recall | 18 | 0.7550 | 0.7045 | 0.0505 | 0.0461 | 0.3688 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_recall | 18 | 0.7550 | 0.6870 | 0.0679 | 0.0068 | 0.0683 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_specificity | 18 | 0.7244 | 0.7667 | -0.0423 | 0.0179 | 0.1791 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_specificity | 18 | 0.7244 | 0.7714 | -0.0470 | 0.0231 | 0.2075 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_mcc | 18 | 0.3791 | 0.3510 | 0.0281 | 0.0352 | 0.3164 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_mcc | 18 | 0.3791 | 0.3542 | 0.0249 | 0.0268 | 0.2685 | 0 |

## 6. Performa Per-Klasifier (Data Balance vs Data Imbalance)

| Rezim | Classifier | V2.1_HPO_only_AP | V2.1_HPO_only_BA | V2.1_Joint2_FS_HPO_AP | V2.1_Joint2_FS_HPO_BA | V4_Imb_HPO_AP | V4_Imb_HPO_BA | V4_Joint3_AP | V4_Joint3_BA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Balance | cat | 0.8427 | 0.8254 | 0.8507 | 0.8053 | 0.8563 | 0.8158 | 0.8425 | 0.8231 |
| Balance | xgb | 0.8389 | 0.8177 | 0.8297 | 0.8250 | 0.8590 | 0.8411 | 0.8200 | 0.7932 |
| Balance | rf | 0.8435 | 0.8396 | 0.8339 | 0.7964 | 0.8501 | 0.8386 | 0.8345 | 0.8108 |
| Balance | svm | 0.8673 | 0.8512 | 0.8513 | 0.8281 | 0.8325 | 0.8132 | 0.8364 | 0.8383 |
| Balance | knn | 0.8389 | 0.8186 | 0.8185 | 0.8175 | 0.8350 | 0.8190 | 0.8541 | 0.8196 |
| Balance | stack | 0.8385 | 0.8448 | 0.8633 | 0.8071 | 0.8610 | 0.8350 | 0.8105 | 0.8061 |
| Imbalance | cat | 0.5381 | 0.7750 | 0.5016 | 0.7331 | 0.4985 | 0.7431 | 0.4878 | 0.7471 |
| Imbalance | xgb | 0.4658 | 0.7346 | 0.4876 | 0.7368 | 0.5138 | 0.7487 | 0.4871 | 0.7429 |
| Imbalance | rf | 0.4827 | 0.7396 | 0.4652 | 0.7275 | 0.4817 | 0.7442 | 0.4898 | 0.7208 |
| Imbalance | svm | 0.4931 | 0.7377 | 0.4975 | 0.7469 | 0.5044 | 0.7307 | 0.4903 | 0.7551 |
| Imbalance | knn | 0.4491 | 0.7075 | 0.4328 | 0.7001 | 0.4438 | 0.7068 | 0.4701 | 0.7230 |
| Imbalance | stack | 0.4937 | 0.7557 | 0.5036 | 0.7483 | 0.5123 | 0.7647 | 0.5302 | 0.7685 |

## 7. Uji Stabilitas Multi-Seed (`Seeds = 42, 52, 62` pada `cat, stack, svm`)

### Stabilitas Multi-Seed — Data Balance

| Metode | N_Cells | AP_Mean | AP_WithinSD | BA_Mean | BA_WithinSD | Recall_Mean | Recall_WithinSD | F1_Mean | MCC_Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2.1_BMAO_Joint2 | 11 | 0.8475 | 0.0285 | 0.7922 | 0.0225 | 0.8033 | 0.0244 | 0.7827 | 0.5843 |
| V3_PMG_SGO_Joint3 | 27 | 0.8291 | 0.0187 | 0.7970 | 0.0242 | 0.8092 | 0.0529 | 0.7843 | 0.5952 |
| V4_PMG_SGO_ImbHPO | 27 | 0.8512 | 0.0134 | 0.8253 | 0.0159 | 0.8300 | 0.0272 | 0.8166 | 0.6509 |
| V4_PMG_SGO_Joint3 | 27 | 0.8382 | 0.0151 | 0.8171 | 0.0271 | 0.8265 | 0.0374 | 0.8074 | 0.6336 |

### Stabilitas Multi-Seed — Data Imbalance

| Metode | N_Cells | AP_Mean | AP_WithinSD | BA_Mean | BA_WithinSD | Recall_Mean | Recall_WithinSD | F1_Mean | MCC_Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2.1_BMAO_Joint2 | 10 | 0.4528 | 0.0192 | 0.7216 | 0.0158 | 0.7455 | 0.0270 | 0.4509 | 0.3419 |
| V3_PMG_SGO_Joint3 | 27 | 0.4901 | 0.0243 | 0.7315 | 0.0131 | 0.7191 | 0.0612 | 0.4816 | 0.3759 |
| V4_PMG_SGO_ImbHPO | 27 | 0.4998 | 0.0198 | 0.7409 | 0.0148 | 0.7535 | 0.0618 | 0.4824 | 0.3817 |
| V4_PMG_SGO_Joint3 | 27 | 0.4956 | 0.0213 | 0.7323 | 0.0263 | 0.7534 | 0.0630 | 0.4741 | 0.3685 |

### Stabilitas Multi-Seed — Overall (6 Dataset)

| Metode | N_Cells | AP_Mean | AP_WithinSD | BA_Mean | BA_WithinSD | Recall_Mean | Recall_WithinSD | F1_Mean | MCC_Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2.1_BMAO_Joint2 | 21 | 0.6721 | 0.0239 | 0.7608 | 0.0191 | 0.7776 | 0.0257 | 0.6353 | 0.4766 |
| V3_PMG_SGO_Joint3 | 54 | 0.6596 | 0.0215 | 0.7642 | 0.0187 | 0.7641 | 0.0571 | 0.6329 | 0.4856 |
| V4_PMG_SGO_ImbHPO | 54 | 0.6755 | 0.0166 | 0.7831 | 0.0154 | 0.7917 | 0.0445 | 0.6495 | 0.5163 |
| V4_PMG_SGO_Joint3 | 54 | 0.6669 | 0.0182 | 0.7747 | 0.0267 | 0.7899 | 0.0502 | 0.6407 | 0.5010 |

### Rincian Multi-Seed per Klasifier

| Rezim | Metode | Classifier | AP_Mean | AP_SD | BA_Mean | BA_SD | Recall_Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Balance | V2.1_BMAO_Joint2 | cat | 0.8573 | nan | 0.7654 | nan | 0.7738 |
| Balance | V2.1_BMAO_Joint2 | svm | 0.8410 | 0.0285 | 0.8101 | 0.0225 | 0.8230 |
| Balance | V3_PMG_SGO_Joint3 | cat | 0.8449 | 0.0108 | 0.8004 | 0.0115 | 0.8174 |
| Balance | V3_PMG_SGO_Joint3 | stack | 0.8175 | 0.0211 | 0.8137 | 0.0240 | 0.8173 |
| Balance | V3_PMG_SGO_Joint3 | svm | 0.8248 | 0.0241 | 0.7769 | 0.0371 | 0.7929 |
| Balance | V4_PMG_SGO_ImbHPO | cat | 0.8527 | 0.0142 | 0.8114 | 0.0194 | 0.8282 |
| Balance | V4_PMG_SGO_ImbHPO | stack | 0.8520 | 0.0087 | 0.8300 | 0.0082 | 0.8174 |
| Balance | V4_PMG_SGO_ImbHPO | svm | 0.8489 | 0.0173 | 0.8344 | 0.0200 | 0.8443 |
| Balance | V4_PMG_SGO_Joint3 | cat | 0.8416 | 0.0071 | 0.8094 | 0.0248 | 0.8301 |
| Balance | V4_PMG_SGO_Joint3 | stack | 0.8172 | 0.0211 | 0.8114 | 0.0286 | 0.8171 |
| Balance | V4_PMG_SGO_Joint3 | svm | 0.8558 | 0.0172 | 0.8306 | 0.0279 | 0.8323 |
| Imbalance | V2.1_BMAO_Joint2 | cat | 0.3347 | nan | 0.6167 | nan | 0.5833 |
| Imbalance | V2.1_BMAO_Joint2 | svm | 0.4922 | 0.0192 | 0.7565 | 0.0158 | 0.7995 |
| Imbalance | V3_PMG_SGO_Joint3 | cat | 0.4825 | 0.0218 | 0.7269 | 0.0134 | 0.7292 |
| Imbalance | V3_PMG_SGO_Joint3 | stack | 0.4932 | 0.0270 | 0.7430 | 0.0092 | 0.6991 |
| Imbalance | V3_PMG_SGO_Joint3 | svm | 0.4946 | 0.0242 | 0.7246 | 0.0167 | 0.7289 |
| Imbalance | V4_PMG_SGO_ImbHPO | cat | 0.5029 | 0.0154 | 0.7438 | 0.0195 | 0.7699 |
| Imbalance | V4_PMG_SGO_ImbHPO | stack | 0.4983 | 0.0239 | 0.7501 | 0.0153 | 0.7646 |
| Imbalance | V4_PMG_SGO_ImbHPO | svm | 0.4982 | 0.0202 | 0.7289 | 0.0098 | 0.7259 |
| Imbalance | V4_PMG_SGO_Joint3 | cat | 0.4882 | 0.0161 | 0.7336 | 0.0197 | 0.7810 |
| Imbalance | V4_PMG_SGO_Joint3 | stack | 0.5016 | 0.0298 | 0.7357 | 0.0332 | 0.7567 |
| Imbalance | V4_PMG_SGO_Joint3 | svm | 0.4971 | 0.0181 | 0.7277 | 0.0261 | 0.7225 |

### Uji Statistik Multi-Seed (Friedman per Blok `(Dataset, Classifier, Seed)`)

| regime_group | metric | n_blocks | k | p |
| --- | --- | --- | --- | --- |
| data_balance | test_average_precision | 11 | 4 | 0.0252 |
| data_balance | test_balanced_accuracy | 11 | 4 | 0.0026 |
| data_balance | test_precision | 11 | 4 | 0.0383 |
| data_balance | test_recall | 11 | 4 | 0.1163 |
| data_balance | test_specificity | 11 | 4 | 0.3057 |
| data_balance | test_f1 | 11 | 4 | 0.0032 |
| data_balance | test_mcc | 11 | 4 | 0.0026 |
| data_imbalance | test_average_precision | 10 | 4 | 0.5296 |
| data_imbalance | test_balanced_accuracy | 10 | 4 | 0.1509 |
| data_imbalance | test_precision | 10 | 4 | 0.7284 |
| data_imbalance | test_recall | 10 | 4 | 0.0495 |
| data_imbalance | test_specificity | 10 | 4 | 0.4971 |
| data_imbalance | test_f1 | 10 | 4 | 0.6999 |
| data_imbalance | test_mcc | 10 | 4 | 0.1073 |

### Uji Pairwise Multi-Seed (`p_wilcoxon < 0.05`)

| regime_group | anchor | comparison | metric | n | mean_a | mean_b | mean_diff | p_wilcoxon | p_holm | sig_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| data_balance | V4_PMG_SGO_Joint3 | V4_PMG_SGO_Joint3_vs_V3_PMG_SGO_Joint3 | test_average_precision | 11 | 0.8567 | 0.8314 | 0.0253 | 0.0029 | 0.0088 | 1 |
| data_balance | V4_PMG_SGO_Joint3 | V4_PMG_SGO_Joint3_vs_V3_PMG_SGO_Joint3 | test_balanced_accuracy | 11 | 0.8236 | 0.7768 | 0.0468 | 0.0010 | 0.0029 | 1 |
| data_balance | V4_PMG_SGO_Joint3 | V4_PMG_SGO_Joint3_vs_V3_PMG_SGO_Joint3 | test_precision | 11 | 0.8054 | 0.7468 | 0.0586 | 0.0186 | 0.0557 | 0 |
| data_balance | V4_PMG_SGO_Joint3 | V4_PMG_SGO_Joint3_vs_V3_PMG_SGO_Joint3 | test_f1 | 11 | 0.8146 | 0.7627 | 0.0518 | 0.0010 | 0.0029 | 1 |
| data_balance | V4_PMG_SGO_Joint3 | V4_PMG_SGO_Joint3_vs_V3_PMG_SGO_Joint3 | test_mcc | 11 | 0.6463 | 0.5552 | 0.0911 | 0.0010 | 0.0029 | 1 |
| data_balance | V4_PMG_SGO_ImbHPO | V4_PMG_SGO_ImbHPO_vs_V3_PMG_SGO_Joint3 | test_average_precision | 11 | 0.8508 | 0.8314 | 0.0194 | 0.0244 | 0.0732 | 0 |
| data_balance | V4_PMG_SGO_ImbHPO | V4_PMG_SGO_ImbHPO_vs_V2.1_BMAO_Joint2 | test_precision | 11 | 0.8029 | 0.7762 | 0.0267 | 0.0352 | 0.1055 | 0 |
| data_balance | V4_PMG_SGO_ImbHPO | V4_PMG_SGO_ImbHPO_vs_V3_PMG_SGO_Joint3 | test_f1 | 11 | 0.8157 | 0.7627 | 0.0530 | 0.0488 | 0.1465 | 0 |
| data_imbalance | V4_PMG_SGO_ImbHPO | V4_PMG_SGO_ImbHPO_vs_V2.1_BMAO_Joint2 | test_balanced_accuracy | 10 | 0.7186 | 0.7425 | -0.0239 | 0.0137 | 0.0410 | 1 |
| data_imbalance | V4_PMG_SGO_ImbHPO | V4_PMG_SGO_ImbHPO_vs_V2.1_BMAO_Joint2 | test_recall | 10 | 0.7044 | 0.7779 | -0.0735 | 0.0039 | 0.0117 | 1 |
| data_imbalance | V4_PMG_SGO_ImbHPO | V4_PMG_SGO_ImbHPO_vs_V2.1_BMAO_Joint2 | test_mcc | 10 | 0.3427 | 0.3760 | -0.0333 | 0.0273 | 0.0820 | 0 |

## 8. Validasi Skala Penuh (`Cardio 64k+`, `Framingham`, `BRFSS`) & Audit XAI (SHAP/LIME)

### 8A. Performa Skala Penuh (Mean across Seeds 42/52/62)

| dataset | source_stage | classifier | imb_method | n_rows_full | fit_rows | AP_Mean | AP_Min | AP_Max | BA_Mean | Recall_Mean | Fit_Time_s | Avg_Fitur |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| brfss_full | V4_IMB_HPO | cat | adaptive_cost_sensitive | 5000 | 3500 | 0.3192 | 0.3029 | 0.3378 | 0.7659 | 0.8232 | 0.1248 | 18.0000 |
| brfss_full | V4_IMB_HPO | stack | threshold_calibration | 5000 | 3500 | 0.3256 | 0.3083 | 0.3560 | 0.7670 | 0.8342 | 3.6351 | 18.0000 |
| brfss_full | V4_JOINT3 | cat | adaptive_cost_sensitive | 5000 | 3500 | 0.3018 | 0.2866 | 0.3111 | 0.7678 | 0.8342 | 0.0954 | 13.0000 |
| brfss_full | V4_JOINT3 | rf | fast_iht | 5000 | 3500 | 0.2921 | 0.2564 | 0.3263 | 0.7468 | 0.7570 | 0.2859 | 11.0000 |
| brfss_full | V4_JOINT3 | stack | fast_iht | 5000 | 3500 | 0.3012 | 0.2866 | 0.3256 | 0.7633 | 0.7737 | 0.4786 | 17.0000 |
| cardio_full | V4_IMB_HPO | cat | native_smote_routed | 64858 | 45400 | 0.7866 | 0.7803 | 0.7922 | 0.7307 | 0.6943 | 1.0298 | 11.0000 |
| cardio_full | V4_IMB_HPO | svm | adaptive_cost_sensitive | 64858 | 20000 | 0.7805 | 0.7747 | 0.7855 | 0.7246 | 0.6690 | 73.2026 | 11.0000 |
| cardio_full | V4_IMB_HPO | xgb | smote_enc_cluster | 64858 | 45400 | 0.7839 | 0.7770 | 0.7911 | 0.7293 | 0.6952 | 0.3312 | 11.0000 |
| cardio_full | V4_JOINT3 | cat | adaptive_cost_sensitive | 64858 | 45400 | 0.7805 | 0.7756 | 0.7861 | 0.7275 | 0.7152 | 2.0459 | 7.0000 |
| cardio_full | V4_JOINT3 | xgb | fast_iht | 64858 | 45400 | 0.7736 | 0.7695 | 0.7787 | 0.7264 | 0.7060 | 0.2220 | 6.0000 |
| framingham_full | V4_IMB_HPO | cat | adaptive_cost_sensitive | 4240 | 2968 | 0.3261 | 0.2719 | 0.3605 | 0.6472 | 0.5674 | 0.1179 | 15.0000 |
| framingham_full | V4_IMB_HPO | rf | fast_iht | 4240 | 2968 | 0.3153 | 0.2642 | 0.3480 | 0.6631 | 0.6609 | 0.0816 | 15.0000 |
| framingham_full | V4_JOINT3 | cat | adaptive_cost_sensitive | 4240 | 2968 | 0.3234 | 0.2726 | 0.3503 | 0.6438 | 0.6471 | 0.2683 | 11.0000 |
| framingham_full | V4_JOINT3 | stack | threshold_calibration | 4240 | 2968 | 0.3289 | 0.2652 | 0.3645 | 0.6776 | 0.6610 | 2.9262 | 7.0000 |

### 8B. Top-5 Prediktor Klinis Global (SHAP)

| dataset | regime | stage | classifier | imb_method | rank | feature | mean_abs_shap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cleveland | Balance | V4_IMB_HPO | stack | smote_enc | 1 | ca | 0.0973 |
| cleveland | Balance | V4_IMB_HPO | stack | smote_enc | 2 | thal | 0.0844 |
| cleveland | Balance | V4_IMB_HPO | stack | smote_enc | 3 | cp | 0.0843 |
| cleveland | Balance | V4_IMB_HPO | stack | smote_enc | 4 | sex | 0.0387 |
| cleveland | Balance | V4_IMB_HPO | stack | smote_enc | 5 | exang | 0.0379 |
| cleveland | Balance | V4_JOINT3 | rf | cluster_under | 1 | cp | 0.1372 |
| cleveland | Balance | V4_JOINT3 | rf | cluster_under | 2 | thal | 0.1112 |
| cleveland | Balance | V4_JOINT3 | rf | cluster_under | 3 | ca | 0.1054 |
| cleveland | Balance | V4_JOINT3 | rf | cluster_under | 4 | oldpeak | 0.0502 |
| cleveland | Balance | V4_JOINT3 | rf | cluster_under | 5 | exang | 0.0353 |
| framingham | Imbalance | V4_JOINT3 | stack | threshold_calibration | 1 | age | 0.0404 |
| framingham | Imbalance | V4_JOINT3 | stack | threshold_calibration | 2 | sysBP | 0.0357 |
| framingham | Imbalance | V4_JOINT3 | stack | threshold_calibration | 3 | male | 0.0261 |
| framingham | Imbalance | V4_JOINT3 | stack | threshold_calibration | 4 | currentSmoker | 0.0135 |
| framingham | Imbalance | V4_JOINT3 | stack | threshold_calibration | 5 | diaBP | 0.0059 |
| brfss | Imbalance | V4_JOINT3 | rf | fast_iht | 1 | Age_Category | 0.1465 |
| brfss | Imbalance | V4_JOINT3 | rf | fast_iht | 2 | General_Health | 0.0841 |
| brfss | Imbalance | V4_JOINT3 | rf | fast_iht | 3 | Arthritis | 0.0407 |
| brfss | Imbalance | V4_JOINT3 | rf | fast_iht | 4 | Sex | 0.0388 |
| brfss | Imbalance | V4_JOINT3 | rf | fast_iht | 5 | Checkup | 0.0287 |

### 8C. Penjelasan Lokal LIME (Sampel TP & FN)

| dataset | stage | classifier | instance | feature_rule | weight |
| --- | --- | --- | --- | --- | --- |
| cleveland | V4_IMB_HPO | stack | TP | ca > 0.40 | 0.2462 |
| cleveland | V4_IMB_HPO | stack | TP | 0.60 < cp <= 1.00 | 0.1857 |
| cleveland | V4_IMB_HPO | stack | TP | 0.00 < thal <= 1.00 | 0.1782 |
| cleveland | V4_IMB_HPO | stack | TP | 0.00 < sex <= 1.00 | 0.0972 |
| cleveland | V4_IMB_HPO | stack | TP | 0.00 < exang <= 1.00 | 0.0820 |
| cleveland | V4_IMB_HPO | stack | TP | thalach <= 0.43 | 0.0741 |
| cleveland | V4_IMB_HPO | stack | TP | 0.00 < slope <= 0.50 | 0.0512 |
| cleveland | V4_IMB_HPO | stack | TP | 0.00 < restecg <= 1.00 | 0.0413 |
| cleveland | V4_IMB_HPO | stack | FN | ca <= 0.00 | -0.2258 |
| cleveland | V4_IMB_HPO | stack | FN | cp <= 0.60 | -0.2046 |
| cleveland | V4_IMB_HPO | stack | FN | thal <= 0.00 | -0.1659 |
| cleveland | V4_IMB_HPO | stack | FN | 0.00 < sex <= 1.00 | 0.0998 |
| cleveland | V4_IMB_HPO | stack | FN | exang <= 0.00 | -0.0676 |
| cleveland | V4_IMB_HPO | stack | FN | 0.00 < restecg <= 1.00 | 0.0486 |
| cleveland | V4_IMB_HPO | stack | FN | fbs <= 0.00 | 0.0463 |
| cleveland | V4_IMB_HPO | stack | FN | 0.00 < slope <= 0.50 | 0.0404 |
| cleveland | V4_JOINT3 | rf | TP | 0.60 < cp <= 1.00 | 0.2485 |
| cleveland | V4_JOINT3 | rf | TP | 0.00 < thal <= 1.00 | 0.2134 |
| cleveland | V4_JOINT3 | rf | TP | ca > 0.40 | 0.1489 |
| cleveland | V4_JOINT3 | rf | TP | oldpeak > 0.40 | 0.0913 |
| cleveland | V4_JOINT3 | rf | TP | 0.00 < exang <= 1.00 | 0.0697 |
| cleveland | V4_JOINT3 | rf | TP | 0.00 < sex <= 1.00 | 0.0683 |
| cleveland | V4_JOINT3 | rf | TP | 0.34 < chol <= 0.47 | -0.0095 |
| cleveland | V4_JOINT3 | rf | TP | 0.34 < trestbps <= 0.47 | -0.0054 |

## 9. Daftar Figur Paper V2

- `figures_paper_v2/fig1_paper_balance_vs_imbalance.png`
- `figures_paper_v2/fig2_paper_v3_vs_v4_controlled_gap.png`
- `figures_paper_v2/fig3_paper_budget_parity_160_runtime.png`
- `figures_paper_v2/fig4_paper_pmgsgo_4groups_patience.png`
- `figures_paper_v2/fig5_paper_multiseed_stability.png`
- `figures_paper_v2/fig6_paper_shap_clinical_audit.png`
