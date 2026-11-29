# REPORT_PMG_SGO_V4 — PMG-SGO Terkontrol (`AP 0.495 / BA 0.495 / Fitur 0.01`, Budget Adaptif)

**Algoritma Usulan:** **PMG-SGO** (*Patience-Guided Multi-Group Social Group Optimization*) — kerangka multi-kelompok dengan pergantian cadangan adaptif berbasis *Patience* terintegrasi langsung di dalamnya *(berbeda dari MSGO Naik et al., 2020)*.

**Perubahan Terkontrol V4 vs V3:**
- Bobot fitness disamakan dengan `Final Project`: $F = 0.495(1-AP) + 0.495(1-BA) + 0.01(|m|/p)$.
- Dataset Kecil (`cleveland`, `statlog`, `hungarian`): hard budget **`200` evaluasi**, `Patience = 2`.
- Dataset Besar (`cardio`, `framingham`, `brfss`): penuh **`T = 10` iterasi**, `Patience = 3`.
- **Pemisahan Statistik Ketat**: **Data Balance** (`cleveland, statlog, cardio`) vs **Data Imbalance** (`brfss, framingham, hungarian`).

## 1A. Hasil Terpisah — DATA BALANCE (`cleveland`, `statlog`, `cardio`)

| Metode | N_Sel | AP | BA | Recall | F1 | MCC | Precision | Specificity | Avg_Fitur | Red_% | Gap_cvAP_testAP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2.1_FS_only | 18 | 0.8153 | 0.8085 | 0.8076 | 0.7966 | 0.6165 | 0.7893 | 0.8095 | 7.1111 | 42.8904 | 0.0316 |
| V2.1_HPO_only | 18 | 0.8450 | 0.8329 | 0.8360 | 0.8228 | 0.6652 | 0.8139 | 0.8298 | 12.3333 | 0.0000 | 0.0123 |
| V2.1_Joint2_FS_HPO | 18 | 0.8412 | 0.8132 | 0.8177 | 0.8024 | 0.6264 | 0.7923 | 0.8087 | 7.8333 | 37.4126 | 0.0166 |
| V3_Imb_only | 18 | 0.8316 | 0.8136 | 0.8115 | 0.8027 | 0.6277 | 0.7978 | 0.8157 | 12.3333 | 0.0000 | 0.0099 |
| V3_Imb_FS | 18 | 0.7966 | 0.7774 | 0.8061 | 0.7701 | 0.5557 | 0.7433 | 0.7488 | 5.6111 | 55.7498 | 0.0500 |
| V3_Imb_HPO | 18 | 0.8470 | 0.8214 | 0.8215 | 0.8109 | 0.6418 | 0.8035 | 0.8213 | 12.3333 | 0.0000 | 0.0075 |
| V3_Joint3 | 18 | 0.8202 | 0.8031 | 0.8163 | 0.7923 | 0.6071 | 0.7762 | 0.7899 | 5.6111 | 55.4390 | 0.0333 |
| V4_Imb_only | 18 | 0.8254 | 0.8187 | 0.8136 | 0.8082 | 0.6372 | 0.8057 | 0.8237 | 12.3333 | 0.0000 | 0.0131 |
| V4_Imb_FS | 18 | 0.8107 | 0.7869 | 0.8066 | 0.7797 | 0.5732 | 0.7580 | 0.7672 | 7.5000 | 39.5882 | 0.0393 |
| V4_Imb_HPO | 18 | 0.8490 | 0.8271 | 0.8159 | 0.8169 | 0.6546 | 0.8203 | 0.8384 | 12.3333 | 0.0000 | 0.0041 |
| V4_Joint3 | 18 | 0.8330 | 0.8152 | 0.8333 | 0.8065 | 0.6290 | 0.7843 | 0.7971 | 8.3889 | 32.5952 | 0.0194 |

## 1B. Hasil Terpisah — DATA IMBALANCE (`brfss`, `framingham`, `hungarian`)

| Metode | N_Sel | AP | BA | Recall | F1 | MCC | Precision | Specificity | Avg_Fitur | Red_% | Gap_cvAP_testAP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V2.1_FS_only | 18 | 0.4697 | 0.7199 | 0.7101 | 0.4645 | 0.3510 | 0.3679 | 0.7296 | 8.4444 | 44.7198 | 0.0003 |
| V2.1_HPO_only | 18 | 0.4871 | 0.7417 | 0.7167 | 0.4895 | 0.3917 | 0.4006 | 0.7667 | 15.3333 | 0.0000 | -0.0114 |
| V2.1_Joint2_FS_HPO | 18 | 0.4814 | 0.7321 | 0.7252 | 0.4762 | 0.3705 | 0.3798 | 0.7390 | 9.0556 | 40.6600 | 0.0029 |
| V3_Imb_only | 18 | 0.4640 | 0.7293 | 0.7470 | 0.4738 | 0.3665 | 0.3618 | 0.7116 | 15.3333 | 0.0000 | 0.0038 |
| V3_Imb_FS | 18 | 0.4713 | 0.7249 | 0.6784 | 0.4747 | 0.3701 | 0.3989 | 0.7714 | 7.1667 | 52.9060 | -0.0035 |
| V3_Imb_HPO | 18 | 0.4808 | 0.7339 | 0.7488 | 0.4742 | 0.3714 | 0.3661 | 0.7189 | 15.3333 | 0.0000 | 0.0005 |
| V3_Joint3 | 18 | 0.4776 | 0.7211 | 0.7045 | 0.4638 | 0.3542 | 0.3810 | 0.7377 | 8.5000 | 43.5802 | 0.0048 |
| V4_Imb_only | 18 | 0.4702 | 0.7406 | 0.7326 | 0.4847 | 0.3876 | 0.3893 | 0.7486 | 15.3333 | 0.0000 | -0.0061 |
| V4_Imb_FS | 18 | 0.4799 | 0.7194 | 0.6870 | 0.4645 | 0.3514 | 0.3830 | 0.7517 | 8.8333 | 42.3789 | -0.0110 |
| V4_Imb_HPO | 18 | 0.4924 | 0.7397 | 0.7550 | 0.4774 | 0.3791 | 0.3823 | 0.7244 | 15.3333 | 0.0000 | -0.0165 |
| V4_Joint3 | 18 | 0.4925 | 0.7429 | 0.7494 | 0.4844 | 0.3871 | 0.3874 | 0.7364 | 9.6667 | 36.6714 | -0.0115 |

## 2. Perbandingan Terkontrol V4 vs V3 per Ukuran Dataset (`Small 200eval` vs `Large T=10`)

| Tahap | Grup_Ukuran | V3_AP | V4_AP | Delta_AP | V3_BA | V4_BA | Delta_BA | V3_GapAP | V4_GapAP | V3_Fitur | V4_Fitur |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Imb-Only | Small (clev/stat/hung) | 0.8417 | 0.8416 | -0.0001 | 0.8413 | 0.8571 | 0.0158 | 0.0185 | 0.0122 | 13.0000 | 13.0000 |
| Imb-Only | Large (card/fram/brfss) | 0.4538 | 0.4540 | 0.0002 | 0.7016 | 0.7022 | 0.0006 | -0.0047 | -0.0052 | 14.6667 | 14.6667 |
| Imb+FS | Small (clev/stat/hung) | 0.8280 | 0.8399 | 0.0119 | 0.8166 | 0.8127 | -0.0039 | 0.0402 | 0.0270 | 7.0556 | 8.1111 |
| Imb+FS | Large (card/fram/brfss) | 0.4398 | 0.4507 | 0.0108 | 0.6857 | 0.6936 | 0.0079 | 0.0062 | 0.0013 | 5.7222 | 8.2222 |
| Imb+HPO | Small (clev/stat/hung) | 0.8616 | 0.8698 | 0.0083 | 0.8515 | 0.8566 | 0.0051 | 0.0114 | -0.0011 | 13.0000 | 13.0000 |
| Imb+HPO | Large (card/fram/brfss) | 0.4662 | 0.4715 | 0.0054 | 0.7038 | 0.7102 | 0.0065 | -0.0034 | -0.0112 | 14.6667 | 14.6667 |
| Joint-3 | Small (clev/stat/hung) | 0.8477 | 0.8613 | 0.0136 | 0.8280 | 0.8470 | 0.0191 | 0.0308 | 0.0100 | 7.5000 | 9.2778 |
| Joint-3 | Large (card/fram/brfss) | 0.4501 | 0.4643 | 0.0142 | 0.6962 | 0.7110 | 0.0148 | 0.0072 | -0.0020 | 6.6111 | 8.7778 |

## 3. Rincian Per Dataset (V4 vs V2.1)

| Dataset | Kelompok | Metode | AP | BA | Precision | Recall | Specificity | Avg_Fitur |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cleveland | Balance | V2.1_HPO_only | 0.9425 | 0.8843 | 0.8324 | 0.9286 | 0.8400 | 13.0000 |
| cleveland | Balance | V2.1_Joint2_FS_HPO | 0.9381 | 0.8657 | 0.8203 | 0.9048 | 0.8267 | 9.0000 |
| cleveland | Balance | V4_Imb_only | 0.9173 | 0.8625 | 0.8406 | 0.8651 | 0.8600 | 13.0000 |
| cleveland | Balance | V4_Imb_FS | 0.9028 | 0.8338 | 0.7760 | 0.8810 | 0.7867 | 8.0000 |
| cleveland | Balance | V4_Imb_HPO | 0.9303 | 0.8678 | 0.8329 | 0.8889 | 0.8467 | 13.0000 |
| cleveland | Balance | V4_Joint3 | 0.9326 | 0.8597 | 0.7993 | 0.9127 | 0.8067 | 9.8333 |
| statlog | Balance | V2.1_HPO_only | 0.8225 | 0.8829 | 0.8512 | 0.8889 | 0.8768 | 13.0000 |
| statlog | Balance | V2.1_Joint2_FS_HPO | 0.8141 | 0.8472 | 0.8042 | 0.8611 | 0.8333 | 9.5000 |
| statlog | Balance | V4_Imb_only | 0.7975 | 0.8627 | 0.8268 | 0.8704 | 0.8551 | 13.0000 |
| statlog | Balance | V4_Imb_FS | 0.7746 | 0.8178 | 0.7753 | 0.8241 | 0.8116 | 8.6667 |
| statlog | Balance | V4_Imb_HPO | 0.8450 | 0.8798 | 0.8700 | 0.8611 | 0.8986 | 13.0000 |
| statlog | Balance | V4_Joint3 | 0.7937 | 0.8519 | 0.8047 | 0.8704 | 0.8333 | 9.1667 |
| cardio | Balance | V2.1_HPO_only | 0.7699 | 0.7315 | 0.7582 | 0.6904 | 0.7726 | 11.0000 |
| cardio | Balance | V2.1_Joint2_FS_HPO | 0.7716 | 0.7268 | 0.7523 | 0.6873 | 0.7662 | 5.0000 |
| cardio | Balance | V4_Imb_only | 0.7615 | 0.7307 | 0.7497 | 0.7054 | 0.7561 | 11.0000 |
| cardio | Balance | V4_Imb_FS | 0.7548 | 0.7090 | 0.7227 | 0.7147 | 0.7034 | 5.8333 |
| cardio | Balance | V4_Imb_HPO | 0.7717 | 0.7338 | 0.7578 | 0.6976 | 0.7700 | 11.0000 |
| cardio | Balance | V4_Joint3 | 0.7727 | 0.7340 | 0.7490 | 0.7167 | 0.7513 | 6.1667 |
| brfss | Imbalance | V2.1_HPO_only | 0.3015 | 0.7520 | 0.2127 | 0.7472 | 0.7568 | 18.0000 |
| brfss | Imbalance | V2.1_Joint2_FS_HPO | 0.2711 | 0.7548 | 0.2077 | 0.7694 | 0.7401 | 10.1667 |
| brfss | Imbalance | V4_Imb_only | 0.2826 | 0.7490 | 0.2064 | 0.7500 | 0.7481 | 18.0000 |
| brfss | Imbalance | V4_Imb_FS | 0.2876 | 0.7464 | 0.2094 | 0.7417 | 0.7512 | 10.5000 |
| brfss | Imbalance | V4_Imb_HPO | 0.3106 | 0.7575 | 0.1940 | 0.8083 | 0.7068 | 18.0000 |
| brfss | Imbalance | V4_Joint3 | 0.2965 | 0.7607 | 0.2034 | 0.7917 | 0.7297 | 11.1667 |
| framingham | Imbalance | V2.1_HPO_only | 0.3268 | 0.6278 | 0.2584 | 0.5278 | 0.7278 | 15.0000 |
| framingham | Imbalance | V2.1_Joint2_FS_HPO | 0.3144 | 0.6291 | 0.2595 | 0.5312 | 0.7269 | 9.0000 |
| framingham | Imbalance | V4_Imb_only | 0.3179 | 0.6269 | 0.2497 | 0.5417 | 0.7120 | 15.0000 |
| framingham | Imbalance | V4_Imb_FS | 0.3097 | 0.6253 | 0.2497 | 0.5382 | 0.7123 | 8.3333 |
| framingham | Imbalance | V4_Imb_HPO | 0.3324 | 0.6394 | 0.2524 | 0.5920 | 0.6867 | 15.0000 |
| framingham | Imbalance | V4_Joint3 | 0.3236 | 0.6384 | 0.2572 | 0.5712 | 0.7056 | 9.0000 |
| hungarian | Imbalance | V2.1_HPO_only | 0.8329 | 0.8452 | 0.7307 | 0.8750 | 0.8155 | 13.0000 |
| hungarian | Imbalance | V2.1_Joint2_FS_HPO | 0.8586 | 0.8125 | 0.6722 | 0.8750 | 0.7500 | 8.0000 |
| hungarian | Imbalance | V4_Imb_only | 0.8100 | 0.8460 | 0.7119 | 0.9062 | 0.7857 | 13.0000 |
| hungarian | Imbalance | V4_Imb_FS | 0.8423 | 0.7865 | 0.6900 | 0.7812 | 0.7917 | 7.6667 |
| hungarian | Imbalance | V4_Imb_HPO | 0.8343 | 0.8222 | 0.7006 | 0.8646 | 0.7798 | 13.0000 |
| hungarian | Imbalance | V4_Joint3 | 0.8575 | 0.8296 | 0.7015 | 0.8854 | 0.7738 | 8.8333 |

## 4. Pemenang Kelompok Imbalance & Metode pada PMG-SGO V4 Joint-3

### Data Balance

| imb_group | imb_method | Menang | AP | BA | Recall | Specificity |
| --- | --- | --- | --- | --- | --- | --- |
| algorithm_level | adaptive_cost_sensitive | 6 | 0.8002 | 0.8098 | 0.8120 | 0.8076 |
| hybrid | smote_enc_cluster | 3 | 0.8110 | 0.8647 | 0.8889 | 0.8406 |
| hybrid | smote_enc_gower_enn | 1 | 0.7757 | 0.7379 | 0.7090 | 0.7668 |
| oversampling | smote_enc | 3 | 0.8781 | 0.8245 | 0.8478 | 0.8012 |
| undersampling | cluster_under | 2 | 0.9348 | 0.8543 | 0.9286 | 0.7800 |
| undersampling | fast_iht | 3 | 0.8267 | 0.7668 | 0.7835 | 0.7502 |

### Data Imbalance

| imb_group | imb_method | Menang | AP | BA | Recall | Specificity |
| --- | --- | --- | --- | --- | --- | --- |
| algorithm_level | adaptive_cost_sensitive | 6 | 0.5799 | 0.7506 | 0.7979 | 0.7032 |
| algorithm_level | threshold_calibration | 1 | 0.3645 | 0.6730 | 0.6146 | 0.7315 |
| hybrid | smote_enc_cluster | 2 | 0.8521 | 0.8170 | 0.8125 | 0.8214 |
| hybrid | smote_enc_gower_enn | 1 | 0.3189 | 0.7790 | 0.8333 | 0.7246 |
| oversampling | smote_enc | 1 | 0.9006 | 0.8527 | 0.8125 | 0.8929 |
| undersampling | fast_iht | 7 | 0.2997 | 0.7043 | 0.6881 | 0.7205 |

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

### Nemenyi Mean Ranks (AP, BA, F1)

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

### Wilcoxon + Holm-Bonferroni

| regime_group | anchor | comparison | metric | n | mean_a | mean_b | mean_diff | p_wilcoxon | p_holm | sig_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_average_precision | 18 | 0.8330 | 0.8153 | 0.0176 | 0.1084 | 0.7587 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_average_precision | 18 | 0.8330 | 0.8450 | -0.0120 | 0.1187 | 0.7587 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_Joint2_FS_HPO | test_average_precision | 18 | 0.8330 | 0.8412 | -0.0082 | 0.3465 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_only | test_average_precision | 18 | 0.8330 | 0.8316 | 0.0014 | 0.5226 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_average_precision | 18 | 0.8330 | 0.7966 | 0.0364 | 0.0139 | 0.1387 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_average_precision | 18 | 0.8330 | 0.8470 | -0.0140 | 0.0385 | 0.3081 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_average_precision | 18 | 0.8330 | 0.8202 | 0.0128 | 0.2288 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_only | test_average_precision | 18 | 0.8330 | 0.8254 | 0.0076 | 0.2462 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_average_precision | 18 | 0.8330 | 0.8107 | 0.0223 | 0.0342 | 0.3081 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_average_precision | 18 | 0.8330 | 0.8490 | -0.0160 | 0.3038 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_balanced_accuracy | 18 | 0.8152 | 0.8085 | 0.0066 | 0.2329 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_balanced_accuracy | 18 | 0.8152 | 0.8329 | -0.0177 | 0.0640 | 0.5764 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_Joint2_FS_HPO | test_balanced_accuracy | 18 | 0.8152 | 0.8132 | 0.0019 | 0.6791 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_only | test_balanced_accuracy | 18 | 0.8152 | 0.8136 | 0.0016 | 0.6529 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_balanced_accuracy | 18 | 0.8152 | 0.7774 | 0.0377 | 0.0158 | 0.1576 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_balanced_accuracy | 18 | 0.8152 | 0.8214 | -0.0062 | 0.4955 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_balanced_accuracy | 18 | 0.8152 | 0.8031 | 0.0121 | 0.1298 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_only | test_balanced_accuracy | 18 | 0.8152 | 0.8187 | -0.0035 | 0.9176 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_balanced_accuracy | 18 | 0.8152 | 0.7869 | 0.0283 | 0.1488 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_balanced_accuracy | 18 | 0.8152 | 0.8271 | -0.0119 | 0.2461 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_recall | 18 | 0.8333 | 0.8076 | 0.0257 | 0.1161 | 0.8307 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_recall | 18 | 0.8333 | 0.8360 | -0.0027 | 0.8938 | 0.8938 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_Joint2_FS_HPO | test_recall | 18 | 0.8333 | 0.8177 | 0.0155 | 0.1299 | 0.8307 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_only | test_recall | 18 | 0.8333 | 0.8115 | 0.0217 | 0.1161 | 0.8307 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_recall | 18 | 0.8333 | 0.8061 | 0.0272 | 0.0910 | 0.8307 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_recall | 18 | 0.8333 | 0.8215 | 0.0117 | 0.1683 | 0.8307 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_recall | 18 | 0.8333 | 0.8163 | 0.0170 | 0.0992 | 0.8307 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_only | test_recall | 18 | 0.8333 | 0.8136 | 0.0197 | 0.2672 | 0.8307 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_recall | 18 | 0.8333 | 0.8066 | 0.0267 | 0.2323 | 0.8307 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_recall | 18 | 0.8333 | 0.8159 | 0.0174 | 0.0831 | 0.8307 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_specificity | 18 | 0.7971 | 0.8095 | -0.0124 | 0.4446 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_specificity | 18 | 0.7971 | 0.8298 | -0.0327 | 0.0099 | 0.0890 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V2.1_Joint2_FS_HPO | test_specificity | 18 | 0.7971 | 0.8087 | -0.0116 | 0.4261 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_only | test_specificity | 18 | 0.7971 | 0.8157 | -0.0186 | 0.2091 | 0.8577 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_specificity | 18 | 0.7971 | 0.7488 | 0.0483 | 0.0437 | 0.3058 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_specificity | 18 | 0.7971 | 0.8213 | -0.0242 | 0.0172 | 0.1375 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_specificity | 18 | 0.7971 | 0.7899 | 0.0072 | 0.4509 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_only | test_specificity | 18 | 0.7971 | 0.8237 | -0.0266 | 0.1025 | 0.6148 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_specificity | 18 | 0.7971 | 0.7672 | 0.0299 | 0.1715 | 0.8577 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_specificity | 18 | 0.7971 | 0.8384 | -0.0413 | 0.0029 | 0.0285 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_average_precision | 18 | 0.8490 | 0.8153 | 0.0336 | 0.0034 | 0.0269 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_average_precision | 18 | 0.8490 | 0.8450 | 0.0040 | 0.4348 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_average_precision | 18 | 0.8490 | 0.8412 | 0.0077 | 0.9323 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_average_precision | 18 | 0.8490 | 0.8316 | 0.0174 | 0.0483 | 0.2414 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_average_precision | 18 | 0.8490 | 0.7966 | 0.0524 | 0.0001 | 0.0008 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_HPO | test_average_precision | 18 | 0.8490 | 0.8470 | 0.0020 | 0.7583 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_average_precision | 18 | 0.8490 | 0.8202 | 0.0288 | 0.0056 | 0.0392 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_only | test_average_precision | 18 | 0.8490 | 0.8254 | 0.0235 | 0.0237 | 0.1420 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_average_precision | 18 | 0.8490 | 0.8107 | 0.0383 | 0.0019 | 0.0174 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_average_precision | 18 | 0.8490 | 0.8330 | 0.0160 | 0.3038 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_balanced_accuracy | 18 | 0.8271 | 0.8085 | 0.0186 | 0.1929 | 0.9646 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_balanced_accuracy | 18 | 0.8271 | 0.8329 | -0.0057 | 0.9250 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_balanced_accuracy | 18 | 0.8271 | 0.8132 | 0.0139 | 0.0975 | 0.6822 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_balanced_accuracy | 18 | 0.8271 | 0.8136 | 0.0135 | 0.1359 | 0.8155 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_balanced_accuracy | 18 | 0.8271 | 0.7774 | 0.0497 | 0.0028 | 0.0281 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_HPO | test_balanced_accuracy | 18 | 0.8271 | 0.8214 | 0.0057 | 0.7531 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_balanced_accuracy | 18 | 0.8271 | 0.8031 | 0.0241 | 0.0168 | 0.1345 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_only | test_balanced_accuracy | 18 | 0.8271 | 0.8187 | 0.0085 | 0.3837 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_balanced_accuracy | 18 | 0.8271 | 0.7869 | 0.0402 | 0.0120 | 0.1083 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_balanced_accuracy | 18 | 0.8271 | 0.8152 | 0.0119 | 0.2461 | 0.9845 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_recall | 18 | 0.8159 | 0.8076 | 0.0083 | 0.5295 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_recall | 18 | 0.8159 | 0.8360 | -0.0201 | 0.1838 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_recall | 18 | 0.8159 | 0.8177 | -0.0019 | 1.0000 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_recall | 18 | 0.8159 | 0.8115 | 0.0044 | 0.8999 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_recall | 18 | 0.8159 | 0.8061 | 0.0098 | 0.5295 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_HPO | test_recall | 18 | 0.8159 | 0.8215 | -0.0057 | 0.3598 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_recall | 18 | 0.8159 | 0.8163 | -0.0004 | 0.3281 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_only | test_recall | 18 | 0.8159 | 0.8136 | 0.0023 | 0.8504 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_recall | 18 | 0.8159 | 0.8066 | 0.0093 | 0.7297 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_recall | 18 | 0.8159 | 0.8333 | -0.0174 | 0.0831 | 0.8307 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_specificity | 18 | 0.8384 | 0.8095 | 0.0289 | 0.0353 | 0.1413 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_specificity | 18 | 0.8384 | 0.8298 | 0.0086 | 0.1819 | 0.1819 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_specificity | 18 | 0.8384 | 0.8087 | 0.0296 | 0.0278 | 0.1391 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_specificity | 18 | 0.8384 | 0.8157 | 0.0227 | 0.0230 | 0.1379 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_specificity | 18 | 0.8384 | 0.7488 | 0.0896 | 0.0010 | 0.0088 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_HPO | test_specificity | 18 | 0.8384 | 0.8213 | 0.0171 | 0.0684 | 0.1819 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_specificity | 18 | 0.8384 | 0.7899 | 0.0485 | 0.0104 | 0.0731 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_only | test_specificity | 18 | 0.8384 | 0.8237 | 0.0147 | 0.0606 | 0.1819 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_specificity | 18 | 0.8384 | 0.7672 | 0.0712 | 0.0006 | 0.0065 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_specificity | 18 | 0.8384 | 0.7971 | 0.0413 | 0.0029 | 0.0228 | 1 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_average_precision | 18 | 0.4925 | 0.4697 | 0.0228 | 0.0385 | 0.3849 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_average_precision | 18 | 0.4925 | 0.4871 | 0.0055 | 0.5226 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_Joint2_FS_HPO | test_average_precision | 18 | 0.4925 | 0.4814 | 0.0112 | 0.2645 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_only | test_average_precision | 18 | 0.4925 | 0.4640 | 0.0286 | 0.0385 | 0.3849 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_average_precision | 18 | 0.4925 | 0.4713 | 0.0213 | 0.3692 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_average_precision | 18 | 0.4925 | 0.4808 | 0.0118 | 0.3465 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_average_precision | 18 | 0.4925 | 0.4776 | 0.0149 | 0.1773 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_only | test_average_precision | 18 | 0.4925 | 0.4702 | 0.0224 | 0.0898 | 0.7181 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_average_precision | 18 | 0.4925 | 0.4799 | 0.0127 | 0.4683 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_average_precision | 18 | 0.4925 | 0.4924 | 0.0001 | 0.9661 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_balanced_accuracy | 18 | 0.7429 | 0.7199 | 0.0230 | 0.0168 | 0.1514 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_balanced_accuracy | 18 | 0.7429 | 0.7417 | 0.0012 | 0.8960 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_Joint2_FS_HPO | test_balanced_accuracy | 18 | 0.7429 | 0.7321 | 0.0108 | 0.0582 | 0.4075 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_only | test_balanced_accuracy | 18 | 0.7429 | 0.7293 | 0.0136 | 0.0684 | 0.4103 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_balanced_accuracy | 18 | 0.7429 | 0.7249 | 0.0180 | 0.0777 | 0.4103 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_balanced_accuracy | 18 | 0.7429 | 0.7339 | 0.0090 | 0.0741 | 0.4103 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_balanced_accuracy | 18 | 0.7429 | 0.7211 | 0.0218 | 0.0049 | 0.0485 | 1 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_only | test_balanced_accuracy | 18 | 0.7429 | 0.7406 | 0.0023 | 0.6474 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_balanced_accuracy | 18 | 0.7429 | 0.7194 | 0.0235 | 0.0245 | 0.1963 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_balanced_accuracy | 18 | 0.7429 | 0.7397 | 0.0032 | 0.5695 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_recall | 18 | 0.7494 | 0.7101 | 0.0394 | 0.0523 | 0.3138 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_recall | 18 | 0.7494 | 0.7167 | 0.0328 | 0.0731 | 0.3654 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_Joint2_FS_HPO | test_recall | 18 | 0.7494 | 0.7252 | 0.0242 | 0.0442 | 0.3097 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_only | test_recall | 18 | 0.7494 | 0.7470 | 0.0024 | 0.7367 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_recall | 18 | 0.7494 | 0.6784 | 0.0711 | 0.0197 | 0.1838 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_recall | 18 | 0.7494 | 0.7488 | 0.0006 | 0.7390 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_recall | 18 | 0.7494 | 0.7045 | 0.0449 | 0.0238 | 0.1900 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_only | test_recall | 18 | 0.7494 | 0.7326 | 0.0168 | 0.7762 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_recall | 18 | 0.7494 | 0.6870 | 0.0624 | 0.0184 | 0.1838 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_recall | 18 | 0.7494 | 0.7550 | -0.0056 | 0.8562 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_FS_only | test_specificity | 18 | 0.7364 | 0.7296 | 0.0067 | 0.9811 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_HPO_only | test_specificity | 18 | 0.7364 | 0.7667 | -0.0303 | 0.0556 | 0.5564 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V2.1_Joint2_FS_HPO | test_specificity | 18 | 0.7364 | 0.7390 | -0.0026 | 0.4142 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_only | test_specificity | 18 | 0.7364 | 0.7116 | 0.0248 | 0.2868 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_FS | test_specificity | 18 | 0.7364 | 0.7714 | -0.0350 | 0.0609 | 0.5564 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Imb_HPO | test_specificity | 18 | 0.7364 | 0.7189 | 0.0175 | 0.4080 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V3_Joint3 | test_specificity | 18 | 0.7364 | 0.7377 | -0.0014 | 0.8564 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_only | test_specificity | 18 | 0.7364 | 0.7486 | -0.0122 | 0.5227 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_FS | test_specificity | 18 | 0.7364 | 0.7517 | -0.0154 | 0.3010 | 1.0000 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_V4_Imb_HPO | test_specificity | 18 | 0.7364 | 0.7244 | 0.0119 | 0.4228 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_average_precision | 18 | 0.4924 | 0.4697 | 0.0227 | 0.0304 | 0.2429 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_average_precision | 18 | 0.4924 | 0.4871 | 0.0053 | 0.3692 | 0.9848 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_average_precision | 18 | 0.4924 | 0.4814 | 0.0110 | 0.2462 | 0.9848 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_average_precision | 18 | 0.4924 | 0.4640 | 0.0284 | 0.0056 | 0.0560 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_average_precision | 18 | 0.4924 | 0.4713 | 0.0211 | 0.1540 | 0.9243 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_HPO | test_average_precision | 18 | 0.4924 | 0.4808 | 0.0116 | 0.0237 | 0.2131 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_average_precision | 18 | 0.4924 | 0.4776 | 0.0148 | 0.1815 | 0.9243 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_only | test_average_precision | 18 | 0.4924 | 0.4702 | 0.0223 | 0.1187 | 0.8309 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_average_precision | 18 | 0.4924 | 0.4799 | 0.0126 | 0.2645 | 0.9848 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_average_precision | 18 | 0.4924 | 0.4925 | -0.0001 | 0.9661 | 0.9848 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_balanced_accuracy | 18 | 0.7397 | 0.7199 | 0.0198 | 0.0099 | 0.0888 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_balanced_accuracy | 18 | 0.7397 | 0.7417 | -0.0020 | 0.8986 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_balanced_accuracy | 18 | 0.7397 | 0.7321 | 0.0076 | 0.4922 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_balanced_accuracy | 18 | 0.7397 | 0.7293 | 0.0104 | 0.1488 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_balanced_accuracy | 18 | 0.7397 | 0.7249 | 0.0148 | 0.3927 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_HPO | test_balanced_accuracy | 18 | 0.7397 | 0.7339 | 0.0058 | 0.2288 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_balanced_accuracy | 18 | 0.7397 | 0.7211 | 0.0186 | 0.0047 | 0.0475 | 1 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_only | test_balanced_accuracy | 18 | 0.7397 | 0.7406 | -0.0009 | 0.6951 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_balanced_accuracy | 18 | 0.7397 | 0.7194 | 0.0203 | 0.0352 | 0.2813 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_balanced_accuracy | 18 | 0.7397 | 0.7429 | -0.0032 | 0.5695 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_recall | 18 | 0.7550 | 0.7101 | 0.0449 | 0.0499 | 0.3688 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_recall | 18 | 0.7550 | 0.7167 | 0.0383 | 0.0934 | 0.5606 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_recall | 18 | 0.7550 | 0.7252 | 0.0297 | 0.3432 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_recall | 18 | 0.7550 | 0.7470 | 0.0080 | 0.6024 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_recall | 18 | 0.7550 | 0.6784 | 0.0766 | 0.0150 | 0.1353 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_HPO | test_recall | 18 | 0.7550 | 0.7488 | 0.0061 | 0.5380 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_recall | 18 | 0.7550 | 0.7045 | 0.0505 | 0.0461 | 0.3688 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_only | test_recall | 18 | 0.7550 | 0.7326 | 0.0223 | 0.3557 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_recall | 18 | 0.7550 | 0.6870 | 0.0679 | 0.0068 | 0.0683 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_recall | 18 | 0.7550 | 0.7494 | 0.0056 | 0.8562 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_FS_only | test_specificity | 18 | 0.7244 | 0.7296 | -0.0052 | 0.7959 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_HPO_only | test_specificity | 18 | 0.7244 | 0.7667 | -0.0423 | 0.0179 | 0.1791 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V2.1_Joint2_FS_HPO | test_specificity | 18 | 0.7244 | 0.7390 | -0.0146 | 0.1961 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_only | test_specificity | 18 | 0.7244 | 0.7116 | 0.0128 | 0.9811 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_FS | test_specificity | 18 | 0.7244 | 0.7714 | -0.0470 | 0.0231 | 0.2075 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Imb_HPO | test_specificity | 18 | 0.7244 | 0.7189 | 0.0055 | 0.6163 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V3_Joint3 | test_specificity | 18 | 0.7244 | 0.7377 | -0.0133 | 0.6528 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_only | test_specificity | 18 | 0.7244 | 0.7486 | -0.0242 | 0.1421 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Imb_FS | test_specificity | 18 | 0.7244 | 0.7517 | -0.0273 | 0.1474 | 1.0000 | 0 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_V4_Joint3 | test_specificity | 18 | 0.7244 | 0.7364 | -0.0119 | 0.4228 | 1.0000 | 0 |

## 6. Figur

- `figures_v4/fig1_v4_balance_vs_imbalance_ablation.png`
- `figures_v4/fig2_v4_pr_specificity_tradeoff.png`
- `figures_v4/fig3_v4_vs_v3_overfitting_gap.png`
- `figures_v4/fig4_v4_4groups_balance_vs_imbalance.png`
- `figures_v4/fig5_v4_per_dataset_heatmap.png`
