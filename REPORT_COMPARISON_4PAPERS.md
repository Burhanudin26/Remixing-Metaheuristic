# REPORT_COMPARISON_4PAPERS — Analisis Individual Per Paper & Confusion Matrix vs PMG-SGO

**Protokol Adil & Bebas Kebocoran (*Leakage-Free Parity*):**
- Seluruh 7 model dari 4 paper referensi dijalankan 3 seed (`42, 52, 62`, total 126 sel) pada **6 dataset & split identik 70/15/15** (`data/*.npz`) tanpa *pre-split oversampling/FS leakage* dan tanpa evaluasi test set saat optimasi.
- Untuk menjawab komparasi **tiap paper berdiri sendiri (tidak digabung)** dan **Confusion Matrix**, dipilih **1 model terbaik dari kita**: **`PMG-SGO V4 Imb+HPO (Stacking)`** (`v4_exp4_multiseed_imb_hpo.csv`, rata-rata 3 seed `Composite 0.5*AP + 0.5*BA = 0.7326`, tertinggi dari seluruh kandidat V2.1/V3/V4), lalu dibandingkan langsung 1-vs-1 terhadap masing-masing dari 4 paper referensi:
  1. **Paper 1 — Sen & Bhattacharya (2025, *Sci. Rep.*)**: `Paper1_BEE_CatBoost` (`cat`, in-fold `RandomOverSampler`, LogLoss)
  2. **Paper 2 — Deepika & Bharathi (2026, *BSPC*)**: `Paper2_MA_SVM` (`svm` — terbaik di antara `MA_SVM/RF/KNN`, Accuracy-only, No Imbalance)
  3. **Paper 3 — Sowmiya et al. (2025, *CBM*)**: `Paper3_IBSSA_Stack` (`stack`, Accuracy + 0.01*Sparsity, No Imbalance)
  4. **Paper 4 — Naik et al. (2025, *Sci. Rep.*)**: `Paper4_SGO_RF` (`rf` — BA/RecPos/MCC terbaik Paper 4; plus varian `Paper4_SGO_XGB`, Accuracy-only, No Imbalance)

## 1. Spesifikasi Replikasi 4 Paper Referensi

| paper_model | paper_ref | matched_classifier | opt_task | fitness_type | imbalance_type |
| --- | --- | --- | --- | --- | --- |
| Paper1_BEE_CatBoost | Sen & Bhattacharya (2025, Sci. Rep.) | cat | HPO (Bees Algorithm, 5D) | LogLoss (Cross-Entropy) | RandomOverSampler (in-fold) |
| Paper2_MA_SVM | Deepika & Bharathi (2026, BSPC) | svm | FS (MA+Sigmoid) + GridSearchCV | Accuracy (Pure) | None |
| Paper2_MA_RF | Deepika & Bharathi (2026, BSPC) | rf | FS (MA+Sigmoid) + RandomizedSearchCV | Accuracy (Pure) | None |
| Paper2_MA_KNN | Deepika & Bharathi (2026, BSPC) | knn | FS (MA+Sigmoid) + Default KNN(k=5) | Accuracy (Pure) | None |
| Paper3_IBSSA_Stack | Sowmiya et al. (2025, CBM) | stack | FS (IBSSA-OBL-GWO) + Fixed Stacking | Accuracy + 0.01*Sparsity | None |
| Paper4_SGO_RF | Naik et al. (2025, Sci. Rep.) | rf | HPO (Standard SGO, 8D) | Accuracy (Pure) | None |
| Paper4_SGO_XGB | Naik et al. (2025, Sci. Rep.) | xgb | HPO (Standard SGO, 9D) | Accuracy (Pure) | None |

## 2. Komparasi Individual Per Paper (Tiap Paper Terpisah, 3-Seed `42, 52, 62`)

### 2A. Ringkasan Performa 5-Way Lintas 3 Strata (`Our Best` vs Masing-Masing 4 Paper)

| Stratum | Model | Role | N_Eval | AP | AP_SD | BA | BA_SD | Recall_Pos | RecPos_SD | Recall_Neg(Spec) | RecNeg_SD | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | Our_Best_V4_ImbHPO_Stack | Our Best | 18 | 0.6752 | 0.0163 | 0.7901 | 0.0117 | 0.7910 | 0.0392 | 0.7891 | 0.0362 | 0.6564 | 0.5303 |
| all_6_datasets | Paper1_Sen2025 | Primary_4Paper | 18 | 0.6613 | 0.0131 | 0.7495 | 0.0216 | 0.6667 | 0.0379 | 0.8324 | 0.0182 | 0.6374 | 0.4965 |
| all_6_datasets | Paper2_Deepika2026 | Primary_4Paper | 18 | 0.6295 | 0.0199 | 0.7076 | 0.0220 | 0.5218 | 0.0466 | 0.8935 | 0.0241 | 0.5326 | 0.4270 |
| all_6_datasets | Paper3_Sowmiya2025 | Primary_4Paper | 18 | 0.5409 | 0.0497 | 0.6879 | 0.0282 | 0.4933 | 0.0450 | 0.8825 | 0.0309 | 0.5000 | 0.3837 |
| all_6_datasets | Paper4_Naik2025 | Primary_4Paper | 18 | 0.6647 | 0.0163 | 0.7233 | 0.0178 | 0.5535 | 0.0210 | 0.8931 | 0.0209 | 0.5592 | 0.4693 |
| all_6_datasets | Paper4_Naik2025_XGB | Alt_Variant | 18 | 0.6776 | 0.0101 | 0.7142 | 0.0123 | 0.5355 | 0.0221 | 0.8929 | 0.0134 | 0.5497 | 0.4521 |
| all_6_datasets | Paper2_Deepika2026_RF | Alt_Variant | 18 | 0.6260 | 0.0420 | 0.7038 | 0.0195 | 0.5319 | 0.0474 | 0.8757 | 0.0282 | 0.5306 | 0.4228 |
| all_6_datasets | Paper2_Deepika2026_KNN | Alt_Variant | 18 | 0.5785 | 0.0333 | 0.6953 | 0.0318 | 0.5436 | 0.0586 | 0.8470 | 0.0388 | 0.5424 | 0.4049 |
| data_balance | Our_Best_V4_ImbHPO_Stack | Our Best | 9 | 0.8520 | 0.0087 | 0.8300 | 0.0082 | 0.8174 | 0.0021 | 0.8426 | 0.0181 | 0.8207 | 0.6612 |
| data_balance | Paper1_Sen2025 | Primary_4Paper | 9 | 0.8399 | 0.0058 | 0.8109 | 0.0168 | 0.8254 | 0.0205 | 0.7963 | 0.0261 | 0.8001 | 0.6202 |
| data_balance | Paper2_Deepika2026 | Primary_4Paper | 9 | 0.8519 | 0.0093 | 0.8093 | 0.0323 | 0.7982 | 0.0681 | 0.8203 | 0.0403 | 0.7966 | 0.6217 |
| data_balance | Paper3_Sowmiya2025 | Primary_4Paper | 9 | 0.7616 | 0.0694 | 0.7949 | 0.0285 | 0.7852 | 0.0466 | 0.8047 | 0.0437 | 0.7786 | 0.5970 |
| data_balance | Paper4_Naik2025 | Primary_4Paper | 9 | 0.8479 | 0.0134 | 0.8159 | 0.0221 | 0.8085 | 0.0144 | 0.8233 | 0.0404 | 0.8052 | 0.6323 |
| data_balance | Paper4_Naik2025_XGB | Alt_Variant | 9 | 0.8553 | 0.0078 | 0.8220 | 0.0109 | 0.8164 | 0.0180 | 0.8277 | 0.0190 | 0.8123 | 0.6459 |
| data_balance | Paper2_Deepika2026_RF | Alt_Variant | 9 | 0.8271 | 0.0259 | 0.7997 | 0.0113 | 0.7871 | 0.0495 | 0.8123 | 0.0349 | 0.7869 | 0.6015 |
| data_balance | Paper2_Deepika2026_KNN | Alt_Variant | 9 | 0.7713 | 0.0322 | 0.7824 | 0.0314 | 0.7893 | 0.0377 | 0.7756 | 0.0544 | 0.7731 | 0.5664 |
| data_imbalance | Our_Best_V4_ImbHPO_Stack | Our Best | 9 | 0.4983 | 0.0239 | 0.7501 | 0.0153 | 0.7646 | 0.0763 | 0.7356 | 0.0543 | 0.4921 | 0.3994 |
| data_imbalance | Paper1_Sen2025 | Primary_4Paper | 9 | 0.4826 | 0.0205 | 0.6882 | 0.0263 | 0.5079 | 0.0553 | 0.8685 | 0.0104 | 0.4746 | 0.3728 |
| data_imbalance | Paper2_Deepika2026 | Primary_4Paper | 9 | 0.4071 | 0.0304 | 0.6060 | 0.0117 | 0.2454 | 0.0252 | 0.9666 | 0.0078 | 0.2687 | 0.2323 |
| data_imbalance | Paper3_Sowmiya2025 | Primary_4Paper | 9 | 0.3202 | 0.0300 | 0.5809 | 0.0279 | 0.2014 | 0.0434 | 0.9603 | 0.0182 | 0.2214 | 0.1704 |
| data_imbalance | Paper4_Naik2025 | Primary_4Paper | 9 | 0.4815 | 0.0192 | 0.6308 | 0.0135 | 0.2986 | 0.0275 | 0.9630 | 0.0014 | 0.3132 | 0.3063 |
| data_imbalance | Paper4_Naik2025_XGB | Alt_Variant | 9 | 0.5000 | 0.0125 | 0.6063 | 0.0137 | 0.2546 | 0.0261 | 0.9581 | 0.0078 | 0.2871 | 0.2584 |
| data_imbalance | Paper2_Deepika2026_RF | Alt_Variant | 9 | 0.4248 | 0.0582 | 0.6079 | 0.0277 | 0.2766 | 0.0454 | 0.9391 | 0.0215 | 0.2743 | 0.2440 |
| data_imbalance | Paper2_Deepika2026_KNN | Alt_Variant | 9 | 0.3857 | 0.0344 | 0.6081 | 0.0322 | 0.2979 | 0.0795 | 0.9183 | 0.0233 | 0.3118 | 0.2433 |

### 2B. Uji Friedman 5-Way (`n=18` All 6 DS, `n=9` Balance, `n=9` Imbalance)

| stratum | metric | n_blocks | k | p |
| --- | --- | --- | --- | --- |
| all_6_datasets | test_average_precision | 18 | 5 | 0.0000 |
| all_6_datasets | test_balanced_accuracy | 18 | 5 | 0.0000 |
| all_6_datasets | test_recall | 18 | 5 | 0.0002 |
| all_6_datasets | test_specificity | 18 | 5 | 0.0278 |
| all_6_datasets | test_f1 | 18 | 5 | 0.0000 |
| all_6_datasets | test_mcc | 18 | 5 | 0.0002 |
| data_balance | test_average_precision | 9 | 5 | 0.0069 |
| data_balance | test_balanced_accuracy | 9 | 5 | 0.0412 |
| data_balance | test_recall | 9 | 5 | 0.4988 |
| data_balance | test_specificity | 9 | 5 | 0.9218 |
| data_balance | test_f1 | 9 | 5 | 0.0611 |
| data_balance | test_mcc | 9 | 5 | 0.0412 |
| data_imbalance | test_average_precision | 9 | 5 | 0.0009 |
| data_imbalance | test_balanced_accuracy | 9 | 5 | 0.0004 |
| data_imbalance | test_recall | 9 | 5 | 0.0000 |
| data_imbalance | test_specificity | 9 | 5 | 0.0000 |
| data_imbalance | test_f1 | 9 | 5 | 0.0002 |
| data_imbalance | test_mcc | 9 | 5 | 0.0091 |

### 2C. Peringkat Nemenyi 5-Way (`Our Best` vs 4 Paper Terpisah)

| stratum | metric | method | mean_rank | n_blocks | cd |
| --- | --- | --- | --- | --- | --- |
| all_6_datasets | test_average_precision | Our_Best_V4_ImbHPO_Stack | 2.2778 | 18 | 1.4378 |
| all_6_datasets | test_average_precision | Paper1_Sen2025 | 2.5000 | 18 | 1.4378 |
| all_6_datasets | test_average_precision | Paper2_Deepika2026 | 2.6667 | 18 | 1.4378 |
| all_6_datasets | test_average_precision | Paper3_Sowmiya2025 | 4.7778 | 18 | 1.4378 |
| all_6_datasets | test_average_precision | Paper4_Naik2025 | 2.7778 | 18 | 1.4378 |
| all_6_datasets | test_balanced_accuracy | Our_Best_V4_ImbHPO_Stack | 1.7500 | 18 | 1.4378 |
| all_6_datasets | test_balanced_accuracy | Paper1_Sen2025 | 2.3889 | 18 | 1.4378 |
| all_6_datasets | test_balanced_accuracy | Paper2_Deepika2026 | 3.3889 | 18 | 1.4378 |
| all_6_datasets | test_balanced_accuracy | Paper3_Sowmiya2025 | 4.2500 | 18 | 1.4378 |
| all_6_datasets | test_balanced_accuracy | Paper4_Naik2025 | 3.2222 | 18 | 1.4378 |
| all_6_datasets | test_recall | Our_Best_V4_ImbHPO_Stack | 2.0000 | 18 | 1.4378 |
| all_6_datasets | test_recall | Paper1_Sen2025 | 2.3611 | 18 | 1.4378 |
| all_6_datasets | test_recall | Paper2_Deepika2026 | 3.3333 | 18 | 1.4378 |
| all_6_datasets | test_recall | Paper3_Sowmiya2025 | 4.0556 | 18 | 1.4378 |
| all_6_datasets | test_recall | Paper4_Naik2025 | 3.2500 | 18 | 1.4378 |
| all_6_datasets | test_specificity | Our_Best_V4_ImbHPO_Stack | 3.6667 | 18 | 1.4378 |
| all_6_datasets | test_specificity | Paper1_Sen2025 | 3.5833 | 18 | 1.4378 |
| all_6_datasets | test_specificity | Paper2_Deepika2026 | 2.5833 | 18 | 1.4378 |
| all_6_datasets | test_specificity | Paper3_Sowmiya2025 | 2.4167 | 18 | 1.4378 |
| all_6_datasets | test_specificity | Paper4_Naik2025 | 2.7500 | 18 | 1.4378 |
| data_balance | test_average_precision | Our_Best_V4_ImbHPO_Stack | 2.4444 | 9 | 2.0333 |
| data_balance | test_average_precision | Paper1_Sen2025 | 2.7778 | 9 | 2.0333 |
| data_balance | test_average_precision | Paper2_Deepika2026 | 2.1111 | 9 | 2.0333 |
| data_balance | test_average_precision | Paper3_Sowmiya2025 | 4.6667 | 9 | 2.0333 |
| data_balance | test_average_precision | Paper4_Naik2025 | 3.0000 | 9 | 2.0333 |
| data_balance | test_balanced_accuracy | Our_Best_V4_ImbHPO_Stack | 2.1111 | 9 | 2.0333 |
| data_balance | test_balanced_accuracy | Paper1_Sen2025 | 2.5000 | 9 | 2.0333 |
| data_balance | test_balanced_accuracy | Paper2_Deepika2026 | 2.9444 | 9 | 2.0333 |
| data_balance | test_balanced_accuracy | Paper3_Sowmiya2025 | 4.2778 | 9 | 2.0333 |
| data_balance | test_balanced_accuracy | Paper4_Naik2025 | 3.1667 | 9 | 2.0333 |
| data_balance | test_recall | Our_Best_V4_ImbHPO_Stack | 2.6667 | 9 | 2.0333 |
| data_balance | test_recall | Paper1_Sen2025 | 2.7222 | 9 | 2.0333 |
| data_balance | test_recall | Paper2_Deepika2026 | 2.6667 | 9 | 2.0333 |
| data_balance | test_recall | Paper3_Sowmiya2025 | 3.6111 | 9 | 2.0333 |
| data_balance | test_recall | Paper4_Naik2025 | 3.3333 | 9 | 2.0333 |
| data_balance | test_specificity | Our_Best_V4_ImbHPO_Stack | 2.6111 | 9 | 2.0333 |
| data_balance | test_specificity | Paper1_Sen2025 | 3.0000 | 9 | 2.0333 |
| data_balance | test_specificity | Paper2_Deepika2026 | 3.0000 | 9 | 2.0333 |
| data_balance | test_specificity | Paper3_Sowmiya2025 | 3.2222 | 9 | 2.0333 |
| data_balance | test_specificity | Paper4_Naik2025 | 3.1667 | 9 | 2.0333 |
| data_imbalance | test_average_precision | Our_Best_V4_ImbHPO_Stack | 2.1111 | 9 | 2.0333 |
| data_imbalance | test_average_precision | Paper1_Sen2025 | 2.2222 | 9 | 2.0333 |
| data_imbalance | test_average_precision | Paper2_Deepika2026 | 3.2222 | 9 | 2.0333 |
| data_imbalance | test_average_precision | Paper3_Sowmiya2025 | 4.8889 | 9 | 2.0333 |
| data_imbalance | test_average_precision | Paper4_Naik2025 | 2.5556 | 9 | 2.0333 |
| data_imbalance | test_balanced_accuracy | Our_Best_V4_ImbHPO_Stack | 1.3889 | 9 | 2.0333 |
| data_imbalance | test_balanced_accuracy | Paper1_Sen2025 | 2.2778 | 9 | 2.0333 |
| data_imbalance | test_balanced_accuracy | Paper2_Deepika2026 | 3.8333 | 9 | 2.0333 |
| data_imbalance | test_balanced_accuracy | Paper3_Sowmiya2025 | 4.2222 | 9 | 2.0333 |
| data_imbalance | test_balanced_accuracy | Paper4_Naik2025 | 3.2778 | 9 | 2.0333 |
| data_imbalance | test_recall | Our_Best_V4_ImbHPO_Stack | 1.3333 | 9 | 2.0333 |
| data_imbalance | test_recall | Paper1_Sen2025 | 2.0000 | 9 | 2.0333 |
| data_imbalance | test_recall | Paper2_Deepika2026 | 4.0000 | 9 | 2.0333 |
| data_imbalance | test_recall | Paper3_Sowmiya2025 | 4.5000 | 9 | 2.0333 |
| data_imbalance | test_recall | Paper4_Naik2025 | 3.1667 | 9 | 2.0333 |
| data_imbalance | test_specificity | Our_Best_V4_ImbHPO_Stack | 4.7222 | 9 | 2.0333 |
| data_imbalance | test_specificity | Paper1_Sen2025 | 4.1667 | 9 | 2.0333 |
| data_imbalance | test_specificity | Paper2_Deepika2026 | 2.1667 | 9 | 2.0333 |
| data_imbalance | test_specificity | Paper3_Sowmiya2025 | 1.6111 | 9 | 2.0333 |
| data_imbalance | test_specificity | Paper4_Naik2025 | 2.3333 | 9 | 2.0333 |

### 2D. Uji Wilcoxon Signed-Rank + Holm-Bonferroni: `Our Best` vs Masing-Masing Paper

| stratum | is_primary_4paper | anchor | comparison | competitor | metric | n | mean_a | mean_b | mean_diff | p_wilcoxon | p_holm | sig_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_average_precision | 18 | 0.6752 | 0.6613 | 0.0139 | 0.1964 | 0.3928 | 0 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_average_precision | 18 | 0.6752 | 0.6295 | 0.0457 | 0.2288 | 0.3928 | 0 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_average_precision | 18 | 0.6752 | 0.5409 | 0.1343 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_average_precision | 18 | 0.6752 | 0.6647 | 0.0105 | 0.1084 | 0.3251 | 0 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_average_precision | 18 | 0.6752 | 0.6776 | -0.0025 | 0.9323 | nan | 0 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_average_precision | 18 | 0.6752 | 0.6260 | 0.0492 | 0.0077 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_average_precision | 18 | 0.6752 | 0.5785 | 0.0967 | 0.0000 | nan | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_balanced_accuracy | 18 | 0.7901 | 0.7495 | 0.0405 | 0.0065 | 0.0130 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_balanced_accuracy | 18 | 0.7901 | 0.7076 | 0.0824 | 0.0013 | 0.0038 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_balanced_accuracy | 18 | 0.7901 | 0.6879 | 0.1022 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_balanced_accuracy | 18 | 0.7901 | 0.7233 | 0.0667 | 0.0113 | 0.0130 | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_balanced_accuracy | 18 | 0.7901 | 0.7142 | 0.0759 | 0.0018 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_balanced_accuracy | 18 | 0.7901 | 0.7038 | 0.0863 | 0.0002 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_balanced_accuracy | 18 | 0.7901 | 0.6953 | 0.0948 | 0.0000 | nan | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_recall | 18 | 0.7910 | 0.6667 | 0.1243 | 0.0328 | 0.0328 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_recall | 18 | 0.7910 | 0.5218 | 0.2692 | 0.0028 | 0.0085 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_recall | 18 | 0.7910 | 0.4933 | 0.2977 | 0.0014 | 0.0056 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_recall | 18 | 0.7910 | 0.5535 | 0.2374 | 0.0096 | 0.0193 | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_recall | 18 | 0.7910 | 0.5355 | 0.2555 | 0.0039 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_recall | 18 | 0.7910 | 0.5319 | 0.2591 | 0.0032 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_recall | 18 | 0.7910 | 0.5436 | 0.2474 | 0.0039 | nan | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_specificity | 18 | 0.7891 | 0.8324 | -0.0433 | 0.2273 | 0.2273 | 0 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_specificity | 18 | 0.7891 | 0.8935 | -0.1044 | 0.0214 | 0.0856 | 0 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_specificity | 18 | 0.7891 | 0.8825 | -0.0934 | 0.0590 | 0.1181 | 0 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_specificity | 18 | 0.7891 | 0.8931 | -0.1040 | 0.0258 | 0.0856 | 0 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_specificity | 18 | 0.7891 | 0.8929 | -0.1037 | 0.0186 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_specificity | 18 | 0.7891 | 0.8757 | -0.0866 | 0.1556 | nan | 0 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_specificity | 18 | 0.7891 | 0.8470 | -0.0579 | 0.2461 | nan | 0 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_f1 | 18 | 0.6564 | 0.6374 | 0.0190 | 0.1024 | 0.1024 | 0 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_f1 | 18 | 0.6564 | 0.5326 | 0.1237 | 0.0003 | 0.0010 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_f1 | 18 | 0.6564 | 0.5000 | 0.1564 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_f1 | 18 | 0.6564 | 0.5592 | 0.0972 | 0.0151 | 0.0302 | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_f1 | 18 | 0.6564 | 0.5497 | 0.1067 | 0.0018 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_f1 | 18 | 0.6564 | 0.5306 | 0.1258 | 0.0002 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_f1 | 18 | 0.6564 | 0.5424 | 0.1139 | 0.0000 | nan | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_mcc | 18 | 0.5303 | 0.4965 | 0.0338 | 0.0684 | 0.1368 | 0 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_mcc | 18 | 0.5303 | 0.4270 | 0.1033 | 0.0023 | 0.0070 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_mcc | 18 | 0.5303 | 0.3837 | 0.1466 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_mcc | 18 | 0.5303 | 0.4693 | 0.0610 | 0.0703 | 0.1368 | 0 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_mcc | 18 | 0.5303 | 0.4521 | 0.0782 | 0.0038 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_mcc | 18 | 0.5303 | 0.4228 | 0.1075 | 0.0002 | nan | 1 |
| all_6_datasets | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_mcc | 18 | 0.5303 | 0.4049 | 0.1255 | 0.0000 | nan | 1 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_average_precision | 9 | 0.8520 | 0.8399 | 0.0121 | 0.7344 | 1.0000 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_average_precision | 9 | 0.8520 | 0.8519 | 0.0001 | 0.9102 | 1.0000 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_average_precision | 9 | 0.8520 | 0.7616 | 0.0904 | 0.0039 | 0.0156 | 1 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_average_precision | 9 | 0.8520 | 0.8479 | 0.0041 | 0.2031 | 0.6094 | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_average_precision | 9 | 0.8520 | 0.8553 | -0.0033 | 0.7344 | nan | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_average_precision | 9 | 0.8520 | 0.8271 | 0.0249 | 0.1641 | nan | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_average_precision | 9 | 0.8520 | 0.7713 | 0.0807 | 0.0039 | nan | 1 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_balanced_accuracy | 9 | 0.8300 | 0.8109 | 0.0191 | 0.2383 | 0.3438 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_balanced_accuracy | 9 | 0.8300 | 0.8093 | 0.0207 | 0.1719 | 0.3438 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_balanced_accuracy | 9 | 0.8300 | 0.7949 | 0.0351 | 0.0078 | 0.0312 | 1 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_balanced_accuracy | 9 | 0.8300 | 0.8159 | 0.0141 | 0.1094 | 0.3281 | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_balanced_accuracy | 9 | 0.8300 | 0.8220 | 0.0080 | 0.3125 | nan | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_balanced_accuracy | 9 | 0.8300 | 0.7997 | 0.0303 | 0.0039 | nan | 1 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_balanced_accuracy | 9 | 0.8300 | 0.7824 | 0.0476 | 0.0039 | nan | 1 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_recall | 9 | 0.8174 | 0.8254 | -0.0080 | 0.7500 | 1.0000 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_recall | 9 | 0.8174 | 0.7982 | 0.0192 | 0.5547 | 1.0000 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_recall | 9 | 0.8174 | 0.7852 | 0.0322 | 0.2500 | 1.0000 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_recall | 9 | 0.8174 | 0.8085 | 0.0089 | 0.2500 | 1.0000 | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_recall | 9 | 0.8174 | 0.8164 | 0.0010 | 0.8750 | nan | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_recall | 9 | 0.8174 | 0.7871 | 0.0303 | 0.1094 | nan | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_recall | 9 | 0.8174 | 0.7893 | 0.0281 | 0.1250 | nan | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_specificity | 9 | 0.8426 | 0.7963 | 0.0463 | 0.1484 | 0.5000 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_specificity | 9 | 0.8426 | 0.8203 | 0.0223 | 0.3906 | 0.5000 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_specificity | 9 | 0.8426 | 0.8047 | 0.0379 | 0.1250 | 0.5000 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_specificity | 9 | 0.8426 | 0.8233 | 0.0193 | 0.2188 | 0.5000 | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_specificity | 9 | 0.8426 | 0.8277 | 0.0149 | 0.6875 | nan | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_specificity | 9 | 0.8426 | 0.8123 | 0.0303 | 0.0312 | nan | 1 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_specificity | 9 | 0.8426 | 0.7756 | 0.0670 | 0.0156 | nan | 1 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_f1 | 9 | 0.8207 | 0.8001 | 0.0206 | 0.1289 | 0.2930 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_f1 | 9 | 0.8207 | 0.7966 | 0.0241 | 0.0977 | 0.2930 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_f1 | 9 | 0.8207 | 0.7786 | 0.0421 | 0.0078 | 0.0312 | 1 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_f1 | 9 | 0.8207 | 0.8052 | 0.0155 | 0.1562 | 0.2930 | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_f1 | 9 | 0.8207 | 0.8123 | 0.0084 | 0.3125 | nan | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_f1 | 9 | 0.8207 | 0.7869 | 0.0338 | 0.0039 | nan | 1 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_f1 | 9 | 0.8207 | 0.7731 | 0.0476 | 0.0039 | nan | 1 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_mcc | 9 | 0.6612 | 0.6202 | 0.0411 | 0.2031 | 0.4062 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_mcc | 9 | 0.6612 | 0.6217 | 0.0395 | 0.2031 | 0.4062 | 0 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_mcc | 9 | 0.6612 | 0.5970 | 0.0642 | 0.0078 | 0.0312 | 1 |
| data_balance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_mcc | 9 | 0.6612 | 0.6323 | 0.0289 | 0.1094 | 0.3281 | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_mcc | 9 | 0.6612 | 0.6459 | 0.0154 | 0.3125 | nan | 0 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_mcc | 9 | 0.6612 | 0.6015 | 0.0597 | 0.0039 | nan | 1 |
| data_balance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_mcc | 9 | 0.6612 | 0.5664 | 0.0948 | 0.0039 | nan | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_average_precision | 9 | 0.4983 | 0.4826 | 0.0158 | 0.2500 | 0.5000 | 0 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_average_precision | 9 | 0.4983 | 0.4071 | 0.0913 | 0.0977 | 0.2930 | 0 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_average_precision | 9 | 0.4983 | 0.3202 | 0.1782 | 0.0039 | 0.0156 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_average_precision | 9 | 0.4983 | 0.4815 | 0.0169 | 0.3008 | 0.5000 | 0 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_average_precision | 9 | 0.4983 | 0.5000 | -0.0016 | 1.0000 | nan | 0 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_average_precision | 9 | 0.4983 | 0.4248 | 0.0735 | 0.0547 | nan | 0 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_average_precision | 9 | 0.4983 | 0.3857 | 0.1127 | 0.0195 | nan | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_balanced_accuracy | 9 | 0.7501 | 0.6882 | 0.0619 | 0.0156 | 0.0312 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_balanced_accuracy | 9 | 0.7501 | 0.6060 | 0.1441 | 0.0039 | 0.0156 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_balanced_accuracy | 9 | 0.7501 | 0.5809 | 0.1692 | 0.0039 | 0.0156 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_balanced_accuracy | 9 | 0.7501 | 0.6308 | 0.1193 | 0.0273 | 0.0312 | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_balanced_accuracy | 9 | 0.7501 | 0.6063 | 0.1438 | 0.0039 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_balanced_accuracy | 9 | 0.7501 | 0.6079 | 0.1422 | 0.0078 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_balanced_accuracy | 9 | 0.7501 | 0.6081 | 0.1420 | 0.0039 | nan | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_recall | 9 | 0.7646 | 0.5079 | 0.2567 | 0.0312 | 0.0312 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_recall | 9 | 0.7646 | 0.2454 | 0.5192 | 0.0039 | 0.0156 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_recall | 9 | 0.7646 | 0.2014 | 0.5632 | 0.0039 | 0.0156 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_recall | 9 | 0.7646 | 0.2986 | 0.4660 | 0.0156 | 0.0312 | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_recall | 9 | 0.7646 | 0.2546 | 0.5100 | 0.0039 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_recall | 9 | 0.7646 | 0.2766 | 0.4880 | 0.0078 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_recall | 9 | 0.7646 | 0.2979 | 0.4667 | 0.0078 | nan | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_specificity | 9 | 0.7356 | 0.8685 | -0.1329 | 0.0234 | 0.0234 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_specificity | 9 | 0.7356 | 0.9666 | -0.2310 | 0.0078 | 0.0234 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_specificity | 9 | 0.7356 | 0.9603 | -0.2247 | 0.0039 | 0.0156 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_specificity | 9 | 0.7356 | 0.9630 | -0.2274 | 0.0078 | 0.0234 | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_specificity | 9 | 0.7356 | 0.9581 | -0.2224 | 0.0078 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_specificity | 9 | 0.7356 | 0.9391 | -0.2035 | 0.0117 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_specificity | 9 | 0.7356 | 0.9183 | -0.1827 | 0.0195 | nan | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_f1 | 9 | 0.4921 | 0.4746 | 0.0174 | 0.3828 | 0.3828 | 0 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_f1 | 9 | 0.4921 | 0.2687 | 0.2234 | 0.0039 | 0.0156 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_f1 | 9 | 0.4921 | 0.2214 | 0.2707 | 0.0039 | 0.0156 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_f1 | 9 | 0.4921 | 0.3132 | 0.1789 | 0.0391 | 0.0781 | 0 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_f1 | 9 | 0.4921 | 0.2871 | 0.2049 | 0.0039 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_f1 | 9 | 0.4921 | 0.2743 | 0.2178 | 0.0078 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_f1 | 9 | 0.4921 | 0.3118 | 0.1803 | 0.0039 | nan | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper1_Sen2025 | Paper1_Sen2025 | test_mcc | 9 | 0.3994 | 0.3728 | 0.0265 | 0.2500 | 0.5000 | 0 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026 | Paper2_Deepika2026 | test_mcc | 9 | 0.3994 | 0.2323 | 0.1671 | 0.0078 | 0.0234 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper3_Sowmiya2025 | Paper3_Sowmiya2025 | test_mcc | 9 | 0.3994 | 0.1704 | 0.2290 | 0.0039 | 0.0156 | 1 |
| data_imbalance | 1 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025 | Paper4_Naik2025 | test_mcc | 9 | 0.3994 | 0.3063 | 0.0931 | 0.3008 | 0.5000 | 0 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper4_Naik2025_XGB | Paper4_Naik2025_XGB | test_mcc | 9 | 0.3994 | 0.2584 | 0.1410 | 0.0078 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_RF | Paper2_Deepika2026_RF | test_mcc | 9 | 0.3994 | 0.2440 | 0.1554 | 0.0117 | nan | 1 |
| data_imbalance | 0 | Our_Best_V4_ImbHPO_Stack | Our_Best_V4_ImbHPO_Stack_vs_Paper2_Deepika2026_KNN | Paper2_Deepika2026_KNN | test_mcc | 9 | 0.3994 | 0.2433 | 0.1561 | 0.0039 | nan | 1 |

## 3. Perbandingan Confusion Matrix (`Our Best` vs 4 Paper Pada 6 Dataset & Agregat)

- Konvensi: `TP` = sakit terdeteksi benar, `FN` = sakit gagal terdeteksi (**risiko klinis utama**), `FP` = sehat terprediksi sakit, `TN` = sehat terdeteksi benar.
- Kolom `*_s42` adalah bilangan bulat eksak pada `seed=42`; kolom `*_3s` adalah rata-rata 3 seed (`42, 52, 62`).

### 3A. Confusion Matrix Agregat (`Data Balance` vs `Data Imbalance` vs `All 6 Datasets`)

| dataset | regime | model | n_pos | n_neg | tp_s42 | fn_s42 | fp_s42 | tn_s42 | rec_pos_s42 | rec_neg_s42 | ba_s42 | ap_s42 | tp_3s | fn_3s | fp_3s | tn_3s | rec_pos_3s | rec_neg_3s | ba_3s | ap_3s | fn_rate_3s | fp_rate_3s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SUM_Data_Balance | Data_Balance | Our_Best_V4_ImbHPO_Stack | 362 | 361 | 263 | 99 | 77 | 284 | 0.7265 | 0.7867 | 0.7566 | 0.8610 | 264.6667 | 97.3333 | 80.3333 | 280.6667 | 0.7311 | 0.7775 | 0.7543 | 0.8520 | 0.2689 | 0.2225 |
| SUM_Data_Balance | Data_Balance | Paper1_Sen2025 | 362 | 361 | 262 | 100 | 77 | 284 | 0.7238 | 0.7867 | 0.7552 | 0.8378 | 262.0000 | 100.0000 | 78.6667 | 282.3333 | 0.7238 | 0.7821 | 0.7529 | 0.8399 | 0.2762 | 0.2179 |
| SUM_Data_Balance | Data_Balance | Paper2_Deepika2026 | 362 | 361 | 262 | 100 | 79 | 282 | 0.7238 | 0.7812 | 0.7525 | 0.8548 | 263.0000 | 99.0000 | 81.3333 | 279.6667 | 0.7265 | 0.7747 | 0.7506 | 0.8519 | 0.2735 | 0.2253 |
| SUM_Data_Balance | Data_Balance | Paper3_Sowmiya2025 | 362 | 361 | 244 | 118 | 77 | 284 | 0.6740 | 0.7867 | 0.7304 | 0.8160 | 247.3333 | 114.6667 | 80.6667 | 280.3333 | 0.6832 | 0.7765 | 0.7299 | 0.7616 | 0.3168 | 0.2235 |
| SUM_Data_Balance | Data_Balance | Paper4_Naik2025 | 362 | 361 | 265 | 97 | 81 | 280 | 0.7320 | 0.7756 | 0.7538 | 0.8498 | 261.6667 | 100.3333 | 82.0000 | 279.0000 | 0.7228 | 0.7729 | 0.7478 | 0.8479 | 0.2772 | 0.2271 |
| SUM_Data_Balance | Data_Balance | Paper4_Naik2025_XGB | 362 | 361 | 262 | 100 | 86 | 275 | 0.7238 | 0.7618 | 0.7428 | 0.8514 | 263.6667 | 98.3333 | 79.0000 | 282.0000 | 0.7284 | 0.7812 | 0.7548 | 0.8553 | 0.2716 | 0.2188 |
| SUM_Data_Imbalance | Data_Imbalance | Our_Best_V4_ImbHPO_Stack | 172 | 1258 | 133 | 39 | 409 | 849 | 0.7733 | 0.6749 | 0.7241 | 0.5123 | 120.3333 | 51.6667 | 365.3333 | 892.6667 | 0.6996 | 0.7096 | 0.7046 | 0.4983 | 0.3004 | 0.2904 |
| SUM_Data_Imbalance | Data_Imbalance | Paper1_Sen2025 | 172 | 1258 | 65 | 107 | 97 | 1161 | 0.3779 | 0.9229 | 0.6504 | 0.4942 | 62.0000 | 110.0000 | 99.6667 | 1158.3333 | 0.3605 | 0.9208 | 0.6406 | 0.4826 | 0.6395 | 0.0792 |
| SUM_Data_Imbalance | Data_Imbalance | Paper2_Deepika2026 | 172 | 1258 | 13 | 159 | 7 | 1251 | 0.0756 | 0.9944 | 0.5350 | 0.3894 | 14.0000 | 158.0000 | 5.3333 | 1252.6667 | 0.0814 | 0.9958 | 0.5386 | 0.4071 | 0.9186 | 0.0042 |
| SUM_Data_Imbalance | Data_Imbalance | Paper3_Sowmiya2025 | 172 | 1258 | 8 | 164 | 3 | 1255 | 0.0465 | 0.9976 | 0.5221 | 0.3024 | 9.6667 | 162.3333 | 3.3333 | 1254.6667 | 0.0562 | 0.9974 | 0.5268 | 0.3202 | 0.9438 | 0.0026 |
| SUM_Data_Imbalance | Data_Imbalance | Paper4_Naik2025 | 172 | 1258 | 19 | 153 | 8 | 1250 | 0.1105 | 0.9936 | 0.5521 | 0.4760 | 19.3333 | 152.6667 | 5.3333 | 1252.6667 | 0.1124 | 0.9958 | 0.5541 | 0.4815 | 0.8876 | 0.0042 |
| SUM_Data_Imbalance | Data_Imbalance | Paper4_Naik2025_XGB | 172 | 1258 | 19 | 153 | 7 | 1251 | 0.1105 | 0.9944 | 0.5525 | 0.5065 | 18.3333 | 153.6667 | 7.0000 | 1251.0000 | 0.1066 | 0.9944 | 0.5505 | 0.5000 | 0.8934 | 0.0056 |
| SUM_All_6_Datasets | All_6_Datasets | Our_Best_V4_ImbHPO_Stack | 534 | 1619 | 396 | 138 | 486 | 1133 | 0.7416 | 0.6998 | 0.7207 | 0.6866 | 385.0000 | 149.0000 | 445.6667 | 1173.3333 | 0.7210 | 0.7247 | 0.7229 | 0.6752 | 0.2790 | 0.2753 |
| SUM_All_6_Datasets | All_6_Datasets | Paper1_Sen2025 | 534 | 1619 | 327 | 207 | 174 | 1445 | 0.6124 | 0.8925 | 0.7524 | 0.6660 | 324.0000 | 210.0000 | 178.3333 | 1440.6667 | 0.6067 | 0.8898 | 0.7483 | 0.6613 | 0.3933 | 0.1102 |
| SUM_All_6_Datasets | All_6_Datasets | Paper2_Deepika2026 | 534 | 1619 | 275 | 259 | 86 | 1533 | 0.5150 | 0.9469 | 0.7309 | 0.6221 | 277.0000 | 257.0000 | 86.6667 | 1532.3333 | 0.5187 | 0.9465 | 0.7326 | 0.6295 | 0.4813 | 0.0535 |
| SUM_All_6_Datasets | All_6_Datasets | Paper3_Sowmiya2025 | 534 | 1619 | 252 | 282 | 80 | 1539 | 0.4719 | 0.9506 | 0.7112 | 0.5592 | 257.0000 | 277.0000 | 84.0000 | 1535.0000 | 0.4813 | 0.9481 | 0.7147 | 0.5409 | 0.5187 | 0.0519 |
| SUM_All_6_Datasets | All_6_Datasets | Paper4_Naik2025 | 534 | 1619 | 284 | 250 | 89 | 1530 | 0.5318 | 0.9450 | 0.7384 | 0.6629 | 281.0000 | 253.0000 | 87.3333 | 1531.6667 | 0.5262 | 0.9461 | 0.7361 | 0.6647 | 0.4738 | 0.0539 |
| SUM_All_6_Datasets | All_6_Datasets | Paper4_Naik2025_XGB | 534 | 1619 | 281 | 253 | 93 | 1526 | 0.5262 | 0.9426 | 0.7344 | 0.6789 | 282.0000 | 252.0000 | 86.0000 | 1533.0000 | 0.5281 | 0.9469 | 0.7375 | 0.6776 | 0.4719 | 0.0531 |

### 3B. Confusion Matrix Eksak Per Dataset (6 Dataset)

| dataset | regime | model | n_pos | n_neg | tp_s42 | fn_s42 | fp_s42 | tn_s42 | rec_pos_s42 | rec_neg_s42 | ba_s42 | ap_s42 | tp_3s | fn_3s | fp_3s | tn_3s | rec_pos_3s | rec_neg_3s | ba_3s | ap_3s | fn_rate_3s | fp_rate_3s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cleveland | Balance | Our_Best_V4_ImbHPO_Stack | 21 | 25 | 19 | 2 | 3 | 22 | 0.9048 | 0.8800 | 0.8924 | 0.9471 | 19.0000 | 2.0000 | 3.6667 | 21.3333 | 0.9048 | 0.8533 | 0.8790 | 0.9438 | 0.0952 | 0.1467 |
| cleveland | Balance | Paper1_Sen2025 | 21 | 25 | 20 | 1 | 5 | 20 | 0.9524 | 0.8000 | 0.8762 | 0.9445 | 19.3333 | 1.6667 | 4.6667 | 20.3333 | 0.9206 | 0.8133 | 0.8670 | 0.9512 | 0.0794 | 0.1867 |
| cleveland | Balance | Paper2_Deepika2026 | 21 | 25 | 20 | 1 | 6 | 19 | 0.9524 | 0.7600 | 0.8562 | 0.9516 | 19.0000 | 2.0000 | 4.6667 | 20.3333 | 0.9048 | 0.8133 | 0.8590 | 0.9398 | 0.0952 | 0.1867 |
| cleveland | Balance | Paper3_Sowmiya2025 | 21 | 25 | 20 | 1 | 4 | 21 | 0.9524 | 0.8400 | 0.8962 | 0.9301 | 20.0000 | 1.0000 | 6.0000 | 19.0000 | 0.9524 | 0.7600 | 0.8562 | 0.7985 | 0.0476 | 0.2400 |
| cleveland | Balance | Paper4_Naik2025 | 21 | 25 | 19 | 2 | 2 | 23 | 0.9048 | 0.9200 | 0.9124 | 0.9512 | 19.0000 | 2.0000 | 4.0000 | 21.0000 | 0.9048 | 0.8400 | 0.8724 | 0.9389 | 0.0952 | 0.1600 |
| cleveland | Balance | Paper4_Naik2025_XGB | 21 | 25 | 19 | 2 | 6 | 19 | 0.9048 | 0.7600 | 0.8324 | 0.9391 | 19.0000 | 2.0000 | 5.0000 | 20.0000 | 0.9048 | 0.8000 | 0.8524 | 0.9410 | 0.0952 | 0.2000 |
| statlog | Balance | Our_Best_V4_ImbHPO_Stack | 18 | 23 | 15 | 3 | 2 | 21 | 0.8333 | 0.9130 | 0.8732 | 0.8577 | 15.0000 | 3.0000 | 2.0000 | 21.0000 | 0.8333 | 0.9130 | 0.8732 | 0.8361 | 0.1667 | 0.0870 |
| statlog | Balance | Paper1_Sen2025 | 18 | 23 | 15 | 3 | 4 | 19 | 0.8333 | 0.8261 | 0.8297 | 0.7881 | 15.3333 | 2.6667 | 4.6667 | 18.3333 | 0.8519 | 0.7971 | 0.8245 | 0.7850 | 0.1481 | 0.2029 |
| statlog | Balance | Paper2_Deepika2026 | 18 | 23 | 14 | 4 | 2 | 21 | 0.7778 | 0.9130 | 0.8454 | 0.8288 | 14.0000 | 4.0000 | 2.6667 | 20.3333 | 0.7778 | 0.8841 | 0.8309 | 0.8259 | 0.2222 | 0.1159 |
| statlog | Balance | Paper3_Sowmiya2025 | 18 | 23 | 14 | 4 | 2 | 21 | 0.7778 | 0.9130 | 0.8454 | 0.8519 | 13.3333 | 4.6667 | 2.6667 | 20.3333 | 0.7407 | 0.8841 | 0.8124 | 0.7975 | 0.2593 | 0.1159 |
| statlog | Balance | Paper4_Naik2025 | 18 | 23 | 14 | 4 | 3 | 20 | 0.7778 | 0.8696 | 0.8237 | 0.8383 | 14.6667 | 3.3333 | 3.0000 | 20.0000 | 0.8148 | 0.8696 | 0.8422 | 0.8443 | 0.1852 | 0.1304 |
| statlog | Balance | Paper4_Naik2025_XGB | 18 | 23 | 15 | 3 | 2 | 21 | 0.8333 | 0.9130 | 0.8732 | 0.8377 | 15.0000 | 3.0000 | 2.0000 | 21.0000 | 0.8333 | 0.9130 | 0.8732 | 0.8452 | 0.1667 | 0.0870 |
| cardio | Balance | Our_Best_V4_ImbHPO_Stack | 323 | 313 | 229 | 94 | 72 | 241 | 0.7090 | 0.7700 | 0.7395 | 0.7781 | 230.6667 | 92.3333 | 74.6667 | 238.3333 | 0.7141 | 0.7614 | 0.7378 | 0.7761 | 0.2859 | 0.2386 |
| cardio | Balance | Paper1_Sen2025 | 323 | 313 | 227 | 96 | 68 | 245 | 0.7028 | 0.7827 | 0.7428 | 0.7807 | 227.3333 | 95.6667 | 69.3333 | 243.6667 | 0.7038 | 0.7785 | 0.7412 | 0.7836 | 0.2962 | 0.2215 |
| cardio | Balance | Paper2_Deepika2026 | 323 | 313 | 228 | 95 | 71 | 242 | 0.7059 | 0.7732 | 0.7395 | 0.7840 | 230.0000 | 93.0000 | 74.0000 | 239.0000 | 0.7121 | 0.7636 | 0.7378 | 0.7900 | 0.2879 | 0.2364 |
| cardio | Balance | Paper3_Sowmiya2025 | 323 | 313 | 210 | 113 | 71 | 242 | 0.6502 | 0.7732 | 0.7117 | 0.6662 | 214.0000 | 109.0000 | 72.0000 | 241.0000 | 0.6625 | 0.7700 | 0.7163 | 0.6888 | 0.3375 | 0.2300 |
| cardio | Balance | Paper4_Naik2025 | 323 | 313 | 232 | 91 | 76 | 237 | 0.7183 | 0.7572 | 0.7377 | 0.7600 | 228.0000 | 95.0000 | 75.0000 | 238.0000 | 0.7059 | 0.7604 | 0.7331 | 0.7606 | 0.2941 | 0.2396 |
| cardio | Balance | Paper4_Naik2025_XGB | 323 | 313 | 228 | 95 | 78 | 235 | 0.7059 | 0.7508 | 0.7283 | 0.7774 | 229.6667 | 93.3333 | 72.0000 | 241.0000 | 0.7110 | 0.7700 | 0.7405 | 0.7797 | 0.2890 | 0.2300 |
| hungarian | Imbalance | Our_Best_V4_ImbHPO_Stack | 16 | 28 | 16 | 0 | 8 | 20 | 1.0000 | 0.7143 | 0.8571 | 0.8419 | 14.3333 | 1.6667 | 5.6667 | 22.3333 | 0.8958 | 0.7976 | 0.8467 | 0.8131 | 0.1042 | 0.2024 |
| hungarian | Imbalance | Paper1_Sen2025 | 16 | 28 | 16 | 0 | 7 | 21 | 1.0000 | 0.7500 | 0.8750 | 0.8664 | 14.3333 | 1.6667 | 6.6667 | 21.3333 | 0.8958 | 0.7619 | 0.8289 | 0.8362 | 0.1042 | 0.2381 |
| hungarian | Imbalance | Paper2_Deepika2026 | 16 | 28 | 12 | 4 | 3 | 25 | 0.7500 | 0.8929 | 0.8214 | 0.8618 | 11.3333 | 4.6667 | 2.6667 | 25.3333 | 0.7083 | 0.9048 | 0.8065 | 0.8933 | 0.2917 | 0.0952 |
| hungarian | Imbalance | Paper3_Sowmiya2025 | 16 | 28 | 8 | 8 | 3 | 25 | 0.5000 | 0.8929 | 0.6964 | 0.6849 | 9.6667 | 6.3333 | 3.3333 | 24.6667 | 0.6042 | 0.8810 | 0.7426 | 0.7126 | 0.3958 | 0.1190 |
| hungarian | Imbalance | Paper4_Naik2025 | 16 | 28 | 12 | 4 | 3 | 25 | 0.7500 | 0.8929 | 0.8214 | 0.8253 | 13.3333 | 2.6667 | 3.0000 | 25.0000 | 0.8333 | 0.8929 | 0.8631 | 0.8359 | 0.1667 | 0.1071 |
| hungarian | Imbalance | Paper4_Naik2025_XGB | 16 | 28 | 10 | 6 | 3 | 25 | 0.6250 | 0.8929 | 0.7589 | 0.8660 | 11.0000 | 5.0000 | 3.3333 | 24.6667 | 0.6875 | 0.8810 | 0.7842 | 0.8536 | 0.3125 | 0.1190 |
| framingham | Imbalance | Our_Best_V4_ImbHPO_Stack | 96 | 540 | 67 | 29 | 189 | 351 | 0.6979 | 0.6500 | 0.6740 | 0.3390 | 59.0000 | 37.0000 | 172.6667 | 367.3333 | 0.6146 | 0.6802 | 0.6474 | 0.3468 | 0.3854 | 0.3198 |
| framingham | Imbalance | Paper1_Sen2025 | 96 | 540 | 27 | 69 | 50 | 490 | 0.2812 | 0.9074 | 0.5943 | 0.2948 | 26.6667 | 69.3333 | 53.6667 | 486.3333 | 0.2778 | 0.9006 | 0.5892 | 0.2915 | 0.7222 | 0.0994 |
| framingham | Imbalance | Paper2_Deepika2026 | 96 | 540 | 1 | 95 | 4 | 536 | 0.0104 | 0.9926 | 0.5015 | 0.1812 | 2.6667 | 93.3333 | 2.6667 | 537.3333 | 0.0278 | 0.9951 | 0.5114 | 0.2221 | 0.9722 | 0.0049 |
| framingham | Imbalance | Paper3_Sowmiya2025 | 96 | 540 | 0 | 96 | 0 | 540 | 0.0000 | 1.0000 | 0.5000 | 0.1449 | 0.0000 | 96.0000 | 0.0000 | 540.0000 | 0.0000 | 1.0000 | 0.5000 | 0.1565 | 1.0000 | 0.0000 |
| framingham | Imbalance | Paper4_Naik2025 | 96 | 540 | 7 | 89 | 3 | 537 | 0.0729 | 0.9944 | 0.5337 | 0.3206 | 6.0000 | 90.0000 | 1.3333 | 538.6667 | 0.0625 | 0.9975 | 0.5300 | 0.3321 | 0.9375 | 0.0025 |
| framingham | Imbalance | Paper4_Naik2025_XGB | 96 | 540 | 9 | 87 | 4 | 536 | 0.0938 | 0.9926 | 0.5432 | 0.3186 | 7.3333 | 88.6667 | 3.6667 | 536.3333 | 0.0764 | 0.9932 | 0.5348 | 0.3249 | 0.9236 | 0.0068 |
| brfss | Imbalance | Our_Best_V4_ImbHPO_Stack | 60 | 690 | 50 | 10 | 212 | 478 | 0.8333 | 0.6928 | 0.7630 | 0.3560 | 47.0000 | 13.0000 | 187.0000 | 503.0000 | 0.7833 | 0.7290 | 0.7562 | 0.3351 | 0.2167 | 0.2710 |
| brfss | Imbalance | Paper1_Sen2025 | 60 | 690 | 22 | 38 | 40 | 650 | 0.3667 | 0.9420 | 0.6543 | 0.3213 | 21.0000 | 39.0000 | 39.3333 | 650.6667 | 0.3500 | 0.9430 | 0.6465 | 0.3200 | 0.6500 | 0.0570 |
| brfss | Imbalance | Paper2_Deepika2026 | 60 | 690 | 0 | 60 | 0 | 690 | 0.0000 | 1.0000 | 0.5000 | 0.1252 | 0.0000 | 60.0000 | 0.0000 | 690.0000 | 0.0000 | 1.0000 | 0.5000 | 0.1058 | 1.0000 | 0.0000 |
| brfss | Imbalance | Paper3_Sowmiya2025 | 60 | 690 | 0 | 60 | 0 | 690 | 0.0000 | 1.0000 | 0.5000 | 0.0774 | 0.0000 | 60.0000 | 0.0000 | 690.0000 | 0.0000 | 1.0000 | 0.5000 | 0.0914 | 1.0000 | 0.0000 |
| brfss | Imbalance | Paper4_Naik2025 | 60 | 690 | 0 | 60 | 2 | 688 | 0.0000 | 0.9971 | 0.4986 | 0.2823 | 0.0000 | 60.0000 | 1.0000 | 689.0000 | 0.0000 | 0.9986 | 0.4993 | 0.2764 | 1.0000 | 0.0014 |
| brfss | Imbalance | Paper4_Naik2025_XGB | 60 | 690 | 0 | 60 | 0 | 690 | 0.0000 | 1.0000 | 0.5000 | 0.3347 | 0.0000 | 60.0000 | 0.0000 | 690.0000 | 0.0000 | 1.0000 | 0.5000 | 0.3215 | 1.0000 | 0.0000 |

## 4. Perbandingan Sekunder Matched 1-to-1 Agregat (Seluruh Tahap V2.1, V3, & V4)

### 4A. KESELURUHAN — All 6 Datasets (42 Blok Pasangan)

| Metode | N_Blok | AP | BA | Recall_Pos | Recall_Neg(Spec) | F1 | MCC | Avg_Fitur |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prior_4Papers | 42 | 0.6255 | 0.7117 | 0.5495 | 0.8739 | 0.5503 | 0.4366 | 9.8889 |
| V2.1_Joint2_FS_HPO | 42 | 0.6596 | 0.7711 | 0.7672 | 0.7751 | 0.6385 | 0.4962 | 8.4524 |
| V3_Imb_only | 42 | 0.6475 | 0.7726 | 0.7814 | 0.7638 | 0.6391 | 0.4986 | 13.8333 |
| V3_Imb_FS | 42 | 0.6268 | 0.7499 | 0.7337 | 0.7661 | 0.6200 | 0.4614 | 6.3333 |
| V3_Imb_HPO | 42 | 0.6638 | 0.7775 | 0.7843 | 0.7707 | 0.6425 | 0.5064 | 13.8333 |
| V3_Joint3 | 42 | 0.6481 | 0.7626 | 0.7591 | 0.7662 | 0.6286 | 0.4815 | 6.9524 |
| V4_Imb_only | 42 | 0.6484 | 0.7814 | 0.7755 | 0.7874 | 0.6480 | 0.5149 | 13.8333 |
| V4_Imb_FS | 42 | 0.6454 | 0.7539 | 0.7449 | 0.7629 | 0.6226 | 0.4638 | 8.2381 |
| V4_Imb_HPO | 42 | 0.6700 | 0.7846 | 0.7847 | 0.7844 | 0.6479 | 0.5189 | 13.8333 |
| V4_Joint3 | 42 | 0.6627 | 0.7771 | 0.7844 | 0.7699 | 0.6440 | 0.5056 | 8.9762 |

### 4B. DATA BALANCE — Cleveland, Statlog, Cardio (21 Blok Pasangan)

| Metode | N_Blok | AP | BA | Recall_Pos | Recall_Neg(Spec) | F1 | MCC | Avg_Fitur |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prior_4Papers | 21 | 0.8221 | 0.8050 | 0.8014 | 0.8086 | 0.7932 | 0.6121 | 9.1587 |
| V2.1_Joint2_FS_HPO | 21 | 0.8402 | 0.8108 | 0.8193 | 0.8024 | 0.8002 | 0.6214 | 7.9524 |
| V3_Imb_only | 21 | 0.8297 | 0.8122 | 0.8068 | 0.8176 | 0.8007 | 0.6249 | 12.3333 |
| V3_Imb_FS | 21 | 0.7955 | 0.7818 | 0.8064 | 0.7573 | 0.7739 | 0.5643 | 5.5714 |
| V3_Imb_HPO | 21 | 0.8464 | 0.8199 | 0.8175 | 0.8222 | 0.8091 | 0.6388 | 12.3333 |
| V3_Joint3 | 21 | 0.8203 | 0.8057 | 0.8184 | 0.7930 | 0.7950 | 0.6119 | 5.6190 |
| V4_Imb_only | 21 | 0.8238 | 0.8177 | 0.8109 | 0.8246 | 0.8069 | 0.6353 | 12.3333 |
| V4_Imb_FS | 21 | 0.8104 | 0.7895 | 0.8079 | 0.7710 | 0.7819 | 0.5781 | 7.7143 |
| V4_Imb_HPO | 21 | 0.8491 | 0.8288 | 0.8148 | 0.8427 | 0.8184 | 0.6582 | 12.3333 |
| V4_Joint3 | 21 | 0.8332 | 0.8146 | 0.8319 | 0.7972 | 0.8059 | 0.6280 | 8.4286 |

### 4C. DATA IMBALANCE — BRFSS, Framingham, Hungarian (21 Blok Pasangan)

| Metode | N_Blok | AP | BA | Recall_Pos | Recall_Neg(Spec) | F1 | MCC | Avg_Fitur |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Prior_4Papers | 21 | 0.4288 | 0.6183 | 0.2975 | 0.9391 | 0.3073 | 0.2611 | 10.6190 |
| V2.1_Joint2_FS_HPO | 21 | 0.4791 | 0.7314 | 0.7151 | 0.7478 | 0.4768 | 0.3710 | 8.9524 |
| V3_Imb_only | 21 | 0.4652 | 0.7330 | 0.7561 | 0.7100 | 0.4774 | 0.3724 | 15.3333 |
| V3_Imb_FS | 21 | 0.4580 | 0.7180 | 0.6610 | 0.7749 | 0.4661 | 0.3586 | 7.0952 |
| V3_Imb_HPO | 21 | 0.4811 | 0.7351 | 0.7511 | 0.7192 | 0.4759 | 0.3740 | 15.3333 |
| V3_Joint3 | 21 | 0.4758 | 0.7195 | 0.6998 | 0.7393 | 0.4622 | 0.3512 | 8.2857 |
| V4_Imb_only | 21 | 0.4731 | 0.7451 | 0.7401 | 0.7502 | 0.4891 | 0.3945 | 15.3333 |
| V4_Imb_FS | 21 | 0.4804 | 0.7183 | 0.6818 | 0.7548 | 0.4633 | 0.3496 | 8.7619 |
| V4_Imb_HPO | 21 | 0.4909 | 0.7403 | 0.7546 | 0.7261 | 0.4774 | 0.3796 | 15.3333 |
| V4_Joint3 | 21 | 0.4921 | 0.7397 | 0.7368 | 0.7427 | 0.4820 | 0.3831 | 9.5238 |

## 5. Komparasi Head-to-Head Per Model Paper vs Tahapan V2.1, V3, V4

### All 6 DS

| Paper_Model | Clf | Fitness_Paper | Paper_AP | Paper_BA | Paper_RecP | Paper_RecN | V2.1_J2_AP | V2.1_J2_BA | V2.1_J2_RecP | V2.1_J2_RecN | V3_J3_AP | V3_J3_BA | V3_J3_RecP | V3_J3_RecN | V4_ImbHPO_AP | V4_ImbHPO_BA | V4_ImbHPO_RecP | V4_ImbHPO_RecN | V4_J3_AP | V4_J3_BA | V4_J3_RecP | V4_J3_RecN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper1_BEE_CatBoost | cat | LogLoss (Cross-Entropy) | 0.6613 | 0.7495 | 0.6667 | 0.8324 | 0.6761 | 0.7692 | 0.8077 | 0.7308 | 0.6679 | 0.7677 | 0.8030 | 0.7325 | 0.6774 | 0.7795 | 0.7960 | 0.7629 | 0.6651 | 0.7851 | 0.8321 | 0.7381 |
| Paper2_MA_SVM | svm | Accuracy (Pure) | 0.6295 | 0.7076 | 0.5218 | 0.8935 | 0.6744 | 0.7875 | 0.8115 | 0.7635 | 0.6603 | 0.7648 | 0.7736 | 0.7560 | 0.6684 | 0.7719 | 0.7733 | 0.7705 | 0.6633 | 0.7967 | 0.8237 | 0.7698 |
| Paper2_MA_RF | rf | Accuracy (Pure) | 0.6260 | 0.7038 | 0.5319 | 0.8757 | 0.6495 | 0.7620 | 0.7413 | 0.7826 | 0.6433 | 0.7658 | 0.7513 | 0.7803 | 0.6659 | 0.7914 | 0.7803 | 0.8025 | 0.6621 | 0.7658 | 0.7425 | 0.7891 |
| Paper2_MA_KNN | knn | Accuracy (Pure) | 0.5785 | 0.6953 | 0.5436 | 0.8470 | 0.6257 | 0.7588 | 0.7239 | 0.7937 | 0.6059 | 0.7455 | 0.7813 | 0.7097 | 0.6394 | 0.7629 | 0.7446 | 0.7813 | 0.6621 | 0.7713 | 0.7905 | 0.7520 |
| Paper3_IBSSA_Stack | stack | Accuracy + 0.01*Sparsity | 0.5409 | 0.6879 | 0.4933 | 0.8825 | 0.6834 | 0.7777 | 0.7930 | 0.7625 | 0.6755 | 0.7807 | 0.7560 | 0.8054 | 0.6866 | 0.7999 | 0.8297 | 0.7700 | 0.6704 | 0.7873 | 0.7795 | 0.7950 |
| Paper4_SGO_RF | rf | Accuracy (Pure) | 0.6647 | 0.7233 | 0.5535 | 0.8931 | 0.6495 | 0.7620 | 0.7413 | 0.7826 | 0.6433 | 0.7658 | 0.7513 | 0.7803 | 0.6659 | 0.7914 | 0.7803 | 0.8025 | 0.6621 | 0.7658 | 0.7425 | 0.7891 |
| Paper4_SGO_XGB | xgb | Accuracy (Pure) | 0.6776 | 0.7142 | 0.5355 | 0.8929 | 0.6587 | 0.7809 | 0.7515 | 0.8102 | 0.6405 | 0.7480 | 0.6971 | 0.7989 | 0.6864 | 0.7949 | 0.7887 | 0.8011 | 0.6535 | 0.7680 | 0.7797 | 0.7563 |

### Data Balance

| Paper_Model | Clf | Fitness_Paper | Paper_AP | Paper_BA | Paper_RecP | Paper_RecN | V2.1_J2_AP | V2.1_J2_BA | V2.1_J2_RecP | V2.1_J2_RecN | V3_J3_AP | V3_J3_BA | V3_J3_RecP | V3_J3_RecN | V4_ImbHPO_AP | V4_ImbHPO_BA | V4_ImbHPO_RecP | V4_ImbHPO_RecN | V4_J3_AP | V4_J3_BA | V4_J3_RecP | V4_J3_RecN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper1_BEE_CatBoost | cat | LogLoss (Cross-Entropy) | 0.8399 | 0.8109 | 0.8254 | 0.7963 | 0.8507 | 0.8053 | 0.8307 | 0.7800 | 0.8539 | 0.8052 | 0.8358 | 0.7746 | 0.8563 | 0.8158 | 0.8163 | 0.8154 | 0.8425 | 0.8231 | 0.8496 | 0.7966 |
| Paper2_MA_SVM | svm | Accuracy (Pure) | 0.8519 | 0.8093 | 0.7982 | 0.8203 | 0.8513 | 0.8281 | 0.8418 | 0.8143 | 0.8283 | 0.7898 | 0.8243 | 0.7553 | 0.8325 | 0.8132 | 0.8009 | 0.8255 | 0.8364 | 0.8383 | 0.8501 | 0.8266 |
| Paper2_MA_RF | rf | Accuracy (Pure) | 0.8271 | 0.7997 | 0.7871 | 0.8123 | 0.8339 | 0.7964 | 0.8285 | 0.7644 | 0.8213 | 0.8216 | 0.8311 | 0.8120 | 0.8501 | 0.8386 | 0.8085 | 0.8687 | 0.8345 | 0.8108 | 0.8239 | 0.7977 |
| Paper2_MA_KNN | knn | Accuracy (Pure) | 0.7713 | 0.7824 | 0.7893 | 0.7756 | 0.8185 | 0.8175 | 0.8054 | 0.8296 | 0.7697 | 0.7972 | 0.8460 | 0.7484 | 0.8350 | 0.8190 | 0.8260 | 0.8121 | 0.8541 | 0.8196 | 0.8672 | 0.7721 |
| Paper3_IBSSA_Stack | stack | Accuracy + 0.01*Sparsity | 0.7616 | 0.7949 | 0.7852 | 0.8047 | 0.8633 | 0.8071 | 0.8074 | 0.8068 | 0.8395 | 0.8120 | 0.8043 | 0.8197 | 0.8610 | 0.8350 | 0.8157 | 0.8543 | 0.8105 | 0.8061 | 0.8167 | 0.7954 |
| Paper4_SGO_RF | rf | Accuracy (Pure) | 0.8479 | 0.8159 | 0.8085 | 0.8233 | 0.8339 | 0.7964 | 0.8285 | 0.7644 | 0.8213 | 0.8216 | 0.8311 | 0.8120 | 0.8501 | 0.8386 | 0.8085 | 0.8687 | 0.8345 | 0.8108 | 0.8239 | 0.7977 |
| Paper4_SGO_XGB | xgb | Accuracy (Pure) | 0.8553 | 0.8220 | 0.8164 | 0.8277 | 0.8297 | 0.8250 | 0.7926 | 0.8573 | 0.8084 | 0.7926 | 0.7560 | 0.8293 | 0.8590 | 0.8411 | 0.8280 | 0.8542 | 0.8200 | 0.7932 | 0.7920 | 0.7943 |

### Data Imbalance

| Paper_Model | Clf | Fitness_Paper | Paper_AP | Paper_BA | Paper_RecP | Paper_RecN | V2.1_J2_AP | V2.1_J2_BA | V2.1_J2_RecP | V2.1_J2_RecN | V3_J3_AP | V3_J3_BA | V3_J3_RecP | V3_J3_RecN | V4_ImbHPO_AP | V4_ImbHPO_BA | V4_ImbHPO_RecP | V4_ImbHPO_RecN | V4_J3_AP | V4_J3_BA | V4_J3_RecP | V4_J3_RecN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paper1_BEE_CatBoost | cat | LogLoss (Cross-Entropy) | 0.4826 | 0.6882 | 0.5079 | 0.8685 | 0.5016 | 0.7331 | 0.7847 | 0.6815 | 0.4820 | 0.7302 | 0.7701 | 0.6903 | 0.4985 | 0.7431 | 0.7757 | 0.7104 | 0.4878 | 0.7471 | 0.8146 | 0.6797 |
| Paper2_MA_SVM | svm | Accuracy (Pure) | 0.4071 | 0.6060 | 0.2454 | 0.9666 | 0.4975 | 0.7469 | 0.7812 | 0.7126 | 0.4923 | 0.7398 | 0.7229 | 0.7568 | 0.5044 | 0.7307 | 0.7458 | 0.7155 | 0.4903 | 0.7551 | 0.7972 | 0.7131 |
| Paper2_MA_RF | rf | Accuracy (Pure) | 0.4248 | 0.6079 | 0.2766 | 0.9391 | 0.4652 | 0.7275 | 0.6542 | 0.8008 | 0.4652 | 0.7101 | 0.6715 | 0.7486 | 0.4817 | 0.7442 | 0.7521 | 0.7364 | 0.4898 | 0.7208 | 0.6611 | 0.7805 |
| Paper2_MA_KNN | knn | Accuracy (Pure) | 0.3857 | 0.6081 | 0.2979 | 0.9183 | 0.4328 | 0.7001 | 0.6424 | 0.7577 | 0.4421 | 0.6939 | 0.7167 | 0.6711 | 0.4438 | 0.7068 | 0.6632 | 0.7505 | 0.4701 | 0.7230 | 0.7139 | 0.7320 |
| Paper3_IBSSA_Stack | stack | Accuracy + 0.01*Sparsity | 0.3202 | 0.5809 | 0.2014 | 0.9603 | 0.5036 | 0.7483 | 0.7785 | 0.7181 | 0.5115 | 0.7494 | 0.7076 | 0.7911 | 0.5123 | 0.7647 | 0.8438 | 0.6857 | 0.5302 | 0.7685 | 0.7424 | 0.7946 |
| Paper4_SGO_RF | rf | Accuracy (Pure) | 0.4815 | 0.6308 | 0.2986 | 0.9630 | 0.4652 | 0.7275 | 0.6542 | 0.8008 | 0.4652 | 0.7101 | 0.6715 | 0.7486 | 0.4817 | 0.7442 | 0.7521 | 0.7364 | 0.4898 | 0.7208 | 0.6611 | 0.7805 |
| Paper4_SGO_XGB | xgb | Accuracy (Pure) | 0.5000 | 0.6063 | 0.2546 | 0.9581 | 0.4876 | 0.7368 | 0.7104 | 0.7631 | 0.4725 | 0.7033 | 0.6382 | 0.7685 | 0.5138 | 0.7487 | 0.7493 | 0.7480 | 0.4871 | 0.7429 | 0.7674 | 0.7184 |

## 6. Audit Efektivitas Fitness Function (`Accuracy-only` vs `Cross-Entropy+RO` vs `F_AP+BA` pada Data Imbalance)

| Kelompok_Fitness | Cohort | N | AP | BA | Recall_Pos | Recall_Neg(Spec) | Gap_RecNeg_RecPos |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Paper_Accuracy_Only (P2 MA, P3 IBSSA, P4 SGO) | Imbalance_3DS | 54 | 0.4199 | 0.6067 | 0.2624 | 0.9509 | 0.6885 |
| Paper_Accuracy_Only (P2 MA, P3 IBSSA, P4 SGO) | BRFSS_8pct | 18 | 0.1967 | 0.5050 | 0.0130 | 0.9971 | 0.9841 |
| Paper_Accuracy_Only (P2 MA, P3 IBSSA, P4 SGO) | Framingham_15pct | 18 | 0.2545 | 0.5188 | 0.0451 | 0.9925 | 0.9474 |
| Paper1_LogLoss_ROS (BEE-CatBoost) | Imbalance_3DS | 9 | 0.4826 | 0.6882 | 0.5079 | 0.8685 | 0.3606 |
| Paper1_LogLoss_ROS (BEE-CatBoost) | BRFSS_8pct | 3 | 0.3200 | 0.6465 | 0.3500 | 0.9430 | 0.5930 |
| Paper1_LogLoss_ROS (BEE-CatBoost) | Framingham_15pct | 3 | 0.2915 | 0.5892 | 0.2778 | 0.9006 | 0.6228 |
| V2.1_Joint2_FS_HPO (F_AP+BA) | Imbalance_3DS | 21 | 0.4791 | 0.7314 | 0.7151 | 0.7478 | 0.0327 |
| V2.1_Joint2_FS_HPO (F_AP+BA) | BRFSS_8pct | 7 | 0.2693 | 0.7563 | 0.7643 | 0.7482 | -0.0160 |
| V2.1_Joint2_FS_HPO (F_AP+BA) | Framingham_15pct | 7 | 0.3113 | 0.6269 | 0.5238 | 0.7299 | 0.2061 |
| V3_Imb_only (F_AP+BA) | Imbalance_3DS | 21 | 0.4652 | 0.7330 | 0.7561 | 0.7100 | -0.0460 |
| V3_Imb_only (F_AP+BA) | BRFSS_8pct | 7 | 0.2832 | 0.7452 | 0.7310 | 0.7594 | 0.0285 |
| V3_Imb_only (F_AP+BA) | Framingham_15pct | 7 | 0.3207 | 0.6370 | 0.5818 | 0.6921 | 0.1102 |
| V3_Imb_HPO (F_AP+BA) | Imbalance_3DS | 21 | 0.4811 | 0.7351 | 0.7511 | 0.7192 | -0.0319 |
| V3_Imb_HPO (F_AP+BA) | BRFSS_8pct | 7 | 0.3069 | 0.7597 | 0.7905 | 0.7290 | -0.0615 |
| V3_Imb_HPO (F_AP+BA) | Framingham_15pct | 7 | 0.3251 | 0.6185 | 0.5074 | 0.7296 | 0.2222 |
| V3_Joint3 (F_AP+BA) | Imbalance_3DS | 21 | 0.4758 | 0.7195 | 0.6998 | 0.7393 | 0.0395 |
| V3_Joint3 (F_AP+BA) | BRFSS_8pct | 7 | 0.2703 | 0.7364 | 0.7452 | 0.7275 | -0.0177 |
| V3_Joint3 (F_AP+BA) | Framingham_15pct | 7 | 0.3080 | 0.6295 | 0.5595 | 0.6995 | 0.1399 |
| V4_Imb_only (F_AP+BA) | Imbalance_3DS | 21 | 0.4731 | 0.7451 | 0.7401 | 0.7502 | 0.0101 |
| V4_Imb_only (F_AP+BA) | BRFSS_8pct | 7 | 0.2859 | 0.7534 | 0.7619 | 0.7449 | -0.0170 |
| V4_Imb_only (F_AP+BA) | Framingham_15pct | 7 | 0.3159 | 0.6287 | 0.5476 | 0.7098 | 0.1622 |
| V4_Imb_FS (F_AP+BA) | Imbalance_3DS | 21 | 0.4804 | 0.7183 | 0.6818 | 0.7548 | 0.0730 |
| V4_Imb_FS (F_AP+BA) | BRFSS_8pct | 7 | 0.2888 | 0.7463 | 0.7405 | 0.7522 | 0.0117 |
| V4_Imb_FS (F_AP+BA) | Framingham_15pct | 7 | 0.3071 | 0.6268 | 0.5372 | 0.7164 | 0.1792 |
| V4_Imb_HPO (F_AP+BA) | Imbalance_3DS | 21 | 0.4909 | 0.7403 | 0.7546 | 0.7261 | -0.0284 |
| V4_Imb_HPO (F_AP+BA) | BRFSS_8pct | 7 | 0.3096 | 0.7586 | 0.8143 | 0.7029 | -0.1114 |
| V4_Imb_HPO (F_AP+BA) | Framingham_15pct | 7 | 0.3346 | 0.6429 | 0.6012 | 0.6847 | 0.0835 |
| V4_Joint3 (F_AP+BA) | Imbalance_3DS | 21 | 0.4921 | 0.7397 | 0.7368 | 0.7427 | 0.0059 |
| V4_Joint3 (F_AP+BA) | BRFSS_8pct | 7 | 0.3008 | 0.7584 | 0.7833 | 0.7335 | -0.0498 |
| V4_Joint3 (F_AP+BA) | Framingham_15pct | 7 | 0.3184 | 0.6349 | 0.5610 | 0.7087 | 0.1477 |

## 7. Uji Statistik Non-Parametrik Sekunder Matched 1-to-1

### Friedman Omnibus Test

| stratum | metric | n_blocks | k | p |
| --- | --- | --- | --- | --- |
| all_6_datasets | test_average_precision | 42 | 10 | 0.0000 |
| all_6_datasets | test_balanced_accuracy | 42 | 10 | 0.0000 |
| all_6_datasets | test_recall | 42 | 10 | 0.0000 |
| all_6_datasets | test_specificity | 42 | 10 | 0.0004 |
| all_6_datasets | test_f1 | 42 | 10 | 0.0001 |
| all_6_datasets | test_mcc | 42 | 10 | 0.0001 |
| data_balance | test_average_precision | 21 | 10 | 0.0000 |
| data_balance | test_balanced_accuracy | 21 | 10 | 0.0021 |
| data_balance | test_recall | 21 | 10 | 0.3345 |
| data_balance | test_specificity | 21 | 10 | 0.0000 |
| data_balance | test_f1 | 21 | 10 | 0.0043 |
| data_balance | test_mcc | 21 | 10 | 0.0039 |
| data_imbalance | test_average_precision | 21 | 10 | 0.0441 |
| data_imbalance | test_balanced_accuracy | 21 | 10 | 0.0000 |
| data_imbalance | test_recall | 21 | 10 | 0.0000 |
| data_imbalance | test_specificity | 21 | 10 | 0.0000 |
| data_imbalance | test_f1 | 21 | 10 | 0.0001 |
| data_imbalance | test_mcc | 21 | 10 | 0.0003 |

### Nemenyi Mean Ranks (`AP`, `BA`, `Recall_Pos`, `Recall_Neg`)

| stratum | metric | method | mean_rank | n_blocks | cd |
| --- | --- | --- | --- | --- | --- |
| all_6_datasets | test_average_precision | Prior_4Papers | 6.2381 | 42 | 2.0904 |
| all_6_datasets | test_average_precision | V2.1_Joint2_FS_HPO | 4.7619 | 42 | 2.0904 |
| all_6_datasets | test_average_precision | V3_Imb_only | 5.6667 | 42 | 2.0904 |
| all_6_datasets | test_average_precision | V3_Imb_FS | 7.4048 | 42 | 2.0904 |
| all_6_datasets | test_average_precision | V3_Imb_HPO | 4.2976 | 42 | 2.0904 |
| all_6_datasets | test_average_precision | V3_Joint3 | 6.2024 | 42 | 2.0904 |
| all_6_datasets | test_average_precision | V4_Imb_only | 5.7381 | 42 | 2.0904 |
| all_6_datasets | test_average_precision | V4_Imb_FS | 6.2619 | 42 | 2.0904 |
| all_6_datasets | test_average_precision | V4_Imb_HPO | 3.6310 | 42 | 2.0904 |
| all_6_datasets | test_average_precision | V4_Joint3 | 4.7976 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | Prior_4Papers | 7.4643 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | V2.1_Joint2_FS_HPO | 5.3690 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | V3_Imb_only | 5.3690 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | V3_Imb_FS | 6.7500 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | V3_Imb_HPO | 4.7619 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | V3_Joint3 | 6.1667 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | V4_Imb_only | 4.4048 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | V4_Imb_FS | 6.1071 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | V4_Imb_HPO | 4.0595 | 42 | 2.0904 |
| all_6_datasets | test_balanced_accuracy | V4_Joint3 | 4.5476 | 42 | 2.0904 |
| all_6_datasets | test_recall | Prior_4Papers | 7.6548 | 42 | 2.0904 |
| all_6_datasets | test_recall | V2.1_Joint2_FS_HPO | 5.6548 | 42 | 2.0904 |
| all_6_datasets | test_recall | V3_Imb_only | 5.0357 | 42 | 2.0904 |
| all_6_datasets | test_recall | V3_Imb_FS | 6.4405 | 42 | 2.0904 |
| all_6_datasets | test_recall | V3_Imb_HPO | 5.0595 | 42 | 2.0904 |
| all_6_datasets | test_recall | V3_Joint3 | 5.3333 | 42 | 2.0904 |
| all_6_datasets | test_recall | V4_Imb_only | 5.0000 | 42 | 2.0904 |
| all_6_datasets | test_recall | V4_Imb_FS | 5.5952 | 42 | 2.0904 |
| all_6_datasets | test_recall | V4_Imb_HPO | 4.9286 | 42 | 2.0904 |
| all_6_datasets | test_recall | V4_Joint3 | 4.2976 | 42 | 2.0904 |
| all_6_datasets | test_specificity | Prior_4Papers | 3.5476 | 42 | 2.0904 |
| all_6_datasets | test_specificity | V2.1_Joint2_FS_HPO | 5.5833 | 42 | 2.0904 |
| all_6_datasets | test_specificity | V3_Imb_only | 5.7619 | 42 | 2.0904 |
| all_6_datasets | test_specificity | V3_Imb_FS | 5.9405 | 42 | 2.0904 |
| all_6_datasets | test_specificity | V3_Imb_HPO | 5.3452 | 42 | 2.0904 |
| all_6_datasets | test_specificity | V3_Joint3 | 6.2381 | 42 | 2.0904 |
| all_6_datasets | test_specificity | V4_Imb_only | 5.0119 | 42 | 2.0904 |
| all_6_datasets | test_specificity | V4_Imb_FS | 6.4167 | 42 | 2.0904 |
| all_6_datasets | test_specificity | V4_Imb_HPO | 5.0952 | 42 | 2.0904 |
| all_6_datasets | test_specificity | V4_Joint3 | 6.0595 | 42 | 2.0904 |
| data_balance | test_average_precision | Prior_4Papers | 5.2857 | 21 | 2.9563 |
| data_balance | test_average_precision | V2.1_Joint2_FS_HPO | 4.0000 | 21 | 2.9563 |
| data_balance | test_average_precision | V3_Imb_only | 5.3571 | 21 | 2.9563 |
| data_balance | test_average_precision | V3_Imb_FS | 8.8095 | 21 | 2.9563 |
| data_balance | test_average_precision | V3_Imb_HPO | 3.8333 | 21 | 2.9563 |
| data_balance | test_average_precision | V3_Joint3 | 6.2381 | 21 | 2.9563 |
| data_balance | test_average_precision | V4_Imb_only | 6.1190 | 21 | 2.9563 |
| data_balance | test_average_precision | V4_Imb_FS | 7.2857 | 21 | 2.9563 |
| data_balance | test_average_precision | V4_Imb_HPO | 3.4524 | 21 | 2.9563 |
| data_balance | test_average_precision | V4_Joint3 | 4.6190 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | Prior_4Papers | 6.0714 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | V2.1_Joint2_FS_HPO | 5.7143 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | V3_Imb_only | 5.4762 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | V3_Imb_FS | 7.6667 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | V3_Imb_HPO | 4.3333 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | V3_Joint3 | 5.9524 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | V4_Imb_only | 4.8333 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | V4_Imb_FS | 6.2857 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | V4_Imb_HPO | 3.7619 | 21 | 2.9563 |
| data_balance | test_balanced_accuracy | V4_Joint3 | 4.9048 | 21 | 2.9563 |
| data_balance | test_recall | Prior_4Papers | 6.0238 | 21 | 2.9563 |
| data_balance | test_recall | V2.1_Joint2_FS_HPO | 5.7857 | 21 | 2.9563 |
| data_balance | test_recall | V3_Imb_only | 5.7857 | 21 | 2.9563 |
| data_balance | test_recall | V3_Imb_FS | 6.1190 | 21 | 2.9563 |
| data_balance | test_recall | V3_Imb_HPO | 5.7143 | 21 | 2.9563 |
| data_balance | test_recall | V3_Joint3 | 4.9286 | 21 | 2.9563 |
| data_balance | test_recall | V4_Imb_only | 5.7857 | 21 | 2.9563 |
| data_balance | test_recall | V4_Imb_FS | 4.8810 | 21 | 2.9563 |
| data_balance | test_recall | V4_Imb_HPO | 5.8810 | 21 | 2.9563 |
| data_balance | test_recall | V4_Joint3 | 4.0952 | 21 | 2.9563 |
| data_balance | test_specificity | Prior_4Papers | 5.5238 | 21 | 2.9563 |
| data_balance | test_specificity | V2.1_Joint2_FS_HPO | 6.1667 | 21 | 2.9563 |
| data_balance | test_specificity | V3_Imb_only | 4.6667 | 21 | 2.9563 |
| data_balance | test_specificity | V3_Imb_FS | 7.3810 | 21 | 2.9563 |
| data_balance | test_specificity | V3_Imb_HPO | 3.9524 | 21 | 2.9563 |
| data_balance | test_specificity | V3_Joint3 | 6.2143 | 21 | 2.9563 |
| data_balance | test_specificity | V4_Imb_only | 4.4048 | 21 | 2.9563 |
| data_balance | test_specificity | V4_Imb_FS | 7.3810 | 21 | 2.9563 |
| data_balance | test_specificity | V4_Imb_HPO | 3.2143 | 21 | 2.9563 |
| data_balance | test_specificity | V4_Joint3 | 6.0952 | 21 | 2.9563 |
| data_imbalance | test_average_precision | Prior_4Papers | 7.1905 | 21 | 2.9563 |
| data_imbalance | test_average_precision | V2.1_Joint2_FS_HPO | 5.5238 | 21 | 2.9563 |
| data_imbalance | test_average_precision | V3_Imb_only | 5.9762 | 21 | 2.9563 |
| data_imbalance | test_average_precision | V3_Imb_FS | 6.0000 | 21 | 2.9563 |
| data_imbalance | test_average_precision | V3_Imb_HPO | 4.7619 | 21 | 2.9563 |
| data_imbalance | test_average_precision | V3_Joint3 | 6.1667 | 21 | 2.9563 |
| data_imbalance | test_average_precision | V4_Imb_only | 5.3571 | 21 | 2.9563 |
| data_imbalance | test_average_precision | V4_Imb_FS | 5.2381 | 21 | 2.9563 |
| data_imbalance | test_average_precision | V4_Imb_HPO | 3.8095 | 21 | 2.9563 |
| data_imbalance | test_average_precision | V4_Joint3 | 4.9762 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | Prior_4Papers | 8.8571 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | V2.1_Joint2_FS_HPO | 5.0238 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | V3_Imb_only | 5.2619 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | V3_Imb_FS | 5.8333 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | V3_Imb_HPO | 5.1905 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | V3_Joint3 | 6.3810 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | V4_Imb_only | 3.9762 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | V4_Imb_FS | 5.9286 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | V4_Imb_HPO | 4.3571 | 21 | 2.9563 |
| data_imbalance | test_balanced_accuracy | V4_Joint3 | 4.1905 | 21 | 2.9563 |
| data_imbalance | test_recall | Prior_4Papers | 9.2857 | 21 | 2.9563 |
| data_imbalance | test_recall | V2.1_Joint2_FS_HPO | 5.5238 | 21 | 2.9563 |
| data_imbalance | test_recall | V3_Imb_only | 4.2857 | 21 | 2.9563 |
| data_imbalance | test_recall | V3_Imb_FS | 6.7619 | 21 | 2.9563 |
| data_imbalance | test_recall | V3_Imb_HPO | 4.4048 | 21 | 2.9563 |
| data_imbalance | test_recall | V3_Joint3 | 5.7381 | 21 | 2.9563 |
| data_imbalance | test_recall | V4_Imb_only | 4.2143 | 21 | 2.9563 |
| data_imbalance | test_recall | V4_Imb_FS | 6.3095 | 21 | 2.9563 |
| data_imbalance | test_recall | V4_Imb_HPO | 3.9762 | 21 | 2.9563 |
| data_imbalance | test_recall | V4_Joint3 | 4.5000 | 21 | 2.9563 |
| data_imbalance | test_specificity | Prior_4Papers | 1.5714 | 21 | 2.9563 |
| data_imbalance | test_specificity | V2.1_Joint2_FS_HPO | 5.0000 | 21 | 2.9563 |
| data_imbalance | test_specificity | V3_Imb_only | 6.8571 | 21 | 2.9563 |
| data_imbalance | test_specificity | V3_Imb_FS | 4.5000 | 21 | 2.9563 |
| data_imbalance | test_specificity | V3_Imb_HPO | 6.7381 | 21 | 2.9563 |
| data_imbalance | test_specificity | V3_Joint3 | 6.2619 | 21 | 2.9563 |
| data_imbalance | test_specificity | V4_Imb_only | 5.6190 | 21 | 2.9563 |
| data_imbalance | test_specificity | V4_Imb_FS | 5.4524 | 21 | 2.9563 |
| data_imbalance | test_specificity | V4_Imb_HPO | 6.9762 | 21 | 2.9563 |
| data_imbalance | test_specificity | V4_Joint3 | 6.0238 | 21 | 2.9563 |

### Kontras Utama: `V4_Joint3` & `V4_Imb_HPO` vs `Prior_4Papers` (Wilcoxon + Holm)

| stratum | anchor | comparison | metric | n | mean_a | mean_b | mean_diff | p_wilcoxon | p_holm | sig_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_average_precision | 42 | 0.6627 | 0.6255 | 0.0372 | 0.0127 | 0.1015 | 0 |
| all_6_datasets | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_balanced_accuracy | 42 | 0.7771 | 0.7117 | 0.0655 | 0.0000 | 0.0003 | 1 |
| all_6_datasets | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_recall | 42 | 0.7844 | 0.5495 | 0.2349 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_specificity | 42 | 0.7699 | 0.8739 | -0.1039 | 0.0000 | 0.0003 | 1 |
| all_6_datasets | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_f1 | 42 | 0.6440 | 0.5503 | 0.0937 | 0.0000 | 0.0004 | 1 |
| all_6_datasets | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_mcc | 42 | 0.5056 | 0.4366 | 0.0689 | 0.0005 | 0.0045 | 1 |
| all_6_datasets | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_average_precision | 42 | 0.6700 | 0.6255 | 0.0445 | 0.0000 | 0.0003 | 1 |
| all_6_datasets | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_balanced_accuracy | 42 | 0.7846 | 0.7117 | 0.0729 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_recall | 42 | 0.7847 | 0.5495 | 0.2352 | 0.0001 | 0.0005 | 1 |
| all_6_datasets | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_specificity | 42 | 0.7844 | 0.8739 | -0.0894 | 0.0128 | 0.1156 | 0 |
| all_6_datasets | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_f1 | 42 | 0.6479 | 0.5503 | 0.0977 | 0.0000 | 0.0002 | 1 |
| all_6_datasets | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_mcc | 42 | 0.5189 | 0.4366 | 0.0823 | 0.0000 | 0.0002 | 1 |
| data_balance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_average_precision | 21 | 0.8332 | 0.8221 | 0.0111 | 0.3926 | 0.8178 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_balanced_accuracy | 21 | 0.8146 | 0.8050 | 0.0095 | 0.1060 | 0.8481 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_recall | 21 | 0.8319 | 0.8014 | 0.0305 | 0.0248 | 0.2234 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_specificity | 21 | 0.7972 | 0.8086 | -0.0114 | 0.3378 | 1.0000 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_f1 | 21 | 0.8059 | 0.7932 | 0.0127 | 0.0701 | 0.5611 | 0 |
| data_balance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_mcc | 21 | 0.6280 | 0.6121 | 0.0158 | 0.1790 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_average_precision | 21 | 0.8491 | 0.8221 | 0.0270 | 0.0142 | 0.0708 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_balanced_accuracy | 21 | 0.8288 | 0.8050 | 0.0238 | 0.0090 | 0.0560 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_recall | 21 | 0.8148 | 0.8014 | 0.0134 | 0.4202 | 1.0000 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_specificity | 21 | 0.8427 | 0.8086 | 0.0341 | 0.0117 | 0.0403 | 1 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_f1 | 21 | 0.8184 | 0.7932 | 0.0252 | 0.0090 | 0.0721 | 0 |
| data_balance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_mcc | 21 | 0.6582 | 0.6121 | 0.0460 | 0.0158 | 0.0947 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_average_precision | 21 | 0.4921 | 0.4288 | 0.0633 | 0.0063 | 0.0565 | 0 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_balanced_accuracy | 21 | 0.7397 | 0.6183 | 0.1214 | 0.0000 | 0.0002 | 1 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_recall | 21 | 0.7368 | 0.2975 | 0.4393 | 0.0001 | 0.0008 | 1 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_specificity | 21 | 0.7427 | 0.9391 | -0.1965 | 0.0000 | 0.0000 | 1 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_f1 | 21 | 0.4820 | 0.3073 | 0.1747 | 0.0003 | 0.0029 | 1 |
| data_imbalance | V4_Joint3 | V4_Joint3_vs_Prior_4Papers | test_mcc | 21 | 0.3831 | 0.2611 | 0.1221 | 0.0007 | 0.0065 | 1 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_average_precision | 21 | 0.4909 | 0.4288 | 0.0621 | 0.0012 | 0.0106 | 1 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_balanced_accuracy | 21 | 0.7403 | 0.6183 | 0.1220 | 0.0003 | 0.0024 | 1 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_recall | 21 | 0.7546 | 0.2975 | 0.4571 | 0.0001 | 0.0010 | 1 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_specificity | 21 | 0.7261 | 0.9391 | -0.2130 | 0.0000 | 0.0001 | 1 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_f1 | 21 | 0.4774 | 0.3073 | 0.1701 | 0.0005 | 0.0043 | 1 |
| data_imbalance | V4_Imb_HPO | V4_Imb_HPO_vs_Prior_4Papers | test_mcc | 21 | 0.3796 | 0.2611 | 0.1185 | 0.0006 | 0.0055 | 1 |

### Kontras Lain `Prior_4Papers` yang Signifikan (`p_wilcoxon < 0.05`)

| stratum | anchor | comparison | metric | n | mean_a | mean_b | mean_diff | p_wilcoxon | p_holm | sig_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_average_precision | 42 | 0.6255 | 0.6596 | -0.0341 | 0.0043 | 0.0302 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_average_precision | 42 | 0.6255 | 0.6638 | -0.0383 | 0.0019 | 0.0154 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_average_precision | 42 | 0.6255 | 0.6700 | -0.0445 | 0.0000 | 0.0003 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_average_precision | 42 | 0.6255 | 0.6627 | -0.0372 | 0.0127 | 0.0761 | 0 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_balanced_accuracy | 42 | 0.7117 | 0.7711 | -0.0595 | 0.0005 | 0.0019 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_balanced_accuracy | 42 | 0.7117 | 0.7726 | -0.0610 | 0.0001 | 0.0005 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_balanced_accuracy | 42 | 0.7117 | 0.7499 | -0.0382 | 0.0357 | 0.0564 | 0 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_balanced_accuracy | 42 | 0.7117 | 0.7775 | -0.0658 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_balanced_accuracy | 42 | 0.7117 | 0.7626 | -0.0510 | 0.0032 | 0.0095 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_balanced_accuracy | 42 | 0.7117 | 0.7814 | -0.0698 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_balanced_accuracy | 42 | 0.7117 | 0.7539 | -0.0422 | 0.0282 | 0.0564 | 0 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_balanced_accuracy | 42 | 0.7117 | 0.7846 | -0.0729 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_balanced_accuracy | 42 | 0.7117 | 0.7771 | -0.0655 | 0.0000 | 0.0002 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_recall | 42 | 0.5495 | 0.7672 | -0.2177 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_recall | 42 | 0.5495 | 0.7814 | -0.2320 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_recall | 42 | 0.5495 | 0.7337 | -0.1842 | 0.0003 | 0.0007 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_recall | 42 | 0.5495 | 0.7843 | -0.2349 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_recall | 42 | 0.5495 | 0.7591 | -0.2096 | 0.0001 | 0.0002 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_recall | 42 | 0.5495 | 0.7755 | -0.2260 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_recall | 42 | 0.5495 | 0.7449 | -0.1954 | 0.0005 | 0.0007 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_recall | 42 | 0.5495 | 0.7847 | -0.2352 | 0.0001 | 0.0002 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_recall | 42 | 0.5495 | 0.7844 | -0.2349 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_specificity | 42 | 0.8739 | 0.7751 | 0.0988 | 0.0001 | 0.0003 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_specificity | 42 | 0.8739 | 0.7638 | 0.1101 | 0.0001 | 0.0004 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_specificity | 42 | 0.8739 | 0.7661 | 0.1078 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_specificity | 42 | 0.8739 | 0.7707 | 0.1032 | 0.0003 | 0.0010 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_specificity | 42 | 0.8739 | 0.7662 | 0.1077 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_specificity | 42 | 0.8739 | 0.7874 | 0.0865 | 0.0018 | 0.0036 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_specificity | 42 | 0.8739 | 0.7629 | 0.1110 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_specificity | 42 | 0.8739 | 0.7844 | 0.0894 | 0.0128 | 0.0128 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_specificity | 42 | 0.8739 | 0.7699 | 0.1039 | 0.0000 | 0.0002 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_f1 | 42 | 0.5503 | 0.6385 | -0.0882 | 0.0011 | 0.0043 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_f1 | 42 | 0.5503 | 0.6391 | -0.0888 | 0.0003 | 0.0013 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_f1 | 42 | 0.5503 | 0.6200 | -0.0697 | 0.0291 | 0.0582 | 0 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_f1 | 42 | 0.5503 | 0.6425 | -0.0922 | 0.0001 | 0.0005 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_f1 | 42 | 0.5503 | 0.6286 | -0.0783 | 0.0061 | 0.0182 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_f1 | 42 | 0.5503 | 0.6480 | -0.0977 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_f1 | 42 | 0.5503 | 0.6226 | -0.0723 | 0.0351 | 0.0582 | 0 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_f1 | 42 | 0.5503 | 0.6479 | -0.0977 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_f1 | 42 | 0.5503 | 0.6440 | -0.0937 | 0.0000 | 0.0003 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_mcc | 42 | 0.4366 | 0.4962 | -0.0596 | 0.0127 | 0.0508 | 0 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_mcc | 42 | 0.4366 | 0.4986 | -0.0620 | 0.0010 | 0.0051 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_mcc | 42 | 0.4366 | 0.5064 | -0.0698 | 0.0007 | 0.0039 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_mcc | 42 | 0.4366 | 0.4815 | -0.0449 | 0.0489 | 0.1468 | 0 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_mcc | 42 | 0.4366 | 0.5149 | -0.0783 | 0.0000 | 0.0002 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_mcc | 42 | 0.4366 | 0.5189 | -0.0823 | 0.0000 | 0.0002 | 1 |
| all_6_datasets | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_mcc | 42 | 0.4366 | 0.5056 | -0.0689 | 0.0005 | 0.0035 | 1 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_average_precision | 21 | 0.8221 | 0.7955 | 0.0266 | 0.0049 | 0.0439 | 1 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_average_precision | 21 | 0.8221 | 0.8491 | -0.0270 | 0.0142 | 0.1133 | 0 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_balanced_accuracy | 21 | 0.8050 | 0.8288 | -0.0238 | 0.0090 | 0.0807 | 0 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_recall | 21 | 0.8014 | 0.8319 | -0.0305 | 0.0248 | 0.2234 | 0 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_specificity | 21 | 0.8086 | 0.7573 | 0.0513 | 0.0042 | 0.0334 | 1 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_specificity | 21 | 0.8086 | 0.7710 | 0.0376 | 0.0021 | 0.0192 | 1 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_specificity | 21 | 0.8086 | 0.8427 | -0.0341 | 0.0117 | 0.0818 | 0 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_f1 | 21 | 0.7932 | 0.8184 | -0.0252 | 0.0090 | 0.0811 | 0 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_mcc | 21 | 0.6121 | 0.5643 | 0.0479 | 0.0290 | 0.2321 | 0 |
| data_balance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_mcc | 21 | 0.6121 | 0.6582 | -0.0460 | 0.0158 | 0.1420 | 0 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_average_precision | 21 | 0.4288 | 0.4791 | -0.0502 | 0.0175 | 0.1228 | 0 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_average_precision | 21 | 0.4288 | 0.4811 | -0.0523 | 0.0175 | 0.1228 | 0 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_average_precision | 21 | 0.4288 | 0.4731 | -0.0443 | 0.0263 | 0.1317 | 0 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_average_precision | 21 | 0.4288 | 0.4804 | -0.0516 | 0.0319 | 0.1317 | 0 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_average_precision | 21 | 0.4288 | 0.4909 | -0.0621 | 0.0012 | 0.0106 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_average_precision | 21 | 0.4288 | 0.4921 | -0.0633 | 0.0063 | 0.0502 | 0 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_balanced_accuracy | 21 | 0.6183 | 0.7314 | -0.1131 | 0.0001 | 0.0003 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_balanced_accuracy | 21 | 0.6183 | 0.7330 | -0.1147 | 0.0000 | 0.0001 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_balanced_accuracy | 21 | 0.6183 | 0.7180 | -0.0997 | 0.0014 | 0.0014 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_balanced_accuracy | 21 | 0.6183 | 0.7351 | -0.1168 | 0.0000 | 0.0001 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_balanced_accuracy | 21 | 0.6183 | 0.7195 | -0.1012 | 0.0004 | 0.0011 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_balanced_accuracy | 21 | 0.6183 | 0.7451 | -0.1268 | 0.0000 | 0.0000 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_balanced_accuracy | 21 | 0.6183 | 0.7183 | -0.1000 | 0.0006 | 0.0012 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_balanced_accuracy | 21 | 0.6183 | 0.7403 | -0.1220 | 0.0003 | 0.0010 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_balanced_accuracy | 21 | 0.6183 | 0.7397 | -0.1214 | 0.0000 | 0.0001 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_recall | 21 | 0.2975 | 0.7151 | -0.4176 | 0.0001 | 0.0006 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_recall | 21 | 0.2975 | 0.7561 | -0.4586 | 0.0001 | 0.0005 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_recall | 21 | 0.2975 | 0.6610 | -0.3635 | 0.0005 | 0.0007 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_recall | 21 | 0.2975 | 0.7511 | -0.4536 | 0.0001 | 0.0005 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_recall | 21 | 0.2975 | 0.6998 | -0.4023 | 0.0002 | 0.0006 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_recall | 21 | 0.2975 | 0.7401 | -0.4426 | 0.0001 | 0.0005 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_recall | 21 | 0.2975 | 0.6818 | -0.3844 | 0.0003 | 0.0007 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_recall | 21 | 0.2975 | 0.7546 | -0.4571 | 0.0001 | 0.0006 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_recall | 21 | 0.2975 | 0.7368 | -0.4393 | 0.0001 | 0.0006 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_specificity | 21 | 0.9391 | 0.7478 | 0.1913 | 0.0000 | 0.0000 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_specificity | 21 | 0.9391 | 0.7100 | 0.2291 | 0.0000 | 0.0000 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_specificity | 21 | 0.9391 | 0.7749 | 0.1642 | 0.0002 | 0.0003 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_specificity | 21 | 0.9391 | 0.7192 | 0.2199 | 0.0001 | 0.0002 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_specificity | 21 | 0.9391 | 0.7393 | 0.1999 | 0.0001 | 0.0003 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_specificity | 21 | 0.9391 | 0.7502 | 0.1889 | 0.0001 | 0.0003 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_specificity | 21 | 0.9391 | 0.7548 | 0.1843 | 0.0000 | 0.0001 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_specificity | 21 | 0.9391 | 0.7261 | 0.2130 | 0.0000 | 0.0001 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_specificity | 21 | 0.9391 | 0.7427 | 0.1965 | 0.0000 | 0.0000 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_f1 | 21 | 0.3073 | 0.4768 | -0.1695 | 0.0005 | 0.0024 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_f1 | 21 | 0.3073 | 0.4774 | -0.1701 | 0.0003 | 0.0022 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_f1 | 21 | 0.3073 | 0.4661 | -0.1588 | 0.0012 | 0.0035 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_f1 | 21 | 0.3073 | 0.4759 | -0.1686 | 0.0003 | 0.0022 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_f1 | 21 | 0.3073 | 0.4622 | -0.1549 | 0.0021 | 0.0042 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_f1 | 21 | 0.3073 | 0.4891 | -0.1818 | 0.0001 | 0.0007 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_f1 | 21 | 0.3073 | 0.4633 | -0.1560 | 0.0021 | 0.0042 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_f1 | 21 | 0.3073 | 0.4774 | -0.1701 | 0.0005 | 0.0024 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_f1 | 21 | 0.3073 | 0.4820 | -0.1747 | 0.0003 | 0.0022 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V2.1_Joint2_FS_HPO | test_mcc | 21 | 0.2611 | 0.3710 | -0.1099 | 0.0049 | 0.0171 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_only | test_mcc | 21 | 0.2611 | 0.3724 | -0.1113 | 0.0009 | 0.0051 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_FS | test_mcc | 21 | 0.2611 | 0.3586 | -0.0975 | 0.0043 | 0.0171 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Imb_HPO | test_mcc | 21 | 0.2611 | 0.3740 | -0.1129 | 0.0010 | 0.0051 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V3_Joint3 | test_mcc | 21 | 0.2611 | 0.3512 | -0.0901 | 0.0142 | 0.0283 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_only | test_mcc | 21 | 0.2611 | 0.3945 | -0.1334 | 0.0000 | 0.0003 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_FS | test_mcc | 21 | 0.2611 | 0.3496 | -0.0885 | 0.0239 | 0.0283 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Imb_HPO | test_mcc | 21 | 0.2611 | 0.3796 | -0.1185 | 0.0006 | 0.0049 | 1 |
| data_imbalance | Prior_4Papers | Prior_4Papers_vs_V4_Joint3 | test_mcc | 21 | 0.2611 | 0.3831 | -0.1221 | 0.0007 | 0.0050 | 1 |

## 8. Stabilitas 3-Seed (`42, 52, 62`) & Uji Statistik Exact Multi-Seed

### 8A. Stabilitas 7 Model Paper (`Mean ± Within-Dataset SD`, 3 Seeds)

| Stratum | Paper_Model | Clf | AP_Mean | AP_SD | BA_Mean | BA_SD | RecPos_Mean | RecPos_SD | RecNeg_Mean | RecNeg_SD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All_6_DS | Paper1_BEE_CatBoost | cat | 0.6613 | 0.0131 | 0.7495 | 0.0216 | 0.6667 | 0.0379 | 0.8324 | 0.0182 |
| All_6_DS | Paper2_MA_KNN | knn | 0.5785 | 0.0333 | 0.6953 | 0.0318 | 0.5436 | 0.0586 | 0.8470 | 0.0388 |
| All_6_DS | Paper2_MA_RF | rf | 0.6260 | 0.0420 | 0.7038 | 0.0195 | 0.5319 | 0.0474 | 0.8757 | 0.0282 |
| All_6_DS | Paper2_MA_SVM | svm | 0.6295 | 0.0199 | 0.7076 | 0.0220 | 0.5218 | 0.0466 | 0.8935 | 0.0241 |
| All_6_DS | Paper3_IBSSA_Stack | stack | 0.5409 | 0.0497 | 0.6879 | 0.0282 | 0.4933 | 0.0450 | 0.8825 | 0.0309 |
| All_6_DS | Paper4_SGO_RF | rf | 0.6647 | 0.0163 | 0.7233 | 0.0178 | 0.5535 | 0.0210 | 0.8931 | 0.0209 |
| All_6_DS | Paper4_SGO_XGB | xgb | 0.6776 | 0.0101 | 0.7142 | 0.0123 | 0.5355 | 0.0221 | 0.8929 | 0.0134 |
| Data_Balance | Paper1_BEE_CatBoost | cat | 0.8399 | 0.0058 | 0.8109 | 0.0168 | 0.8254 | 0.0205 | 0.7963 | 0.0261 |
| Data_Balance | Paper2_MA_KNN | knn | 0.7713 | 0.0322 | 0.7824 | 0.0314 | 0.7893 | 0.0377 | 0.7756 | 0.0544 |
| Data_Balance | Paper2_MA_RF | rf | 0.8271 | 0.0259 | 0.7997 | 0.0113 | 0.7871 | 0.0495 | 0.8123 | 0.0349 |
| Data_Balance | Paper2_MA_SVM | svm | 0.8519 | 0.0093 | 0.8093 | 0.0323 | 0.7982 | 0.0681 | 0.8203 | 0.0403 |
| Data_Balance | Paper3_IBSSA_Stack | stack | 0.7616 | 0.0694 | 0.7949 | 0.0285 | 0.7852 | 0.0466 | 0.8047 | 0.0437 |
| Data_Balance | Paper4_SGO_RF | rf | 0.8479 | 0.0134 | 0.8159 | 0.0221 | 0.8085 | 0.0144 | 0.8233 | 0.0404 |
| Data_Balance | Paper4_SGO_XGB | xgb | 0.8553 | 0.0078 | 0.8220 | 0.0109 | 0.8164 | 0.0180 | 0.8277 | 0.0190 |
| Data_Imbalance | Paper1_BEE_CatBoost | cat | 0.4826 | 0.0205 | 0.6882 | 0.0263 | 0.5079 | 0.0553 | 0.8685 | 0.0104 |
| Data_Imbalance | Paper2_MA_KNN | knn | 0.3857 | 0.0344 | 0.6081 | 0.0322 | 0.2979 | 0.0795 | 0.9183 | 0.0233 |
| Data_Imbalance | Paper2_MA_RF | rf | 0.4248 | 0.0582 | 0.6079 | 0.0277 | 0.2766 | 0.0454 | 0.9391 | 0.0215 |
| Data_Imbalance | Paper2_MA_SVM | svm | 0.4071 | 0.0304 | 0.6060 | 0.0117 | 0.2454 | 0.0252 | 0.9666 | 0.0078 |
| Data_Imbalance | Paper3_IBSSA_Stack | stack | 0.3202 | 0.0300 | 0.5809 | 0.0279 | 0.2014 | 0.0434 | 0.9603 | 0.0182 |
| Data_Imbalance | Paper4_SGO_RF | rf | 0.4815 | 0.0192 | 0.6308 | 0.0135 | 0.2986 | 0.0275 | 0.9630 | 0.0014 |
| Data_Imbalance | Paper4_SGO_XGB | xgb | 0.5000 | 0.0125 | 0.6063 | 0.0137 | 0.2546 | 0.0261 | 0.9581 | 0.0078 |

### 8B. Komparasi Exact Multi-Seed pada Klasifier Irisan (`cat, svm, stack` × 3 Seeds)

| Stratum | Metode | N_Blok | AP | BA | Recall_Pos | Recall_Neg(Spec) | F1 | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | Prior_Papers_3Seed | 54 | 0.6105 | 0.7150 | 0.5606 | 0.8695 | 0.5567 | 0.4357 |
| all_6_datasets | V3_MS_Joint3 | 54 | 0.6596 | 0.7642 | 0.7641 | 0.7643 | 0.6329 | 0.4856 |
| all_6_datasets | V4_MS_Imb_HPO | 54 | 0.6755 | 0.7831 | 0.7917 | 0.7745 | 0.6495 | 0.5163 |
| all_6_datasets | V4_MS_Joint3 | 54 | 0.6669 | 0.7747 | 0.7899 | 0.7595 | 0.6407 | 0.5010 |
| data_balance | Prior_Papers_3Seed | 27 | 0.8178 | 0.8050 | 0.8030 | 0.8071 | 0.7918 | 0.6130 |
| data_balance | V3_MS_Joint3 | 27 | 0.8291 | 0.7970 | 0.8092 | 0.7848 | 0.7843 | 0.5952 |
| data_balance | V4_MS_Imb_HPO | 27 | 0.8512 | 0.8253 | 0.8300 | 0.8206 | 0.8166 | 0.6509 |
| data_balance | V4_MS_Joint3 | 27 | 0.8382 | 0.8171 | 0.8265 | 0.8078 | 0.8074 | 0.6336 |
| data_imbalance | Prior_Papers_3Seed | 27 | 0.4033 | 0.6250 | 0.3182 | 0.9318 | 0.3216 | 0.2585 |
| data_imbalance | V3_MS_Joint3 | 27 | 0.4901 | 0.7315 | 0.7191 | 0.7439 | 0.4816 | 0.3759 |
| data_imbalance | V4_MS_Imb_HPO | 27 | 0.4998 | 0.7409 | 0.7535 | 0.7284 | 0.4824 | 0.3817 |
| data_imbalance | V4_MS_Joint3 | 27 | 0.4956 | 0.7323 | 0.7534 | 0.7112 | 0.4741 | 0.3685 |

### 8C. Friedman Multi-Seed (3 Strata)

| stratum | metric | n_blocks | k | p |
| --- | --- | --- | --- | --- |
| all_6_datasets | test_average_precision | 54 | 4 | 0.0001 |
| all_6_datasets | test_balanced_accuracy | 54 | 4 | 0.0000 |
| all_6_datasets | test_recall | 54 | 4 | 0.0000 |
| all_6_datasets | test_specificity | 54 | 4 | 0.0000 |
| all_6_datasets | test_f1 | 54 | 4 | 0.0004 |
| all_6_datasets | test_mcc | 54 | 4 | 0.0040 |
| data_balance | test_average_precision | 27 | 4 | 0.0156 |
| data_balance | test_balanced_accuracy | 27 | 4 | 0.0054 |
| data_balance | test_recall | 27 | 4 | 0.2078 |
| data_balance | test_specificity | 27 | 4 | 0.1600 |
| data_balance | test_f1 | 27 | 4 | 0.0028 |
| data_balance | test_mcc | 27 | 4 | 0.0054 |
| data_imbalance | test_average_precision | 27 | 4 | 0.0004 |
| data_imbalance | test_balanced_accuracy | 27 | 4 | 0.0000 |
| data_imbalance | test_recall | 27 | 4 | 0.0000 |
| data_imbalance | test_specificity | 27 | 4 | 0.0000 |
| data_imbalance | test_f1 | 27 | 4 | 0.0010 |
| data_imbalance | test_mcc | 27 | 4 | 0.0401 |

### 8D. Wilcoxon + Holm Multi-Seed vs `Prior_Papers_3Seed`

| stratum | anchor | comparison | metric | n | mean_a | mean_b | mean_diff | p_wilcoxon | p_holm | sig_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_6_datasets | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_average_precision | 54 | 0.6669 | 0.6105 | 0.0564 | 0.0003 | 0.0010 | 1 |
| all_6_datasets | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_balanced_accuracy | 54 | 0.7747 | 0.7150 | 0.0597 | 0.0001 | 0.0002 | 1 |
| all_6_datasets | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_recall | 54 | 0.7899 | 0.5606 | 0.2294 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_specificity | 54 | 0.7595 | 0.8695 | -0.1100 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_f1 | 54 | 0.6407 | 0.5567 | 0.0841 | 0.0015 | 0.0044 | 1 |
| all_6_datasets | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_mcc | 54 | 0.5010 | 0.4357 | 0.0653 | 0.0052 | 0.0156 | 1 |
| all_6_datasets | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_average_precision | 54 | 0.6755 | 0.6105 | 0.0650 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_balanced_accuracy | 54 | 0.7831 | 0.7150 | 0.0681 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_recall | 54 | 0.7917 | 0.5606 | 0.2311 | 0.0000 | 0.0000 | 1 |
| all_6_datasets | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_specificity | 54 | 0.7745 | 0.8695 | -0.0950 | 0.0001 | 0.0003 | 1 |
| all_6_datasets | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_f1 | 54 | 0.6495 | 0.5567 | 0.0928 | 0.0000 | 0.0001 | 1 |
| all_6_datasets | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_mcc | 54 | 0.5163 | 0.4357 | 0.0806 | 0.0002 | 0.0006 | 1 |
| data_balance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_average_precision | 27 | 0.8382 | 0.8178 | 0.0204 | 0.2198 | 0.3922 | 0 |
| data_balance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_balanced_accuracy | 27 | 0.8171 | 0.8050 | 0.0121 | 0.4410 | 0.8821 | 0 |
| data_balance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_recall | 27 | 0.8265 | 0.8030 | 0.0235 | 0.1779 | 0.5125 | 0 |
| data_balance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_specificity | 27 | 0.8078 | 0.8071 | 0.0007 | 0.9030 | 0.9030 | 0 |
| data_balance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_f1 | 27 | 0.8074 | 0.7918 | 0.0157 | 0.3608 | 0.7216 | 0 |
| data_balance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_mcc | 27 | 0.6336 | 0.6130 | 0.0206 | 0.4996 | 0.8418 | 0 |
| data_balance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_average_precision | 27 | 0.8512 | 0.8178 | 0.0334 | 0.0151 | 0.0301 | 1 |
| data_balance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_balanced_accuracy | 27 | 0.8253 | 0.8050 | 0.0203 | 0.0230 | 0.0460 | 1 |
| data_balance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_recall | 27 | 0.8300 | 0.8030 | 0.0270 | 0.0737 | 0.2212 | 0 |
| data_balance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_specificity | 27 | 0.8206 | 0.8071 | 0.0135 | 0.2729 | 0.5458 | 0 |
| data_balance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_f1 | 27 | 0.8166 | 0.7918 | 0.0248 | 0.0164 | 0.0328 | 1 |
| data_balance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_mcc | 27 | 0.6509 | 0.6130 | 0.0379 | 0.0319 | 0.0637 | 0 |
| data_imbalance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_average_precision | 27 | 0.4956 | 0.4033 | 0.0924 | 0.0001 | 0.0004 | 1 |
| data_imbalance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_balanced_accuracy | 27 | 0.7323 | 0.6250 | 0.1073 | 0.0000 | 0.0001 | 1 |
| data_imbalance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_recall | 27 | 0.7534 | 0.3182 | 0.4352 | 0.0000 | 0.0000 | 1 |
| data_imbalance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_specificity | 27 | 0.7112 | 0.9318 | -0.2206 | 0.0000 | 0.0000 | 1 |
| data_imbalance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_f1 | 27 | 0.4741 | 0.3216 | 0.1525 | 0.0008 | 0.0025 | 1 |
| data_imbalance | V4_MS_Joint3 | V4_MS_Joint3_vs_Prior_Papers_3Seed | test_mcc | 27 | 0.3685 | 0.2585 | 0.1100 | 0.0025 | 0.0074 | 1 |
| data_imbalance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_average_precision | 27 | 0.4998 | 0.4033 | 0.0965 | 0.0001 | 0.0003 | 1 |
| data_imbalance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_balanced_accuracy | 27 | 0.7409 | 0.6250 | 0.1159 | 0.0000 | 0.0001 | 1 |
| data_imbalance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_recall | 27 | 0.7535 | 0.3182 | 0.4353 | 0.0000 | 0.0000 | 1 |
| data_imbalance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_specificity | 27 | 0.7284 | 0.9318 | -0.2034 | 0.0000 | 0.0000 | 1 |
| data_imbalance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_f1 | 27 | 0.4824 | 0.3216 | 0.1608 | 0.0003 | 0.0008 | 1 |
| data_imbalance | V4_MS_Imb_HPO | V4_MS_Imb_HPO_vs_Prior_Papers_3Seed | test_mcc | 27 | 0.3817 | 0.2585 | 0.1232 | 0.0011 | 0.0034 | 1 |

## 9. Daftar Figur

- `figures_benchmark_4papers/fig1_4papers_vs_pmgsgo_3strata.png`
- `figures_benchmark_4papers/fig2_fitness_audit_pos_vs_neg_recall.png`
- `figures_benchmark_4papers/fig3_per_paper_head_to_head.png`
- `figures_benchmark_4papers/fig4_nemenyi_ranks_comparison.png`
- `figures_benchmark_4papers/fig5_per_paper_individual_3strata.png`
- `figures_benchmark_4papers/fig6_confusion_matrix_6datasets_5models.png`
- `figures_benchmark_4papers/fig7_confusion_matrix_imbalance_vs_balance_agg.png`
