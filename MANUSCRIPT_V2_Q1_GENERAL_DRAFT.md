# Exposing the Accuracy Trap in Cardiovascular Disease Screening: A Leakage-Free, Imbalance-Aware Joint Optimization Framework with Patience-Guided Multi-Group Social Group Optimization (PMG-SGO)

**Burhanudin Yusuf Abdullah Ar Ramadhan<sup>a,1,*</sup>, Renaldy Junedy<sup>a,2</sup>, Adnan Fauzan Ramdhani<sup>a,3</sup>, Muhammad Saifullah Irfanuddin<sup>a,4</sup>**

<sup>a</sup> *Department of Informatics, Institut Teknologi Sepuluh Nopember (ITS), Jl. Teknik Kimia, Keputih, Sukolilo, Surabaya 60111, Indonesia*

<sup>1</sup> `6025261048@student.its.ac.id`* (Corresponding Author); <sup>2</sup> `6025261035@student.its.ac.id`; <sup>3</sup> `6025261004@student.its.ac.id`; <sup>4</sup> `6025261056@student.its.ac.id`

---

## Abstract

Machine learning models for cardiovascular disease (CVD) screening frequently report headline accuracies exceeding 90%, yet fail to detect high-risk patients in real clinical cohorts. Through a controlled, leakage-free benchmark across six cardiovascular datasets spanning balanced diagnostic cohorts (Cleveland, Statlog, and Cardio) and severely imbalanced screening populations (Hungarian, Framingham 15.19%, and BRFSS 2021 8.08%), we show that this discrepancy stems from two compounding artifacts: pre-split data leakage—which artificially inflates Average Precision (AP) by +0.490 ($p_{\text{Holm}} < 0.001$)—and accuracy-driven optimization that collapses minority-class sensitivity. Under strict 70/15/15 stratified partitioning, faithful leakage-free replications of four recent peer-reviewed pipelines miss **88.8%–94.4%** of true CVD cases across imbalanced cohorts (0/60 detected on BRFSS).

To resolve this failure without sacrificing performance on balanced cohorts, we propose **PMG-SGO** (*Patience-Guided Multi-Group Social Group Optimization*), a deterministic framework optimizing a unified objective $F_{\text{AP+BA}}$ combining Average Precision, Balanced Accuracy (BA), and feature sparsity. PMG-SGO partitions search agents across four class-balancing paradigms (oversampling, undersampling, hybrid, and algorithm-level calibration) with feature-type-aware routing, an anti-regression archive, and patience-guided switching between primary and backup operators, integrated sequentially or jointly with `BMAO+tanh` feature selection and SGO hyperparameter tuning. Across 104 experimental configurations and multi-seed validation (`seeds 42, 52, 62`), **PMG-SGO (`V4 Imb+HPO Stacking`)** outperforms each reference paper individually on imbalanced cohorts (+0.062–0.169 BA, $p_{\text{Holm}} \le 0.031$; +25.7%–56.3% Positive Recall, $p_{\text{Holm}} \le 0.031$), cutting missed CVD diagnoses from `110.0–162.3/172` down to `51.7/172` while achieving the top balanced-cohort score (`0.8520` AP, `0.8300` BA). Two causal ablations clarify the exact source of these gains: (i) swapping $F_{\text{AP+BA}}$ into existing pipelines immediately rescues sensitivity (+24.8% Positive Recall, $p = 0.039$) *only* when paired with class balancing, confirming $F_{\text{AP+BA}}$ is necessary but insufficient alone; and (ii) at a strict 200-evaluation budget on `Imb-Only`, PMG-SGO, Standard SGO, and Optuna (TPE) achieve statistically equivalent test BA ($p = 0.379$), while PMG-SGO maintains highest specificity (`0.7853`), avoids TPE validation overfitting, and generalizes cleanly to 64,858 deduplicated Cardio records alongside clinically coherent SHAP/LIME explanations.

---

## Research Highlights

- **Audit of Data Leakage & Accuracy Collapse:** Replicating four recent Q1 CVD studies under clean 70/15/15 splits exposes pre-split SMOTE inflation (+0.490 AP) and complete minority-class collapse (88.8%–94.4% missed cases on imbalanced data).
- **PMG-SGO Framework (`0%` Execution Failure):** Feature-type-aware multi-group optimization across four imbalance paradigms eliminates the `27.2%` sampling infeasibility of naive joint tuning (`V2.1`) and achieves high sensitivity across both imbalanced and balanced cohorts.
- **Per-Paper & Confusion Matrix Evidence:** Evaluated individually across 3 seeds, `PMG-SGO V4 Imb+HPO Stacking` cuts missed imbalanced CVD cases from `110.0–162.3/172` down to `51.7/172` while preserving top balanced-cohort ranking (`AP 0.8520`, `BA 0.8300`).
- **Causal Decomposition of Fitness vs. Resampling:** Swapping $F_{\text{AP+BA}}$ into prior studies proves $F_{\text{AP+BA}}$ unlocks +24.8% recall with in-fold resampling (Paper 1), whereas without imbalance mitigation (Papers 2–4) boundary collapse persists.
- **Transparent Optimizer Benchmarking & Clinical XAI:** Under an identical 200-evaluation `Imb-Only` budget, PMG-SGO matches Standard SGO and Optuna (TPE) on test BA ($p = 0.379$), prevents Optuna's CV overfitting, and scales to 64,858 Cardio records with verified cardiology biomarkers.

**Keywords:** Cardiovascular disease screening; Class imbalance; Data leakage audit; Multi-group Social Group Optimization; Imbalance-aware fitness function; Explainable artificial intelligence

---

## 1. Introduction

### 1.1. Clinical Motivation and the Majority-Class Trap

Cardiovascular diseases (CVDs) remain the leading global cause of mortality and long-term disability, making early, non-invasive risk stratification a central priority in clinical informatics [1], [6]. Over the past decade, machine learning (ML) classifiers trained on structured electronic health records and epidemiological surveys have been widely proposed as decision-support tools for primary CVD screening. Yet an acute tension exists between textbook benchmark scores and clinical readiness. Real-world screening populations are inherently skewed: in the Behavioral Risk Factor Surveillance System (BRFSS 2021) epidemiological survey, positive CVD cases account for only `8.08%` of respondents [1], and in the Framingham Heart Study ten-year coronary heart disease (CHD) cohort, positive events comprise `15.19%` (`644` of `4,240` participants).

When standard classifiers minimize raw classification error—or when metaheuristic feature selectors and hyperparameter tuners maximize overall accuracy—models rapidly fall into the *majority-class trap*. Predicting virtually every patient as healthy yields a deceptively reassuring accuracy of `85%–92%` while missing nearly all individuals who actually require clinical intervention [1], [2], [25], [26]. In cardiovascular screening, a false negative carries far graver consequences than a false positive alert that triggers confirmatory non-invasive testing (e.g., resting electrocardiography or lipid profiling). Methodologies aimed at clinical translation must therefore optimize and evaluate imbalance-aware metrics—chiefly **Positive Recall (Sensitivity)**, **Balanced Accuracy (BA)**, **Average Precision (AP)**, **F1-Score**, and **Matthews Correlation Coefficient (MCC)**—while also tracking **Negative Recall (Specificity)** to verify that sensitivity gains do not rely on trivial all-positive predictions [1]–[3], [25], [26].

### 1.2. Methodological Audit of Recent Q1 Reference Pipelines

A close methodological inspection of four recent high-impact CVD classification studies—published between 2025 and 2026 in leading venues—uncovers subtle yet consequential pipeline flaws that inflate published claims and obscure clinical failure modes [7]–[10]:

1. **Deepika & Bharathi (2026, *Biomedical Signal Processing and Control*) [7]:** Combines a sigmoid-binarized Mayfly Algorithm (`MA`) for feature selection with classical classifiers (`SVM`, `RF`, and `KNN`) and Table-8 grid/randomized hyperparameter tuning. However, the search optimizes raw classification accuracy without class-imbalance mitigation, leaving minority-class decision boundaries anchored to majority priors under class skew.
2. **Sowmiya et al. (2025, *Computers in Biology and Medicine*) [8]:** Proposes an Improved Binary Salp Swarm Algorithm combining opposition-based learning and three-leader grey-wolf guidance (`IBSSA`) over a `KNN(k=5)` wrapper feeding a fixed `Stacking` classifier (`RF + SVM + MLP -> SVC`). Beyond using accuracy-dominant wrapper fitness (`0.99*(1 - Acc) + 0.01*(|m|/p)`), feature selection is executed prior to train–test partitioning, leaking hold-out distributional information into the selected feature subset.
3. **Naik et al. (2025, *Scientific Reports*) [9]:** Applies single-group Social Group Optimization (`SGO`) [14] across 8-dimensional `RF` and 9-dimensional `XGBoost` hyperparameter spaces. While demonstrating strong ranking capacity in tree ensembles, candidate hyperparameter fitness is evaluated directly on the 20% test split under pure accuracy without class balancing.
4. **Sen & Bhattacharya (2025, *Scientific Reports*) [10]:** Couples the Bees Algorithm (`BEE`) [15] with `CatBoost` (log-loss objective) and SHAP explanations on Framingham, reporting `98.04%` accuracy. Crucially, random oversampling (`ROS`) is applied across the full dataset prior to splitting, allowing near-duplicate minority instances to straddle training and evaluation partitions and masking true prospective generalization.

Because these studies rely on heterogeneous splits and leaky preprocessing, published metrics cannot be compared at face value from tables alone. Establishing an honest scientific baseline requires **replicating all four pipelines faithfully under an identical, strictly leakage-free 70/15/15 split protocol** on both balanced diagnostic and skewed screening cohorts.

### 1.3. Research Objectives and Core Contributions

Building upon our preliminary metaheuristic remixing protocol (`Protocol V2.1`), this study advances a complete, reproducible framework centered on **Patience-Guided Multi-Group Social Group Optimization (PMG-SGO)**—explicitly formulated to handle mixed discrete–continuous imbalance search spaces and deliberately distinguished from single-population *Modified SGO (MSGO)* introduced by Naik et al. (2020) [20]. We address four concrete objectives:

1. **Quantify Pre-Split Leakage and Establish a Leakage-Free Multi-Study Benchmark:** Audit pre-split SMOTE inflation directly against clean in-fold balancing, and conduct a fair, non-pooled 3-seed replication of all four recent Q1 CVD frameworks across six benchmarks using clinical confusion matrices and non-parametric tests.
2. **Design a Fault-Tolerant, Feature-Type-Aware Joint Optimization Framework (`PMG-SGO`):** Introduce a four-group evolutionary architecture spanning four complementary class-imbalance paradigms (`oversampling`, `undersampling`, `hybrid`, and `algorithm_level`), paired with schema-aware categorical/numeric routing, bounded feasibility guards (`0%` cell failure rate), an anti-regression primary archive, and patience-guided backup switching, integrated with `BMAO+tanh` feature selection and `SGO` hyperparameter tuning.
3. **Conduct Full $2^3$ Factorial Ablation Across Stratified Regimes:** Dissect `Imb-Only`, `Imb+FS`, `Imb+HPO`, and `Joint-3` (`FS -> Imb -> HPO`) alongside prior `V2.1` baselines (`FS-Only`, `HPO-Only`, `Joint-2 FS+HPO`) under strict statistical separation between **Data Balance** (`Cleveland, Statlog, Cardio`) and **Data Imbalance** (`Hungarian, Framingham, BRFSS`), as well as controlled budget tuning (`V3 -> Controlled V4`) and equal-budget `@160` parity.
4. **Prove Causal Attribution Without Overclaiming:** Execute two targeted causal experiments across 3 seeds (`42, 52, 62`): (a) swapping our unified $F_{\text{AP+BA}}$ objective directly into the four reference papers while preserving their original algorithms, and (b) benchmarking `PMG-SGO` head-to-head against `Standard Single-Group SGO` and `Optuna (TPE)` on an identical 200-evaluation `Imb-Only` space—followed by full-scale `64,858`-record Cardio validation and `SHAP`/`LIME` clinical interpretability audits.

---

## 2. Related Work

### 2.1. Class Imbalance and Mixed-Type Resampling in Clinical Tables

Standard synthetic oversampling via `SMOTE` [11] assumes continuous Euclidean neighborhoods, producing invalid interpolated values on nominal clinical indicators such as chest pain type, smoking status, or thalassemia grade. For mixed-type clinical tables, Mukherjee and Khushi [21] introduced `SMOTE-ENC` to encode nominal categories using class-association statistics prior to interpolation, while `SMOTENC` restricts synthetic perturbation across categorical indices. On the undersampling side, instance-hardness-based pruning (`IHT`) [22] discards overlapping majority instances near decision boundaries, whereas clustering-guided undersampling preserves structural centroids across the majority distribution. Algorithm-level approaches instead leave the training distribution untouched via adaptive class weighting or post-hoc threshold and temperature calibration. Crucially, comparative medical studies [2], [3] show that no single balancing paradigm dominates every classifier–cohort pair: tree ensembles, kernel margins, and distance-based learners respond differently depending on imbalance ratio and sample size. Treating the choice of paradigm as part of the optimization space—rather than locking a single fixed resampler—therefore offers a principled alternative.

### 2.2. Metaheuristic Optimization, BMAO, and Distinguishing PMG-SGO from MSGO

Population-based metaheuristics have gained prominence in medical feature selection (`FS`) and hyperparameter optimization (`HPO`) due to their derivative-free global search capability [4], [5], [12]–[15]. In `Protocol V2.1`, we systematically remixed five binary optimizers—Mayfly Algorithm (`MA`) [12], `IBSSA` [8], `BSGO` [9], `BBA` [10], and our enhanced Binary Mayfly Algorithm Optimization Unified (`BMAO`, incorporating adaptive recovery, elitist reproduction, and stagnation regeneration)—together with four transfer mappings (`sigmoid`, `step`, `vshape`, and `tanh`). Empirically, `BMAO` with `tanh` binarization achieved the strongest Pareto knee between sensitivity and feature compression (`39.0%` reduction), establishing it as the fixed `FS` backbone for our subsequent `Joint-3` architecture.

Social Group Optimization (`SGO`), introduced by Satapathy and Naik [14], mimics human social learning through two alternating phases: an *Improving* phase (moving toward the global best) and an *Acquiring* phase (learning via peer interaction). Several `SGO` modifications exist in the optimization literature, notably Naik et al.'s *Modified SGO (MSGO)* (2020) [20], which adds a self-awareness probability factor for continuous engineering dispatch problems. Our proposed **PMG-SGO** (*Patience-Guided Multi-Group Social Group Optimization*) differs fundamentally in both structure and domain purpose: rather than tuning a scalar velocity equation on homogeneous continuous vectors, PMG-SGO partitions a population into four isolated subgroups—one per class-imbalance paradigm—maintains paired primary/backup operators within each paradigm, preserves non-regressive primary champions in an archive, and uses a patience counter to reallocate stagnant sub-populations to backup mechanisms.

### 2.3. Data Leakage Audits, Evaluation Integrity, and Explainable Clinical AI

Evaluating imbalanced classifiers reliably requires avoiding threshold-insensitive accuracy traps. Saito and Rehmsmeier [25] demonstrated that Precision–Recall summaries (Average Precision, `AP`) capture minority-class ranking fidelity far better than ROC-AUC under extreme skew, while Chicco and Jurman [26] highlighted `MCC` and `Balanced Accuracy` as informative indicators across confusion matrix quadrants. Simultaneously, non-parametric multi-dataset testing via Friedman omnibus statistics, Nemenyi Critical Difference (`CD`) post-hoc ranks, and Holm–Bonferroni corrected Wilcoxon tests [16], [17] provides the accepted statistical standard for multi-cohort ML comparisons. Finally, global SHAP [18] and local LIME [19] attribution checks ensure that high sensitivity on clinical tabular records reflects physiologically plausible cardiovascular risk factors rather than spurious dataset artifacts.

---

## 3. Methodology

### 3.1. Benchmark Datasets and Regime Stratification

To evaluate generalizability across both balanced diagnostic clinics and skewed population surveys, six publicly available cardiovascular datasets were compiled and stratified explicitly into two statistical regimes: **Data Balance** (`Cleveland, Statlog, Cardio`) and **Data Imbalance** (`Hungarian, Framingham, BRFSS 2021`). Table 1 summarizes their exact sample sizes, positive prevalence, feature counts, and clean 70/15/15 partitions.

**Table 1.** Characteristics of the six cardiovascular disease benchmark datasets, stratified 70/15/15 leakage-free partitions, and regime/size groupings.

| Dataset | Source | Regime Group | Size Group | Raw / Used Rows | Features (Cat / Num) | Positive Rate (%) | Split (Train / Val / Test) | Test Pos / Neg |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cleveland** | UCI ML Repo | Balance | Small | 303 / 303 | 13 (8 / 5) | 45.87% | 212 / 45 / 46 | 21 / 25 |
| **Statlog (Heart)** | UCI ML Repo | Balance | Small | 270 / 270 | 13 (8 / 5) | 44.44% | 189 / 40 / 41 | 18 / 23 |
| **Cardio (Sub / Full)** | Kaggle | Balance | Large | 68,709 / 4,240 *(64,858 unique)* | 11 (6 / 5) | 50.85% | 2,968 / 636 / 636 *(45,400 / 9,729 / 9,729 Full)* | 323 / 313 *(Sub)* |
| **Hungarian** | UCI ML Repo | Imbalance | Small | 294 / 293 *(1 dup.)* | 13 (8 / 5) | 36.18% | 205 / 44 / 44 | 16 / 28 |
| **Framingham** | Kaggle | Imbalance | Large | 4,240 / 4,240 | 15 (7 / 8) | 15.19% | 2,968 / 636 / 636 | 96 / 540 |
| **BRFSS 2021** | Kaggle | Imbalance | Large | 308,774 / 5,000 *(strat.)* | 18 (11 / 7) | 8.08% | 3,500 / 750 / 750 | 60 / 690 |

Deduplication precedes splitting on all datasets containing exact duplicates (`Hungarian`: 1 duplicate removed yielding 293 rows; `Cardio`: deduplicated to `64,858` unique rows for V4 full-scale validation and `64,894` in V2.1 Stage E5). Note that Framingham contains `13.73%` incomplete clinical records (primarily `9.15%` missing fasting glucose), providing a realistic noisy prospective cohort.

### 3.2. Leakage-Free 70/15/15 Partitioning and Automated Guards

Every experiment runs deterministically on CPU-only hardware (single-threaded BLAS/OpenMP per evaluation with GPU acceleration disabled) to guarantee bit-level reproducibility across seeds. As illustrated conceptually in our overall pipeline (**Fig. 1**), strict partitioning enforces zero data leakage:

1. **Split First:** Each dataset is divided via stratified random sampling into `70%` training ($D_{\text{tr}}$), `15%` validation ($D_{\text{val}}$), and `15%` isolated hold-out test ($D_{\text{te}}$) partitions *before* any summary statistic is computed.
2. **In-Fold Preprocessing Only:** Missing-value median imputation, interquartile-range (`IQR`) outlier clipping, and Min–Max `[0, 1]` scaling are fitted exclusively on $D_{\text{tr}}$ (or each inner training fold during 3-fold stratified cross-validation) and only transformed on validation/test folds.
3. **In-Fold Resampling Only:** Class-imbalance operators (resamplers, undersamplers, and hybrid schemes) are fitted strictly inside each inner CV training fold during search, and on $D_{\text{tr}}$ prior to final hold-out refitting.
4. **Automated Definition-of-Done Guards (`T1–T4`):** Before any batch executes, automated unit assertions verify active undersampling reduction (`T1`), bounded adaptive class weighting (`T2`), exact evaluation budget caps (`T3`), and `0%` overlap / leakage isolation across splits (`T4`).

### 3.3. Unified Imbalance-Aware Fitness Formulation ($F_{\text{AP+BA}}$)

To avoid the accuracy trap during metaheuristic search while preserving both probability-ranking quality and balanced discrete classification, all primary search stages minimize the unified loss:

$$F_{\text{AP+BA}}(m, u_{\text{imb}}, \theta) = w_{\text{AP}} \cdot \big(1 - \text{AP}_{\text{CV}}\big) + w_{\text{BA}} \cdot \big(1 - \text{BA}_{\text{CV}}\big) + w_{f} \cdot \frac{|m|}{p} \qquad (1)$$

where $\text{AP}_{\text{CV}}$ and $\text{BA}_{\text{CV}}$ denote inner 3-fold stratified out-of-fold Average Precision and Balanced Accuracy on $D_{\text{tr}}$, $|m|$ is the count of active selected features out of $p$ total attributes, and $(w_{\text{AP}}, w_{\text{BA}}, w_{f})$ weights the three terms. In **V3**, weights were initially set to `(0.55, 0.40, 0.05)`; in **Controlled V4** (and all Q1 ablations), weights were locked to **`(0.495, 0.495, 0.01)`**—providing exact symmetry between precision–recall ranking and class-balanced sensitivity/specificity while lowering sparsity penalty from `0.05` to `0.01` to match `Protocol V2.1` and avoid over-pruning dense clinical tables ($p \le 18$).

When decision-threshold calibration is active (either via adaptive group `algorithm_level` slot 1 or V4 validation tie-breaking), thresholds $\tau$ are tuned strictly on CV/validation predictions to maximize $\text{BA}$ without touching $D_{\text{te}}$.

### 3.4. Foundational Remixing Framework (`Protocol V2.1`)

Our first phase (`Protocol V2.1`, spanning Stages `E1A–E5`) established four foundational empirical pillars across six heterogeneous classifiers (`SVM` with RBF kernel, `KNN`, `Random Forest`, `XGBoost`, `CatBoost`, and a heterogeneous `Stacking` ensemble of `RF + SVM + MLP -> Logistic Regression`):
- **Stage E1A (`900` cells, 5 seeds) & Stage E1B (`180` cells, 5 seeds):** Screened five fixed imbalance strategies (`None`, `SMOTE`, `Borderline-SMOTE`, active `Random Undersampling`, and `Adaptive Class Weighting`) and quantified pre-split `SMOTE` leakage vs. clean in-fold `SMOTE`.
- **Stage E2A (`216` cells) & Stage E2B (`180` cells, 80 evals) & Stage E2t (`240` cells):** Tested fitness variants ($F_{\text{Acc}}$, $F_{\text{BA}}$, $F_{\text{AP+BA}}$), resampling order (`FS -> SMOTE` vs. `SMOTE -> FS`), 30 optimizer–classifier pairs (`MA, IBSSA, BSGO, BBA, BMAO`), and four binary transfer functions mapped from continuous search vectors $x_j$:

$$T_{\text{sigmoid}}(x_j) = \frac{1}{1 + e^{-x_j}}, \qquad T_{\text{tanh}}(x_j) = |\tanh(x_j)| \qquad (2)$$

- **Stages E3A, E3B, E3C, E4, E5:** Evaluated `HPO-Only` (`160` evals), `Joint-2 FS+HPO` (`160` evals), 5-seed stability, `Tandem (80+80)` vs. `Joint (160)` architectures, and full-scale Cardio validation. Critically, `Protocol V2.1` revealed that exposing raw resampling hyperparameters directly inside an unguarded joint metaheuristic (`joint_full_imb`) caused `22/81` cells (`27.2%`) to crash from `Borderline-SMOTE` / sampling-strategy infeasibility on near-balanced datasets—motivating the design of **PMG-SGO**.

### 3.5. Proposed PMG-SGO Architecture, Feature-Type Routing, and Controlled V4 Calibration

To solve mixed-paradigm class imbalance co-optimization reliably without sacrificing convergence speed, **PMG-SGO** integrates four synergistic components into a single deterministic optimizer (summarized in **Algorithm 1**):

1. **Four-Group Heterogeneous Pool with Primary & Backup Pairs (Table 2):** Search agents are partitioned equally across $G = 4$ isolated social groups ($n_g = 5$ agents each, $N = 20$ total), representing four distinct imbalance paradigms. Every group encodes a primary operator (`slot 0`) and a complementary backup operator (`slot 1`), each parameterized by four normalized genes $u_{\text{imb}} \in [0, 1]^4$ initialized via Latin Hypercube Sampling (`LHS`).
2. **Feature-Type-Aware Routing & Bounded Feasibility Guards:** Because `BMAO+tanh` feature selection alters the remaining feature set dynamically, selected columns are inspected via `detect_feature_regime()` at every candidate evaluation (`mixed`, `all_numeric`, or `all_categorical`). Oversamplers route automatically between `SMOTE-ENC` [21], `SMOTENC`, `SMOTE`, or `SMOTEN` with adaptive neighbor clamping $k_{\text{eff}} = \min(k, n_{\min}^{\text{fold}} - 1)$. Similarly, `hybrid` ratios (`over_strength`, `final_ratio`) compute feasible meet-in-the-middle target counts clamped within $[n_{\min}^{\text{fold}}, n_{\text{maj}}^{\text{fold}}]$, eliminating sampling crashes completely (`0%` failure rate).
3. **Group-Isolated SGO Search Dynamics:** At each iteration $t$, agents within group $g$ evolve solely among same-paradigm peers—preventing meaningless continuous interpolation across incompatible categorical strategies (e.g., averaging a `Cluster-Under` cluster count with a `Threshold Calibration` cutoff):
   - *Phase 1 (Improving):* $u_i^{\text{new}} = \text{clip}\big(c \cdot u_i + r \odot (u_{g,\text{best}} - u_i)\big)$, with inertia $c = 0.2$ [14].
   - *Phase 2 (Acquiring):* Selecting a random peer $j \neq i$ inside group $g$:
     $$u_i^{\text{new}} = \text{clip}\big(u_i + r_1 \odot \text{dir}_{ij} + r_2 \odot (u_{g,\text{best}} - u_i)\big), \quad \text{where } \text{dir}_{ij} = \begin{cases} u_j - u_i & \text{if } f(u_j) < f(u_i) \\ u_i - u_j & \text{otherwise} \end{cases} \qquad (3)$$
   When `BMAO+tanh` feature selection (`Imb+FS` or `Joint-3`) or `SGO` classifier hyperparameter tuning (`Imb+HPO` or `Joint-3`) is active, continuous feature logits $x_{\text{FS}} \in [-4, 4]^p$ and hyperparameter vectors $x_{\text{HP}} \in [0, 1]^{d_{\text{HP}}}$ co-evolve alongside $u_{\text{imb}}$ under one unified evaluation of $F_{\text{AP+BA}}$.
4. **Integrated *Patience* Switching & Anti-Regression Archive:** For every group $g$, if the group-best fitness does not improve by at least $\epsilon = 0.005$ over $P$ consecutive iterations, PMG-SGO archives the best primary solution in `archive_primary[g]` and switches group $g$ once to its backup operator (`slot 1`), warm-starting any active `x_FS` and `x_HP` vectors while re-initializing `u_imb` via LHS. Final group champion selection compares `archive_primary[g]` against the active population champion (`min` loss), mathematically guaranteeing zero performance regression after switching.

**Table 2.** PMG-SGO four-paradigm class-imbalance pool, primary/backup operator pairings, and bounded 4D parameterization.

| Group ID & Paradigm | Primary Operator (`slot 0`) | Backup Operator (`slot 1`) | Key Parameterized Genes (`u_imb` ∈ `[0, 1]^4`) & Routing Logic |
| :--- | :--- | :--- | :--- |
| **G0: Oversampling** | `smote_enc` [21] | `native_smote_routed` | `sampling_strategy` `[0.25, 1.0]`, `k_neighbors` `[3, 15]`, `assoc_scale` / `m_neighbors`, `safe_ratio_min` / `out_step`; auto-routes `SMOTE-ENC` / `SMOTENC` / `SMOTE` / `SMOTEN` |
| **G1: Undersampling** | `cluster_under` | `fast_iht` [22] | `sampling_strategy` `[0.25, 1.0]`, `n_clusters` `[3, 20]` / base estimator `{LR, DT, ET}`, `selection_mode` `{prop, medoid, boundary}` / `hardness_mix`, `cat_weight` / `cv_folds` |
| **G2: Hybrid** | `smote_enc_cluster` | `smote_enc_gower_enn` | Meet-in-the-middle `over_strength` `[0.05, 0.75]`, `final_ratio` `[0.50, 1.0]`, `k_smote` `[3, 15]`, `n_clusters` / `k_enn` with feasible bounds $[n_{\min}, n_{\text{maj}}]$ |
| **G3: Algorithm-Level** | `adaptive_cost_sensitive` | `threshold_calibration` | `weight_mode` `{none, sqrt_ir, linear_ir}`, `pos_weight_mult` `[0.5, 2.5]`, `max_weight_cap` `[2.0, 15.0]`, `prior_smooth` / `decision_threshold` `[0.20, 0.80]`, `prob_temp` `[0.5, 2.0]` |

**Controlled V4 Regime Calibration (vs. V3):** In `V3`, running `T = 10` full iterations (`~435–437` evaluations) on tiny UCI cohorts (`N_train = 189–212`) introduced overfitting variance (`Gap cvAP - testAP` up to `0.050` on `Imb+FS`), and the `0.05` feature weight pruned useful predictors too aggressively (`5.61` features retained in `V3 Joint-3`). **Controlled V4** corrects both behaviors:
- **Small Datasets** (`Cleveland, Statlog, Hungarian`): capped at **`max_evals = 200`** with aggressive switching patience **`P = 2`**.
- **Large Datasets** (`Cardio, Framingham, BRFSS`): full **`T = 10` iterations** with exploratory patience **`P = 3`**, allowing both `primary` and `backup` operators time to mature on `3,000+` training samples.
- **Equal-Budget Parity Snapshots (`@160`):** Both `V3` and `V4` record snapshots at exact `160` evaluations so architecture efficiency can be compared head-to-head with `V2.1` (`160` evals) without budget bias.

```text
Algorithm 1: Patience-Guided Multi-Group Social Group Optimization (PMG-SGO)
Input : Training fold D_tr, classifier C, mode in {Imb-Only, Imb+FS, Imb+HPO, Joint-3},
        groups G=4, agents/group n_g=5, max iterations T, patience P, weights (w_AP, w_BA, w_f), max_evals
Output: Global champion candidate (m*, imb_op*, u_imb*, hp*) and 4 non-regressive Group Champions

1. Detect dataset feature schema; set active_slot[g] <- 0, switched[g] <- False, patience[g] <- 0, archive[g] <- None for g=0..3
2. Initialize each group g with n_g LHS samples u_imb in [0,1]^4 (plus BMAO x_FS if FS active; SGO x_HP if HPO active)
3. Evaluate initial 20 candidates via inner 3-fold CV in-fold balancing + Feature-Type-Aware Routing -> F_AP+BA
4. Snapshot best_at_160 when cumulative evaluations == 160
5. For t = 1 to T (while n_evals < max_evals):
     a. Improving Phase: For each group g independently, update active components toward g_best[g] (SGO c=0.2; BMAO for x_FS);
        evaluate batch; retain strict improvements (respecting max_evals).
     b. Acquiring Phase: For each agent i in group g, sample same-group peer j != i; move via Eq. (3) toward better peer & g_best[g];
        evaluate batch; retain strict improvements.
     c. Patience Check & Anti-Regression Switching:
        For each group g:
          If min_fit(group[g]) improved by >= 0.005: patience[g] <- 0
          Else: patience[g] <- patience[g] + 1
          If (not switched[g]) and (patience[g] >= P):
            archive[g] <- deep_copy(best(group[g]))        // Preserve primary champion against regression
            switched[g] <- True; active_slot[g] <- 1         // Switch to backup operator inside paradigm g
            Warm-start (x_FS, x_HP) from archive[g]; re-initialize u_imb via LHS(n_g, 4); evaluate batch
6. For each group g: champ[g] <- argmin_{c in {archive[g], best(group[g])}} F(c)
7. Return global_champion <- argmin_g F(champ[g]), best_at_160, and all champ[g].
```

### 3.6. Faithful 4-Paper Replication and Causal Ablation Suite (`3 Seeds`)

To compare against state-of-the-art CVD literature strictly without leakage bias, all seven classifier models spanning the four recent Q1 papers [7]–[10] were re-implemented verbatim inside our clean 70/15/15 environment across **3 seeds (`42, 52, 62`, totaling 126 benchmark runs)**, as detailed in Table 3. Crucially, each paper is treated as an **individual standalone competitor (never merged into a synthetic pooled baseline)** by pairing our single strongest 3-seed configuration (**`PMG-SGO V4 Imb+HPO Stacking`**, highest 3-seed composite `0.5*AP + 0.5*BA = 0.7326`) directly against each paper's best representative: `Paper1_BEE_CatBoost`, `Paper2_MA_SVM` (top performer among Paper 2's SVM/RF/KNN), `Paper3_IBSSA_Stack`, and `Paper4_SGO_RF` (highest Paper 4 BA/Recall/MCC; with `Paper4_SGO_XGB` also retained as an explicit secondary variant).

**Table 3.** Specifications of the faithful leakage-free replications of four prior Q1 CVD studies (`3 seeds: 42, 52, 62`, `126` runs) and causal fitness-swap variants.

| Benchmark ID | Reference Study | Matched Classifier | Exact Search Task & Budget | Original Fitness | Imbalance Handling |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`Paper1_BEE_CatBoost`** | Sen & Bhattacharya (2025, *Sci. Rep.*) [10] | `cat` | HPO (Bees Algorithm, 5D CatBoost, `160` evals) | `LogLoss` *(Cross-Entropy)* | In-fold `RandomOverSampler` |
| **`Paper2_MA_SVM`** | Deepika & Bharathi (2026, *BSPC*) [7] | `svm` | FS (`MA+Sigmoid`, `160` evals) + Table 8 `GridSearchCV` | `Pure Accuracy` | `None` |
| `Paper2_MA_RF` / `KNN` *(sec.)* | Deepika & Bharathi (2026, *BSPC*) [7] | `rf` / `knn` | FS (`MA+Sigmoid`, `160` evals) + `RandomizedSearchCV` / `k=5` | `Pure Accuracy` | `None` |
| **`Paper3_IBSSA_Stack`** | Sowmiya et al. (2025, *CBM*) [8] | `stack` | FS (`IBSSA-OBL-GWO`, `n_salps=13, T=30`, `KNN k=5`) + Fixed Stacking | `0.99*(1-Acc) + 0.01*(|m|/p)` | `None` |
| **`Paper4_SGO_RF`** *(+ `SGO_XGB`)* | Naik et al. (2025, *Sci. Rep.*) [9] | `rf` / `xgb` | HPO (Standard SGO, 8D RF / 9D XGB, `160` evals) | `Pure Accuracy` | `None` |

To isolate *why* our pipeline improves clinical sensitivity and test whether `PMG-SGO`'s multi-group architecture genuinely drives optimization performance, we constructed two additional **3-seed (`42, 52, 62`) causal experiments**:

- **Causal Ablation I — Pure `Imb-Only` Optimizer Benchmark (`162` runs):** Compares **`PMG-SGO`** (*Multi-Group + Patience*) vs. **`Standard SGO`** (*Single-Group*, flat 6D encoding in `[0, 1]^6`) vs. **`Optuna (Multivariate TPE)`** [23], [24] (native conditional categorical–continuous tree Parzen estimator, `n_startup_trials=20`) on the **exact same 8-method imbalance space**, default classifier hyperparameters (`cat, svm, stack`), all features active, identical $F_{\text{AP+BA}}$ weights `(0.495, 0.495, 0.01)`, and exact hard budget **`max_evals = 200`** across all 6 datasets.
- **Causal Ablation II — *Fitness-Swap* on 4 Reference Papers (`72` runs):** Re-executes `Paper1_BEE_CatBoost`, `Paper2_MA_SVM`, `Paper3_IBSSA_Stack`, and `Paper4_SGO_RF` across all 6 datasets and 3 seeds keeping their **exact original algorithms, search bounds, and imbalance settings**, replacing *only* their original fitness objective (and Paper 2's GridSearch scorer) with $F_{\text{AP+BA}}$. This cleanly decomposes total clinical gain into $\Delta_{\text{Fitness}} = \text{Swap} - \text{Original}$ and $\Delta_{\text{Imb+Calib}} = \text{Our Best} - \text{Swap}$.

### 3.7. Statistical Validation and Explainability Protocol

All multi-model comparisons employ the non-parametric Friedman test across exact `(dataset, classifier, seed)` or `(dataset, seed)` blocks, Nemenyi Critical Difference (`CD`) post-hoc ranking [16], and two-sided Wilcoxon signed-rank tests with Holm–Bonferroni multiplicity adjustment ($\alpha = 0.05$) [17]. Global clinical feature importance is audited via `SHAP` (`TreeExplainer` for tree ensembles and model-agnostic `KernelExplainer` / linear surrogates for SVM/Stacking) [18], complemented by local `LIME` instance explanations [19] contrasting correctly detected CVD cases (`TP`) against missed cases (`FN`).

---

## 4. Experimental Results

### 4.1. Phase I (`Protocol V2.1`): Imbalance Recovery, Leakage Inflation, Fitness, and Transfer Selection

Stage `E1A` (`900` cells across 5 seeds) and Stage `E1B` (`180` cells) establish why unmitigated pipelines fail and why literature claims must be audited before comparison (**Table 4**, **Fig. 1**). Without class balancing (`None`), mean test recall collapses to `0.041` on BRFSS (`8.08%` positive) and `0.060` on Framingham (`15.19%` positive). Adaptive in-fold balancing raises recall across the three imbalanced cohorts by **2.44×** (`+0.426`, $p_{\text{Holm}} < 0.001$; reaching `0.743` on BRFSS via active undersampling and `0.531` on Framingham via adaptive class weighting) while lifting `BA` by `+0.113` ($p_{\text{Holm}} = 0.001$) and preserving stability (`0.70–0.90` recall) on balanced datasets. Simultaneously, Stage `E1B` reveals the severe distortion introduced by pre-split `SMOTE`: leaking synthetic neighbors before data splitting artificially inflates `AP` from a realistic `0.434` to an illusory `0.924` (**`+0.490` inflation**, $p_{\text{Holm}} < 0.001$), `F1` by `+0.394`, `MCC` by `+0.380`, `Recall` by `+0.276`, and `BA` by `+0.171`.

**Table 4.** Phase I imbalance screening across six cohorts (`Stage E1A`, `900` cells, 5 seeds) and pre-split SMOTE leakage inflation audit (`Stage E1B`, `n = 90` matched pairs).

| Stage & Strategy / Comparison | BRFSS (8.1%) | Fram. (15.2%) | Hung. (36.2%) | Cardio (50.8%) | Clev. (45.9%) | Stat. (44.4%) | 6-DS Mean (Rec / BA) | Leakage Audit Δ (`Pre - Clean`) | $p_{\text{Holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **E1A: None (Baseline)** | 0.041 | 0.060 | 0.788 | 0.705 | 0.898 | 0.859 | 0.558 / 0.722 | — | — |
| **E1A: SMOTE (in-fold)** | 0.402 | 0.351 | 0.804 | 0.705 | 0.898 | 0.859 | 0.670 / 0.755 | — | — |
| **E1A: Borderline-SMOTE (in-fold)** | 0.412 | 0.354 | 0.840 | 0.705 | 0.898 | 0.859 | 0.678 / 0.757 | — | — |
| **E1A: Active Undersampling** | **0.743** | 0.489 | 0.831 | 0.704 | **0.903** | 0.859 | 0.755 / 0.774 | — | — |
| **E1A: Adaptive Class-Weight** | 0.689 | **0.531** | **0.883** | 0.698 | 0.900 | **0.865** | **0.761 / 0.775** | Adaptive vs. None (`Imb`): Rec `+0.426`, BA `+0.113` | **`<0.001`** / `0.001` |
| **E1B: Clean vs. Pre-Split SMOTE** | *(3 Imb. DS)* | — | — | — | — | — | Clean AP `0.434` vs. Leaky `0.924` | AP **`+0.490`**, F1 `+0.394`, MCC `+0.380`, Rec `+0.276` | **`<0.001`** *(all 5)* |

![Fig. 1. Phase I imbalance recovery across five in-fold balancing strategies (Stage E1A) and quantification of pre-split SMOTE leakage inflation across all primary metrics (Stage E1B).](figures/fig1_imbalance_and_leakage.png)

In feature-selection design (`Stage E2A, E2B, E2t`, summarized in **Table 5**), replacing accuracy-based wrapper fitness ($F_{\text{Acc}}$) with $F_{\text{AP+BA}}$ causally increases recall by `+0.071` overall (`+0.108` on `BMAO`, $p_{\text{Holm}} = 0.002$), `AP` by `+0.034` ($p_{\text{Holm}} < 0.001$), `BA` by `+0.023` ($p_{\text{Holm}} = 0.017$), and `F1` by `+0.032`, while surpassing BA-only fitness ($F_{\text{BA}}$) on `AP` (`+0.018`, $p_{\text{Holm}} = 0.042$). Reversing resampling order (`FS -> SMOTE` vs. `SMOTE -> FS`) has no significant impact ($p_{\text{Holm}} \ge 0.301$), and across transfer functions (`Stage E2t`, `240` cells), `tanh` yields the top sensitivity (`Recall 0.787`, `BA 0.791`, `AP 0.719`), establishing `BMAO+tanh` as the fixed FS engine for `V3` and `V4`. Notably, exploratory `E4` also revealed that unguarded joint resampling (`joint_full_imb`) crashed in `22/81` cells (`27.2%`) on near-balanced cohorts—the exact failure resolved by PMG-SGO.

**Table 5.** Summary of Protocol V2.1 wrapper fitness ablation (`E2A`), transfer function ablation (`E2t`), and 5-seed multi-seed baselines (`E3C`).

| Experiment & Contrast / Variant | Scope | Metric / Summary | Mean A / Score | Mean B / Comp. | Δ / Note | $p_{\text{Holm}}$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `E2A`: $F_{\text{AP+BA}}$ vs. $F_{\text{Acc}}$ (`BMAO`) | `n = 27` | Test Recall | `0.520` | `0.412` | **`+0.108`** | **`0.002`** |
| `E2A`: $F_{\text{AP+BA}}$ vs. $F_{\text{Acc}}$ (`Pooled`) | `n = 54` | Test AP / BA / Recall | `0.481 / 0.695 / 0.523` | `0.447 / 0.672 / 0.452` | **`+0.034 / +0.023 / +0.071`** | **`<0.001`** / `0.017` |
| `E2A`: $F_{\text{AP+BA}}$ vs. $F_{\text{BA}}$ (`Pooled`) | `n = 54` | Test AP | `0.481` | `0.463` | **`+0.018`** | **`0.042`** |
| `E2A`: `FS -> SMOTE` vs. `SMOTE -> FS` | `n = 54` | Test Recall / AP | `0.527 / 0.484` | `0.520 / 0.478` | `+0.007 / +0.006` | `0.349` *(NS)* |
| `E2t`: Binary Transfer Functions (`240` cells) | 4 DS × 3 Clf × 5 Opt | `tanh` vs. `vshape` / `step` / `sigmoid` | Rec **`0.787`**, BA **`0.791`** | `0.783 / 0.770 / 0.754` | Top sensitivity & BA | — |
| `E3C`: `BSGO+Stacking` / `BMAO+SVM` (`5 seeds`) | 6 DS × 5 Seeds | Top V2.1 Joint-2 Leaders | AP **`0.679 ± 0.021`** | BMAO+SVM Rec **`0.806 ± 0.029`** | BMAO > MA (`+0.031` AP) | — |

### 4.2. Phase II (`V3` → `Controlled V4`): Regime-Stratified Factorial Ablation and Zero-Crash Reliability

Following strict regime stratification (`Data Balance` vs. `Data Imbalance`) across all 11 ablation stages (`36` cells/stage = `18` Balance + `18` Imbalance at `seed=42`, summarized in **Table 6** and **Fig. 2**), every `PMG-SGO` stage achieved **`0%` execution failure (`0/288` crashed cells across V3 and V4)** compared to `27.2%` infeasibility in `V2.1 joint_full_imb`.

- **Controlled V4 Corrections Over V3 (Table 7, Fig. 3):** Transitioning from `V3` (`T=10` everywhere, `(0.55, 0.40, 0.05)`) to `Controlled V4` (`200` eval / `P=2` on Small datasets, `T=10` / `P=3` on Large datasets, symmetric weights `(0.495, 0.495, 0.01)`) improved `Joint-3` across both small (`+0.0136` AP, `+0.0191` BA) and large (`+0.0142` AP, `+0.0148` BA; $p_{\text{Holm}} = 0.0485$ on Data Imbalance) cohorts while sharply shrinking overfitting (`Gap cvAP - testAP` on Small Joint-3 fell 3-fold from `0.0308` to `0.0100`, and on Small `Imb+HPO` from `0.0114` to `-0.0011`). Feature retention in `Joint-3` recovered from over-compressed `5.61` features (`V3` Balance) to `8.39` features (`32.6%` reduction in Balance; `36.7%` reduction in Imbalance).
- **Stage-by-Stage Trade-Off (`Imb-Only` vs. `Imb+FS` vs. `Imb+HPO` vs. `Joint-3`):** On **Data Balance**, Friedman tests show highly significant differences across the 11 methods (`AP` $p < 0.0001$, `BA` $p = 0.0005$, `F1` $p = 0.0004$, `MCC` $p = 0.0005$); **`V4_Imb_HPO`** achieves the top overall `AP` (`0.8490`, Nemenyi rank `3.89`), `Precision` (`0.8203`), and `Specificity` (`0.8384`, significantly exceeding `V4_Joint3`, $p_{\text{Holm}} = 0.0228$), and significantly beats `V3_Imb_FS`, `V4_Imb_FS`, `V3_Joint3`, and `V2.1_FS_only` on `AP` ($p_{\text{Holm}} \le 0.0392$). Notably, dropping HPO (`Imb+FS`) degrades `BA` (`0.7869` Balance; `0.7194` Imbalance) because pruning already compact clinical attributes without retuning classifier capacity weakens margin fit. Conversely, on **Data Imbalance**, **`V4_Joint3`** delivers the highest single-seed `BA` (`0.7429`, top Nemenyi rank `4.42`), `AP` (`0.4925`), and `Recall` (`0.7494` vs. `V4_Imb_HPO` `0.4924 AP`, `0.7397 BA`, `0.7550 Recall`) while pruning `36.7%` of features.
- **Equal-Budget `@160` Parity & 4-Group Patience Dynamics (Table 8, Fig. 4):** At an exact `160`-evaluation budget, `V4` runs `3.6×–3.9×` faster than `V2.1` on Balanced datasets (`39.3–44.4 s` vs. `154.3–165.9 s`) and `1.5×–2.2×` faster on Imbalanced datasets (`85.3–123.4 s` vs. `183.4–189.9 s`), while extending full `T=10` on Large datasets lifts `V4_Joint3` Imbalance `BA` from `0.7190` (`@160`) to `0.7429` (`Full`) and `Recall` from `0.6851` to `0.7494`. Across the 4 groups in `V4_Joint3`, **100% of paradigms contribute winning solutions**, led by `adaptive_cost_sensitive` (6/18 Balance, 6/18 Imbalance), `fast_iht` (3/18 Balance, 7/18 Imbalance), `smote_enc` (3/18 Balance, 1/18 Imbalance), and `hybrid` (4/18 Balance, 3/18 Imbalance), with backup switching accounting for `60` of `144` group champions and `primary_archive` preventing regression on `18` additional switches.

**Table 6.** Regime-stratified $2^3$ ablation across V2.1 baselines, PMG-SGO V3, and Controlled PMG-SGO V4 (`18` cells per regime at `seed = 42`; `0%` crash rate across all 288 V3/V4 cells).

| Regime Group | Method | AP | BA | Recall | Specificity | Precision | F1 | MCC | Avg Feat (`Red %`) | Gap `cvAP - testAP` | Avg Evals |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Data Balance** *(Clev/Stat/Card)* | `V2.1_FS_only` | 0.8153 | 0.8085 | 0.8076 | 0.8095 | 0.7893 | 0.7966 | 0.6165 | 7.11 (42.9%) | 0.0316 | 80.0 |
| Data Balance | `V2.1_HPO_only` | 0.8450 | **0.8329** | **0.8360** | 0.8298 | 0.8139 | **0.8228** | **0.6652** | 12.33 (0.0%) | 0.0123 | 160.0 |
| Data Balance | `V2.1_Joint2_FS_HPO` | 0.8412 | 0.8132 | 0.8177 | 0.8087 | 0.7923 | 0.8024 | 0.6264 | 7.83 (37.4%) | 0.0166 | 160.0 |
| Data Balance | `V3_Imb_only` | 0.8316 | 0.8136 | 0.8115 | 0.8157 | 0.7978 | 0.8027 | 0.6277 | 12.33 (0.0%) | 0.0099 | 435.3 |
| Data Balance | `V3_Imb_FS` | 0.7966 | 0.7774 | 0.8061 | 0.7488 | 0.7433 | 0.7701 | 0.5557 | 5.61 (55.7%) | 0.0500 | 435.8 |
| Data Balance | `V3_Imb_HPO` | 0.8470 | 0.8214 | 0.8215 | 0.8213 | 0.8035 | 0.8109 | 0.6418 | 12.33 (0.0%) | 0.0075 | 436.7 |
| Data Balance | `V3_Joint3` | 0.8202 | 0.8031 | 0.8163 | 0.7899 | 0.7762 | 0.7923 | 0.6071 | 5.61 (55.4%) | 0.0333 | 436.1 |
| Data Balance | `V4_Imb_only` | 0.8254 | 0.8187 | 0.8136 | 0.8237 | 0.8057 | 0.8082 | 0.6372 | 12.33 (0.0%) | 0.0131 | 278.3 |
| Data Balance | `V4_Imb_FS` | 0.8107 | 0.7869 | 0.8066 | 0.7672 | 0.7580 | 0.7797 | 0.5732 | 7.50 (39.6%) | 0.0393 | 278.9 |
| Data Balance | **`V4_Imb_HPO`** | **0.8490** | 0.8271 | 0.8159 | **0.8384** | **0.8203** | 0.8169 | 0.6546 | 12.33 (0.0%) | **0.0041** | 278.3 |
| Data Balance | `V4_Joint3` | 0.8330 | 0.8152 | 0.8333 | 0.7971 | 0.7843 | 0.8065 | 0.6290 | 8.39 (32.6%) | 0.0194 | 279.2 |
| **Data Imbalance** *(Hung/Fram/BRFSS)* | `V2.1_FS_only` | 0.4697 | 0.7199 | 0.7101 | 0.7296 | 0.3679 | 0.4645 | 0.3510 | 8.44 (44.7%) | 0.0003 | 80.0 |
| Data Imbalance | `V2.1_HPO_only` | 0.4871 | 0.7417 | 0.7167 | 0.7667 | **0.4006** | **0.4895** | **0.3917** | 15.33 (0.0%) | -0.0114 | 160.0 |
| Data Imbalance | `V2.1_Joint2_FS_HPO` | 0.4814 | 0.7321 | 0.7252 | 0.7390 | 0.3798 | 0.4762 | 0.3705 | 9.06 (40.7%) | 0.0029 | 160.0 |
| Data Imbalance | `V3_Imb_only` | 0.4640 | 0.7293 | 0.7470 | 0.7116 | 0.3618 | 0.4738 | 0.3665 | 15.33 (0.0%) | 0.0038 | 437.2 |
| Data Imbalance | `V3_Imb_FS` | 0.4713 | 0.7249 | 0.6784 | **0.7714** | 0.3989 | 0.4747 | 0.3701 | 7.17 (52.9%) | -0.0035 | 436.9 |
| Data Imbalance | `V3_Imb_HPO` | 0.4808 | 0.7339 | 0.7488 | 0.7189 | 0.3661 | 0.4742 | 0.3714 | 15.33 (0.0%) | 0.0005 | 436.1 |
| Data Imbalance | `V3_Joint3` | 0.4776 | 0.7211 | 0.7045 | 0.7377 | 0.3810 | 0.4638 | 0.3542 | 8.50 (43.6%) | 0.0048 | 436.1 |
| Data Imbalance | `V4_Imb_only` | 0.4702 | 0.7406 | 0.7326 | 0.7486 | 0.3893 | 0.4847 | 0.3876 | 15.33 (0.0%) | -0.0061 | 357.8 |
| Data Imbalance | `V4_Imb_FS` | 0.4799 | 0.7194 | 0.6870 | 0.7517 | 0.3830 | 0.4645 | 0.3514 | 8.83 (42.4%) | -0.0110 | 356.7 |
| Data Imbalance | **`V4_Imb_HPO`** | 0.4924 | 0.7397 | **0.7550** | 0.7244 | 0.3823 | 0.4774 | 0.3791 | 15.33 (0.0%) | -0.0165 | 357.2 |
| Data Imbalance | **`V4_Joint3`** | **0.4925** | **0.7429** | 0.7494 | 0.7364 | 0.3874 | 0.4844 | 0.3871 | 9.67 (36.7%) | -0.0115 | 357.8 |

**Table 7.** Controlled diagnostic comparison from V3 to V4 stratified by dataset size group (`Small: 200 eval, P=2` vs. `Large: T=10, P=3`).

| Stage | Dataset Size Group | V3 AP → V4 AP (`Δ AP`) | V3 BA → V4 BA (`Δ BA`) | V3 GapAP → V4 GapAP | V3 Feat → V4 Feat |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Imb-Only` | Small (`200eval` vs. `430`) | `0.8417 → 0.8416` (`-0.0001`) | `0.8413 → 0.8571` (`+0.0158`) | `0.0185 → 0.0122` | `13.00 → 13.00` |
| `Imb-Only` | Large (`T=10`, `w_f 0.01 vs 0.05`) | `0.4538 → 0.4540` (`+0.0002`) | `0.7016 → 0.7022` (`+0.0006`) | `-0.0047 → -0.0052` | `14.67 → 14.67` |
| `Imb+FS` | Small (`200eval` vs. `430`) | `0.8280 → 0.8399` (`+0.0119`) | `0.8166 → 0.8127` (`-0.0039`) | `0.0402 → 0.0270` | `7.06 → 8.11` |
| `Imb+FS` | Large (`T=10`, `w_f 0.01 vs 0.05`) | `0.4398 → 0.4507` (`+0.0108`) | `0.6857 → 0.6936` (`+0.0079`) | `0.0062 → 0.0013` | `5.72 → 8.22` |
| `Imb+HPO` | Small (`200eval` vs. `430`) | `0.8616 → 0.8698` (`+0.0083`) | `0.8515 → 0.8566` (`+0.0051`) | `0.0114 → -0.0011` | `13.00 → 13.00` |
| `Imb+HPO` | Large (`T=10`, `w_f 0.01 vs 0.05`) | `0.4662 → 0.4715` (`+0.0054`) | `0.7038 → 0.7102` (`+0.0065`) | `-0.0034 → -0.0112` | `14.67 → 14.67` |
| **`Joint-3`** | Small (`200eval` vs. `430`) | `0.8477 → 0.8613` (**`+0.0136`**) | `0.8280 → 0.8470` (**`+0.0191`**) | **`0.0308 → 0.0100`** | `7.50 → 9.28` |
| **`Joint-3`** | Large (`T=10`, `w_f 0.01 vs 0.05`) | `0.4501 → 0.4643` (**`+0.0142`**) | `0.6962 → 0.7110` (**`+0.0148`**) | `0.0072 → -0.0020` | `6.61 → 8.78` |

**Table 8.** Equal-budget (`@160` evaluations) vs. Full V4 execution and distribution of winning PMG-SGO paradigms (`V4 Joint-3`).

| Regime | Stage (`Budget`) | Avg Evals | AP | BA | Recall | F1 | MCC | Avg Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Balance | `V2.1_Joint2_FS_HPO (160)` | 160.0 | 0.8412 | 0.8132 | 0.8177 | 0.8024 | 0.6264 | 165.9 |
| Balance | `V4_Imb_HPO (@160)` / `(Full)` | 160 / 278.3 | 0.8499 / 0.8490 | 0.8236 / **0.8271** | 0.8130 / 0.8159 | 0.8131 / **0.8169** | 0.6477 / **0.6546** | **44.4** |
| Balance | `V4_Joint3 (@160)` / `(Full)` | 160 / 279.2 | 0.8327 / 0.8330 | 0.8146 / 0.8152 | 0.8270 / **0.8333** | 0.8048 / 0.8065 | 0.6278 / 0.6290 | **39.3** |
| Imbalance | `V2.1_Joint2_FS_HPO (160)` | 160.0 | 0.4814 | 0.7321 | 0.7252 | 0.4762 | 0.3705 | 183.4 |
| Imbalance | `V4_Imb_HPO (@160)` / `(Full)` | 160 / 357.2 | 0.4892 / **0.4924** | 0.7328 / 0.7397 | 0.7156 / **0.7550** | 0.4741 / 0.4774 | 0.3717 / 0.3791 | **123.4** |
| Imbalance | `V4_Joint3 (@160)` / `(Full)` | 160 / 357.8 | 0.4775 / **0.4925** | 0.7190 / **0.7429** | 0.6851 / 0.7494 | 0.4647 / **0.4844** | 0.3539 / **0.3871** | **85.3** |

![Fig. 2. Stratified performance comparison across V2.1 baselines, PMG-SGO V3, and Controlled V4 separated strictly by Data Balance and Data Imbalance regimes.](figures_paper_v2/fig1_paper_balance_vs_imbalance.png)

![Fig. 3. Controlled diagnostic shift from V3 to V4 across Small (200-eval cap) and Large (T=10, w_f=0.01) dataset regimes, showing improved accuracy and reduced CV-to-test overfitting.](figures_paper_v2/fig2_paper_v3_vs_v4_controlled_gap.png)

![Fig. 4. Winning PMG-SGO paradigm counts across Balance vs. Imbalance cohorts alongside patience backup switching and anti-regression archive recovery.](figures_paper_v2/fig4_paper_pmgsgo_4groups_patience.png)

### 4.3. Multi-Seed Stochastic Stability (`Seeds 42, 52, 62`) Across Balance and Imbalance

Multi-seed evaluation across the three diverse anchor classifiers (`cat, stack, svm`) over all six datasets (`54` runs per V3/V4 stage, **Table 9**, **Fig. 5**) confirms high seed-to-seed consistency. Overall across all 6 cohorts, **`V4_PMG_SGO_ImbHPO`** leads every multi-seed metric with the lowest stochastic variance (`AP 0.6755 ± 0.0166`, `BA 0.7831 ± 0.0154`, `Recall 0.7917 ± 0.0445`, `F1 0.6495`, `MCC 0.5163`). On **Data Balance** (`n = 27` runs), **`V4_PMG_SGO_ImbHPO`** elevates `BA` (`0.8253 ± 0.0159` vs. `V3 Joint-3 0.7970 ± 0.0242`), `AP` (`0.8512 ± 0.0134`), `F1` (`0.8166`), and `MCC` (`0.6509`), while `V4_Joint3` significantly outperforms `V3_Joint3` across `AP` (`+0.0253`, $p_{\text{Holm}} = 0.0088$), `BA` (`+0.0468`, $p_{\text{Holm}} = 0.0029$), `F1` ($p_{\text{Holm}} = 0.0029$), and `MCC` ($p_{\text{Holm}} = 0.0029$) on matched blocks. On **Data Imbalance** (`n = 27` runs), **`V4_PMG_SGO_ImbHPO`** attains the top imbalanced profile (`AP 0.4998 ± 0.0198`, `BA 0.7409 ± 0.0148`, `Recall 0.7535 ± 0.0618`, `MCC 0.3817`). Among individual 3-seed `(stage, classifier)` pairs, **`V4_Imb_HPO (Stacking)`** achieves the highest overall composite score (`0.5*AP + 0.5*BA = 0.7326`, with `AP 0.6752`, `BA 0.7901`, `Recall_Pos 0.7910`, `Recall_Neg 0.7891`, `F1 0.6564`, `MCC 0.5303`) and is therefore selected as our single canonical champion (`Our Best`) for non-pooled comparisons against prior papers.

**Table 9.** Multi-seed stochastic stability (`seeds 42, 52, 62`, within-dataset `Mean ± SD`) across `cat, stack, svm` separated by Data Balance, Data Imbalance, and Overall.

| Regime | Configuration | N Cells | AP Mean ± SD | BA Mean ± SD | Recall Mean ± SD | F1 Mean | MCC Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Data Balance** | `V2.1_BMAO_Joint2` *(avail.)* | 11 | `0.8475 ± 0.0285` | `0.7922 ± 0.0225` | `0.8033 ± 0.0244` | `0.7827` | `0.5843` |
| Data Balance | `V3_PMG_SGO_Joint3` | 27 | `0.8291 ± 0.0187` | `0.7970 ± 0.0242` | `0.8092 ± 0.0529` | `0.7843` | `0.5952` |
| Data Balance | **`V4_PMG_SGO_ImbHPO`** | 27 | **`0.8512 ± 0.0134`** | **`0.8253 ± 0.0159`** | **`0.8300 ± 0.0272`** | **`0.8166`** | **`0.6509`** |
| Data Balance | `V4_PMG_SGO_Joint3` | 27 | `0.8382 ± 0.0151` | `0.8171 ± 0.0271` | `0.8265 ± 0.0374` | `0.8074` | `0.6336` |
| **Data Imbalance** | `V2.1_BMAO_Joint2` *(avail.)* | 10 | `0.4528 ± 0.0192` | `0.7216 ± 0.0158` | `0.7455 ± 0.0270` | `0.4509` | `0.3419` |
| Data Imbalance | `V3_PMG_SGO_Joint3` | 27 | `0.4901 ± 0.0243` | `0.7315 ± 0.0131` | `0.7191 ± 0.0612` | `0.4816` | `0.3759` |
| Data Imbalance | **`V4_PMG_SGO_ImbHPO`** | 27 | **`0.4998 ± 0.0198`** | **`0.7409 ± 0.0148`** | **`0.7535 ± 0.0618`** | **`0.4824`** | **`0.3817`** |
| Data Imbalance | `V4_PMG_SGO_Joint3` | 27 | `0.4956 ± 0.0213` | `0.7323 ± 0.0263` | `0.7534 ± 0.0630` | `0.4741` | `0.3685` |
| **Overall (6 DS)** | **`V4_PMG_SGO_ImbHPO`** | **54** | **`0.6755 ± 0.0166`** | **`0.7831 ± 0.0154`** | **`0.7917 ± 0.0445`** | **`0.6495`** | **`0.5163`** |
| Overall (6 DS) | `V4_PMG_SGO_Joint3` | 54 | `0.6669 ± 0.0182` | `0.7747 ± 0.0267` | `0.7899 ± 0.0502` | `0.6407` | `0.5010` |
| Overall (6 DS) | `V3_PMG_SGO_Joint3` | 54 | `0.6596 ± 0.0215` | `0.7642 ± 0.0187` | `0.7641 ± 0.0571` | `0.6329` | `0.4856` |

![Fig. 5. Three-seed stability comparison across V2.1 Joint-2, V3 Joint-3, V4 Imb+HPO, and V4 Joint-3 stratified into Balance and Imbalance cohorts.](figures_paper_v2/fig5_paper_multiseed_stability.png)

### 4.4. Individual Non-Pooled Comparison Against Four Replicated Q1 Papers and Confusion Matrix Audit

Under exact 3-seed (`42, 52, 62`) leakage-free parity (**Table 10**, **Fig. 6**), comparing our canonical champion **`Our Best: PMG-SGO V4 Imb+HPO (Stacking)`** one-to-one against each of the four reference studies reveals striking empirical divergence once pre-split leakage is removed:

- **Omnibus Friedman 5-Way & Nemenyi Ranks:** Significant across all 6 metrics on **All 6 DS** (`n=18, k=5`: AP $p < 0.0001$, BA $p < 0.0001$, Recall_Pos $p = 0.0002$, Specificity $p = 0.0278$, F1 $p < 0.0001$, MCC $p = 0.0002$) and on **Data Imbalance** (`n=9, k=5`: AP $p = 0.0009$, BA $p = 0.0004$, Recall_Pos $p < 0.0001$, MCC $p = 0.0091$). `Our Best` secures **Nemenyi Rank #1** across **All 6 DS** (`AP 2.28`, `BA 1.75`, `Recall_Pos 2.00`; `CD = 1.438`) and **Data Imbalance** (`AP 2.11`, `BA 1.39`, `Recall_Pos 1.33`; `CD = 2.033`).
- **vs. Paper 1 (`BEE-CatBoost`, Sen & Bhattacharya 2025 [10]):** Despite using in-fold `RandomOverSampler`, `LogLoss` optimization without threshold calibration misses half of positive imbalanced patients (`Recall_Pos 0.5079`). `Our Best` outperforms Paper 1 significantly on **All 6 DS** (`BA +0.0405`, $p_{\text{Holm}} = 0.0130$; `Recall_Pos +12.4%`, $p_{\text{Holm}} = 0.0328$) and **Data Imbalance** (`BA +0.0619`, $p_{\text{Holm}} = 0.0312$; `Recall_Pos +25.7%`, $p_{\text{Holm}} = 0.0312$).
- **vs. Paper 2 (`MA-SVM`, Deepika & Bharathi 2026 [7]):** On **Data Balance**, `MA-SVM` matches our `AP` (`0.8519` vs. `0.8520`, $p = 0.9102$). On **Data Imbalance**, however, `MA-SVM` collapses to `Recall_Pos = 0.2454` (`BA = 0.6060`), trailing `Our Best` by **`-51.9%` Recall_Pos** ($p_{\text{Holm}} = 0.0156$) and `-0.1441` BA ($p_{\text{Holm}} = 0.0156$). Secondary variants `MA-RF` (`RecPos 0.2766`) and `MA-KNN` (`0.2979`) fail identically.
- **vs. Paper 3 (`IBSSA-Stack`, Sowmiya et al. 2025 [8]):** Despite employing a heavy Stacking architecture, without resampling or imbalance-aware FS fitness Paper 3 trails significantly across **every stratum**—even on **Data Balance** (`AP 0.7616` vs. `0.8520`, $p_{\text{Holm}} = 0.0156$; `BA 0.7949` vs. `0.8300`, $p_{\text{Holm}} = 0.0312$) and catastrophically on **Data Imbalance** (`Recall_Pos 0.2014`, `-56.3%` below us, $p_{\text{Holm}} = 0.0156$).
- **vs. Paper 4 (`SGO-RF` & `SGO-XGB`, Naik et al. 2025 [9]):** A particularly telling result: Standard `SGO-XGB` matches our ranking `AP` (`0.6776` vs. `0.6752` overall, $p = 0.9323$; `0.5000` vs. `0.4983` imbalanced, $p = 1.000$), confirming that XGBoost ranks risk probabilities well. Yet because both `SGO-RF` and `SGO-XGB` optimize pure accuracy without imbalance handling, their classification thresholds collapse on imbalanced cohorts (`Recall_Pos 0.2986` for `SGO-RF`; `0.2546` for `SGO-XGB`), losing significantly to `Our Best` in **All 6 DS** (`BA +0.0667`, $p_{\text{Holm}} = 0.0130$; `Recall_Pos +23.7%`, $p_{\text{Holm}} = 0.0193$) and **Data Imbalance** (`BA +0.1193`, $p_{\text{Holm}} = 0.0312$; `Recall_Pos +46.6%`, $p_{\text{Holm}} = 0.0312$).

**Table 10.** Individual non-pooled comparison of `Our Best (PMG-SGO V4 Imb+HPO Stacking)` against each replicated Q1 paper across three strata (`3 seeds: 42, 52, 62`, `Mean ± Within-Dataset SD`), with Wilcoxon–Holm significance indicated relative to `Our Best`.

| Stratum (`N`) | Model (`Clf` / Variant) | AP (`± SD`) | BA (`± SD`) | Recall_Pos (`± SD`) | Recall_Neg (`± SD`) | F1 | MCC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 6 DS** (`18`) | **`Our_Best_V4_ImbHPO_Stack`** | `0.6752 ± 0.016` | **`0.7901 ± 0.012`** | **`0.7910 ± 0.039`** | `0.7891 ± 0.036` | **`0.6564`** | **`0.5303`** |
| All 6 DS (`18`) | `Paper1_Sen2025` (`BEE-Cat`) | `0.6613 ± 0.013` | `0.7495 ± 0.022`* | `0.6667 ± 0.038`* | `0.8324 ± 0.018` | `0.6374` | `0.4965` |
| All 6 DS (`18`) | `Paper2_Deepika2026` (`MA-SVM`) | `0.6295 ± 0.020` | `0.7076 ± 0.022`** | `0.5218 ± 0.047`** | **`0.8935 ± 0.024`** | `0.5326`** | `0.4270`** |
| All 6 DS (`18`) | `Paper3_Sowmiya2025` (`IBSSA`) | `0.5409 ± 0.050`*** | `0.6879 ± 0.028`*** | `0.4933 ± 0.045`** | `0.8825 ± 0.031` | `0.5000`*** | `0.3837`*** |
| All 6 DS (`18`) | `Paper4_Naik2025` (`SGO-RF`) | `0.6647 ± 0.016` | `0.7233 ± 0.018`* | `0.5535 ± 0.021`* | `0.8931 ± 0.021` | `0.5592`* | `0.4693` |
| *Alt. Paper 4* (`18`) | `Paper4_Naik2025_XGB` (`SGO-XGB`) | **`0.6776 ± 0.010`** | `0.7142 ± 0.012`† | `0.5355 ± 0.022`† | `0.8929 ± 0.013`† | `0.5497`† | `0.4521`† |
| **Data Balance** (`9`) | **`Our_Best_V4_ImbHPO_Stack`** | **`0.8520 ± 0.009`** | **`0.8300 ± 0.008`** | `0.8174 ± 0.002` | **`0.8426 ± 0.018`** | **`0.8207`** | **`0.6612`** |
| Data Balance (`9`) | `Paper1_Sen2025` | `0.8399 ± 0.006` | `0.8109 ± 0.017` | **`0.8254 ± 0.021`** | `0.7963 ± 0.026` | `0.8001` | `0.6202` |
| Data Balance (`9`) | `Paper2_Deepika2026` | `0.8519 ± 0.009` | `0.8093 ± 0.032` | `0.7982 ± 0.068` | `0.8203 ± 0.040` | `0.7966` | `0.6217` |
| Data Balance (`9`) | `Paper3_Sowmiya2025` | `0.7616 ± 0.069`* | `0.7949 ± 0.029`* | `0.7852 ± 0.047` | `0.8047 ± 0.044` | `0.7786`* | `0.5970`* |
| Data Balance (`9`) | `Paper4_Naik2025` (`SGO-RF`) | `0.8479 ± 0.013` | `0.8159 ± 0.022` | `0.8085 ± 0.014` | `0.8233 ± 0.040` | `0.8052` | `0.6323` |
| **Data Imbalance** (`9`) | **`Our_Best_V4_ImbHPO_Stack`** | **`0.4983 ± 0.024`** | **`0.7501 ± 0.015`** | **`0.7646 ± 0.076`** | `0.7356 ± 0.054` | **`0.4921`** | **`0.3994`** |
| Data Imbalance (`9`) | `Paper1_Sen2025` | `0.4826 ± 0.021` | `0.6882 ± 0.026`* | `0.5079 ± 0.055`* | `0.8685 ± 0.010`* | `0.4746` | `0.3728` |
| Data Imbalance (`9`) | `Paper2_Deepika2026` | `0.4071 ± 0.030` | `0.6060 ± 0.012`* | `0.2454 ± 0.025`* | **`0.9666 ± 0.008`** | `0.2687`* | `0.2323`* |
| Data Imbalance (`9`) | `Paper3_Sowmiya2025` | `0.3202 ± 0.030`* | `0.5809 ± 0.028`* | `0.2014 ± 0.043`* | `0.9603 ± 0.018`* | `0.2214`* | `0.1704`* |
| Data Imbalance (`9`) | `Paper4_Naik2025` (`SGO-RF`) | `0.4815 ± 0.019` | `0.6308 ± 0.014`* | `0.2986 ± 0.028`* | `0.9630 ± 0.001`* | `0.3132` | `0.3063` |

*Holm-adjusted significance vs. `Our Best` over primary 4-paper family: `*` $p_{\text{Holm}} < 0.05$, `**` $p_{\text{Holm}} < 0.01$, `***` $p_{\text{Holm}} < 0.001$; `†` unadjusted $p < 0.05$ for secondary `Paper4_SGO_XGB`. Secondary Paper 2 variants (`All 6 DS`): `MA_RF` `AP 0.6260, BA 0.7038, RecP 0.5319`; `MA_KNN` `AP 0.5785, BA 0.6953, RecP 0.5436`.*

![Fig. 6. Individual non-pooled 3-seed comparison of Our Best (PMG-SGO V4 Imb+HPO Stacking) against each of the four replicated Q1 papers across All 6 Datasets, Data Balance, and Data Imbalance.](figures_benchmark_4papers/fig5_per_paper_individual_3strata.png)

Examining the exact clinical **Confusion Matrices** (**Table 11**, **Fig. 7**, and **Fig. 8**) exposes the human stakes behind these metrics:
- Across the three **Data Imbalance** cohorts (`172` true CVD cases and `1,258` healthy controls per run), Papers 2, 3, and 4 exhibit **`88.8%–94.4%` False Negative (`FN`) rates**, missing `152.7–162.3` out of `172` patients on 3-seed average while achieving `99.4%–99.7%` Specificity via near-blanket negative predictions. On **BRFSS (`60` CVD patients, `seed = 42`)**, `MA-SVM`, `IBSSA-Stack`, `SGO-RF`, and `SGO-XGB` all record **`TP = 0 / 60`** (`100%` missed CVD). Even **Paper 1** (with in-fold `ROS`) still misses **`64.0%` (`110.0 / 172`)** of imbalanced CVD patients (`39.0 / 60` on BRFSS; `69.3 / 96` on Framingham).
- By contrast, **`Our Best (PMG-SGO V4 Imb+HPO Stacking)`** slashes missed imbalanced cases down to **`51.7 / 172` (`30.0%` FN rate)**—capturing `50/60` (`83.3%`) BRFSS patients and `67/96` (`69.8%`) Framingham patients at `seed = 42`, and `100%` (`16/16`) on Hungarian (`seed = 42`)—with a controlled false-positive triage footprint (`FP = 365.3 / 1,258`, maintaining `71.0%` aggregate / `73.6%` macro Specificity). Simultaneously on **Data Balance (`362` Pos / `361` Neg)**, `Our Best` commits the fewest missed diagnoses (`97.3 FN` vs. `99.0–114.7 FN` across all four papers).

**Table 11.** Per-dataset (`seed = 42` exact counts) and aggregated (`3-seed mean`) Confusion Matrices (`TP / FN / FP / TN`) comparing `Our Best` against each of the four Q1 papers individually.

| Cohort / Dataset (`Pos / Neg`) | `Our Best` (`V4 Imb+HPO Stack`) | `Paper 1: Sen 2025` (`BEE-Cat`) | `Paper 2: Deepika 2026` (`MA-SVM`) | `Paper 3: Sowmiya 2025` (`IBSSA`) | `Paper 4: Naik 2025` (`SGO-RF`) | `Our Best FN Rate` vs. `Papers` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cleveland** (`21 / 25`, `s42`) | `19 / 2 / 3 / 22` | `20 / 1 / 5 / 20` | `20 / 1 / 6 / 19` | `20 / 1 / 4 / 21` | `19 / 2 / 2 / 23` | `9.5%` vs. `4.8%–9.5%` |
| **Statlog** (`18 / 23`, `s42`) | **`15 / 3 / 2 / 21`** | `15 / 3 / 4 / 19` | `14 / 4 / 2 / 21` | `14 / 4 / 2 / 21` | `14 / 4 / 3 / 20` | **`16.7%`** vs. `16.7%–22.2%` |
| **Cardio** (`323 / 313`, `s42`) | `229 / 94 / 72 / 241` | `227 / 96 / 68 / 245` | `228 / 95 / 71 / 242` | `210 / 113 / 71 / 242` | `232 / 91 / 76 / 237` | `29.1%` vs. `28.2%–35.0%` |
| **Hungarian** (`16 / 28`, `s42`) | **`16 / 0 / 8 / 20`** | `16 / 0 / 7 / 21` | `12 / 4 / 3 / 25` | `8 / 8 / 3 / 25` | `12 / 4 / 3 / 25` | **`0.0%`** vs. `0.0%–50.0%` |
| **Framingham** (`96 / 540`, `s42`) | **`67 / 29 / 189 / 351`** | `27 / 69 / 50 / 490` | `1 / 95 / 4 / 536` | `0 / 96 / 0 / 540` | `7 / 89 / 3 / 537` | **`30.2%`** vs. `71.9%–100.0%` |
| **BRFSS** (`60 / 690`, `s42`) | **`50 / 10 / 212 / 478`** | `22 / 38 / 40 / 650` | `0 / 60 / 0 / 690` | `0 / 60 / 0 / 690` | `0 / 60 / 2 / 688` | **`16.7%`** vs. `63.3%–100.0%` |
| **SUM Data Balance** (`362 / 361`, `3s`) | **`264.7 / 97.3 / 80.3 / 280.7`** | `262.0 / 100.0 / 78.7 / 282.3` | `263.0 / 99.0 / 81.3 / 279.7` | `247.3 / 114.7 / 80.7 / 280.3` | `261.7 / 100.3 / 82.0 / 279.0` | **`26.9%`** vs. `27.4%–31.7%` |
| **SUM Data Imbalance** (`172 / 1,258`, `3s`) | **`120.3 / 51.7 / 365.3 / 892.7`** | `62.0 / 110.0 / 99.7 / 1,158.3` | `14.0 / 158.0 / 5.3 / 1,252.7` | `9.7 / 162.3 / 3.3 / 1,254.7` | `19.3 / 152.7 / 5.3 / 1,252.7` | **`30.0%`** vs. `64.0%–94.4%` |

*(Cells format: `TP / FN / FP / TN`; `s42` = exact integer counts at `seed = 42`; `3s` = 3-seed mean sums across seeds `42, 52, 62`.)*

![Fig. 7. Per-dataset 2x2 Confusion Matrix grid (6 datasets x 5 models at seed = 42) shaded by row-normalized true-class recall.](figures_benchmark_4papers/fig6_confusion_matrix_6datasets_5models.png)

![Fig. 8. Aggregated 3-seed Confusion Matrices on Data Imbalance vs. Data Balance cohorts highlighting False Negative (FN) reduction by Our Best (PMG-SGO V4 Imb+HPO Stacking).](figures_benchmark_4papers/fig7_confusion_matrix_imbalance_vs_balance_agg.png)

### 4.5. Causal Ablation I: Pure `Imb-Only` Optimizer Benchmark (`PMG-SGO` vs. `Standard SGO` vs. `Optuna TPE`)

To isolate whether `PMG-SGO`'s multi-group architecture drives optimization gains independently of $F_{\text{AP+BA}}$, we tested `PMG-SGO`, `Standard SGO`, and `Optuna (TPE)` on an identical `Imb-Only` 200-evaluation budget across 3 seeds and 3 classifiers (`162` total runs, **Table 12**, **Fig. 9**, **Fig. 10**). The empirical findings reveal three nuanced, highly instructive realities:

1. **Statistical Equivalence on Final Classification Outcomes:** Friedman tests across **All 6 DS (`n = 54`)** show **no statistically significant difference** among the three optimizers on hold-out `BA` ($p = 0.3790$: `PMG-SGO 0.7832` vs. `Std SGO 0.7860` vs. `Optuna TPE 0.7844`), `Recall_Pos` ($p = 0.1660$), `F1` ($p = 0.7470$), or `MCC` ($p = 0.4640$). Regardless of which search engine navigates the 8-method space under $F_{\text{AP+BA}}$, test performance remains robust (`0.783–0.786` BA), demonstrating strong *framework-level resilience*.
2. **`Optuna (TPE)` Overfits Inner CV Validation While `PMG-SGO` Preserves Specificity:** On inner CV `best_fit`, `Optuna (TPE)` converges fastest (**Fig. 10**, left), winning `41–0–13` over `PMG-SGO` (`0.2859` vs. `0.2902`, $p_{\text{Holm}} = 0.0003$). However, that advantage fails to transfer to hold-out testing: `Optuna (TPE)` records the **lowest Test F1 (`0.6506`)**, **lowest MCC (`0.5187`)**, and **lowest Specificity (`0.7685`)** overall. Conversely, **`PMG-SGO` delivers the highest Specificity in all three strata (`0.7853` All 6 DS; `0.8208` Balance; `0.7498` Imbalance)** and the **highest imbalanced F1 (`0.4878`) and MCC (`0.3890`)**.
3. **Mechanistic Explanation of `Val best_fit` and `Test AP` Gaps at `200` Evaluations:** Under `200` total evaluations with `4 × 5 = 20` agents (`~4` update iterations) and `P = 3` on Large cohorts, `PMG-SGO` averaged only `1.15` group switches per run—meaning it rarely unlocked backup operators (`fast_iht` won `1/54` times; `threshold_calibration` `0/54`), whereas flat `Std SGO` and `Optuna (TPE)` accessed backup slots immediately (`51.9%` and `42.6%` of winners respectively, **Fig. 10**, right), lifting flat `Std SGO` on `Test AP` (`0.6702` vs. `0.6603`, $p_{\text{Holm}} = 0.0227$). Tellingly, on **Data Balance**—where Small cohorts used `P = 2` so backup switching activated sooner—**`PMG-SGO` significantly beat `Standard SGO` on CV loss (`0.1852` vs. `0.1867`, $p_{\text{Holm}} = 0.0176$)** and tied `Optuna (TPE)` (`0.1850`, $p = 0.75$).

**Table 12.** Controlled `Imb-Only` optimizer ablation (`PMG-SGO` vs. `Standard SGO` vs. `Optuna TPE`, exact `max_evals = 200`, `cat/svm/stack`, `3 seeds`, `162` total runs).

| Stratum (`N`) | Optimizer | Val `best_fit` *(lower=better)* | Test AP | Test BA | Test Recall_Pos | Test Recall_Neg | Test F1 | Test MCC | Opt Time (s) | Backup Wins (`%`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All 6 DS** (`54`) | **`pmg_sgo`** | `0.2902` | `0.6603` | `0.7832` | `0.7811` | **`0.7853`** | `0.6525` | `0.5211` | `60.3` | `5.6%` *(3/54)* |
| All 6 DS (`54`) | `std_sgo` | `0.2886` | **`0.6702`** | **`0.7860`** | `0.7974` | `0.7747` | **`0.6533`** | **`0.5221`** | `58.6` | `51.9%` *(28/54)* |
| All 6 DS (`54`) | `optuna_tpe` | **`0.2859`** | `0.6666` | `0.7844` | **`0.8003`** | `0.7685` | `0.6506` | `0.5187` | **`56.2`** | `42.6%` *(23/54)* |
| **Data Balance** (`27`) | **`pmg_sgo`** | `0.1852` *(beat std_sgo)* | `0.8363` | `0.8267` | `0.8325` | **`0.8208`** | `0.8172` | `0.6532` | `47.6` | — |
| Data Balance (`27`) | `std_sgo` | `0.1867` | `0.8401` | **`0.8284`** | **`0.8404`** | `0.8164` | **`0.8196`** | **`0.6556`** | **`37.0`** | — |
| Data Balance (`27`) | `optuna_tpe` | **`0.1850`** | **`0.8406`** | `0.8260` | `0.8362` | `0.8159` | `0.8175` | `0.6513` | `39.3` | — |
| **Data Imbalance** (`27`) | **`pmg_sgo`** | `0.3952` | `0.4843` | `0.7398` | `0.7297` | **`0.7498`** | **`0.4878`** | **`0.3890`** | **`73.1`** | — |
| Data Imbalance (`27`) | `std_sgo` | `0.3905` | **`0.5002`** | **`0.7436`** | `0.7544` | `0.7329` | `0.4870` | `0.3885` | `80.1` | — |
| Data Imbalance (`27`) | `optuna_tpe` | **`0.3868`** | `0.4925` | `0.7427` | **`0.7644`** | `0.7211` | `0.4837` | `0.3860` | `73.2` | — |

![Fig. 9. Controlled Imb-Only optimizer comparison (PMG-SGO vs. Standard SGO vs. Optuna TPE) across three dataset strata at an identical 200-evaluation budget.](figures_q1_ablations/fig1_optimizer_ablation_3strata.png)

![Fig. 10. Mean 200-evaluation convergence trajectory and winning imbalance paradigm distribution across PMG-SGO, Standard SGO, and Optuna TPE.](figures_q1_ablations/fig2_optimizer_convergence_and_diversity.png)

### 4.6. Causal Ablation II: *Fitness-Swap* Decomposition ($F_{\text{AP+BA}}$ on Papers 1–4)

Swapping *only* the fitness function of all four prior papers to $F_{\text{AP+BA}}$ across `72` runs (`3 seeds × 6 datasets × 4 papers`, **Table 13**, **Fig. 11**, **Fig. 12**) yields an unambiguous causal separation between fitness choice and class-balancing mechanisms:

- **With Resampling Already Present (`Paper 1: BEE-CatBoost` + in-fold `ROS`):** Replacing `LogLoss` with $F_{\text{AP+BA}}$ produces an immediate, statistically significant transformation on imbalanced cohorts—boosting **BA by `+0.0550`** (`0.6882 -> 0.7432`, $p = 0.0234$) and **Positive Recall by `+24.77%`** (`0.5079 -> 0.7556`, $p = 0.0391$), slashing 3-seed average missed diagnoses on BRFSS from **`39.0` to `10.7` out of 60** and on Framingham from **`69.3` to `39.3` out of 96**. Beyond this swap, `Our Best` adds only minor gains (`+0.0069` BA, $p = 0.844$).
- **Without Resampling (`Papers 2, 3, and 4`):** Substituting $F_{\text{AP+BA}}$ significantly raises ranking **`AP`** on `Paper 2` (`0.4071 -> 0.4654`, $p = 0.0391$) and `Paper 3` (`0.3202 -> 0.4062`, $p = 0.0078$). Yet **decision-boundary collapse persists**: on BRFSS (`60` CVD patients), `Paper 3` and `Paper 4` still miss **`60.0 / 60` (`0%` Recall_Pos)** and `Paper 2` misses **`52.7 / 60`**. Unlocking the remaining sensitivity requires the adaptive imbalance and calibration layer ($\Delta_{\text{Imb+Calib}}$: **`+47.2%` to `+53.3%` Recall_Pos** and **`+0.124` to `+0.155` BA**, all $p \le 0.0156$).

**Table 13.** Three-stage causal decomposition on **Data Imbalance** (`n = 9` blocks per paper) and extreme-imbalance False Negative (`FN`) counts (`3-seed mean`).

| Reference Paper | Orig (`BA / RecP / AP`) | `+ F_AP+BA Swap` (`BA / RecP / AP`) | $\Delta_{\text{Fitness}}$ (`p`) | `Our Best` (`PMG-SGO V4`) | $\Delta_{\text{Imb+Calib}}$ (`p`) | BRFSS FN (`60 Pos`): `Orig -> Swap -> Ours` | Fram. FN (`96 Pos`): `Orig -> Swap -> Ours` |
| :--- | :---: | :---: | :--- | :---: | :--- | :---: | :---: |
| **`Paper1_BEE_CatBoost`** *(ROS)* | `0.688 / 0.508 / 0.483` | **`0.743 / 0.756 / 0.501`** | **BA `+0.055`** (`0.023`), **RecP `+24.8%`** (`0.039`) | `0.750 / 0.765 / 0.498` | BA `+0.007` *(NS)* | `39.0 -> 10.7 -> 13.0` | `69.3 -> 39.3 -> 37.0` |
| **`Paper2_MA_SVM`** *(No Imb)* | `0.606 / 0.245 / 0.407` | `0.626 / 0.293 / 0.465` | **AP `+0.058`** (`0.039`), RecP `+4.8%` *(NS)* | `0.750 / 0.765 / 0.498` | **BA `+0.124`** (`0.004`), **RecP `+47.2%`** (`0.004`) | `60.0 -> 52.7 -> 13.0` | `93.3 -> 91.3 -> 37.0` |
| **`Paper3_IBSSA_Stack`** *(No Imb)* | `0.581 / 0.201 / 0.320` | `0.595 / 0.231 / 0.406` | **AP `+0.086`** (`0.008`), RecP `+3.0%` *(NS)* | `0.750 / 0.765 / 0.498` | **BA `+0.155`** (`0.004`), **RecP `+53.3%`** (`0.004`) | `60.0 -> 60.0 -> 13.0` | `96.0 -> 93.3 -> 37.0` |
| **`Paper4_SGO_RF`** *(No Imb)* | `0.631 / 0.299 / 0.482` | `0.622 / 0.282 / 0.475` | BA `-0.009` *(NS)*, RecP `-1.6%` *(NS)* | `0.750 / 0.765 / 0.498` | **BA `+0.128`** (`0.016`), **RecP `+48.2%`** (`0.016`) | `60.0 -> 60.0 -> 13.0` | `90.0 -> 88.7 -> 37.0` |

![Fig. 11. Causal decomposition of Balanced Accuracy and Positive Recall on Data Imbalance across Original Papers, Fitness-Swapped Papers (+F_AP+BA), and Our Best PMG-SGO.](figures_q1_ablations/fig3_fitness_swap_causal_chain.png)

![Fig. 12. Missed CVD cases (3-seed mean False Negatives) on Framingham (96 positives) and BRFSS (60 positives) across Original, Fitness-Swap (+F_AP+BA), and Our Best PMG-SGO.](figures_q1_ablations/fig4_fitness_swap_cm_extreme_imbalance.png)

### 4.7. Full-Scale Validation (`Cardio 64,858`) and Clinical Explainability (`SHAP` and `LIME`)

Refitting winning `Controlled V4` configurations across 3 seeds on all **`64,858`** deduplicated Cardio records (`45,400` training rows; `20,000` training cap for kernel SVM) alongside Framingham (`4,240`) and BRFSS (`5,000`, **Table 14**, **Fig. 13**) confirms seamless subsample-to-full-scale transfer. `CatBoost` with `native_smote_routed` (`V4_Imb_HPO`) reaches **`AP = 0.7866`** (`BA = 0.7307`, `Recall = 0.6943`) on `45,400` training records in **`1.03 s`**, while `V4_Joint3` (`CatBoost + adaptive_cost_sensitive`) preserves **`AP = 0.7805`** and elevates recall to **`0.7152`** using only `7` of `11` features (`2.05 s`). On `Framingham` (`4,240`), `V4_Joint3 Stacking` (`threshold_calibration`) sustains `BA = 0.6776` (`AP = 0.3289`, `2.3×` the `0.1519` random baseline) in `2.93 s`; on `BRFSS`, `V4_Imb_HPO Stacking` achieves `BA = 0.7670` and `Recall = 0.8342` in `3.64 s`. Global `SHAP` and local `LIME` audits confirm complete physiological coherence: predictions anchor cleanly on angiographic markers (`ca`, `thal`, `cp`, `oldpeak`, `exang`) in Cleveland, cardiovascular pressures and age (`age`, `sysBP`, `male`, `currentSmoker`, `diaBP`) in Framingham, and metabolic/functional status (`Age_Category`, `General_Health`, `Arthritis`, `Sex`, `Checkup`) in BRFSS.

**Table 14.** Full-scale 3-seed validation (`Cardio 64,858`, `Framingham 4,240`, `BRFSS 5,000`) and global SHAP clinical feature rankings.

| Cohort (`Used / Train Rows`) | Winning V4 Config (`Imb Method`) | AP Mean (`Min–Max`) | BA Mean | Recall Mean | Fit Time (s) | Feat | Global SHAP Top-5 Predictors (`Mean |SHAP|`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Cardio Full`** (`64,858 / 45,400`) | `V4_Imb_HPO Cat` (`native_smote_routed`) | **`0.7866`** (`0.780–0.792`) | **0.7307** | 0.6943 | 1.03 | 11 | *(V2.1 Cardio SHAP: `age, ap_hi, cholesterol, weight, active`)* |
| `Cardio Full` (`64,858 / 45,400`) | `V4_Imb_HPO XGB` (`smote_enc_cluster`) | `0.7839` (`0.777–0.791`) | 0.7293 | 0.6952 | **0.33** | 11 | `—` |
| `Cardio Full` (`64,858 / 45,400`) | `V4_Joint3 Cat` (`adaptive_cost_sensitive`) | `0.7805` (`0.776–0.786`) | 0.7275 | **0.7152** | 2.05 | **7** | `—` |
| `Cardio Full` (`64,858 / 20,000`) | `V4_Imb_HPO SVM` (`adaptive_cost_sensitive`) | `0.7805` (`0.775–0.786`) | 0.7246 | 0.6690 | 73.20 | 11 | `—` |
| **`Framingham`** (`4,240 / 2,968`) | `V4_Joint3 Stack` (`threshold_calibration`) | **`0.3289`** (`0.265–0.365`) | **0.6776** | **0.6610** | 2.93 | **7** | `age (0.040), sysBP (0.036), male (0.026), currentSmoker (0.014), diaBP (0.006)` |
| `Framingham` (`4,240 / 2,968`) | `V4_Imb_HPO Cat` (`adaptive_cost_sensitive`) | `0.3261` (`0.272–0.361`) | 0.6472 | 0.5674 | 0.12 | 15 | `—` |
| **`BRFSS`** (`5,000 / 3,500`) | `V4_Imb_HPO Stack` (`threshold_calibration`) | **`0.3256`** (`0.308–0.356`) | 0.7670 | **0.8342** | 3.64 | 18 | *(V4_Joint3 RF SHAP: `Age_Category 0.147, General_Health 0.084, Arthritis 0.041, Sex 0.039, Checkup 0.029`)* |
| `BRFSS` (`5,000 / 3,500`) | `V4_Joint3 Cat` (`adaptive_cost_sensitive`) | `0.3018` (`0.287–0.311`) | **0.7678** | **0.8342** | **0.10** | **13** | *(Cleveland Stack SHAP: `ca 0.097, thal 0.084, cp 0.084, sex 0.039, exang 0.038`)* |

![Fig. 13. Full-scale generalization across 64,858 Cardio records (left) and global SHAP clinical predictor rankings across Cleveland, Framingham, and BRFSS cohorts (right).](figures_paper_v2/fig6_paper_shap_clinical_audit.png)

---

## 5. Discussion

### 5.1. Ranking Capacity vs. Decision-Boundary Collapse

Comparing `Paper4_SGO_XGB` against `Our Best` clarifies a subtle phenomenon often overlooked in imbalance research. On ranking-only `AP`, `Paper4_SGO_XGB` actually equals our `AP` (`0.6776` vs. `0.6752` overall; `0.5000` vs. `0.4983` on imbalanced cohorts, $p = 1.000$). That equivalence indicates gradient-boosted trees *already* order risky patients reasonably well in continuous probability space. Yet because `Paper4_SGO_XGB` omits resampling and optimizes unweighted accuracy, the default probability cutoff (`0.50`) sits far above positive-class posterior probabilities (`0.08–0.15`), triggering total *decision-boundary collapse* (`TP = 0/60` on BRFSS). Evaluating imbalanced medical models without Confusion Matrix inspection hides this pathology behind high `AP` or high accuracy numbers.

### 5.2. The Necessary-but-Not-Sufficient Law of Imbalance-Aware Fitness

Causal Ablation II establishes an exact boundary condition for designing medical metaheuristics. In **Paper 1 (`BEE-CatBoost`)**, where `ROS` already mitigates majority-class dominance, simply swapping `LogLoss` $\rightarrow$ $F_{\text{AP+BA}}$ unlocks `+24.8%` Positive Recall ($p = 0.039$) and cuts BRFSS missed cases by `72.6%` (`39.0 -> 10.7`). Conversely, in **Papers 2, 3, and 4**, where no class balancing exists, swapping to $F_{\text{AP+BA}}$ can elevate ranking `AP` (`+0.058` to `+0.086`) without rescuing binary recall (`TP = 0` persists on BRFSS for Papers 3 and 4). **Fitness design alone cannot repair an uncalibrated, skewed probability boundary unless coupled with explicit imbalance mitigation or threshold calibration.**

### 5.3. Honest Assessment of PMG-SGO Against Standard SGO and Optuna (TPE)

Rather than claiming universal algorithmic superiority, our controlled 200-evaluation `Imb-Only` ablation offers a transparent, balanced assessment. Statistically, `PMG-SGO`, `Standard SGO`, and `Optuna (TPE)` are indistinguishable on final hold-out `BA`, `Recall_Pos`, `F1`, and `MCC` ($p \ge 0.166$). This validates the **optimizer-agnostic robustness** of our four-paradigm space and $F_{\text{AP+BA}}$ formulation. Within that equivalence band, three distinct behavioral signatures emerge: (i) `Optuna (TPE)` over-optimizes inner CV (`best_fit 0.2859`) at the expense of hold-out generalization (lowest Test `F1`/`MCC`/`Specificity`); (ii) `PMG-SGO` delivers the highest Specificity in every stratum (`0.7853` overall), best imbalanced `F1`/`MCC`, and superior `best_fit` over `Standard SGO` when switching engages (`Data Balance`, $p_{\text{Holm}} = 0.0176$); and (iii) under tight `200`-evaluation horizons with `P = 3`, `PMG-SGO`'s sequential `primary -> backup` delay (`1.15` avg switches) restricts access to strong backup operators like `fast_iht` compared to flat/TPE search—a structural insight directly guiding future adaptive patience schedules (`P = 1–2` or parallel primary+backup initialization under short budgets).

### 5.4. When Does `Imb+HPO` Outperform `Joint-3`?

Across `V3`, `V4`, and 3-seed validation, `Imb+HPO` (retaining all features) consistently edges out `Joint-3` on overall `AP` (`0.6755` vs. `0.6669`) and **Data Balance** `BA` (`0.8253` vs. `0.8171`), whereas `Joint-3` excels on **Data Imbalance** `BA` (`0.7429` at `seed=42`) while compressing feature counts by `32.6%–36.7%`. This pattern reflects domain dimensionality: all six CVD tables contain only `11–18` curated clinical variables, nearly all carrying signal. Pruning compact tables reduces noise slightly on skewed surveys (`Joint-3`) but trades small amounts of discriminatory margin on dense diagnostic cohorts (`Imb+HPO`). We therefore recommend **`Imb+HPO` when all `11–18` routine features are available**, and **`Joint-3` when parsimonious screening questionnaires or feature acquisition costs justify a ~35% feature reduction**.

### 5.5. Clinical Economics of False Positives in First-Stage Screening

Restoring BRFSS and Framingham sensitivity (`Recall_Pos = 69.8%–83.3%`) inevitably raises false positives (`FP = 187.0/690` 3-seed mean on BRFSS; `172.7/540` on Framingham; Specificity `68.0%–72.9%`). Clinically, these models are **neither intended nor appropriate as autonomous diagnostic replacements**. Rather, they function cleanly as **low-cost first-stage epidemiological triage filters**: flagging high-risk individuals from non-invasive questionnaire and routine lipid records for standard secondary confirmation (ECG, echocardiography, or physician consult), where the marginal cost of follow-up screening is orders of magnitude lower than untreated acute myocardial infarction or stroke.

### 5.6. Actionable Deployment Guidelines

1. **Always isolate splits first and optimize $F_{\text{AP+BA}}$ jointly with adaptive imbalance selection**—never evaluate accuracy-only fitness or pre-split SMOTE on clinical cohorts.
2. **Use `PMG-SGO V4 Imb+HPO (Stacking)` for maximum screening recall & BA** (`0.7901` BA, `0.7910` Recall_Pos overall; `0.8520` AP Balance), or **`V4 Joint-3 CatBoost`** when ultra-fast full-scale retraining (`~2.0 s` on 45,400 rows) and compact questionnaires (`7` features) are prioritized.
3. **If deploying PMG-SGO under strict low-budget regimes ($\le 200$ evaluations)**, set `patience_limit = 1–2` so backup operators (`fast_iht`, `threshold_calibration`) activate early.

### 5.7. Study Limitations and Threats to Validity

Five limitations warrant candid disclosure: (1) Evaluation uses a fixed `70/15/15` hold-out split with `3` random seeds (`42, 52, 62`) for optimizer/model stochasticity rather than nested outer 5-fold CV, leaving compact UCI test partitions (`41–46` instances) sensitive to 1–2 sample shifts; (2) BRFSS 2021 was subsampled to `5,000` stratified records during search (`SVM` on Cardio full-scale capped at `20,000` training rows) due to CPU time constraints; (3) `Paper4_SGO_XGB` was excluded from the 4-paper Fitness-Swap run because `Paper4_SGO_RF` served as Paper 4's higher-BA primary representative; (4) `PMG-SGO`'s tight-budget patience delay (`P=3` at 200 evals) limited backup exploration in Causal Ablation I; and (5) all datasets remain public retrospective/cross-sectional benchmarks without external multi-hospital prospective validation.

---

## 6. Conclusion and Future Work

This study audited the twin pitfalls distorting machine learning claims in cardiovascular disease screening—pre-split data leakage (`+0.490` illusory AP inflation, $p_{\text{Holm}} < 0.001$) and accuracy-driven minority-class collapse—and introduced **PMG-SGO**, a zero-crash, feature-type-aware multi-group optimization framework minimizing $F_{\text{AP+BA}}$. Across faithful 3-seed replications of four peer-reviewed Q1 pipelines, **PMG-SGO (`V4 Imb+HPO Stacking`)** achieves statistically significant gains over every individual paper across imbalanced cohorts (`+0.062–0.169` BA, $+25.7\%\text{–}56.3\%$ Positive Recall, $p_{\text{Holm}} \le 0.031$), cutting missed CVD diagnoses across `172` imbalanced test patients from `110.0–162.3` down to `51.7` while ranking highest on balanced diagnostic cohorts (`0.8520` AP, `0.8300` BA). Controlled causal experiments further establish that $F_{\text{AP+BA}}$ is a necessary driver of sensitivity (`+24.8%` Recall when paired with resampling in Paper 1) yet insufficient without imbalance calibration (`Papers 2–4`), and that `PMG-SGO` preserves superior Specificity (`0.7853`) and generalizes smoothly to `64,858` Cardio records with clinically verified `SHAP` and `LIME` risk attributions. Future work will incorporate nested outer 5-fold cross-validation across all cohorts, adaptive budget-scaled patience (`P=1`) or dual-slot warm starts for short evaluation budgets, cost-sensitive screening curves tailored to clinical triage thresholds, and external validation across prospective hospital EHR cohorts.

---

## Acknowledgments, Author Contributions, and Availability

- **Acknowledgments:** The authors gratefully acknowledge the Department of Informatics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, for academic feedback and computational support, and thank the maintainers of the UCI Machine Learning Repository and Kaggle open medical repositories for making the cardiovascular datasets publicly accessible.
- **Author Contributions (CRediT):** *Burhanudin Yusuf Abdullah Ar Ramadhan*: Conceptualization, software engineering (`Protocol V2.1`, `PMG-SGO V3/V4`, 4-Paper & Q1 Ablation suites), experimental execution, statistical analysis, XAI auditing, and manuscript drafting. *Renaldy Junedy*: Literature audit, dataset curation, `Protocol V2.1` core baseline engineering, and manuscript review. *Adnan Fauzan Ramdhani*: Metaheuristic algorithm design, binary transfer analysis, and figure verification. *Muhammad Saifullah Irfanuddin*: Classifier benchmarking design, metric auditing, and manuscript editing. All authors read and approved the final version.
- **Funding & Competing Interests:** This research received no specific external grant. The authors declare no competing financial or non-financial interests.
- **Data and Code Availability:** All datasets are public via UCI (`doi:10.24432/C52P4X`, `doi:10.24432/C57303`) and Kaggle (`Framingham`, `Cardiovascular Disease 70k`, `BRFSS 2021`). Complete reproducible Python modules (`pmg_sgo_src/`, `rj2_core.py`), execution notebooks, aggregated CSV logs, and statistical scripts will be hosted in a public repository prior to final publication.

---

## References

[1] K.-V. Tompra, G. Papageorgiou, and C. Tjortjis, "Strategic machine learning optimization for cardiovascular disease prediction and high-risk patient identification," *Algorithms*, vol. 17, no. 5, p. 178, 2024, doi: `10.3390/a17050178`.

[2] U. Hasanah, A. M. Soleh, and K. Sadik, "Effect of random under sampling, oversampling, and SMOTE on the performance of cardiovascular disease prediction models," *Jurnal Matematika, Statistika dan Komputasi*, vol. 21, no. 1, pp. 88–102, 2024, doi: `10.20956/j.v21i1.35552`.

[3] R. S. Abdulsadig and E. Rodriguez-Villegas, "A comparative study in class imbalance mitigation when working with physiological signals," *Frontiers in Digital Health*, vol. 6, p. 1377165, 2024, doi: `10.3389/fdgth.2024.1377165`.

[4] C.-F. Tsai, K.-C. Chen, and W.-C. Lin, "Feature selection and its combination with data over-sampling for multi-class imbalanced datasets," *Applied Soft Computing*, vol. 153, p. 111267, 2024, doi: `10.1016/j.asoc.2024.111267`.

[5] J. Liang, Y. Zhang, K. Chen, B. Qu, K. Yu, C. Yue, and P. N. Suganthan, "An evolutionary multiobjective method based on dominance and decomposition for feature selection in classification," *Science China Information Sciences*, vol. 67, no. 2, p. 120101, 2024, doi: `10.1007/s11432-023-3864-6`.

[6] H. A. Al-Alshaikh, P. Prabu, R. C. Poonia, A. K. J. Saudagar, M. Yadav, H. S. AlSagri, and A. A. AlSanad, "Comprehensive evaluation and performance analysis of machine learning in heart disease prediction," *Scientific Reports*, vol. 14, no. 1, p. 7819, 2024, doi: `10.1038/s41598-024-58489-7`.

[7] R. Deepika and A. Bharathi, "Enhanced cardiovascular disease classification using the mayfly algorithm and real-time data," *Biomedical Signal Processing and Control*, vol. 112, p. 108755, Feb. 2026, doi: `10.1016/j.bspc.2025.108755`.

[8] M. Sowmiya, B. Banu Rekha, and E. Malar, "Optimized heart disease prediction model using a meta-heuristic feature selection with improved binary salp swarm algorithm and stacking classifier," *Computers in Biology and Medicine*, vol. 191, p. 110171, Jun. 2025, doi: `10.1016/j.compbiomed.2025.110171`.

[9] A. Naik, G. G. Tejani, and S. J. Mousavirad, "SGO enhanced random forest and extreme gradient boosting framework for heart disease prediction," *Scientific Reports*, vol. 15, no. 1, p. 18145, May 2025, doi: `10.1038/s41598-025-02525-7`.

[10] J. Sen and S. Bhattacharya, "An explainable hybrid framework for early detection of cardiovascular diseases using Categorical Boosting and Bees algorithm," *Scientific Reports*, vol. 15, no. 1, p. 45748, Dec. 2025, doi: `10.1038/s41598-025-28514-4`.

[11] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002, doi: `10.1613/jair.953`.

[12] K. Zervoudakis and S. Tsafarakis, "A mayfly optimization algorithm," *Computers & Industrial Engineering*, vol. 145, p. 106559, 2020, doi: `10.1016/j.cie.2020.106559`.

[13] S. Mirjalili, A. H. Gandomi, S. Z. Mirjalili, S. Saremi, H. Faris, and S. M. Mirjalili, "Salp Swarm Algorithm: A bio-inspired optimizer for engineering design problems," *Advances in Engineering Software*, vol. 114, pp. 163–191, 2017, doi: `10.1016/j.advengsoft.2017.07.002`.

[14] S. C. Satapathy and A. Naik, "Social group optimization (SGO): a new population evolutionary optimization technique," *Complex & Intelligent Systems*, vol. 2, no. 3, pp. 173–203, Aug. 2016, doi: `10.1007/s40747-016-0022-8`.

[15] D. T. Pham, A. Ghanbarzadeh, E. Koç, S. Otri, S. Rahim, and M. Zaidi, "The Bees Algorithm – A novel tool for complex optimisation problems," in *Intelligent Production Machines and Systems*, Elsevier, 2006, pp. 454–459, doi: `10.1016/B978-008045157-2/50081-X`.

[16] J. Demšar, "Statistical comparisons of classifiers over multiple data sets," *Journal of Machine Learning Research*, vol. 7, pp. 1–30, 2006.

[17] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.

[18] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 4765–4774, 2017.

[19] M. T. Ribeiro, S. Singh, and C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 1135–1144, doi: `10.1145/2939672.2939778`.

[20] A. Naik, S. C. Satapathy, and A. Abraham, "Modified social group optimization—A meta-heuristic algorithm to solve short-term hydrothermal scheduling," *Applied Soft Computing*, vol. 95, p. 106524, 2020, doi: `10.1016/j.asoc.2020.106524`.

[21] M. Mukherjee and M. Khushi, "SMOTE-ENC: A novel SMOTE-based method to generate synthetic data for nominal and continuous features," *Applied System Innovation*, vol. 4, no. 1, p. 18, 2021, doi: `10.3390/asi4010018`.

[22] M. R. Smith, T. Martinez, and C. Giraud-Carrier, "An instance level analysis of data complexity," *Machine Learning*, vol. 95, pp. 225–256, 2014, doi: `10.1007/s10994-013-5422-z`.

[23] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," in *Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)*, 2019, pp. 2623–2631, doi: `10.48550/arXiv.1907.10902`.

[24] J. Bergstra, R. Bardenet, Y. Bengio, and B. Kégl, "Algorithms for hyper-parameter optimization," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 24, pp. 2546–2554, 2011.

[25] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, p. e0118432, 2015, doi: `10.1371/journal.pone.0118432`.

[26] D. Chicco and G. Jurman, "The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation," *BMC Genomics*, vol. 21, p. 6, 2020, doi: `10.1186/s12864-019-6413-7`.
