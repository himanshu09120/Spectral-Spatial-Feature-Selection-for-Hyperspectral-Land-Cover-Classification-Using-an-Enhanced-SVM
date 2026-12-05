# Spectral-Spatial Feature Selection for Hyperspectral Land-Cover Classification Using an Enhanced SVM

Himanshu Sinha (S20240020290)<br/>Ghule Yash Mahesh (S20240020288)<br/>Pattern Recognition, Monsoon 2026

**Abstract—** This project studies how spectral compression and local spatial statistics affect land-cover classification on WHU-Hi-LongKou. Fisher scores rank the 270 spectral bands, and an absolute-correlation threshold removes redundant inputs. An RBF support vector machine uses either the retained bands or those bands with 3 × 3 local means and standard deviations. The original threshold of 0.95 retained six bands in the random-pixel experiments. The revised study varies six thresholds, compares MNF-20 with and without the same spatial features, and evaluates buffered spatial blocks and a contiguous row holdout. Over five seeds, the original spatial feature model obtains 92.94 ± 0.48% test macro-F1 under random-pixel splitting and 87.70 ± 3.04% under buffered blocks, a 5.24 percentage-point decrease. With a fixed 20-component MNF representation, buffered-block macro-F1 is 91.67 ± 2.32% without spatial statistics and 94.45 ± 2.85% with them. Confusion counts explain the low precision of narrow-leaf soybean and mixed weed. These are same-scene measurements; neither split variability nor the observed score differences establish performance on a new geographic scene.

**Index Terms—** Hyperspectral classification, band selection, Fisher score, minimum noise fraction, spatial validation, support vector machine.

## I. INTRODUCTION

A hyperspectral image records a spectrum at each pixel. Adjacent wavelengths can carry similar information, so supplying every band to a classifier may be unnecessary. Removing too many bands can also discard differences needed to separate crops. Local image statistics offer another source of information, but neighbouring training and test pixels may then share measurements. The project examines both the feature trade-off and the evaluation conditions under which an apparent improvement occurs.

WHU-Hi provides UAV imagery with detailed agricultural classes [1], [2]. SVM classification and random forests are established methods [3], [5]; the contribution here is an evaluated combination of feature selection and spatial statistics. The term “enhanced SVM” in the project title refers to its inputs. The SVM objective and solver are unchanged.

## II. DATA AND STUDY QUESTIONS

The LongKou cube has 550 × 400 pixels and 270 bands. Its label image contains 204,542 labelled pixels in nine classes; 15,458 background pixels are excluded. Both MAT files were checked for dimensions, finite values and agreement with the official class counts [2]. The questions are whether relaxing correlation pruning helps, whether spatial statistics also help MNF-20, and how geographically separated evaluation changes the interpretation of accuracy.

<!-- pagebreak -->

## III. FEATURE CONSTRUCTION AND MODEL SELECTION

**A. Fisher ranking and correlation pruning.** For each band j, the score is the between-class sum of squares divided by the within-class sum of squares, computed on the capped training set:

F<sub>j</sub> = [Σ<sub>c</sub> n<sub>c</sub>(μ<sub>cj</sub> − μ<sub>j</sub>)²] / [Σ<sub>c</sub> n<sub>c</sub>σ²<sub>cj</sub> + 10<sup>−12</sup>].

Bands are visited in descending score order. A nonconstant band is accepted only when its absolute Pearson correlation with every earlier accepted band is at most τ. The revised sweep fixes τ in {0.80, 0.90, 0.95, 0.98, 0.99, 0.995} before scoring. It uses the entire retained set at each threshold. Selected-only SVM has k inputs; FRSS-SVM concatenates the raw values, local means and population standard deviations, giving 3k inputs. The window is 3 × 3 with reflected image borders.

**B. PCA and MNF.** PCA retains high-variance directions of standardized training spectra. MNF uses an estimated noise covariance C<sub>n</sub> and solves C<sub>x</sub>v = λC<sub>n</sub>v [4]. Differences (x<sub>p</sub> − x<sub>q</sub>)/√2 from horizontally or vertically adjacent capped training pixels estimate noise. Both endpoints must be in training. A trace-scaled ridge of 0.001 stabilizes C<sub>n</sub>; at least 300 pairs are required. Components are ordered by descending eigenvalue. Signal changes across field edges can contaminate this noise estimate.

The added matched comparison keeps exactly 20 MNF components. Their local means and standard deviations produce 60 inputs for MNF-20 + spatial. The fitted spectral transform is identical within each pair. Scaling of components and spatial features uses training rows only. Applying a fitted transform to the image does not refit it on held-out measurements.

**C. Classifiers and training budget.** All SVM comparisons use an RBF kernel and the grid C in {1, 10}, γ in {scale, 0.01}. Validation macro-F1 chooses parameters. Ties retain the first candidate; the winning fitted model scores test pixels without a train-plus-validation refit. A common random subset of at most 1,000 pixels per class fits every candidate within a split. The five seeds are 7, 19, 42, 73 and 101. The random-forest baseline uses 100 or 200 trees, depth at most 24 and minimum leaf size 2 [5].

## IV. EVALUATION PROTOCOLS

TABLE I. SPLIT DEFINITIONS

| Protocol | Training / validation / test design |

| --- | --- |

| Random pixels | Stratified 70% / 15% / 15%; neighbouring feature windows can overlap. |

| Buffered blocks | 40 × 40 blocks assigned 70% / 15% / 15% by block count, with two-pixel erosion on each partition side. |

| Row holdout | Top 70% of rows for development, bottom 30% for test. A fixed 15% of top-region blocks provides validation; all supports are buffered. |

Buffered-block assignment accepts the first seeded permutation with at least 20 labelled pixels of every class in each partition, within 1,000 attempts. This uses labels for coverage, not test scores. Runtime dilation checks verify that complete 3 × 3 supports are disjoint. The row holdout does not retry assignments for class coverage. Accuracy is the fraction correct; macro-F1 averages class F1 scores with zero division set to zero. Tables show mean ± sample SD (ddof = 1) across five seeds. Repeated splits of one scene are not independent scenes.

<!-- pagebreak -->

## V. ORIGINAL BASELINES UNDER SPATIAL SEPARATION

Table II preserves the earlier measured runs as the baseline. PCA and MNF originally chose between 20 and 50 components on validation. Selected-band methods used τ = 0.95. The later fixed-MNF-20 experiment in Section VII removes that component-count choice from its paired spatial comparison.

TABLE II. TEST MACRO-F1 (%) ACROSS FIVE SEEDS

| Method | Random pixels | Buffered blocks | Change (pp) |

| --- | --- | --- | --- |

| Majority | 5.49 ± 0.00 | 5.02 ± 0.73 | -0.47 |

| All-band SVM | 93.24 ± 0.36 | 87.55 ± 1.83 | -5.69 |

| PCA-SVM | 94.03 ± 0.44 | 88.48 ± 1.46 | -5.54 |

| MNF-SVM | 96.67 ± 0.36 | 91.59 ± 2.43 | -5.08 |

| Selected SVM | 77.95 ± 0.41 | 72.48 ± 2.56 | -5.47 |

| FRSS-SVM | 92.94 ± 0.48 | 87.70 ± 3.04 | -5.24 |

| Spatial RF | 89.25 ± 0.19 | 83.91 ± 3.67 | -5.35 |

![Fig. 1. Same-scene protocol comparison. Error bars show sample SD across five seeds. Different protocols contain different held-out pixels.](figures/final/protocol_comparison.png)

FRSS-SVM accuracy changes from 97.13 ± 0.20% to 96.19 ± 1.14%. Its macro-F1 falls by 5.24 points, while MNF-SVM remains the highest-scoring original baseline. The original selected-only model loses substantial accuracy at six bands; adding local statistics recovers much of that loss. Under random-pixel splitting, E5 minus E4 is +14.99 ± 0.25 macro-F1 points. E5 minus all-band SVM is −0.31 ± 0.75 points, so the original spatial model did not improve macro-F1 over the all-band baseline.

A saved overlap diagnostic found that about 46% of validation/test feature windows in the random-pixel runs intersected training feature windows. Buffered blocks remove this direct support overlap. The score differences also reflect changed class proportions and test locations, so they do not measure the causal effect of leakage alone. The random-pixel score is an optimistic same-scene comparison, not a proven numerical upper bound.

<!-- pagebreak -->

## VI. FEEDBACK 1: CORRELATION-THRESHOLD SENSITIVITY

The instructor noted that τ = 0.95 kept only six bands. The revised experiment evaluates the six prespecified thresholds on the same buffered-block splits and training subsets. Each threshold receives the same four SVM parameter candidates. Figure 2 plots the best validation macro-F1 at each threshold and the retained-band count. Error bars describe variation across the five splits; they are not confidence intervals.

![Fig. 2. Threshold sensitivity on validation pixels. Left: macro-F1 for spectral-only and spatial features. Right: mean retained bands; labels show the observed count or range.](figures/final/threshold_sweep.png)

TABLE III. THRESHOLD SWEEP: VALIDATION MACRO-F1 (%)

| τ | Retained bands | Selected only | With spatial |

| --- | --- | --- | --- |

| 0.8 | 2-3 | 65.46 ± 7.11 | 83.06 ± 7.08 |

| 0.9 | 4 | 70.38 ± 6.08 | 88.17 ± 4.70 |

| 0.95 | 6-7 | 74.62 ± 6.10 | 89.15 ± 4.79 |

| 0.98 | 11-14 | 82.41 ± 5.43 | 91.95 ± 3.72 |

| 0.99 | 25-32 | 85.52 ± 5.06 | 93.14 ± 3.50 |

| 0.995 | 51-53 | 85.53 ± 5.16 | 93.04 ± 3.40 |

Validation selects thresholds 0.995, 0.99, 0.99, 0.99, 0.995 for selected-only SVM in seed order 7, 19, 42, 73, 101. Its resulting held-out macro-F1 is 82.94 ± 1.43%.

Validation selects thresholds 0.99, 0.995, 0.99, 0.99, 0.99 for FRSS-SVM in seed order 7, 19, 42, 73, 101. Its resulting held-out macro-F1 is 91.46 ± 2.17%.

The test set scores only the threshold selected by validation for each method and seed. Thus the curve is a sensitivity analysis on validation, while the test numbers assess the full selection procedure. More retained bands do not automatically imply a better classifier: the score reflects redundancy, class separation and the SVM parameters together. This sweep expands the original search budget and should not be mistaken for a fixed-band causal ablation.

<!-- pagebreak -->

## VII. FEEDBACK 2: MNF-20 WITH 3 × 3 SPATIAL FEATURES

The original report compared spatially enriched selected bands with a spectral-only MNF baseline. The added experiment applies the same spatial idea to MNF itself. Each pair shares the split, training pixels, fitted noise covariance and first 20 components. MNF-20 has 20 classifier inputs; MNF-20 + spatial has 60. Each uses the same validation grid, fitted independently after the representation is fixed.

TABLE IV. FIXED-COMPONENT MNF COMPARISON (%)

| Protocol | Representation | Macro-F1 | Accuracy |

| --- | --- | --- | --- |

| Random pixels | MNF-20 | 96.67 ± 0.36 | 98.38 ± 0.27 |

| Random pixels | MNF-20 + spatial | 98.93 ± 0.12 | 99.48 ± 0.06 |

| Buffered blocks | MNF-20 | 91.67 ± 2.32 | 97.46 ± 1.17 |

| Buffered blocks | MNF-20 + spatial | 94.45 ± 2.85 | 98.46 ± 0.81 |

![Fig. 3. Test macro-F1 for the matched 20-component MNF comparison. Error bars show sample SD; both variants use independently validation-selected SVM parameters.](figures/final/mnf_spatial.png)

For the random-pixel protocol, the paired change from adding spatial statistics is +2.27 ± 0.28 macro-F1 percentage points. This difference is computed within each seed before averaging.

For the buffered-block protocol, the paired change from adding spatial statistics is +2.78 ± 1.29 macro-F1 percentage points. This difference is computed within each seed before averaging.

Local statistics can suppress isolated fluctuations and represent small neighbourhoods. They may also blur class boundaries. The measured paired changes, rather than an assumption that more context is always useful, determine the conclusion. Random-pixel windows share scene measurements across partitions, so the buffered-block result is the more relevant comparison for separated supports. Neither result establishes transfer to another scene, sensor or growing season.

<!-- pagebreak -->

## VIII. FEEDBACK 3: CONTIGUOUS ROW HOLDOUT

In addition to the buffered-block evaluation, the revised run uses rows 0–384 as the development region and rows 385–549 as the nominal test region, with zero-based row indices. Two-pixel erosion removes boundary pixels from each partition. Training and validation consist of distinct blocks within the top region. The resulting test set contains 59,241 labelled pixels, fixed across all five seeds; seeds change fitting samples and validation blocks, not the bottom test region.

![Fig. 4. Ground-truth class IDs (Table V) and two spatial protocols for seed 7. Split colours identify labelled partition centres; grey includes exclusions and background.](figures/final/split_maps.png)

TABLE V. CLASS COVERAGE OF THE ROW HOLDOUT (SEED 7)

| Class | Fitting pixels | Validation pixels | Test pixels |

| --- | --- | --- | --- |

| 1. Corn | 1000 | 3437 | 12598 |

| 2. Cotton | 1000 | 1334 | 0 |

| 3. Sesame | 1000 | 226 | 0 |

| 4. Broad-leaf soybean | 1000 | 4560 | 16120 |

| 5. Narrow-leaf soybean | 1000 | 0 | 0 |

| 6. Rice | 1000 | 18 | 6180 |

| 7. Water | 1000 | 6833 | 20576 |

| 8. Roads and houses | 1000 | 602 | 2589 |

| 9. Mixed weed | 1000 | 494 | 1178 |

With τ = 0.95, FRSS-SVM achieves 97.32 ± 0.41% accuracy and 61.90 ± 0.64% fixed-nine-class macro-F1. Cotton, sesame and narrow-leaf soybean have zero test support. Fixed-nine-class macro-F1 therefore has a ceiling of 66.67% in this split, even with perfect predictions. Averaging only the six classes with test support gives 92.85 ± 0.96%. That six-class number has a different denominator from the main nine-class tables.

The all-class buffered-block comparison provides the reported 5.24-point macro-F1 drop. The contiguous holdout demonstrates a harder change in location but cannot independently test the three absent classes. Some seeded validation regions also lack classes; coverage is recorded without selecting replacement seeds. Its score drop mixes geographic change and class support, and its SD is conditional on one fixed test region.

<!-- pagebreak -->

## IX. FEEDBACK 4: LOW PRECISION IN TWO CLASSES

Table VI gives the original random-pixel FRSS-SVM class metrics. Narrow-leaf soybean and mixed weed have high recall but lower precision: their predicted regions include substantial numbers of pixels from other classes. Overall accuracy hides this imbalance.

TABLE VI. ORIGINAL FRSS-SVM CLASS METRICS, MEAN (%)

| Class | Precision | Recall | F1 |

| --- | --- | --- | --- |

| Corn | 99.66 | 98.13 | 98.89 |

| Cotton | 93.66 | 96.32 | 94.97 |

| Sesame | 80.77 | 98.41 | 88.70 |

| Broad-leaf soybean | 99.51 | 93.34 | 96.32 |

| Narrow-leaf soybean | 66.57 | 95.43 | 78.42 |

| Rice | 99.65 | 99.75 | 99.70 |

| Water | 100.00 | 99.95 | 99.98 |

| Roads and houses | 94.54 | 97.31 | 95.90 |

| Mixed weed | 73.99 | 95.97 | 83.55 |

![Fig. 5. Row-normalized confusion matrix pooled over five original random-pixel evaluations. A scene pixel may contribute in more than one split; these are evaluation counts.](figures/final/pooled_confusion.png)

Across five splits, narrow-leaf soybean has 2,968 true positives and 1,493 false positives. Broad-leaf soybean supplies 1,292 (86.54%) of those false positives. Mixed weed has 3,767 true positives and 1,326 false positives, including 850 (64.10%) from broad-leaf soybean and 415 from corn.

Broad-leaf soybean contributes 63,212 scene pixels, versus 4,151 narrow-leaf soybean and 5,229 mixed-weed pixels. A small error rate from this larger class can therefore lower minority-class precision. The balanced training cap changes class priors. Similar crop spectra and boundary smoothing are plausible additional causes, but the current experiments do not isolate them.

<!-- pagebreak -->

## X. CONCLUSION AND LIMITATIONS

Aggressive correlation pruning saves inputs but loses discriminative information. The threshold sweep now measures that trade-off rather than relying on the six-band outcome at τ = 0.95. The matched MNF-20 study tests whether the spatial augmentation also benefits a stronger spectral representation. Buffered evaluation lowers the original FRSS-SVM macro-F1 by 5.24 points. The contiguous holdout exposes a separate issue: spatial regions need not contain every class, so class support must accompany a reported macro score.

All experiments concern one image. Buffered blocks remove overlapping 3 × 3 supports but cannot remove longer-range spatial autocorrelation. Coverage-constrained block assignment conditions on the label map. Repeated split SD is not uncertainty across independent scenes, and the row test region is identical across seeds. The compact hyperparameter grid and approximate neighbour-based noise estimate further limit interpretation. The expanded threshold search changes the tuning budget. Future work should use independently acquired scenes and assess class-prior calibration and boundary errors explicitly.

## XI. REPRODUCIBILITY

The standalone notebook embeds its implementation and runs a one-seed demonstration without input prompts. It loads the bundled LongKou files, or downloads them from the official source if absent. Missing dependencies install automatically; a prepared environment and bundled data avoid network access. The notebook labels the demonstration separately from the five-seed report and exposes full reproduction functions. Saved predictions, split indices, candidate scores, source/data fingerprints and an independent audit accompany the full runs. Historical results and the new feedback study remain separate.

Source repository: [github.com/himanshu09120/Spectral-Spatial-Feature-Selection-for-Hyperspectral-Land-Cover-Classification-Using-an-Enhanced-SVM](https://github.com/himanshu09120/Spectral-Spatial-Feature-Selection-for-Hyperspectral-Land-Cover-Classification-Using-an-Enhanced-SVM). The submission archive contains the source used here. A local build does not verify that the remote repository has been updated.

## APPENDIX: CONTRIBUTION ALLOCATION

Himanshu Sinha (S20240020290): problem formulation, related work, Fisher/correlation selection, spectral-spatial methodology and interpretation. Ghule Yash Mahesh (S20240020288): dataset validation, evaluation splits, PCA/MNF comparisons, metric audits and reproducibility. The existing project record allocates 50% to each member. This records responsibilities, not independently verified authorship of each file. Both members are responsible for final review and explaining the complete work.

**Assistance disclosure.** AI tools assisted implementation, debugging and preparation of draft text and figures. All performance values in this report come from saved computations. Method and dataset sources are credited below.

## REFERENCES

[1] X. Hu, Y. Zhong, C. Luo, and X. Wang, “WHU-Hi: UAV-borne hyperspectral with high spatial resolution (H2) benchmark datasets for hyperspectral image classification,” arXiv:2012.13920v2, 2021. doi: 10.48550/arXiv.2012.13920.

[2] Wuhan University RSIDEA, “WHU-Hi resource sharing,” accessed Dec. 4, 2026. [Online]. Available: https://rsidea.whu.edu.cn/e-resource_WHUHi_sharing.htm

[3] C.-C. Chang and C.-J. Lin, “LIBSVM: A library for support vector machines,” ACM Trans. Intell. Syst. Technol., vol. 2, no. 3, Art. 27, 2011. Author copy: https://www.csie.ntu.edu.tw/~cjlin/papers/libsvm.pdf

[4] A. A. Green, M. Berman, P. Switzer, and M. D. Craig, “A transformation for ordering multispectral data in terms of image quality with implications for noise removal,” IEEE Trans. Geosci. Remote Sens., vol. 26, no. 1, pp. 65–74, 1988. doi: 10.1109/36.3001.

[5] L. Breiman, “Random forests,” Machine Learning, vol. 45, pp. 5–32, 2001. Author copy: https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf
