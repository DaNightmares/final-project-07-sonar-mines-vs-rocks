# Final Project 07 · Mines vs. Rocks: Sonar Classification with a Neural Network

**Student:** Jalen Pride · **Course:** CAP 4620 Artificial Intelligence, FAMU · **Ran on:** National Research Platform (NRP) JupyterHub

## Problem
A sonar system has to decide whether an underwater object is a metal cylinder (a mine) or a rock, using the energy of the returned signal in 60 frequency bands. The prediction is meant for a navy operator deciding which contacts to investigate. A missed mine is far more dangerous than a false alarm, so the model must rank mines above rocks reliably.

## Dataset
Connectionist Bench (Sonar, Mines vs. Rocks), UCI Machine Learning Repository - R. P. Gorman, T. J. Sejnowski. CSV mirror: Jason Brownlee's `Datasets` repository on GitHub.

## Method
Neural network (MLP) in a scikit-learn pipeline (median imputation, standardization), stratified 5-fold cross-validation,
`alpha` tuned with a validation curve, final evaluation on a held-out 25% test set.

## Results
| Metric | Value |
|---|---|
| project | 07 |
| model | Neural network (MLP) |
| alpha | 1.000 |
| cv_roc_auc_mean | 0.908 |
| cv_roc_auc_std | 0.046 |
| test_accuracy | 0.904 |
| test_balanced_accuracy | 0.905 |
| test_macro_f1 | 0.904 |
| test_roc_auc | 0.948 |

## Key figures
![Learning curve](figures/fig06_learning_curve.png)
![Validation curve](figures/fig07_validation_curve.png)
![Confusion matrix](figures/fig08_confusion_matrix.png)
![ROC curve](figures/fig10_roc_curve.png)

## Technical insights
1. The network overfits, and the gap barely depends on alpha. Figure 6 shows training ROC AUC at 100% for every training size, with CV at 90.5% at 124 samples, a 9.5 point variance gap. Figure 7 shows CV ROC AUC flat at 0.906-0.908 for alpha from 0.00001 to 1, peaking at alpha = 1.0 (0.908 ± 0.046). Only alpha = 100 underfits (CV 0.843).
2. A small MLP beats the simple baselines, but by about one standard deviation. Figure 5 shows MLP 0.906 vs logistic regression 0.847 on the same folds. The +0.059 gap is about the fold-to-fold spread; Figure 4 shows single folds ranging from 0.832 to 0.954.
3. The model ranks well, but the default threshold misses mines. Figure 10 shows a test AUC of 0.948, yet Figure 8 shows 3 of 28 mines missed at threshold 0.5 (mine recall 0.893). For a safety application the threshold should be lowered (FPR 0.08 → ~0.21 for TPR 0.93).

## Limitations and next steps
Very small dataset: 208 samples and 52 test samples, so every metric is uncertain by about ±0.05.
Signals were recorded from a few objects at many angles, and the CSV does not identify the object, so near-duplicate returns can sit in both train and test folds, which can make scores optimistic. The 0.5 threshold is not cost-aware.
Next step: repeated nested cross-validation on NRP (10 × 5-fold) with a grid over alpha, hidden size, PCA components and the decision threshold, choosing the threshold for a target mine recall of ≥ 0.95.
## How to reproduce
Open `Project_07_sonar_mines_vs_rocks.ipynb` on NRP JupyterHub and run all cells (Kernel → Restart & Run All).
