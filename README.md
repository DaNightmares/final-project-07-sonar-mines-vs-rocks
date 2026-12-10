# Final Project 07 · Mines vs. Rocks: Sonar Classification with a Neural Network

**Student:** YOUR NAME · **Course:** CAP 4620 Artificial Intelligence, FAMU · **Ran on:** National Research Platform (NRP) JupyterHub

## Problem
(2-3 sentences: what is predicted, for whom, and why it matters)

## Dataset
Connectionist Bench (Sonar, Mines vs. Rocks), UCI Machine Learning Repository - R. P. Gorman, T. J. Sejnowski. CSV mirror: Jason Brownlee's `Datasets` repository on GitHub.

## Method
Neural network (MLP) in a scikit-learn pipeline (median imputation, standardization), stratified 5-fold cross-validation,
`alpha` tuned with a validation curve, final evaluation on a held-out 25% test set.

## Results
(paste the table printed by the last code cell of the notebook)

## Key figures
![Learning curve](figures/fig06_learning_curve.png)
![Validation curve](figures/fig07_validation_curve.png)
![Confusion matrix](figures/fig08_confusion_matrix.png)
![ROC curve](figures/fig10_roc_curve.png)

## Technical insights
1.
2.
3.

## Limitations and next steps

## How to reproduce
Open `Project_07_sonar_mines_vs_rocks.ipynb` on NRP JupyterHub and run all cells (Kernel → Restart & Run All).
