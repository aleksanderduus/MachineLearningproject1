# INF264 Project 1 — Decision Trees and Random Forests

## Overview
This project implements a Decision Tree and a Random Forest from scratch in NumPy and evaluates them fairly against scikit-learn baselines. The workflow includes model selection via GridSearchCV, a held-out test evaluation, and model-agnostic permutation feature importance.

## Dataset
- File: `letters.csv`
- Samples: 2000, Features: 16, Classes: 6

## Implementations
- Custom `DecisionTree` supporting:
  - Criteria: `gini` and `entropy`
  - Feature subsampling via `max_features` (None, "sqrt", "log2", or integer)
  - Robust stopping: pure labels, identical rows, and `max_depth`
- Custom `RandomForest` supporting:
  - Bagging with bootstrapped samples
  - Random feature selection per split (`max_features`)
  - Majority-vote prediction across trees

Both custom models are wrapped into sklearn-compatible estimators (`MyDecisionTree`, `MyRandomForest`) for compatible use with GridSearchCV.

## Reproducible Model Selection
- Split: Stratified train/test split with `random_state=42` (test_size=0.2)
- CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Search: `GridSearchCV` with `scoring={"accuracy", "f1_macro"}`, `refit="accuracy"`
- Fairness: same folds, scoring, and seeds across custom and sklearn baselines

### Tuned Hyperparameters
- DecisionTree: `max_depth = {None, 5, 10, 15}`, `criterion = {gini, entropy}`, `max_features = {None, "sqrt", "log2", features//2}`
- RandomForest: `n_estimators = {25, 50, 100}`, `max_depth = {None, 5, 10}`, `criterion = {gini, entropy}`, `max_features = {"sqrt", "log2", features//2}`

## Permutation Feature Importance
We implemented model-agnostic permutation importance:
1. Compute a baseline score (accuracy) on the evaluation set.
2. For each feature, repeat K times:
   - Randomly permute that feature’s column in X, leaving others intact.
   - Measure the new score.
3. The feature’s importance is the mean drop in score across repeats.

### Interpretation and Limitations
- Interpretation: higher Δ accuracy means the model relied more on that feature on the evaluated data.
- Correlated features: permutation importance can understate a feature’s role if another correlated feature can substitute for it; importance can be “shared.”
- Locality: importances reflect this specific trained model and dataset split; different splits or models can shift rankings.
- Variance: single-run estimates can be noisy; we used multiple repeats (e.g., 30) to stabilize results.

## How to Run
1. Open `run_experiments.ipynb` and run cells top-to-bottom.
2. The notebook performs data loading, train/test split, GridSearchCV for custom and sklearn models, test evaluation, and plots permutation importance.

## Notes
- For strict reproducibility, prefer `n_jobs=1` and fixed seeds.
