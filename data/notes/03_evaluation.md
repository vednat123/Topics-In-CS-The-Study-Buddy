# Model Evaluation

## Classification Metrics

### Accuracy

Accuracy = (Correct Predictions) / (Total Predictions)

Simple but can be misleading for imbalanced datasets.

### Confusion Matrix

A table showing:
- True Positives (TP): Correctly predicted positive
- True Negatives (TN): Correctly predicted negative
- False Positives (FP): Incorrectly predicted positive (Type I error)
- False Negatives (FN): Incorrectly predicted negative (Type II error)

### Precision and Recall

**Precision** = TP / (TP + FP)
- Of all positive predictions, how many are correct?
- Important when false positives are costly

**Recall (Sensitivity)** = TP / (TP + FN)
- Of all actual positives, how many did we catch?
- Important when false negatives are costly

### F1 Score

F1 = 2 * (Precision * Recall) / (Precision + Recall)

Harmonic mean of precision and recall. Useful when you need balance.

### ROC and AUC

**ROC Curve**: Plots True Positive Rate vs False Positive Rate at various thresholds.

**AUC (Area Under Curve)**: Measures overall model performance. 
- 0.5 = random guessing
- 1.0 = perfect classifier

## Regression Metrics

### Mean Squared Error (MSE)

MSE = (1/n) * Σ(y - ŷ)²

Penalizes large errors heavily. Units are squared.

### Root Mean Squared Error (RMSE)

RMSE = √MSE

Same units as target variable. More interpretable.

### Mean Absolute Error (MAE)

MAE = (1/n) * Σ|y - ŷ|

Less sensitive to outliers than MSE.

### R² Score

R² = 1 - (SS_res / SS_tot)

Proportion of variance explained. 1.0 is perfect, 0 means no better than mean.

## Cross-Validation

Cross-validation provides more reliable performance estimates.

**K-Fold CV**:
1. Split data into K folds
2. Train on K-1 folds, test on 1 fold
3. Repeat K times
4. Average the results

Common choices: K=5 or K=10

**Stratified K-Fold**: Maintains class proportions in each fold. Important for imbalanced data.

**Leave-One-Out**: K equals number of samples. Computationally expensive but unbiased.

## Hyperparameter Tuning

**Grid Search**: Try all combinations of hyperparameters. Exhaustive but slow.

**Random Search**: Sample random combinations. Often finds good solutions faster.

**Bayesian Optimization**: Uses probabilistic model to guide search. More efficient for expensive evaluations.
