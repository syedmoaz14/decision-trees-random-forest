# 🌳 Decision Trees & Random Forest

Part of my AI Engineer learning journey — one algorithm, one notebook, one GitHub push.

## What This Covers

- Decision tree visualization and Gini impurity
- Overfitting in decision trees (depth vs accuracy)
- Random Forest and ensemble learning
- Feature importance for feature selection
- Hyperparameter tuning with GridSearchCV
- Random Forest for regression (House Prices)
- Final challenge: best classifier for Titanic survival

## Datasets

- **Titanic** — classification (survived / died)
- **House Prices** — regression (sale price prediction)

## Results

| Model | CV F1 |
|-------|-------|
| Logistic Regression | ~0.77 |
| SVM (RBF) | ~0.75 |
| Decision Tree | ~0.74 |
| Random Forest (tuned) | ~0.78 |

**Key finding:** Sex, Fare, and Age are the top 3 survival predictors. Feature selection with top 5 features matched or exceeded full-feature performance — confirming the least important features added noise, not signal.

## Key Concepts Learned

- Gini impurity measures how mixed a node is (0 = pure, 0.5 = fully mixed)
- Deeper trees overfit — always tune `max_depth`
- Random Forest beats single trees by averaging errors across many trees
- Feature importance is free from Random Forest — use it to guide feature engineering
- Tree-based models don't need StandardScaler (unlike SVM and Logistic Regression)

## Stack

Python · scikit-learn · pandas · numpy · matplotlib · seaborn
