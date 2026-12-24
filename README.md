# Credit Card Fraud Detection
 
Flags fraudulent card transactions and chooses the alert threshold by cost instead of using 0.5.
 
## Data
 
[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from ULB: 284,807 transactions, 492 of them fraud (0.17%). V1 to V28 are anonymised PCA components.
 
## Method
 
- Stratified 60/20/20 split into train, validation and test. The scaler is fitted on training data only.
- Models: a Keras neural network (32, 16, 1 units, dropout, early stopping, class weights), logistic regression (balanced class weights) and XGBoost (depth and learning rate chosen by validation PR-AUC).
- Main metric: PR-AUC, because accuracy hides missed fraud when classes are this imbalanced.
- Cost: each alert costs 5 to review, and each missed fraud loses the transaction amount. Each model's threshold is chosen on validation data.
 
## Results
 
Test set: 99 frauds. With no alerts at all, the cost is 9,874.
 
| Model               | PR-AUC | Precision | Recall | Cost  |
|---------------------|--------|-----------|--------|-------|
| XGBoost             | 0.866  | 0.929     | 0.798  | 2,994 |
| Logistic regression | 0.758  | 0.853     | 0.818  | 2,986 |
| Neural network      | 0.730  | 0.876     | 0.788  | 3,026 |

![Model comparison](model_comparison.png)
 
XGBoost ranked fraud best. Costs were similar across models, so there is no clear winner on cost. The neural network did not beat the simpler models.
 
## Run it
 
1. Open `fraud_detection.ipynb` in Google Colab.
2. Choose **Runtime > Run all**.
 
The data downloads through `kagglehub`, which may ask for Kaggle credentials.
 
## Limitations
 
- There are few test frauds, so small differences may be chance.
- The cost calculation assumes every reviewed fraud is stopped.
- The split is random, not by time.
- The test set was looked at several times, including before the threshold search was changed, so results may be slightly optimistic.
- The neural network was not tuned, and its results vary between training runs.
- Class weighting inflates scores, so they should not be read as probabilities.
 
## Next steps
 
- Try review fees of 1, 5 and 20.
- Calibrate the probabilities.
- Test a split by time.
 
