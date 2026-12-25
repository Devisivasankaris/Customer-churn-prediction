# Customer churn prediction

Estimates how likely a telecom customer is to leave, with a small Streamlit app for trying different account details.

## Results

Data: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) sample, 7,043 customers.

| Model | Cross-validated ROC-AUC |
| --- | --- |
| Logistic Regression | 0.845 |
| Random Forest | 0.840 |
| XGBoost | 0.846 |

XGBoost on the 20% test set: precision 0.56, recall 0.70, F1 0.62, ROC-AUC 0.84.

The three models are very close, so Logistic Regression is a reasonable choice if explainability matters most.

![Feature importance](reports/importance.png)

## What the app does

- Scores one customer and shows what moves the score.
- Charts churn in the data and ranks an uploaded CSV.
- Estimates the net gain of a retention offer under your own assumptions.
- Shows the ROC curve, confusion matrix and feature importance.

The exploration is in `notebooks/exploration.ipynb`.

## Run it

    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Limitations

- SMOTE balances the training data, so app scores are not calibrated probabilities.
- The 0.5 cut-off is a default. A real team would set it from the cost of a retention offer.
- This is one static sample, with no time-based validation.


Thankyou