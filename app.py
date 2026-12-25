import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split

from train import load_data

st.set_page_config(page_title="Customer churn", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("models/churn.joblib")


@st.cache_data
def load_reference():
    X, y = load_data()
    with open("reports/metrics.json") as f:
        return X, float(y.mean()), json.load(f)


model = load_model()
X, base_rate, metrics = load_reference()

st.title("Customer churn")
st.write("Enter a customer’s account details to estimate how likely they are to leave.")

score_tab, data_tab, batch_tab, plan_tab, model_tab = st.tabs(["Score a customer", "Explore the data", "Score a file", "Plan retention", "Model performance"])
inputs, result = score_tab.columns([3, 2], gap="large")

with inputs:
    row = {c: (X[c].median() if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode()[0])
           for c in X.columns}
    a, b = st.columns(2)
    row["tenure"] = a.slider("Months as customer", 0, 72, 12)
    row["MonthlyCharges"] = b.slider("Monthly charges ($)", 18.0, 120.0, 70.0)
    row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
    for col, label, box in [
        ("Contract", "Contract", a), ("InternetService", "Internet service", b),
        ("PaymentMethod", "Payment method", a), ("TechSupport", "Tech support", b),
        ("OnlineSecurity", "Online security", a), ("PaperlessBilling", "Paperless billing", b),
    ]:
        row[col] = box.selectbox(label, sorted(X[col].unique()))
    # Keep add-ons consistent for customers without internet
    if row["InternetService"] == "No":
        for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                  "TechSupport", "StreamingTV", "StreamingMovies"]:
            row[c] = "No internet service"
    st.caption("Fields not shown use the most common value in the dataset. "
               "Total charges are estimated as months × monthly charges.")


def risk(record):
    return float(model.predict_proba(pd.DataFrame([record])[X.columns])[0, 1])


def reasons(record):
    """Score minus the average score when one field takes other customers' values."""
    sample = X.sample(200, random_state=42)
    effects = {}
    for col, label in [("tenure", "Months as customer"), ("MonthlyCharges", "Monthly charges"),
                       ("Contract", "Contract"), ("InternetService", "Internet service"),
                       ("PaymentMethod", "Payment method"), ("TechSupport", "Tech support"),
                       ("OnlineSecurity", "Online security"), ("PaperlessBilling", "Paperless billing")]:
        others = pd.DataFrame([record] * len(sample))[X.columns]
        others[col] = sample[col].to_numpy()
        if col in ("tenure", "MonthlyCharges"):
            others["TotalCharges"] = others["tenure"] * others["MonthlyCharges"]
        effects[label] = 100 * (risk(record) - model.predict_proba(others)[:, 1].mean())
    return pd.Series(effects).sort_values(key=abs, ascending=False).head(5)


with result:
    score = risk(row)
    st.metric("Churn risk score", f"{score * 100:.0f} / 100")
    st.progress(score)
    if score >= 0.6:
        st.error("High risk. Contact this customer soon.")
    elif score >= 0.3:
        st.warning("Medium risk. Worth a check-in.")
    else:
        st.success("Low risk. No action needed.")
    st.caption(f"{base_rate:.0%} of customers in the dataset left. The model was trained on "
               "balanced classes, so read the score as a ranking, not an exact probability.")

    st.subheader("Score by contract type")
    st.table(pd.DataFrame(
        {"Score": [f"{risk({**row, 'Contract': c}) * 100:.0f}" for c in sorted(X['Contract'].unique())]},
        index=sorted(X["Contract"].unique())))

    st.subheader("What moves this score")
    for label, points in reasons(row).items():
        st.write(f"{label}: {'raises' if points > 0 else 'lowers'} it by {abs(points):.0f} points")
    st.caption("Each field is compared with what other customers have. "
               "These effects don’t add up to the score, and they aren’t proof of cause.")

with data_tab:
    data = X.assign(left=load_data()[1] * 100)
    st.subheader("Percentage who left, by contract")
    st.bar_chart(data.groupby("Contract")["left"].mean(), y_label="% left")
    st.subheader("Percentage who left, by years as a customer")
    years = pd.cut(data["tenure"], [-1, 12, 24, 36, 48, 60, 72],
                   labels=["0–1", "1–2", "2–3", "3–4", "4–5", "5–6"])
    st.bar_chart(data.groupby(years, observed=True)["left"].mean(), y_label="% left")

with batch_tab:
    st.write("Upload a CSV with the same columns as the training data to rank customers by risk.")
    st.download_button("Download a sample file",
                       pd.read_csv("data/telco.csv").head(20).drop(columns="Churn").to_csv(index=False),
                       "sample_customers.csv", "text/csv")
    file = st.file_uploader("Customer file", type="csv")
    if file:
        try:
            batch = pd.read_csv(file)
            batch["TotalCharges"] = pd.to_numeric(batch["TotalCharges"], errors="coerce")
            batch.insert(0, "risk_score", (model.predict_proba(batch[X.columns])[:, 1] * 100).round())
        except (KeyError, ValueError):
            st.error("That file couldn’t be scored. Check its columns and values against the sample file.")
        else:
            ranked = batch.sort_values("risk_score", ascending=False)
            st.dataframe(ranked, hide_index=True)
            st.download_button("Download ranked customers", ranked.to_csv(index=False),
                               "ranked_customers.csv", "text/csv")

# Same split as train.py, so these customers were not used to fit the model
y = load_data()[1]
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
prob = model.predict_proba(X_test)[:, 1]

with plan_tab:
    st.write("Choose who gets a retention offer. The figures use test customers and your assumptions.")
    c1, c2, c3 = st.columns(3)
    cost = c1.number_input("Cost per offer ($)", 0, 1000, 50)
    value = c2.number_input("Value of a kept customer ($)", 0, 10000, 500)
    success = c3.slider("Leavers the offer keeps (%)", 0, 100, 30) / 100
    cuts = np.arange(5, 100, 5)
    gain = pd.Series([((prob >= t / 100) & (y_test == 1)).sum() * success * value
                      - (prob >= t / 100).sum() * cost for t in cuts], index=cuts)
    cut = st.slider("Send offers to scores of at least", 5, 95, int(gain.idxmax()), 5)
    target = prob >= cut / 100
    m1, m2, m3 = st.columns(3)
    m1.metric("Offers sent", int(target.sum()))
    m2.metric("Leavers reached", f"{(target & (y_test == 1)).sum() / y_test.sum():.0%}")
    m3.metric("Estimated net gain", f"${gain[cut]:,.0f}")
    st.line_chart(gain, x_label="Lowest score that gets an offer", y_label="Net gain ($)")
    st.caption(f"With these assumptions the highest gain is at a score of {gain.idxmax()}. "
               "This is illustrative, because the cut-off is chosen on the test set.")

with model_tab:
    st.write(f"{metrics['model']}, measured on customers it did not see during training.")
    st.table(pd.DataFrame(metrics["test"], index=["Test set"]))
    left, right = st.columns(2)
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, prob, ax=ax, name=metrics["model"])
    left.pyplot(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, prob >= 0.5, ax=ax, colorbar=False,
                                            display_labels=["Stayed", "Left"], cmap=sns.light_palette("#1f4e5f", as_cmap=True))
    right.pyplot(fig)
    st.image("reports/importance.png")
