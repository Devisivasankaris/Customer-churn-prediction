s = open("app.py").read()

s = s.replace("import streamlit as st\n", """import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split
""")
s = s.replace('["Score a customer", "Explore the data", "Score a file"]',
              '["Score a customer", "Explore the data", "Score a file", "Plan retention", "Model performance"]')
s = s.replace('data_tab, batch_tab = ', 'data_tab, batch_tab, plan_tab, model_tab = ')

s = s.replace('st.write("Likely to leave." if score >= 0.5 else "Likely to stay.")', '''if score >= 0.6:
        st.error("High risk. Contact this customer soon.")
    elif score >= 0.3:
        st.warning("Medium risk. Worth a check-in.")
    else:
        st.success("Low risk. No action needed.")''')

s = s[:s.index("with score_tab, st.expander")] + '''# Same split as train.py, so these customers were not used to fit the model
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
'''
s = s.replace("import joblib\n", "import joblib\nimport numpy as np\n")
open("app.py", "w").write(s)

import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook(cells=[
    md("# Exploring customer churn\nWhich customers leave, and what do they have in common?"),
    code('import numpy as np\nimport pandas as pd\nimport seaborn as sns\nimport matplotlib.pyplot as plt\n\nsns.set_theme(style="whitegrid")\ndf = pd.read_csv("../data/telco.csv")\ndf["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")\ndf["left"] = np.where(df["Churn"] == "Yes", 1, 0)\nprint(df.shape, f"churn rate {df.left.mean():.1%}")\ndf.isna().sum()[lambda s: s > 0]'),
    md("## Contract and payment method"),
    code('fig, axes = plt.subplots(1, 2, figsize=(12, 4))\nfor ax, col in zip(axes, ["Contract", "PaymentMethod"]):\n    sns.barplot(df, x="left", y=col, errorbar=None, color="#1f4e5f", ax=ax)\n    ax.set_xlabel("Share who left")\nplt.tight_layout()'),
    md("## Tenure and monthly charges"),
    code('fig, axes = plt.subplots(1, 2, figsize=(12, 4))\nfor ax, col in zip(axes, ["tenure", "MonthlyCharges"]):\n    sns.histplot(df, x=col, hue="Churn", element="step", stat="density", common_norm=False, ax=ax)\nplt.tight_layout()'),
    md("## Numeric correlations"),
    code('sns.heatmap(df[["tenure", "MonthlyCharges", "TotalCharges", "left"]].corr(), annot=True, fmt=".2f", cmap="vlag", center=0);'),
    md("## My observations\n_Write two or three findings here in your own words._"),
])
import os
os.makedirs("notebooks", exist_ok=True)
nbf.write(nb, "notebooks/exploration.ipynb")
