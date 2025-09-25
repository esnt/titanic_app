# app.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.inspection import permutation_importance

# -----------------------------
# Page Configuration & Styling
# -----------------------------
st.set_page_config(
    page_title="Titanic Survival Explorer",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Subtle polish: compact header + softer container look
st.markdown("""
<style>
/* tighten top padding */
.block-container { padding-top: 1.2rem; }
[data-testid="stMetricValue"] { font-size: 1.4rem; }
/* nicer expander look */
details>summary { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Data
# -----------------------------
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    df = pd.read_csv(url)
    # Minimal preprocessing
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["SurvivalStatus"] = df["Survived"].map({0: "Did Not Survive", 1: "Survived"})
    return df

df = load_data()

# Model feature config
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
CATEGORICAL = ["Sex", "Embarked", "Pclass"]
NUMERIC = ["Age", "SibSp", "Parch", "Fare"]

@st.cache_resource
def train_models(data: pd.DataFrame):
    X = data[FEATURES].copy()
    y = data["Survived"].astype(int).values

    preproc = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
         ("num", "passthrough", NUMERIC)]
    )

    log_reg = Pipeline([
        ("prep", preproc),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    rf = Pipeline([
        ("prep", preproc),
        ("clf", RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced"
        )),
    ])

    log_reg.fit(X, y)
    rf.fit(X, y)

    # Lightweight context for users
    auc_lr = cross_val_score(log_reg, X, y, cv=5, scoring="roc_auc").mean()
    auc_rf = cross_val_score(rf, X, y, cv=5, scoring="roc_auc").mean()

    return {
        "Logistic Regression": {"model": log_reg, "auc": auc_lr},
        "Random Forest": {"model": rf, "auc": auc_rf},
    }

MODELS = train_models(df)

# -----------------------------
# App Title
# -----------------------------
st.title("🚢 Titanic Survival Explorer")
st.caption("A tidy two-tab app for quick EDA and model-based **fictional passenger** predictions.")
st.caption("⬅️ Expand sidebar for a glossary of terms.")

# -----------------------------
# Tabs
# -----------------------------
tab_explore, tab_model = st.tabs(["🔎 Explore", "🧪 Model Predictions"])



# =============================
# Explore (minimal + focused)
# =============================
with tab_explore:
    # --- Overview KPIs ---
    st.subheader("Overview")
    c1, c2, c3, c4 = st.columns(4)
    total_pax = len(df)
    overall_survival = df["Survived"].mean() * 100
    median_age = df["Age"].median()
    median_fare = df["Fare"].median()
    with c1:
        st.metric("Passengers", f"{total_pax}")
    with c2:
        st.metric("Overall Survived", f"{overall_survival:.1f}%")
    with c3:
        st.metric("Median Age", f"{median_age:.1f}")
    with c4:
        st.metric("Median Fare (£)", f"{median_fare:.2f}")

    with st.expander("About the data", expanded=False):
        st.markdown(
            "- Source: Kaggle’s classic Titanic dataset (via DataScienceDojo mirror)\n"
            "- Target: **Survived** (1) vs **Did Not Survive** (0)\n"
            "- Key fields: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked"
        )
        st.dataframe(df.sample(10).sort_index(), use_container_width=True)

    st.markdown("---")

    # --- One visualization at a time ---
    st.subheader("Quick Look")
    viz_type = st.selectbox(
        "Choose a view",
        [
            "Survival rate by category",
            "Age distribution by survival",
            "Fare vs Age (hover for names)",
            "Empirical survival for a simple profile",
        ],
        index=0
    )

    color_map = {'Survived': '#2ca02c', 'Did Not Survive': '#d62728'}

    if viz_type == "Survival rate by category":
        by = st.radio("Group by", ["Sex", "Pclass", "Embarked"], horizontal=True)

        # compute counts, then normalize to percent manually
        g = df.groupby([by, "SurvivalStatus"]).size().reset_index(name="count")
        g["percent"] = g.groupby(by)["count"].transform(lambda x: 100 * x / x.sum())

        fig = px.bar(
            g, x=by, y="percent", color="SurvivalStatus",
            barmode="stack",
            labels={"percent": "Percent of group"},
            title=f"Survival rate by {by}",
            color_discrete_map=color_map
        )
        fig.update_layout(title_x=0.5, legend_title_text="")
        fig.update_yaxes(range=[0, 100], ticksuffix="%")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("What to notice"):
            st.markdown(
                "- Percent-stacked bars make **rates** clear (not just counts).\n"
                "- Expect higher survival among **females** and **1st class**."
            )

    elif viz_type == "Age distribution by survival":
        bins = st.slider("Number of bins", 10, 80, 40)
        fig = px.histogram(
            df, x="Age", color="SurvivalStatus", nbins=bins, marginal="box",
            title="Age distribution by survival",
            labels={"Age": "Age"},
            color_discrete_map=color_map
        )
        fig.update_layout(title_x=0.5, legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("What to notice"):
            st.markdown(
                "- Younger passengers (including many children) show different survival patterns.\n"
                "- The boxplot helps compare medians and spread."
            )

    elif viz_type == "Fare vs Age (hover for names)":
        fig = px.scatter(
            df, x="Age", y="Fare", color="SurvivalStatus", hover_name="Name",
            title="Fare vs Age",
            labels={"Age": "Age", "Fare": "Fare (£)"},
            color_discrete_map=color_map
        )
        fig.update_layout(title_x=0.5, legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
        with st.expander("What to notice"):
            st.markdown(
                "- Higher fares correlate with higher class and often with higher survival.\n"
                "- Hover to inspect notable individual cases."
            )

    else:  # Empirical survival for a simple profile
        st.markdown("Estimate survival from **empirical neighbors** (group average), not a model.")
        cc1, cc2, cc3, cc4 = st.columns(4)
        with cc1:
            pclass = st.selectbox("Ticket Class", (1, 2, 3))
        with cc2:
            sex = st.radio("Gender", ("male", "female"), horizontal=True)
        with cc3:
            age = st.slider("Age", 0, 80, 30)
        with cc4:
            embarked = st.selectbox("Embarked", ("S", "C", "Q"),
                format_func=lambda v: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[v]
            )

        # narrow, readable filter
        filt = (
            (df["Pclass"] == pclass)
            & (df["Sex"] == sex)
            & (df["Embarked"] == embarked)
            & (df["Age"].between(age - 5, age + 5))
        )
        similar = df.loc[filt]

        st.markdown("##### Result")
        if len(similar) > 0:
            rate = 100 * similar["Survived"].mean()
            survived_similar = int(similar["Survived"].sum())
            st.metric(
                label=f"Empirical survival among similar passengers ({survived_similar}/{len(similar)} survived)",
                value=f"{rate:.1f}%"
            )
            st.progress(int(rate))
            with st.expander("Show matching passengers"):
                st.dataframe(
                    similar[["Name", "Age", "Pclass", "Sex", "Embarked", "SurvivalStatus"]],
                    use_container_width=True
                )
        else:
            st.info("No close matches found (±5 years). Try a broader age or different combo.")

# =============================
# Model Predictions (fictional)
# =============================
with tab_model:
    st.subheader("Fictional Passenger: Model Prediction")

    left, right = st.columns([2, 1])
    with left:
        model_name = st.selectbox("Choose a model", list(MODELS.keys()))
    with right:
        st.metric("CV ROC AUC (5-fold)", f"{MODELS[model_name]['auc']:.3f}")

    st.markdown("Define your fictional passenger:")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        m_pclass = st.selectbox("Ticket Class", (1, 2, 3), key="m_pclass")
        m_age = st.slider("Age", 0, 80, 30, key="m_age")
    with c2:
        m_sex = st.radio("Gender", ("male", "female"), horizontal=True, key="m_sex")
        m_emb = st.selectbox("Embarked", ("S", "C", "Q"),
                             key="m_emb",
                             format_func=lambda v: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[v])
    with c3:
        m_sibsp = st.number_input("Siblings/Spouses (SibSp)", 0, 8, 0, step=1)
        m_parch = st.number_input("Parents/Children (Parch)", 0, 9, 0, step=1)
    with c4:
        default_fare = {1: 84, 2: 20, 3: 13}[m_pclass]
        m_fare = st.number_input("Fare (£)", min_value=0.0, value=float(default_fare), step=1.0,
                                 help="Prefilled with ~class median.")

    def make_row():
        return pd.DataFrame([{
            "Pclass": m_pclass, "Sex": m_sex, "Age": m_age,
            "SibSp": m_sibsp, "Parch": m_parch, "Fare": m_fare, "Embarked": m_emb
        }])[FEATURES]

    clf = MODELS[model_name]["model"]
    X_row = make_row()
    proba = float(clf.predict_proba(X_row)[0, 1])  # P(Survived=1)

    st.markdown("##### Predicted survival probability")
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(proba * 100, 1),
        number={'suffix': "%"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"thickness": 0.3},
            "steps": [
                {"range": [0, 20], "color": "#ffdddd"},
                {"range": [20, 40], "color": "#ffe6cc"},
                {"range": [40, 60], "color": "#fff4cc"},
                {"range": [60, 80], "color": "#e6ffd9"},
                {"range": [80, 100], "color": "#d9ffe6"},
            ],
            "threshold": {"line": {"color": "black", "width": 2}, "thickness": 0.8, "value": round(proba * 100, 1)},
        },
        title={"text": "Chance of Survival"}
    ))
    gauge.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=0))
    st.plotly_chart(gauge, use_container_width=True)

    # Optional: quick feature importance peek
    with st.expander("How did the model decide? (feature importance)"):
        try:
            # Use permutation importance for a model-agnostic view (fast on small data)
            X = df[FEATURES]
            y = df["Survived"].astype(int).values
            # small n_repeats keeps it snappy
            perm = permutation_importance(clf, X, y, scoring="roc_auc", n_repeats=10, random_state=42)
            # Map back to readable names (after OHE, permutation_importance with Pipeline works on raw features)
            importances = pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False)
            st.bar_chart(importances)
            st.caption("Higher = more predictive (by permutation AUC drop).")
        except Exception as e:
            st.info("Importance plot unavailable for this model configuration.")

    st.caption("Model predictions are for a **fictional individual** and will differ from empirical group averages on the Explore tab.")

# -----------------------------
# Footer
# -----------------------------

# =========================
# Sidebar
# ============================
glossary_text = """

- **Survival Rate**  
  The percentage of passengers who lived compared to the total number in a group.  
  Example: if 40 out of 100 survived, the survival rate is 40%.

- **Pclass (Passenger Class)**  
  Ticket type: **1 = First class**, **2 = Second class**, **3 = Third class**.  
  Higher class meant nicer cabins, often closer to the lifeboats.

- **Embarked**  
  The port where a passenger got on the ship:  
  **S = Southampton**, **C = Cherbourg**, **Q = Queenstown**.

- **SibSp**  
  Number of **siblings** or **spouses** the passenger had on board.

- **Parch**  
  Number of **parents** or **children** the passenger had on board.

- **ROC AUC**  
  A score for how well a model separates survivors from non-survivors.  
  - **1.0** = perfect predictions  
  - **0.5** = no better than flipping a coin  
  - Higher is better.

- **CV (Cross-Validation)**  
  A way to test a model’s reliability by splitting the data into parts.  
  The model is trained on some parts and tested on others, then averaged.  
  This helps avoid “lucky” results from one particular split.

- **Logistic Regression**  
  A simple model that predicts probabilities (like survival chance) by finding weighted rules.  
  Think of it as a smarter yes/no calculator.

- **Random Forest**  
  A model made from many “decision trees.” Each tree makes a survival guess, and the forest combines them.  
  This teamwork usually makes the predictions stronger.

- **Permutation Importance**  
  A way to measure how important each input (like age, fare, or class) is to the model.  
  If shuffling a column makes the model much worse, that column is important.
"""
st.markdown("---")
with st.sidebar:
    st.markdown("ℹ️ Glossary of Terms")
    st.markdown(glossary_text)