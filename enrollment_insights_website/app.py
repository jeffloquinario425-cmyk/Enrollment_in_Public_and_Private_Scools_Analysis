    from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, mean_absolute_error,
    mean_squared_error, r2_score
)

st.set_page_config(page_title="Enrollment Insights & Prediction", page_icon="🎓", layout="wide")

st.markdown("""
<style>
.main {background-color:#f7f9fc;}
.block-container {padding-top:2rem; padding-bottom:2rem;}
.hero {padding:1.5rem 1.8rem; border-radius:18px; background:linear-gradient(120deg,#193b68,#3976a8); color:white; margin-bottom:1.2rem;}
.hero h1 {color:white; margin:0;}
.hero p {color:#e9f2fb; margin:.4rem 0 0 0;}
div[data-testid="stMetric"] {background:white; padding:14px; border-radius:12px; border:1px solid #e6ebf2;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🎓 Enrollment Insights & Prediction</h1>
<p>Explore public and private education enrollment data, compare machine-learning models, and view five-year enrollment-level forecasts.</p>
</div>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "enrollment_in_private_and_public.csv"

@st.cache_data
def load_csv(file_source):
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    for enc in encodings:
        try:
            if hasattr(file_source, "seek"):
                file_source.seek(0)
            return pd.read_csv(
                file_source,
                encoding=enc,
                sep=None,
                engine="python",
                on_bad_lines="warn"
            )
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode CSV using UTF-8, CP1252, or Latin-1.")

uploaded = st.sidebar.file_uploader("Upload enrollment CSV (optional)", type=["csv"])

try:
    if uploaded is not None:
        data = load_csv(uploaded)
    elif DEFAULT_CSV.exists():
        data = load_csv(DEFAULT_CSV)
    else:
        st.warning(
            "Default file enrollment_in_private_and_public.csv was not found next to app.py. "
            "Upload a CSV in the sidebar to continue."
        )
        st.stop()
except Exception as e:
    st.error(f"Could not read the CSV file: {e}")
    st.stop()
    # Normalize column headers and map common variants to expected names
data.columns = [str(c).strip() for c in data.columns]

lower_map = {c.lower().replace(" ", "").replace("-", ""): c for c in data.columns}

column_aliases = {
    "Type_Code": [
        "type_code", "type", "school_type", "school_type_code",
        "sector", "public_or_private", "type_id"
    ],
    "Level_Code": [
        "level_code", "level", "education_level", "education_level_code",
        "grade_level", "level_id"
    ],
    "Year_Code": [
        "year_code", "year", "academic_year", "school_year", "sy", "year_id"
    ],
    "Enrollment": [
        "enrollment", "enrolment", "total_enrollment", "students", "count", "value"
    ],
}

rename_dict = {}
for target_col, aliases in column_aliases.items():
    if target_col not in data.columns:
        for alias in aliases:
            if alias in lower_map:
                rename_dict[lower_map[alias]] = target_col
                break

if rename_dict:
    data = data.rename(columns=rename_dict)

required = ["Type_Code", "Level_Code", "Year_Code", "Enrollment"]
missing = [c for c in required if c not in data.columns]
if missing:
    st.error("The CSV is missing required columns: " + ", ".join(missing))
    st.stop()

data = data[required].copy()
for col in required:
    data[col] = pd.to_numeric(data[col], errors="coerce")
data = data.dropna()
data = data[data["Enrollment"] >= 0]
if len(data) < 12:
    st.error("The dataset needs at least 12 valid rows to train and evaluate the models.")
    st.stop()

data[["Type_Code", "Level_Code", "Year_Code"]] = data[["Type_Code", "Level_Code", "Year_Code"]].astype(int)
data["Type_Code"] = data["Type_Code"].astype(str)
data["Level_Code"] = data["Level_Code"].astype(str)
data["Year_Code"] = data["Year_Code"].astype(str)

st.sidebar.header("Filters")
type_options = sorted(data.Type_Code.unique())
level_options = sorted(data.Level_Code.unique())
chosen_types = st.sidebar.multiselect("School type code", type_options, default=type_options)
chosen_levels = st.sidebar.multiselect("Education level code", level_options, default=level_options)
filtered = data[data.Type_Code.isin(chosen_types) & data.Level_Code.isin(chosen_levels)].copy()
if filtered.empty:
    st.warning("No records match the selected filters. Select at least one type and one education level.")
    st.stop()

total = filtered.Enrollment.sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total enrollment", f"{total:,.0f}")
c2.metric("Records", f"{len(filtered):,}")
c3.metric("School type codes", filtered.Type_Code.nunique())
c4.metric("Education levels", filtered.Level_Code.nunique())

tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "📈 Visualizations", "🤖 Model Evaluation", "🔮 5-Year Forecast"])

with tab1:
    st.subheader("Dataset")
    st.caption("The supplied CSV contains Type_Code, Level_Code, Year_Code, and Enrollment. Code labels are kept as codes because descriptive mappings are not included in the file.")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("Download filtered data", filtered.to_csv(index=False).encode("utf-8"), "filtered_enrollment.csv", "text/csv")
    st.subheader("Enrollment by academic-year code")
    yearly = filtered.groupby("Year_Code", as_index=False).Enrollment.sum().sort_values("Year_Code")
    fig = px.line(yearly, x="Year_Code", y="Enrollment", markers=True, title="Total Enrollment by Year Code")
    fig.update_layout(xaxis_title="Year code", yaxis_title="Enrollment")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Enrollment visualizations")
    left, right = st.columns(2)
    level_totals = filtered.groupby("Level_Code", as_index=False).Enrollment.sum()
    fig1 = px.bar(level_totals, x="Level_Code", y="Enrollment", color="Level_Code", title="Total Enrollment by Education Level Code")
    left.plotly_chart(fig1, use_container_width=True)
    type_totals = filtered.groupby("Type_Code", as_index=False).Enrollment.sum()
    fig2 = px.pie(type_totals, names="Type_Code", values="Enrollment", hole=.35, title="Enrollment Share by School Type Code")
    right.plotly_chart(fig2, use_container_width=True)
    fig3 = px.histogram(filtered, x="Enrollment", nbins=25, title="Distribution of Enrollment")
    st.plotly_chart(fig3, use_container_width=True)
    fig4 = px.scatter(filtered, x="Year_Code", y="Enrollment", color="Type_Code", size="Enrollment",
                      hover_data=["Level_Code"], title="Enrollment by Year, Type, and Level")
    st.plotly_chart(fig4, use_container_width=True)

model_data = data.copy()
X = model_data[["Type_Code", "Level_Code", "Year_Code"]]
y = model_data["Enrollment"]
try:
    y_class = pd.qcut(y, q=3, labels=["Low", "Medium", "High"], duplicates="drop")
    if len(pd.Series(y_class).dropna().unique()) != 3:
        raise ValueError("Could not create three enrollment classes from the data.")
except Exception as e:
    st.error(f"Unable to create Low/Medium/High classes: {e}")
    st.stop()

X_train, X_test, yc_train, yc_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)
encoder = OneHotEncoder(handle_unknown="ignore")
X_train_enc = encoder.fit_transform(X_train)
X_test_enc = encoder.transform(X_test)

models = {
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=5),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000)
}
results, fitted, predictions = [], {}, {}
for name, model in models.items():
    model.fit(X_train_enc.toarray() if hasattr(X_train_enc, "toarray") else X_train_enc, yc_train)
    pred = model.predict(X_test_enc.toarray() if hasattr(X_test_enc, "toarray") else X_test_enc)
    fitted[name], predictions[name] = model, pred
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(yc_test, pred),
        "Precision": precision_score(yc_test, pred, average="macro", zero_division=0),
        "Recall": recall_score(yc_test, pred, average="macro", zero_division=0),
        "F1-score": f1_score(yc_test, pred, average="macro", zero_division=0)
    })
metrics = pd.DataFrame(results)

with tab3:
    st.subheader("Classification model comparison")
    st.caption("Enrollment values are grouped into Low, Medium, and High using three quantile-based groups. All classifiers use Type_Code, Level_Code, and Year_Code.")
    st.dataframe(metrics.style.format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1-score"]}), use_container_width=True, hide_index=True)
    metric_long = metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")
    st.plotly_chart(px.bar(metric_long, x="Model", y="Score", color="Metric", barmode="group", range_y=[0, 1],
                           title="Classification Performance Comparison"), use_container_width=True)
    selected_model = st.selectbox("Choose a model to inspect", list(models.keys()))
    cm = confusion_matrix(yc_test, predictions[selected_model], labels=["Low", "Medium", "High"])
    fig_cm = px.imshow(cm, text_auto=True, x=["Low", "Medium", "High"], y=["Low", "Medium", "High"],
                       color_continuous_scale="Blues", labels=dict(x="Predicted label", y="Actual label", color="Count"),
                       title=f"{selected_model} Confusion Matrix")
    st.plotly_chart(fig_cm, use_container_width=True)
    st.markdown("Classification report")
    report = classification_report(yc_test, predictions[selected_model], labels=["Low", "Medium", "High"], zero_division=0, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)

    st.divider()
    st.subheader("Support Vector Regression (SVR)")
    st.caption("SVR predicts a numeric enrollment value. Its scores are calculated from a separate 80/20 train-test split.")
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, y, test_size=0.2, random_state=42)
    svr = Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["Type_Code", "Level_Code", "Year_Code"])])),
        ("scale", StandardScaler(with_mean=False)),
        ("model", SVR(kernel="rbf", C=1e6, epsilon=0.1))
    ])
    svr.fit(Xr_train, yr_train)
    yr_pred = svr.predict(Xr_test)
    mae = mean_absolute_error(yr_test, yr_pred)
    rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
    r2 = r2_score(yr_test, yr_pred)
    a, b, c = st.columns(3)
    a.metric("MAE", f"{mae:,.2f}")
    b.metric("RMSE", f"{rmse:,.2f}")
    c.metric("R² score", f"{r2:.3f}")
    scatter = pd.DataFrame({"Actual": yr_test, "Predicted": yr_pred})
    st.plotly_chart(px.scatter(scatter, x="Actual", y="Predicted", title="SVR: Predicted vs Actual Enrollment"), use_container_width=True)

with tab4:
    st.subheader("Upcoming five-year enrollment-level forecast")
    st.caption("Following the notebook, future Year_Code values 10–14 are labeled 2024–2025 through 2028–2029. These are predicted categories, not exact enrollment counts.")
    year_map = {10: "2024-2025", 11: "2025-2026", 12: "2026-2027", 13: "2027-2028", 14: "2028-2029"}
    available_types = sorted(model_data.Type_Code.unique())
    available_levels = sorted(model_data.Level_Code.unique())
    future = pd.DataFrame([
        {"Type_Code": t, "Level_Code": l, "Year_Code": str(ycode)}
        for ycode in range(10, 15) for t in available_types for l in available_levels
    ])
    future_enc = encoder.transform(future[["Type_Code", "Level_Code", "Year_Code"]])
    future["Decision Tree Prediction"] = fitted["Decision Tree"].predict(future_enc.toarray() if hasattr(future_enc, "toarray") else future_enc)
    future["Random Forest Prediction"] = fitted["Random Forest"].predict(future_enc.toarray() if hasattr(future_enc, "toarray") else future_enc)
    future["Academic Year"] = future.Year_Code.astype(int).map(year_map)
    shown = future[["Academic Year", "Type_Code", "Level_Code", "Decision Tree Prediction", "Random Forest Prediction"]]
    st.dataframe(shown, use_container_width=True, hide_index=True)
    st.download_button("Download five-year predictions", shown.to_csv(index=False).encode("utf-8"), "five_year_enrollment_predictions.csv", "text/csv")
    model_choice = st.radio("Forecast model", ["Decision Tree Prediction", "Random Forest Prediction"], horizontal=True)
    counts = future.groupby(["Academic Year", model_choice]).size().reset_index(name="Number of predictions")
    fig = px.bar(counts, x="Academic Year", y="Number of predictions", color=model_choice, barmode="group",
                 category_orders={"Academic Year": list(year_map.values()), model_choice: ["Low", "Medium", "High"]},
                 title=f"Five-Year Forecast Distribution — {model_choice.replace(' Prediction', '')}")
    st.plotly_chart(fig, use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("Project dashboard based on the uploaded notebook and enrollment CSV.")
st.caption("Note: The CSV provides numeric codes but no codebook explaining the names of school types or education levels. The dashboard therefore displays the original codes without guessing their meanings.")
st.sidebar.markdown("---")
st.sidebar.caption("Project dashboard based on the uploaded notebook and enrollment CSV.")
st.caption("Note: The CSV provides numeric codes but no codebook explaining the names of school types or education levels. The dashboard therefore displays the original codes without guessing their meanings.")
