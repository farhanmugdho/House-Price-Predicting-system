import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

from main import DATA_PATH, MODEL_PATH, prepare_input, train, _categorical_cols

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")

st.title("🏠 House Price Prediction System")
st.write(
    "Predict house prices using machine learning (SVR, Random Forest, Linear Regression). "
    "This app uses the trained model saved in `models/best_model.pkl`."
)

@st.cache_resource(show_spinner=False)
def load_artifact():
    if not MODEL_PATH.exists():
        return train(show_plots=False, data_path=DATA_PATH)
    return joblib.load(MODEL_PATH)

# Ensure model exists / load it
with st.spinner("Loading model..."):
    artifact = load_artifact()

model = artifact["model"]
model_name = artifact["model_name"]
metrics = artifact.get("metrics", {})
feature_columns = artifact["feature_columns"]
categorical_columns = artifact["categorical_columns"]
encoder = artifact["encoder"]
comparison = artifact.get("comparison", [])

# Load dataset for defaults/options
@st.cache_data
def load_dataset():
    return pd.read_excel(DATA_PATH)

df = load_dataset()
raw = df.drop(columns=["Id"], errors="ignore").copy()
# Use rows that have the needed feature columns (excluding SalePrice)
feature_source = raw.drop(columns=["SalePrice"], errors="ignore").dropna()
if feature_source.empty:
    feature_source = raw.drop(columns=["SalePrice"], errors="ignore").fillna(0)

# Sidebar: model info
st.sidebar.header("Model")
st.sidebar.write(f"**Best model:** {model_name}")
if metrics:
    st.sidebar.metric("MAPE (lower is better)", f"{metrics.get('mape', 0):.4f}")
    st.sidebar.write(f"MAE: {metrics.get('mae', 0):,.2f}")
    st.sidebar.write(f"R²: {metrics.get('r2', 0):.4f}")

if comparison:
    st.sidebar.subheader("Model comparison")
    st.sidebar.dataframe(pd.DataFrame(comparison).sort_values("mape"), hide_index=True, use_container_width=True)

st.sidebar.divider()
if st.sidebar.button("Retrain model"):
    with st.spinner("Retraining..."):
        artifact = train(show_plots=False, data_path=DATA_PATH)
        st.cache_resource.clear()
    st.success("Model retrained. Reloading...")
    st.rerun()

st.sidebar.divider()
st.sidebar.header("About")
st.sidebar.info(
    "**House Price Prediction System**\n\n"
    "A machine learning web app that estimates house sale prices from property features.\n\n"
    "- **Models:** Linear Regression, Random Forest, SVR (best model selected by MAPE)\n"
    "- **Stack:** Python, scikit-learn, Pandas, Streamlit\n"
    "- **Features:** live prediction, model comparison, one-click retraining, EDA visuals\n"
    "- **Author:** Farhan Intesar Mugdho\n"
    "- **Source:** [GitHub repository](https://github.com/farhanmugdho/House-Price-Predicting-system)\n"
)

# Main layout
col_form, col_info = st.columns([1.2, 1])

with col_form:
    st.subheader("Enter house details")
    with st.form("predict_form"):
        c1, c2 = st.columns(2)

        # Numeric inputs
        with c1:
            ms_subclass = st.number_input(
                "MSSubClass (dwelling type)", min_value=20, max_value=190, value=int(feature_source["MSSubClass"].median()), step=5
            )
            lot_area = st.number_input("LotArea (sq ft)", min_value=0, max_value=500000, value=int(feature_source["LotArea"].median()), step=100)
            overall_cond = st.slider("OverallCond (1-10)", 1, 10, int(feature_source["OverallCond"].median()))
            year_built = st.number_input("YearBuilt", min_value=1800, max_value=2026, value=int(feature_source["YearBuilt"].median()), step=1)
        with c2:
            year_remod = st.number_input("YearRemodAdd", min_value=1800, max_value=2026, value=int(feature_source["YearRemodAdd"].median()), step=1)
            bsmt_fin_sf2 = st.number_input("BsmtFinSF2 (sq ft)", min_value=0.0, max_value=10000.0, value=float(feature_source["BsmtFinSF2"].median()), step=10.0)
            total_bsmt_sf = st.number_input("TotalBsmtSF (sq ft)", min_value=0.0, max_value=10000.0, value=float(feature_source["TotalBsmtSF"].median()), step=10.0)

        # Categorical inputs
        st.markdown("**Categorical features**")
        cat_cols = categorical_columns or _categorical_cols(feature_source)
        cat_inputs = {}
        cc1, cc2 = st.columns(2)
        for i, col in enumerate(cat_cols):
            options = sorted([str(x) for x in feature_source[col].dropna().unique().tolist()])
            default = options[0] if options else ""
            target = cc1 if i % 2 == 0 else cc2
            cat_inputs[col] = target.selectbox(
                col,
                options=options,
                index=options.index(default) if default in options else 0,
                help=f"Select the {col} category."
            )

        submitted = st.form_submit_button("Predict Price", type="primary", use_container_width=True)

    if submitted:
        input_row = {
            "MSSubClass": ms_subclass,
            "LotArea": lot_area,
            "OverallCond": overall_cond,
            "YearBuilt": year_built,
            "YearRemodAdd": year_remod,
            "BsmtFinSF2": bsmt_fin_sf2,
            "TotalBsmtSF": total_bsmt_sf,
            **cat_inputs,
        }
        X_input = prepare_input(input_row, feature_columns, encoder, categorical_columns)
        pred = model.predict(X_input)[0]
        st.success(f"Estimated Sale Price: ${pred:,.2f}")
        st.caption("Prediction is based on the trained model and the provided sample dataset.")

with col_info:
    st.subheader("Dataset preview")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)
    st.write(f"Rows: {len(df)}  |  Columns: {len(df.columns)}")

    with st.expander("About this app", expanded=False):
        st.markdown(
            """
**House Price Prediction System** is an end-to-end machine learning project that predicts house prices from property features.

**What it does**
- Trains and compares Linear Regression, Random Forest, and SVR models
- Selects the best model automatically (lowest MAPE)
- Serves live predictions through this Streamlit app

**Inputs used**
- Numeric: MSSubClass, LotArea, OverallCond, YearBuilt, YearRemodAdd, BsmtFinSF2, TotalBsmtSF
- Categorical: MSZoning, LotConfig, BldgType, Exterior1st

**Tech stack**
- Python, Pandas, NumPy
- scikit-learn, Joblib
- Streamlit

**Author:** Farhan Intesar Mugdho  
**Repository:** https://github.com/farhanmugdho/House-Price-Predicting-system
            """
        )

    st.subheader("How it works")
    st.markdown(
        """
1. Loads `data/HousePricePrediction.xlsx`
2. Cleans missing values (fills `SalePrice` mean, drops remaining null rows)
3. One-hot encodes categorical features
4. Trains SVR, Random Forest, and Linear Regression
5. Picks the best model by MAPE and uses it for predictions
        """
    )
