import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# Page configuration
# =========================================================
st.set_page_config(
    page_title="Car MSRP Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# Styling
# =========================================================
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1240px;
        padding: 2rem 2rem 3rem;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.1rem 2.2rem;
        border-radius: 28px;
        color: white;
        background:
            radial-gradient(circle at 85% 15%, rgba(255,255,255,.18), transparent 22%),
            radial-gradient(circle at 12% 85%, rgba(224,184,63,.20), transparent 26%),
            linear-gradient(135deg, #0b3d2e 0%, #198754 58%, #d2aa36 100%);
        box-shadow: 0 18px 44px rgba(0,0,0,.12);
        margin-bottom: 1.5rem;
    }


    .hero h1 {
        margin: 0;
        font-size: 2.55rem;
        line-height: 1.08;
        font-weight: 900;
        letter-spacing: -.04em;
    }

    .hero p {
        max-width: 780px;
        margin: .7rem 0 0;
        font-size: 1.02rem;
        line-height: 1.6;
        opacity: .95;
    }

    .section-title {
        margin: 1.1rem 0 .65rem;
        font-size: 1.16rem;
        font-weight: 800;
        color: #163a2e;
    }

    .section-sub {
        color: #667085;
        font-size: .88rem;
        margin: -.15rem 0 .75rem;
    }

    .mini-card {
        padding: 1rem 1.1rem;
        border-radius: 18px;
        border: 1px solid rgba(25,135,84,.14);
        background: rgba(25,135,84,.045);
        min-height: 92px;
    }

    .mini-label {
        color: #667085;
        font-size: .77rem;
        margin-bottom: .25rem;
    }

    .mini-value {
        color: #0b3d2e;
        font-size: 1.15rem;
        font-weight: 800;
        line-height: 1.3;
    }

    .prediction-wrap {
        margin-top: 1rem;
        padding: 1.5rem;
        border-radius: 24px;
        text-align: center;
        background:
            radial-gradient(circle at 15% 15%, rgba(25,135,84,.10), transparent 30%),
            linear-gradient(135deg, rgba(25,135,84,.08), rgba(224,184,63,.12));
        border: 1px solid rgba(25,135,84,.16);
    }

    .prediction-label {
        color: #667085;
        font-size: .9rem;
        margin-bottom: .25rem;
    }

    .prediction-value {
        color: #0b3d2e;
        font-size: 3.1rem;
        font-weight: 950;
        letter-spacing: -.04em;
    }

    .prediction-note {
        margin-top: .45rem;
        color: #667085;
        font-size: .86rem;
    }

    .info-box {
        padding: 1rem 1.15rem;
        border-radius: 18px;
        border: 1px solid rgba(224,184,63,.22);
        background: rgba(224,184,63,.07);
        color: #5b4a14;
        line-height: 1.55;
    }

    div[data-testid="stButton"] > button[kind="primary"] {
        min-height: 3.1rem;
        border-radius: 14px;
        font-size: 1rem;
        font-weight: 800;
        box-shadow: 0 8px 20px rgba(25,135,84,.16);
    }

    div[data-testid="stExpander"] {
        border-radius: 16px;
    }

    .footer-note {
        color: #7a8491;
        font-size: .82rem;
        margin-top: .75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# Load model + data
# =========================================================
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "car_price_prediction.pkl"
DATA_PATH = ROOT / "data.csv"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    model = load_model()
    data = load_data()
except Exception as exc:
    st.error("The model or dataset could not be loaded.")
    st.exception(exc)
    st.stop()


# =========================================================
# Header
# =========================================================
st.markdown(
    """
    <div class="hero">
        <h1>🚗 Car MSRP Predictor</h1>
        <p>
            Build a vehicle profile, review the selected specifications,
            and estimate the manufacturer's suggested retail price using
            the final trained model.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# Step 1 — Vehicle identity
# =========================================================
st.markdown('<div class="section-title">1. Vehicle Identity</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Start with the manufacturer, model, and year.</div>',
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)

with c1:
    makes = sorted(data["Make"].dropna().unique().tolist())
    make_default = makes.index("BMW") if "BMW" in makes else 0
    make = st.selectbox("Make", makes, index=make_default)

with c2:
    model_options = sorted(
        data.loc[data["Make"] == make, "Model"].dropna().unique().tolist()
    )
    model_name = st.selectbox("Model", model_options)

with c3:
    min_year = int(data["Year"].min())
    max_year = int(data["Year"].max())
    year = st.slider(
        "Model Year",
        min_year,
        max_year,
        min(max_year, 2017),
    )


# =========================================================
# Step 2 — Vehicle specifications
# =========================================================
st.markdown('<div class="section-title">2. Vehicle Specifications</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Enter the technical characteristics used by the model.</div>',
    unsafe_allow_html=True,
)

model_rows = data[data["Model"] == model_name]

r1c1, r1c2, r1c3, r1c4 = st.columns(4)

with r1c1:
    fuel_options = sorted(
        data["Engine Fuel Type"].fillna("Unknown").unique().tolist()
    )
    fuel = st.selectbox("Fuel Type", fuel_options)

with r1c2:
    hp_source = model_rows["Engine HP"].dropna()
    hp_default = int(hp_source.median()) if not hp_source.empty else int(data["Engine HP"].median())
    hp_default = max(1, min(hp_default, 1500))
    hp = st.number_input(
        "Engine Horsepower",
        min_value=1,
        max_value=1500,
        value=hp_default,
        step=1,
    )

with r1c3:
    cyl_values = sorted(
        int(v) for v in data["Engine Cylinders"].dropna().unique() if v >= 0
    )
    default_cyl = 4 if 4 in cyl_values else cyl_values[0]
    cylinders = st.selectbox(
        "Cylinders",
        cyl_values,
        index=cyl_values.index(default_cyl),
    )

with r1c4:
    doors_values = sorted(int(v) for v in data["Number of Doors"].dropna().unique())
    doors = st.selectbox(
        "Doors",
        doors_values,
        index=doors_values.index(4) if 4 in doors_values else 0,
    )

r2c1, r2c2, r2c3, r2c4 = st.columns(4)

with r2c1:
    transmissions = sorted(data["Transmission Type"].dropna().unique().tolist())
    transmission = st.selectbox(
        "Transmission",
        transmissions,
        index=transmissions.index("AUTOMATIC")
        if "AUTOMATIC" in transmissions else 0,
    )

with r2c2:
    drivetrains = sorted(data["Driven_Wheels"].dropna().unique().tolist())
    driven = st.selectbox("Driven Wheels", drivetrains)

with r2c3:
    size_options = sorted(data["Vehicle Size"].dropna().unique().tolist())
    vehicle_size = st.selectbox(
        "Vehicle Size",
        size_options,
        index=size_options.index("Midsize") if "Midsize" in size_options else 0,
    )

with r2c4:
    style_options = sorted(data["Vehicle Style"].dropna().unique().tolist())
    vehicle_style = st.selectbox(
        "Vehicle Style",
        style_options,
        index=style_options.index("Sedan") if "Sedan" in style_options else 0,
    )


# =========================================================
# Step 3 — Efficiency + market
# =========================================================
st.markdown('<div class="section-title">3. Efficiency & Market Information</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Complete the remaining attributes used during model training.</div>',
    unsafe_allow_html=True,
)

r3c1, r3c2, r3c3, r3c4 = st.columns(4)

with r3c1:
    category_options = sorted(
        data["Market Category"].fillna("Unknown").unique().tolist()
    )
    category = st.selectbox(
        "Market Category",
        category_options,
        index=category_options.index("Luxury")
        if "Luxury" in category_options else 0,
    )

with r3c2:
    highway_source = model_rows["highway MPG"].dropna()
    highway_default = int(
        highway_source.median()
        if not highway_source.empty
        else data["highway MPG"].median()
    )
    highway = st.number_input(
        "Highway MPG",
        min_value=1,
        max_value=200,
        value=max(1, min(highway_default, 200)),
        step=1,
    )

with r3c3:
    city_source = model_rows["city mpg"].dropna()
    city_default = int(
        city_source.median()
        if not city_source.empty
        else data["city mpg"].median()
    )
    city = st.number_input(
        "City MPG",
        min_value=1,
        max_value=200,
        value=max(1, min(city_default, 200)),
        step=1,
    )

with r3c4:
    brand_rows = data[data["Make"] == make]["Popularity"].dropna()
    popularity_default = (
        int(brand_rows.median())
        if not brand_rows.empty
        else int(data["Popularity"].median())
    )
    popularity = st.number_input(
        "Popularity",
        min_value=0,
        max_value=10000,
        value=max(0, min(popularity_default, 10000)),
        step=1,
    )


# =========================================================
# Live summary
# =========================================================
st.markdown('<div class="section-title">Vehicle Preview</div>', unsafe_allow_html=True)

avg_mpg_preview = (city + highway) / 2
hp_per_cyl_preview = hp / cylinders if cylinders else np.nan

preview_cols = st.columns(6)
preview_items = [
    ("Make", make),
    ("Model", model_name),
    ("Year", str(year)),
    ("Power", f"{hp} HP"),
    ("Avg. MPG", f"{avg_mpg_preview:.1f}"),
    ("Drivetrain", driven),
]

for col, (label, value) in zip(preview_cols, preview_items):
    with col:
        st.markdown(
            f"""
            <div class="mini-card">
                <div class="mini-label">{label}</div>
                <div class="mini-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# Prediction
# =========================================================
st.markdown("")
predict_clicked = st.button(
    "💰 Predict Estimated MSRP",
    type="primary",
    use_container_width=True,
)

if predict_clicked:
    avg_mpg = (city + highway) / 2.0
    hp_per_cyl = hp / cylinders if cylinders else np.nan

    input_df = pd.DataFrame([{
        "Make": make,
        "Model": model_name,
        "Year": year,
        "Engine Fuel Type": fuel,
        "Engine HP": hp,
        "Engine Cylinders": cylinders,
        "Transmission Type": transmission,
        "Driven_Wheels": driven,
        "Number of Doors": doors,
        "Market Category": category,
        "Vehicle Size": vehicle_size,
        "Vehicle Style": vehicle_style,
        "highway MPG": highway,
        "city mpg": city,
        "Popularity": popularity,
        "HP_Per_Cylinder": hp_per_cyl,
        "Avg_MPG": avg_mpg,
    }])

    try:
        prediction = float(model.predict(input_df)[0])
        prediction = max(0.0, prediction)

        st.markdown(
            f"""
            <div class="prediction-wrap">
                <div class="prediction-label">Estimated Manufacturer's Suggested Retail Price</div>
                <div class="prediction-value">${prediction:,.0f}</div>
                <div class="prediction-note">
                    Prediction generated by the final XGBoost regression model.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        left, right = st.columns([1.5, 1])

        with left:
            st.markdown("### Prediction Summary")
            st.success(
                f"Estimated MSRP for the **{year} {make} {model_name}**: **${prediction:,.0f}**."
            )

            with st.expander("View model input values", expanded=False):
                table = input_df.T.reset_index()
                table.columns = ["Feature", "Value"]
                st.dataframe(
                    table,
                    use_container_width=True,
                    hide_index=True,
                )

        with right:
            st.markdown("### Model Details")
            st.markdown(
                """
                <div class="info-box">
                    <b>Algorithm:</b> XGBoost Regressor<br><br>
                    <b>Target:</b> MSRP<br><br>
                    <b>Feature Engineering:</b> HP per cylinder, average MPG<br><br>
                    <b>Preprocessing:</b> numerical median imputation + categorical encoding
                </div>
                """,
                unsafe_allow_html=True,
            )

    except Exception as exc:
        st.error("Prediction failed.")
        st.exception(exc)


# =========================================================
# Footer
# =========================================================
st.markdown("---")
st.markdown(
    """
    <div class="footer-note">
        This application predicts MSRP from the project dataset.
        It is not a used-car valuation system because the dataset does not include
        odometer mileage, vehicle condition, accident history, ownership history,
        or service history.
    </div>
    """,
    unsafe_allow_html=True,
)