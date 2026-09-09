import streamlit as st
import pandas as pd
import joblib

st.title("Car Price Prediction")
st.write("Select the car details and predict its price.")

model = joblib.load("model.pkl")
df = pd.read_csv("data.csv")

# Get values from the dataset
makes = sorted(df["Make"].dropna().unique().tolist())

make = st.selectbox("Make", makes)

# Show only models available for the selected make
models = sorted(
    df[df["Make"] == make]["Model"].dropna().unique().tolist()
)
car_model = st.selectbox("Model", models)

years = sorted(df["Year"].dropna().astype(int).unique().tolist(), reverse=True)
year = st.selectbox("Year", years)

fuel_types = sorted(df["Engine Fuel Type"].dropna().unique().tolist())
fuel = st.selectbox("Engine Fuel Type", fuel_types)

transmissions = sorted(df["Transmission Type"].dropna().unique().tolist())
transmission = st.selectbox("Transmission Type", transmissions)

driven_wheels = sorted(df["Driven_Wheels"].dropna().unique().tolist())
driven = st.selectbox("Driven Wheels", driven_wheels)

market_categories = sorted(df["Market Category"].dropna().unique().tolist())
market = st.selectbox("Market Category", market_categories)

vehicle_sizes = sorted(df["Vehicle Size"].dropna().unique().tolist())
vehicle_size = st.selectbox("Vehicle Size", vehicle_sizes)

vehicle_styles = sorted(df["Vehicle Style"].dropna().unique().tolist())
vehicle_style = st.selectbox("Vehicle Style", vehicle_styles)

engine_hp = st.number_input(
    "Engine HP",
    min_value=0.0,
    max_value=2000.0,
    value=200.0
)

engine_cylinders = st.number_input(
    "Engine Cylinders",
    min_value=0.0,
    max_value=20.0,
    value=4.0
)

doors = st.number_input(
    "Number of Doors",
    min_value=2.0,
    max_value=6.0,
    value=4.0
)

highway_mpg = st.number_input(
    "Highway MPG",
    min_value=0.0,
    max_value=200.0,
    value=30.0
)

city_mpg = st.number_input(
    "City MPG",
    min_value=0.0,
    max_value=200.0,
    value=22.0
)

popularity = st.number_input(
    "Popularity",
    min_value=0.0,
    max_value=10000.0,
    value=1000.0
)

if st.button("Predict Price"):
    if engine_cylinders == 0:
        hp_per_cylinder = 0
    else:
        hp_per_cylinder = engine_hp / engine_cylinders

    avg_mpg = (city_mpg + highway_mpg) / 2

    car = pd.DataFrame([{
        "Make": make,
        "Model": car_model,
        "Year": year,
        "Engine Fuel Type": fuel,
        "Engine HP": engine_hp,
        "Engine Cylinders": engine_cylinders,
        "Transmission Type": transmission,
        "Driven_Wheels": driven,
        "Number of Doors": doors,
        "Market Category": market,
        "Vehicle Size": vehicle_size,
        "Vehicle Style": vehicle_style,
        "highway MPG": highway_mpg,
        "city mpg": city_mpg,
        "Popularity": popularity,
        "HP_Per_Cylinder": hp_per_cylinder,
        "Avg_MPG": avg_mpg
    }])

    price = model.predict(car)[0]

    st.success(f"Estimated MSRP: ${price:,.0f}")
