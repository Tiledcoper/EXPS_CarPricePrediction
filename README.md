# 🚗 Car MSRP Predictor

A Streamlit web application for predicting a vehicle's **Manufacturer's Suggested Retail Price (MSRP)** using the final XGBoost regression model from the project.

## Project Structure

```text
car_price_prediction/
│
├── app.py
├── car_price_prediction.pkl
├── data.csv
├── requirements.txt
└── README.md
```

## Overview

The application provides a single-page interface where the user builds a vehicle profile and receives an estimated MSRP.

The interface is organized into three sections:

### 1. Vehicle Identity
- Make
- Model
- Model Year

### 2. Vehicle Specifications
- Fuel Type
- Engine Horsepower
- Cylinders
- Number of Doors
- Transmission
- Driven Wheels
- Vehicle Size
- Vehicle Style

### 3. Efficiency & Market Information
- Market Category
- Highway MPG
- City MPG
- Popularity

The app also shows a **Vehicle Preview** before prediction.

## Machine Learning Model

The deployment artifact is:

```text
car_price_prediction.pkl
```

The model is a trained **XGBoost Regressor** inside a scikit-learn `Pipeline`.

The model uses 17 input features:

```text
Make
Model
Year
Engine Fuel Type
Engine HP
Engine Cylinders
Transmission Type
Driven_Wheels
Number of Doors
Market Category
Vehicle Size
Vehicle Style
highway MPG
city mpg
Popularity
HP_Per_Cylinder
Avg_MPG
```

## Feature Engineering

Two derived features are calculated before prediction:

```text
HP_Per_Cylinder = Engine HP / Engine Cylinders
Avg_MPG = (city mpg + highway MPG) / 2
```

These are the same engineered features used by the trained deployment model.

## Prediction Workflow

The application:

1. Loads `car_price_prediction.pkl` with `joblib`.
2. Loads `data.csv`.
3. Uses the selected vehicle information to construct a single prediction row.
4. Calculates `HP_Per_Cylinder` and `Avg_MPG`.
5. Sends the row to the trained XGBoost pipeline.
6. Displays the estimated MSRP.

## Data

The dataset contains vehicle specifications and `MSRP` as the target variable.

The project should be described as:

> **Car MSRP Prediction**

It is **not** a complete used-car valuation system because the dataset does not contain variables such as:

- Odometer mileage
- Vehicle condition
- Accident history
- Ownership history
- Service history
- Geographic market

## Requirements

Install the required packages with:

```bash
pip install -r requirements.txt
```

The main dependencies are:

- Streamlit
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib

## Run the Application

Open a terminal inside the project folder and run:

```bash
streamlit run app.py
```

For an Anaconda environment, you can also run:

```bash
python -m streamlit run app.py
```

## Model Artifact

The application expects the following files to be in the same directory:

```text
app.py
car_price_prediction.pkl
data.csv
```

The trained model is loaded with:

```python
joblib.load(MODEL_PATH)
```

## Notes

- The application predicts MSRP in USD.
- The prediction depends on the vehicle attributes entered by the user.
- The interface is designed for local Streamlit execution and GitHub deployment.
