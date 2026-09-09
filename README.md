# Car Price Prediction

This project uses Machine Learning to predict the price of a car based on its features.

## Project Idea

The model learns from car data and predicts the **MSRP (Manufacturer's Suggested Retail Price)** of a car.

The project includes:
- Data cleaning and preprocessing
- Feature engineering
- Data visualization
- Machine Learning regression models
- Model evaluation
- A simple Streamlit web app for price prediction

## Machine Learning

Several regression models were tested, including:
- Linear Regression
- Random Forest
- XGBoost
- CatBoost

The **XGBoost model** gave the best results in this project, so it was used in the Streamlit application.

## Streamlit App

The Streamlit app allows you to select car information from the available dataset and predict its estimated price.

For example, you can select:
- Make
- Model
- Year
- Engine Fuel Type
- Transmission Type
- Driven Wheels
- Vehicle Size
- Vehicle Style

Other numerical specifications can also be entered, such as:
- Engine HP
- Engine Cylinders
- MPG
- Popularity

## Files

- `car_price_prediction.ipynb` - The Jupyter Notebook containing the full project.
- `data.csv` - The car dataset used by the Streamlit app.
- `model.pkl` - The trained XGBoost model.
- `app.py` - The Streamlit application.
- `requirements.txt` - The required Python libraries.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Then run the Streamlit app:

```bash
streamlit run app.py
```

The app will open in your browser.

## Real-World Use

A car price prediction system can be useful for:
- Car dealerships
- Online car marketplaces
- Customers who want to estimate a fair car price
- Supporting pricing decisions

