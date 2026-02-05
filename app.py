import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("gld_price_data.csv")

# Features & Target
X = df.drop(columns=['Date', 'GLD'])
y = df['GLD']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Streamlit UI
st.title("🪙 Gold Price Prediction App")

spx = st.number_input("SPX Index Value", 800.0, 5000.0, 4500.0)
uso = st.number_input("US Oil Price", 20.0, 150.0, 75.0)
slv = st.number_input("Silver Price", 10.0, 40.0, 24.0)
eurusd = st.number_input("EUR/USD", 1.0, 1.6, 1.2)

if st.button("Predict"):
    input_data = pd.DataFrame({
        'SPX': [spx],
        'USO': [uso],
        'SLV': [slv],
        'EUR/USD': [eurusd]
    })
    prediction = model.predict(input_data)
    st.success(f"Predicted Gold Price (GLD): ${prediction[0]:.2f}")


