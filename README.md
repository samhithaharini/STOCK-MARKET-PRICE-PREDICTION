# STOCK-MARKET-PRICE-PREDICTION

This project predicts future stock prices using a Recurrent Neural Network (RNN) model with Long Short-Term Memory (LSTM) layers. It leverages historical data from Yahoo Finance and applies time-series forecasting techniques to analyze market trends and predict future closing prices.

Project Overview

The goal of this project is to forecast stock prices based on past trends using Deep Learning.
By employing LSTM, a type of neural network capable of learning long-term dependencies in sequential data, the model effectively captures temporal patterns in stock price movements.

Features

Load and preprocess historical stock price data from Yahoo Finance (yfinance)

Perform Exploratory Data Analysis (EDA) to visualize trends and moving averages

Build and train an LSTM model using TensorFlow/Keras

Predict future prices and compare Actual vs Predicted results

Visualize model performance with matplotlib graphs

Tech Stack

Programming Language: Python

Libraries Used:

pandas, numpy → Data processing

matplotlib → Data visualization

yfinance → Stock data collection

scikit-learn → Data scaling

TensorFlow / Keras → LSTM model building

How It Works

Fetch stock data (e.g., Apple Inc. - AAPL) from Yahoo Finance.

Normalize and prepare the closing price data for model training.

Create time-sequenced input data for LSTM (e.g., last 60 days to predict next day).

Train the LSTM model to learn historical patterns.

Evaluate and visualize predictions against actual market prices.

Results

The model effectively follows the trend of real stock prices.

Visualization helps identify how closely predicted values align with actual prices.

Ideal for demonstrating time-series forecasting, deep learning, and data analysis skills.


Future Enhancements

Add real-time price prediction via APIs.

Integrate dashboard visualization using Streamlit or Dash.

Extend to multiple stocks or indices (e.g., NASDAQ, S&P 500).
