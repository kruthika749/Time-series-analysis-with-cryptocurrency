Cryptocurrency Time Series Analysis & Forecasting
An interactive Streamlit web application that allows users to analyze, visualize, and forecast cryptocurrency price trends using Time Series Forecasting (Prophet). The app leverages Yahoo Finance API for real-time data retrieval and Plotly for dynamic visualization.
* Features
*Core Functionalities
Fetch Historical Data from Yahoo Finance (yfinance) for major cryptocurrencies
(BTC, ETH, DOGE, SOL)
Visualize Closing Prices, Moving Averages, and Volatility
7-day and 30-day Moving Averages
7-day Rolling Volatility
Statistical Data Overview with key descriptive metrics
Prophet Model Forecasting
Forecast cryptocurrency prices up to 6 months ahead
Interactive forecast visualization
trend and seasonality component plots
| Category                                  | Tools Used                     |
| ----------------------------------------- | ------------------------------ |
| **Frontend/UI**                           | Streamlit                      |
| **Data Source**                           | Yahoo Finance (via `yfinance`) |
| **Visualization**                         | Plotly Express, Matplotlib     |
| **Forecasting Model**                     | Prophet                        |
| **Data Handling**                         | Pandas, NumPy                  |
| **Date Handling**                         | Datetime                       |
| **Temporary File Handling (Windows Fix)** | `os`, `tempfile`               |
For installation and setup :1.clone this repository2.setup a environment3.install the dependencies
then run the application by streamlit run (your filename).py
How It Works
Select a cryptocurrency and choose your date range.
Click “Fetch Data” to download price history.
View interactive charts for:
Closing prices
Moving averages
Volatility trends
Prophet model automatically forecasts future prices (6 months).
View forecast components (trend, seasonality, weekly/yearly patterns).
