import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.express as px
from datetime import date
from prophet import Prophet
from prophet.plot import plot_plotly
import os
import tempfile

# 🧹 Fix Windows temp permission issues for Prophet/Matplotlib
safe_temp_dir = os.path.join(os.getcwd(), "temp_cache")
os.makedirs(safe_temp_dir, exist_ok=True)
tempfile.tempdir = safe_temp_dir

# Optional: also set matplotlib temp/cache directory
os.environ["MPLCONFIGDIR"] = safe_temp_dir


# ---------------------------------------------------------
# 🎯 Streamlit Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="📈 Cryptocurrency Time Series Forecasting",
    layout="wide",
)

st.title("📈 Cryptocurrency Time Series Analysis & Forecasting")
st.markdown("Analyze, visualize, and forecast cryptocurrency trends using Time Series Models (Prophet).")

# ---------------------------------------------------------
# ⚙️ Configuration Panel
# ---------------------------------------------------------
st.sidebar.header("⚙️ Configuration Panel")
crypto = st.sidebar.selectbox("Select Cryptocurrency", ("BTC-USD", "ETH-USD", "DOGE-USD", "SOL-USD"))
start_date = st.sidebar.date_input("Start Date", date(2020, 1, 1))
end_date = st.sidebar.date_input("End Date", date.today())

# ---------------------------------------------------------
# 📥 Data Collection
# ---------------------------------------------------------
st.subheader("📥 Data Collection")

data = pd.DataFrame()

if st.button("Fetch Data"):
    with st.spinner("Downloading data..."):
        data = yf.download(crypto, start=start_date, end=end_date)
        data.reset_index(inplace=True)

        # 🧠 Check what columns were downloaded
        st.write("✅ Columns downloaded:", list(data.columns))

        # ✅ Flatten multi-index if any
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = [col[0] for col in data.columns]

        # ✅ Normalize column names
        data.columns = [col.strip().capitalize().replace(" ", "_") for col in data.columns]

        # ✅ Rename inconsistent variations
        rename_map = {
            'Adjclose': 'Adj Close',
            'Adj_close': 'Adj Close',
            'Close_price': 'Close'
        }
        data.rename(columns=rename_map, inplace=True)

        # ✅ Ensure Close column exists
        if 'Close' not in data.columns:
            st.error(f"❌ 'Close' column not found. Columns available: {list(data.columns)}")
        else:
            # ✅ Convert to numeric safely
            for col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')

            st.success("✅ Data successfully loaded!")
            st.dataframe(data.tail())

# ---------------------------------------------------------
# 🧹 Data Preprocessing & Exploration
# ---------------------------------------------------------
st.subheader("🧹 Data Preprocessing & Exploration")

if not data.empty and 'Close' in data.columns:
    data = data.dropna()
    data['7d_MA'] = data['Close'].rolling(7).mean()
    data['30d_MA'] = data['Close'].rolling(30).mean()
    data['Volatility'] = data['Close'].rolling(7).std()

    fig1 = px.line(data, x='Date', y='Close', title=f'{crypto} Closing Price Over Time')
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.line(data, x='Date', y=['7d_MA', '30d_MA'], title='7-Day & 30-Day Moving Averages')
    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.line(data, x='Date', y='Volatility', title='Price Volatility Over Time')
    st.plotly_chart(fig3, use_container_width=True)

    st.write("📊 Statistical Summary")
    st.dataframe(data.describe())
else:
    st.warning("⚠️ Please click **Fetch Data** and ensure data contains a 'Close' column before analysis.")

# ---------------------------------------------------------
# 🔮 Forecasting using Prophet
# ---------------------------------------------------------
# ---------------------------------------------------------
# 🔮 Forecasting using Prophet
# ---------------------------------------------------------
if not data.empty and 'Close' in data.columns:
    st.subheader("🔮 Forecasting with Prophet Model")

    # Prepare data for Prophet
    df_train = data[['Date', 'Close']].rename(columns={"Date": "ds", "Close": "y"})

    # ✅ Ensure 'ds' is in proper datetime format
    try:
        df_train['ds'] = pd.to_datetime(df_train['ds'], errors='coerce')
    except Exception as e:
        st.error(f"⚠️ Date conversion failed: {e}")
        st.stop()

    # ✅ Drop any invalid or missing dates
    df_train = df_train.dropna(subset=['ds', 'y'])

    # ✅ Check for any invalid dates
    if df_train['ds'].isnull().any():
        st.error("❌ Invalid date values found. Please verify dataset.")
        st.stop()

    # ✅ Fit Prophet model safely
    try:
        m = Prophet(daily_seasonality=True)
        m.fit(df_train)

        # Forecast 6 months ahead
        future = m.make_future_dataframe(periods=180)
        forecast = m.predict(future)

        st.write("### 📅 Forecasted Data (Next 6 Months)")
        st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())

        st.write("### 📈 Forecast Plot")
        fig_forecast = plot_plotly(m, forecast)
        st.plotly_chart(fig_forecast, use_container_width=True)

        st.write("### 📊 Forecast Components")
        fig_components = m.plot_components(forecast)
        st.pyplot(fig_components)

        st.success("✅ Forecasting complete!")

    except Exception as e:
        st.error(f"⚠️ Forecasting failed: {e}")

else:
    st.info("ℹ️ Forecasting will be available once data is fetched.")


# ---------------------------------------------------------
# ✅ End of App
# ---------------------------------------------------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit, Prophet, and Plotly.")



