




import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from datetime import date

from prophet import Prophet
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="AI Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 AI Stock Price Prediction using Prophet")

st.sidebar.header("Stock Input")

stock_symbol = st.sidebar.text_input(
    "Stock Symbol",
    "AAPL"
)

start_date = st.sidebar.date_input(
    "Start Date",
    date(2020,1,1)
)

end_date = st.sidebar.date_input(
    "End Date",
    date.today()
)

load = st.sidebar.button("Load & Predict")

# ---------------------------------
# SESSION STATE
# ---------------------------------

if "data" not in st.session_state:
    st.session_state.data = None

# ---------------------------------
# DOWNLOAD STOCK DATA
# ---------------------------------

if load:

    with st.spinner("Downloading Stock Data..."):

        df = yf.download(
            stock_symbol,
            start=start_date,
            end=end_date,
            progress=False
        )

    # Fix MultiIndex issue
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.empty:

        st.error("No Stock Data Found!")

    elif len(df) < 100:

        st.error("Please Select More Historical Data")

    else:

        st.session_state.data = df

        st.success("Stock Data Loaded Successfully!")

# ---------------------------------
# DISPLAY DATA
# ---------------------------------

if st.session_state.data is not None:

    data = st.session_state.data

    st.subheader("Stock Dataset")

    st.dataframe(data.tail())

# ---------------------------------
# COMPANY INFORMATION
# ---------------------------------

    try:

        ticker = yf.Ticker(stock_symbol)

        info = ticker.info

        col1,col2,col3 = st.columns(3)

        col1.metric(
            "Current Price",
            info.get("currentPrice","N/A")
        )

        col2.metric(
            "Market Cap",
            info.get("marketCap","N/A")
        )

        col3.metric(
            "Sector",
            info.get("sector","N/A")
        )

    except:

        st.warning("Company information unavailable.")

# ---------------------------------
# CANDLESTICK CHART
# ---------------------------------

    st.subheader("Candlestick Chart")

    fig = go.Figure()

    fig.add_trace(

        go.Candlestick(

            x=data.index,

            open=data["Open"],

            high=data["High"],

            low=data["Low"],

            close=data["Close"]

        )

    )

    fig.update_layout(

        height=600,

        xaxis_title="Date",

        yaxis_title="Price"

    )

    st.plotly_chart(fig,use_container_width=True)

# ---------------------------------
# CLOSE PRICE
# ---------------------------------

    st.subheader("Closing Price")

    st.line_chart(data["Close"])

# ---------------------------------
# VOLUME
# ---------------------------------

    st.subheader("Trading Volume")

    st.bar_chart(data["Volume"])
    # ===============================
    # PROPHET FORECASTING
    # ===============================

    st.subheader("AI Forecast using Prophet")

    forecast_data = data.reset_index()[["Date", "Close"]]

    forecast_data.columns = ["ds", "y"]

    model = Prophet(
        daily_seasonality=True
    )

    with st.spinner("Training Prophet Model..."):

        model.fit(forecast_data)

    future = model.make_future_dataframe(
        periods=30
    )

    forecast = model.predict(future)

    st.success("Prophet Model Trained Successfully")

    st.subheader("Model Forecast")

    forecast_table = forecast[["ds", "yhat"]].tail(30)

    forecast_table.columns = [
        "Date",
        "Predicted Price"
    ]

    next_price = forecast_table.iloc[0]["Predicted Price"]

    st.metric(
        "Next Trading Day Prediction",
        f"${next_price:.2f}"
    )

    col1, col2 = st.columns([1,2])

    with col1:

        st.dataframe(
            forecast_table,
            height=450
        )

    with col2:

        fig2 = go.Figure()

        fig2.add_trace(

            go.Scatter(

                x=forecast_table["Date"],

                y=forecast_table["Predicted Price"],

                mode="lines+markers",

                name="Forecast"

            )

        )

        fig2.update_layout(

            title="30-Day Stock Price Forecast",

            xaxis_title="Date",

            yaxis_title="Predicted Price ($)",

            height=500

        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    st.subheader("Historical + Forecast")

    fig3 = go.Figure()

    fig3.add_trace(

        go.Scatter(

            x=forecast_data["ds"],

            y=forecast_data["y"],

            mode="lines",

            name="Historical Price"

        )

    )

    fig3.add_trace(

        go.Scatter(

            x=forecast["ds"],

            y=forecast["yhat"],

            mode="lines",

            name="Forecast"

        )

    )

    fig3.update_layout(

        title="Historical vs Forecast",

        xaxis_title="Date",

        yaxis_title="Price ($)",

        height=600

    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )



        