import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
from datetime import date



st.set_page_config(
    page_title="AI Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

st.title("📈 AI Stock Price Prediction System")
st.write("Predict stock prices using AI (LSTM & Prophet)")


st.sidebar.header("Stock Input")

stock_symbol = st.sidebar.text_input("Stock Symbol", "AAPL")

start_date = st.sidebar.date_input(
    "Start Date",
    date(2020, 1, 1)
)

end_date = st.sidebar.date_input(
    "End Date",
    date.today()
)

if st.sidebar.button("Load Stock Data"):

    with st.spinner("Downloading Stock Data..."):

        data = yf.download(
            stock_symbol,
            start=start_date,
            end=end_date
        )

    if data.empty:
        st.error("Invalid Stock Symbol!")
        st.stop()

    st.success("Data Downloaded Successfully!")

    st.subheader(f"{stock_symbol} Stock Data")

    st.dataframe(data.tail())


    ticker = yf.Ticker(stock_symbol)
    info = ticker.info

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Current Price",
        info.get("currentPrice", "N/A")
    )

    col2.metric(
        "Market Cap",
        info.get("marketCap", "N/A")
    )

    col3.metric(
        "Sector",
        info.get("sector", "N/A")
    )

    
    # Candlestick Chart
    

    fig = go.Figure(data=[
        go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"]
        )
    ])

    fig.update_layout(
        title="Candlestick Chart",
        xaxis_title="Date",
        yaxis_title="Price",
        height=600
    )

    st.plotly_chart(fig, use_container_width=True)

    

    st.subheader("Closing Price")

    st.line_chart(data["Close"])

   

    st.subheader("Trading Volume")

    st.bar_chart(data["Volume"])