import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Stock Market Predictor",
    page_icon="📈",
    layout="wide"
)

# ---------------- STOCK NAME MAPPING ----------------
stock_names = {
    "AAPL": "Apple",
    "TSLA": "Tesla",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA"
}

# ---------------- SIDEBAR ----------------
st.sidebar.title("📌 Stock Selector")

stock = st.sidebar.selectbox(
    "Choose Company",
    list(stock_names.keys())
)

company_name = stock_names[stock]

# ---------------- CUSTOM DARK UI ----------------
st.markdown("""
<style>

/* MAIN APP */
.stApp {
    background-color: #0E1117;
    color: white;
}

/* TOP HEADER */
header {
    background-color: #0E1117 !important;
}

[data-testid="stHeader"] {
    background-color: #0E1117 !important;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background-color: #161B22;
    border-right: 1px solid #2A3441;
}

/* KPI CARDS */
div[data-testid="metric-container"] {

    background: linear-gradient(
        145deg,
        #161B22,
        #111827
    );

    border: 1.5px solid rgba(0, 255, 170, 0.25);

    padding: 28px;

    border-radius: 20px;

    box-shadow:
        0 4px 20px rgba(0,0,0,0.25),
        0 0 12px rgba(0,255,170,0.05);

    transition: all 0.3s ease-in-out;
}

/* KPI CARD HOVER */
div[data-testid="metric-container"]:hover {

    border: 1.5px solid #00FFAA;

    transform: translateY(-4px);

    box-shadow:
        0 8px 28px rgba(0,255,170,0.18);
}

/* KPI LABEL */
div[data-testid="metric-container"] label {

    color: #9CA3AF !important;

    font-size: 15px !important;

    font-weight: 600 !important;

    letter-spacing: 0.5px;
}

/* KPI VALUE */
div[data-testid="metric-container"] div[data-testid="stMetricValue"] {

    color: white !important;

    font-size: 42px !important;

    font-weight: 700 !important;
}

/* HEADINGS */
h1, h2, h3, h4, h5, h6, p, label {
    color: white !important;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    background-color: #161B22;
    border-radius: 12px;
}

/* DIVIDER */
hr {
    border-color: #30363D;
}

</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown(
    f"""
    <h1 style='text-align:center; color:#00FFAA;'>
    📈 {company_name} Stock Market Predictor
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    f"""
    <p style='text-align:center; font-size:20px;'>
    Analyze {company_name} stock trends and machine learning predictions using real-time market data.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------------- DOWNLOAD DATA ----------------
data = yf.download(stock, start="2020-01-01")

data.reset_index(inplace=True)
# Fix column names
apple.columns = [col[0] if isinstance(col, tuple) else col for col in apple.columns]

# ---------------- FIX MULTI INDEX ----------------
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# ---------------- KPIs ----------------
latest_close = round(float(data['Close'].iloc[-1]), 2)
highest_price = round(float(data['High'].max()), 2)
lowest_price = round(float(data['Low'].min()), 2)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Latest Closing Price",
    f"${latest_close}"
)

col2.metric(
    "Highest Price",
    f"${highest_price}"
)

col3.metric(
    "Lowest Price",
    f"${lowest_price}"
)

st.divider()

# ---------------- DATASET PREVIEW ----------------
st.subheader("📋 Dataset Preview")

st.dataframe(
    data.head(10),
    use_container_width=True
)

# ---------------- DOWNLOAD CSV BUTTON ----------------
csv = data.to_csv(index=False).encode('utf-8')

st.download_button(
    "⬇ Download Dataset",
    csv,
    f"{stock}_data.csv",
    "text/csv"
)

st.divider()

# ---------------- STOCK TREND GRAPH ----------------
st.subheader(f"📊 {company_name} Stock Closing Price Trend")

fig1, ax1 = plt.subplots(figsize=(14,6))

ax1.plot(
    data['Date'],
    data['Close'],
    color='red',
    linewidth=2
)

ax1.set_xlabel("Year")
ax1.set_ylabel("Closing Price")

ax1.grid(True)

st.pyplot(fig1)

st.divider()

# ---------------- CANDLESTICK CHART ----------------
st.subheader("🕯️ Candlestick Chart")

fig = go.Figure(data=[go.Candlestick(
    x=data['Date'],
    open=data['Open'],
    high=data['High'],
    low=data['Low'],
    close=data['Close']
)])

fig.update_layout(
    template="plotly_dark",
    height=600
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

# ---------------- VOLUME GRAPH ----------------
st.subheader("📦 Trading Volume")

fig4, ax4 = plt.subplots(figsize=(14,4))

ax4.bar(
    data['Date'],
    data['Volume'],
    color='orange'
)

ax4.set_xlabel("Year")
ax4.set_ylabel("Volume")

st.pyplot(fig4)

st.divider()

# ---------------- MOVING AVERAGES ----------------
data['MA50'] = data['Close'].rolling(50).mean()
data['MA100'] = data['Close'].rolling(100).mean()

st.subheader("📈 Moving Average Analysis")

fig2, ax2 = plt.subplots(figsize=(14,6))

ax2.plot(
    data['Date'],
    data['Close'],
    label='Closing Price',
    color='red',
    linewidth=2
)

ax2.plot(
    data['Date'],
    data['MA50'],
    label='50-Day MA',
    color='blue',
    linewidth=2
)

ax2.plot(
    data['Date'],
    data['MA100'],
    label='100-Day MA',
    color='green',
    linewidth=2
)

ax2.set_xlabel("Year")
ax2.set_ylabel("Price")

ax2.legend()

ax2.grid(True)

st.pyplot(fig2)

st.divider()

# ---------------- MACHINE LEARNING ----------------
data['Days'] = range(len(data))

X = data[['Days']]
y = data['Close']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

# ---------------- MODEL ACCURACY ----------------
accuracy = r2_score(y_test, predictions)

st.subheader("🤖 Machine Learning Model Accuracy")

st.metric(
    "R² Score",
    f"{accuracy:.2f}"
)

st.divider()

# ---------------- PREDICTION GRAPH ----------------
st.subheader("📌 Actual vs Predicted Prices")

fig3, ax3 = plt.subplots(figsize=(12,6))

ax3.scatter(
    y_test,
    predictions,
    color='cyan'
)

ax3.set_xlabel("Actual Prices")
ax3.set_ylabel("Predicted Prices")

ax3.grid(True)

st.pyplot(fig3)

st.divider()

# ---------------- FUTURE PREDICTION ----------------
st.subheader("🚀 Future Stock Prediction")

future_day = st.slider(
    "Select Future Days",
    1,
    365,
    30
)

future_price = model.predict(
    [[len(data) + future_day]]
)

st.success(
    f"Predicted {company_name} Stock Price after {future_day} days: ${future_price[0]:.2f}"
)

st.divider()

# ---------------- FOOTER ----------------
st.markdown("""
<h3 style='text-align:center; color:#00FFAA;'>
Created by Hansikaa 🚀
</h3>
""", unsafe_allow_html=True)
