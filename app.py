# app.py  ->  run in a terminal:  streamlit run app.py
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Bike-Sharing Demand", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/bikes_clean.csv", parse_dates=["date", "datetime"])

@st.cache_resource
def load_model():
    return joblib.load("bike_model.joblib")

bikes, model = load_data(), load_model()
st.title("Bike-Sharing Demand Dashboard")

# ---------- Sidebar filters ----------
years   = st.sidebar.multiselect("Year", [2011, 2012], default=[2011, 2012])
seasons = st.sidebar.multiselect("Season", ["Winter", "Spring", "Summer", "Fall"],
                                 default=["Winter", "Spring", "Summer", "Fall"])
view = bikes[bikes["year"].isin(years) & bikes["season_name"].isin(seasons)]
if view.empty:
    st.warning("No data for this selection."); st.stop()

# ---------- KPI cards ----------
daily = view.groupby("date")["cnt"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total rides", f"{view['cnt'].sum():,}")
c2.metric("Avg rides per day", f"{daily.mean():,.0f}")
c3.metric("Casual share", f"{view['casual'].sum() / view['cnt'].sum():.0%}")
c4.metric("Busiest hour", f"{view.groupby('hr')['cnt'].mean().idxmax()}:00")

# ---------- Charts ----------
left, right = st.columns(2)
hourly = view.groupby(["hr", "day_type"])["cnt"].mean().reset_index()
left.plotly_chart(px.line(hourly, x="hr", y="cnt", color="day_type", markers=True,
                          title="Average rides by hour"), width="stretch")
weather = view.groupby("weather")["cnt"].mean().reset_index()
right.plotly_chart(px.bar(weather, x="weather", y="cnt",
                          title="Average rides per hour by weather"), width="stretch")

trend = daily.reset_index()
st.plotly_chart(px.line(trend, x="date", y="cnt", title="Daily rides"),
                width="stretch")

# ---------- What-if predictor ----------
st.subheader("Demand predictor")
a, b, c = st.columns(3)
hour = a.slider("Hour", 0, 23, 8)
working = b.radio("Day type", ["Working day", "Weekend / holiday"]) == "Working day"
wx = c.selectbox("Weather", {1: "Clear", 2: "Mist / cloudy", 3: "Light rain / snow"}.items(),
                 format_func=lambda kv: kv[1])[0]
temp = a.slider("Temperature (C)", -5, 38, 20)
hum = b.slider("Humidity (%)", 0, 100, 60)
month = c.slider("Month", 1, 12, 6)
season = {12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4}[month]

row = pd.DataFrame([{"hr": hour, "workingday": int(working), "holiday": 0,
                     "weekday": 3 if working else 0, "mnth": month, "season": season,
                     "yr": 1, "weathersit": wx, "temp_c": temp, "feels_like_c": temp,
                     "humidity_pct": hum, "wind_speed": 10}])
st.metric("Predicted rides in that hour", f"{int(model.predict(row)[0]):,}")
