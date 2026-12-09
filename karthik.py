# My project is a Weather & Climate Dashboard developed using Python and Streamlit.The main objective is to analyze real-time weather conditions, future forecasts and historical climate patterns rather than simply displaying weather information.
# For data collection,I used OpenWeatherMap to obtain current weather, five-day forecasts, air quality and location information. The API key is stored in a separate text file and loaded into Python. For historical temperature and rainfall data, I use the Open-Meteo Archive API, which does not require an API key in my implementation.
# I used Pandas to organize the API responses into DataFrames and NumPy to perform statistical calculations Plotly is used to create interactive charts, Folium provides the map
# The dashboard has five pages: Live Weather, Forecast Analysis, Climate History, City Comparison and Search Log. Each page provides relevant information and interpretations. For example, the climate-history page identifies monthly rainfall patterns and estimates temperature trends, while the forecast page compares temperature, rainfall probability and conditions for outdoor activities.


#Imports libraries like Requests, Pandas, NumPy and Streamlit. They fetch data, process calculations and display charts and maps.
import os
import calendar
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import folium
from datetime import datetime
from streamlit_folium import st_folium
from streamlit_geolocation import streamlit_geolocation

st.set_page_config(page_title="Weather & Climate Dashboard", page_icon="🌦️", layout="wide")
FIRST_YEAR = 2005
LAST_YEAR = datetime.now().year - 1      # last full year of data

CITIES = {
    "Bengaluru": (12.9716, 77.5946),
    "Delhi": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Jaipur": (26.9124, 75.7873),
}

AQI_NAMES = {1: "Good", 2: "Fair", 3: "Moderate", 4: "Poor", 5: "Very poor"}

#Reads the OpenWeatherMap API key from api_key.txt using Python's file-handling functions. The key is stored in API_KEY for use in API requests.
def load_api_key():
    """Read the API key from api_key.txt (placed in the same folder as app.py)."""
    folder = os.path.dirname(os.path.abspath(__file__))
    key_file = os.path.join(folder, "api_key.txt")
    if os.path.exists(key_file):
        with open(key_file, "r") as f:
            key = f.read().strip().strip('"').strip("'").strip()
        if key != "" and key != "PASTE_YOUR_API_KEY_HERE":
            return key
    return None

API_KEY = load_api_key()

# Stores the selected place, search history and last map-click coordinates. This information remains available across Streamlit reruns during the session.
if "place" not in st.session_state:
    st.session_state.place = {"name": "Bengaluru", "lat": 12.9716, "lon": 77.5946, "source": "Default (city centre)"}
if "log" not in st.session_state:
    st.session_state.log = []
if "last_click" not in st.session_state:
    st.session_state.last_click = None

@st.cache_data(ttl=600)
def find_place(name, key):
    url = "https://api.openweathermap.org/geo/1.0/direct"
    response = requests.get(url, params={"q": name, "limit": 1, "appid": key}, timeout=15)
    response.raise_for_status()
    return response.json()

@st.cache_data(ttl=600)
def find_name_from_coordinates(lat, lon, key):
    url = "https://api.openweathermap.org/geo/1.0/reverse"
    response = requests.get(url, params={"lat": lat, "lon": lon, "limit": 1, "appid": key}, timeout=15)
    response.raise_for_status()
    return response.json()

@st.cache_data(ttl=3600)
def find_locality(lat, lon):
    """Neighbourhood name from OpenStreetMap (OpenWeather only gives district names like 'Bengaluru South')."""
    url = "https://nominatim.openstreetmap.org/reverse"
    headers = {"User-Agent": "weather-dashboard-student-project"}
    params = {"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 14}
    response = requests.get(url, params=params, headers=headers, timeout=15)
    response.raise_for_status()
    address = response.json().get("address", {})
    area = None
    for part in ["suburb", "neighbourhood", "city_district", "village", "town"]:
        if part in address:
            area = address[part]
            break
    city = address.get("city") or address.get("state_district")
    if area and city and area != city:
        return f"{area}, {city}"
    return area or city

def get_place_label(lat, lon):
    """Best name for a coordinate: neighbourhood first, OpenWeather district as backup."""
    try:
        label = find_locality(lat, lon)
        if label:
            return label
    except requests.exceptions.RequestException:
        pass        # the neighbourhood name is optional, so we just use the backup
    found = find_name_from_coordinates(lat, lon, API_KEY)
    if len(found) > 0:
        return found[0]["name"]
    return f"Point ({lat:.2f}, {lon:.2f})"

@st.cache_data(ttl=600)
def get_weather(lat, lon, key):
    url = "https://api.openweathermap.org/data/2.5/weather"
    response = requests.get(url, params={"lat": lat, "lon": lon, "appid": key, "units": "metric"}, timeout=15)
    response.raise_for_status()
    return response.json()

#Requests the five-day weather forecast for the selected coordinates. The returned data contains forecast records at three-hour intervals.
@st.cache_data(ttl=600)
def get_forecast(lat, lon, key):
    url = "https://api.openweathermap.org/data/2.5/forecast"
    response = requests.get(url, params={"lat": lat, "lon": lon, "appid": key, "units": "metric"}, timeout=15)
    response.raise_for_status()
    return response.json()

@st.cache_data(ttl=600)
def get_air_quality(lat, lon, key):
    url = "https://api.openweathermap.org/data/2.5/air_pollution"
    response = requests.get(url, params={"lat": lat, "lon": lon, "appid": key}, timeout=15)
    response.raise_for_status()
    return response.json()

#Fetches daily temperature and rainfall data from Open-Meteo from 2005 to the last full year, without an API key. Pandas converts the response into a DataFrame and extracts year and month columns.
@st.cache_data(ttl=86400)
def get_history(lat, lon):
    """Daily temperature and rainfall from 2005 to last year."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{FIRST_YEAR}-01-01",
        "end_date": f"{LAST_YEAR}-12-31",
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "auto",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    daily = response.json()["daily"]

    df = pd.DataFrame({
        "date": pd.to_datetime(daily["time"]),
        "temp": daily["temperature_2m_mean"],
        "temp_max": daily["temperature_2m_max"],
        "temp_min": daily["temperature_2m_min"],
        "rain": daily["precipitation_sum"],
    })
    df = df.dropna(subset=["temp"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    return df

def show_error(error):
    """Show WHY a request failed instead of a vague message."""
    if isinstance(error, requests.exceptions.HTTPError) and error.response is not None:
        code = error.response.status_code
        website = error.response.url.split("/")[2]
        if code == 401:
            st.error(f"{website} rejected the API key (error 401). Check api_key.txt: the key must be pasted "
                     f"exactly, and a new key can take up to 2 hours to activate.")
        elif code == 429:
            st.error(f"{website}: too many requests (error 429). Wait a minute and try again.")
        else:
            st.error(f"{website} returned error {code}.")
    else:
        st.error(f"Network problem: {error}. Check your internet connection (or a firewall blocking the site).")

st.sidebar.title("🌦️ Weather Dashboard")
page = st.sidebar.radio("Go to", ["Live Weather", "Forecast Analysis", "Climate History",
                                   "City Comparison", "Search Log"])
unit = st.sidebar.radio("Temperature unit", ["Celsius", "Fahrenheit"])

if API_KEY:
    st.sidebar.success("API key loaded from api_key.txt ✅")
else:
    st.sidebar.error("No API key found. Paste your key into api_key.txt and restart the app.")

st.sidebar.markdown("---")
st.sidebar.write("📍 **Browser location**")
with st.sidebar:
    my_location = streamlit_geolocation()
if my_location and my_location.get("latitude") is not None:
    st.sidebar.caption(f"Lat {my_location['latitude']:.4f}, Lon {my_location['longitude']:.4f}")
    accuracy = my_location.get("accuracy")
    if accuracy:
        st.sidebar.caption(f"Accuracy: about ±{accuracy:.0f} m")
        if accuracy > 1000:
            st.sidebar.warning("This laptop's location is only approximate (Wi-Fi/IP based). "
                               "Use the map click for an exact point.")
else:
    st.sidebar.caption("Allow location access in your browser to use the 'My Location' button.")

def convert(celsius):
    """Convert a temperature (number or column) to the unit chosen in the sidebar."""
    if unit == "Celsius":
        return celsius
    return celsius * 9 / 5 + 32

def convert_difference(diff):
    """A difference between two temperatures only needs the 9/5 factor."""
    if unit == "Celsius":
        return diff
    return diff * 1.8

def symbol():
    if unit == "Celsius":
        return "°C"
    return "°F"

def show_temp(celsius):
    return f"{convert(celsius):.1f} {symbol()}"

def show_diff(diff):
    return f"{convert_difference(diff):.1f} {symbol()}"

def month_name(number):
    return calendar.month_name[int(number)]

#Groups historical data by year and month to calculate average temperatures, rainfall and hot days. NumPy calculates the linear temperature trend and correlation statistics.
def summarise(df):
    """Calculate yearly and monthly numbers from the daily history."""
    yearly = df.groupby("year").agg(
        temp=("temp", "mean"),
        rain=("rain", "sum"),
    ).reset_index()
    yearly["hot_days"] = df[df["temp_max"] >= 35].groupby("year").size().reindex(yearly["year"]).fillna(0).values
    yearly["rainy_days"] = df[df["rain"] >= 2.5].groupby("year").size().reindex(yearly["year"]).fillna(0).values
    monthly = df.groupby("month").agg(
        temp=("temp", "mean"),
        temp_max=("temp_max", "mean"),
        temp_min=("temp_min", "mean"),
    )
    monthly["rain"] = df.groupby(["year", "month"])["rain"].sum().groupby("month").mean()
    monthly = monthly.reset_index()
    slope, intercept = np.polyfit(yearly["year"], yearly["temp"], 1)
    r = np.corrcoef(yearly["year"], yearly["temp"])[0, 1]

    result = {
        "yearly": yearly,
        "monthly": monthly,
        "slope": slope,
        "intercept": intercept,
        "r2": r ** 2,
        "avg_temp": yearly["temp"].mean(),
        "avg_rain": yearly["rain"].mean(),
        "avg_hot_days": yearly["hot_days"].mean(),
        "avg_rainy_days": yearly["rainy_days"].mean(),
        "temp_range": monthly["temp"].max() - monthly["temp"].min(),
        "monsoon_share": monthly[monthly["month"].between(6, 9)]["rain"].sum() / monthly["rain"].sum() * 100,
        "post_monsoon_share": monthly[monthly["month"].between(10, 12)]["rain"].sum() / monthly["rain"].sum() * 100,
    }
    return result

#Choosing a place (search box, GPS button, map click all use this)

def set_place(name, lat, lon, source):
    st.session_state.place = {"name": name, "lat": lat, "lon": lon, "source": source}
    weather = get_weather(lat, lon, API_KEY)
    st.session_state.log.append({
        "place": name,
        "temp_c": weather["main"]["temp"],
        "humidity": weather["main"]["humidity"],
        "time": datetime.now().strftime("%d-%m-%Y %H:%M"),
    })

st.title("🌦️ Weather & Climate Dashboard")
col1, col2, col3 = st.columns([4, 1, 1.4])
city_name = col1.text_input("Search a place", placeholder="e.g. Mysuru, London, Tokyo")
col2.write("")
col2.write("")
search = col2.button("🔍 Search")
col3.write("")
col3.write("")
gps = col3.button("📍 My Location")

if search and city_name.strip() != "":
    if not API_KEY:
        st.error("No API key found. Paste it into api_key.txt.")
    else:
        try:
            results = find_place(city_name.strip(), API_KEY)
            if len(results) == 0:
                st.error("Place not found. Check the spelling.")
            else:
                set_place(results[0]["name"], results[0]["lat"], results[0]["lon"], "Searched place")
        except requests.exceptions.RequestException as error:
            show_error(error)

if gps:
    if not API_KEY:
        st.error("No API key found. Paste it into api_key.txt.")
    elif not my_location or my_location.get("latitude") is None:
        st.error("Location not available yet. Allow location access in your browser and try again.")
    else:
        try:
            lat = float(my_location["latitude"])
            lon = float(my_location["longitude"])
            set_place(get_place_label(lat, lon), lat, lon, "Your GPS location")
        except requests.exceptions.RequestException as error:
            show_error(error)

place = st.session_state.place
st.subheader(f"📍 {place['name']}")
st.caption(f"{place['source']} · coordinates used: {place['lat']:.4f}, {place['lon']:.4f}")
if place["source"].startswith("Default"):
    st.caption("This is the default point. Click 'My Location' to use your own position.")

# PAGE 1: Live weather monitor
def show_live_weather():
    weather = get_weather(place["lat"], place["lon"], API_KEY)
    main = weather["main"]
    temp = main["temp"]
    wind = weather["wind"]["speed"]

    st.write(f"**{weather['weather'][0]['description'].title()}**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Temperature", show_temp(temp), f"Feels like {show_temp(main['feels_like'])}", delta_color="off")
    c2.metric("Humidity", f"{main['humidity']} %")
    if unit == "Celsius":
        c3.metric("Wind", f"{wind} m/s")
    else:
        c3.metric("Wind", f"{wind * 2.237:.1f} mph")
    c4.metric("Pressure", f"{main['pressure']} hPa")

    history = get_history(place["lat"], place["lon"])
    this_month = history[history["month"] == datetime.now().month]
    normal_low = this_month["temp_min"].mean()
    normal_high = this_month["temp_max"].mean()

    if temp > normal_high:
        comparison = f"{show_diff(temp - normal_high)} **above** the usual daytime high"
    elif temp < normal_low:
        comparison = f"{show_diff(normal_low - temp)} **below** the usual night-time low"
    else:
        comparison = "**within** the usual daily range"

    if main["humidity"] > 70:
        humidity_text = "high, so the air will feel sticky"
    elif main["humidity"] < 40:
        humidity_text = "low, so the air feels dry"
    else:
        humidity_text = "comfortable"

    if wind < 2:
        wind_text = "almost calm"
    elif wind < 6:
        wind_text = "a light to moderate breeze"
    else:
        wind_text = "strong - you will notice it outdoors"

    if main["feels_like"] > temp:
        feel_text = "warmer"
    else:
        feel_text = "cooler"

    st.info(
        f"**What this means**\n\n"
        f"- In {month_name(datetime.now().month)}, {place['name']} usually ranges from **{show_temp(normal_low)}** "
        f"(night) to **{show_temp(normal_high)}** (day), based on {FIRST_YEAR}-{LAST_YEAR}. "
        f"Right now it is {comparison}.\n"
        f"- Humidity is {humidity_text}.\n"
        f"- Wind is {wind_text}.\n"
        f"- It feels {show_diff(abs(main['feels_like'] - temp))} {feel_text} than the thermometer shows."
    )

    # Air quality
    st.subheader("Air quality")
    try:
        air = get_air_quality(place["lat"], place["lon"], API_KEY)["list"][0]
        aqi = air["main"]["aqi"]
        pm25 = air["components"]["pm2_5"]
        pm10 = air["components"]["pm10"]

        a1, a2, a3 = st.columns(3)
        a1.metric("Air Quality Index (1-5)", f"{aqi} - {AQI_NAMES[aqi]}")
        a2.metric("PM2.5", f"{pm25:.1f} µg/m³")
        a3.metric("PM10", f"{pm10:.1f} µg/m³")

        times = pm25 / 15
        if times > 1:
            who_text = f"about **{times:.1f} times** the WHO daily guideline of 15 µg/m³, which is not healthy for long exposure"
        else:
            who_text = "within the WHO daily guideline of 15 µg/m³"
        st.info(
            f"**Air quality insight**\n\n"
            f"- PM2.5 (tiny particles that reach deep into the lungs) is {who_text}.\n"
            f"- The air quality is rated **{AQI_NAMES[aqi].lower()}**."
        )
    except requests.exceptions.RequestException:
        st.warning("Air quality data is not available right now.")

    st.subheader("Map")
    st.caption("Click anywhere on the map to load the weather for that point.")
    my_map = folium.Map(location=[place["lat"], place["lon"]], zoom_start=10)
    folium.Marker([place["lat"], place["lon"]], tooltip=place["name"]).add_to(my_map)
    map_data = st_folium(my_map, key="main_map", width=900, height=350)

    if map_data and map_data.get("last_clicked"):
        click_lat = map_data["last_clicked"]["lat"]
        click_lon = map_data["last_clicked"]["lng"]
        if st.session_state.last_click != (click_lat, click_lon):
            st.session_state.last_click = (click_lat, click_lon)
            set_place(get_place_label(click_lat, click_lon), click_lat, click_lon, "Map click")
            st.rerun()

# PAGE 2: Forecast analysis

def show_forecast():
    data = get_forecast(place["lat"], place["lon"], API_KEY)

    rows = []
    for item in data["list"]:
        rows.append({
            "time": pd.to_datetime(item["dt"] + data["city"]["timezone"], unit="s"),
            "temp": item["main"]["temp"],
            "humidity": item["main"]["humidity"],
            "wind": item["wind"]["speed"],
            "rain_chance": item.get("pop", 0) * 100,
            "rain_mm": item.get("rain", {}).get("3h", 0),
        })
    df = pd.DataFrame(rows)
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour
    df["temp_show"] = convert(df["temp"])

    # chart 1
    st.subheader("1. Temperature over the next 5 days")
    st.caption("Each point is a 3-hour forecast. The peaks are afternoons and the dips are early mornings.")
    st.plotly_chart(px.line(df, x="time", y="temp_show", markers=True,
                            labels={"temp_show": f"Temperature ({symbol()})", "time": ""}),
                    use_container_width=True)

    hottest = df.loc[df["temp"].idxmax()]
    coldest = df.loc[df["temp"].idxmin()]
    daily = df.groupby("date").agg(max_temp=("temp", "max"), min_temp=("temp", "min"),
                                   rain_chance=("rain_chance", "max"), rain_mm=("rain_mm", "sum"),
                                   humidity=("humidity", "mean")).reset_index()
    swing = (daily["max_temp"] - daily["min_temp"]).mean()

    if swing > 10:
        swing_text = "A big swing like this usually means clear, dry air that cools quickly at night."
    elif swing < 6:
        swing_text = "A small swing usually means clouds or humidity are holding the heat in."
    else:
        swing_text = "This is a moderate swing, normal for partly cloudy weather."

    st.info(
        f"**Temperature insights**\n\n"
        f"- Warmest time: **{show_temp(hottest['temp'])}** on {hottest['time']:%A %d %b, %I %p}.\n"
        f"- Coolest time: **{show_temp(coldest['temp'])}** on {coldest['time']:%A %d %b, %I %p}.\n"
        f"- The average difference between day and night is **{show_diff(swing)}**. {swing_text}"
    )

    # chart 2
    st.subheader("2. Chance of rain")
    st.caption("Taller bars mean a higher chance of rain in that 3-hour slot.")
    st.plotly_chart(px.bar(df, x="time", y="rain_chance", labels={"rain_chance": "Chance of rain (%)", "time": ""}),
                    use_container_width=True)

    total_rain = df["rain_mm"].sum()
    if total_rain == 0:
        rain_text = "No measurable rain is expected in the next 5 days."
    else:
        wettest = daily.loc[daily["rain_mm"].idxmax()]
        rain_text = (f"About **{total_rain:.1f} mm** of rain is expected in total. "
                     f"The wettest day is **{wettest['date']:%A %d %b}** (about {wettest['rain_mm']:.1f} mm).")
    st.info(
        f"**Rain insights**\n\n"
        f"- The highest rain chance in any slot is **{df['rain_chance'].max():.0f}%**.\n"
        f"- {rain_text}"
    )

    # chart 3
    st.subheader("3. Humidity vs temperature")
    st.caption("Each dot is one forecast slot. If the dots slope downward, humidity drops as the air gets warmer.")
    st.plotly_chart(px.scatter(df, x="temp_show", y="humidity",
                               labels={"temp_show": f"Temperature ({symbol()})", "humidity": "Humidity (%)"}),
                    use_container_width=True)
    correlation = df["temp"].corr(df["humidity"])
    st.info(
        f"**Humidity insight**\n\n"
        f"- The correlation between temperature and humidity is **{correlation:.2f}**. "
        f"A negative value means humidity falls when it gets hotter. Warm air can hold more water vapour, "
        f"so the same amount of moisture shows a lower humidity percentage in the afternoon."
    )

    # chart 4: best day for outdoor plans
    st.subheader("4. Best day for outdoor plans")
    st.caption("A daytime slot (6 am to 7 pm) is 'good' if the temperature is 18-30 °C, the rain chance is "
               "below 30% and the wind is below 8 m/s. The day with the most good slots is the best day.")
    daytime = df[(df["hour"] >= 6) & (df["hour"] <= 19)].copy()
    daytime["good"] = (daytime["temp"] >= 18) & (daytime["temp"] <= 30) & \
                      (daytime["rain_chance"] < 30) & (daytime["wind"] < 8)
    score = daytime.groupby("date").agg(good_slots=("good", "sum"), total_slots=("good", "size")).reset_index()
    st.plotly_chart(px.bar(score, x="date", y="good_slots", text="good_slots",
                           labels={"good_slots": "Good daytime slots", "date": ""}),
                    use_container_width=True)

    best = score.loc[score["good_slots"].idxmax()]
    worst = score.loc[score["good_slots"].idxmin()]
    if best["good_slots"] == 0:
        st.info("**Planner insight**\n\n- No day meets all three conditions. Usually the reason is heat or rain.")
    else:
        st.info(
            f"**Planner insight**\n\n"
            f"- Best day: **{best['date']:%A %d %b}** with **{int(best['good_slots'])} of {int(best['total_slots'])}** "
            f"daytime slots in the comfort zone.\n"
            f"- Least suitable day: **{worst['date']:%A %d %b}** ({int(worst['good_slots'])} good slots)."
        )

    with st.expander("Daily summary table"):
        table = daily.copy()
        table["max_temp"] = convert(table["max_temp"])
        table["min_temp"] = convert(table["min_temp"])
        st.dataframe(table.round(1), use_container_width=True)

# PAGE 3: Climate history of the selected place
def show_climate_history():
    history = get_history(place["lat"], place["lon"])
    stats = summarise(history)
    yearly = stats["yearly"]
    monthly = stats["monthly"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average temperature", show_temp(stats["avg_temp"]))
    c2.metric("Rain per year", f"{stats['avg_rain']:.0f} mm")
    c3.metric("Rainy days per year", f"{stats['avg_rainy_days']:.0f}")
    c4.metric("Hot days (35°C+) per year", f"{stats['avg_hot_days']:.0f}")

    # chart 1: temperature by month
    st.subheader("1. Temperature through the year")
    st.caption("Average temperature for each month, calculated from all years of data.")
    chart_data = monthly.copy()
    chart_data["month_name"] = chart_data["month"].apply(lambda m: calendar.month_abbr[m])
    for column in ["temp", "temp_max", "temp_min"]:
        chart_data[column] = convert(chart_data[column])
    st.plotly_chart(px.line(chart_data, x="month_name", y=["temp_max", "temp", "temp_min"], markers=True,
                            labels={"value": f"Temperature ({symbol()})", "month_name": "", "variable": ""}),
                    use_container_width=True)

    hottest = monthly.loc[monthly["temp"].idxmax()]
    coolest = monthly.loc[monthly["temp"].idxmin()]
    st.info(
        f"**Temperature insights**\n\n"
        f"- Hottest month: **{month_name(hottest['month'])}** (average {show_temp(hottest['temp'])}, "
        f"daytime highs around {show_temp(hottest['temp_max'])}).\n"
        f"- Coolest month: **{month_name(coolest['month'])}** (average {show_temp(coolest['temp'])}).\n"
        f"- The difference between them is **{show_diff(stats['temp_range'])}**."
    )

    # chart 2: rainfall by month
    st.subheader("2. When does it rain?")
    st.caption("Average rainfall in each month. Tall bars show the rainy season.")
    st.plotly_chart(px.bar(chart_data, x="month_name", y="rain", labels={"rain": "Rain (mm)", "month_name": ""}),
                    use_container_width=True)

    wettest = monthly.loc[monthly["rain"].idxmax()]
    dry_months = (monthly["rain"] < 25).sum()
    st.info(
        f"**Rainfall insights**\n\n"
        f"- Wettest month: **{month_name(wettest['month'])}** with about **{wettest['rain']:.0f} mm**.\n"
        f"- **{stats['monsoon_share']:.0f}%** of the yearly rain falls from June to September "
        f"(south-west monsoon) and **{stats['post_monsoon_share']:.0f}%** from October to December.\n"
        f"- **{dry_months} months** get less than 25 mm of rain, so they are effectively dry."
    )

    # chart 3: warming trend
    st.subheader("3. Is it getting warmer?")
    st.caption("Each dot is the average temperature of one year. The red line is the straight-line trend.")
    trend_line = stats["slope"] * yearly["year"] + stats["intercept"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yearly["year"], y=convert(yearly["temp"]), mode="markers+lines", name="Yearly average"))
    fig.add_trace(go.Scatter(x=yearly["year"], y=convert(trend_line), mode="lines", name="Trend",
                             line=dict(color="red", dash="dot")))
    fig.update_layout(yaxis_title=f"Temperature ({symbol()})")
    st.plotly_chart(fig, use_container_width=True)

    per_decade = stats["slope"] * 10
    if stats["r2"] < 0.15:
        strength = "The line fits poorly, so year-to-year changes are bigger than the trend. This is weak evidence."
    elif stats["r2"] < 0.4:
        strength = "The trend is real but noisy."
    else:
        strength = "The line fits well, so the trend is fairly clear."
    if per_decade > 0:
        direction = "warming"
    else:
        direction = "cooling"
    warmest_year = yearly.loc[yearly["temp"].idxmax()]
    st.info(
        f"**Trend insights**\n\n"
        f"- The trend shows **{direction} of {show_diff(abs(per_decade))} per decade** (R² = {stats['r2']:.2f}). {strength}\n"
        f"- Warmest year: **{int(warmest_year['year'])}** ({show_temp(warmest_year['temp'])}).\n"
        f"- Only {len(yearly)} years of data are used, which is short for climate conclusions."
    )

    # chart 4: hot days
    st.subheader("4. Number of hot days")
    st.caption("Days per year when the highest temperature reached 35 °C (95 °F) or more.")
    st.plotly_chart(px.bar(yearly, x="year", y="hot_days", labels={"hot_days": "Hot days", "year": ""}),
                    use_container_width=True)
    first_years = yearly.head(5)["hot_days"].mean()
    last_years = yearly.tail(5)["hot_days"].mean()
    if last_years > first_years:
        more_text = "more"
    else:
        more_text = "fewer or equal"
    st.info(
        f"**Heat insight**\n\n"
        f"- The first 5 years average **{first_years:.0f}** hot days a year; the last 5 years average "
        f"**{last_years:.0f}**. That means {more_text} hot days recently."
    )

# PAGE 4: Compare cities

def show_city_comparison():
    st.write("Six Indian cities with very different climates are compared using the same 20 years of data.")

    all_stats = {}
    for city in CITIES:
        lat, lon = CITIES[city]
        all_stats[city] = summarise(get_history(lat, lon))

    rows = []
    for city in all_stats:
        s = all_stats[city]
        rows.append({
            "City": city,
            "Avg temp": s["avg_temp"],
            "Seasonal range": s["temp_range"],
            "Rain per year (mm)": s["avg_rain"],
            "Rainy days per year": s["avg_rainy_days"],
            "Hot days per year": s["avg_hot_days"],
            "Jun-Sep rain (%)": s["monsoon_share"],
            "Oct-Dec rain (%)": s["post_monsoon_share"],
            "Trend per decade": s["slope"] * 10,
            "R2": s["r2"],
        })
    table = pd.DataFrame(rows)

    #  heatmap
    st.subheader("1. Temperature of each city by month")
    st.caption("Darker red = hotter. A row with similar colours all year has a steady climate.")
    month_labels = [calendar.month_abbr[m] for m in range(1, 13)]
    grid = np.array([all_stats[c]["monthly"]["temp"].values for c in all_stats])
    st.plotly_chart(px.imshow(convert(grid), x=month_labels, y=list(all_stats), text_auto=".0f",
                              color_continuous_scale="RdYlBu_r", aspect="auto"),
                    use_container_width=True)

    hottest = table.loc[table["Avg temp"].idxmax()]
    coolest = table.loc[table["Avg temp"].idxmin()]
    steady = table.loc[table["Seasonal range"].idxmin()]
    seasonal = table.loc[table["Seasonal range"].idxmax()]
    st.info(
        f"**Temperature insights**\n\n"
        f"- **{hottest['City']}** is the hottest on average ({show_temp(hottest['Avg temp'])}) and "
        f"**{coolest['City']}** is the coolest ({show_temp(coolest['Avg temp'])}).\n"
        f"- **{steady['City']}** has the steadiest temperature through the year "
        f"(only {show_diff(steady['Seasonal range'])} between hottest and coolest month), while "
        f"**{seasonal['City']}** has the strongest seasons ({show_diff(seasonal['Seasonal range'])}).\n"
        f"- Cities near the sea, like Mumbai and Chennai, stay steadier because the ocean heats and cools slowly. "
        f"Delhi and Jaipur are far from the sea, so they swing between hot summers and cool winters. "
        f"Bengaluru is cooler than its latitude suggests because it is about 900 m above sea level."
    )

    #  rainfall lines
    st.subheader("2. Rainfall through the year")
    st.caption("Average rain in each month. The peak shows when the monsoon arrives.")
    rain_rows = []
    for city in all_stats:
        for _, row in all_stats[city]["monthly"].iterrows():
            rain_rows.append({"City": city, "Month": calendar.month_abbr[int(row["month"])], "Rain (mm)": row["rain"]})
    st.plotly_chart(px.line(pd.DataFrame(rain_rows), x="Month", y="Rain (mm)", color="City", markers=True,
                            category_orders={"Month": month_labels}),
                    use_container_width=True)

    wettest = table.loc[table["Rain per year (mm)"].idxmax()]
    driest = table.loc[table["Rain per year (mm)"].idxmin()]
    late = table.loc[table["Oct-Dec rain (%)"].idxmax()]
    st.info(
        f"**Rainfall insights**\n\n"
        f"- **{wettest['City']}** is the wettest ({wettest['Rain per year (mm)']:.0f} mm a year) and "
        f"**{driest['City']}** is the driest ({driest['Rain per year (mm)']:.0f} mm a year). "
        f"That is about {wettest['Rain per year (mm)'] / driest['Rain per year (mm)']:.1f} times more rain.\n"
        f"- **{late['City']}** gets the biggest share of its rain in October-December "
        f"({late['Oct-Dec rain (%)']:.0f}%), the north-east monsoon season, while the other cities depend "
        f"mostly on June-September."
    )

    # bubble chart
    st.subheader("3. Climate map: warm vs wet vs hot days")
    st.caption("Each bubble is a city. Further right = warmer on average, higher up = wetter. "
               "A bigger bubble = more hot days (35 °C or above) per year.")
    bubble = table.copy()
    bubble["Avg temp"] = convert(bubble["Avg temp"])
    bubble["Bubble size"] = bubble["Hot days per year"] + 2
    fig = px.scatter(bubble, x="Avg temp", y="Rain per year (mm)", size="Bubble size", color="City", text="City",
                     size_max=45, labels={"Avg temp": f"Average temperature ({symbol()})"})
    fig.update_traces(textposition="top center")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    most_hot_days = table.loc[table["Hot days per year"].idxmax()]
    st.info(
        f"**Climate map insight**\n\n"
        f"- **{most_hot_days['City']}** has the most hot days (**{most_hot_days['Hot days per year']:.0f} a year**).\n"
        f"- The average temperature alone can hide heat stress. A city can have a moderate average but still "
        f"have many very hot days before the monsoon."
    )

    # warming trend
    st.subheader("4. Warming trend")
    st.caption("Change in average yearly temperature per decade. Bars near zero are just normal ups and downs.")
    trend_table = table.copy()
    trend_table["Trend"] = convert_difference(trend_table["Trend per decade"])
    st.plotly_chart(px.bar(trend_table, x="City", y="Trend", color="Trend",
                           labels={"Trend": f"{symbol()} per decade"},
                           color_continuous_scale="RdBu_r", color_continuous_midpoint=0),
                    use_container_width=True)
    fastest = table.loc[table["Trend per decade"].idxmax()]
    weak_count = (table["R2"] < 0.15).sum()
    st.info(
        f"**Trend insights**\n\n"
        f"- **{fastest['City']}** shows the fastest warming: **{show_diff(fastest['Trend per decade'])} per decade**.\n"
        f"- For **{weak_count} of {len(table)}** cities the line explains very little of the year-to-year change "
        f"(R² below 0.15), so those trends are only a rough guide. "
        f"All trends use just {LAST_YEAR - FIRST_YEAR + 1} years of data."
    )

    with st.expander("Full comparison table"):
        shown = table.copy()
        shown["Avg temp"] = convert(shown["Avg temp"])
        shown["Seasonal range"] = convert_difference(shown["Seasonal range"])
        shown["Trend per decade"] = convert_difference(shown["Trend per decade"])
        st.dataframe(shown.round(2), use_container_width=True)

# PAGE 5: Search log

def show_search_log():
    if len(st.session_state.log) == 0:
        st.info("You have not searched any place yet. Use the search box above.")
        return

    log = pd.DataFrame(st.session_state.log)
    log["temp_show"] = convert(log["temp_c"])
    st.caption("Temperature at the moment of each search.")
    st.plotly_chart(px.bar(log, x="place", y="temp_show", labels={"temp_show": f"Temperature ({symbol()})", "place": ""}),
                    use_container_width=True)

    if len(log) > 1:
        hot = log.loc[log["temp_c"].idxmax()]
        cold = log.loc[log["temp_c"].idxmin()]
        st.info(f"Warmest place you searched: **{hot['place']}** ({show_temp(hot['temp_c'])}). "
                f"Coolest: **{cold['place']}** ({show_temp(cold['temp_c'])}).")

    st.dataframe(log, use_container_width=True)
    st.download_button("Download as CSV", log.to_csv(index=False), "search_log.csv", "text/csv")


if not API_KEY and page in ["Live Weather", "Forecast Analysis"]:
    st.warning("No API key found. Paste your OpenWeatherMap key into api_key.txt and restart the app.")
else:
    try:
        if page == "Live Weather":
            show_live_weather()
        elif page == "Forecast Analysis":
            show_forecast()
        elif page == "Climate History":
            show_climate_history()
        elif page == "City Comparison":
            show_city_comparison()
        else:
            show_search_log()
    except requests.exceptions.RequestException as error:
        show_error(error)