import pandas as pd
import requests
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
from sklearn.ensemble import RandomForestRegressor

LATITUDE = 47.6253
LONGITUDE = 19.0142
START_DATE = "2015-01-01"
END_DATE = "2026-08-15"

def get_weather_data():
    print("1/4 - Történelmi adatok letöltése a tanításhoz...")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ["temperature_2m", "precipitation", "wind_speed_10m", 
                   "surface_pressure", "cloud_cover", "relative_humidity_2m"],
        "timezone": "Europe/Budapest"
    }
    
    data = requests.get(url, params = params).json()["hourly"]
    df = pd.DataFrame({
        "date": pd.to_datetime(data["time"]),
        "temp": data["temperature_2m"],
        "prcp": data["precipitation"],
        "wspd": data["wind_speed_10m"],
        "pres": data["surface_pressure"],
        "cloud": data["cloud_cover"],
        "humid": data["relative_humidity_2m"]
    }).set_index("date").interpolate(method = "linear").bfill()
    return df

def engineer_features(df):
    print("2/4 - AI memóriájának kialakítása...")
    df["hour"] = df.index.hour
    df["month"] = df.index.month
    df["temp_lag_3h"] = df["temp"].shift(3)
    df["temp_lag_24h"] = df["temp"].shift(24)
    
    df["target_temp"] = df["temp"].shift(-1)
    df["target_prcp"] = df["prcp"].shift(-1)
    df["target_wspd"] = df["wspd"].shift(-1)
    df["target_pres"] = df["pres"].shift(-1)
    df["target_cloud"] = df["cloud"].shift(-1)
    df["target_humid"] = df["humid"].shift(-1)
    
    return df.dropna()

def train_model(df):
    print("3/4 - AI betanítása...")
    features = ["temp", "prcp", "wspd", "pres", "cloud", "humid", "hour", "month", "temp_lag_3h", "temp_lag_24h"]
    targets = ["target_temp", "target_prcp", "target_wspd", "target_pres", "target_cloud", "target_humid"]
    
    X = df[features]
    y = df[targets]
    
    model = RandomForestRegressor(n_estimators = 100, min_samples_leaf = 2, random_state = 42, n_jobs = -1)
    model.fit(X, y)
    print("---> SIKER! AI készen áll a 7 napos szimulációra.")
    return model

def predict_and_plot_week(model):
    print("4/4 - Élő adatok bekérése és az 1 hetes (168 órás) jövő szimulálása...")
    
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "past_days": 4, 
        "forecast_days": 1,
        "hourly": ["temperature_2m", "precipitation", "wind_speed_10m", 
                   "surface_pressure", "cloud_cover", "relative_humidity_2m"],
        "timezone": "Europe/Budapest"
    }
    
    data = requests.get(url, params = params).json()["hourly"]
    live_df = pd.DataFrame({
        "date": pd.to_datetime(data["time"]),
        "temp": data["temperature_2m"],
        "prcp": data["precipitation"],
        "wspd": data["wind_speed_10m"],
        "pres": data["surface_pressure"],
        "cloud": data["cloud_cover"],
        "humid": data["relative_humidity_2m"]
    }).set_index("date").interpolate(method = "linear").bfill()
    
    now = pd.Timestamp.now().floor("h")
    buffer = live_df[live_df.index <= now].copy()
    
    if len(buffer) < 25:
        print("Error: Not enough historical data. Need at least 25 hours.")
        return
    
    future_dates = []
    future_preds = []
    curr_time = now
    
    for _ in range(168):
        t_row = buffer.iloc[-1]
        t_minus_3 = buffer.iloc[-4] if len(buffer) >= 4 else buffer.iloc[0]
        t_minus_24 = buffer.iloc[-25] if len(buffer) >= 25 else buffer.iloc[0]
        
        X_live = pd.DataFrame([[
            t_row["temp"], t_row["prcp"], t_row["wspd"], t_row["pres"], t_row["cloud"], t_row["humid"],
            curr_time.hour, curr_time.month,
            t_minus_3["temp"], t_minus_24["temp"]
        ]], columns = ["temp", "prcp", "wspd", "pres", "cloud", "humid", "hour", "month", "temp_lag_3h", "temp_lag_24h"])
        
        pred = model.predict(X_live)[0]
        
        curr_time += pd.Timedelta(hours = 1)
        future_dates.append(curr_time)
        future_preds.append(pred)
        
        new_row = pd.DataFrame([[
            pred[0], pred[1], pred[2], pred[3], pred[4], pred[5]
        ]], columns = ["temp", "prcp", "wspd", "pres", "cloud", "humid"], index = [curr_time])
        
        buffer = pd.concat([buffer, new_row])
    
    future_dates = [now] + future_dates
    past_last = buffer.loc[now]
    
    temp_pred = [past_last["temp"]] + [p[0] for p in future_preds]
    prcp_pred = [past_last["prcp"]] + [p[1] if p[1] >= 0.2 else 0 for p in future_preds]
    wspd_pred = [past_last["wspd"]] + [p[2] for p in future_preds]
    cloud_pred = [past_last["cloud"]] + [p[4] for p in future_preds]
    humid_pred = [past_last["humid"]] + [p[5] for p in future_preds]
    
    past_plot = buffer[buffer.index <= now]
    past_plot = past_plot.iloc[-72:]
    
    fig, axs = plt.subplots(4, 1, figsize = (14, 12), sharex = True)
    fig.suptitle("7 napos autoregresszív előrejelzés", fontsize = 18, fontweight = "bold")
    
    def plot_var(ax, past_dates, past_vals, fut_dates, fut_vals, ylabel, color1, color2, label1 = "Tényszerű", label2 = "Jósolt"):
        ax.plot(past_dates, past_vals, label = label1, color = color1, linewidth = 2.5)
        ax.plot(fut_dates, fut_vals, label = label2, color = color2, linestyle = "--", linewidth = 2.5)
        ax.axvline(x = now, color = "black", linestyle = "-", linewidth = 3, label = "JELENLEGI IDŐ")
        ax.set_ylabel(ylabel, fontsize = 12, fontweight = "bold")
        ax.legend(loc = "upper left", fontsize = 11)
        ax.grid(True, linestyle = ":", alpha = 0.8)

    plot_var(axs[0], past_plot.index, past_plot["temp"], future_dates, temp_pred, "Hőmérséklet (°C)", "royalblue", "red")
    plot_var(axs[1], past_plot.index, past_plot["prcp"], future_dates, prcp_pred, "Csapadék (mm)", "teal", "deepskyblue")
    plot_var(axs[2], past_plot.index, past_plot["wspd"], future_dates, wspd_pred, "Szél (km/h)", "forestgreen", "lime")
    
    axs[3].plot(past_plot.index, past_plot["cloud"], label = "Tényszerű felhőzet", color = "gray", linewidth = 2.5)
    axs[3].plot(future_dates, cloud_pred, label = "Jósolt felhőzet", color = "silver", linestyle = "--", linewidth = 2.5)
    axs[3].plot(past_plot.index, past_plot["humid"], label = "Tényszerű pára", color = "purple", linewidth = 2.5)
    axs[3].plot(future_dates, humid_pred, label = "Jósolt pára", color = "magenta", linestyle = "--", linewidth = 2.5)
    
    axs[3].axvline(x = now, color = "black", linestyle = "-", linewidth = 3, label = "JELENLEGI IDŐ")
    axs[3].set_ylabel("Százalék (%)", fontsize = 12, fontweight = "bold")
    axs[3].set_ylim(-5, 105)
    axs[3].legend(loc = "upper left", fontsize = 10, ncol = 2)
    axs[3].grid(True, linestyle = ":", alpha = 0.8)
    
    axs[3].xaxis.set_major_locator(mdates.HourLocator(interval = 12))
    axs[3].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    
    plt.xlabel("Dátum és Idő", fontsize = 14, fontweight = "bold")
    plt.xticks(rotation = 0, ha = "center")
    
    plt.tight_layout(rect = [0, 0, 1, 0.98])
    plt.show()

if __name__ == "__main__":
    weather_data = get_weather_data()
    prepared_data = engineer_features(weather_data)
    trained_model = train_model(prepared_data)
    predict_and_plot_week(trained_model)