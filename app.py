from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import numpy as np
import pickle
import requests
import random
import time
from datetime import datetime
import pytz

app = Flask(__name__)
CORS(app)

# --------------------------------------------------
# TOMTOM API KEY
# Get free key at: https://developer.tomtom.com
# Free tier: 2,500 requests/day — email only, no card
# --------------------------------------------------
TOMTOM_API_KEY = "YOUR_TOMTOM_API_KEY_HERE"

# Bangalore timezone
IST = pytz.timezone("Asia/Kolkata")


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------
@app.route("/")
def home():
    return "🚦 Smart Traffic Prediction API Running"


# --------------------------------------------------
# LSTM MODEL
# input_size=2, hidden_size=64, output=3
# --------------------------------------------------
class TrafficLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=2, hidden_size=64, batch_first=True)
        self.fc   = nn.Linear(64, 3)

    def forward(self, x):
        out, _ = self.lstm(x)
        out    = out[:, -1, :]
        return self.fc(out)


model = TrafficLSTM()
model.load_state_dict(torch.load("traffic_model.pth", map_location="cpu"))
model.eval()

scaler = pickle.load(open("scaler.pkl", "rb"))

# Scaler bounds (from saved scaler)
VEHICLE_MIN = 4233.0
VEHICLE_MAX = 72039.0


# --------------------------------------------------
# TIME CONTEXT
# Returns dict with current time info + a time-of-day
# multiplier that adjusts expected vehicle count.
# Peak hours → higher expected volume.
# --------------------------------------------------
def get_time_context():
    now  = datetime.now(IST)
    hour = now.hour
    dow  = now.strftime("%A")         # Monday, Tuesday …
    date = now.strftime("%d %b %Y")   # 20 Apr 2026
    clock= now.strftime("%I:%M %p")   # 08:35 AM

    # Time-of-day label
    if   5  <= hour < 9:  period = "Morning peak"
    elif 9  <= hour < 12: period = "Mid morning"
    elif 12 <= hour < 14: period = "Afternoon"
    elif 14 <= hour < 18: period = "Evening"
    elif 18 <= hour < 21: period = "Evening peak"
    elif 21 <= hour < 24: period = "Night"
    else:                 period = "Late night"

    # Multiplier: scales raw LSTM output up/down by time of day
    # Peak hours have naturally higher vehicle counts
    peak_hours = {
        8: 1.30, 9: 1.35, 10: 1.15,
        17: 1.25, 18: 1.40, 19: 1.35, 20: 1.20,
        13: 1.10, 14: 1.05,
        0: 0.40, 1: 0.35, 2: 0.30, 3: 0.30, 4: 0.35
    }
    # Weekend reduction
    weekend_factor = 0.80 if dow in ("Saturday", "Sunday") else 1.0
    time_multiplier = peak_hours.get(hour, 1.0) * weekend_factor

    return {
        "date":            date,
        "time":            clock,
        "day":             dow,
        "period":          period,
        "time_multiplier": round(time_multiplier, 2)
    }


# --------------------------------------------------
# TOMTOM TRAFFIC API
# Returns (anchor, live_data) where anchor ∈ [0,1]
#   0.0 = free flow,  1.0 = fully jammed
# live_data includes speed, freeflow, confidence
# --------------------------------------------------
def get_live_traffic(lat, lon):
    url    = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
    params = {"point": f"{lat},{lon}", "unit": "KMPH", "key": TOMTOM_API_KEY}

    try:
        resp = requests.get(url, params=params, timeout=6)

        if resp.status_code == 404:
            return random.uniform(0.1, 0.9), None
        if resp.status_code != 200:
            print(f"[TomTom] HTTP {resp.status_code} at ({lat:.4f},{lon:.4f})")
            return random.uniform(0.1, 0.9), None

        fd       = resp.json().get("flowSegmentData", {})
        current  = fd.get("currentSpeed",  None)
        freeflow = fd.get("freeFlowSpeed", None)
        conf     = fd.get("confidence",    None)

        if current is None or freeflow is None:
            return random.uniform(0.1, 0.9), None

        anchor = 1.0 - min(current / freeflow, 1.0) if freeflow > 0 else 0.5

        # Congestion % (0–100)
        congestion_pct = round(anchor * 100, 1)

        # Speed drop vs free flow
        speed_drop_pct = round((1.0 - min(current / freeflow, 1.0)) * 100, 1) if freeflow > 0 else 0.0

        live_data = {
            "current_speed_kmh":  round(float(current),  1),
            "freeflow_speed_kmh": round(float(freeflow), 1),
            "speed_drop_pct":     speed_drop_pct,
            "congestion_pct":     congestion_pct,
            "confidence":         round(float(conf), 2) if conf is not None else None,
            "source":             "TomTom Traffic API"
        }
        return float(anchor), live_data

    except requests.exceptions.Timeout:
        print(f"[TomTom] Timeout at ({lat:.4f},{lon:.4f})")
        return random.uniform(0.1, 0.9), None
    except Exception as e:
        print(f"[TomTom] Error: {e}")
        return random.uniform(0.1, 0.9), None


# --------------------------------------------------
# BUILD LSTM INPUT SEQUENCE
# Uses current congestion anchor + time-of-day multiplier
# to shape the 12-step input window
# --------------------------------------------------
def get_sequence(anchor: float):
    base       = np.full((12, 2), anchor, dtype=np.float32)
    base[:, 1] = 1.0 - anchor   # speed feature is inverse of congestion
    noise      = np.random.normal(0, 0.02, size=(12, 2)).astype(np.float32)
    return np.clip(base + noise, 0.0, 1.0)


# --------------------------------------------------
# RUN LSTM → predicted vehicle count (15 min ahead)
# Then apply time-of-day multiplier for realism
# --------------------------------------------------
def run_model(anchor: float, time_multiplier: float = 1.0):
    seq    = get_sequence(anchor)
    tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)  # (1,12,2)

    with torch.no_grad():
        output = model(tensor).numpy()[0]   # (3,)

    output_2col = np.column_stack([output, np.zeros(3)])  # (3,2)
    inverted    = scaler.inverse_transform(output_2col)   # (3,2)

    # Step-2 = 15 min ahead, col-0 = vehicle count
    raw_vehicles = max(0.0, float(inverted[2, 0]))

    # Apply time-of-day multiplier
    adjusted = raw_vehicles * time_multiplier
    adjusted = max(0.0, min(adjusted, VEHICLE_MAX * 1.1))  # cap at ~10% above max

    return round(adjusted, 0)


# --------------------------------------------------
# COMPUTE ALL METRICS from anchor + live + model
# This is the single source of truth for what
# gets returned to the frontend for every point.
# --------------------------------------------------
def compute_metrics(anchor: float, live_data: dict, time_ctx: dict):
    vehicles_predicted = run_model(anchor, time_ctx["time_multiplier"])

    # Congestion % — from TomTom if available, else from anchor
    if live_data:
        congestion_pct    = live_data["congestion_pct"]
        current_speed     = live_data["current_speed_kmh"]
        freeflow_speed    = live_data["freeflow_speed_kmh"]
        speed_drop_pct    = live_data["speed_drop_pct"]
        confidence        = live_data.get("confidence")
        data_source       = "TomTom Traffic API"
    else:
        congestion_pct    = round(anchor * 100, 1)
        current_speed     = None
        freeflow_speed    = None
        speed_drop_pct    = None
        confidence        = None
        data_source       = "Fallback estimate"

    # Traffic status label
    if   congestion_pct < 25:  status = "Free flow"
    elif congestion_pct < 50:  status = "Light traffic"
    elif congestion_pct < 75:  status = "Moderate traffic"
    else:                      status = "Heavy traffic"

    # Estimated travel delay factor (multiplier on free-flow travel time)
    if   congestion_pct < 25:  delay_factor = 1.0
    elif congestion_pct < 50:  delay_factor = 1.2
    elif congestion_pct < 75:  delay_factor = 1.6
    else:                      delay_factor = 2.2

    return {
        # Core metrics
        "vehicles_predicted_15min": int(vehicles_predicted),
        "congestion_pct":           congestion_pct,
        "status":                   status,

        # Speed info
        "current_speed_kmh":        current_speed,
        "freeflow_speed_kmh":       freeflow_speed,
        "speed_drop_pct":           speed_drop_pct,

        # Time context
        "date":                     time_ctx["date"],
        "time":                     time_ctx["time"],
        "day":                      time_ctx["day"],
        "period":                   time_ctx["period"],

        # Quality / meta
        "delay_factor":             delay_factor,
        "confidence":               confidence,
        "data_source":              data_source,
    }


# --------------------------------------------------
# HELPERS
# --------------------------------------------------
def clean_text(text):
    return text.strip().lower()

def get_coordinates(place):
    url     = "https://nominatim.openstreetmap.org/search"
    headers = {"User-Agent": "traffic-prediction-app/1.0"}
    params  = {"q": place + ", Bangalore, Karnataka, India", "format": "json", "limit": 1}
    resp    = requests.get(url, params=params, headers=headers, timeout=6)
    data    = resp.json()
    if not data:
        return None
    return float(data[0]["lat"]), float(data[0]["lon"])

def get_route_points(src, dst):
    url  = (f"http://router.project-osrm.org/route/v1/driving/"
            f"{src[1]},{src[0]};{dst[1]},{dst[0]}?overview=full&geometries=geojson")
    resp = requests.get(url, timeout=10).json()
    if "routes" not in resp:
        return []
    coords = resp["routes"][0]["geometry"]["coordinates"]
    route  = [(lat, lon) for lon, lat in coords]
    step   = max(1, len(route) // 30)
    return route[::step]


# --------------------------------------------------
# AREA PREDICTION
# --------------------------------------------------
@app.route("/predict_area", methods=["POST"])
def predict_area():
    try:
        area   = clean_text(request.json.get("area", ""))
        coords = get_coordinates(area)
        if not coords:
            return jsonify({"error": "Location not found. Try a more specific name."})

        lat, lon  = coords
        time_ctx  = get_time_context()
        anchor, live_data = get_live_traffic(lat, lon)
        metrics   = compute_metrics(anchor, live_data, time_ctx)

        return jsonify({
            "area": area,
            "lat":  lat,
            "lon":  lon,
            **metrics
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# --------------------------------------------------
# ROUTE PREDICTION
# --------------------------------------------------
@app.route("/predict_route", methods=["POST"])
def predict_route():
    try:
        source      = clean_text(request.json.get("source",      ""))
        destination = clean_text(request.json.get("destination", ""))

        src_coords = get_coordinates(source)
        dst_coords = get_coordinates(destination)

        if not src_coords or not dst_coords:
            return jsonify({"error": "One or both locations not found."})

        route_points = get_route_points(src_coords, dst_coords)
        if not route_points:
            return jsonify({"error": "Could not find a driving route."})

        time_ctx = get_time_context()   # same time context for all points
        result   = []

        for lat, lon in route_points:
            anchor, live_data = get_live_traffic(lat, lon)
            metrics           = compute_metrics(anchor, live_data, time_ctx)

            result.append({
                "lat": lat,
                "lon": lon,
                **metrics
            })
            time.sleep(0.05)   # courtesy delay for TomTom API

        return jsonify({
            "route":    result,
            "date":     time_ctx["date"],
            "time":     time_ctx["time"],
            "day":      time_ctx["day"],
            "period":   time_ctx["period"],
        })

    except Exception as e:
        return jsonify({"error": str(e)})


# --------------------------------------------------
# RUN APP
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)