# imports
import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, box
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

# paths
ZONES_PATH = "Fire_Hazard_Severity_Zones.geojson"
INC_PATH   = "California_Fire_Incidents.csv"
OUT_PRED   = "data_exports/risk_predictions.csv"
OUT_ALERTS = "data_exports/alerts.csv"
OUT_ZONES  = "data_exports/zones_features.csv"

os.makedirs("data_exports", exist_ok=True)

# -----------------------------
# 1) Load hazard polygons (zones)
# -----------------------------
zones = gpd.read_file(ZONES_PATH)
if zones.crs is None:
    zones.set_crs(epsg=4326, inplace=True)
else:
    zones = zones.to_crs(epsg=4326)

# Minimal ID
if "OBJECTID" in zones.columns:
    zones["zone_id"] = zones["OBJECTID"].astype(str)
else:
    zones["zone_id"] = zones.index.astype(str)

# Map HAZ_CLASS to numeric weight 
haz_col = "HAZ_CLASS" if "HAZ_CLASS" in zones.columns else None
haz_map = {"Very High": 1.0, "High": 0.8, "Moderate": 0.5, "Low": 0.2, "Unknown": 0.5}
zones["hazard_weight"] = zones[haz_col].map(haz_map) if haz_col else 0.6

# Centroids (useful for BI)
zones["lon"] = zones.geometry.centroid.x
zones["lat"] = zones.geometry.centroid.y

# -----------------------------
# 2) Load incidents (points)
# -----------------------------
inc = pd.read_csv(INC_PATH)

# Guess coordinate columns
lat_candidates = [c for c in inc.columns if c.lower() in ("latitude","lat","y")]
lon_candidates = [c for c in inc.columns if c.lower() in ("longitude","lon","long","x")]
if not lat_candidates or not lon_candidates:
    raise ValueError("Could not find lat/lon columns in incidents CSV.")
latc, lonc = lat_candidates[0], lon_candidates[0]

# Optionally parse date if present
date_col = None
for c in inc.columns:
    if "date" in c.lower():
        date_col = c; break
if date_col:
    inc[date_col] = pd.to_datetime(inc[date_col], errors="coerce")

ginc = gpd.GeoDataFrame(
    inc,
    geometry=[Point(xy) for xy in zip(inc[lonc], inc[latc])],
    crs="EPSG:4326"
)

# -----------------------------
# 3) Spatial join: tag incidents with zone_id
# -----------------------------
join = gpd.sjoin(ginc, zones[["zone_id","geometry"]], how="left", predicate="within")

# Basic historical features per zone
hist = join.groupby("zone_id").size().rename("incident_count").reset_index()
zones = zones.merge(hist, on="zone_id", how="left")
zones["incident_count"] = zones["incident_count"].fillna(0)

# Normalize counts to [0,1]
zones["incident_norm"] = 0.0 if zones["incident_count"].max()==0 else zones["incident_count"]/zones["incident_count"].max()

# -----------------------------
# For demo: proxy "dryness" from hazard_weight and incident_norm
zones["dryness_proxy"] = 0.6*zones["hazard_weight"] + 0.4*zones["incident_norm"]

# Example “wind_risk” proxy (random-ish but stable for demo); replace with real data later
rng = np.random.default_rng(42)
zones["wind_risk"] = (rng.random(len(zones))*0.4 + 0.3)  # 0.3..0.7

# -----------------------------
# 5) Labels for training (weak supervision)
#    If you have dates, you can label a zone as positive if ≥1 incident in last N years.
#    Here we label any zone with incidents as 1, else 0 (simple).
# -----------------------------
zones["label_had_fire"] = (zones["incident_count"] > 0).astype(int)

# Features
feat_cols = ["hazard_weight", "incident_norm", "dryness_proxy", "wind_risk"]
X = zones[feat_cols].values
y = zones["label_had_fire"].values

# -----------------------------
# 6) Train a quick model (or fall back to heuristic)
# -----------------------------
clf = None
use_model = zones["label_had_fire"].sum() >= 5  # only train if we have at least a few positives
if use_model:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)
    clf = RandomForestClassifier(n_estimators=250, random_state=7, class_weight="balanced_subsample")
    clf.fit(Xtr, ytr)
    # simple metrics
    prob_te = clf.predict_proba(Xte)[:,1]
    try:
        auc = roc_auc_score(yte, prob_te)
        ap  = average_precision_score(yte, prob_te)
        print(f"Model trained. AUC={auc:.3f}  AP={ap:.3f}")
    except Exception:
        pass

# Predict probability of fire risk per zone
if clf is not None:
    zones["risk_prob"] = clf.predict_proba(zones[feat_cols])[:,1]
else:
    # Heuristic if not enough labels: weighted blend
    zones["risk_prob"] = (
        0.5*zones["hazard_weight"] +
        0.3*zones["incident_norm"] +
        0.2*zones["wind_risk"]
    ).clip(0,1)

# Risk class buckets
def bucket(p):
    if p >= 0.75: return "High"
    if p >= 0.45: return "Moderate"
    return "Low"
zones["risk_class"] = zones["risk_prob"].apply(bucket)

# -----------------------------
# 7) Early-action logic
# -----------------------------
def action_for(p):
    if p >= 0.85: return "PRE-POSITION UNITS + CHECK EVAC PLAN"
    if p >= 0.65: return "HEIGHTENED MONITORING + CREW STANDBY"
    if p >= 0.45: return "ROUTINE MONITORING"
    return "NO ACTION"

zones["recommended_action"] = zones["risk_prob"].apply(action_for)

# Optional: priority score for sorting (risk + exposure proxy)
zones["priority_score"] = (0.8*zones["risk_prob"] + 0.2*zones["incident_norm"]).round(3)

# -----------------------------
# 8) Export outputs
# -----------------------------
# (A) Predictions per zone maps
pred_cols = ["zone_id","lat","lon","hazard_weight","incident_count","incident_norm",
             "dryness_proxy","wind_risk","risk_prob","risk_class","recommended_action","priority_score"]
zones[pred_cols].to_csv(OUT_PRED, index=False)

# (B) Alerts: only moderate / high
alerts = zones.loc[zones["risk_prob"]>=0.45, ["zone_id","lat","lon","risk_prob","risk_class","recommended_action","priority_score"]]
alerts = alerts.sort_values(["risk_class","priority_score","risk_prob"], ascending=[True, False, False])
alerts.to_csv(OUT_ALERTS, index=False)

# (C) Full features (no geometry)
keep_all = [c for c in zones.columns if c != "geometry"]
zones[keep_all].to_csv(OUT_ZONES, index=False)

print("Wrote:")
print(f"  - {OUT_PRED}")
print(f"  - {OUT_ALERTS}")
print(f"  - {OUT_ZONES}")

# 9) Focused LA visualization
import json
import folium
from folium.features import GeoJson, GeoJsonPopup, GeoJsonTooltip
from branca.colormap import linear

# Ensure WGS84 for web maps
if zones.crs is None or zones.crs.to_epsg() != 4326:
    zones = zones.to_crs(epsg=4326)

# --- Define a simple LA bounding box (approx; adjust as needed) ---
LA_BBOX = {
    "minx": -119.0,  # west
    "miny":  33.4,   # south
    "maxx": -117.6,  # east
    "maxy":  34.8    # north
}

# Create a single polygon for the LA bounding box using shapely.box
la_box = box(LA_BBOX["minx"], LA_BBOX["miny"], LA_BBOX["maxx"], LA_BBOX["maxy"])  # (minx, miny, maxx, maxy)
la_gdf = gpd.GeoDataFrame(geometry=[la_box], crs="EPSG:4326")

# Clip zones to LA bbox (fast and dependency-light)
zones_la = gpd.overlay(zones, la_gdf, how="intersection")

if zones_la.empty:
    zones_la = zones.copy()

# Color scale for risk_prob
cmap = linear.YlOrRd_09.scale(0.0, 1.0)
cmap.caption = "Wildfire Risk Probability"

# Build popup + tooltip fields
popup_fields = [
    ("Zone", "zone_id"),
    ("Risk Prob", "risk_prob"),
    ("Risk Class", "risk_class"),
    ("Action", "recommended_action"),
    ("Priority", "priority_score"),
    ("Incidents (hist)", "incident_count" if "incident_count" in zones_la.columns else "incident_hist")
]
popup = GeoJsonPopup(
    fields=[f[1] for f in popup_fields if f[1] in zones_la.columns],
    aliases=[f[0] for f in popup_fields if f[1] in zones_la.columns],
    localize=True,
    labels=True,
)

tooltip = GeoJsonTooltip(
    fields=["zone_id","risk_class"],
    aliases=["Zone","Class"],
    sticky=False
)

# Prepare style function based on risk_prob
def style_fn(feat):
    p = feat["properties"].get("risk_prob", 0.0) or 0.0
    return {
        "fillColor": cmap(p),
        "color": "#333333",
        "weight": 0.4,
        "fillOpacity": 0.6,
    }

# Center map roughly on downtown LA
m = folium.Map(location=[34.05, -118.25], zoom_start=9, tiles="cartodbpositron", control_scale=True)

# Add zones layer
gj = GeoJson(
    data=json.loads(zones_la.to_json()),
    style_function=style_fn,
    tooltip=tooltip,
    popup=popup,
    name="LA Zones (risk choropleth)",
    embed=False,
)
gj.add_to(m)
cmap.add_to(m)

# Add "Top Alerts" markers for actionable zones
ALERT_THRESH = 0.45  # matches your "Moderate" floor
alerts_la = zones_la.loc[zones_la["risk_prob"] >= ALERT_THRESH, ["zone_id","lat","lon","risk_prob","risk_class","recommended_action","priority_score"]].copy()
alerts_la = alerts_la.sort_values(["risk_class","priority_score","risk_prob"], ascending=[True, False, False])

alerts_lyr = folium.FeatureGroup(name="Top Alerts (≥ 0.45)")
for _, r in alerts_la.iterrows():
    # format popup text
    html = (
        f"<b>Zone:</b> {r['zone_id']}<br>"
        f"<b>Risk:</b> {r['risk_prob']:.2f} ({r['risk_class']})<br>"
        f"<b>Action:</b> {r['recommended_action']}<br>"
        f"<b>Priority:</b> {r['priority_score']}"
    )
    folium.CircleMarker(
        location=[r["lat"], r["lon"]],
        radius=5,
        weight=1,
        fill=True,
        fill_opacity=0.9,
        popup=folium.Popup(html, max_width=300),
    ).add_to(alerts_lyr)
alerts_lyr.add_to(m)

# Layer control
folium.LayerControl(collapsed=False).add_to(m)

# Save map + LA-only GeoJSON
MAP_OUT = "data_exports/la_risk_map.html"
GEO_OUT = "data_exports/la_risk_zones.geojson"
m.save(MAP_OUT)
zones_la[["zone_id","risk_prob","risk_class","recommended_action","priority_score","geometry"]].to_file(GEO_OUT, driver="GeoJSON")

print(f"Map written to {MAP_OUT}")
print(f"LA-only GeoJSON written to {GEO_OUT}")