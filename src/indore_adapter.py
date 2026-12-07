"""
SurgeShift — Indore 85-Ward Zero-Shot Urban Cluster, Holiday & Event Adapter
Transforms Indore's 85 municipal ward polygons into city-agnostic spatial priors,
models real Indore POI clusters (IT parks, malls, Chhappan Dukan, Sarafa Bazaar,
transit hubs), Madhya Pradesh holidays, and radial Gaussian venue event spikes,
and fetches live Indore/NYC weather from Open-Meteo.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import holidays
import numpy as np
import pandas as pd
import requests
from shapely.geometry import box

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROC_DIR = ROOT_DIR / "data" / "processed"

INDORE_LAT = 22.7196
INDORE_LON = 75.8577

INDORE_TRANSIT_CODES = {15, 34, 35, 56, 61, 63, 69, 74, 78}
INDORE_COMMERCIAL_CODES = {
    33, 34, 36, 44, 45, 46, 47, 48, 54, 55, 56, 57, 58, 60, 61, 62, 63, 64, 68, 69
}

# Clean English spellings for Indore's 85 municipal wards
INDORE_WARD_NAME_MAP: Dict[int, str] = {
    1: "Sirpur",
    2: "Chandan Nagar",
    3: "Kalani Nagar",
    4: "Sukhdev Nagar",
    5: "Raj Nagar",
    6: "Malharganj",
    7: "Janata Colony",
    8: "Juni Risala",
    9: "Vrindavan",
    10: "Banganga",
    11: "Bhagirathpura",
    12: "Govind Colony",
    13: "Sangam Nagar",
    14: "Ashok Nagar",
    15: "Bijasan (Airport)",
    16: "Nandbagh",
    17: "Kushwah Nagar",
    18: "Sant Kabir",
    19: "Vishwakarma",
    20: "Gauri Nagar",
    21: "Shyam Nagar",
    22: "Pt. Deendayal Upadhyay Nagar",
    23: "Sw. Rajesh Joshi",
    24: "Sant Baliji Maharaj",
    25: "Nanda Nagar",
    26: "Jeen Mata",
    27: "Pashupati Nath",
    28: "Maa Tulja Bhavani",
    29: "Dr. Syama Prasad Mukherjee Nagar",
    30: "Sant Ravidas",
    31: "Maharaja Chhatrasal",
    32: "Atal Bihari Vajpayee",
    33: "Sukhliya",
    34: "Shaheed Bhagat Singh (Vijay Nagar)",
    35: "Lasudia Mori",
    36: "Nipania",
    37: "Sami Kripa",
    38: "Haji Colony",
    39: "Naharshah Haveli",
    40: "Khajrana",
    41: "Kailashpuri",
    42: "Swami Vivekanand",
    43: "Shrinagar",
    44: "H.I.G.",
    45: "Dr. Bhimrao Ambedkar (LIG)",
    46: "Somnath",
    47: "Sardar Vallabhbhai",
    48: "Geeta Bhavan",
    49: "Tilak Nagar",
    50: "Brajeshwari",
    51: "Maa Bhagwati Nagar",
    52: "Musakhedi",
    53: "Dr. Maulana Azad Nagar",
    54: "Residency",
    55: "South Tukoganj",
    56: "Snehalata Ganj",
    57: "Devi Ahilyabai (Rajwada)",
    58: "Emli Bazaar",
    59: "Harsiddhi",
    60: "Ranipura",
    61: "Tatya Sarwate (Railway Stn)",
    62: "Raoji Bazaar",
    63: "Navalakha",
    64: "Chitawad (Bhanwarkua)",
    65: "Sant Kanwar Ram",
    66: "Shaheed Hemu Colony",
    67: "Maharaja Holkar",
    68: "Bombay Bazaar",
    69: "Jawahar Marg (Gangwal)",
    70: "Lok Nayak Nagar",
    71: "Dravid Nagar",
    72: "Lokmanya Nagar",
    73: "Lakshman Singh Chauhan",
    74: "Vishnupuri (Bhanwarkua)",
    75: "Palda",
    76: "Mundla Nayta",
    77: "Bilawali",
    78: "Choithram",
    79: "Sukhniwas",
    80: "Dr. Rajendra Prasad",
    81: "Annapurna",
    82: "Sudama Nagar",
    83: "Gumasta Nagar",
    84: "Dwarkapuri",
    85: "Prajapat Nagar",
}

# Real Indore Urban POI Clusters (exact lat, lon coordinates)
INDORE_IT_OFFICE_POIS: List[Tuple[str, float, float]] = [
    ("Crystal IT Park / Bhanwarkua", 22.6819, 75.8798),
    ("NRK Business Park / BCC Vijay Nagar", 22.7533, 75.8937),
    ("Super Corridor IT Campus", 22.7905, 75.8390),
]

INDORE_MALL_POIS: List[Tuple[str, float, float]] = [
    ("Phoenix Citadel Mall (MR 10)", 22.7667, 75.9254),
    ("Treasure Island Mall (MG Road)", 22.7214, 75.8781),
    ("C21 & Malhar Mega Mall (AB Road)", 22.7441, 75.8934),
    ("Mangal City Mall (Vijay Nagar)", 22.7485, 75.8955),
]

INDORE_CHHAPPAN_POI = ("Chhappan Dukan (New Palasia)", 22.7244, 75.8842)
INDORE_SARAFA_POI = ("Sarafa Bazaar Night Market (Rajwada)", 22.7176, 75.8548)

INDORE_TRANSIT_POIS: List[Tuple[str, float, float]] = [
    ("Indore Junction & Sarwate Bus Stand", 22.7179, 75.8683),
    ("Devi Ahilyabai Holkar Airport", 22.7218, 75.8011),
]

# Scheduled Dec 2026 Vijay Hazare Trophy match dates at Holkar Cricket Stadium
HOLKAR_MATCH_DATES = {
    "2026-12-14",
    "2026-12-19",
    "2026-12-21",
    "2026-12-24",
}

EVENT_VENUES: Dict[str, Dict[str, Any]] = {
    "holkar_stadium": {
        "label": "Holkar Stadium Match",
        "lat": 22.7243,
        "lon": 75.8797,
        "peak_lift": 0.55,
    },
    "vijay_nagar_expo": {
        "label": "Vijay Nagar Expo / Concert (BCC)",
        "lat": 22.7533,
        "lon": 75.8937,
        "peak_lift": 0.48,
    },
    "sarafa_festival": {
        "label": "Sarafa & Rajwada Festival Night",
        "lat": 22.7186,
        "lon": 75.8557,
        "peak_lift": 0.52,
    },
}

_WEATHER_CACHE: Dict[str, Dict[str, Any]] = {}
_WEATHER_TTL_SEC = 600.0

WMO_WEATHER_CODES: Dict[int, str] = {
    0: "Clear Sky",
    1: "Mainly Clear",
    2: "Partly Cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing Rime Fog",
    51: "Light Drizzle",
    53: "Moderate Drizzle",
    55: "Dense Drizzle",
    61: "Light Rain",
    63: "Moderate Rain",
    65: "Heavy Rain",
    71: "Light Snow",
    73: "Moderate Snow",
    75: "Heavy Snow",
    80: "Rain Showers",
    81: "Moderate Showers",
    82: "Violent Showers",
    95: "Thunderstorm",
    96: "Thunderstorm w/ Hail",
    99: "Severe Thunderstorm",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _generate_fallback_indore_gdf() -> gpd.GeoDataFrame:
    """Generate a fallback 85-ward grid centered on Indore if GeoJSON is unavailable."""
    rows = []
    lat0, lon0 = 22.665, 75.805
    dlat, dlon = 0.012, 0.014
    ward_id = 1
    for r in range(9):
        for c in range(10):
            if ward_id > 85:
                break
            minx = lon0 + c * dlon
            miny = lat0 + r * dlat
            geom = box(minx, miny, minx + dlon, miny + dlat)
            rows.append(
                {
                    "zone_id": ward_id,
                    "zone_name": INDORE_WARD_NAME_MAP.get(ward_id, f"Indore Ward {ward_id}"),
                    "borough": "Indore MC",
                    "geometry": geom,
                }
            )
            ward_id += 1
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def load_indore_geojson() -> gpd.GeoDataFrame:
    """Load Indore 85-ward GeoJSON from data/raw/imc_wards_85.geojson (or root fallback)."""
    candidates = [
        RAW_DIR / "imc_wards_85.geojson",
        ROOT_DIR / "wards_indore.geojson",
    ]
    for path in candidates:
        if path.exists():
            gdf = gpd.read_file(path)
            if gdf.crs is None:
                gdf = gdf.set_crs(epsg=4326)
            else:
                gdf = gdf.to_crs(epsg=4326)

            if "sourcewardcode" in gdf.columns:
                gdf["zone_id"] = pd.to_numeric(
                    gdf["sourcewardcode"], errors="coerce"
                ).fillna(0).astype(int)
            elif "ward_no" in gdf.columns:
                gdf["zone_id"] = pd.to_numeric(
                    gdf["ward_no"], errors="coerce"
                ).fillna(0).astype(int)
            else:
                gdf["zone_id"] = np.arange(1, len(gdf) + 1, dtype=int)

            if "ward_lgd_name" in gdf.columns:
                raw_names = gdf["ward_lgd_name"].fillna("Unknown Ward").astype(str)
            elif "ward_name" in gdf.columns:
                raw_names = gdf["ward_name"].fillna("Unknown Ward").astype(str)
            else:
                raw_names = pd.Series([f"Ward {i}" for i in gdf["zone_id"]])

            gdf["zone_name"] = [
                INDORE_WARD_NAME_MAP.get(int(wid), raw_name)
                for wid, raw_name in zip(gdf["zone_id"], raw_names)
            ]
            gdf["borough"] = "Indore Municipal Corp"
            return gdf[["zone_id", "zone_name", "borough", "geometry"]].copy()

    return _generate_fallback_indore_gdf()


def _compute_poi_affinities(lat: float, lon: float) -> Dict[str, Any]:
    """Compute radial affinity [0..1] to each Indore urban POI cluster and tag labels."""
    it_aff = max(math.exp(-_haversine_km(lat, lon, plat, plon) / 1.8) for _, plat, plon in INDORE_IT_OFFICE_POIS)
    mall_aff = max(math.exp(-_haversine_km(lat, lon, plat, plon) / 1.5) for _, plat, plon in INDORE_MALL_POIS)
    chhappan_aff = math.exp(-_haversine_km(lat, lon, INDORE_CHHAPPAN_POI[1], INDORE_CHHAPPAN_POI[2]) / 1.3)
    sarafa_aff = math.exp(-_haversine_km(lat, lon, INDORE_SARAFA_POI[1], INDORE_SARAFA_POI[2]) / 1.2)
    transit_aff = max(math.exp(-_haversine_km(lat, lon, plat, plon) / 1.6) for _, plat, plon in INDORE_TRANSIT_POIS)

    tags: List[str] = []
    if it_aff >= 0.38:
        tags.append("IT/Office Corridor")
    if mall_aff >= 0.42:
        tags.append("Shopping Mall Hub")
    if chhappan_aff >= 0.45:
        tags.append("Chhappan Dukan")
    if sarafa_aff >= 0.45:
        tags.append("Sarafa Night Market")
    if transit_aff >= 0.45:
        tags.append("Major Transit Anchor")

    return {
        "it_aff": round(it_aff, 4),
        "mall_aff": round(mall_aff, 4),
        "chhappan_aff": round(chhappan_aff, 4),
        "sarafa_aff": round(sarafa_aff, 4),
        "transit_aff": round(transit_aff, 4),
        "poi_tags": ",".join(tags),
    }


def build_indore_priors(
    save_artifacts: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, List[int]], Dict[str, Any]]:
    """
    Compute city-agnostic spatial priors, POI affinities, & adjacency for Indore's 85 wards in EPSG:3857.
    Returns (priors_df, neighbors_dict, wgs84_geojson_dict).
    """
    gdf = load_indore_geojson()
    gdf_3857 = gdf.to_crs(epsg=3857)
    gdf_3857["geometry"] = gdf_3857.geometry.buffer(0)
    dissolved = gdf_3857.dissolve(by="zone_id", as_index=False)
    dissolved = dissolved.sort_values("zone_id").reset_index(drop=True)

    # Area z-score
    areas_km2 = dissolved.geometry.area / 1e6
    area_std = areas_km2.std(ddof=0) or 1.0
    dissolved["area_zscore"] = ((areas_km2 - areas_km2.mean()) / area_std).astype(
        "float32"
    )

    # CBD centrality: negative z-score of distance to city centroid
    centroids = dissolved.geometry.centroid
    city_centroid = (
        centroids.union_all().centroid
        if hasattr(centroids, "union_all")
        else centroids.unary_union.centroid
    )
    dists = centroids.distance(city_centroid)
    dist_std = dists.std(ddof=0) or 1.0
    dissolved["cbd_centrality_zscore"] = (-(dists - dists.mean()) / dist_std).astype(
        "float32"
    )

    # Transit hub & commercial core flags
    name_lower = dissolved["zone_name"].fillna("").str.lower()
    is_transit = dissolved["zone_id"].isin(INDORE_TRANSIT_CODES) | name_lower.str.contains(
        "airport|sarwate|navalakha|choithram|railway|station|gangwal|vijay nagar|bhanwarkua",
        regex=True,
    )
    is_comm = (
        dissolved["zone_id"].isin(INDORE_COMMERCIAL_CODES)
        | (dissolved["cbd_centrality_zscore"] >= 0.85)
        | name_lower.str.contains(
            "bazaar|marg|tukoganj|palasia|rajwada|ranipura|vijay nagar|geeta bhavan",
            regex=True,
        )
    )
    dissolved["is_transit_hub"] = is_transit.astype("int8")
    dissolved["is_commercial_core"] = is_comm.astype("int8")

    # Polygon-touching adjacency in EPSG:3857
    sindex = dissolved.sindex
    geoms = dissolved.geometry.tolist()
    ward_ids = dissolved["zone_id"].astype(int).tolist()
    neighbors: Dict[str, List[int]] = {}

    for idx, (wid, geom) in enumerate(zip(ward_ids, geoms)):
        cand_idxs = list(sindex.intersection(geom.bounds))
        nbrs = []
        for c_idx in cand_idxs:
            if c_idx == idx:
                continue
            if geom.touches(geoms[c_idx]) or geom.intersects(geoms[c_idx]):
                nbrs.append(ward_ids[c_idx])
        if not nbrs:
            buffered = geom.buffer(500.0)
            for c_idx, other_geom in enumerate(geoms):
                if c_idx != idx and buffered.intersects(other_geom):
                    nbrs.append(ward_ids[c_idx])
        neighbors[str(wid)] = sorted(set(nbrs))

    # WGS84 centroids projected cleanly from EPSG:3857 for exact POI & event distance calculation
    centroids_4326 = gpd.GeoSeries(centroids, crs=dissolved.crs).to_crs(epsg=4326)
    gdf_4326 = dissolved[["zone_id", "zone_name", "borough", "geometry"]].to_crs(
        epsg=4326
    )
    centroid_lats = centroids_4326.y.to_numpy(dtype=np.float64)
    centroid_lons = centroids_4326.x.to_numpy(dtype=np.float64)

    poi_rows = [
        _compute_poi_affinities(float(lat), float(lon))
        for lat, lon in zip(centroid_lats, centroid_lons)
    ]
    poi_df = pd.DataFrame(poi_rows)

    priors_df = pd.DataFrame(
        {
            "zone_id": dissolved["zone_id"].astype("int32"),
            "zone_name": dissolved["zone_name"].astype(str),
            "borough": dissolved["borough"].astype(str),
            "area_zscore": dissolved["area_zscore"],
            "cbd_centrality_zscore": dissolved["cbd_centrality_zscore"],
            "is_transit_hub": dissolved["is_transit_hub"],
            "is_commercial_core": dissolved["is_commercial_core"],
            "centroid_lat": centroid_lats.astype("float32"),
            "centroid_lon": centroid_lons.astype("float32"),
            "it_aff": poi_df["it_aff"].astype("float32"),
            "mall_aff": poi_df["mall_aff"].astype("float32"),
            "chhappan_aff": poi_df["chhappan_aff"].astype("float32"),
            "sarafa_aff": poi_df["sarafa_aff"].astype("float32"),
            "transit_aff": poi_df["transit_aff"].astype("float32"),
            "poi_tags": poi_df["poi_tags"].astype(str),
        }
    )

    gdf_4326["geometry"] = gdf_4326.geometry.simplify(0.0003, preserve_topology=True)
    geojson_dict = json.loads(gdf_4326.to_json())

    if save_artifacts:
        PROC_DIR.mkdir(parents=True, exist_ok=True)
        priors_df.to_parquet(PROC_DIR / "indore_spatial_priors.parquet", index=False)
        with open(PROC_DIR / "indore_neighbors.json", "w", encoding="utf-8") as f:
            json.dump(neighbors, f, indent=2)
        with open(PROC_DIR / "indore_wards.geojson", "w", encoding="utf-8") as f:
            json.dump(geojson_dict, f)

    return priors_df, neighbors, geojson_dict


def get_indore_event_modifiers(
    target_date: Optional[str | dt.date],
    hour: int,
    active_event_venue: Optional[str],
    wards_gdf: pd.DataFrame,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute MP public holiday adjustments and localized radial Gaussian event spikes
    (exp(-dist_km / 2.0)) for Holkar Stadium, Brilliant Convention Centre, or Sarafa Night.
    """
    if target_date is None:
        d_obj = dt.date.today()
    elif isinstance(target_date, dt.date):
        d_obj = target_date
    else:
        try:
            d_obj = dt.date.fromisoformat(str(target_date)[:10])
        except ValueError:
            d_obj = dt.date.today()

    date_str = d_obj.isoformat()
    mp_holidays = holidays.country_holidays("IN", subdiv="MP", years=d_obj.year)
    holiday_name = mp_holidays.get(d_obj)
    is_holiday = holiday_name is not None

    # Resolve active event venue ('auto' checks scheduled Holkar match dates)
    venue_key = (active_event_venue or "auto").strip().lower()
    auto_triggered = False
    if venue_key in ("auto", ""):
        if date_str in HOLKAR_MATCH_DATES:
            venue_key = "holkar_stadium"
            auto_triggered = True
        else:
            venue_key = "none"

    n = len(wards_gdf)
    event_lift = np.zeros(n, dtype=np.float32)
    venue_meta = EVENT_VENUES.get(venue_key)

    if venue_meta is not None:
        # Extract ward centroids (either centroid_lat/lon columns or GeoDataFrame geometry)
        if "centroid_lat" in wards_gdf.columns and "centroid_lon" in wards_gdf.columns:
            lats = wards_gdf["centroid_lat"].to_numpy(dtype=np.float64)
            lons = wards_gdf["centroid_lon"].to_numpy(dtype=np.float64)
        else:
            g4326 = wards_gdf.to_crs(epsg=4326) if getattr(wards_gdf, "crs", None) else wards_gdf
            c = g4326.geometry.centroid
            lats = c.y.to_numpy(dtype=np.float64)
            lons = c.x.to_numpy(dtype=np.float64)

        v_lat, v_lon = venue_meta["lat"], venue_meta["lon"]
        peak_lift = float(venue_meta["peak_lift"])

        # Time-of-day modulation for venue events
        if venue_key == "sarafa_festival":
            time_gate = 1.0 if (hour >= 19 or hour <= 1) else 0.35
        elif venue_key == "holkar_stadium":
            time_gate = 1.0 if (13 <= hour <= 23) else 0.45
        else:
            time_gate = 1.0 if (10 <= hour <= 22) else 0.40

        for idx, (wlat, wlon) in enumerate(zip(lats, lons)):
            dkm = _haversine_km(float(wlat), float(wlon), v_lat, v_lon)
            if dkm <= 6.5:
                event_lift[idx] = peak_lift * time_gate * math.exp(-dkm / 2.0)

    meta = {
        "target_date": date_str,
        "is_holiday": is_holiday,
        "holiday_name": holiday_name,
        "resolved_venue": venue_key,
        "venue_label": venue_meta["label"] if venue_meta else "None",
        "auto_triggered": auto_triggered,
    }
    return event_lift, meta


def fetch_city_live_weather(
    lat: float,
    lon: float,
    timezone: str,
    cache_key: str,
) -> Dict[str, Any]:
    """Fetch live city weather from Open-Meteo Forecast API with 10-min cache."""
    now = time.time()
    cached = _WEATHER_CACHE.get(cache_key)
    if cached is not None and (now - cached["ts"]) < _WEATHER_TTL_SEC:
        return dict(cached["data"])

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,precipitation,wind_speed_10m,weather_code",
        "hourly": "temperature_2m",
        "past_days": 30,
        "forecast_days": 1,
        "timezone": timezone,
    }
    try:
        resp = requests.get(url, params=params, timeout=8)
        resp.raise_for_status()
        payload = resp.json()
        cur = payload.get("current", {})
        temps = [t for t in payload.get("hourly", {}).get("temperature_2m", []) if t is not None]
        cur_temp = float(cur.get("temperature_2m", 25.0))
        mean_30d = float(np.mean(temps)) if temps else cur_temp
        precip = float(cur.get("precipitation", 0.0) or 0.0)
        wind = float(cur.get("wind_speed_10m", 8.0) or 8.0)
        wmo_code = int(cur.get("weather_code", 0) or 0)
        condition = WMO_WEATHER_CODES.get(wmo_code, "Clear" if precip <= 0.1 else "Rain")
        updated_at = str(cur.get("time") or dt.datetime.now().isoformat(timespec="minutes"))
        data = {
            "temp_c": round(cur_temp, 1),
            "temp_anomaly": round(cur_temp - mean_30d, 3),
            "precip_mm": round(precip, 2),
            "wind_kmh": round(wind, 1),
            "weather_code": wmo_code,
            "weather_condition": condition,
            "is_raining": 1 if precip > 0.1 else 0,
            "updated_at": updated_at,
            "fetched_at": dt.datetime.now().isoformat(timespec="seconds"),
            "source": "open-meteo-live",
        }
        _WEATHER_CACHE[cache_key] = {"ts": now, "data": data}
        return dict(data)
    except Exception:
        return {
            "temp_c": 24.5,
            "temp_anomaly": 0.5,
            "precip_mm": 0.0,
            "wind_kmh": 9.0,
            "weather_code": 0,
            "weather_condition": "Clear Sky (Offline Fallback)",
            "is_raining": 0,
            "updated_at": dt.datetime.now().isoformat(timespec="minutes"),
            "fetched_at": dt.datetime.now().isoformat(timespec="seconds"),
            "source": "fallback-offline",
        }


def fetch_indore_live_weather() -> Dict[str, Any]:
    """Fetch live Indore weather (22.7196, 75.8577) from Open-Meteo."""
    return fetch_city_live_weather(INDORE_LAT, INDORE_LON, "Asia/Kolkata", "indore")


def fetch_nyc_live_weather() -> Dict[str, Any]:
    """Fetch live NYC weather (40.7128, -74.0060) from Open-Meteo."""
    return fetch_city_live_weather(40.7128, -74.0060, "America/New_York", "nyc")


def _diurnal_surge_intensity(hour: int, dow: int) -> float:
    """Base city-wide diurnal curve capturing morning/evening rush + late-night drop."""
    morning_peak = math.exp(-0.5 * ((hour - 9.0) / 1.4) ** 2)
    evening_peak = math.exp(-0.5 * ((hour - 18.5) / 1.6) ** 2)
    weekend_night = 0.22 * math.exp(-0.5 * ((hour - 21.0) / 1.5) ** 2) if dow >= 4 else 0.0
    base_curve = 0.05 + 0.26 * morning_peak + 0.38 * evening_peak + weekend_night
    return float(np.clip(base_curve, 0.02, 0.65))


def _poi_temporal_lift(
    priors_df: pd.DataFrame,
    hour: int,
    dow: int,
    rain_mm: float,
    is_holiday: bool,
) -> np.ndarray:
    """Compute per-ward POI cluster lift (IT parks, malls, Chhappan, Sarafa, transit) at given time."""
    n = len(priors_df)
    is_weekend = dow >= 5
    is_raining = rain_mm > 0.1
    rain_scale = min(1.0, rain_mm / 15.0) if is_raining else 0.0

    it_aff = priors_df["it_aff"].to_numpy(dtype=np.float32) if "it_aff" in priors_df else np.zeros(n, dtype=np.float32)
    mall_aff = priors_df["mall_aff"].to_numpy(dtype=np.float32) if "mall_aff" in priors_df else np.zeros(n, dtype=np.float32)
    chhappan_aff = priors_df["chhappan_aff"].to_numpy(dtype=np.float32) if "chhappan_aff" in priors_df else np.zeros(n, dtype=np.float32)
    sarafa_aff = priors_df["sarafa_aff"].to_numpy(dtype=np.float32) if "sarafa_aff" in priors_df else np.zeros(n, dtype=np.float32)
    transit_aff = priors_df["transit_aff"].to_numpy(dtype=np.float32) if "transit_aff" in priors_df else np.zeros(n, dtype=np.float32)

    # 1. Corporate & IT Office Hubs: weekdays 08:30-10:30 & 17:30-20:30; suppressed on holidays/weekends
    is_office_morning = hour in (8, 9, 10)
    is_office_evening = hour in (17, 18, 19, 20)
    if (is_office_morning or is_office_evening) and not is_holiday and not is_weekend:
        it_gate = 0.34 if is_office_evening else 0.30
        it_lift = it_aff * (it_gate + 0.25 * rain_scale)
    elif is_holiday or is_weekend:
        # Suppressed commute on holidays/weekends
        it_lift = -0.06 * it_aff if is_office_morning else np.zeros(n, dtype=np.float32)
    else:
        it_lift = np.zeros(n, dtype=np.float32)

    # 2. Shopping Malls: 13:00-22:30; +0.30x on weekends, MP holidays, and rainy evenings
    if 13 <= hour <= 22:
        mall_base = 0.18
        mall_extra = 0.30 if (is_weekend or is_holiday or (is_raining and hour >= 16)) else 0.08 * rain_scale
        mall_lift = mall_aff * (mall_base + mall_extra)
    else:
        mall_lift = np.zeros(n, dtype=np.float32)

    # 3. Chhappan Dukan: 18:00-22:30 (+0.30x, boosted on holidays/weekends)
    if 18 <= hour <= 22:
        ch_boost = 0.36 if (is_weekend or is_holiday) else 0.30
        chhappan_lift = chhappan_aff * ch_boost
    else:
        chhappan_lift = np.zeros(n, dtype=np.float32)

    # 4. Sarafa Bazaar Night Food Market: 20:30-02:00 (+0.40x even when city demand drops at night!)
    if hour >= 20 or hour <= 2:
        sf_boost = 0.48 if (is_weekend or is_holiday) else 0.40
        sarafa_lift = sarafa_aff * sf_boost
    else:
        sarafa_lift = np.zeros(n, dtype=np.float32)

    # 5. Transit Hubs: sustained baseline + rain/rush lift
    tr_rush = 0.16 if hour in (7, 8, 9, 17, 18, 19, 20) else 0.06
    transit_lift = transit_aff * (0.08 + tr_rush + 0.18 * rain_scale)

    return (it_lift + mall_lift + chhappan_lift + sarafa_lift + transit_lift).astype(np.float32)


def build_indore_feature_frame(
    priors_df: pd.DataFrame,
    neighbors: Dict[str, List[int]],
    hour: int,
    dow: int,
    rain_mm: float,
    temp_anomaly: float,
    wind_kmh: float = 10.0,
    event_boost: float = 1.0,
    target_date: Optional[str | dt.date] = None,
    active_event_venue: Optional[str] = "auto",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Synthesize domain-invariant zero-shot features for Indore's 85 wards combining:
    - Urban POI temporal clusters (IT parks, malls, Chhappan, Sarafa, transit)
    - MP public holiday modifiers & localized Gaussian venue event spikes
    - Spatial spillover via neighbor_norm_lag_1h across borders
    Returns (features_df, event_holiday_meta).
    """
    n = len(priors_df)
    is_weekend = 1 if dow >= 5 else 0
    is_rush = 1 if hour in (7, 8, 9, 17, 18, 19) else 0
    is_raining = 1 if rain_mm > 0.1 else 0

    event_lift_1h, event_meta = get_indore_event_modifiers(
        target_date=target_date,
        hour=hour,
        active_event_venue=active_event_venue,
        wards_gdf=priors_df,
    )
    is_holiday = bool(event_meta["is_holiday"])

    cbd = priors_df["cbd_centrality_zscore"].to_numpy(dtype=np.float32)
    transit = priors_df["is_transit_hub"].to_numpy(dtype=np.float32)
    comm = priors_df["is_commercial_core"].to_numpy(dtype=np.float32)

    cbd_pos = np.clip(cbd, 0.0, 2.2) / 2.2
    spatial_intensity = np.clip(
        0.04 + 0.36 * cbd_pos + 0.25 * transit + 0.25 * comm,
        0.04,
        0.95,
    )

    rain_amp = 0.42 * ((min(rain_mm, 35.0) / 35.0) ** 0.72) if rain_mm > 0.05 else 0.0
    event_excess = event_boost - 1.0

    def _compute_hour_lag(h_val: int, decay: float) -> np.ndarray:
        diurnal_val = _diurnal_surge_intensity(h_val, dow)
        poi_lift = _poi_temporal_lift(priors_df, h_val, dow, rain_mm * decay, is_holiday)
        core_lift = spatial_intensity * (diurnal_val + decay * rain_amp + decay * event_excess * 0.85)
        ambient_lift = 0.06 * rain_amp * decay + 0.16 * event_excess * decay
        ev_step = event_lift_1h * decay
        raw = 0.94 + core_lift + poi_lift + ambient_lift + ev_step
        return np.clip(raw, 0.65, 3.4).astype(np.float32)

    lag_1h = _compute_hour_lag(hour, 1.00)
    lag_2h = _compute_hour_lag((hour - 1) % 24, 0.82)
    lag_3h = _compute_hour_lag((hour - 2) % 24, 0.65)
    lag_24h = np.clip(
        0.95 + spatial_intensity * _diurnal_surge_intensity(hour, dow) * 0.60 + _poi_temporal_lift(priors_df, hour, dow, 0.0, is_holiday) * 0.65,
        0.75,
        2.2,
    ).astype(np.float32)
    lag_168h = lag_24h.copy()

    roll_mean_3h = ((lag_1h + lag_2h + lag_3h) / 3.0).astype(np.float32)
    roll_std_6h = np.clip(
        np.abs(lag_1h - lag_3h) * 0.45 + 0.06 + 0.07 * spatial_intensity * (is_rush + is_raining),
        0.04,
        0.85,
    ).astype(np.float32)

    # Spatial neighbor lag across Indore's polygon-touching ward graph
    id_to_idx = {int(zid): idx for idx, zid in enumerate(priors_df["zone_id"].tolist())}
    nbr_lag_1h = np.zeros(n, dtype=np.float32)
    for idx, zid in enumerate(priors_df["zone_id"].tolist()):
        nbr_ids = [nid for nid in neighbors.get(str(int(zid)), []) if nid in id_to_idx]
        if nbr_ids:
            nbr_lag_1h[idx] = float(np.mean([lag_1h[id_to_idx[nid]] for nid in nbr_ids]))
        else:
            nbr_lag_1h[idx] = lag_1h[idx]

    df = pd.DataFrame(
        {
            "norm_lag_1h": lag_1h,
            "norm_lag_2h": lag_2h,
            "norm_lag_3h": lag_3h,
            "norm_lag_24h": lag_24h,
            "norm_lag_168h": lag_168h,
            "norm_roll_mean_3h": roll_mean_3h,
            "norm_roll_std_6h": roll_std_6h,
            "neighbor_norm_lag_1h": nbr_lag_1h,
            "hour_sin": np.full(n, np.sin(2.0 * np.pi * hour / 24.0), dtype=np.float32),
            "hour_cos": np.full(n, np.cos(2.0 * np.pi * hour / 24.0), dtype=np.float32),
            "dow_sin": np.full(n, np.sin(2.0 * np.pi * dow / 7.0), dtype=np.float32),
            "dow_cos": np.full(n, np.cos(2.0 * np.pi * dow / 7.0), dtype=np.float32),
            "is_weekend": np.full(n, is_weekend, dtype=np.int8),
            "is_rush_hour": np.full(n, is_rush, dtype=np.int8),
            "area_zscore": priors_df["area_zscore"].to_numpy(dtype=np.float32),
            "cbd_centrality_zscore": cbd,
            "is_transit_hub": priors_df["is_transit_hub"].to_numpy(dtype=np.int8),
            "is_commercial_core": priors_df["is_commercial_core"].to_numpy(dtype=np.int8),
            "temp_anomaly": np.full(n, temp_anomaly, dtype=np.float32),
            "precip_mm": np.full(n, rain_mm, dtype=np.float32),
            "wind_kmh": np.full(n, wind_kmh, dtype=np.float32),
            "is_raining": np.full(n, is_raining, dtype=np.int8),
        }
    )
    return df, event_meta


if __name__ == "__main__":
    priors, nbrs, gj = build_indore_priors(save_artifacts=True)
    df_test, meta = build_indore_feature_frame(
        priors, nbrs, hour=22, dow=4, rain_mm=0.0, temp_anomaly=0.0, target_date="2026-12-19", active_event_venue="auto"
    )
    print(f"Indore wards: {len(priors)}, event_meta: {meta}")
    top_it = priors[priors["poi_tags"].str.contains("IT/Office", na=False)]["zone_name"].tolist()
    top_sf = priors[priors["poi_tags"].str.contains("Sarafa", na=False)]["zone_name"].tolist()
    print("IT Corridor wards:", top_it)
    print("Sarafa Night Market wards:", top_sf)
