"""
SurgeShift — NYC Spatiotemporal Dataset Builder
Streams NYC FHVHV trip data (Apr–Sep 2026), builds city-agnostic spatial priors,
fetches Open-Meteo hourly weather, normalizes against training-only zone baselines,
and engineers domain-invariant features for zero-shot cross-city transfer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROC_DIR = ROOT_DIR / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_MONTHS = ["2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09"]
START_HOUR = pd.Timestamp("2026-04-01 00:00:00")
END_HOUR = pd.Timestamp("2026-09-30 23:00:00")
TRAIN_CUTOFF = pd.Timestamp("2026-08-01 00:00:00")

NYC_LAT = 40.7128
NYC_LON = -74.0060

TRANSIT_KEYWORDS = (
    "airport",
    "penn station",
    "world trade center",
    "queens plaza",
    "times sq",
    "jamaica",
    "saint george",
    "union sq",
)


def stream_hourly_demand(batch_size: int = 500_000) -> pd.DataFrame:
    """Stream all 6 monthly FHVHV parquet files in 500k-row batches and aggregate hourly pickups."""
    monthly_aggs: List[pd.DataFrame] = []
    total_raw_rows = 0

    for ym in PARQUET_MONTHS:
        fpath = RAW_DIR / f"fhvhv_tripdata_{ym}.parquet"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing raw trip file: {fpath}")

        pf = pq.ParquetFile(fpath)
        file_rows = pf.metadata.num_rows
        total_raw_rows += file_rows
        print(f"  Streaming {fpath.name} ({file_rows:,} rows)...", flush=True)

        batch_counts = []
        for batch in pf.iter_batches(
            batch_size=batch_size, columns=["pickup_datetime", "PULocationID"]
        ):
            df = batch.to_pandas()
            df = df.dropna(subset=["pickup_datetime", "PULocationID"])
            loc = df["PULocationID"].astype("int32")
            mask = (loc >= 1) & (loc <= 263)
            if not mask.any():
                continue

            ts = pd.to_datetime(df.loc[mask, "pickup_datetime"])
            if ts.dt.tz is not None:
                ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
            hours = ts.dt.floor("h")
            sub = pd.DataFrame(
                {"zone_id": loc.loc[mask].to_numpy(), "timestamp": hours.to_numpy()}
            )
            sub = sub[
                (sub["timestamp"] >= START_HOUR) & (sub["timestamp"] <= END_HOUR)
            ]
            if not sub.empty:
                grp = sub.groupby(["zone_id", "timestamp"], sort=False).size()
                batch_counts.append(grp)

        if batch_counts:
            file_agg = pd.concat(batch_counts).groupby(level=[0, 1]).sum()
            monthly_aggs.append(file_agg)

    full_agg = pd.concat(monthly_aggs).groupby(level=[0, 1]).sum().reset_index()
    full_agg.columns = ["zone_id", "timestamp", "demand"]
    full_agg["zone_id"] = full_agg["zone_id"].astype("int32")
    full_agg["demand"] = full_agg["demand"].astype("float32")
    print(
        f"  Streamed {total_raw_rows:,} raw trips -> {len(full_agg):,} zone-hour records."
    )
    return full_agg


def _load_taxi_zones_gdf() -> gpd.GeoDataFrame:
    """Load NYC taxi zone geometries from taxi_zones.parquet or taxi_zones.zip."""
    pq_path = RAW_DIR / "taxi_zones.parquet"
    zip_path = RAW_DIR / "taxi_zones.zip"
    if pq_path.exists():
        return gpd.read_parquet(pq_path)
    if zip_path.exists():
        try:
            return gpd.read_file(f"zip://{zip_path}!taxi_zones/taxi_zones.shp")
        except Exception:
            return gpd.read_file(str(zip_path))
    raise FileNotFoundError("Neither taxi_zones.parquet nor taxi_zones.zip found in data/raw/")


def build_spatial_priors() -> tuple[pd.DataFrame, Dict[str, List[int]], gpd.GeoDataFrame]:
    """Compute city-agnostic spatial priors and polygon-touching adjacency in EPSG:3857."""
    lookup = pd.read_csv(RAW_DIR / "taxi_zone_lookup.csv")
    lookup = lookup[(lookup["LocationID"] >= 1) & (lookup["LocationID"] <= 263)].copy()
    lookup["LocationID"] = lookup["LocationID"].astype(int)

    gdf = _load_taxi_zones_gdf()
    gdf["LocationID"] = gdf["LocationID"].astype(int)
    gdf = gdf[(gdf["LocationID"] >= 1) & (gdf["LocationID"] <= 263)].copy()

    # Project to EPSG:3857 and dissolve by LocationID
    gdf_3857 = gdf.to_crs(epsg=3857)
    gdf_3857["geometry"] = gdf_3857.geometry.buffer(0)
    dissolved = gdf_3857.dissolve(by="LocationID", as_index=False)

    # Merge lookup metadata cleanly
    dissolved = dissolved.merge(
        lookup[["LocationID", "Borough", "Zone", "service_zone"]],
        on="LocationID",
        how="left",
    )

    # Area z-score
    areas_km2 = dissolved.geometry.area / 1e6
    area_std = areas_km2.std(ddof=0) or 1.0
    dissolved["area_zscore"] = ((areas_km2 - areas_km2.mean()) / area_std).astype(
        "float32"
    )

    # CBD centrality: negative z-score of distance to city centroid
    centroids = dissolved.geometry.centroid
    city_centroid = centroids.union_all().centroid if hasattr(centroids, "union_all") else centroids.unary_union.centroid
    dists = centroids.distance(city_centroid)
    dist_std = dists.std(ddof=0) or 1.0
    dissolved["cbd_centrality_zscore"] = (-(dists - dists.mean()) / dist_std).astype(
        "float32"
    )

    # Transit hub indicator
    zone_lower = dissolved["Zone"].fillna("").str.lower()
    svc_lower = dissolved["service_zone"].fillna("").str.lower()
    is_transit = svc_lower.isin(["airports", "ewr"])
    for kw in TRANSIT_KEYWORDS:
        is_transit = is_transit | zone_lower.str.contains(kw, regex=False)
    dissolved["is_transit_hub"] = is_transit.astype("int8")

    # Commercial core indicator (Yellow Zone business core excluding parks/islands, plus major outer CBD hubs)
    non_commercial_yellow = {43, 103, 104, 105, 194}
    outer_cbd_ids = {65, 92, 145, 146}
    is_comm = (
        (svc_lower == "yellow zone")
        & (~dissolved["LocationID"].isin(non_commercial_yellow))
    ) | dissolved["LocationID"].isin(outer_cbd_ids)
    dissolved["is_commercial_core"] = is_comm.astype("int8")

    # Polygon-touching adjacency dictionary (touches or intersects excluding self)
    sindex = dissolved.sindex
    neighbors: Dict[str, List[int]] = {}
    geoms = dissolved.geometry.tolist()
    loc_ids = dissolved["LocationID"].astype(int).tolist()

    for idx, (loc_id, geom) in enumerate(zip(loc_ids, geoms)):
        cand_idxs = list(sindex.intersection(geom.bounds))
        nbrs = []
        for c_idx in cand_idxs:
            if c_idx == idx:
                continue
            other_geom = geoms[c_idx]
            if geom.touches(other_geom) or geom.intersects(other_geom):
                nbrs.append(loc_ids[c_idx])
        # Fallback for island zones with 0 touching polygons: nearest 2 within 2.5km
        if not nbrs:
            buffered = geom.buffer(2500.0)
            for c_idx, other_geom in enumerate(geoms):
                if c_idx != idx and buffered.intersects(other_geom):
                    nbrs.append(loc_ids[c_idx])
        neighbors[str(loc_id)] = sorted(set(nbrs))

    priors_df = pd.DataFrame(
        {
            "zone_id": dissolved["LocationID"].astype("int32"),
            "zone_name": dissolved["Zone"].fillna("Unknown"),
            "borough": dissolved["Borough"].fillna("Unknown"),
            "area_zscore": dissolved["area_zscore"],
            "cbd_centrality_zscore": dissolved["cbd_centrality_zscore"],
            "is_transit_hub": dissolved["is_transit_hub"],
            "is_commercial_core": dissolved["is_commercial_core"],
        }
    )

    # Also save simplified WGS84 GeoJSON for API & Frontend visualization
    gdf_4326 = dissolved[
        ["LocationID", "Zone", "Borough", "geometry"]
    ].to_crs(epsg=4326)
    gdf_4326["geometry"] = gdf_4326.geometry.simplify(0.0005, preserve_topology=True)
    gdf_4326 = gdf_4326.rename(
        columns={"LocationID": "zone_id", "Zone": "zone_name", "Borough": "borough"}
    )
    gdf_4326.to_file(PROC_DIR / "nyc_zones.geojson", driver="GeoJSON")

    return priors_df, neighbors, gdf_4326


def fetch_nyc_weather() -> pd.DataFrame:
    """Fetch hourly NYC weather (Mar 2 – Sep 30, 2026) from Open-Meteo Archive API for 30d anomaly."""
    cache_path = PROC_DIR / "nyc_weather_2026.parquet"
    if cache_path.exists():
        print("  Loading cached NYC weather from nyc_weather_2026.parquet...")
        return pd.read_parquet(cache_path)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": NYC_LAT,
        "longitude": NYC_LON,
        "start_date": "2026-03-02",
        "end_date": "2026-09-30",
        "hourly": "temperature_2m,precipitation,wind_speed_10m",
        "timezone": "America/New_York",
    }
    print("  Fetching NYC hourly weather from Open-Meteo Archive API...")
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    hourly = resp.json()["hourly"]

    wdf = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(hourly["time"]),
            "temp_c": pd.Series(hourly["temperature_2m"], dtype="float32"),
            "precip_mm": pd.Series(hourly["precipitation"], dtype="float32").fillna(0.0),
            "wind_kmh": pd.Series(hourly["wind_speed_10m"], dtype="float32").fillna(0.0),
        }
    )
    wdf = wdf.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    roll_30d = wdf["temp_c"].rolling(window=24 * 30, min_periods=24).mean()
    wdf["temp_anomaly"] = (wdf["temp_c"] - roll_30d).fillna(0.0).astype("float32")
    wdf["is_raining"] = (wdf["precip_mm"] > 0.1).astype("int8")

    wdf = wdf[(wdf["timestamp"] >= START_HOUR) & (wdf["timestamp"] <= END_HOUR)].copy()
    wdf = wdf[
        ["timestamp", "temp_anomaly", "precip_mm", "wind_kmh", "is_raining"]
    ].reset_index(drop=True)
    wdf.to_parquet(cache_path, index=False)
    print(f"  Fetched {len(wdf):,} hourly NYC weather rows.")
    return wdf


def build_panel_and_features(
    demand_df: pd.DataFrame,
    priors_df: pd.DataFrame,
    neighbors: Dict[str, List[int]],
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build dense active-zone grid, training-only baselines, and domain-invariant features."""
    full_hours = pd.date_range(START_HOUR, END_HOUR, freq="h")
    n_hours = len(full_hours)

    # Identify active zones (avg_demand >= 5.0 across full Apr-Sep hourly grid)
    zone_totals = demand_df.groupby("zone_id")["demand"].sum()
    zone_avg = zone_totals / float(n_hours)
    active_zones = sorted(zone_avg[zone_avg >= 5.0].index.astype(int).tolist())
    active_set = set(active_zones)
    print(
        f"  Active zones (avg_demand >= 5.0/hr): {len(active_zones)} / 263 zones."
    )

    # Dense grid (active_zones x full_hours)
    grid = pd.MultiIndex.from_product(
        [active_zones, full_hours], names=["zone_id", "timestamp"]
    ).to_frame(index=False)
    grid["zone_id"] = grid["zone_id"].astype("int32")

    grid = grid.merge(demand_df, on=["zone_id", "timestamp"], how="left")
    grid["demand"] = grid["demand"].fillna(0.0).astype("float32")
    grid["dow"] = grid["timestamp"].dt.dayofweek.astype("int8")
    grid["hour"] = grid["timestamp"].dt.hour.astype("int8")

    # Weekly (zone_id, dow, hour) median baselines strictly on training window (< 2026-08-01)
    train_mask = grid["timestamp"] < TRAIN_CUTOFF
    baselines = (
        grid.loc[train_mask]
        .groupby(["zone_id", "dow", "hour"], as_index=False)["demand"]
        .median()
        .rename(columns={"demand": "baseline_demand"})
    )
    baselines["baseline_demand"] = (
        baselines["baseline_demand"].clip(lower=1.0).astype("float32")
    )
    baselines.to_parquet(PROC_DIR / "nyc_baselines.parquet", index=False)

    grid = grid.merge(baselines, on=["zone_id", "dow", "hour"], how="left")
    grid["baseline_demand"] = grid["baseline_demand"].fillna(1.0).astype("float32")
    grid["norm_demand"] = (grid["demand"] / grid["baseline_demand"]).astype("float32")

    # Pivot to (timestamp x zone_id) matrix for ultra-fast vectorized lags & neighbor spatial lag
    norm_mat = grid.pivot(index="timestamp", columns="zone_id", values="norm_demand")
    norm_mat = norm_mat.reindex(full_hours)

    # Build neighbor matrix (active neighbors only; fallback to self if no active neighbors)
    zone_to_col = {z: i for i, z in enumerate(norm_mat.columns)}
    n_z = len(norm_mat.columns)
    adj_weights = np.zeros((n_z, n_z), dtype=np.float32)
    for z_idx, z_id in enumerate(norm_mat.columns):
        nbrs = [n for n in neighbors.get(str(int(z_id)), []) if n in active_set]
        if not nbrs:
            adj_weights[z_idx, z_idx] = 1.0
        else:
            w = 1.0 / len(nbrs)
            for n_id in nbrs:
                adj_weights[zone_to_col[n_id], z_idx] = w

    neighbor_norm_vals = norm_mat.to_numpy(dtype=np.float32) @ adj_weights
    neighbor_mat = pd.DataFrame(
        neighbor_norm_vals, index=norm_mat.index, columns=norm_mat.columns
    )

    # Note: Each row predicts target_norm_next_1h (at target_timestamp = t + 1h)
    # using features observed up to t (so norm_lag_1h = norm_demand at t, 1h before target).
    lag_1h = norm_mat
    lag_2h = norm_mat.shift(1)
    lag_3h = norm_mat.shift(2)
    lag_24h = norm_mat.shift(23)
    lag_168h = norm_mat.shift(167)
    roll_mean_3h = norm_mat.rolling(3, min_periods=3).mean()
    roll_std_6h = norm_mat.rolling(6, min_periods=6).std(ddof=0)
    nbr_lag_1h = neighbor_mat
    target_next_1h = norm_mat.shift(-1)

    def _melt(mat: pd.DataFrame, col_name: str) -> np.ndarray:
        # Stack in (zone_id, timestamp) order matching grid sorted by [zone_id, timestamp]
        return mat.T.to_numpy(dtype=np.float32).reshape(-1)

    grid = grid.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)
    grid["target_timestamp"] = grid["timestamp"] + pd.Timedelta(hours=1)
    grid["norm_lag_1h"] = _melt(lag_1h, "norm_lag_1h")
    grid["norm_lag_2h"] = _melt(lag_2h, "norm_lag_2h")
    grid["norm_lag_3h"] = _melt(lag_3h, "norm_lag_3h")
    grid["norm_lag_24h"] = _melt(lag_24h, "norm_lag_24h")
    grid["norm_lag_168h"] = _melt(lag_168h, "norm_lag_168h")
    grid["norm_roll_mean_3h"] = _melt(roll_mean_3h, "norm_roll_mean_3h")
    grid["norm_roll_std_6h"] = _melt(roll_std_6h, "norm_roll_std_6h")
    grid["neighbor_norm_lag_1h"] = _melt(nbr_lag_1h, "neighbor_norm_lag_1h")
    grid["target_norm_next_1h"] = _melt(target_next_1h, "target_norm_next_1h")

    # Cyclical & calendar features for target_timestamp (t + 1h)
    tgt_hour = grid["target_timestamp"].dt.hour.astype("float32")
    tgt_dow = grid["target_timestamp"].dt.dayofweek.astype("float32")
    grid["hour_sin"] = np.sin(2.0 * np.pi * tgt_hour / 24.0).astype("float32")
    grid["hour_cos"] = np.cos(2.0 * np.pi * tgt_hour / 24.0).astype("float32")
    grid["dow_sin"] = np.sin(2.0 * np.pi * tgt_dow / 7.0).astype("float32")
    grid["dow_cos"] = np.cos(2.0 * np.pi * tgt_dow / 7.0).astype("float32")
    grid["is_weekend"] = (tgt_dow >= 5).astype("int8")
    grid["is_rush_hour"] = (
        grid["target_timestamp"].dt.hour.isin([7, 8, 9, 17, 18, 19])
    ).astype("int8")

    # Merge spatial priors
    grid = grid.merge(
        priors_df[
            [
                "zone_id",
                "area_zscore",
                "cbd_centrality_zscore",
                "is_transit_hub",
                "is_commercial_core",
            ]
        ],
        on="zone_id",
        how="left",
    )

    # Merge weather at target_timestamp
    grid = grid.merge(
        weather_df,
        left_on="target_timestamp",
        right_on="timestamp",
        how="left",
        suffixes=("", "_w"),
    )
    if "timestamp_w" in grid.columns:
        grid = grid.drop(columns=["timestamp_w"])

    # Drop incomplete lag/target rows
    req_cols = [
        "norm_lag_168h",
        "norm_roll_std_6h",
        "target_norm_next_1h",
        "temp_anomaly",
        "precip_mm",
        "wind_kmh",
    ]
    panel = grid.dropna(subset=req_cols).reset_index(drop=True)
    return panel


def main() -> None:
    print("=== SurgeShift: Building NYC Spatiotemporal Dataset ===")
    demand_df = stream_hourly_demand(batch_size=500_000)

    print("Computing city-agnostic spatial priors & adjacency...")
    priors_df, neighbors, _ = build_spatial_priors()
    priors_df.to_parquet(PROC_DIR / "nyc_spatial_priors.parquet", index=False)
    with open(PROC_DIR / "nyc_neighbors.json", "w", encoding="utf-8") as f:
        json.dump(neighbors, f, indent=2)

    weather_df = fetch_nyc_weather()

    print("Engineering dense panel & domain-invariant features...")
    panel = build_panel_and_features(demand_df, priors_df, neighbors, weather_df)
    panel_path = PROC_DIR / "nyc_panel.parquet"
    panel.to_parquet(panel_path, index=False)

    # Clean Dataset Summary
    n_zones = panel["zone_id"].nunique()
    n_rows = len(panel)
    t_min = panel["target_timestamp"].min()
    t_max = panel["target_timestamp"].max()
    train_n = (panel["target_timestamp"] < pd.Timestamp("2026-08-01")).sum()
    val_n = (
        (panel["target_timestamp"] >= pd.Timestamp("2026-08-01"))
        & (panel["target_timestamp"] < pd.Timestamp("2026-09-01"))
    ).sum()
    test_n = (panel["target_timestamp"] >= pd.Timestamp("2026-09-01")).sum()

    print("\n--- Dataset Summary ---")
    print(f"Panel path         : {panel_path}")
    print(f"Active NYC zones   : {n_zones}")
    print(f"Total panel rows   : {n_rows:,}")
    print(f"Target window      : {t_min} -> {t_max}")
    print(f"Split rows (Tr/V/T): {train_n:,} / {val_n:,} / {test_n:,}")
    print(
        f"Raw demand stats   : mean={panel['demand'].mean():.2f}, "
        f"median={panel['demand'].median():.2f}, p95={panel['demand'].quantile(0.95):.2f}"
    )
    print(
        f"Target norm stats  : mean={panel['target_norm_next_1h'].mean():.3f}, "
        f"median={panel['target_norm_next_1h'].median():.3f}, "
        f"p90={panel['target_norm_next_1h'].quantile(0.90):.3f}, "
        f"p99={panel['target_norm_next_1h'].quantile(0.99):.3f}"
    )
    print(f"Rainy hours (%)    : {100.0 * panel['is_raining'].mean():.2f}%")
    print("-----------------------")


if __name__ == "__main__":
    main()
