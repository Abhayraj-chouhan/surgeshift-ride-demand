# SurgeShift - Ride Demand Surge Prediction

This project predicts surge pricing and driver shortages for ride-hailing services. I trained a model on NYC taxi data and used it to make predictions for Indore, India (85 municipal wards) without retraining - just zero-shot transfer.

## What it does

- Predicts surge multiplier (like 1.5x, 2x) for each zone/ward
- Estimates driver shortages and suggests where to move drivers
- Shows a map visualization of surge levels
- Works for both NYC and Indore with live weather integration

## Setup

### Backend (Python/FastAPI)

```bash
pip install -r requirements.txt
cd api
uvicorn main:app --reload
```

The API will run on http://localhost:8000

### Frontend (React/Vite)

```bash
cd frontend
npm install
npm run dev
```

The frontend will run on http://localhost:5173

## Project Structure

- `api/` - FastAPI backend with prediction endpoints
- `frontend/` - React frontend with Leaflet map
- `src/` - Training scripts and data processing
- `models/` - Trained LightGBM models
- `data/processed/` - Processed geojson and spatial data

## Model Details

Trained on NYC FHVHV trip data (Apr-Sep 2026). Uses LightGBM with:
- Point prediction (L2 loss) for expected surge
- P90 quantile model for tail risk estimation
- 18 domain-invariant features (no zone-specific encoding)

Key features that matter:
- Recent demand lags (1h, 2h, 3h, 24h, 168h)
- Neighbor demand spillover
- Time-of-day and day-of-week cycles
- Weather (rain, temperature, wind)
- Zone characteristics (CBD centrality, transit hub, commercial core)

## Zero-shot to Indore

I adapted the NYC model to Indore by:
1. Mapping Indore's 85 wards to similar NYC zones based on characteristics
2. Using spatial priors for neighbor relationships
3. Adjusting baseline demand patterns for Indian city context

The model performs surprisingly well without any Indore-specific training data.

## API Endpoints

- `GET /health` - Health check
- `GET /predict/nyc` - NYC surge predictions
- `GET /predict/indore` - Indore surge predictions
- Query params: hour, day_of_week, rain_mm, event_boost

## Notes

The raw data files in `data/raw/` are huge (parquet files) and not included in git. The processed data in `data/processed/` is what the model actually uses.

If you want to retrain the model, you'll need the full dataset from NYC TLC.
