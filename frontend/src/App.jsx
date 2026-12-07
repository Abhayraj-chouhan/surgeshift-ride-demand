import React, { useCallback, useEffect, useMemo, useState } from 'react'
import SurgeMap, { getSurgeColor } from './components/SurgeMap.jsx'
import DemandTimeline from './components/DemandTimeline.jsx'
import MlDiagnostics from './components/MlDiagnostics.jsx'
import HistoricalTrends from './components/HistoricalTrends.jsx'

const API_BASE = import.meta.env.VITE_API_URL || '/api'

const DAYS = [
  'Monday',
  'Tuesday',
  'Wednesday',
  'Thursday',
  'Friday',
  'Saturday',
  'Sunday',
]

function classifyRisk(pointSurge, p90Surge) {
  if (pointSurge >= 1.75 || p90Surge >= 2.15) return 'EXTREME'
  if (pointSurge >= 1.4 || p90Surge >= 1.7) return 'HIGH'
  if (pointSurge >= 1.15 || p90Surge >= 1.35) return 'ELEVATED'
  return 'NORMAL'
}

function classifyRiskTier(pointSurge, p90Surge) {
  if (pointSurge >= 1.45 || p90Surge >= 1.85) return 'High'
  if (pointSurge >= 1.15 || p90Surge >= 1.38) return 'Medium'
  return 'Low'
}

function classifyOpsAction(pointSurge) {
  if (pointSurge > 1.75) return 'HIGH_SURGE'
  if (pointSurge >= 1.45) return 'ZONE_BONUS'
  if (pointSurge >= 1.15) return 'HEATMAP_NUDGE'
  return 'NORMAL'
}

function getLocalDateStr(d = new Date()) {
  const y = d.getFullYear()
  const m = String(d.getMonth() + 1).padStart(2, '0')
  const day = String(d.getDate()).padStart(2, '0')
  return `${y}-${m}-${day}`
}

export default function App() {
  const [viewMode, setViewMode] = useState('map')
  const [city, setCity] = useState('indore')
  const [colorMode, setColorMode] = useState('point')
  const [dispatchMode, setDispatchMode] = useState('before')
  const [targetDate, setTargetDate] = useState(() => getLocalDateStr())
  const [activeEventVenue, setActiveEventVenue] = useState('auto')
  const [hour, setHour] = useState(() => new Date().getHours())
  const [dow, setDow] = useState(() => (new Date().getDay() + 6) % 7)
  const [rainMm, setRainMm] = useState(0)
  const [tempAnomaly, setTempAnomaly] = useState(0)
  const [eventBoost, setEventBoost] = useState(1.0)
  const [useLiveWeather, setUseLiveWeather] = useState(true)

  const [health, setHealth] = useState(null)
  const [diagnostics, setDiagnostics] = useState(null)
  const [historyData, setHistoryData] = useState(null)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [payload, setPayload] = useState(null)
  const [forecast, setForecast] = useState(null)
  const [forecastLoading, setForecastLoading] = useState(false)
  const [selectedZoneId, setSelectedZoneId] = useState(null)
  const [dispatchedZones, setDispatchedZones] = useState({})
  const [recenterNonce, setRecenterNonce] = useState(0)
  const [searchQuery, setSearchQuery] = useState('')
  const [focusTrigger, setFocusTrigger] = useState({ zoneId: null, nonce: 0 })
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then((r) => r.json())
      .then((data) => setHealth(data))
      .catch(() => {})
    fetch(`${API_BASE}/ml/diagnostics`)
      .then((r) => r.json())
      .then((data) => setDiagnostics(data))
      .catch(() => {})
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      setLoading(true)
      setError('')
      try {
        const params = new URLSearchParams({
          hour: String(hour),
          dow: String(dow),
          event_boost: String(eventBoost),
        })
        if (city === 'indore') {
          params.set('target_date', targetDate)
          params.set('active_event_venue', activeEventVenue)
        } else {
          params.set('use_live_weather', String(useLiveWeather))
        }
        if (!useLiveWeather) {
          params.set('rain_mm', String(rainMm))
          params.set('temp_anomaly', String(tempAnomaly))
        }
        const endpoint = city === 'nyc' ? '/predict/nyc' : '/predict/indore'
        const res = await fetch(`${API_BASE}${endpoint}?${params.toString()}`, {
          signal: controller.signal,
        })
        if (!res.ok) {
          throw new Error(`API ${res.status}`)
        }
        const data = await res.json()
        setPayload({ ...data, _cityKey: city })

        if (data.zones && data.zones.length > 0) {
          setSelectedZoneId((prev) => {
            const exists = data.zones.some((z) => z.zone_id === prev)
            return exists ? prev : data.zones[0].zone_id
          })
        }
      } catch (err) {
        if (err.name !== 'AbortError') {
          setError(`Failed to reach SurgeShift API (${err.message})`)
        }
      } finally {
        setLoading(false)
      }
    }, 120)

    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [city, hour, dow, rainMm, tempAnomaly, eventBoost, useLiveWeather, targetDate, activeEventVenue])

  const toggleDispatch = useCallback((zoneId) => {
    setDispatchedZones((prev) => {
      const next = { ...prev }
      if (next[zoneId]) {
        delete next[zoneId]
      } else {
        next[zoneId] = true
      }
      return next
    })
  }, [])

  // Apply live -0.25x surge relief simulation for individual dispatched wards/zones
  const effectivePayload = useMemo(() => {
    if (!payload) return null
    const hasDispatches = Object.keys(dispatchedZones).length > 0
    if (!hasDispatches) return payload

    const updatedZones = payload.zones.map((z) => {
      if (!dispatchedZones[z.zone_id]) return { ...z, is_dispatched: false }
      const newPt = Number(Math.max(1.0, z.point_surge - 0.25).toFixed(3))
      const newP90 = Number(Math.max(newPt, z.p90_surge - 0.25).toFixed(3))
      const newLo = Number(Math.max(0.3, newPt - Math.max(0.05, newP90 - newPt) * 1.14).toFixed(3))
      const baseFleet = Number(z.base_fleet || 25)
      const newDeficit = Math.max(0, Math.round(baseFleet * (newPt - 1.0)))
      const newAction = classifyOpsAction(newPt)
      return {
        ...z,
        point_surge: newPt,
        p90_surge: newP90,
        interval_low: newLo,
        interval_high: newP90,
        interval_width: Number((newP90 - newLo).toFixed(3)),
        surge_spread: Number((newP90 - newPt).toFixed(3)),
        risk_level: classifyRisk(newPt, newP90),
        risk_tier: classifyRiskTier(newPt, newP90),
        estimated_driver_deficit: newDeficit,
        ops_action: newAction,
        is_dispatched: true,
        recommended_incentive: `Nudge Dispatched (-0.25x relief active) • Residual deficit: +${newDeficit}`,
      }
    })

    const zoneMap = new Map(updatedZones.map((z) => [z.zone_id, z]))
    const updatedGeojson = {
      ...payload.geojson,
      features: (payload.geojson?.features || []).map((f) => {
        const zid = Number(f.properties?.zone_id)
        const updated = zoneMap.get(zid)
        if (!updated) return f
        const compact = { ...updated }
        delete compact.top_shap
        delete compact.why_factors
        return { ...f, properties: { ...f.properties, ...compact } }
      }),
    }

    const n = updatedZones.length || 1
    const meanPt = updatedZones.reduce((s, z) => s + z.point_surge, 0) / n
    const maxPt = Math.max(...updatedZones.map((z) => z.point_surge))
    const maxP90 = Math.max(...updatedZones.map((z) => z.p90_surge))
    const highRisk = updatedZones.filter(
      (z) => z.risk_level === 'HIGH' || z.risk_level === 'EXTREME'
    ).length
    const totalDeficit = updatedZones.reduce(
      (s, z) => s + (z.estimated_driver_deficit || 0),
      0
    )
    const activeIncentives = updatedZones.filter((z) => z.ops_action !== 'NORMAL').length
    const pinnedTop = (payload.summary?.top_surge_zones || []).map(
      (orig) => zoneMap.get(orig.zone_id) || orig
    )

    return {
      ...payload,
      zones: updatedZones,
      geojson: updatedGeojson,
      summary: {
        ...payload.summary,
        mean_point_surge: Number(meanPt.toFixed(3)),
        max_point_surge: Number(maxPt.toFixed(3)),
        max_p90_surge: Number(maxP90.toFixed(3)),
        high_risk_zones: highRisk,
        total_driver_deficit: totalDeficit,
        active_incentive_zones: activeIncentives,
        top_surge_zones: pinnedTop,
      },
    }
  }, [payload, dispatchedZones])

  const selectedZone = useMemo(() => {
    if (!effectivePayload?.zones) return null
    return (
      effectivePayload.zones.find((z) => z.zone_id === selectedZoneId) ||
      effectivePayload.zones[0]
    )
  }, [effectivePayload, selectedZoneId])

  const activeZoneId = selectedZone?.zone_id ?? null
  const activeZoneDispatched = activeZoneId != null ? Boolean(dispatchedZones[activeZoneId]) : false

  // Fetch 18-hour Demand Forecasting Timeline for active zone
  useEffect(() => {
    if (activeZoneId == null) return
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      setForecastLoading(true)
      try {
        const params = new URLSearchParams({
          hour: String(hour),
          dow: String(dow),
          event_boost: String(eventBoost),
          dispatched: String(activeZoneDispatched),
        })
        if (city === 'indore') {
          params.set('target_date', targetDate)
          params.set('active_event_venue', activeEventVenue)
        }
        if (!useLiveWeather) {
          params.set('rain_mm', String(rainMm))
          params.set('temp_anomaly', String(tempAnomaly))
        }
        const res = await fetch(
          `${API_BASE}/forecast/${city}/${activeZoneId}?${params.toString()}`,
          { signal: controller.signal }
        )
        if (res.ok) {
          const data = await res.json()
          setForecast(data)
        }
      } catch (err) {
        if (err.name !== 'AbortError') {
          setForecast(null)
        }
      } finally {
        setForecastLoading(false)
      }
    }, 100)

    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [
    city,
    activeZoneId,
    hour,
    dow,
    rainMm,
    tempAnomaly,
    eventBoost,
    useLiveWeather,
    activeZoneDispatched,
    targetDate,
    activeEventVenue,
  ])

  // Fetch Historical Trend Analysis when user opens Historical Trends tab or switches zone
  useEffect(() => {
    if (viewMode !== 'history' || activeZoneId == null) return
    const controller = new AbortController()
    setHistoryLoading(true)
    fetch(`${API_BASE}/history/${city}?zone_id=${activeZoneId}`, { signal: controller.signal })
      .then((r) => r.json())
      .then((d) => setHistoryData(d))
      .catch(() => {})
      .finally(() => setHistoryLoading(false))
    return () => controller.abort()
  }, [viewMode, city, activeZoneId])

  const handleSelectZone = useCallback((props) => {
    if (props && props.zone_id != null) {
      setSelectedZoneId(Number(props.zone_id))
    }
  }, [])

  const searchMatches = useMemo(() => {
    const q = searchQuery.trim().toLowerCase()
    if (!q || !effectivePayload?.zones) return []
    return effectivePayload.zones
      .filter(
        (z) =>
          z.zone_name.toLowerCase().includes(q) ||
          String(z.zone_id) === q ||
          `#${z.zone_id}`.includes(q) ||
          z.borough.toLowerCase().includes(q)
      )
      .slice(0, 8)
  }, [searchQuery, effectivePayload])

  const selectAndFocusZone = useCallback((zoneId) => {
    setSelectedZoneId(zoneId)
    setFocusTrigger((prev) => ({ zoneId, nonce: prev.nonce + 1 }))
    setSearchQuery('')
  }, [])

  const applyPreset = (type) => {
    setUseLiveWeather(false)
    if (type === 'calm') {
      setHour(11)
      setRainMm(0)
      setTempAnomaly(0)
      setEventBoost(1.0)
      setActiveEventVenue('none')
    } else if (type === 'it_rain') {
      setHour(9)
      setDow(2)
      setRainMm(15)
      setTempAnomaly(-1.5)
      setEventBoost(1.05)
      setActiveEventVenue('none')
    } else if (type === 'mall_weekend') {
      setHour(19)
      setDow(5)
      setRainMm(0)
      setTempAnomaly(0)
      setEventBoost(1.1)
      setActiveEventVenue('none')
    } else if (type === 'sarafa_night') {
      setHour(22)
      setDow(4)
      setRainMm(0)
      setTempAnomaly(0)
      setEventBoost(1.0)
      setActiveEventVenue('sarafa_festival')
    } else if (type === 'live') {
      setUseLiveWeather(true)
      const now = new Date()
      setTargetDate(getLocalDateStr(now))
      setHour(now.getHours())
      setDow((now.getDay() + 6) % 7)
      setEventBoost(1.0)
      setActiveEventVenue('auto')
    }
  }

  const summary = effectivePayload?.summary
  const redistr = effectivePayload?.redistribution
  const weather = effectivePayload?.weather
  const liveWxSnapshot =
    city === 'indore' ? health?.indore_live_weather : health?.nyc_live_weather
  const displayWx = useLiveWeather && weather ? weather : liveWxSnapshot || weather
  const freshness = effectivePayload?.data_freshness

  // Compute displayed KPI values depending on Before vs After Dispatch mode
  const isAfter = dispatchMode === 'after' && redistr
  const displayedMeanSurge = isAfter
    ? redistr.after.mean_surge
    : summary?.mean_point_surge
  const displayedShortage = isAfter
    ? redistr.after.shortage
    : summary?.total_driver_deficit
  const displayedCoverage = isAfter
    ? redistr.after.demand_coverage_pct
    : redistr?.before?.demand_coverage_pct

  const selDisplaySurge =
    selectedZone && isAfter && !selectedZone.is_dispatched
      ? selectedZone.post_point_surge ?? selectedZone.point_surge
      : selectedZone?.point_surge
  const selDisplayRiskTier =
    selectedZone && isAfter && !selectedZone.is_dispatched
      ? selectedZone.post_risk_tier ?? selectedZone.risk_tier
      : selectedZone?.risk_tier
  const selDeficit =
    selectedZone && isAfter && !selectedZone.is_dispatched
      ? selectedZone.post_deficit ?? selectedZone.estimated_driver_deficit ?? 0
      : selectedZone?.estimated_driver_deficit ?? 0
  const selBaseFleet = Math.round(selectedZone?.base_fleet || 0)
  const selRequiredTotal = selBaseFleet + selDeficit

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-badge">SS</div>
          <div>
            <h1>SurgeShift ML</h1>
            <span>Zero-Shot Spatiotemporal Surge Forecasting &amp; Dispatch</span>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
          <div className="city-switcher">
            <button
              className={`city-btn ${viewMode === 'map' ? 'active' : ''}`}
              onClick={() => setViewMode('map')}
            >
              Live Forecast &amp; Ops
            </button>
            <button
              className={`city-btn ${viewMode === 'history' ? 'active' : ''}`}
              onClick={() => setViewMode('history')}
            >
              Historical Trends
            </button>
            <button
              className={`city-btn ${viewMode === 'ml' ? 'active' : ''}`}
              onClick={() => setViewMode('ml')}
            >
              Model Performance &amp; Zero-Shot
            </button>
          </div>

          <div className="city-switcher">
            <button
              className={`city-btn ${city === 'nyc' ? 'active' : ''}`}
              onClick={() => {
                setSelectedZoneId(null)
                setDispatchedZones({})
                setCity('nyc')
              }}
            >
              NYC 263 Zones
            </button>
            <button
              className={`city-btn ${city === 'indore' ? 'active' : ''}`}
              onClick={() => {
                setSelectedZoneId(null)
                setDispatchedZones({})
                setCity('indore')
              }}
            >
              Indore 85 Wards (Zero-Shot)
            </button>
          </div>
        </div>

        <div className="status-pill">
          <span className={`dot ${loading ? 'loading' : ''}`} />
          <span>
            {loading
              ? 'Forecasting...'
              : error
                ? error
                : `${summary?.zone_count || 0} zones • ${freshness?.transfer_mode || 'LightGBM'}`}
          </span>
        </div>
      </header>

      {viewMode === 'ml' ? (
        <MlDiagnostics diagnostics={diagnostics} />
      ) : viewMode === 'history' ? (
        <HistoricalTrends history={historyData} loading={historyLoading} />
      ) : (
        <main className="main-grid">
          <aside className="sidebar">
            {/* #5 Live Weather Integration */}
            <div className="card">
              <h3 className="card-title">
                <span>Live Open-Meteo Weather</span>
                <span className="ops-badge ops-NORMAL">
                  {displayWx?.weather_condition || 'Live'}
                </span>
              </h3>
              <div className="wx-card-grid">
                <div className="wx-stat">
                  <span>Temp</span>
                  <b>{displayWx?.temp_c != null ? `${displayWx.temp_c}°C` : '—'}</b>
                </div>
                <div className="wx-stat">
                  <span>Rainfall</span>
                  <b>{displayWx?.precip_mm != null ? `${displayWx.precip_mm} mm` : '—'}</b>
                </div>
                <div className="wx-stat">
                  <span>Wind</span>
                  <b>{displayWx?.wind_kmh != null ? `${displayWx.wind_kmh} km/h` : '—'}</b>
                </div>
              </div>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginTop: 8,
                  fontSize: 11,
                  color: 'var(--muted)',
                }}
              >
                <span>Updated: {displayWx?.updated_at || '—'}</span>
                <button
                  className={`nudge-btn ${useLiveWeather ? 'dispatched' : ''}`}
                  onClick={() => setUseLiveWeather((v) => !v)}
                >
                  {useLiveWeather ? 'Live Wx Active ✓' : 'Feed Live Wx'}
                </button>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">
                <span>Simulation &amp; Controls</span>
                <span>{city === 'nyc' ? 'NYC' : 'INDORE'}</span>
              </h3>

              {/* #3 Before vs After Dispatch Mode */}
              <div className="control-group">
                <div className="control-label">
                  <span>Dispatch Simulation Mode</span>
                  <span className="control-val">
                    {dispatchMode === 'before' ? 'Before Dispatch' : 'After Dispatch'}
                  </span>
                </div>
                <div className="preset-row">
                  <button
                    className="preset-btn"
                    style={{
                      borderColor: dispatchMode === 'before' ? 'var(--accent)' : undefined,
                      background:
                        dispatchMode === 'before' ? 'rgba(56,189,248,0.14)' : undefined,
                    }}
                    onClick={() => setDispatchMode('before')}
                  >
                    Before Dispatch
                  </button>
                  <button
                    className="preset-btn"
                    style={{
                      borderColor: dispatchMode === 'after' ? 'var(--green)' : undefined,
                      background:
                        dispatchMode === 'after' ? 'rgba(16,185,129,0.14)' : undefined,
                    }}
                    onClick={() => setDispatchMode('after')}
                  >
                    After Dispatch
                  </button>
                </div>
              </div>

              <div className="control-group">
                <div className="control-label">
                  <span>Map Metric</span>
                  <span className="control-val">
                    {colorMode === 'point' ? 'Expected Point' : 'P90 Tail Risk'}
                  </span>
                </div>
                <div className="preset-row">
                  <button
                    className="preset-btn"
                    style={{
                      borderColor: colorMode === 'point' ? 'var(--accent)' : undefined,
                    }}
                    onClick={() => setColorMode('point')}
                  >
                    Point Surge
                  </button>
                  <button
                    className="preset-btn"
                    style={{
                      borderColor: colorMode === 'p90' ? 'var(--accent)' : undefined,
                    }}
                    onClick={() => setColorMode('p90')}
                  >
                    P90 Tail Risk
                  </button>
                </div>
              </div>

              <div className="control-group">
                <div className="control-label">
                  <span>Target Date</span>
                  {payload?.scenario?.is_holiday && (
                    <span className="ops-badge ops-ZONE_BONUS">
                      MP Holiday: {payload.scenario.holiday_name}
                    </span>
                  )}
                </div>
                <input
                  type="date"
                  className="search-input"
                  value={targetDate}
                  onChange={(e) => {
                    const val = e.target.value
                    setTargetDate(val)
                    const parsed = new Date(`${val}T12:00:00`)
                    if (!Number.isNaN(parsed.getTime())) {
                      setDow((parsed.getDay() + 6) % 7)
                    }
                  }}
                />
              </div>

              {city === 'indore' && (
                <div className="control-group">
                  <div className="control-label">
                    <span>Venue / Local Event Preset</span>
                    {payload?.scenario?.auto_triggered && (
                      <span className="ops-badge ops-HIGH_SURGE">Auto Match Day</span>
                    )}
                  </div>
                  <select
                    value={activeEventVenue}
                    onChange={(e) => setActiveEventVenue(e.target.value)}
                  >
                    <option value="auto">Auto / Match Calendar</option>
                    <option value="none">None (Standard Day)</option>
                    <option value="holkar_stadium">Holkar Stadium Match</option>
                    <option value="vijay_nagar_expo">Vijay Nagar Expo / Concert</option>
                    <option value="sarafa_festival">Sarafa Late-Night Rush</option>
                  </select>
                </div>
              )}

              <div className="control-group">
                <div className="control-label">
                  <span>Rain Intensity (mm/h)</span>
                  <span className="control-val">
                    {useLiveWeather
                      ? `${Number(weather?.precip_mm || 0).toFixed(1)} (Live)`
                      : `${rainMm.toFixed(1)} mm/h`}
                  </span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="35"
                  step="0.5"
                  value={rainMm}
                  onChange={(e) => {
                    setUseLiveWeather(false)
                    setRainMm(Number(e.target.value))
                  }}
                />
              </div>

              <div className="control-group">
                <div className="control-label">
                  <span>Event / Momentum Surge</span>
                  <span className="control-val">{eventBoost.toFixed(2)}x</span>
                </div>
                <input
                  type="range"
                  min="0.7"
                  max="2.4"
                  step="0.05"
                  value={eventBoost}
                  onChange={(e) => setEventBoost(Number(e.target.value))}
                />
              </div>

              <div className="control-group">
                <div className="control-label">
                  <span>Hour of Day</span>
                  <span className="control-val">
                    {String(hour).padStart(2, '0')}:00{' '}
                    {[7, 8, 9, 17, 18, 19].includes(hour) ? '(Rush)' : ''}
                  </span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="23"
                  step="1"
                  value={hour}
                  onChange={(e) => setHour(Number(e.target.value))}
                />
              </div>

              <div className="control-group">
                <div className="control-label">
                  <span>Day of Week</span>
                </div>
                <select value={dow} onChange={(e) => setDow(Number(e.target.value))}>
                  {DAYS.map((name, idx) => (
                    <option key={name} value={idx}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>

              <div className="control-group">
                <div className="control-label">
                  <span>Temp Anomaly (vs 30d mean)</span>
                  <span className="control-val">
                    {tempAnomaly >= 0 ? `+${tempAnomaly.toFixed(1)}` : tempAnomaly.toFixed(1)}°C
                  </span>
                </div>
                <input
                  type="range"
                  min="-10"
                  max="10"
                  step="0.5"
                  value={tempAnomaly}
                  onChange={(e) => {
                    setUseLiveWeather(false)
                    setTempAnomaly(Number(e.target.value))
                  }}
                />
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">Quick Indore &amp; Weather Scenarios</h3>
              <div className="preset-row">
                <button className="preset-btn" onClick={() => applyPreset('it_rain')}>
                  IT Office Rush + Rain
                </button>
                <button className="preset-btn" onClick={() => applyPreset('mall_weekend')}>
                  Weekend Mall &amp; Chhappan
                </button>
                <button className="preset-btn" onClick={() => applyPreset('sarafa_night')}>
                  Late-Night Sarafa
                </button>
                <button className="preset-btn" onClick={() => applyPreset('calm')}>
                  Calm Midday
                </button>
              </div>
              <button
                className="preset-btn"
                style={{ width: '100%', marginTop: 8 }}
                onClick={() => applyPreset('live')}
              >
                Sync Live Weather &amp; Today
              </button>
            </div>
          </aside>

          <div className="center-workspace">
            <section className="map-stage">
              <div className="map-overlay-top">
                <div className="kpi-strip">
                  <div className="kpi-chip">
                    <span className="label">Mean Surge ({isAfter ? 'After' : 'Before'})</span>
                    <span className="value">
                      {displayedMeanSurge != null ? `${displayedMeanSurge.toFixed(2)}x` : '—'}
                    </span>
                  </div>
                  <div className="kpi-chip">
                    <span className="label">Peak Point Surge</span>
                    <span
                      className="value"
                      style={{ color: summary ? getSurgeColor(summary.max_point_surge) : undefined }}
                    >
                      {summary ? `${summary.max_point_surge.toFixed(2)}x` : '—'}
                    </span>
                  </div>
                  <div className="kpi-chip">
                    <span className="label">Peak P90 Risk</span>
                    <span
                      className="value"
                      style={{ color: summary ? getSurgeColor(summary.max_p90_surge) : undefined }}
                    >
                      {summary ? `${summary.max_p90_surge.toFixed(2)}x` : '—'}
                    </span>
                  </div>
                  <div className="kpi-chip">
                    <span className="label">Total Captain Deficit</span>
                    <span
                      className="value"
                      style={{
                        color:
                          displayedShortage > 0
                            ? isAfter
                              ? '#38bdf8'
                              : '#fb923c'
                            : 'var(--green)',
                      }}
                    >
                      {displayedShortage != null ? `+${displayedShortage} cap` : '—'}
                    </span>
                  </div>
                  <div className="kpi-chip">
                    <span className="label">High-Risk Zones</span>
                    <span className="value">{summary ? summary.high_risk_zones : '—'}</span>
                  </div>
                </div>
                <button
                  className="preset-btn"
                  style={{ pointerEvents: 'auto', background: 'rgba(17, 24, 39, 0.92)' }}
                  onClick={() => setRecenterNonce((n) => n + 1)}
                >
                  Re-center Map
                </button>
              </div>

              <SurgeMap
                geojson={effectivePayload?.geojson}
                geojsonCity={effectivePayload?._cityKey}
                colorMode={colorMode}
                dispatchMode={dispatchMode}
                selectedZoneId={selectedZoneId}
                onSelectZone={handleSelectZone}
                recenterNonce={recenterNonce}
                focusTrigger={focusTrigger}
              />

              <div className="legend-box">
                <div style={{ fontWeight: 700 }}>
                  Surge Multiplier ({colorMode === 'p90' ? 'P90' : 'Point'} •{' '}
                  {isAfter ? 'After Dispatch' : 'Before Dispatch'})
                </div>
                <div className="legend-bar" />
                <div className="legend-labels">
                  <span>1.0x</span>
                  <span>1.3x</span>
                  <span>1.5x</span>
                  <span>1.75x</span>
                  <span>2.0x+</span>
                </div>
              </div>
            </section>

            <DemandTimeline
              forecast={forecast}
              loading={forecastLoading}
              zoneName={selectedZone?.zone_name}
            />
          </div>

          <aside className="inspector">
            {/* Search any Ward / Zone */}
            <div className="card search-wrap">
              <h3 className="card-title">
                <span>Search {city === 'nyc' ? 'NYC Zone' : 'Indore Ward'}</span>
                <span>{effectivePayload?.zones?.length || 0} total</span>
              </h3>
              <div className="search-input-row">
                <input
                  type="text"
                  className="search-input"
                  placeholder={
                    city === 'nyc'
                      ? 'Search zone name, #ID, or borough (e.g. JFK, Midtown)...'
                      : 'Search ward name or #number (e.g. Vijay Nagar, Rajwada, 61)...'
                  }
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && searchMatches.length > 0) {
                      selectAndFocusZone(searchMatches[0].zone_id)
                    } else if (e.key === 'Escape') {
                      setSearchQuery('')
                    }
                  }}
                />
                {searchQuery && (
                  <button
                    className="preset-btn"
                    style={{ padding: '7px 9px' }}
                    onClick={() => setSearchQuery('')}
                  >
                    Clear
                  </button>
                )}
              </div>
              {searchQuery.trim() !== '' && (
                <div className="search-results">
                  {searchMatches.length === 0 ? (
                    <div style={{ fontSize: 12, color: 'var(--muted)', padding: '6px 8px' }}>
                      No matching {city === 'nyc' ? 'zones' : 'wards'} found.
                    </div>
                  ) : (
                    searchMatches.map((z) => {
                      const sVal =
                        isAfter && !z.is_dispatched ? z.post_point_surge ?? z.point_surge : z.point_surge
                      const dVal =
                        isAfter && !z.is_dispatched
                          ? z.post_deficit ?? z.estimated_driver_deficit ?? 0
                          : z.estimated_driver_deficit ?? 0
                      return (
                        <div
                          key={z.zone_id}
                          className="search-item"
                          onClick={() => selectAndFocusZone(z.zone_id)}
                        >
                          <div style={{ minWidth: 0, paddingRight: 8 }}>
                            <div style={{ fontWeight: 600 }}>
                              #{z.zone_id} {z.zone_name}
                            </div>
                            <div style={{ fontSize: 10.5, color: 'var(--muted)' }}>
                              {z.borough} • {dVal > 0 ? `+${dVal} captains needed` : 'Balanced'}
                            </div>
                          </div>
                          <b style={{ color: getSurgeColor(sVal), whiteSpace: 'nowrap' }}>
                            {sVal.toFixed(2)}x
                          </b>
                        </div>
                      )
                    })
                  )}
                </div>
              )}
            </div>

            {/* #7 Confidence & Risk Indicators + Ward Overview */}
            <div className="card">
              <h3 className="card-title">
                <span>Zone Inspection &amp; Uncertainty</span>
                {selectedZone && (
                  <span className={`badge tier-${selDisplayRiskTier || 'Low'}`}>
                    {selDisplayRiskTier || 'Low'} Risk
                  </span>
                )}
              </h3>

              {selectedZone ? (
                <>
                  <div style={{ fontSize: 18, fontWeight: 700 }}>{selectedZone.zone_name}</div>
                  <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 2 }}>
                    {city === 'nyc' ? `Zone #${selectedZone.zone_id}` : `Ward #${selectedZone.zone_id}`} •{' '}
                    {selectedZone.borough}
                  </div>

                  <div className="tag-row">
                    {(selectedZone.poi_tags || []).map((tag) => (
                      <span
                        key={tag}
                        className="tag"
                        style={{
                          background: 'rgba(249, 115, 22, 0.14)',
                          color: '#fb923c',
                          borderColor: 'rgba(249, 115, 22, 0.35)',
                        }}
                      >
                        {tag}
                      </span>
                    ))}
                    {selectedZone.is_commercial_core === 1 && (
                      <span className="tag">Commercial Core</span>
                    )}
                    {selectedZone.is_transit_hub === 1 && (
                      <span className="tag">Transit Hub</span>
                    )}
                    <span className="tag">{selectedZone.uncertainty_level}</span>
                  </div>

                  <div className="metric-grid" style={{ marginTop: 12 }}>
                    <div className="metric-box">
                      <div className="m-label">
                        Predicted Surge {isAfter ? '(Post)' : ''}
                      </div>
                      <div
                        className="m-value"
                        style={{ color: getSurgeColor(selDisplaySurge || 1.0) }}
                      >
                        {(selDisplaySurge || 1.0).toFixed(2)}x
                      </div>
                    </div>
                    <div className="metric-box">
                      <div className="m-label">
                        Calibrated Interval ({selectedZone.interval_calibrated_coverage || 79}% cov)
                      </div>
                      <div className="m-value" style={{ fontSize: 15, color: 'var(--accent)' }}>
                        {Number(selectedZone.interval_low || 1.0).toFixed(2)}x–
                        {Number(selectedZone.interval_high || 1.0).toFixed(2)}x
                      </div>
                    </div>
                    <div className="metric-box">
                      <div className="m-label">More Captains Required Here</div>
                      <div
                        className="m-value"
                        style={{
                          fontSize: 17,
                          color: selDeficit > 0 ? '#fb923c' : 'var(--green)',
                        }}
                      >
                        {selDeficit > 0 ? `+${selDeficit} captains` : '0 (Balanced)'}
                      </div>
                    </div>
                    <div className="metric-box">
                      <div className="m-label">Fleet Supply / Target</div>
                      <div className="m-value" style={{ fontSize: 16 }}>
                        {selBaseFleet} / {selRequiredTotal}
                      </div>
                    </div>
                  </div>

                  <div className="directive-box" style={{ marginTop: 10 }}>
                    <div className="directive-row">
                      <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--muted)', textTransform: 'uppercase' }}>
                        Ward Dispatch Directive
                      </span>
                      <span className={`ops-badge ops-${selectedZone.ops_action || 'NORMAL'}`}>
                        {selectedZone.ops_action || 'NORMAL'}
                      </span>
                    </div>
                    <div className="directive-row">
                      <span style={{ color: 'var(--muted)' }}>Pull Captains From</span>
                      <b>
                        {selectedZone.rebalance_from_ward
                          ? `${selectedZone.rebalance_from_ward.zone_name} (${Number(
                              selectedZone.rebalance_from_ward.point_surge
                            ).toFixed(2)}x)`
                          : '—'}
                      </b>
                    </div>
                    {isAfter && (selectedZone.drivers_received > 0 || selectedZone.drivers_sent > 0) && (
                      <div className="directive-row">
                        <span style={{ color: 'var(--muted)' }}>Allocation Effect</span>
                        <b style={{ color: selectedZone.drivers_received > 0 ? 'var(--green)' : '#38bdf8' }}>
                          {selectedZone.drivers_received > 0
                            ? `+${selectedZone.drivers_received} captains moved into ward`
                            : `${selectedZone.drivers_sent} surplus captains sent out`}
                        </b>
                      </div>
                    )}
                    <div className="directive-msg">{selectedZone.recommended_incentive}</div>
                  </div>

                  <div
                    style={{
                      marginTop: 8,
                      fontSize: 11,
                      color: 'var(--muted)',
                      display: 'flex',
                      justifyContent: 'space-between',
                    }}
                  >
                    <span>Interval width: ±{(selectedZone.interval_width / 2).toFixed(2)}x</span>
                    <span>Freshness: {freshness?.weather_updated_at || 'Live'}</span>
                  </div>

                  {/* #2 AI Explainability Panel */}
                  <div className="directive-box">
                    <div className="directive-row">
                      <span
                        style={{
                          fontSize: 11,
                          fontWeight: 700,
                          color: 'var(--accent)',
                          textTransform: 'uppercase',
                        }}
                      >
                        Why is {selectedZone.zone_name} {selDisplayRiskTier} Risk?
                      </span>
                      <span style={{ fontSize: 11, color: 'var(--muted)' }}>
                        Base: {selectedZone.shap_base != null ? `${selectedZone.shap_base.toFixed(2)}x` : '1.02x'}
                      </span>
                    </div>

                    <div className="why-list">
                      {(selectedZone.why_factors || []).map((wf) => (
                        <div key={wf.factor} className="why-row">
                          <span style={{ color: '#e2e8f0', fontWeight: 600 }}>{wf.factor}</span>
                          <span
                            style={{
                              fontSize: 10.5,
                              color:
                                wf.impact >= 0.14
                                  ? '#f87171'
                                  : wf.impact >= 0.05
                                    ? '#fbbf24'
                                    : wf.impact <= -0.04
                                      ? '#34d399'
                                      : '#94a3b8',
                              fontWeight: 700,
                              whiteSpace: 'nowrap',
                            }}
                          >
                            {wf.status} ({wf.impact >= 0 ? '+' : ''}
                            {wf.impact.toFixed(2)}x)
                          </span>
                        </div>
                      ))}
                    </div>

                    <div style={{ fontSize: 10.5, fontWeight: 700, color: 'var(--muted)' }}>
                      WHY LIGHTGBM PREDICTED THIS (FEATURE CONTRIBUTIONS)
                    </div>
                    <div className="shap-list">
                      {(selectedZone.top_4_contribs || []).map((item) => {
                        const maxAbs = Math.max(
                          0.05,
                          ...(selectedZone.top_4_contribs || []).map((s) => Math.abs(s.shap))
                        )
                        const pct = Math.min(100, (Math.abs(item.shap) / maxAbs) * 100)
                        const isPos = item.shap >= 0
                        return (
                          <div key={item.label} className="shap-row">
                            <div style={{ minWidth: 0 }}>
                              <span className="shap-fname" title={item.label}>
                                {item.label}
                              </span>
                            </div>
                            <div className="shap-bar-track">
                              <div
                                className={`shap-bar-fill ${isPos ? 'pos' : 'neg'}`}
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                            <span
                              className="shap-val"
                              style={{ color: isPos ? '#fb923c' : '#34d399' }}
                            >
                              {isPos ? '+' : ''}
                              {item.shap.toFixed(3)}x
                            </span>
                          </div>
                        )
                      })}
                    </div>

                    <div style={{ fontSize: 10.5, fontWeight: 700, color: 'var(--muted)', marginTop: 4 }}>
                      RAW FEATURE TREESHAP (TOP 6)
                    </div>
                    <div className="shap-list">
                      {(selectedZone.top_shap || []).map((item) => {
                        const maxAbs = Math.max(
                          0.05,
                          ...(selectedZone.top_shap || []).map((s) => Math.abs(s.shap))
                        )
                        const pct = Math.min(100, (Math.abs(item.shap) / maxAbs) * 100)
                        const isPos = item.shap >= 0
                        return (
                          <div key={item.feature} className="shap-row">
                            <div style={{ minWidth: 0 }}>
                              <span className="shap-fname" title={item.feature}>
                                {item.feature}
                              </span>
                              <span className="shap-fval">val={item.value}</span>
                            </div>
                            <div className="shap-bar-track">
                              <div
                                className={`shap-bar-fill ${isPos ? 'pos' : 'neg'}`}
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                            <span
                              className="shap-val"
                              style={{ color: isPos ? '#fb923c' : '#34d399' }}
                            >
                              {isPos ? '+' : ''}
                              {item.shap.toFixed(3)}
                            </span>
                          </div>
                        )
                      })}
                    </div>
                  </div>
                </>
              ) : (
                <div style={{ color: 'var(--muted)', fontSize: 13 }}>
                  Click any polygon on the map to inspect AI Explainability &amp; Uncertainty.
                </div>
              )}
            </div>

            {/* #3 Driver Redistribution Simulation Card */}
            {redistr && (
              <div className="card">
                <h3 className="card-title">
                  <span>Driver Redistribution Simulation</span>
                  <span className={`ops-badge ${isAfter ? 'ops-NORMAL' : 'ops-HEATMAP_NUDGE'}`}>
                    {isAfter ? 'AFTER DISPATCH' : 'BEFORE DISPATCH'}
                  </span>
                </h3>
                <div className="directive-box" style={{ marginTop: 0 }}>
                  <div className="directive-row">
                    <span style={{ color: 'var(--muted)' }}>Shortage Before Allocation</span>
                    <b style={{ color: '#fb923c' }}>+{redistr.before.shortage} drivers</b>
                  </div>
                  <div className="directive-row">
                    <span style={{ color: 'var(--muted)' }}>Drivers Moved Between Wards</span>
                    <b style={{ color: 'var(--accent)' }}>{redistr.after.drivers_moved} drivers</b>
                  </div>
                  <div className="directive-row">
                    <span style={{ color: 'var(--muted)' }}>Expected Shortage After</span>
                    <b style={{ color: redistr.after.shortage === 0 ? 'var(--green)' : '#fbbf24' }}>
                      +{redistr.after.shortage} drivers
                    </b>
                  </div>
                  <div className="directive-row">
                    <span style={{ color: 'var(--muted)' }}>Estimated Demand Coverage</span>
                    <b>
                      {redistr.before.demand_coverage_pct}% →{' '}
                      <span style={{ color: 'var(--green)' }}>
                        {redistr.after.demand_coverage_pct}%
                      </span>
                    </b>
                  </div>
                  <div className="directive-row">
                    <span style={{ color: 'var(--muted)' }}>Redistribution Distance / Cost</span>
                    <b>
                      {redistr.after.total_distance_km} km • {redistr.currency}
                      {redistr.after.total_cost.toLocaleString()}
                    </b>
                  </div>
                </div>

                {(redistr.transfers || []).length > 0 && (
                  <div className="transfer-list">
                    {redistr.transfers.slice(0, 5).map((t, i) => (
                      <div key={i} className="transfer-row">
                        <span>
                          {t.from_name} → <b>{t.to_name}</b>
                        </span>
                        <span style={{ color: 'var(--accent)', whiteSpace: 'nowrap' }}>
                          +{t.drivers_moved} ({t.distance_km}km)
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Top Surge Hotspots + Dispatch Nudge */}
            <div className="card">
              <h3 className="card-title">
                <span>Top Surge Hotspots</span>
                <span>{Object.keys(dispatchedZones).length} Dispatched</span>
              </h3>
              <div className="hotspot-list">
                {(summary?.top_surge_zones || []).map((z) => {
                  const isDispatched = Boolean(dispatchedZones[z.zone_id])
                  return (
                    <div
                      key={z.zone_id}
                      className={`hotspot-item ${selectedZoneId === z.zone_id ? 'selected' : ''}`}
                      onClick={() => selectAndFocusZone(z.zone_id)}
                    >
                      <div className="hotspot-top">
                        <div className="hotspot-name">
                          #{z.zone_id} {z.zone_name}
                        </div>
                        <div className="hotspot-surge" style={{ flexShrink: 0 }}>
                          <div
                            style={{
                              fontWeight: 800,
                              fontSize: 14,
                              color: getSurgeColor(z.point_surge),
                              whiteSpace: 'nowrap',
                            }}
                          >
                            {z.point_surge.toFixed(2)}x
                          </div>
                          <div style={{ fontSize: 10.5, color: 'var(--muted)', whiteSpace: 'nowrap' }}>
                            {Number(z.interval_low || 1.0).toFixed(2)}–
                            {Number(z.interval_high || z.p90_surge).toFixed(2)}x
                          </div>
                        </div>
                      </div>
                      <div className="hotspot-bottom">
                        <div
                          className="hotspot-sub"
                          style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'nowrap' }}
                        >
                          <span className={`ops-badge ops-${z.ops_action || 'NORMAL'}`}>
                            {z.ops_action || 'NORMAL'}
                          </span>
                          <span style={{ whiteSpace: 'nowrap', color: '#cbd5e1', fontWeight: 600 }}>
                            +{z.estimated_driver_deficit ?? 0} cap
                          </span>
                        </div>
                        <button
                          className={`nudge-btn ${isDispatched ? 'dispatched' : ''}`}
                          onClick={(e) => {
                            e.stopPropagation()
                            toggleDispatch(z.zone_id)
                          }}
                        >
                          {isDispatched ? 'Dispatched ✓' : 'Dispatch'}
                        </button>
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          </aside>
        </main>
      )}
    </div>
  )
}
