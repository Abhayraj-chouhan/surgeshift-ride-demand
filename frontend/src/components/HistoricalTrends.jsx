import React, { useState } from 'react'

function DualLineChart({ data, xKey, lineA, lineB, labelA, labelB, colorA, colorB, yUnit = '' }) {
  const [hoverIdx, setHoverIdx] = useState(null)
  if (!data || data.length === 0) return <div className="chart-empty">Loading trend...</div>

  const W = 520
  const H = 195
  const PAD_L = 44
  const PAD_R = 16
  const PAD_T = 18
  const PAD_B = 26
  const plotW = W - PAD_L - PAD_R
  const plotH = H - PAD_T - PAD_B

  const maxV = Math.max(
    10,
    ...data.flatMap((d) => [Number(d[lineA] || 0), Number(d[lineB] || 0)])
  )
  const yMax = Math.ceil((maxV * 1.12) / 10) * 10

  const xAt = (i) => (data.length > 1 ? PAD_L + (i / (data.length - 1)) * plotW : PAD_L)
  const yAt = (v) => PAD_T + plotH - (Math.max(0, v) / Math.max(1, yMax)) * plotH

  const ptsA = data.map((d, i) => `${xAt(i).toFixed(1)},${yAt(d[lineA]).toFixed(1)}`).join(' ')
  const ptsB = data.map((d, i) => `${xAt(i).toFixed(1)},${yAt(d[lineB]).toFixed(1)}`).join(' ')
  const colW = plotW / Math.max(1, data.length - 1)
  const hovered = hoverIdx != null ? data[hoverIdx] : null

  return (
    <div style={{ position: 'relative' }}>
      {hovered && (
        <div className="chart-hover-bar">
          <b>{hovered[xKey]}</b>
          <span style={{ color: colorA }}>
            {labelA}: <b>{hovered[lineA]}{yUnit}</b>
          </span>
          <span style={{ color: colorB }}>
            {labelB}: <b>{hovered[lineB]}{yUnit}</b>
          </span>
        </div>
      )}
      <svg
        viewBox={`0 0 ${W} ${H}`}
        style={{ width: '100%', height: 195 }}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {[0, Math.round(yMax / 2), yMax].map((val) => {
          const y = yAt(val)
          return (
            <g key={val}>
              <line x1={PAD_L} y1={y} x2={PAD_L + plotW} y2={y} stroke="#1e293b" strokeDasharray="3 3" />
              <text x={PAD_L - 6} y={y + 3} textAnchor="end" fill="#64748b" fontSize="10">
                {val}
              </text>
            </g>
          )
        })}
        <polyline fill="none" stroke={colorB} strokeWidth="1.9" strokeDasharray="4 3" points={ptsB} />
        <polyline fill="none" stroke={colorA} strokeWidth="2.3" points={ptsA} />
        {data.map((d, i) => {
          const showLbl = i === 0 || i === Math.floor(data.length / 4) || i === Math.floor(data.length / 2) || i === Math.floor((3 * data.length) / 4) || i === data.length - 1
          return (
            <g key={i}>
              {showLbl && (
                <text x={xAt(i)} y={H - 6} textAnchor="middle" fill="#64748b" fontSize="9.5">
                  {d[xKey]}
                </text>
              )}
              <rect
                x={xAt(i) - colW / 2}
                y={PAD_T}
                width={colW}
                height={plotH}
                fill="transparent"
                onMouseEnter={() => setHoverIdx(i)}
              />
            </g>
          )
        })}
        {hoverIdx != null && (
          <line
            x1={xAt(hoverIdx)}
            y1={PAD_T}
            x2={xAt(hoverIdx)}
            y2={PAD_T + plotH}
            stroke="#94a3b8"
            strokeDasharray="2 2"
          />
        )}
      </svg>
    </div>
  )
}

export default function HistoricalTrends({ history, loading }) {
  if (loading || !history) {
    return (
      <div className="ml-workbench">
        <div className="card">Loading Historical Trend Analysis...</div>
      </div>
    )
  }

  const { zone_id, zone_name, data_mode, hourly_trends, weekday_vs_weekend, ward_history, peak_hours, patterns } = history

  return (
    <div className="ml-workbench">
      <div className="ml-grid">
        {/* 1. Peak-Hour Analysis & Historical Surge Patterns */}
        <div className="card" style={{ gridColumn: '1 / -1' }}>
          <h3 className="card-title">
            <span>
              Historical Trend Analysis — #{zone_id} {zone_name}
            </span>
            <span className="ops-badge ops-NORMAL">
              {patterns?.window_label || data_mode}
            </span>
          </h3>

          <div className="ml-kpi-row">
            <div className="metric-box">
              <div className="m-label">Weekend vs. Weekday Demand</div>
              <div
                className="m-value"
                style={{
                  fontSize: 18,
                  color: patterns.weekend_vs_weekday_pct >= 0 ? '#38bdf8' : '#fb923c',
                }}
              >
                {patterns.weekend_vs_weekday_pct >= 0 ? '+' : ''}
                {patterns.weekend_vs_weekday_pct}%
              </div>
            </div>
            <div className="metric-box">
              <div className="m-label">Elevated Surge Frequency (≥1.25x)</div>
              <div className="m-value" style={{ fontSize: 18, color: '#fbbf24' }}>
                {patterns.high_surge_freq_pct}% of hrs
              </div>
            </div>
            <div className="metric-box">
              <div className="m-label">Peak Historical Surge</div>
              <div className="m-value" style={{ fontSize: 18, color: '#f87171' }}>
                {patterns.peak_observed_surge.toFixed(2)}x
              </div>
            </div>
            <div className="metric-box">
              <div className="m-label">Top Peak Hour</div>
              <div className="m-value" style={{ fontSize: 18 }}>
                {peak_hours?.[0]?.hour || '—'} ({peak_hours?.[0]?.avg_demand || 0}/hr)
              </div>
            </div>
          </div>
        </div>

        {/* 2. Hourly Demand Trends (Ward vs City Mean) */}
        <div className="card">
          <h3 className="card-title">
            <span>Hourly Demand Trends (00:00–23:00)</span>
            <span style={{ fontSize: 11, display: 'flex', gap: 10 }}>
              <span style={{ color: '#38bdf8' }}>— Ward Mean</span>
              <span style={{ color: '#94a3b8' }}>-- City Mean</span>
            </span>
          </h3>
          <DualLineChart
            data={hourly_trends}
            xKey="label"
            lineA="ward_mean_demand"
            lineB="city_mean_demand"
            labelA={zone_name}
            labelB="City Avg"
            colorA="#38bdf8"
            colorB="#94a3b8"
            yUnit=" rides/hr"
          />
        </div>

        {/* 3. Weekday vs Weekend Comparison */}
        <div className="card">
          <h3 className="card-title">
            <span>Weekday vs. Weekend Comparison</span>
            <span style={{ fontSize: 11, display: 'flex', gap: 10 }}>
              <span style={{ color: '#10b981' }}>— Weekday</span>
              <span style={{ color: '#f97316' }}>-- Weekend</span>
            </span>
          </h3>
          <DualLineChart
            data={weekday_vs_weekend}
            xKey="label"
            lineA="weekday_demand"
            lineB="weekend_demand"
            labelA="Weekday"
            labelB="Weekend"
            colorA="#10b981"
            colorB="#f97316"
            yUnit=" rides/hr"
          />
        </div>

        {/* 4. Ward-Wise 48-Hour Demand History */}
        <div className="card">
          <h3 className="card-title">
            <span>Ward-Wise Demand History (48-Hour Window)</span>
            <span style={{ fontSize: 11, display: 'flex', gap: 10 }}>
              <span style={{ color: '#38bdf8' }}>— Actual/Est</span>
              <span style={{ color: '#64748b' }}>-- Baseline</span>
            </span>
          </h3>
          <DualLineChart
            data={ward_history}
            xKey="timestamp"
            lineA="demand"
            lineB="baseline"
            labelA="Demand"
            labelB="Baseline"
            colorA="#38bdf8"
            colorB="#64748b"
            yUnit=" rides/hr"
          />
        </div>

        {/* 5. Peak-Hour Analysis Table */}
        <div className="card">
          <h3 className="card-title">
            <span>Peak-Hour Analysis (#{zone_id} {zone_name})</span>
          </h3>
          <table className="ml-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Peak Hour</th>
                <th>Avg Demand</th>
                <th>Avg Surge</th>
              </tr>
            </thead>
            <tbody>
              {(peak_hours || []).map((p, i) => (
                <tr key={p.hour}>
                  <td>#{i + 1}</td>
                  <td>
                    <b>{p.hour}</b>
                  </td>
                  <td>{p.avg_demand} rides/hr</td>
                  <td style={{ color: p.avg_surge >= 1.25 ? '#fb923c' : '#34d399', fontWeight: 700 }}>
                    {p.avg_surge.toFixed(2)}x
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="directive-msg" style={{ marginTop: 10 }}>
            {data_mode === 'observed_sep_2026'
              ? 'Computed directly from observed NYC September 22–30, 2026 FHVHV trip records and training baselines.'
              : 'Indore historical profile derived from zero-shot urban diurnal priors & spatial centrality (no raw Indore trip logs).'}
          </div>
        </div>
      </div>
    </div>
  )
}
