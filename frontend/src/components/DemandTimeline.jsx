import React, { useMemo, useState } from 'react'
import { getSurgeColor } from './SurgeMap.jsx'

export default function DemandTimeline({ forecast, loading, zoneName }) {
  const [hoverIdx, setHoverIdx] = useState(null)

  const chart = useMemo(() => {
    const series = forecast?.series || []
    if (series.length === 0) return null

    const W = 820
    const H = 165
    const PAD_L = 44
    const PAD_R = 20
    const PAD_T = 16
    const PAD_B = 26
    const plotW = W - PAD_L - PAD_R
    const plotH = H - PAD_T - PAD_B

    const allVals = series.flatMap((d) => [
      d.actual_demand ?? 0,
      d.predicted_demand ?? 0,
      d.naive_demand ?? 0,
      d.p90_demand ?? 0,
      d.baseline_demand ?? 0,
    ])
    const rawMax = Math.max(...allVals, 10)
    const yMax = Math.ceil((rawMax * 1.12) / 10) * 10
    const yMin = 0

    const xAt = (i) =>
      series.length > 1 ? PAD_L + (i / (series.length - 1)) * plotW : PAD_L + plotW / 2
    const yAt = (v) =>
      PAD_T + plotH - ((Math.max(yMin, v) - yMin) / Math.max(1, yMax - yMin)) * plotH

    const nowIdx = series.findIndex((d) => d.offset_h === 0)
    const nowX = nowIdx >= 0 ? xAt(nowIdx) : PAD_L

    const predPts = series.map((d, i) => `${xAt(i).toFixed(1)},${yAt(d.predicted_demand).toFixed(1)}`).join(' ')
    const naivePts = series
      .filter((d) => d.naive_demand != null)
      .map((d) => {
        const origIdx = series.indexOf(d)
        return `${xAt(origIdx).toFixed(1)},${yAt(d.naive_demand).toFixed(1)}`
      })
      .join(' ')
    const basePts = series.map((d, i) => `${xAt(i).toFixed(1)},${yAt(d.baseline_demand).toFixed(1)}`).join(' ')
    const actualSeries = series
      .map((d, i) => ({ d, i }))
      .filter(({ d }) => d.actual_demand != null)
    const actualPts = actualSeries
      .map(({ d, i }) => `${xAt(i).toFixed(1)},${yAt(d.actual_demand).toFixed(1)}`)
      .join(' ')

    // P90 tail-risk band from Now (offset 0) through +6h
    const fStart = Math.max(0, nowIdx)
    const fSlice = series.slice(fStart).map((d, k) => ({ d, i: fStart + k }))
    const p90Poly =
      fSlice.length > 1
        ? [
            ...fSlice.map(({ d, i }) => `${xAt(i).toFixed(1)},${yAt(d.p90_demand).toFixed(1)}`),
            ...[...fSlice]
              .reverse()
              .map(({ d, i }) => `${xAt(i).toFixed(1)},${yAt(d.predicted_demand).toFixed(1)}`),
          ].join(' ')
        : ''

    const yTicks = [0, Math.round(yMax / 2), yMax]
    const colW = plotW / Math.max(1, series.length - 1)

    return {
      W,
      H,
      PAD_L,
      PAD_R,
      PAD_T,
      PAD_B,
      plotW,
      plotH,
      yMax,
      xAt,
      yAt,
      nowIdx,
      nowX,
      predPts,
      naivePts,
      basePts,
      actualPts,
      p90Poly,
      yTicks,
      colW,
      series,
    }
  }, [forecast])

  const horizons = forecast?.horizons
  const accuracy = forecast?.accuracy
  const hovered =
    chart && hoverIdx != null && chart.series[hoverIdx] ? chart.series[hoverIdx] : null

  const isIndore = forecast?.city === 'indore'

  return (
    <div className="timeline-panel">
      <div className="timeline-header">
        <div className="timeline-title-group">
          <span className="timeline-title">
            {isIndore
              ? 'Zero-Shot Spatial Simulation (NYC-Trained LightGBM)'
              : 'Demand Forecasting Timeline (NYC Holdout)'}
          </span>
          {zoneName && (
            <span className="timeline-zone-pill">
              #{forecast?.zone_id} {zoneName}
            </span>
          )}
          {accuracy && (
            <span className="timeline-acc-pill">
              {forecast?.has_ground_truth_actuals ? 'Sep Observed' : 'Zero-Shot Proxy'} • 12h MAE:{' '}
              <b>{accuracy.mae_rides}</b> rides/hr ({accuracy.mape_pct}% MAPE)
            </span>
          )}
        </div>

        <div className="timeline-legend">
          <span>
            <i className="leg-line" style={{ background: '#10b981' }} />
            Actual{forecast?.has_ground_truth_actuals ? '' : ' (Proxy)'}
          </span>
          <span>
            <i className="leg-line" style={{ background: '#38bdf8' }} />
            LightGBM
          </span>
          <span>
            <i className="leg-line" style={{ background: '#a78bfa', borderTop: '1px dashed #a78bfa' }} />
            Naive (lag_1h)
          </span>
          <span>
            <i className="leg-swatch" style={{ background: 'rgba(249, 115, 22, 0.38)' }} />
            P90 Band
          </span>
          <span>
            <i className="leg-line leg-dashed" />
            Baseline
          </span>
        </div>
      </div>

      <div className="timeline-body">
        <div className="horizon-cards">
          <div className="h-card">
            <div className="h-label">Current Demand ({horizons?.current?.label || 'Now'})</div>
            <div className="h-val">
              {horizons ? `${Math.round(horizons.current.demand)} rides/hr` : '—'}
            </div>
            <div className="h-sub">
              Pred: {horizons ? `${Math.round(horizons.current.predicted_demand)}/hr` : '—'} •{' '}
              <span style={{ color: horizons ? getSurgeColor(horizons.current.surge) : undefined }}>
                {horizons ? `${horizons.current.surge.toFixed(2)}x` : '—'}
              </span>
            </div>
          </div>

          <div className="h-card">
            <div className="h-label">Next 1-Hour (+1h)</div>
            <div className="h-val" style={{ color: '#38bdf8' }}>
              {horizons ? `${Math.round(horizons.next_1h.demand)} rides/hr` : '—'}
            </div>
            <div className="h-sub">
              P90: {horizons ? `${Math.round(horizons.next_1h.p90_demand)}/hr` : '—'} •{' '}
              <span style={{ color: horizons ? getSurgeColor(horizons.next_1h.surge) : undefined }}>
                {horizons ? `${horizons.next_1h.surge.toFixed(2)}x` : '—'}
              </span>
            </div>
          </div>

          <div className="h-card">
            <div className="h-label">Next 3-Hour (+3h)</div>
            <div className="h-val" style={{ color: '#38bdf8' }}>
              {horizons ? `${Math.round(horizons.next_3h.demand)} rides/hr` : '—'}
            </div>
            <div className="h-sub">
              P90: {horizons ? `${Math.round(horizons.next_3h.p90_demand)}/hr` : '—'} •{' '}
              <span style={{ color: horizons ? getSurgeColor(horizons.next_3h.surge) : undefined }}>
                {horizons ? `${horizons.next_3h.surge.toFixed(2)}x` : '—'}
              </span>
            </div>
          </div>

          <div className="h-card">
            <div className="h-label">Next 6-Hour (+6h)</div>
            <div className="h-val" style={{ color: '#38bdf8' }}>
              {horizons ? `${Math.round(horizons.next_6h.demand)} rides/hr` : '—'}
            </div>
            <div className="h-sub">
              P90: {horizons ? `${Math.round(horizons.next_6h.p90_demand)}/hr` : '—'} •{' '}
              <span style={{ color: horizons ? getSurgeColor(horizons.next_6h.surge) : undefined }}>
                {horizons ? `${horizons.next_6h.surge.toFixed(2)}x` : '—'}
              </span>
            </div>
          </div>
        </div>

        <div className="chart-wrap">
          {hovered && (
            <div className="chart-hover-bar">
              <span>
                <b>{hovered.label}</b>
              </span>
              {hovered.actual_demand != null && (
                <span style={{ color: '#34d399' }}>
                  Actual: <b>{hovered.actual_demand}</b>/hr
                </span>
              )}
              <span style={{ color: '#38bdf8' }}>
                LightGBM: <b>{hovered.predicted_demand}</b>/hr
              </span>
              {hovered.naive_demand != null && (
                <span style={{ color: '#c4b5fd' }}>
                  Naive: <b>{hovered.naive_demand}</b>/hr
                </span>
              )}
              <span style={{ color: '#fb923c' }}>
                P90: <b>{hovered.p90_demand}</b>/hr
              </span>
              <span style={{ color: '#94a3b8' }}>
                Base: {hovered.baseline_demand}/hr ({hovered.point_surge.toFixed(2)}x)
              </span>
            </div>
          )}

          {chart ? (
            <svg
              viewBox={`0 0 ${chart.W} ${chart.H}`}
              className="timeline-svg"
              onMouseLeave={() => setHoverIdx(null)}
            >
              {/* Forecast horizon shading */}
              <rect
                x={chart.nowX}
                y={chart.PAD_T}
                width={chart.PAD_L + chart.plotW - chart.nowX}
                height={chart.plotH}
                fill="rgba(56, 189, 248, 0.06)"
              />

              {/* Horizontal gridlines */}
              {chart.yTicks.map((val) => {
                const y = chart.yAt(val)
                return (
                  <g key={val}>
                    <line
                      x1={chart.PAD_L}
                      y1={y}
                      x2={chart.PAD_L + chart.plotW}
                      y2={y}
                      stroke="#1e293b"
                      strokeDasharray="3 3"
                    />
                    <text
                      x={chart.PAD_L - 6}
                      y={y + 3}
                      textAnchor="end"
                      fill="#64748b"
                      fontSize="10"
                    >
                      {val}
                    </text>
                  </g>
                )
              })}

              {/* NOW vertical divider */}
              <line
                x1={chart.nowX}
                y1={chart.PAD_T}
                x2={chart.nowX}
                y2={chart.PAD_T + chart.plotH}
                stroke="#475569"
                strokeWidth="1.2"
                strokeDasharray="4 3"
              />
              <text
                x={chart.nowX - 6}
                y={chart.PAD_T + 10}
                textAnchor="end"
                fill="#64748b"
                fontSize="9.5"
                fontWeight="700"
              >
                ACTUAL VS PREDICTED
              </text>
              <text
                x={chart.nowX + 6}
                y={chart.PAD_T + 10}
                textAnchor="start"
                fill="#38bdf8"
                fontSize="9.5"
                fontWeight="700"
              >
                +6H FORECAST
              </text>

              {/* P90 tail-risk shaded area */}
              {chart.p90Poly && (
                <polygon
                  points={chart.p90Poly}
                  fill="rgba(249, 115, 22, 0.22)"
                  stroke="rgba(249, 115, 22, 0.45)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
              )}

              {/* Baseline dotted curve */}
              <polyline
                fill="none"
                stroke="#64748b"
                strokeWidth="1.3"
                strokeDasharray="3 3"
                points={chart.basePts}
              />

              {/* Naive Persistence (lag_1h) dashed comparison line */}
              {chart.naivePts && (
                <polyline
                  fill="none"
                  stroke="#a78bfa"
                  strokeWidth="1.6"
                  strokeDasharray="5 4"
                  points={chart.naivePts}
                />
              )}

              {/* Predicted demand curve */}
              <polyline
                fill="none"
                stroke="#38bdf8"
                strokeWidth="2.3"
                strokeLinejoin="round"
                points={chart.predPts}
              />

              {/* Actual demand curve */}
              {chart.actualPts && (
                <polyline
                  fill="none"
                  stroke="#10b981"
                  strokeWidth="2.3"
                  strokeLinejoin="round"
                  points={chart.actualPts}
                />
              )}

              {/* Key horizon dots: Now, +1h, +3h, +6h */}
              {chart.series.map((d, i) => {
                const showLabel =
                  d.offset_h === -9 ||
                  d.offset_h === -6 ||
                  d.offset_h === -3 ||
                  d.offset_h === 0 ||
                  d.offset_h === 1 ||
                  d.offset_h === 3 ||
                  d.offset_h === 6
                const isMilestone =
                  d.offset_h === 0 || d.offset_h === 1 || d.offset_h === 3 || d.offset_h === 6
                const cx = chart.xAt(i)
                const cyPred = chart.yAt(d.predicted_demand)
                return (
                  <g key={d.offset_h}>
                    {isMilestone && (
                      <circle
                        cx={cx}
                        cy={cyPred}
                        r={hoverIdx === i ? 5.5 : 4}
                        fill="#0b0f17"
                        stroke="#38bdf8"
                        strokeWidth="2.2"
                      />
                    )}
                    {d.actual_demand != null && d.offset_h === 0 && (
                      <circle
                        cx={cx}
                        cy={chart.yAt(d.actual_demand)}
                        r="4"
                        fill="#10b981"
                        stroke="#0b0f17"
                        strokeWidth="1.5"
                      />
                    )}
                    {showLabel && (
                      <text
                        x={cx}
                        y={chart.H - 6}
                        textAnchor="middle"
                        fill={isMilestone ? '#cbd5e1' : '#64748b'}
                        fontSize="10"
                        fontWeight={isMilestone ? '700' : '500'}
                      >
                        {d.offset_h === 0
                          ? `Now (${String(d.hour).padStart(2, '0')}:00)`
                          : d.offset_h > 0
                            ? `+${d.offset_h}h`
                            : `${String(d.hour).padStart(2, '0')}:00`}
                      </text>
                    )}
                  </g>
                )
              })}

              {/* Hover crosshair */}
              {hoverIdx != null && (
                <line
                  x1={chart.xAt(hoverIdx)}
                  y1={chart.PAD_T}
                  x2={chart.xAt(hoverIdx)}
                  y2={chart.PAD_T + chart.plotH}
                  stroke="#94a3b8"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                />
              )}

              {/* Interactive hover columns */}
              {chart.series.map((d, i) => (
                <rect
                  key={`hit-${d.offset_h}`}
                  x={chart.xAt(i) - chart.colW / 2}
                  y={chart.PAD_T}
                  width={chart.colW}
                  height={chart.plotH}
                  fill="transparent"
                  onMouseEnter={() => setHoverIdx(i)}
                />
              ))}
            </svg>
          ) : (
            <div className="chart-empty">
              {loading ? 'Generating multi-horizon forecast...' : 'Select a zone/ward to view timeline'}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
