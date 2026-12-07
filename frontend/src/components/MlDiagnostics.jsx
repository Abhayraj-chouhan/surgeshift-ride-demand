import React from 'react'

function CalibrationChart({ bins }) {
  if (!bins || bins.length === 0) {
    return <div className="chart-empty">Loading calibration curve...</div>
  }

  const W = 480
  const H = 205
  const PAD_L = 44
  const PAD_R = 18
  const PAD_T = 18
  const PAD_B = 30
  const plotW = W - PAD_L - PAD_R
  const plotH = H - PAD_T - PAD_B

  const maxV = Math.max(
    1.8,
    ...bins.flatMap((b) => [b.mean_pred, b.mean_actual, b.mean_p90_pred])
  )
  const minV = 0.4
  const xAt = (v) => PAD_L + ((v - minV) / (maxV - minV)) * plotW
  const yAt = (v) => PAD_T + plotH - ((v - minV) / (maxV - minV)) * plotH

  const diagPts = `${xAt(minV)},${yAt(minV)} ${xAt(maxV)},${yAt(maxV)}`
  const actualPts = bins
    .map((b) => `${xAt(b.mean_pred).toFixed(1)},${yAt(b.mean_actual).toFixed(1)}`)
    .join(' ')
  const p90Pts = bins
    .map((b) => `${xAt(b.mean_pred).toFixed(1)},${yAt(b.mean_p90_pred).toFixed(1)}`)
    .join(' ')

  const ticks = [0.5, 1.0, 1.5, Math.round(maxV * 10) / 10]

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 205 }}>
      {ticks.map((t) => (
        <g key={t}>
          <line
            x1={PAD_L}
            y1={yAt(t)}
            x2={PAD_L + plotW}
            y2={yAt(t)}
            stroke="#1e293b"
            strokeDasharray="3 3"
          />
          <text x={PAD_L - 6} y={yAt(t) + 3} textAnchor="end" fill="#64748b" fontSize="10">
            {t.toFixed(1)}x
          </text>
          <text x={xAt(t)} y={H - 8} textAnchor="middle" fill="#64748b" fontSize="10">
            {t.toFixed(1)}x
          </text>
        </g>
      ))}
      <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={PAD_T + plotH} stroke="#334155" />
      <line x1={PAD_L} y1={PAD_T + plotH} x2={PAD_L + plotW} y2={PAD_T + plotH} stroke="#334155" />
      <polyline fill="none" stroke="#475569" strokeWidth="1.2" strokeDasharray="4 4" points={diagPts} />
      <polyline fill="none" stroke="#f97316" strokeWidth="2" strokeDasharray="3 3" points={p90Pts} />
      <polyline fill="none" stroke="#38bdf8" strokeWidth="2.4" points={actualPts} />
      {bins.map((b) => (
        <g key={b.bin_idx}>
          <circle
            cx={xAt(b.mean_pred)}
            cy={yAt(b.mean_actual)}
            r="3.8"
            fill="#38bdf8"
            stroke="#0b0f17"
            strokeWidth="1.4"
          />
          <circle cx={xAt(b.mean_pred)} cy={yAt(b.mean_p90_pred)} r="3" fill="#f97316" />
        </g>
      ))}
      <text x={PAD_L + 8} y={PAD_T + 12} fill="#64748b" fontSize="10">
        Dashed Gray: Ideal y=x | Cyan: Observed Mean | Orange: P90 Upper Quantile
      </text>
    </svg>
  )
}

function DomainHistogram({ title, nycHist, indoreHist }) {
  if (!nycHist || nycHist.length === 0) return null
  const W = 440
  const H = 165
  const PAD_L = 34
  const PAD_R = 12
  const PAD_T = 16
  const PAD_B = 24
  const plotW = W - PAD_L - PAD_R
  const plotH = H - PAD_T - PAD_B

  const maxPct = Math.max(10, ...nycHist.map((b) => b.pct), ...indoreHist.map((b) => b.pct))
  const n = nycHist.length
  const groupW = plotW / n
  const barW = Math.max(4, groupW * 0.36)

  return (
    <div>
      <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6, color: '#cbd5e1' }}>
        {title}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 165 }}>
        {[0, Math.round(maxPct / 2), Math.round(maxPct)].map((pct) => {
          const y = PAD_T + plotH - (pct / maxPct) * plotH
          return (
            <g key={pct}>
              <line x1={PAD_L} y1={y} x2={PAD_L + plotW} y2={y} stroke="#1e293b" strokeDasharray="3 3" />
              <text x={PAD_L - 5} y={y + 3} textAnchor="end" fill="#64748b" fontSize="9.5">
                {pct}%
              </text>
            </g>
          )
        })}
        {nycHist.map((b, i) => {
          const gx = PAD_L + i * groupW
          const hNyc = (b.pct / maxPct) * plotH
          const indPct = indoreHist[i]?.pct || 0
          const hInd = (indPct / maxPct) * plotH
          return (
            <g key={i}>
              <rect
                x={gx + groupW * 0.12}
                y={PAD_T + plotH - hNyc}
                width={barW}
                height={hNyc}
                rx="2"
                fill="rgba(56, 189, 248, 0.78)"
              />
              <rect
                x={gx + groupW * 0.12 + barW + 2}
                y={PAD_T + plotH - hInd}
                width={barW}
                height={hInd}
                rx="2"
                fill="rgba(249, 115, 22, 0.82)"
              />
              {i % 2 === 0 && (
                <text x={gx + groupW * 0.5} y={H - 6} textAnchor="middle" fill="#64748b" fontSize="9.5">
                  {b.label}
                </text>
              )}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

export default function MlDiagnostics({ diagnostics }) {
  if (!diagnostics) {
    return (
      <div className="ml-workbench">
        <div className="card">Loading Model Performance &amp; Zero-Shot Diagnostics...</div>
      </div>
    )
  }

  const { architecture, metrics, calibration, domain_alignment, indore_zero_shot_eval } = diagnostics
  const topFeats = metrics?.top_features || []
  const maxGain = Math.max(1, ...topFeats.map((f) => f.pct_gain))
  const nycStats = domain_alignment?.city_stats?.nyc
  const indStats = domain_alignment?.city_stats?.indore
  const calInt = metrics?.calibration_interval || {}

  return (
    <div className="ml-workbench">
      <div className="ml-grid">
        {/* 1. NYC Holdout Evaluation: Metric Reference + Baseline Comparison */}
        <div className="card">
          <h3 className="card-title">
            <span>1. NYC Holdout Evaluation (Sep 2026 Ground Truth)</span>
            <span className="ops-badge ops-NORMAL">177,120 UNSEEN ROWS</span>
          </h3>

          <table className="ml-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Purpose</th>
                <th>Naive Baseline</th>
                <th>LightGBM Model</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>
                  <b>MAE</b>
                </td>
                <td style={{ color: 'var(--muted)' }}>Average prediction error</td>
                <td>{metrics.naive.mae.toFixed(4)}</td>
                <td>
                  <b>{metrics.lgbm_point.mae.toFixed(4)}</b>{' '}
                  <span style={{ color: 'var(--green)' }}>
                    (+{metrics.lgbm_point.mae_improvement_pct.toFixed(1)}%)
                  </span>
                </td>
              </tr>
              <tr>
                <td>
                  <b>RMSE (≤5x, 99.87%)</b>
                </td>
                <td style={{ color: 'var(--muted)' }}>Penalizes larger prediction errors</td>
                <td>{metrics.lgbm_point.naive_rmse_standard_regime.toFixed(4)}</td>
                <td>
                  <b>{metrics.lgbm_point.rmse_standard_regime.toFixed(4)}</b>{' '}
                  <span style={{ color: 'var(--green)' }}>
                    (+{metrics.lgbm_point.rmse_standard_improvement_pct.toFixed(1)}%)
                  </span>
                </td>
              </tr>
              <tr>
                <td>
                  <b>RMSE (All Unclipped)</b>
                </td>
                <td style={{ color: 'var(--muted)' }}>Includes 0.13% &gt;5x midnight spikes</td>
                <td>{metrics.naive.rmse.toFixed(4)}</td>
                <td>{metrics.lgbm_point.rmse.toFixed(4)}</td>
              </tr>
              <tr>
                <td>
                  <b>P90 Pinball Loss</b>
                </td>
                <td style={{ color: 'var(--muted)' }}>Evaluates upper-quantile forecasting</td>
                <td>{metrics.naive.p90_pinball.toFixed(4)}</td>
                <td>
                  <b>{metrics.lgbm_p90.p90_pinball.toFixed(4)}</b>{' '}
                  <span style={{ color: 'var(--green)' }}>
                    (+{metrics.lgbm_p90.pinball_improvement_pct.toFixed(1)}%)
                  </span>
                </td>
              </tr>
              <tr>
                <td>
                  <b>R² (Standard ≤5x)</b>
                </td>
                <td style={{ color: 'var(--muted)' }}>Explains variance in predictions</td>
                <td>{metrics.naive.r2_standard_regime?.toFixed(4)}</td>
                <td>
                  <b style={{ color: 'var(--accent)' }}>
                    {metrics.lgbm_point.r2_standard_regime?.toFixed(4)}
                  </b>
                </td>
              </tr>
              <tr>
                <td>
                  <b>R² (All Unclipped)</b>
                </td>
                <td style={{ color: 'var(--muted)' }}>Full variance incl. extreme spikes</td>
                <td>{metrics.naive.r2?.toFixed(4)}</td>
                <td>{metrics.lgbm_point.r2?.toFixed(4)}</td>
              </tr>
            </tbody>
          </table>

          <div className="directive-box" style={{ marginTop: 10 }}>
            <div className="directive-row">
              <span style={{ color: 'var(--muted)' }}>P90 Empirical Coverage (Sep 2026)</span>
              <b style={{ color: '#fb923c' }}>
                {(metrics.lgbm_p90.p90_coverage * 100).toFixed(2)}% (Nominal 90.0%)
              </b>
            </div>
            <div className="directive-row">
              <span style={{ color: 'var(--muted)' }}>Calibrated Prediction Interval [Low, P90]</span>
              <b style={{ color: 'var(--accent)' }}>
                {((calInt.heteroscedastic_sep_coverage || 0.79) * 100).toFixed(1)}% Sep Coverage (Aug k={Number(calInt.heteroscedastic_k_lo || 1.14).toFixed(2)})
              </b>
            </div>
          </div>

          <div
            style={{
              background: 'var(--bg)',
              border: '1px solid var(--border)',
              borderRadius: 10,
              padding: 10,
              marginTop: 10,
            }}
          >
            <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--muted)', marginBottom: 4 }}>
              CALIBRATION RELIABILITY CURVE (PREDICTED VS OBSERVED SURGE BY OCTILE)
            </div>
            <CalibrationChart bins={calibration} />
          </div>
        </div>

        {/* 2. Indore Zero-Shot Evaluation + Architecture & Global Importance */}
        <div className="card">
          <h3 className="card-title">
            <span>2. Indore Zero-Shot Evaluation (No Ground-Truth Logs)</span>
            <span className="ops-badge ops-HEATMAP_NUDGE">ZERO-SHOT TRANSFER</span>
          </h3>

          <div className="directive-msg" style={{ marginBottom: 10 }}>
            {indore_zero_shot_eval?.note ||
              'Indore is deployed zero-shot without historical Indore trip logs; we evaluate spatial monotonicity, domain feature overlap, and calibrated interval dispersion.'}
          </div>

          <table className="ml-table">
            <thead>
              <tr>
                <th>Stress Regime (85 Wards)</th>
                <th>City Mean</th>
                <th>Core/Hub Mean</th>
                <th>Outer Mean</th>
                <th>Max P90</th>
              </tr>
            </thead>
            <tbody>
              {(indore_zero_shot_eval?.regime_tests || []).map((r) => (
                <tr key={r.regime}>
                  <td>{r.regime}</td>
                  <td>{r.mean_surge.toFixed(2)}x</td>
                  <td style={{ color: '#fb923c', fontWeight: 700 }}>{r.core_hub_mean.toFixed(2)}x</td>
                  <td style={{ color: '#34d399' }}>{r.outer_ward_mean.toFixed(2)}x</td>
                  <td>{r.max_p90.toFixed(2)}x</td>
                </tr>
              ))}
            </tbody>
          </table>

          <div className="ml-kpi-row" style={{ marginTop: 12 }}>
            <div className="metric-box">
              <div className="m-label">Raw NYC Trips</div>
              <div className="m-value" style={{ fontSize: 16 }}>
                {(architecture.raw_trips_streamed / 1e6).toFixed(1)}M
              </div>
            </div>
            <div className="metric-box">
              <div className="m-label">Panel Rows</div>
              <div className="m-value" style={{ fontSize: 16 }}>
                {(architecture.panel_rows / 1e6).toFixed(2)}M
              </div>
            </div>
            <div className="metric-box">
              <div className="m-label">Boosters</div>
              <div className="m-value" style={{ fontSize: 16 }}>
                {architecture.point_trees} / {architecture.p90_trees}
              </div>
            </div>
            <div className="metric-box">
              <div className="m-label">Features</div>
              <div className="m-value" style={{ fontSize: 16, color: 'var(--accent)' }}>
                {architecture.feature_count}
              </div>
            </div>
          </div>

          <div style={{ marginTop: 12 }}>
            <div style={{ fontSize: 11, color: 'var(--muted)', marginBottom: 6, fontWeight: 700 }}>
              GLOBAL FEATURE IMPORTANCE (LIGHTGBM POINT GAIN %)
            </div>
            <div className="shap-list">
              {topFeats.slice(0, 8).map((f) => (
                <div key={f.feature} className="shap-row">
                  <span className="shap-fname">{f.feature}</span>
                  <div className="shap-bar-track">
                    <div
                      className="shap-bar-fill pos"
                      style={{
                        width: `${(f.pct_gain / maxGain) * 100}%`,
                        background: 'var(--accent)',
                      }}
                    />
                  </div>
                  <span className="shap-val">{f.pct_gain.toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* 3. Zero-Shot Cross-City Domain Transfer Alignment */}
        <div className="card" style={{ gridColumn: '1 / -1' }}>
          <h3 className="card-title">
            <span>3. Cross-City Spatial Domain Alignment: NYC (246 Zones) → Indore (85 Wards)</span>
            <span style={{ display: 'flex', gap: 12, fontSize: 11 }}>
              <span style={{ color: '#38bdf8' }}>■ NYC Source Domain</span>
              <span style={{ color: '#f97316' }}>■ Indore Target Domain (Zero-Shot)</span>
            </span>
          </h3>

          <div className="ml-transfer-grid">
            <div className="directive-box" style={{ marginTop: 0 }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: 'var(--muted)' }}>
                GRAPH &amp; PRIOR TOPOLOGY COMPARISON
              </div>
              <table className="ml-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>NYC Source</th>
                    <th>Indore Target</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Spatial Polygons</td>
                    <td>{nycStats?.zones}</td>
                    <td>{indStats?.zones}</td>
                  </tr>
                  <tr>
                    <td>Avg Adjacency Degree</td>
                    <td>{nycStats?.avg_graph_degree} neighbors</td>
                    <td>{indStats?.avg_graph_degree} neighbors</td>
                  </tr>
                  <tr>
                    <td>Transit Hub Share</td>
                    <td>{nycStats?.transit_pct}%</td>
                    <td>{indStats?.transit_pct}%</td>
                  </tr>
                  <tr>
                    <td>Commercial Core Share</td>
                    <td>{nycStats?.comm_pct}%</td>
                    <td>{indStats?.comm_pct}%</td>
                  </tr>
                  <tr>
                    <td>CBD Centrality Mean (z)</td>
                    <td>{nycStats?.cbd_mean}</td>
                    <td>{indStats?.cbd_mean}</td>
                  </tr>
                </tbody>
              </table>
              <div style={{ fontSize: 11, color: 'var(--muted)' }}>
                Excluded city-specific leakage cols:{' '}
                <span style={{ color: '#f87171', fontFamily: 'monospace' }}>
                  {architecture.excluded_leakage_cols.join(', ')}
                </span>
              </div>
            </div>

            <div className="directive-box" style={{ marginTop: 0 }}>
              <DomainHistogram
                title="CBD Centrality Z-Score Overlap (cbd_centrality_zscore)"
                nycHist={domain_alignment?.nyc_cbd_hist}
                indoreHist={domain_alignment?.indore_cbd_hist}
              />
            </div>

            <div className="directive-box" style={{ marginTop: 0 }}>
              <DomainHistogram
                title="Polygon Area Z-Score Overlap (area_zscore)"
                nycHist={domain_alignment?.nyc_area_hist}
                indoreHist={domain_alignment?.indore_area_hist}
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
