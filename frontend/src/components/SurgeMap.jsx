import React, { useEffect, useRef } from 'react'
import L from 'leaflet'

export function getSurgeColor(surge) {
  if (surge >= 2.0) return '#dc2626'
  if (surge >= 1.75) return '#ef4444'
  if (surge >= 1.5) return '#f97316'
  if (surge >= 1.3) return '#f59e0b'
  if (surge >= 1.15) return '#84cc16'
  return '#10b981'
}

export default function SurgeMap({
  geojson,
  geojsonCity,
  colorMode,
  dispatchMode,
  selectedZoneId,
  onSelectZone,
  recenterNonce,
  focusTrigger,
}) {
  const containerRef = useRef(null)
  const mapRef = useRef(null)
  const layerRef = useRef(null)
  const lastFittedCityRef = useRef(null)
  const lastRecenterRef = useRef(0)
  const lastFocusNonceRef = useRef(0)

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return

    const map = L.map(containerRef.current, {
      center: [22.7196, 75.8577],
      zoom: 12,
      zoomControl: true,
    })

    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    }).addTo(map)

    mapRef.current = map
    setTimeout(() => map.invalidateSize(), 200)

    const resizeObserver = new ResizeObserver(() => {
      setTimeout(() => map.invalidateSize(), 100)
    })
    resizeObserver.observe(containerRef.current)

    return () => {
      resizeObserver.disconnect()
      map.remove()
      mapRef.current = null
      layerRef.current = null
      lastFittedCityRef.current = null
    }
  }, [])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !geojson || !geojson.features || geojson.features.length === 0) return

    if (layerRef.current) {
      map.removeLayer(layerRef.current)
      layerRef.current = null
    }

    const layer = L.geoJSON(geojson, {
      style: (feature) => {
        const props = feature.properties || {}
        const useAfter = dispatchMode === 'after' && !props.is_dispatched
        const ptVal = useAfter
          ? Number(props.post_point_surge || props.point_surge || 1.0)
          : Number(props.point_surge || 1.0)
        const p90Val = useAfter
          ? Number(props.post_p90_surge || props.p90_surge || 1.0)
          : Number(props.p90_surge || 1.0)
        const val = colorMode === 'p90' ? p90Val : ptVal
        const isSelected = Number(props.zone_id) === Number(selectedZoneId)
        return {
          fillColor: getSurgeColor(val),
          fillOpacity: isSelected ? 0.88 : 0.72,
          color: isSelected ? '#38bdf8' : '#0f172a',
          weight: isSelected ? 3 : 1.1,
          opacity: 1,
        }
      },
      onEachFeature: (feature, featureLayer) => {
        const props = feature.properties || {}
        const useAfter = dispatchMode === 'after' && !props.is_dispatched
        const pt = Number(
          useAfter ? props.post_point_surge ?? props.point_surge : props.point_surge || 1.0
        ).toFixed(2)
        const p90 = Number(
          useAfter ? props.post_p90_surge ?? props.p90_surge : props.p90_surge || 1.0
        ).toFixed(2)
        const intLo = Number(props.interval_low || 1.0).toFixed(2)
        const intHi = Number(props.interval_high || p90).toFixed(2)
        const tier = useAfter ? props.post_risk_tier || props.risk_tier : props.risk_tier || 'Low'
        const defVal = useAfter
          ? props.post_deficit ?? props.estimated_driver_deficit ?? 0
          : props.estimated_driver_deficit ?? 0
        const dispatchedTag = props.is_dispatched
          ? '<span style="color:#34d399;font-weight:700;"> • DISPATCHED</span>'
          : useAfter && props.drivers_received > 0
            ? `<span style="color:#38bdf8;font-weight:700;"> • +${props.drivers_received} ALLOCATED</span>`
            : ''
        featureLayer.bindTooltip(
          `<div style="font-size:12px;">
            <strong>${props.zone_name || 'Zone'}</strong> (#${props.zone_id})${dispatchedTag}<br/>
            Surge: <b>${pt}x</b> &nbsp;|&nbsp; Interval: <b>${intLo}x–${intHi}x</b><br/>
            Risk: <b>${tier}</b> &nbsp;|&nbsp; Shortage: <b>+${defVal}</b>
          </div>`,
          { sticky: true }
        )

        featureLayer.on({
          click: () => onSelectZone(props),
          mouseover: (e) => {
            if (Number(props.zone_id) !== Number(selectedZoneId)) {
              e.target.setStyle({ weight: 2.2, color: '#e2e8f0', fillOpacity: 0.85 })
            }
          },
          mouseout: (e) => {
            layer.resetStyle(e.target)
          },
        })
      },
    }).addTo(map)

    layerRef.current = layer

    const shouldFit =
      lastFittedCityRef.current !== geojsonCity ||
      lastRecenterRef.current !== recenterNonce

    if (shouldFit) {
      const bounds = layer.getBounds()
      if (bounds.isValid()) {
        map.invalidateSize()
        map.fitBounds(bounds, { padding: [28, 28], animate: false })
        lastFittedCityRef.current = geojsonCity
        lastRecenterRef.current = recenterNonce
      }
    }

    if (
      focusTrigger &&
      focusTrigger.nonce &&
      focusTrigger.nonce !== lastFocusNonceRef.current
    ) {
      lastFocusNonceRef.current = focusTrigger.nonce
      layer.eachLayer((fl) => {
        if (Number(fl.feature?.properties?.zone_id) === Number(focusTrigger.zoneId)) {
          const b = fl.getBounds?.()
          if (b && b.isValid()) {
            map.flyToBounds(b, { padding: [95, 95], maxZoom: 14, duration: 0.45 })
          }
        }
      })
    }
  }, [geojson, geojsonCity, colorMode, dispatchMode, selectedZoneId, onSelectZone, recenterNonce, focusTrigger])

  return <div ref={containerRef} className="map-container-new" />
}
