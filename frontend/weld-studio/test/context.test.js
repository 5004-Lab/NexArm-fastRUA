import { test } from 'node:test'
import assert from 'node:assert/strict'
import { directPanels, panels, sameWindow, trackMeasures } from '../src/contextStudy.js'
test('same clip ID cannot join a changed observation or time grid', () => {
  const times = Array.from({ length: 64 }, (_, i) => i * 0.15)
  const r = { code: 'A', times, xy: times.map((t) => [t, -t]) }
  const data = { references: [r] }
  assert.equal(sameWindow(data, r), 0)
  assert.equal(sameWindow(data, { ...r, times: times.map((v) => v + 0.2) }), -1)
  assert.equal(sameWindow(data, { ...r, xy: times.map((t) => [t, t]) }), -1)
  const pred = r.xy.slice(32)
  assert.equal(trackMeasures(r, pred).length, 1)
  assert.equal(trackMeasures(r, pred).ade, 0)
  const hold = pred.map(() => r.xy[31])
  const d = directPanels(r, { none: [hold], trend: [pred], multiscale: [pred] }, 0)
  assert.deepEqual(d[0].domain, d[2].domain)
  assert.deepEqual(d[0].limits, d[2].limits)
  const fig = panels(r, pred, hold, 'hold', 'observed')
  assert.deepEqual(fig[1].lines[3].data[1], [times[32], times[32]])
  assert.equal(fig[3].lines[1].data.length, 32)
})
