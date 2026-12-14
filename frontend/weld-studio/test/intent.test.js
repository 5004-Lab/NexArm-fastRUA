import test from 'node:test'
import assert from 'node:assert/strict'
import { disjoint, direction, gallery, orderCases } from '../src/intentStudy.js'
import { layout } from '../src/paper.js'
const r = {
  xy: Array.from({ length: 64 }, (_, i) => [i / 64, 1 - i / 64]),
  times: Array.from({ length: 64 }, (_, i) => i),
  code: 'trial',
  width: 640,
  height: 640,
}
const x = r.xy.slice(32)
test('feedback resets do not add motion to plotted lines', () => {
  const a = disjoint(r, x, 4, 2)
  assert.equal(a.filter((v) => v === null).length, 7)
  assert.deepEqual(a[6], [35 / 64, 35 / 64])
  assert.equal(disjoint(r, x, 32, 1).length, 33)
  const byWindow = { intent: { xy: [x] }, prior: { xy: [x] } }
  const d = { references: [r], 4: { byWindow } }
  const [chart] = gallery(d, [0], 4, 'prior', 'reference')
  assert.deepEqual(chart.lines[3].data[0], [0, 0])
  assert.deepEqual(chart.lines[3].data.at(-1), [0.5, 0.5])
  assert.equal(orderCases(d, 4, 'prior', 'gain')[0].gain, 0)
  assert.ok(layout(chart, 450, 350, true))
})
test('comparing direction uses the last known point or the predicted knot', () => {
  const y = x.map(([a, b]) => [a - 0.2, b])
  assert.ok(direction(r, y, 4, 1).gap > 90)
  assert.ok(direction(r, y, 32, 1).gap < 0.01)
})
