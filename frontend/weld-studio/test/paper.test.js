import test from 'node:test'
import assert from 'node:assert/strict'
import { layout, series, graduations, channels } from '../src/paper.js'
import { decode } from '../src/spline.js'

test('the reference legend encodes the same method by colour and dash pattern', () => {
  const styles = [4, 0, 3, 1, 2].map((i) => series('data', [], i))
  assert.deepEqual(
    styles.map((s) => s.dash),
    ['', '', '10 5', '12 4 2 4', '3 5'],
  )
  assert.equal(new Set(styles.map((s) => s.color)).size, 5)
})

test('a missing frame breaks the path and is never drawn at the origin', () => {
  const trace = series('image', [
    [2, 3],
    [3, 4],
    [4, null],
    [5, 7],
    [6, 8],
  ])
  const fig = layout({ title: '(a)', lines: [trace] }, 350, 273, true)
  assert.equal((fig.paths[0].path.match(/M/g) || []).length, 2)
  assert.equal(fig.paths[0].pts.length, 4)
  assert.doesNotMatch(fig.paths[0].path, /NaN|Infinity/)
  assert.ok(fig.x.lo > 0 && fig.y.lo > 0)
})

test('paired axes retain shared bounds and scientific multipliers', () => {
  const ticks = graduations(
    [
      series('A', [
        [1, 0],
        [2, 3.6e-5],
      ]),
    ],
    1,
    [-5e-5, 5e-5],
    5,
  )
  assert.equal(ticks.exp, -5)
  assert.equal(ticks.lo, -5e-5)
  assert.ok(ticks.ticks.some((t) => t.label === '0'))
  assert.equal(new Set(ticks.ticks.map((t) => t.label)).size, ticks.ticks.length)
  const p = layout({ lines: [series('dot', [[1, 3]])], bars: [[1, 1, 7]] }, 350, 273, true)
  assert.ok(p.y.hi >= 7 && p.y.lo <= 1)
})

test('motion axes use recorded duration, seam length and degrees', () => {
  const q = [
    [0, 0, 0, 0, 0],
    [1, 0.02, 0.03, Math.PI / 4, 0],
  ]
  const panels = channels([{ name: 'demonstration', style: 0, duration: 8, length: 140, q }])
  assert.deepEqual(panels[0].lines[0].data[1], [8, 140])
  assert.deepEqual(panels[3].lines[0].data[1], [8, 45])
})

test('cubic spline is continuous at boundaries and masks unobserved channels', () => {
  const coeff = Array.from({ length: 32 }, (_, i) => [0.05, i / 31, 0.06, 0, 0])
  const { q, details } = decode(coeff, [true, true, false, false, false])
  assert.equal(q.length, 641)
  assert.deepEqual(q[0], [0, 0, null, null, null])
  assert.deepEqual(q.at(-1), [1, 1, null, null, null])
  for (const { b } of details) assert.ok(Math.abs(b.reduce((a, b) => a + b) - 1) < 1e-10)
  assert.ok(Math.abs(q[320][0] - 0.55) < 1e-9)
})
