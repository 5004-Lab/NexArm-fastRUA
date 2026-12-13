import test from 'node:test'
import assert from 'node:assert/strict'
import { paths, movement, curves, predictionPanels, revisions } from '../src/agentStudy.js'

test('displayed path serialization respects training split and self omission', () => {
  const nodes = ['手法', '情境', '动作', '意图'].map((name, id) => ({ id, name }))
  const edges = ['a', 'b', 'c'].flatMap((code) =>
    ['复核', '处于', '体现', '意图假设'].map((relation, target) => ({
      code,
      relation,
      target,
      split: code === 'b' ? 'validation' : 'train',
    })),
  )
  assert.deepEqual(paths({ nodes, edges }, 'a'), [['c', '手法', '情境', '动作', '意图']])
})

test('timestamps and model error share the same source sequence', () => {
  const times = Array.from({ length: 64 }, (_, i) => 4 + i / 5)
  const xy = times.map((t) => [t / 100, 0])
  const plots = movement({ times, xy })
  assert.equal(plots.length, 4)
  assert.ok(Math.abs(plots[2].lines[0].data[5][1] - 0.01) < 1e-10)
  const result = predictionPanels({ times, xy }, { pred: xy.slice(32), off: xy.slice(32) })
  assert.deepEqual(
    result[3].lines[0].data,
    times.slice(32).map((t) => [t, 0]),
  )
})
test('validation figures wait for a recorded epoch', () => {
  const s = { losses: [{ step: 1, loss: 0.8 }], history: [] }
  assert.equal(curves(s).length, 1)
  const e = { ade: 0.2, fde: 0.3 }
  s.history.push({ epoch: 1, model: e, without: e, still: e })
  assert.deepEqual(curves(s)[2].lines[0].data, [[1, 0.3]])
})

test('live curves before the independent model starts', () => {
  const s = { control: null, history: [], losses: [{ step: 1, loss: 0.1 }] }
  assert.equal(curves(s)[0].lines.length, 1)
})
test('vocabulary evolves in order within one partition', () => {
  const rows = ['a', 'b', 'c', 'd'].map((code, i) => ({
    code,
    split: i === 1 ? 'validation' : 'train',
    revision: i < 3 ? 'I' : 'II',
    concept: { scene: 'test', move: code, intent: i === 3 ? 'other' : 'unknown' },
  }))
  const r = revisions(rows, 'train')
  assert.deepEqual(r[0].codes, ['a', 'c'])
  assert.deepEqual(
    r.map((v) => v.sizes),
    [
      [1, 2, 1],
      [1, 3, 2],
    ],
  )
})

import { transition, spatial, contrasts } from '../src/topology.js'
test('occupancy conserves time and transition rows normalize jointly across windows', () => {
  const row = {
    xy: [
      [0, 1],
      [0.3, 0.1],
      [0.5, 0],
    ],
    motion: { dt: [0.2, 0.7], transitions: Array.from({ length: 4 }, () => [1, 0, 3, 0]) },
  }
  assert.ok(
    Math.abs(
      spatial(row)
        .values.flat()
        .reduce((a, b) => a + b, 0) - 0.9,
    ) < 1e-9,
  )
  for (const x of transition([row, row]).values) assert.deepEqual(x, [0.25, 0, 0.75, 0])
})
test('technique comparisons use only represented validation windows', () => {
  const rows = ['x', 'y', 'z'].map((label, i) => ({ code: i, decision: { label } }))
  const a = contrasts({ rows }, { rows: [{ code: 2, model: { ade: 0.7 } }] }, 'ade', true)
  assert.deepEqual(a.values, [[0.7]])
  assert.deepEqual(a.y, ['z · 1'])
})
