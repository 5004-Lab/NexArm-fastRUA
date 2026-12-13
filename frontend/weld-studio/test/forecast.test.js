import test from 'node:test'
import assert from 'node:assert/strict'
import { compare, score } from '../src/forecast.js'
const a = Array.from({ length: 32 }, () => [0, 0])
test('Euclidean errors include the suffix boundary and use nearest-rank p95', () => {
  const b = [...a.slice(1), [3, 4]]
  const d = score(b, a)
  assert.equal(d.ade, 5 / 32)
  assert.equal(d.dtw, 5 / 32)
  assert.equal(d.fde, 5)
  assert.equal(d.frechet, 5)
  assert.equal(d.delta, 5 / 32)
  assert.equal(d.p95, 0)
  assert.equal(score(a.slice(1), a), null)
})
test('compare refuses overlapping sources and incomplete benchmark sets', () => {
  const g = { rows: [{ code: 'a', sha256: 'A', split: 'validation', xy: [...a, ...a] }] }
  const p = { rows: [{ code: 'a', pred: a }] }
  const study = compare(g, p, {})
  assert.equal(study.model.ade, 0)
  assert.equal(study.all.length, 2)
  assert.equal(study.ablations.length, 1)
  assert.equal(compare(g, { rows: [...p.rows, ...p.rows] }, {}), null)
  g.rows.push({ split: 'train', code: 'b', sha256: 'A' })
  assert.equal(compare(g, p, {}), null)
})
