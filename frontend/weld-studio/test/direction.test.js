import test from 'node:test'
import assert from 'node:assert/strict'
import { decode, diagnose } from '../src/direction.js'

const fit = { weights: Array.from({ length: 32 }, () => [-2]) }
const h = {
  id: 'model',
  corpus: 'train',
  scales: [2],
  selected: fit,
  single: fit,
  plain: fit,
  linked: fit,
}
const x = Array.from({ length: 32 }, (_, i) => [i, 2 * i])
test('direction head only reads a finite prefix and suppresses opposite drift', () => {
  const raw = x.map(() => [30, 60])
  const a = decode(h, 'selected', x, raw)
  assert.equal(a.gate, 0)
  assert.deepEqual(a.pred[0], [32, 64])
  assert.equal(decode(h, 'selected', x, a.pred).gate, 0.5)
  assert.equal(
    decode(
      h,
      'selected',
      x.map(() => [0, 0]),
      raw,
    ).gate,
    0,
  )
  assert.throws(() => decode(h, 'selected', x.concat(x), raw))
  assert.throws(() => decode(h, 'selected', x, raw.slice(1)))
})
test('a changed future changes the score without changing the forecast', () => {
  const p = { id: h.id, corpus: h.corpus, rows: [{ code: 'a', pred: x, off: x, independent: x }] }
  const refs = [{ code: 'a', sha256: 'v', xy: x.concat(x) }]
  const a = diagnose(h, refs, p).selected
  refs[0].xy[63] = [200, 200]
  const b = diagnose(h, refs, p).selected
  assert.deepEqual(a.rows[0].pred, b.rows[0].pred)
  assert.notEqual(a.fde, b.fde)
  assert.equal(diagnose({ ...h, id: 'other' }, refs, p), null)
})
