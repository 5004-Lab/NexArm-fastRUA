import test from 'node:test'
import assert from 'node:assert/strict'
import katex from 'katex'
import { sections } from '../src/methodBank.js'
import { batchRow, standardizer, measured, evaluate } from '../src/studyMetrics.js'

test('methodology lives in module introductions and nine steps are result-only', () => {
  assert.equal(Object.keys(sections).length, 15)
  assert.equal(Object.values(sections).filter((v) => v.length === 1).length, 9)
  for (const [id, s] of Object.entries(sections)) {
    assert.doesNotMatch(s[0], /复核|定位|溯源|建图|对齐/)
    if (!['overview', 'dataset', 'perception', 'discovery', 'generation'].includes(id)) continue
    assert.equal(s[4].length, 4)
    assert.ok(katex.renderToString(s[5]).includes('katex'))
  }
})
test('features ignore missing values; intersect only actual utterances', () => {
  const stats = standardizer([{ features: { advance: 1 } }, { features: { advance: 3 } }])
  const row = batchRow({ features: { advance: 4, dwell: 0 }, start: 4, end: 7 }, stats, {
    document: [
      { start: 1, end: 4 },
      { start: 3, end: 5 },
      { start: 7, end: 8 },
    ],
  })
  assert.deepEqual(row.z, [2, 0, 0, 0])
  assert.deepEqual(row.mask, [1, 0, 0, 1])
  assert.equal(row.records.length, 1)
})
test('evaluation does not fit validation inputs or rejected samples', () => {
  const rows = ['train', 'train', 'validation', 'excluded'].map((split, i) => ({
    split,
    x: [
      [0, 0],
      [i, 1],
    ],
    features: { advance: i },
    y: i % 2,
    video: i,
  }))
  const d = { rows, steps: 2, classes: ['a', 'b'] }
  const a = evaluate(d)
  rows[2].features.advance = 500
  assert.deepEqual(
    a.models.map((m) => m.loss),
    evaluate(d).models.map((m) => m.loss),
  )
  assert.equal(a.stats[0].mu, 0.5)
  assert.equal(a.models.length, 4)
})
test('robot CSV accepts the template header, rejects missing points and duplicate clocks', () => {
  const s =
    '\uFEFF"t_s","ref_x_mm","ref_y_mm","ref_z_mm","tcp_x_mm","tcp_y_mm","tcp_z_mm"\r\n0,0,0,0,0,0,0\r\n'
  assert.equal(measured(s + '1,0,0,0,3,4,0').ade, 2.5)
  assert.throws(() => measured(s + '0,0,0,0,3,4,0'))
  assert.throws(() => measured(s + '1,0,0,0,3,"",0'))
})

test('classification agreement counts each validation segment once', () => {
  const rows = ['t', 'a', 'b', 'b', 'b'].map((video, i) => ({
    video,
    split: i ? 'validation' : 'train',
    x: [
      [0, 0],
      [1, 0],
    ],
    y: i === 1 ? 1 : 0,
  }))
  const { models } = evaluate({ rows, steps: 2, classes: ['a', 'b'] })
  assert.equal(models[0].count, 3)
  assert.equal(models[0].agreement, 0.75)
  for (const model of models) assert.equal(model.agreement, model.count / 4)
})
