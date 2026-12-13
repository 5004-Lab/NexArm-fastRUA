import test from 'node:test'
import assert from 'node:assert/strict'
import katex from 'katex'
import { steps } from '../src/methods.js'
import { layout } from '../src/paper.js'
import { align } from '../src/audit.js'
import { evaluate } from '../src/studyMetrics.js'
test('window coverage clips & merges overlapping records without using transcript words', () => {
  const source = {
    windows: [
      { activity: '操作', start: 0, end: 5.25 },
      { activity: '展示', start: 4, end: 7 },
    ],
    transcript: [
      { start: 4.4, end: 4.75 },
      { start: 3, end: 4.5 },
    ],
    captions: [{ start: 11.5, end: 13 }],
  }
  const u = align({ start: 4, end: 12 }, source)
  assert.deepEqual(u[0], [1, 0.75, 0])
  assert.deepEqual(u[1], [0.25, 0, 0])
  assert.deepEqual(u[7], [0, 0, 0.5])
  assert.throws(() => align({ start: 4, end: 4 }, source))
})
test('multimodal comparison does not consume label tokens or fit on validation metadata', () => {
  const rows = ['train', 'train', 'validation'].map((split, i) => ({
    split,
    x: [
      [0, 0],
      [i, 1],
    ],
    features: { advance: i },
    y: i % 2,
    video: i,
    start: 2,
    end: 8,
  }))
  const sources = rows.map((r) => ({ id: r.video, captions: [{ start: 3, end: 6, text: 'triangle' }] }))
  const d = { sources, rows, steps: 2, classes: ['a', 'b'] }
  const a = evaluate(d)
  assert.equal(a.models.length, 5)
  sources[0].captions[0].text = 'zigzag'
  sources[2].captions = []
  assert.deepEqual(evaluate(d).models.at(-1).loss, a.models.at(-1).loss)
})
test('plot axes follow the measured waveform and its path stays open', () => {
  const r = layout(
    {
      lines: [
        {
          name: 'test',
          data: [
            [0, -3],
            [1, 4],
            [2, 1],
          ],
        },
      ],
    },
    460,
    300,
    true,
  )
  assert.ok(r.y.lo <= -3 && r.y.hi >= 4)
  assert.match(r.paths[0].path, /^M[^Z]+$/)
  assert.equal(r.paths[0].pts.length, 3)
})
test('module derivations include the mechanism and two explained equations', () => {
  assert.equal(Object.keys(steps).length, 11)
  for (const s of Object.values(steps)) {
    assert.equal(s.length, 5)
    for (const i of [0, 2, 4]) assert.ok(s[i].length > 1)
    for (const i of [1, 3]) assert.ok(katex.renderToString(s[i]).includes('katex'))
  }
})

test('different filenames cannot hide a repeated source between splits', () => {
  const sources = [
    { id: 1, sha256: 'shared' },
    { id: 2, sha256: 'shared' },
  ]
  const rows = [
    { video: 1, split: 'train' },
    { video: 2, split: 'validation' },
  ]
  assert.match(evaluate({ rows, sources }).issue, /同一原片/)
})
