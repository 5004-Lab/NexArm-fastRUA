import test from 'node:test'
import assert from 'node:assert/strict'
import { arms, metrics, summarise, compare, validStudy, exportRows } from '../src/retrieval.js'

function fixture() {
  const seeds = [17, 29]
  return {
    schema: 'retrieval-v2',
    replay: { windows: 18 },
    seeds,
    validation: 3,
    epochs: 1,
    finished: 1,
    references: ['a', 'a', 'b'].map((source, code) => ({ source, code })),
    runs: Object.keys(arms)
      .flatMap((arm, i) =>
        seeds.map((seed) => ({
          seed,
          arm,
          losses: [0],
          rows: [2, 2, 8].map((value, code) => {
            const errors = Object.fromEntries(
              Object.keys(metrics).map((k) => [k, value + i + (seed === 17 ? 0 : 2)]),
            )
            return {
              code,
              metrics: errors,
              masked: errors,
              pathOnly: errors,
              guideOnly: errors,
              pred: Array(32),
              retrieved: Array(arm === 'none' ? 0 : 3),
            }
          }),
        })),
      )
      .reverse(),
  }
}
test('source means weight original videos equally and pair arms by seed', () => {
  const d = validStudy(fixture(), 'v2')
  const s = summarise(d)
  assert.deepEqual(s.real.ade.values, [4, 6])
  assert.equal(s.real.ade.avg, 5)
  assert.equal(s.real.ade.sd, Math.sqrt(2))
  assert.equal(summarise(d, true).real.ade.avg, 6)
  assert.equal(compare(s.real.ade, s.none.ade).wins, 2)
  assert.equal(exportRows(d).length, 19)
  assert.equal(summarise(d, false, 'pathOnly').real.ade.avg, 5)
  delete d.runs.find((r) => r.arm === 'real').rows[0].guideOnly
  assert.throws(() => validStudy(d, 'v2'))
})
test('never pool an incomplete split or compare mismatched windows', () => {
  const d = fixture()
  assert.throws(() => validStudy(d, 'v1'))
  d.runs[0].rows.reverse()
  assert.throws(() => validStudy(d, 'v2'))
  d.runs.pop()
  assert.throws(() => validStudy(d, 'v2'))
})
