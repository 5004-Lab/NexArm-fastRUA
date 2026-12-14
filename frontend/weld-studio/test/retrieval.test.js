import { stageStats } from '../src/stageStats.js'
import test from 'node:test'
import assert from 'node:assert/strict'
import {
  arms,
  metrics,
  summarise,
  phaseSubsets,
  compare,
  validStudy,
  retrievalAgreement,
  exportRows,
} from '../src/retrieval.js'

test('retrieval agreement pools within the original source before averaging', () => {
  const d = fixture()
  for (const r of d.references) r.rhythm = 'low'
  for (const run of d.runs)
    for (const row of run.rows)
      row.retrieved = [
        { labels: { 节律特征: 'low' }, weight: row.code === 2 ? 0.25 : 0.75 },
        { labels: { 节律特征: 'high' }, weight: row.code === 2 ? 0.75 : 0.25 },
      ]
  assert.equal(retrievalAgreement(d, 'rhythm', 'real'), 50)
})

test('phase report requires one matched rotation run per seed and replayed inputs', () => {
  const d = fixture()
  Object.assign(d, {
    schema: 'teaching-phase-v1',
    freeze: 'set',
    fullLock: 'all',
    pilot: 'pilot',
    partition: 'test',
    paired: Object.fromEntries(
      Object.keys(metrics).map((k) => [k, { noRotation: {}, previous: {} }]),
    ),
    rotationRuns: d.seeds.map((seed) => ({
      seed,
      group: 'no_rotation',
      checkpoint: 'off-' + seed,
    })),
  })
  assert.throws(() => validStudy(d, 'phase'))
  for (const run of d.runs.filter((v) => v.arm === 'real'))
    for (const r of run.rows) {
      r.noRotation = r.previous = r.metrics
      r.comparison = { guide: Array(32), original: Array(32), without: { signal: Array(33) } }
      r.retrieved = Array.from({ length: 3 }, () => ({ phase: { gain: 0.25 } }))
    }
  assert.equal(validStudy(d, 'phase').partition, 'test')
  assert.equal(summarise(d, true, 'noRotation').real.ade.avg, 6)
  const rows = exportRows(d)
  assert.ok(rows.every((r) => r.length === rows[0].length))
  assert.ok(rows[0].includes('noRotation_ade'))
  d.rotationRuns[1].seed = d.rotationRuns[0].seed
  assert.throws(() => validStudy(d, 'phase'))
})

test('phase subsets group by support and reference duration without counting seeds twice', () => {
  const d = fixture()
  for (const r of d.references) r.style = { dwell: r.code / 2 }
  for (const run of d.runs.filter((v) => v.arm === 'real'))
    for (const r of run.rows) {
      r.retrieved = [{ phase: { gain: 1 } }]
      r.style = { dwell: r.code }
      r.noRotation = r.metrics
    }
  const rows = phaseSubsets(d, true)
  assert.deepEqual(
    rows.map((r) => [r.sources, r.count]),
    [
      [2, 3],
      [1, 1],
      [2, 2],
    ],
  )
  assert.equal(rows[0].pred, 1.25)
  assert.deepEqual(rows[0].errors[0], [6, 6])
  assert.equal(phaseSubsets(d, false)[0].pred, 1)
})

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

test('teaching reports require frozen evaluation, split identity and paired results', () => {
  const d = fixture()
  d.schema = 'teaching-v3'
  delete d.replay
  d.partition = 'test'
  d.paired = {}
  assert.throws(() => validStudy(d, 'v3'))
  d.freeze = 'checkpoint-set'
  assert.equal(validStudy(d, 'v3').partition, 'test')
  d.partition = 'train'
  assert.throws(() => validStudy(d, 'v3'))
})

test('stage estimates keep original video weights and require matched controls', () => {
  const d = fixture()
  const seq = (v) => Array(32).fill(v)
  const c = [
    [0.5, 0, 0],
    [0, 0.25, 0],
    [0, 0, 0.25],
  ]
  Object.assign(d, {
    schema: 'teaching-stage-v1',
    freeze: 'fixed',
    fullLock: 'locked',
    pilot: 'prior',
    partition: 'test',
    trainMedian: 0.2,
    stageRuns: d.seeds.map((seed) => ({ seed, checkpoint: 'hash', group: 'no_state' })),
    paired: Object.fromEntries(Object.keys(metrics).map((k) => [k, { noState: {}, previous: {} }])),
  })
  for (const r of d.references)
    Object.assign(r, {
      constantSeconds: r.code,
      times: Array.from({ length: 64 }, (_, i) => i / 32),
      state: seq(0),
      speed: seq(1),
      style: { dwell: 0 },
    })
  for (const run of d.runs)
    for (const r of run.rows) {
      r.style = { dwell: 0 }
      r.stage = {
        prob: seq([1, 0, 0]),
        prior: seq([0, 0, 0]),
        state: seq(0),
        speed: seq(1),
        offState: seq(0),
        offSpeed: seq(1),
        confusion: c,
        headConfusion: c,
        fraction: 0.125,
      }
      r.noState = r.previous = r.muteState = r.stateOnly = r.raw = r.metrics
    }
  validStudy(d, 'stage')
  const stats = stageStats(d, true)
  assert.equal(stats.constant, 1.25)
  assert.equal(stats.rows[0].macro, 1)
  assert.equal(stats.rows[0].headError, 0.125)
  assert.equal(summarise(d, true, 'noState').real.dwell.avg, 6)
  const rows = exportRows(d)
  assert.ok(rows.every((r) => r.length === rows[0].length))
  d.runs[0].rows[0].stage.prob.pop()
  assert.throws(() => validStudy(d, 'stage'))
})
