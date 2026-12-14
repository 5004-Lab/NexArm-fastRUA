import test from 'node:test'
import assert from 'node:assert/strict'
import { grouped, summary, curves } from '../src/motionAudit.js'
test('Repeated observations stay in the evaluation, counted exactly once', () => {
  const ref = { actual: Array.from({ length: 64 }, (_, i) => i) }
  ref.actual[32] = 31
  const labels = [[2, 1, 2, 1, 0, 0, 0, 1]]
  const groups = grouped([ref], { truth: labels, byWindow: { adaptive: { phase: labels } } })
  assert.deepEqual(groups, [
    { n: 7, actual: 1, pred: 1, f1: 1 },
    { n: 1, actual: 1, pred: 1, f1: 1 },
  ])
})
test('Exclude seed frames from reverse checks and preserve disconnected origins', () => {
  assert.deepEqual(summary([{ back: [0, 3, 9, 11], camera: [0, 1, null, null] }]), {
    total: 3,
    median: 9,
    worst: 11,
    over: 1,
    camera: 1,
  })
  const r = {
    xy: Array.from({ length: 64 }, (_, i) => [i / 64, i / 64]),
    times: Array.from({ length: 64 }, (_, i) => i),
  }
  const a = { xy: [r.xy.slice(32)] }
  const p = curves(r, { byWindow: { adaptive: a, patch: a } }, 0, 'patch', 'track', 4)
  assert.equal(p[0].lines[3].data.filter((x) => !x).length, 7)
})
