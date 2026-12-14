import test from 'node:test'
import assert from 'node:assert/strict'
import { trajectoryPlots, focusFrame, nearestFrame, localPlots } from '../src/toolEvidence.js'
import { layout } from '../src/paper.js'
test('missing observations stay disconnected on both charts', () => {
  const frames = [0, 1, 2, 3, 4].map((x) => ({
    old: [2, x],
    time: x,
    tip: x === 2 ? null : [5, x],
  }))
  const plots = trajectoryPlots({ frames, height: 9 })
  for (const p of plots)
    assert.equal(layout(p, 480, 320, true).paths.at(-1).path.split('M').length, 3)
  assert.deepEqual(plots[0].lines[1].data[0], [5, 9])
  assert.deepEqual(plots[2].lines[1].data[0], [0, 0])
})
test('seek uses the original time grid, not the frame number', () => {
  const frames = [11, 11.1, 12.5].map((time, cycle) => ({ time, cycle }))
  assert.equal(nearestFrame(frames, 11.28), 1)
  assert.equal(focusFrame({ frames }), 2)
  frames[0].probe = [3, 7]
  assert.equal(focusFrame({ frames }), 0)
  assert.deepEqual(localPlots({ frames }, null), [])
})
