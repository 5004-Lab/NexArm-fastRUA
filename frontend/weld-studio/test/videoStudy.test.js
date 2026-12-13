import test from 'node:test'
import assert from 'node:assert/strict'
import { neighbourhood, historyPanels, trajectoryPanels } from '../src/videoStudy.js'

test('validation curves use recorded displacement values for each model', () => {
  const history = [
    { step: 20, epoch: 1, loss: 0.3, model: { ade: 0.2 }, linear: { ade: 0.6 }, zero: { ade: 0.4 } },
  ]
  const plots = historyPanels({ losses: [{ step: 20, loss: 0.3 }], history })
  assert.deepEqual(
    plots[1].lines.map((line) => line.data),
    [[[1, 0.2]], [[1, 0.6]], [[1, 0.4]]],
  )
})
test('progress does not invent validation points', () => {
  const s = { losses: [{ step: 1, loss: 0.4 }], history: [] }
  assert.equal(historyPanels(s).length, 1)
  assert.deepEqual(historyPanels(s)[0].lines[0].data, [[1, 0.4]])
})
test('the same sample supplies the measured trajectory and error timestamps', () => {
  const points = Array.from({ length: 64 }, (_, i) => [i, 0])
  const pred = points.slice(32).map(([x]) => [x + 3, 4])
  const panels = trajectoryPanels({
    points,
    pred,
    off: pred,
    baseline: pred,
    times: points.map(([x]) => x / 10),
  })
  assert.deepEqual(panels[1].lines[0].data[0], [3.2, 5])
  assert.deepEqual(panels[0].lines[2].data[0], [31, 0])
})
test('window graph uses only the selected page and recorded edges', () => {
  const nodes = ['a', 'v', 'x', 'x-0', 'x-5', 'p0'].map((id) => ({ id, name: id }))
  const edges = [
    { source: 'x', relation: 'part', target: 'x-5' },
    { source: 'x', relation: 'part', target: 'x-0' },
  ]
  const g = neighbourhood(
    { nodes, edges },
    { id: 'x', video: 'v', label: 'a', parts: Array(6).fill({ kind: 0 }), context: [] },
    5,
  )
  assert.equal(g.links.length, 1)
  assert.equal(g.nodes[g.links[0][1]].id, 'x-5')
})
