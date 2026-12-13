import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import katex from 'katex'
import { sections, subheads } from '../src/methodBank.js'
import { steps } from '../src/methods.js'
import { localGraph, paths } from '../src/agentStudy.js'

const domain =
  /焊|运枪|运条|熔池|弧光|烟尘|电弧|坡口|工艺|工件|手法|月牙|锯齿|三角运|焊条|welding|welder|to weld\b|torch|weld seam/i
const excluded = /置信区间|误差带|分位数阴影|来源等权|按原片等权|95\s*%\s*区间|增量|百分点/
const source = (name) => readFileSync(new URL('../src/' + name, import.meta.url), 'utf8')

test('general sections, navigation, diagrams, literature and derivations stay domain independent', () => {
  const corpus = [
    JSON.stringify(sections),
    JSON.stringify(steps),
    ...[
      'App.vue',
      'StudyMethods.vue',
      'Literature.vue',
      'SignalDiagram.vue',
      'Methodology.vue',
      '../index.html',
    ].map(source),
  ]
  for (const text of corpus) {
    assert.doesNotMatch(text, domain)
    assert.doesNotMatch(text, excluded)
  }
  for (const step of Object.keys(subheads)) {
    for (const i of [1, 3])
      assert.doesNotThrow(() => katex.renderToString(steps[step][i], { throwOnError: true }))
  }
  assert.match(source('AgentStudy.vue'), /EmpiricalScope v-if="topic === 'dataset'"/)
})

test('figure terminology is separate from the archived graph schema and semantic paths', () => {
  const graph = {
    kinetic: true,
    nodes: ['片段', '手法', '工艺边界'].map((kind, id) => ({ id, kind, name: 'n' + id, codes: ['a'] })),
    edges: ['手法归属', '涉及'].map((relation, i) => ({
      source: 0,
      target: i + 1,
      relation,
      split: 'train',
      code: 'a',
    })),
  }
  const before = structuredClone(graph)
  const figure = localGraph(graph, { code: 'a' })
  assert.equal(figure.nodes[1].value, '操作类别')
  assert.equal(figure.nodes[2].value, '交互边界')
  assert.equal(figure.links[0][2], '类别归属')
  assert.equal(paths(graph, 'b')[0][1], 'n1')
  assert.deepEqual(graph, before)
})
