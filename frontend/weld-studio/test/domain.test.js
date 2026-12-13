import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import katex from 'katex'
import { sections, subheads } from '../src/methodBank.js'
import { steps } from '../src/methods.js'
import { localGraph, paths } from '../src/agentStudy.js'

const source = (name) => readFileSync(new URL('../src/' + name, import.meta.url), 'utf8')

test('the three research modules expose the welding methods with reproducible figures', () => {
  const titles = ['perception', 'discovery', 'generation'].map((k) => sections[k][0])
  assert.match(titles[0], /运枪/)
  for (const t of [...titles, ...Object.values(subheads)]) assert.doesNotMatch(t, /与|结果$/)
  assert.match(source('App.vue'), /StudyMethods/)
  assert.match(source('StudyMethods.vue'), /LibraryAudit/)
  assert.match(source('StudyMethods.vue'), /ConceptImage/)
  const methodology = source('StudyMethods.vue')
  const equations = Array.from(methodology.matchAll(/\bm\x60([^\x60]+)\x60/g), (m) => m[1])
  assert.equal(equations.length, 9)
  for (const e of equations) assert.doesNotThrow(() => katex.renderToString(e, { throwOnError: true }))
  for (const step of Object.keys(subheads)) {
    for (const i of [1, 3])
      assert.doesNotThrow(() => katex.renderToString(steps[step][i], { throwOnError: true }))
  }
  assert.match(source('LibraryAudit.vue'), /corpus-evidence\.json/)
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
  assert.equal(figure.nodes[2].value, '物理约束')
  assert.equal(figure.links[0][2], '类别归属')
  assert.equal(paths(graph, 'b')[0][1], 'n1')
  assert.deepEqual(graph, before)
})
