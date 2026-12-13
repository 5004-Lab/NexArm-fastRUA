import { blackMargins } from '../src/videoMatte.js'
import test from 'node:test'
import assert from 'node:assert/strict'
import { compareVideo, numberIndex, videoNumber } from '../src/videoNumbers.js'
const example = (id, folder, title) => ({ id, folder, title, dataset: 'teaching' })

test('serial uses directory and original digits, without the file name', () => {
  const clips = [example('x', '03 示例', '0151 示例'), example('z', '04 目录/01 分组', '0151 另一部')]
  const index = numberIndex(clips)
  assert.equal(index.get('x'), '03-0151')
  assert.equal(index.get('z'), '04-0151')
  assert.equal(videoNumber({ id: 'WLD-HMN-0001-00108500' }), '0001-00108500')
  assert.equal(videoNumber({ id: 'WLD-UP-f432', title: '私人视频' }), 'f432')
})
test('reordering does not change keys and duplicates cannot share export names', () => {
  const clips = [
    example('a', '03 A', '01 a'),
    example('b', '03 B', '01 b'),
    example('d', '03 C', '15 d'),
    example('c', '03 D', '2 c'),
  ]
  const index = numberIndex(clips)
  assert.notEqual(index.get('a'), index.get('b'))
  assert.deepEqual(index, numberIndex([...clips].reverse()))
  assert.deepEqual(
    clips
      .map(({ id }) => ({ id, number: index.get(id) }))
      .sort(compareVideo)
      .map((r) => r.id),
    ['a', 'b', 'c', 'd'],
  )
})

test('only symmetric, blank preview margins are eligible for removal', () => {
  const w = 100,
    h = 80
  const data = new Uint8ClampedArray(w * h * 4)
  assert.equal(blackMargins(data, w, h), null)
  for (let y = 10; y < h - 10; y++) for (let x = 12; x < w - 12; x++) data[(y * w + x) * 4] = 200
  assert.deepEqual(blackMargins(data, w, h), { x: 0.12, y: 0.125 })
  data[0] = 45
  assert.equal(blackMargins(data, w, h), null)
  data.fill(32)
  assert.equal(blackMargins(data, w, h), null)
})
