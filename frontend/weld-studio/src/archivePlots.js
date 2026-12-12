// Render plots embedded in the original archive using the same axes as the live study.
import { h, render, ref, shallowRef } from 'vue'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import SpatialPlot from './SpatialPlot.vue'
import { series } from './paper.js'
const mounts = new Map()
let seq = 0
function mount(host, component) {
  for (const [key, node] of mounts)
    if (!node.isConnected || host.id === key) {
      render(null, node)
      mounts.delete(key)
    }
  render(h(component), host)
  mounts.set(host.id, host)
}
export function closePlots() {
  for (const node of mounts.values()) render(null, node)
  mounts.clear()
}
export function chart(arrays, xlabel, ylabel, mark) {
  const id = 'archive-figure-' + ++seq
  const lines = arrays.map(([name, pts], i) =>
    series(name, pts, (arrays.length === 2 ? [4, 0] : [0, 3, 1, 2])[i] ?? i),
  )
  const title = mark === true ? '图像平面运动' : mark ? '留出轨迹预测' : '语言模型训练损失'
  const panels = [{ lines, xlabel, ylabel, marks: typeof mark === 'number' ? [mark] : [] }]
  queueMicrotask(() => {
    const host = document.getElementById(id)
    if (!host) return
    mount(host, () =>
      h(Pane, { title, graphic: true }, { default: () => h(Plate, { panels, label: title }) }),
    )
  })
  return '<div class="archive-figure" id="' + id + '"></div>'
}
export function stage(host) {
  const scene = shallowRef(null),
    traces = shallowRef([]),
    tool = shallowRef(null)
  const mode = ref('iso'),
    point = ref(0)
  host.parentElement.classList.add('paper-stage')
  mount(host, () =>
    traces.value.length
      ? h(
          Pane,
          { title: '工具轨迹 · 工件坐标系', graphic: true },
          {
            default: () =>
              h(SpatialPlot, {
                traces: traces.value,
                axis: tool.value,
                index: point.value,
                mode: mode.value,
                key: mode.value,
              }),
          },
        )
      : null,
  )
  return {
    load(s) {
      scene.value = s
    },
    frame(i) {
      point.value = i
    },
    view(d) {
      mode.value = d
    },
    setTrace(track, others) {
      const s = scene.value
      traces.value = [
        series('接头中心线', s.root, 4),
        series('模型参考', s.tip, 0),
        ...others.map((t) => series('PD', t.tcp, 1)),
        series('混合训练 ARS', track.tcp, 2),
      ]
      tool.value = track.axis
    },
    destroy() {
      render(null, host)
      mounts.delete(host.id)
    },
  }
}
