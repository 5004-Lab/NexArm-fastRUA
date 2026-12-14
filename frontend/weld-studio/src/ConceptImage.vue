<script setup>
import { computed, ref, shallowRef, watch } from 'vue'
import { drawPlate, figures } from './figures/plates'
import { evidence, inputFrames, release } from './figures/evidence'
const props = defineProps({ topic: String })
const fig = computed(() => figures[props.topic])
const study = shallowRef(),
  frames = shallowRef([]),
  warning = ref(''),
  ready = ref(false)
const zoom = ref(),
  plate = ref(),
  error = ref(''),
  saving = ref(false)
const Chart = () => drawPlate(props.topic, study.value, frames.value)
let version = 0
async function load() {
  const v = ++version
  ready.value = false
  warning.value = ''
  error.value = ''
  try {
    const s = await evidence()
    if (v !== version) return
    study.value = s
    if (['framework', 'perception'].includes(props.topic)) {
      const rows = await inputFrames(s.t)
      if (v !== version) return
      frames.value = rows
      if (!rows.length) warning.value = '视频帧暂不可用，图中仅显示交互点位置。'
    }
    ready.value = true
  } catch (e) {
    if (v === version) warning.value = e.message
  }
}
watch(() => props.topic, load, { immediate: true })
const notes = computed(
  () =>
    ({
      overview:
        '左侧为操作示意。右侧曲线取自教学片段 ' +
        study.value.t.code +
        '，横向位移由交互点轨迹投影得到。',
      framework:
        '左上为局部操作示意。模块一输出带时标的片段，模块二仅从训练片段构图，模块三在留出片段上预测。',
      perception:
        '圆圈标识图像中的跟踪点。双帧光流图为原理示意，曲线来自片段 ' +
        study.value.t.code +
        '。D 为图像对角线长度。',
      discovery:
        '左上为姿态示意。片段 ' +
        study.value.t.code +
        ' 的主要关系及状态统计。色带表示最大后验状态，矩阵行、列分别为转出和转入状态。意图为模型推断。',
      generation:
        '左上为图谱编码示意。运动属性取自训练片段 ' +
        study.value.t.code +
        '，右侧曲线取自验证片段 ' +
        study.value.v.code +
        '。虚线参照仅用于评价。',
    })[props.topic],
)
async function exportPlate(type) {
  if (saving.value) return
  error.value = ''
  saving.value = true
  try {
    const name = 'Weld-RUA-Fig-' + fig.value[0]
    const svg = plate.value.querySelector('svg').cloneNode(true)
    await Promise.all(
      [...svg.querySelectorAll('image')].map(async (el) => {
        const href = el.getAttribute('href')
        if (href.startsWith('data:')) return
        const r = await fetch(href)
        if (!r.ok) throw Error()
        const blob = await r.blob()
        el.setAttribute(
          'href',
          await new Promise((resolve, reject) => {
            const reader = new FileReader()
            reader.onload = () => resolve(reader.result)
            reader.onerror = reject
            reader.readAsDataURL(blob)
          }),
        )
      }),
    )
    const src = URL.createObjectURL(
      new Blob([new XMLSerializer().serializeToString(svg)], { type: 'image/svg+xml;charset=utf-8' }),
    )
    const a = document.createElement('a')
    try {
      a.href = src
      if (type === 'png') {
        const img = new Image()
        img.src = src
        await img.decode()
        const c = document.createElement('canvas')
        c.width = img.naturalWidth * 3
        c.height = img.naturalHeight * 3
        c.getContext('2d').drawImage(img, 0, 0, c.width, c.height)
        a.href = URL.createObjectURL(await new Promise((resolve) => c.toBlob(resolve)))
      }
      a.download = name + '.' + type
      a.click()
    } finally {
      setTimeout(() => {
        URL.revokeObjectURL(src)
        URL.revokeObjectURL(a.href)
      }, 2000)
    }
  } catch {
    error.value = '图件导出失败，请重新载入。'
  } finally {
    saving.value = false
  }
}
const magnification = ref(1)
function enlarge() {
  magnification.value = 1
  zoom.value.showModal()
}
</script>
<template>
  <figure class="concept" :data-figure="fig[0]">
    <button
      v-if="study"
      class="figure-button"
      ref="plate"
      @click="enlarge"
      :aria-label="'放大' + fig[2]"
    >
      <Chart />
    </button>
    <p v-else-if="!warning">读取示范及实验记录…</p>
    <p v-if="warning" role="status">
      {{ warning }} <button class="textbtn" @click="load">重载</button>
    </p>
    <figcaption v-if="study">
      <div>
        <b>图 {{ fig[0] }}　{{ fig[2] }}。</b>{{ notes }}
      </div>
      <div class="tools">
        <button class="textbtn" @click="enlarge">放大</button
        ><button
          v-for="kind in ['svg', 'png']"
          :disabled="!ready || saving"
          class="textbtn"
          @click="exportPlate(kind)"
        >
          {{ kind.toUpperCase() }}
        </button>
      </div>
    </figcaption>
    <p v-if="error" role="status">{{ error }}</p>
    <dialog ref="zoom" :aria-label="fig[2]" @click.self="zoom.close()">
      <div class="dialog-tools">
        <b>图 {{ fig[0] }}　{{ fig[2] }}</b
        ><span>{{ release }}</span
        ><button class="textbtn" @click="magnification = magnification === 1 ? 1.6 : 1">
          {{ magnification === 1 ? '放大至 160%' : '适应窗口' }}</button
        ><button class="textbtn" @click="zoom.close()">关闭</button>
      </div>
      <div class="page">
        <div :style="{ width: magnification * 100 + '%' }"><Chart v-if="study" /></div>
      </div>
    </dialog>
  </figure>
</template>
<style scoped>
.concept {
  margin: 26px auto 28px;
  max-width: 1140px;
  text-align: center;
  break-inside: avoid;
}
.figure-button {
  display: block;
  padding: 0;
  border: 0;
  width: 100%;
  background: #fff;
  cursor: zoom-in;
}
.concept :deep(svg[role='img']) {
  width: 100%;
  height: auto;
  display: block;
}
.concept figcaption {
  display: flex;
  align-items: baseline;
  gap: 18px;
  justify-content: space-between;
  color: #222a31;
  margin-top: 11px;
  text-align: left;
  line-height: 1.65;
  font-size: 15px;
}
.tools,
.dialog-tools {
  display: flex;
  align-items: baseline;
  gap: 14px;
  white-space: nowrap;
}
.dialog-tools {
  position: sticky;
  top: 0;
  background: white;
  padding: 10px 4px;
  font-size: 16px;
}
.dialog-tools span {
  margin-left: auto;
  color: #516676;
  font-size: 14px;
}
dialog {
  padding: 6px 14px;
  border: 0;
  width: min(96vw, 132vh);
  max-width: 96vw;
  max-height: 96vh;
}
.page {
  overflow: auto;
  max-height: 84vh;
}
dialog::backdrop {
  background: #192d43bd;
}
@media print {
  .tools {
    display: none;
  }
}
@media (max-width: 740px) {
  .concept figcaption {
    display: block;
  }
  .dialog-tools span {
    display: none;
  }
  .dialog-tools {
    white-space: normal;
    flex-wrap: wrap;
  }
}
</style>
