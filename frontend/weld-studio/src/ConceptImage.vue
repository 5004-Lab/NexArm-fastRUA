<script setup>
import overview from './figures/overview.png'
import perception from './figures/perception.png'
import discovery from './figures/discovery.png'
import generation from './figures/generation.png'
import { computed, ref } from 'vue'
const props = defineProps({ topic: String })
const data = {
  framework: [
    overview,
    1,
    '从运枪示范中学习连续动作',
    'WELD-RUA',
    [
      ['辨识运枪节律', '多模态示范   →   64 点轨迹'],
      ['构建操作经验图', '情境路径   ·   四态运动统计'],
      ['预测局部动作', 'Fast-RUA   →   32 个未来点'],
    ],
  ],
  perception: [
    perception,
    2,
    '弧光干扰下的运枪节律辨识',
    'PERCEPTION',
    [
      ['筛选操作时窗', '视频帧   ·   语音转写   ·   字幕'],
      ['跟踪局部交互点', '首帧光流   →   P ∈ ℝ⁶⁴ˣ²'],
      ['判别运枪手法', '手法类别   ·   四项时序特征'],
    ],
  ],
  discovery: [
    discovery,
    3,
    '情境驱动的操作经验建模',
    'REPRESENTATION',
    [
      ['解析操作情境', '姿态   ·   工件几何   ·   过程相位'],
      ['分解运动状态', '四态 HMM   →   驻留时间及转移次数'],
      ['归纳操作经验', '示范节点   ·   语义路径   ·   运动属性'],
    ],
  ],
  generation: [
    generation,
    4,
    '图条件连续轨迹生成',
    'GENERATION',
    [
      ['编码经验路径', '训练图   →   24 维运动向量'],
      ['融合局部观测', 'Fast-RUA   ·   前缀点   ·   相位查询'],
      ['解码未来位移', '趋势项   +   平滑项   +   逐点修正'],
    ],
  ],
}
const f = computed(() => data[props.topic])
const colors = ['#0067a1', '#00796d', '#b84c17']
const zoom = ref(),
  plate = ref(),
  error = ref('')
async function exportPlate(type) {
  error.value = ''
  try {
    const name = 'Weld-RUA-Fig-' + f.value[1]
    const svg = plate.value.cloneNode(true)
    const res = await fetch(f.value[0])
    if (!res.ok) throw Error()
    const file = await res.blob()
    const base = await new Promise((resolve, reject) => {
      const r = new FileReader()
      r.onload = () => resolve(r.result)
      r.onerror = reject
      r.readAsDataURL(file)
    })
    svg.querySelector('image').setAttribute('href', base)
    const blob = new Blob([new XMLSerializer().serializeToString(svg)], {
      type: 'image/svg+xml;charset=utf-8',
    })
    const link = document.createElement('a')
    const uri = URL.createObjectURL(blob)
    try {
      if (type === 'png') {
        const img = new Image()
        img.src = uri
        await img.decode()
        const c = document.createElement('canvas')
        c.width = 3120
        c.height = 1472
        c.getContext('2d').drawImage(img, 0, 0, c.width, c.height)
        link.href = c.toDataURL('image/png')
      } else link.href = uri
      link.download = name + '.' + type
      link.click()
    } finally {
      setTimeout(() => URL.revokeObjectURL(uri), 1200)
    }
  } catch {
    error.value = '图件导出失败，请重新加载。'
  }
}
function enlarge() {
  const copy = plate.value.cloneNode(true)
  zoom.value.replaceChildren(copy)
  zoom.value.showModal()
}
</script>
<template>
  <figure class="concept">
    <button class="figure-button" @click="enlarge" :aria-label="'放大' + f[2]">
      <svg
        ref="plate"
        width="1560"
        height="736"
        viewBox="0 0 1560 736"
        role="img"
        :aria-label="f[2]"
        font-family="'Segoe UI','Microsoft YaHei','Noto Sans CJK SC',sans-serif"
      >
        <title>{{ f[2] }}</title>
        <rect width="1560" height="736" fill="white" />
        <rect x="26" y="21" width="9" height="43" fill="#0067a1" />
        <text x="53" y="56" font-weight="700" font-size="38" fill="#102942">{{ f[2] }}</text>
        <text
          x="1532"
          y="54"
          font-weight="600"
          font-size="23"
          fill="#476077"
          text-anchor="end"
          letter-spacing="2"
        >
          {{ f[3] }}　/　0{{ f[1] }}
        </text>
        <image :href="f[0]" x="0" y="137" width="1560" height="520" />
        <g v-for="([title, sig], i) in f[4]" :key="title" :transform="'translate(' + 520 * i + ',0)'">
          <rect x="25" y="86" width="470" height="50" :fill="colors[i]" opacity=".085" rx="3" />
          <text x="260" y="121" :fill="colors[i]" text-anchor="middle" font-weight="700" font-size="29">
            ({{ 'abc'[i] }})　{{ title }}
          </text>
          <text x="260" y="700" fill="#19354c" text-anchor="middle" font-size="25">{{ sig }}</text>
        </g>
      </svg>
    </button>
    <figcaption>
      <b>Fig. {{ f[1] }}.　</b>{{ f[2] }}（原理示意）　<button class="textbtn" @click="exportPlate('svg')">
        SVG</button
      >　<button class="textbtn" @click="exportPlate('png')">PNG</button
      ><span role="status">{{ error }}</span>
    </figcaption>
    <dialog ref="zoom" aria-label="方法图" @click="zoom.close()"></dialog>
  </figure>
</template>
<style scoped>
.concept {
  margin: 22px auto 25px;
  text-align: center;
}
.figure-button {
  display: block;
  border: none;
  padding: 0;
  width: 100%;
  cursor: zoom-in;
  background: white;
}
.concept :deep(svg) {
  width: 100%;
  height: auto;
  display: block;
}
.concept figcaption {
  margin: 9px 0;
  color: #1b3c54;
  font-size: 15px;
}
dialog {
  padding: 6px;
  border: 0;
  width: min(96vw, 194vh);
  max-width: 96vw;
  cursor: zoom-out;
}
dialog::backdrop {
  background: #152b43b0;
}
</style>
