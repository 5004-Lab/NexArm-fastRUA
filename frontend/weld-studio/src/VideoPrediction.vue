<script setup>
import { ref, computed } from 'vue'
import { fmt, downloadJson, url } from './research.js'
import { trajectoryPanels, sourceMean, variants } from './videoStudy.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
const props = defineProps({ best: Object, p: Object, g: Object, id: String, compact: Boolean })
const code = ref(new URLSearchParams(location.search).get('sample') || '')
const r = computed(() => props.p.rows.find((x) => x.code === code.value) || props.p.rows[0])
const panels = computed(() => trajectoryPanels(r.value))
const means = computed(() => variants.map(([k, name]) => ({ k, name, ...sourceMean(props.p.rows, k) })))
const effect = computed(() => props.best.zero.ade - props.best.model.ade)
const wins = computed(() => props.p.rows.filter((x) => x.model.ade < x.zero.ade).length)
const missing = computed(() => {
  const labels = new Set(props.g.rows.filter((x) => x.split === 'validation').map((x) => x.label))
  return props.g.prior.classes
    .filter((x) => !labels.has(x))
    .map((x) => props.g.labels[x])
    .join('、')
})
</script>
<template>
  <h3>验证集轨迹误差 · Epoch {{ p.epoch }}</h3>
  <div class="study-scroll">
    <table class="research-table">
      <thead>
        <tr>
          <th>条件</th>
          <th>ADE / L</th>
          <th>FDE / L</th>
          <th>原片等权 ADE / L</th>
          <th>95% 区间</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="m in means" :key="m.k">
          <th>{{ m.name }}</th>
          <td>{{ fmt(best[m.k].ade, 5) }}</td>
          <td>{{ fmt(best[m.k].fde, 5) }}</td>
          <td>{{ fmt(m.avg, 5) }}</td>
          <td>{{ m.ci?.map((x) => fmt(x, 4)).join(' – ') || '—' }}</td>
        </tr>
      </tbody>
    </table>
  </div>
  <p class="notation">
    {{ p.rows.length }} 个窗口 · {{ means[0].n }} 部验证原片 · 区间按原片有放回重抽样，仅作描述。L
    为前段最大坐标跨度。<span v-if="missing">验证集未覆盖{{ missing }}。</span>
  </p>
  <p class="finding">
    图输入对照　逐窗 ΔADE {{ effect.toPrecision(4) }} L　原片等权 ΔADE
    {{ (means[2].avg - means[0].avg).toPrecision(4) }} L　{{ wins }} /
    {{ p.rows.length }} 窗改善。正值表示误差下降。验证集参与选轮。
  </p>
  <template v-if="!compact">
    <div class="bar">
      <label
        >验证窗口
        <select aria-label="验证窗口" :value="r.code" @change="code = $event.target.value">
          <option v-for="x in p.rows" :key="x.id" :value="x.code">
            {{ x.code }} · {{ g.labels[g.rows.find((a) => a.id === x.id)?.label] }}
          </option>
        </select></label
      >
      <span>ADE {{ fmt(r.model.ade, 4) }} L　FDE {{ fmt(r.model.fde, 4) }} L</span>
      <a :href="'?sample=' + r.code + '#dataset/analysis'">视频及文稿</a>
      <a :href="'?sample=' + r.code + '#net/analysis'">窗口图谱</a>
      <button class="textbtn" @click="downloadJson('predictions-' + g.version, p)">导出预测</button>
    </div>
    <Pane title="后半段轨迹重建" :name="r.code + '-epoch-' + p.epoch" graphic>
      <Plate :panels="panels" :columns="2" label="验证观测及预测误差" />
      <template #caption
        >{{ r.code }} · 输入帧 {{ fmt(r.frame_time, 2) }} s · L = {{ fmt(r.scale, 2) }} px</template
      ></Pane
    >
    <div v-if="r.attention" class="bar">
      <b>图谱检索权重</b
      ><span v-for="(w, i) in r.attention" :key="i"
        >{{ g.labels[g.prior.classes[i]] }} {{ fmt(w, 3) }}</span
      >
    </div>
    <details>
      <summary>模型输入帧 · {{ r.code }} · {{ fmt(r.frame_time, 2) }} s</summary>
      <img
        loading="lazy"
        :src="url('video-loop', { part: 'frame', id, sample: r.id })"
        :alt="r.code + ' 观测段输入帧'"
        style="max-width: 100%; max-height: 380px; display: block; margin: 12px auto"
      />
    </details>
    <details>
      <summary>逐窗误差和残差控制点</summary>
      <div class="pair">
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>窗口</th>
                <th>ADE / L</th>
                <th>FDE / L</th>
                <th>置零 ADE / L</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="a in p.rows" :key="a.code">
                <td>
                  <button class="textbtn" @click="code = a.code">{{ a.code }}</button>
                </td>
                <td>{{ fmt(a.model.ade, 4) }}</td>
                <td>{{ fmt(a.model.fde, 4) }}</td>
                <td>{{ fmt(a.zero.ade, 4) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>{{ r.code }}</th>
                <th>纵向 / L</th>
                <th>横向 / L</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="([x, y], i) of r.controls" :key="i">
                <td>P{{ i }}</td>
                <td>{{ fmt(x, 5) }}</td>
                <td>{{ fmt(y, 5) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </details>
  </template>
</template>
