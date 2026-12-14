<script setup>
import { computed, ref, watch } from 'vue'
import { fmt, url, downloadJson } from './research.js'
import { neighbourhood, splits } from './videoStudy.js'
import ForceGraph from './ForceGraph.vue'
import Pane from './Pane.vue'
const props = defineProps({ topic: String, g: Object, p: Object })
const requested = new URLSearchParams(location.search).get('sample')
const active = ref(props.g.rows.find((x) => x.code === requested)?.id || ''),
  offset = ref(0)
const r = computed(
  () =>
    props.g.rows.find((x) => x.id === active.value) ||
    props.g.rows.find((x) => x.context.length && x.parts.length) ||
    props.g.rows[0],
)
const local = computed(() => neighbourhood(props.g, r.value, offset.value))
const matrices = computed(() => {
  const a = props.g.prior
  return [
    ['基元时长占比 D', a.classes.map((k) => props.g.labels[k]), a.duration],
    ['后继转移概率 T', a.primitives, a.transition],
  ]
})
const total = computed(() => props.g.rows.reduce((a, x) => a + x.parts.length, 0))
const maxK = computed(() => Math.max(1e-8, ...props.p.tokens.flat().map(Math.abs)))
watch(r, () => (offset.value = 0))
const ends = computed(() =>
  Object.entries(splits).map(([key, title]) => {
    const rows = props.g.rows.filter((x) => x.split === key)
    return [
      title,
      rows.length,
      new Set(rows.map((x) => x.video)).size,
      rows.filter((x) => x.parts.length).length,
      rows.reduce((a, x) => a + x.parts.length, 0),
      rows.filter((x) => x.context.length).length,
      rows.filter((x) => props.g.prior.ids.includes(x.id)).length,
    ]
  }),
)
</script>
<template>
  <template v-if="['overview', 'discovery', 'net'].includes(topic)">
    <h3>窗口来源及模型用途</h3>
    <div class="study-scroll">
      <table class="research-table">
        <thead>
          <tr>
            <th>划分</th>
            <th>窗口</th>
            <th>原片</th>
            <th>有轨迹</th>
            <th>动作段</th>
            <th>命中工况</th>
            <th>计入先验</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="v in ends" :key="v[0]">
            <td v-for="(n, i) in v" :key="i">{{ n }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="bar">
      <a href="#dataset/analysis">查看样本</a
      ><a href="#net/analysis">{{ g.nodes.length }} 个节点 · {{ g.edges.length }} 条有向边</a
      ><span>{{ total }} 个动作段</span><a href="#encoding/analysis">图嵌入</a>
    </div>
  </template>
  <template v-if="['net', 'detect', 'discovery'].includes(topic)">
    <div class="bar">
      <label
        >窗口
        <select aria-label="图谱窗口" :value="r.id" @change="active = $event.target.value">
          <option v-for="x in g.rows" :key="x.id" :value="x.id">
            {{ x.code }} · {{ g.labels[x.label] }} · {{ splits[x.split] }}
          </option>
        </select></label
      >
      <span>{{ fmt(r.start, 2) }} – {{ fmt(r.end, 2) }} s · {{ r.parts.length }} 段</span>
      <a :href="'?sample=' + r.code + '#dataset/analysis'">原片与文稿</a>
      <a v-if="r.split === 'validation' && p" :href="'?sample=' + r.code + '#learning/analysis'"
        >该窗预测</a
      >
      <label v-if="r.parts.length > 5 && topic !== 'detect'"
        >动作段
        <select v-model.number="offset">
          <option v-for="i in Math.ceil(r.parts.length / 5)" :value="5 * i - 5" :key="i">
            {{ 5 * i - 4 }} – {{ Math.min(5 * i, r.parts.length) }}
          </option>
        </select></label
      >
    </div>
    <ForceGraph v-if="topic !== 'detect'" :graph="local" :title="r.code + ' · 窗口证据图'" />
    <div v-else class="pair">
      <video
        :key="r.id"
        controls
        muted
        playsinline
        preload="metadata"
        :src="url('video', { id: r.video }) + '#t=' + r.start + ',' + r.end"
      />
      <div>
        <h3>动作段序列</h3>
        <div v-if="r.parts.length" class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>时间 / s</th>
                <th>基元</th>
                <th>Δs / px</th>
                <th>Δd / px</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="a in r.parts" :key="a.start">
                <td>{{ fmt(a.start, 2) }} – {{ fmt(a.end, 2) }}</td>
                <td>{{ a.name }}</td>
                <td>{{ fmt(a.ds, 2) }}</td>
                <td>{{ fmt(a.dd, 2) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p v-else>{{ r.reason || '无可用轨迹' }}</p>
      </div>
    </div>
    <details v-if="r.text.length">
      <summary>时段文稿 · {{ r.context.join('、') || '无工况命中' }}</summary>
      <p v-for="(w, i) in r.text" :key="i">
        [{{ fmt(w.start, 2) }}–{{ fmt(w.end, 2) }} s] {{ w.source }}　{{ w.text }}
      </p>
    </details>
  </template>
  <template v-if="['patterns', 'discovery', 'encoding'].includes(topic)">
    <div class="pair">
      <div v-for="[title, names, rows] in matrices" :key="title">
        <h3>{{ title }}</h3>
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>类别</th>
                <th v-for="a in g.prior.primitives" :key="a">{{ a }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(v, j) in rows" :key="j">
                <th>{{ names[j] }}</th>
                <td
                  v-for="(n, k) in v"
                  :key="k"
                  :style="{ background: 'rgba(0,114,189,' + n * 0.32 + ')' }"
                >
                  {{ fmt(n, 3) }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
    <h3>文稿工况共现 · 训练窗</h3>
    <div class="study-scroll">
      <table class="research-table">
        <thead>
          <tr>
            <th>工况</th>
            <th>候选操作模式</th>
            <th>命中 / 该工况窗口</th>
            <th>独立原片</th>
            <th>证据</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="a in g.rules" :key="a.context + a.label">
            <td>{{ a.context }}</td>
            <td>{{ g.labels[a.label] }}</td>
            <td>{{ a.n }} / {{ a.total }}</td>
            <td>{{ a.support }}</td>
            <td>
              <a
                v-for="x in g.rows.filter((t) => a.ids.includes(t.id))"
                :key="x.id"
                :href="'?sample=' + x.code + '#dataset/analysis'"
                >{{ x.code }}　</a
              >
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <details v-if="topic === 'patterns'" open>
      <summary>有向转移频数</summary>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>当前基元</th>
              <th>下一基元</th>
              <th>次数</th>
              <th>来源</th>
              <th>概率</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="a in g.prior.links" :key="a.before + a.after">
              <td>{{ a.before }}</td>
              <td>{{ a.after }}</td>
              <td>{{ a.count }}</td>
              <td>{{ a.sources }}</td>
              <td>{{ fmt(a.probability, 4) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </details>
  </template>
  <template v-if="topic === 'encoding' && p">
    <Pane title="操作模式嵌入矩阵 K" graphic name="graph-tokens">
      <svg
        viewBox="0 0 1080 220"
        xmlns="http://www.w3.org/2000/svg"
        role="img"
        aria-label="四类操作模式嵌入"
        style="
          width: 100%;
          font:
            16px Arial,
            'Microsoft YaHei';
          fill: #142d40;
        "
      >
        <rect width="1080" height="220" fill="white" />
        <g v-for="(a, i) in p.tokens" :key="i" :transform="'translate(104,' + (14 + i * 36) + ')'">
          <text x="-10" y="24" text-anchor="end">{{ g.labels[g.prior.classes[i]] }}</text>
          <rect
            v-for="(v, j) in a"
            :key="j"
            :x="20 * j"
            width="19.8"
            height="35"
            :fill="v > 0 ? '#d95319' : '#0072bd'"
            :opacity="Math.abs(v) / maxK"
          >
            <title>{{ j + 1 }} · {{ fmt(v, 5) }}</title>
          </rect>
        </g>
        <text
          v-for="n of [1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]"
          :key="n"
          :x="94 + 20 * n"
          y="178"
          text-anchor="middle"
        >
          {{ n }}
        </text>
        <text x="580" y="208" text-anchor="middle">嵌入维度</text>
      </svg>
      <template #caption
        >Epoch {{ p.epoch }} · 蓝色为负，橙色为正 · 色阶范围 ±{{ fmt(maxK, 3) }}</template
      >
    </Pane>
    <button class="textbtn" @click="downloadJson('prior', g.prior)">导出训练先验</button>
  </template>
</template>
