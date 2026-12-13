<script setup>
import { computed } from 'vue'
import katex from 'katex'
const ce = katex.renderToString(
  String.raw`p_i=\mathrm{softmax}(W h_i+b),\qquad \mathcal L_{\rm cls}=-\frac{1}{B}\sum_{i=1}^B\log p_{i,y_i}`,
  { displayMode: true },
)
import { fmt, videoNo, downloadJson } from './research.js'
import { fields, batchRow, standardizer } from './studyMetrics.js'
import SignalDiagram from './SignalDiagram.vue'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import { series } from './paper.js'
const props = defineProps({ data: Object, selected: Object, source: Object, detail: Boolean })
const train = computed(() => props.data.rows.filter((r) => r.split === 'train'))
const stats = computed(() => standardizer(train.value))
const row = computed(() => props.selected && batchRow(props.selected, stats.value, props.source))
const stages = [
  ['时间索引', '区间相交', '[a, b]', 'window'],
  ['轨迹插值', '等时归一化', '64 × 2', 'wave'],
  ['特征编码', '时窗覆盖与缩放', 'z, m, U', 'batch'],
  ['线性分类器', '四类交叉熵', 'ŷ', 'decision'],
]
const waves = computed(() =>
  ['推进位移', '横向位移'].map((title, j) => ({
    title,
    xlabel: '相对时间 / s',
    ylabel: j ? '横移 / px' : '推进 / px',
    lines: [
      series(
        '原始局部轨迹',
        props.selected.trace.map((p) => [p[0] - props.selected.trace[0][0], p[j + 1]]),
      ),
      series(
        '重采样点',
        row.value.x.map((p, i) => [
          ((props.selected.trace.at(-1)[0] - props.selected.trace[0][0]) * i) / (props.data.steps - 1),
          p[j] * props.selected.scale_px + props.selected.trace[0][j + 1],
        ]),
        1,
        { onlyDots: true, r: 2.2 },
      ),
    ],
  })),
)
const names = ['推进速度 / px·s⁻¹', '半幅 / px', '频率 / Hz', '累计停留 / s']
function save() {
  const sources = new Map(props.data.sources.map((s) => [s.id, s]))
  downloadJson(props.data.version + '-batch', {
    version: props.data.version,
    classes: props.data.classes,
    sources: props.data.sources.map(({ id, sha256, number }) => ({ id, sha256, number })),
    classifier: {
      name: 'linear-softmax',
      loss: 'mean-cross-entropy',
      bias: true,
      init: 'zeros',
      step_size: 0.2,
      updates: 120,
      batch_size: train.value.length,
    },
    stats: stats.value,
    columns: {
      u: ['operation', 'speech', 'subtitle'],
      z: fields,
      order: ['flatten(x)/sqrt(64)', 'z', 'mask', 'flatten(u)'],
    },
    steps: props.data.steps,
    train: train.value.map((r) => batchRow(r, stats.value, sources.get(r.video))),
    validation: props.data.rows
      .filter((r) => r.split === 'validation')
      .map((r) => batchRow(r, stats.value, sources.get(r.video))),
  })
}
</script>
<template>
  <div class="pipeline">
    <template v-if="!detail">
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            样本结构　Sᵢ = (v, [a,b], C, P, X, f, m, U, y)
          </caption>
          <thead>
            <tr>
              <th>字段</th>
              <th>维度及单位</th>
              <th>生成依据</th>
              <th>用途</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>v · 视频索引</td>
              <td>SHA-256，秒</td>
              <td>原片编号、片段起止时间 [a,b]</td>
              <td>分组与精准回放</td>
            </tr>
            <tr>
              <td>C · 时间文稿</td>
              <td>可变长文本序列</td>
              <td>取与 [a,b] 有交集的整句，保留来源和时间</td>
              <td>解释标签，不进入分类器</td>
            </tr>
            <tr>
              <td>P · 局部轨迹</td>
              <td>N × 3，s / px / px</td>
              <td>时间严格递增，坐标有限，位移非零</td>
              <td>几何核验与插值</td>
            </tr>
            <tr>
              <td>X · 运动输入</td>
              <td>64 × 2，无量纲</td>
              <td>首点平移，共用横纵极差的较大值</td>
              <td>时序形状</td>
            </tr>
            <tr>
              <td>f, m · 特征与掩码</td>
              <td>4 个值和 4 个有效位</td>
              <td>有效训练样本计算各维均值和总体标准差</td>
              <td>区分缺失与零值</td>
            </tr>
            <tr>
              <td>U · 时间窗编码</td>
              <td>8 × 3，比例</td>
              <td>每个子窗内合并相交时段，分通道计算覆盖率</td>
              <td>操作画面、语音与字幕同步信息</td>
            </tr>
            <tr>
              <td>y · 自动标签</td>
              <td>整数 0 至 3</td>
              <td>{{ data.classes.map((k, i) => i + ' ' + data.labels[k]).join('，') }}</td>
              <td>弱监督目标</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="notation">非目标类或无效轨迹剔除。场景证据冲突单独待复核。训练和验证均不使用这两组。</p>
      <Pane title="从多模态样本到识别模型" graphic name="motion-data-pipeline"
        ><SignalDiagram :stages="stages" title="识别模型数据流" />
        <template #caption
          >原片始终留在服务器。ZIP
          包保存原始特征、轨迹、文稿及标签。标准化和掩码在组批时计算。</template
        ></Pane
      >
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            训练集的特征变换　zⱼ = (fⱼ − μⱼ) / σⱼ
          </caption>
          <thead>
            <tr>
              <th>特征</th>
              <th>有效样本</th>
              <th>μ</th>
              <th>σ</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(s, i) in stats" :key="s.key">
              <td>{{ names[i] }}</td>
              <td>{{ s.n }} / {{ train.length }}</td>
              <td>{{ fmt(s.mu, 4) }}</td>
              <td>{{ fmt(s.sd, 4) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="notation">
        缺失项置 z = 0、m = 0，常数维置 z = 0。运动输入按行拼接 vec(X)/√64、z 和 m，得到
        {{ train.length }} × 136 矩阵。附加行优先展开的 U 后得到 {{ train.length }} × 160 输入。hᵢ
        代表第 i 条输入，B 是训练批量，W 和 b 是分类权重及偏置。
      </p>
      <div class="equation">
        <div class="math" v-html="ce"></div>
        <span>(II.3)</span>
      </div>
      <p class="notation">
        交叉熵只监督自动标签 y。该批次用于四类运枪的线性对照，动作生成头另用五通道参考轨迹监督。
      </p>
      <div class="controls">
        <button class="textbtn" @click="save">导出训练与验证批次 JSON</button
        ><a href="#results/analysis">查看识别消融实验</a>
      </div>
    </template>
    <template v-else-if="row">
      <h3>样本编码　{{ videoNo(selected.video) }} / {{ selected.index + 1 }}</h3>
      <p class="notation">
        {{ selected.reason }}　·　{{ row.records.length }} 条关联文稿　·　{{
          selected.split === 'review' || selected.split === 'excluded'
            ? '不进入分类器'
            : '监督类别 y = ' + row.y
        }}
      </p>
      <div v-if="row.u" class="study-scroll">
        <table class="research-table window-coverage">
          <caption>
            时窗覆盖率 U / %　·　列标题为各窗起点 / s
          </caption>
          <thead>
            <tr>
              <th>通道</th>
              <th v-for="(_, k) in row.u" :key="k">
                {{ fmt(selected.start + (k * (selected.end - selected.start)) / 8, 2) }}
              </th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(name, j) in ['操作画面', '语音', '字幕']" :key="name">
              <th>{{ name }}</th>
              <td
                v-for="(cell, k) in row.u"
                :key="k"
                :style="{ backgroundColor: 'rgba(0,114,189,' + (0.025 + cell[j] * 0.26) + ')' }"
              >
                {{ fmt(100 * cell[j], 1) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <div v-if="row.x" class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>特征</th>
              <th>原值</th>
              <th>标准化 z</th>
              <th>有效位 m</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(k, i) in fields" :key="k">
              <td>{{ names[i] }}</td>
              <td>{{ fmt(selected.features?.[k], 3) }}</td>
              <td>{{ fmt(row.z[i], 3) }}</td>
              <td>{{ row.mask[i] }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <Pane v-if="row.x" title="时序重采样核验" graphic :name="selected.id + '-grid'"
        ><Plate :columns="2" :panels="waves" /><template #caption
          >将等时网格反变换至原像素尺度。各采样点与原始观测使用同一时间原点。</template
        ></Pane
      >
      <div v-if="row.records.length" class="study-scroll">
        <table class="research-table">
          <caption>
            与选中窗口相交的文稿
          </caption>
          <thead>
            <tr>
              <th>时间 / s</th>
              <th>来源</th>
              <th>整句</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(r, i) in row.records" :key="i">
              <td>{{ fmt(r.start) }} – {{ fmt(r.end) }}</td>
              <td>{{ r.source }}</td>
              <td class="wrapcell">{{ r.text }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
  </div>
</template>
<style scoped>
.pipeline {
  margin-top: 22px;
}
.pipeline .notation {
  margin-block: 12px;
}
</style>
