<script setup>
import { shallowRef, watch, ref, computed, onUnmounted } from 'vue'
import { fmt } from './research.js'
import { contextData, arms, experiments, modes, contextRoot } from './contextStudy.js'
import ContextPaths from './ContextPaths.vue'
const fromRoute = () => (location.hash.split('/')[2] === 'legacy' ? 'legacy' : 'test')
const split = ref(fromRoute())
const refresh = () => {
  split.value = fromRoute()
}
window.addEventListener('hashchange', refresh)
onUnmounted(() => window.removeEventListener('hashchange', refresh))
const h = ref(1),
  index = ref(0),
  data = shallowRef(),
  failed = ref(''),
  target = ref('ade')
const legacy = computed(() => split.value === 'legacy')
watch(
  split,
  async (s, _, cleanup) => {
    let stale = false
    cleanup(() => {
      stale = true
    })
    data.value = null
    failed.value = ''
    index.value = 0
    try {
      const d = await contextData(s)
      if (!stale) data.value = d
    } catch (err) {
      if (!stale) failed.value = err.message
    }
  },
  { immediate: true },
)
const fields = [
  ['ade', 'ADE'],
  ['fde', 'FDE'],
  ['shape', '行程比偏差'],
  ['radius', '最大偏移误差'],
  ['amplitude', '摆幅 / %D'],
  ['frequency', '频率 / Hz'],
  ['dwell', '停留 / s'],
  ['slowMismatch', '低速错时率'],
  ['velocity', '增量误差'],
]
const ci = computed(() => data.value.paired[h.value][target.value])
const nVideo = computed(() => new Set(data.value.references.map((r) => r.source)).size)
</script>
<template>
  <nav class="trial-tabs">
    <a href="#results">全部实验</a><a href="#results/case">6.1　案例分析</a
    ><a href="#results/comparison">6.3　对比实验</a><a href="#results/stage">6.8　动作阶段预测</a
    ><a href="#results/context" aria-current="page">6.9　情境驱动的经验选择</a>
    <a href="#results/intent">6.10　空间推进预测</a>
  </nav>
  <section class="prose context-study">
    <h2>6.9　情境驱动的经验选择</h2>
    <p>
      多个示范的换向时刻不同，直接平均容易抵消摆动。我们分别检验经验选择能否提高位置精度，单段示范能否恢复动作节律，以及观测更新能否抑制累积偏差。
    </p>
    <div class="agent-row">
      <label
        >样本集
        <select v-model="split" aria-label="情境样本集">
          <option v-for="(v, k) in experiments" :key="k" :value="k">{{ v }}</option>
        </select></label
      >
      <label
        >更新间隔
        <select v-model.number="h" aria-label="更新间隔">
          <option v-for="k in [1, 4, 32]" :key="k" :value="k">{{ modes[k] }}</option>
        </select></label
      >
      <a :href="contextRoot + split + '.csv'" download>逐窗指标 CSV</a
      ><a :href="contextRoot + 'context-study.zip'" download>模型及完整记录</a>
    </div>
    <p v-if="!data" role="status">{{ failed || '读取原始坐标及模型输出…' }}</p>
    <template v-else>
      <h3>预测时域的影响</h3>
      <p>
        {{ nVideo }} 部原片，{{ data.references.length }} 个窗口。{{
          legacy
            ? '沿用先导实验的光流点，首帧至各帧独立匹配。画面亮区可能漂移。'
            : '固定教学集窗口和时钟，使用各时刻最近一次已采到的亮区位置。前 17 点确定是否扣除镜头位移，未使用双向平滑。'
        }}{{ split === 'test' ? '沿用既有测试原片，本轮属于复验。' : '' }}
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            表 6.9a　逐窗均值 · 五个种子 · 行程比以 1 为理想值
          </caption>
          <thead>
            <tr>
              <th>方式</th>
              <th>局部情境 ADE</th>
              <th>末点保持 ADE</th>
              <th>无图 ADE</th>
              <th>行程比</th>
              <th>首步方向余弦</th>
              <th>停留误差 / s</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="k in [32, 4, 1]" :key="k" :class="{ highlight: h === k }">
              <th>
                <button class="textbtn" @click="h = k">{{ modes[k] }}</button>
              </th>
              <td>{{ fmt(data.scores[k].real.ade, 5) }}</td>
              <td>{{ fmt(data.scores[k].hold.ade, 5) }}</td>
              <td>{{ fmt(data.scores[k].none.ade, 5) }}</td>
              <td>{{ fmt(data.scores[k].real.length, 3) }}</td>
              <td>{{ fmt(1 - data.scores[k].real.directionLoss, 3) }}</td>
              <td>{{ fmt(data.scores[k].real.dwell, 3) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        整段预测仅在第 32 点做一次决策。滚动预测每隔 1 或 4
        点接收新观测，须在同一行比较。行程比由拼接坐标计算，包含观测更新造成的跳变。方向余弦只比较每次决策的第一步，零位移记为
        0。
      </p>
      <h3>逐窗轨迹核对</h3>
      <div class="agent-row">
        <label
          >片段
          <select aria-label="核对片段" v-model.number="index">
            <option v-for="(r, i) in data.references" :key="r.code" :value="i">{{ r.code }}</option>
          </select></label
        >
        <button class="textbtn" :disabled="!index" @click="index--">上一窗</button
        ><span>{{ index + 1 }} / {{ data.references.length }}</span
        ><button class="textbtn" :disabled="index + 1 === data.references.length" @click="index++">
          下一窗
        </button>
      </div>
      <ContextPaths :key="split" :data="data" :index="index" :legacy="legacy" v-model:h="h" />
      <h3>经验选择的贡献</h3>
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            表 6.9b　{{
              modes[h]
            }}
            · 误差越低越好
          </caption>
          <thead>
            <tr>
              <th>方案</th>
              <th v-for="[k, label] in fields" :key="k">{{ label }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(s, k) in data.scores[h]" :key="k" :class="{ highlight: k === 'real' }">
              <th>{{ arms[k] }}</th>
              <td v-for="[m] in fields" :key="m">
                {{ fmt(s[m], m === 'ade' || m === 'fde' ? 5 : 4) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        D 表示图像对角线长度。行程比偏差指逐窗 |预测行程 / 参照行程 − 1|。{{
          legacy && h === 32 ? '原图条件策略采用先导实验第 8 轮、种子 42，仅作历史参照。' : ''
        }}
      </p>
      <label
        >原片配对统计
        <select v-model="target">
          <option v-for="[k, label] in fields" :key="k" :value="k">{{ label }}</option>
        </select></label
      >
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            表 6.9c　对照误差减局部情境误差 · 按原片等权抽样 5,000 次
          </caption>
          <thead>
            <tr>
              <th>对照</th>
              <th>原片差值</th>
              <th>95% 区间</th>
              <th>改善原片</th>
              <th>方向</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(v, key) in ci" :key="key">
              <th>{{ arms[key] }}</th>
              <td>{{ fmt(v.delta, 6) }}</td>
              <td>[{{ fmt(v.lo, 6) }}, {{ fmt(v.hi, 6) }}]</td>
              <td>{{ v.wins }} / {{ v.n }}</td>
              <td>
                {{
                  legacy
                    ? '仅作描述'
                    : v.lo > 0
                      ? '情境模型误差较低'
                      : v.hi < 0
                        ? '对照误差较低'
                        : '未能区分'
                }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <h3>长时推进的方向估计</h3>
      <p>
        根据前 32
        点估计整体推进方向，将训练示范旋转到同一方向，再按轨迹形状、速度、动作阶段及画面相似度检索
        24 段示范。验证集给出的长时分支权重为
        {{ fmt(data.alpha * 100, 0) }}%。错配推进保留权重，替换整段示范。
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            长时推进的误差差值 · 对照减长时推进 · 95% 原片配对区间
          </caption>
          <thead>
            <tr>
              <th>对照</th>
              <th>平均位置 ADE</th>
              <th>终点位置 FDE</th>
              <th>终点改善原片</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(v, key) in data.trendPairs.fde" :key="key">
              <th>{{ key === 'local' ? arms.real : arms[key] }}</th>
              <td v-for="z in [data.trendPairs.ade[key], v]" :key="z.delta">
                {{ fmt(z.delta, 5) }} [{{ fmt(z.lo, 5) }}, {{ fmt(z.hi, 5) }}]
              </td>
              <td>{{ v.wins }} / {{ v.n }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-if="split === 'test'">
        与错配推进相比，长时检索在 46
        部原片上减小了终点误差。平均位置误差的配对区间仍包含零，轨迹中段存在偏差。与末点保持相比，两项区间均包含零。
      </p>
      <h3>整段动作的节律恢复</h3>
      <p>
        选取首步权重最高的训练示范，在局部运动坐标系提取去趋势残差，固定起终点。系数
        {{ fmt(data.gain, 1) }} 在验证集选择，要求平均位置误差增幅不超过
        5%，再最小化行程比偏差。错相对照只替换同窗示范的相位。多尺度续写把相同残差叠加在长时推进上。最大偏移比为两条轨迹距共同起点最远距离的比值。
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            表 6.9d　32 点整段预测 · 不读取后续观测
          </caption>
          <thead>
            <tr>
              <th>方案</th>
              <th>ADE ↓</th>
              <th>FDE ↓</th>
              <th>行程比</th>
              <th>最大偏移比</th>
              <th>摆幅误差 / %D</th>
              <th>频率误差 / Hz</th>
              <th>停留误差 / s</th>
              <th>方向余弦 ↑</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="k in ['real', 'detail', 'scrambled', 'trend', 'crossed', 'multiscale']"
              :key="k"
            >
              <th>{{ arms[k] }}</th>
              <td
                v-for="m in [
                  'ade',
                  'fde',
                  'length',
                  'reach',
                  'amplitude',
                  'frequency',
                  'dwell',
                  'directionLoss',
                ]"
                :key="m"
              >
                {{
                  fmt(
                    m === 'directionLoss' ? 1 - data.scores[32][k][m] : data.scores[32][k][m],
                    m === 'ade' ? 5 : 3,
                  )
                }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-if="split === 'test'">
        多尺度续写的行程比为 0.86，但最大偏移比仅有
        0.57，局部往复掩盖了整体位移不足。逐点更新的位置误差低于同频率的末点保持，但相对无图、打乱组的
        ADE
        差值区间均跨零。加入示范残差后，行程更接近实测，停留时间误差降低，位置误差却增加。错相残差也能恢复行程，说明仅凭总行程接近无法确认模型学到了换向时刻。
      </p>
      <details>
        <summary>训练协议及检索机制</summary>
        <p>
          训练集 202 部原片、373 窗，验证集 47 部、78 窗，测试集 66 部、109 窗。另留出先导实验 3
          部、7 窗，剔除训练集中同源的 4 窗。使用冻结的 Fast-RUA
          画面特征，重新拟合四态隐马尔可夫模型及解码头。每组独立训练 5 次，每次 20
          轮，按验证损失选择权重。
        </p>
        <p>
          以最近 16 点的运动、阶段后验及画面距离检索 24
          个异源窗口。网络根据候选分歧决定四段权重。打乱组把同一训练窗内的续段循环错位，无图组关闭全部示范路径，运动组查找候选时只使用运动距离。每次根据已经结束的历史首步预测调整本段增益，范围
          0–1.25。
        </p>
        <p>
          评估对象为预先筛选的二维教学轨迹。弧光亮度、遮挡及镜头变化都会影响跟踪。未验证三维操作精度。
        </p>
      </details>
    </template>
  </section>
</template>
<style scoped>
.context-study .agent-row {
  flex-wrap: wrap;
}
.context-study td,
.context-study th {
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.context-study .highlight {
  background: #e7f3fd;
}
.context-study caption {
  text-align: left;
}
</style>
