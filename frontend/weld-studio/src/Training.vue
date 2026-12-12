<script setup>
import { ref, computed } from 'vue'
import {
  studio,
  splitName,
  loadModel,
  useRecord,
  method,
  fmt,
  legend,
  submit,
  recent,
} from './research.js'
import Plate from './Plate.vue'
import { series } from './paper.js'
import Pane from './Pane.vue'
const props = defineProps({ page: String, title: String })
const reinforcement = props.page === 'residual'
const key = ref('all')
const rk = {
  reward: '累计回报',
  ade: '参考跟踪误差 / L',
  feature_mae: '经验特征误差',
  prior_mae: '训练先验偏差',
}
const tk = {
  trajectory: '轨迹损失',
  experience: '差分损失',
  language: '工具调用损失',
  caption: '图文损失',
  ade: '验证集平面误差 / L',
  feature_mae: '验证集特征误差',
  time_mae: '预测时长偏差 / s',
  grad_norm: '梯度范数',
}
const { data: policy, error } = useRecord('policy', () =>
  reinforcement && studio.policy ? { model: studio.model, policy: studio.policy } : null,
)
const report = computed(() => studio.history.model)
const live = computed(() =>
  studio.jobs.running.find(
    (r) => r.name === studio.busy?.output && studio.busy.job === (reinforcement ? 'ppo' : 'train'),
  ),
)
const hist = computed(
  () =>
    live.value?.history ||
    (reinforcement ? policy.value?.history : studio.history.history.trajectory) ||
    [],
)
const metric = computed(() =>
  reinforcement
    ? Object.fromEntries(
        Object.entries(rk).filter(([k]) => k !== 'prior_mae' || hist.value[0]?.train?.prior_mae != null),
      )
    : tk,
)
const short = {
  trajectory: ['轨迹损失', 'Trajectory loss'],
  experience: ['经验差分损失', 'Contrast loss'],
  language: ['工具调用损失', 'Tool loss'],
  grad_norm: ['梯度范数', 'Gradient norm'],
  caption: ['图文损失', 'Caption NLL'],
  ade: reinforcement ? ['参考跟踪偏差', 'ADE / L'] : ['平面偏差', 'ADE / L'],
  feature_mae: ['特征偏差', 'Feature MAE'],
  prior_mae: ['先验偏差', 'Prior MAE'],
  time_mae: ['时长偏差', 'Time MAE / s'],
  reward: ['累计回报', 'Return'],
}
const panels = computed(() => {
  const keys = reinforcement
    ? Object.keys(metric.value)
    : ['trajectory', 'experience', 'language', 'caption', 'ade', 'feature_mae']
  const active = key.value in metric.value ? [key.value] : keys
  return active
    .map((k) => {
      const curve = (validation, fn) =>
        series(
          validation ? '验证集' : '训练集',
          hist.value.map((r) => [r.iteration ?? r.epoch, fn(r)]),
          validation ? 1 : 0,
          { dots: !reinforcement, width: reinforcement ? 2.0 : 2.65, solid: false },
        )
      const lines = reinforcement
        ? [curve(false, (r) => r.train[k]), curve(true, (r) => r.validation[k])]
        : k === 'caption'
          ? [curve(false, (r) => r.caption), curve(true, (r) => r.caption_val)]
          : [curve(['ade', 'feature_mae', 'time_mae'].includes(k), (r) => r[k] ?? r.validation?.[k])]
      return {
        title: short[k][0],
        integer: true,
        xlabel: reinforcement ? 'Update' : 'Epoch',
        ylabel: short[k][1],
        marks: selected.value == null ? [] : [selected.value],
        lines,
      }
    })
    .filter((p) => p.lines.some((s) => s.data.some((row) => Number.isFinite(row[1]))))
})
const captions = computed(() => studio.history.captions || [])
const example = computed(
  () =>
    captions.value.find((x) => x.id === studio.clip) ||
    captions.value.find((x) => x.split === 'train') ||
    captions.value[0],
)
const epochs = ref(7),
  iterations = ref(240),
  seed = ref(81),
  feedback = ref('prior'),
  warning = ref('')
async function launch() {
  warning.value = ''
  try {
    await submit(
      reinforcement
        ? {
            job: 'ppo',
            model: studio.model,
            seed: seed.value,
            iterations: iterations.value,
            feedback: feedback.value,
          }
        : { job: 'train', epochs: epochs.value },
    )
  } catch (e) {
    warning.value = e.message
  }
}
const selected = computed(() =>
  live.value ? null : reinforcement ? policy.value?.info.selected : report.value.selected.epoch,
)
</script>
<template>
  <h1>{{ title }}</h1>
  <p class="lead" v-if="reinforcement">
    从参考轨迹学习逐步补偿。切换反馈方式，查看训练期间每次策略更新的回报和跟踪误差。
  </p>
  <p class="lead" v-else>
    成对示范用于学习连续轨迹，视频画面和对应文字用于图文监督。训练曲线直接读取各轮日志。
  </p>
  <div class="controls">
    <label
      >模型<select :value="studio.model" @change="loadModel($event.target.value)">
        <option v-for="id in studio.overview.models">{{ id }}</option>
      </select></label
    >
    <label v-if="reinforcement && studio.policy"
      >策略<select v-model="studio.policy">
        <option v-for="r in studio.history.policies" :value="r.name">
          {{ legend(r) }} · 种子 {{ r.seed }} · {{ r.iterations }} 轮
        </option>
      </select></label
    >
    <span class="source">{{
      live ? '更新中' : reinforcement ? (policy ? '已完成' : '') : report.backend
    }}</span>
  </div>
  <p v-if="live">
    当前轮次 {{ live.last.epoch || live.last.iteration }}　{{ live.last.last_pair || '' }}　{{
      live.last.step ? '训练步 ' + live.last.step : ''
    }}
  </p>
  <p v-if="error || warning" class="error">{{ error || warning }}</p>
  <Pane
    v-if="hist.length"
    :name="(reinforcement ? studio.policy : studio.model) + '-' + key"
    :title="reinforcement ? 'PPO 策略优化' : 'Fast-RUA 联合微调'"
    graphic
  >
    <template #tools>
      <select aria-label="训练指标" v-model="key">
        <option value="all">全部主要指标</option>
        <option v-for="(n, k) in metric" :value="k">{{ n }}</option>
      </select>
      <a
        v-if="!live"
        :href="
          method(
            reinforcement ? 'iterations' : 'download',
            reinforcement ? { policy: studio.policy } : { id: 'epochs' },
          )
        "
        >日志 ↓</a
      >
    </template>
    <Plate :panels="panels" :columns="panels.length === 4 ? 2 : 3" />
    <template #caption>
      <div class="split">
        <span
          >{{ hist.length }} 轮{{
            selected ? '，灰色竖线为验证集选中的第 ' + selected + ' 轮' : ''
          }}</span
        >
        <span v-if="!live">{{
          reinforcement
            ? policy.info.episodes + ' 个仿真回合'
            : fmt(report.seconds / 60, 1) + ' 分钟　' + report.peak_mib + ' MiB 峰值显存'
        }}</span>
      </div>
    </template>
  </Pane>
  <section class="chapter">
    <h2>{{ reinforcement ? '策略设置' : '训练数据组成' }}</h2>
    <div class="tablebox" v-if="!reinforcement">
      <table>
        <thead>
          <tr>
            <th>监督信号</th>
            <th>训练</th>
            <th>验证</th>
            <th>留出</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>仿真示范对</td>
            <td>{{ report.pair_counts.train }}</td>
            <td>{{ report.pair_counts.val }}</td>
            <td>{{ report.pair_counts.test }}</td>
          </tr>
          <tr>
            <td>人类操作视频图文</td>
            <td>{{ report.archive_caption_count }}</td>
            <td>{{ report.archive_validation_count }}</td>
            <td>—</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div v-if="!reinforcement && example" class="training-clip">
      <div class="controls">
        <label
          >图文样本<select
            aria-label="查看训练图文"
            :value="example.id"
            @change="studio.clip = $event.target.value"
          >
            <option v-for="row in captions" :value="row.id" :key="row.id">
              {{ splitName[row.split] }} · {{ row.id }}
            </option>
          </select></label
        >
        <a href="#experience" @click="studio.clip = example.id">定位原视频 →</a>
      </div>
      <div class="double">
        <figure>
          <img
            :src="method('caption-image', { id: example.id })"
            alt="本轮微调的原始三帧拼图"
            width="288"
            height="128"
          />
          <figcaption>帧序列的 16%、50% 和 84% 位置</figcaption>
        </figure>
        <div>
          <b
            >{{ example.revisions?.length ? '复核讲解' : '视频弱描述' }} ·
            {{ splitName[example.split] }}</b
          >
          <p>{{ example.caption }}</p>
          <p class="caption">
            {{
              example.split === 'train' ? '计入图文损失。' : '仅计算验证指标。'
            }}此样本不提供三维轨迹标签。
          </p>
        </div>
      </div>
    </div>
    <p v-if="!reinforcement">
      {{ report.backend }} · LoRA 秩 {{ report.lora_rank }} ·
      {{ report.trainable.toLocaleString() }} 个可训练参数。视频描述用于文字监督，空间轨迹来自仿真。
    </p>
    <p v-else-if="policy">
      {{ legend(policy.info) }} · 种子 {{ policy.info.seed }} ·
      {{ policy.info.iterations }} 次更新。状态由轨迹误差、参考速度、上次动作和阶段标记构成。
    </p>
    <form @submit.prevent="launch">
      <div class="controls" v-if="reinforcement">
        <label
          >反馈<select v-model="feedback">
            <option value="prior">先验反馈</option>
            <option value="phase">阶段反馈</option>
            <option value="end">终点反馈</option>
            <option value="plain">无经验反馈</option>
          </select></label
        >
        <label
          >轮次<input type="number" v-model.number="iterations" min="1" max="1200" required
        /></label>
        <label>种子<input type="number" v-model.number="seed" min="0" required /></label>
        <button class="primary" :disabled="!!studio.busy">训练新策略</button>
      </div>
      <div v-else class="controls">
        <label>训练轮次<input type="number" v-model.number="epochs" min="1" max="30" required /></label>
        <button class="primary" :disabled="!!studio.busy || !studio.overview.can_generate">
          启动新一轮微调
        </button>
        <span>使用已筛选图文和可用的训练组复核标注</span>
      </div>
    </form>
  </section>
  <details v-if="hist.length">
    <summary>逐轮记录 · {{ hist.length }}</summary>
    <div class="tablebox">
      <table v-if="reinforcement">
        <thead>
          <tr>
            <th>轮次</th>
            <th>训练回报</th>
            <th>验证回报</th>
            <th>验证跟踪误差</th>
            <th>验证特征误差</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in hist" :class="{ current: selected === r.iteration }">
            <td>{{ r.iteration }}</td>
            <td>{{ fmt(r.train.reward, 3) }}</td>
            <td>{{ fmt(r.validation.reward, 3) }}</td>
            <td>{{ fmt(r.validation.ade, 6) }}</td>
            <td>{{ fmt(r.validation.feature_mae, 6) }}</td>
          </tr>
        </tbody>
      </table>
      <table v-else>
        <thead>
          <tr>
            <th>轮次</th>
            <th>步数</th>
            <th>轨迹损失</th>
            <th>差分损失</th>
            <th>图文损失</th>
            <th>验证 ADE</th>
            <th>时长偏差 / s</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in hist" :class="{ current: r.epoch === selected }">
            <td>{{ r.epoch }}</td>
            <td>{{ r.steps }}</td>
            <td>{{ fmt(r.trajectory, 7) }}</td>
            <td>{{ fmt(r.experience, 8) }}</td>
            <td>{{ fmt(r.caption_val, 4) }}</td>
            <td>{{ fmt(r.validation.ade, 6) }}</td>
            <td>{{ fmt(r.validation.time_mae, 5) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </details>
  <div class="next">
    <a :href="reinforcement ? '#transfer' : '#learning'"
      >{{ reinforcement ? '三维仿真' : '查看模型输出' }} →</a
    >
  </div>
</template>
<style scoped>
.training-clip {
  margin: 25px 0;
  padding: 3px 0 20px;
  border-block: 1px solid var(--line);
}
.training-clip img {
  display: block;
  width: 100%;
  max-width: 422px;
  height: auto;
  background: #111;
}
.training-clip p {
  margin-top: 4px;
}
</style>
