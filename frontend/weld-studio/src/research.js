import { reactive, computed, markRaw, shallowRef, watch, ref, onScopeDispose } from 'vue'

import { numberIndex } from './videoNumbers.js'
export const root = '/fastrua/rl/'
export const studio = reactive({
  overview: null,
  report: null,
  seek: null,
  version: '',
  model: '',
  policy: '',
  selected: '',
  clip: '',
  motionId: '',
  motionIndex: 0,
  generated: '',
  history: null,
  busy: null,
  modelError: '',
  jobs: { running: [], recent: [] },
  simRun: null,
})
const videoNumbers = computed(() => numberIndex(studio.overview?.clips || []))
export const videoNo = (id) => videoNumbers.value.get(id) || id
export function rememberVideo(page, id) {
  const number = videoNo(id)
  localStorage.setItem('weld-video-' + page, number)
  const link = new URL(location.href)
  if (link.searchParams.has('clip') || link.searchParams.has('video')) {
    link.searchParams.delete('clip')
    link.searchParams.set('video', number)
    history.replaceState(history.state, '', link)
  }
}
export const sample = computed(() => studio.overview?.samples?.find((d) => d.id === studio.selected))
export const trackId = computed(() => studio.generated || studio.selected)
export const stageTitle = { before: '进入前', during: '变化段', after: '离开后' }
export const videoStageTitle = { before: '准备', during: '操作', after: '结束' }
export const condition = { width_step: '局部增宽', uniform: '等宽基准', curvature_step: '曲率变化' }
export const primitives = {
  advance: '推进',
  weave: '摆动',
  pause: '停留',
  lift: '提枪',
  orient: '调姿',
}
export const quality = {
  tracked: '已有稳定轨迹',
  untracked: '无稳定轨迹',
  pending: '待分析',
  whole: '全段候选',
  partial: '局部候选',
  image: '图像跟踪',
  review: '待复核',
}
export const fields = ['推进速率', '横向幅度', '相对频率', '停留比例', '相对高度', '工作角', '前进角']
export const splitName = { train: '训练', val: '验证', test: '留出', archive: '存档' }
export const names = ['纵向位移', '横向位移', '法向高度', '工作角', '前进角']
export const inks = ['#006fb3', '#db5d17', '#008273', '#99559c', '#233955', '#75879a']
export const fmt = (x, k = 2) => (x == null || !Number.isFinite(+x) ? '—' : (+x).toFixed(k))
export const signed = (x, k = 3) =>
  x == null
    ? '—'
    : Math.abs(+x) < 1e-4 && +x !== 0
      ? (+x).toExponential(1)
      : (+x > 0 ? '+' : '') + fmt(x, k)
export const axisScale = (i, length) => (i < 3 ? length : 180 / Math.PI)
export const legend = (p) =>
  p.prior_sha256 || p.prior
    ? '先验反馈'
    : !(p.skill_weight ?? p.skill)
      ? '无经验反馈'
      : p.feedback === 'end'
        ? '终点反馈'
        : '阶段反馈'
export const label = (r) =>
  [
    studio.overview.geometry[r.geometry] || r.geometry,
    r.operator?.replace('SIM-', ''),
    r.pair?.slice(-2),
    r.side,
  ]
    .filter(Boolean)
    .join(' · ')
export const url = (page, params = {}) =>
  root + 'research/live/' + page + '?' + new URLSearchParams(params)
export const method = (page, params = {}) => url(page, { model: studio.model, ...params })
export const download = (name, blob) => {
  const link = document.createElement('a'),
    uri = URL.createObjectURL(blob)
  link.download = name
  link.href = uri
  link.click()
  setTimeout(() => URL.revokeObjectURL(uri), 1500)
}
export function csv(filename, rows) {
  const quote = (x) => '"' + String(x ?? '').replaceAll('"', '""') + '"'
  download(
    filename + '.csv',
    new Blob(['\ufeff', rows.map((r) => r.map(quote).join(',')).join('\r\n')], {
      type: 'text/csv;charset=utf-8',
    }),
  )
}
export function downloadJson(name, row) {
  download(name + '.json', new Blob([JSON.stringify(row, null, 2)], { type: 'application/json' }))
}
export async function request(page, query = {}, body = null, signal) {
  const response = await fetch(url(page, query), {
    signal,
    ...(body
      ? {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Weld-Key': studio.overview.key },
          body: JSON.stringify(body),
        }
      : {}),
  })
  if (!response.ok) {
    let r = await response.json().catch(() => ({}))
    throw Error(r.error || r.detail?.[0]?.msg || '无法取得记录 ' + response.status)
  }
  return page === 'execute' ? response : response.json()
}
export async function* simulate(body, signal) {
  const response = await request('execute', {}, body, signal)
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let tail = ''
  try {
    while (true) {
      const chunk = await reader.read()
      if (chunk.done) break
      const lines = (tail + chunk.value).split('\n')
      tail = lines.pop()
      for (const line of lines) {
        const e = JSON.parse(line)
        if (e.event === 'error') throw Error(e.data)
        yield e
      }
    }
  } finally {
    reader.releaseLock()
  }
}
export async function load(id = '') {
  const [data, report] = await Promise.all([
    request('overview'),
    request('discovery', id ? { id } : {}),
  ])
  studio.overview = markRaw(data)
  studio.report = report ? markRaw(report) : null
  studio.version = id
  if (data.research) {
    if (!data.samples.some((x) => x.id === studio.selected)) {
      studio.selected = (
        data.samples.find((r) => r.split === 'test' && r.geometry === 'arc' && r.side === 'B') ||
        data.samples[0]
      ).id
    }
    if (!data.models.includes(studio.model)) {
      studio.model = data.selected
      studio.policy = data.policy
    }
  }
  if (!data.clips.some((v) => v.id === studio.clip)) {
    studio.clip =
      [...(report?.clips || [])].sort((a, b) => b.segments.length - a.segments.length)[0]?.id ||
      data.clips[0]?.id ||
      ''
  }
  if (data.research && (!studio.history || studio.history.name !== studio.model))
    await loadModel(studio.model)
}
export async function loadModel(name) {
  const r = await request('model', { model: name })
  if (name !== studio.model) studio.generated = ''
  studio.model = name
  studio.history = markRaw(r)
  if (!r.policies.some((p) => p.name === studio.policy)) studio.policy = r.policies[0]?.name || ''
  if (studio.generated && !r.generated.includes(studio.generated)) studio.generated = ''
}
export function select(id) {
  studio.selected = id
  studio.generated = ''
}
export function useRecord(page, query) {
  const data = shallowRef(),
    error = ref(''),
    loading = ref(false),
    refresh = ref(0)
  watch(
    () => [query(), refresh.value],
    async ([q], _, clean) => {
      const controller = new AbortController()
      clean(() => controller.abort())
      data.value = null
      error.value = ''
      loading.value = q !== null
      if (q === null) return
      try {
        const r = await request(page, q, null, controller.signal)
        if (!controller.signal.aborted) data.value = r
      } catch (e) {
        if (e.name !== 'AbortError') error.value = e.message
      } finally {
        if (!controller.signal.aborted) loading.value = false
      }
    },
    { immediate: true },
  )
  return { data, error, loading, reload: () => refresh.value++ }
}
export const jobLabels = {
  recognize: '运枪手法识别',
  pilot: '小样本训练',
  train: '联合微调',
  generate: '参考轨迹生成',
  ppo: '残差策略训练',
  discover: '经验发现',
  extract: '重新跟踪',
}
export async function submit(body) {
  const job = await request('job', {}, body)
  studio.busy = job
  return job.id
}
export const recent = ref(null)
let polling = false
export async function poll() {
  if (polling) return
  polling = true
  try {
    const jobs = await request('jobs')
    studio.jobs = markRaw(jobs)
    if (
      studio.overview &&
      jobs.teaching_count > studio.overview.clips.filter((r) => r.dataset === 'teaching').length
    ) {
      const videos = await request('teaching')
      const archive = studio.overview.clips.filter((r) => r.dataset !== 'teaching')
      studio.overview = markRaw({ ...studio.overview, clips: [...archive, ...videos] })
    }
    const done = jobs.recent.find((x) => x.id === studio.busy?.id)
    if (done) {
      recent.value = done
      if (done.status === 'complete' && !['pilot', 'recognize'].includes(done.job)) {
        await load(['extract', 'discover'].includes(done.job) ? '' : studio.version)
        if (done.job === 'train') await loadModel(done.output)
        if (done.job === 'ppo' || done.job === 'generate') {
          await loadModel(studio.model)
          if (done.job === 'generate' && studio.history.generated.includes(done.output))
            studio.generated = done.output
          if (done.job === 'ppo' && studio.history.policies.some((p) => p.name === done.output))
            studio.policy = done.output
        }
      }
    }
    studio.busy = jobs.active
    studio.modelError = ''
  } catch (e) {
    studio.modelError = e.message
  } finally {
    polling = false
  }
}
export function usePlayback(count, duration) {
  const frame = ref(0),
    playing = ref(false),
    speed = ref(1)
  let handle
  function stop() {
    playing.value = false
    cancelAnimationFrame(handle)
  }
  function play() {
    if (playing.value) {
      stop()
      return
    }
    if (frame.value >= count.value - 1) frame.value = 0
    if (count.value < 2) return
    playing.value = true
    let elapsed = (frame.value * duration.value) / (count.value - 1)
    let last = performance.now()
    const step = (now) => {
      elapsed += ((now - last) * speed.value) / 1000
      last = now
      frame.value = Math.min(
        count.value - 1,
        Math.round(((count.value - 1) * elapsed) / duration.value),
      )
      if (frame.value >= count.value - 1) {
        stop()
        return
      }
      handle = requestAnimationFrame(step)
    }
    handle = requestAnimationFrame(step)
  }
  function seek(i) {
    stop()
    frame.value = Math.max(0, Math.min(i, count.value - 1))
  }
  onScopeDispose(stop)
  return { frame, playing, speed, stop, play, seek }
}
