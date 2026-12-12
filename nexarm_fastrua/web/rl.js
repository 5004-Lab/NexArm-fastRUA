const $ = id => document.getElementById(id);
const api = '/fastrua/api/rl';
const sims = '/fastrua/api/sim';
const states = {running: '采样中', completed: '已结束', failed: '采样异常', stopped: '已停止', interrupted: '已中断'};
const endReasons = {episode_over: '环境结束', finish: '模型结束', turn_limit: '达到模型轮次上限',
  time_limit: '达到时间上限', gateway_error: '模型通信错误', stopped: '手动停止', error: '执行异常',
  no_tool_call: '模型未返回工具调用'};
const report = $('report');
let key;
let active = false;
let connected = false;
let busy = false;
let batchId = new URLSearchParams(location.search).get('id') ?? '';
let historyKey;
let trialKey;
let selectedTrial;
let currentBatch;
let liveProgress;
let lastProgressRequest = 0;
const views = [...document.querySelectorAll('[data-rollout-view]')];
const media = file => `${sims}/media?path=${encodeURIComponent(file)}`;

for (let index = 0; index < 10; index++) $('task').add(new Option(String(index), String(index)));

function buttons() {
  $('start').disabled = !connected || busy || active;
  $('stop').disabled = !connected || busy || !active;
}

async function request(path, body, timeout = 7000) {
  const options = { cache: 'no-store', signal: AbortSignal.timeout(timeout) };
  if (body !== undefined) {
    key ??= (await request('/fastrua/api/session')).key;
    Object.assign(options, { method: 'POST', headers: {'Content-Type': 'application/json', 'X-Sim-Key': key},
      body: JSON.stringify(body) });
  }
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    if (response.status === 403) key = undefined;
    throw Error(typeof data.detail === 'string' ? data.detail : data.error || '请求失败');
  }
  return data;
}

function renderHistory(history) {
  const version = history.map(row => `${row.id}:${row.state}`).join(',');
  if (version === historyKey) return;
  $('history').replaceChildren(new Option('最新记录', ''), ...history.map(row =>
    new Option(`${row.task} / ${row.seed} · ${states[row.state]}`, row.id)));
  $('history').value = batchId;
  historyKey = version;
}

function bar(value, maximum, suffix, color) {
  const cell = document.createElement('span');
  cell.className = 'rollout-bar-cell';
  const label = document.createElement('span');
  label.textContent = Number.isFinite(value) ? `${value}${suffix}` : '—';
  const track = document.createElement('span');
  track.className = 'rollout-bar-track';
  if (Number.isFinite(value)) {
    const fill = document.createElement('span');
    fill.className = 'rollout-bar-fill' + (value === 0 ? ' zero' : '');
    fill.style.setProperty('--value', `${Math.min(100, value / maximum * 100)}%`);
    fill.style.setProperty('--bar-color', value === 0 ? '#8a4f3c' : color);
    track.append(fill);
  }
  cell.append(label, track);
  return cell;
}

function renderChart(trials) {
  const chart = $('rollout-chart');
  const header = document.createElement('div');
  header.className = 'rollout-chart-header';
  for (const label of ['种子', '奖励 / 1', '物理步', '耗时 (s)']) {
    header.append(Object.assign(document.createElement('span'), { textContent: label }));
  }
  if (!trials.length) {
    const empty = Object.assign(document.createElement('p'), { className: 'rollout-chart-empty', textContent: '等待首条轨迹' });
    chart.replaceChildren(header, empty);
    return;
  }
  const maxSteps = Math.max(1, ...trials.map(trial => trial.steps ?? 0));
  const maxSeconds = Math.max(1, ...trials.map(trial => trial.seconds ?? 0));
  const rows = trials.map(trial => {
    const row = Object.assign(document.createElement('button'), { type: 'button', className: 'rollout-chart-row' });
    row.dataset.trial = trial.id;
    row.onclick = () => selectTrial(trial.id);
    row.title = `种子 ${trial.seed} · ${states[trial.state] ?? trial.state}`;
    row.append(Object.assign(document.createElement('span'), { textContent: String(trial.seed) }),
      bar(trial.reward, 1, '', '#127553'), bar(trial.steps, maxSteps, '', '#0072bd'),
      bar(trial.seconds, maxSeconds, ' s', '#915330'));
    return row;
  });
  chart.replaceChildren(header, ...rows);
}

function progressMetric(name, value, limit) {
  const progress = $(`${name}-progress`);
  const count = $(`${name}-count`);
  progress.hidden = !Number.isFinite(limit);
  if (Number.isFinite(limit) && limit > 0) progress.max = limit;
  if (Number.isFinite(value)) progress.value = value;
  else progress.removeAttribute('value');
  count.textContent = Number.isFinite(value) ? limit ? `${value} / ${limit}` : String(value) : '—';
}

function renderPreview() {
  const batch = currentBatch;
  const trial = batch?.trials.find(item => item.id === selectedTrial) ?? batch?.trials.at(-1);
  const live = batch?.state === 'running' && trial?.state === 'running';
  const metrics = liveProgress?.id === trial?.id ? liveProgress : null;
  $('preview-state').textContent = trial ? `种子 ${trial.seed} · ${live ? '实时渲染' : '结束画面'}` : '等待采样';
  $('rollout-progress').hidden = !trial;
  progressMetric('model', metrics?.turn ?? trial?.turns, batch?.turns);
  progressMetric('step', metrics?.live?.step ?? trial?.steps, metrics?.live?.horizon);
  for (const image of views) {
    const view = image.dataset.rolloutView;
    const source = !trial ? '' : live ? `${sims}/live?id=${trial.id}&view=${view}` : media(`${trial.id}/live/${view}.jpg`);
    if (image.dataset.source === source) {
      if (live && metrics?.live) image.hidden = false;
      continue;
    }
    image.dataset.source = source;
    image.dataset.live = String(Boolean(live));
    image.hidden = true;
    image.nextElementSibling.textContent = !trial ? '等待采样' : live ? '等待场景渲染' : '读取结束画面';
    if (source) image.src = source;
    else image.removeAttribute('src');
  }
  for (const row of $('rollout-chart').querySelectorAll('button')) row.setAttribute('aria-pressed', String(row.dataset.trial === trial?.id));
}

function selectTrial(id) {
  selectedTrial = id;
  renderPreview();
}

function renderBatch(batch) {
  const trials = batch?.trials ?? [];
  if (currentBatch?.id !== batch?.id) selectedTrial = undefined;
  currentBatch = batch;
  const evaluated = trials.filter(trial => Number.isInteger(trial.reward));
  const totalReward = evaluated.reduce((sum, trial) => sum + trial.reward, 0);
  $('summary').textContent = batch ? `${states[batch.state]} · ${batch.task} · 已评估 ${evaluated.length} / ${batch.samples} 条${batch.error ? ' · ' + batch.error : ''}` : '请选择任务和种子，然后开始采样';
  $('reward-summary').textContent = evaluated.length ? `奖励合计 ${totalReward} / ${evaluated.length}` : '暂无评估';
  const version = JSON.stringify(trials);
  if (version !== trialKey) {
    renderChart(trials);
    $('trials').replaceChildren(...trials.map(trial => {
    const row = document.createElement('tr');
    for (const value of [trial.seed, states[trial.state], trial.reward, trial.turns, trial.steps,
      trial.seconds == null ? null : `${trial.seconds} s`, endReasons[trial.reason] ?? trial.reason]) {
      const cell = row.insertCell();
      cell.textContent = value ?? '—';
    }
    const actions = row.insertCell();
    const show = Object.assign(document.createElement('button'), { type: 'button', textContent: '看画面' });
    show.onclick = () => selectTrial(trial.id);
    actions.append(show);
    for (const [file, name] of [[trial.video, '回放'], [trial.transcript, '轨迹']]) {
      if (!file) continue;
      const link = document.createElement('a');
      link.href = media(file);
      link.textContent = name;
      link.target = '_blank';
      link.rel = 'noopener';
      actions.append(link);
    }
    return row;
    }));
  }
  trialKey = version;
  report.hidden = !batch;
  if (batch) report.href = `${api}/status?id=${batch.id}`;
  renderPreview();
  renderBenchmark();
  if (batch?.state === 'running' && Date.now() - lastProgressRequest >= 2600) {
    lastProgressRequest = Date.now();
    const id = trials.at(-1)?.id;
    request(`${sims}/status`).then(data => {
      if (data.id === id && currentBatch?.state === 'running' && currentBatch.trials.at(-1)?.id === id) {
        liveProgress = data;
        renderPreview();
      }
    }).catch(() => {});
  }
}

for (const image of views) {
  image.addEventListener('load', () => { image.hidden = false; });
  image.addEventListener('error', () => {
    image.hidden = true;
    const source = image.dataset.source;
    if (image.dataset.live === 'true' && source) setTimeout(() => {
      if (source === image.dataset.source) image.src = `${source}&at=${Date.now()}`;
    }, 1800);
    else if (source) image.nextElementSibling.textContent = '未保存此视角';
  });
}

async function refresh() {
  try {
    const requestedBatch = batchId;
    const data = await request(`${api}/status${requestedBatch ? '?id=' + encodeURIComponent(requestedBatch) : ''}`);
    if (requestedBatch !== batchId) return;
    connected = true;
    active = data.active;
    $('gpu').textContent = data.resources.gpus.map(gpu => `${gpu.name} · 显存 ${gpu.used_mib} / ${gpu.total_mib} MiB`).join(' · ') || 'GPU 遥测暂不可用';
    const components = Object.entries(data.resources.modules).map(([module, found]) => `${module} ${found ? '可导入' : '未安装'}`).join(' · ');
    $('training').textContent = `${data.resources.training_state} · ${components}`;
    renderHistory(data.history);
    renderBatch(data.batch);
  } catch (error) {
    connected = false;
    $('gpu').textContent = '5090 服务暂不可达';
    $('summary').textContent = error.message;
  } finally {
    buttons();
  }
}

async function operate(action, body) {
  busy = true;
  $('error').hidden = true;
  buttons();
  try {
    await request(`${api}/${action}`, body);
    batchId = '';
    $('history').value = '';
    await refresh();
  } catch (error) {
    $('error').textContent = error.message;
    $('error').hidden = false;
  } finally {
    busy = false;
    buttons();
  }
}

$('rollout-form').addEventListener('submit', event => {
  event.preventDefault();
  if (!busy && !active && connected) operate('start', { task: `${$('suite').value}_t${$('task').value}`,
    seed: $('seed').valueAsNumber, samples: $('samples').valueAsNumber, turns: $('turns').valueAsNumber });
});
$('stop').onclick = () => operate('stop', {});
$('history').onchange = () => { batchId = $('history').value; refresh(); };

async function poll() {
  if (!busy) await refresh();
  setTimeout(poll, document.hidden ? 4500 : 1400);
}

const benchmarks = {
  libero: ['LIBERO', '已部署在线采样；当前批次的有效奖励自动进入统计。'],
  libero_pro: ['LIBERO-PRO', '泛化评测；可导入 Fast-RUA 官方评测结果。'],
  robolab: ['RoboLab-120', '零样本迁移评测；可导入官方 RGB-D 任务结果。'],
  robocasa: ['RoboCasa', '厨房操作评测；可导入官方任务与数据划分。'],
  robotwin: ['RoboTwin 2.0', '双臂操作评测；可导入官方场景结果。'],
  robodojo: ['RoboDojo', '通用抓取评测；可导入官方任务结果。'],
};
for (const [id, [name]] of Object.entries(benchmarks)) $('benchmark-platform').add(new Option(name, id));
const benchmarkChart = $('benchmark-chart');
const imported = new Map();
let benchmarkKey;
let exportRows = [];

function importResult(raw, platform) {
  if (!raw || typeof raw !== 'object' || typeof raw.task !== 'string' || typeof raw.success !== 'boolean') return null;
  const aliases = {'libero-pro': 'libero_pro', libero_plus: 'libero_pro', libero_robotiq: 'libero', robotwin2: 'robotwin'};
  const declared = typeof raw.bench === 'string' ? raw.bench.toLowerCase() : undefined;
  const bench = declared ? aliases[declared] ?? declared : platform;
  if (!Object.hasOwn(benchmarks, bench)) return null;
  const valid = raw.infrastructure_valid !== false && !['gateway_error', 'error', 'exception', 'interrupted'].includes(raw.end);
  const seed = Number.isInteger(raw.seed) || typeof raw.seed === 'string' ? raw.seed : '';
  const suite = typeof raw.suite === 'string' && !raw.task.startsWith(raw.suite + '_') ? raw.suite : undefined;
  const condition = [declared === 'libero_robotiq' ? declared : undefined, suite, raw.split,
    raw.layout_id ?? raw.layout, raw.height_seed, raw.prompt_variant].filter(v => typeof v === 'string' || Number.isFinite(v)).join(' / ');
  const model = raw.settings?.model ?? raw.model;
  return { bench, model: typeof model === 'string' && model ? model : '未声明模型', task: raw.task, seed, condition,
    success: valid ? raw.success : null, seconds: Number.isFinite(raw.seconds) ? raw.seconds : null, source: '官方结果文件' };
}

function sampleId(row) {
  return JSON.stringify([row.task, String(row.seed), row.condition]);
}

function wilson(wins, count) {
  const p = wins / count;
  const z = 1.95996398454;
  const denominator = 1 + z * z / count;
  const center = (p + z * z / (2 * count)) / denominator;
  const margin = z * Math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator;
  return [p, Math.max(0, center - margin), Math.min(1, center + margin)];
}

function chartNode(parent, name, attributes, content) {
  const element = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (content !== undefined) element.textContent = content;
  parent.append(element);
  return element;
}

function renderBenchmark() {
  const bench = $('benchmark-platform').value;
  const batch = currentBatch;
  const key = JSON.stringify([bench, imported.size, batch?.id, batch?.trials.map(trial => trial.reward)]);
  if (key === benchmarkKey) return;
  benchmarkKey = key;
  const input = [...imported.values()].filter(row => row.bench === bench);
  if (bench === 'libero' && batch) {
    for (const trial of batch.trials) {
      if (trial.state === 'running') continue;
      input.push({ bench, model: 'Fast-RUA-4B-SFT', task: batch.task, seed: trial.seed, condition: '',
        success: Number.isInteger(trial.reward) ? trial.reward === 1 : null, seconds: trial.seconds, source: '5090 Rollout' });
    }
  }
  const excluded = input.filter(row => row.success === null).length;
  exportRows = input;
  const datasets = new Map();
  for (const row of input) {
    if (row.success === null) continue;
    if (!datasets.has(row.model)) datasets.set(row.model, new Map());
    // Evaluate each task/seed/protocol once per model.
    datasets.get(row.model).set(sampleId(row), row);
  }
  const first = datasets.values().next().value;
  const common = first ? [...first.keys()].filter(id => [...datasets.values()].every(dataset => dataset.has(id))) : [];
  const series = [...datasets].map(([model, dataset]) => {
    const rows = common.map(id => dataset.get(id));
    const wins = rows.filter(row => row.success).length;
    return { model, n: rows.length, values: rows.length ? wilson(wins, rows.length) : null };
  });
  $('benchmark-platform-note').textContent = benchmarks[bench][1];
  $('benchmark-note').textContent = series.length
    ? `共同任务 / 种子 / 协议 ${common.length} 组 · 线段为 Wilson 95% 区间 · 排除基础设施失败 ${excluded} 条`
    : `暂无有效评测 · 排除基础设施失败 ${excluded} 条`;
  $('benchmark-svg').disabled = !series.some(row => row.n);
  $('benchmark-csv').disabled = !input.length;
  benchmarkChart.replaceChildren();
  const height = Math.max(106, series.length * 33 + 61);
  benchmarkChart.setAttribute('viewBox', `0 0 860 ${height}`);
  chartNode(benchmarkChart, 'rect', { width: 860, height, fill: '#fff' });
  const grid = chartNode(benchmarkChart, 'g', { 'font-family': 'Arial, sans-serif', 'font-size': 13, fill: '#243543' });
  const position = value => 241 + value * 414;
  for (const tick of [0, .25, .5, .75, 1]) {
    chartNode(grid, 'line', { x1: position(tick), x2: position(tick), y1: 10, y2: height - 37, stroke: '#dce2e7' });
    chartNode(grid, 'text', { x: position(tick), y: height - 19, 'text-anchor': 'middle' }, `${tick * 100}%`);
  }
  series.forEach(({ model, n, values }, i) => {
    const y = 28 + i * 33;
    chartNode(grid, 'text', { x: 226, y: y + 4, 'text-anchor': 'end' }, model.length > 27 ? `${model.slice(0, 25)}…` : model);
    if (values) {
      const [p, lo, hi] = values;
      chartNode(grid, 'line', { x1: position(lo), x2: position(hi), y1: y, y2: y, stroke: '#0072bd', 'stroke-width': 2 });
      chartNode(grid, 'circle', { cx: position(p), cy: y, r: 4, fill: '#0072bd' });
      chartNode(grid, 'text', { x: 674, y: y + 4 }, `${(p * 100).toFixed(1)}%  n = ${n}`);
    }
  });
  if (!series.some(row => row.n)) {
    chartNode(grid, 'text', { x: 448, y: 39, 'text-anchor': 'middle', fill: '#607283' },
      series.length ? '各模型暂无共同任务 / 种子 / 协议' : '导入 result.json 后生成图表');
  }
}

$('benchmark-platform').onchange = renderBenchmark;
$('benchmark-import').onchange = async event => {
  const platform = $('benchmark-platform').value;
  let rejected = 0;
  for (const file of event.target.files) {
    try {
      const content = await file.text();
      const parsed = file.name.toLowerCase().endsWith('.jsonl') ? content.split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line)) : JSON.parse(content);
      for (const entry of Array.isArray(parsed) ? parsed : [parsed]) {
        const row = importResult(entry, platform);
        if (!row) { rejected++; continue; }
        imported.set(JSON.stringify([row.bench, row.model, sampleId(row)]), row);
      }
    } catch { rejected++; }
  }
  const feedback = $('benchmark-error');
  feedback.hidden = !rejected;
  feedback.textContent = `${rejected} 项无法解析，请使用官方单回合评测结果。`;
  event.target.value = '';
  benchmarkKey = undefined;
  renderBenchmark();
};

function exportBenchmark(content, type, name) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  Object.assign(document.createElement('a'), { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('benchmark-svg').onclick = () => exportBenchmark(benchmarkChart.outerHTML, 'image/svg+xml;charset=utf-8', 'Fast-RUA-benchmark.svg');
$('benchmark-csv').onclick = () => {
  const keys = ['bench', 'model', 'task', 'seed', 'condition', 'success', 'seconds', 'source'];
  const cell = value => {
    const text = String(value ?? '');
    const safe = typeof value === 'string' && /^\s*[=+@-]/.test(text) ? "'" + text : text;
    return `"${safe.replaceAll('"', '""')}"`;
  };
  const rows = exportRows.map(row => keys.map(key => cell(row[key])).join(','));
  exportBenchmark([keys.join(','), ...rows].join('\n'), 'text/csv;charset=utf-8', 'Fast-RUA-benchmark.csv');
};
renderBenchmark();
if (!document.body.hasAttribute('data-local')) poll();
