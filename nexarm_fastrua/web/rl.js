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

async function request(path, body) {
  const options = { cache: 'no-store', signal: AbortSignal.timeout(7000) };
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
poll();
