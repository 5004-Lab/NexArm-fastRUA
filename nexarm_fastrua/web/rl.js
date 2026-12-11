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
let batchId = '';
let cameraId;
let historyKey;
let trialKey;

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

function renderBatch(batch) {
  const trials = batch?.trials ?? [];
  const evaluated = trials.filter(trial => Number.isInteger(trial.reward));
  const totalReward = evaluated.reduce((sum, trial) => sum + trial.reward, 0);
  $('summary').textContent = batch ? `${states[batch.state]} · ${batch.task} · 奖励 ${totalReward} / ${evaluated.length} · 已返回 ${evaluated.length} / ${batch.samples} 条${batch.error ? ' · ' + batch.error : ''}` : '请选择任务和种子，然后开始采样';
  const version = JSON.stringify(trials);
  if (version !== trialKey) $('trials').replaceChildren(...trials.map(trial => {
    const row = document.createElement('tr');
    for (const value of [trial.seed, states[trial.state], trial.reward, trial.turns, trial.steps,
      trial.seconds == null ? null : `${trial.seconds} s`, endReasons[trial.reason] ?? trial.reason]) {
      const cell = row.insertCell();
      cell.textContent = value ?? '—';
    }
    const actions = row.insertCell();
    for (const [file, name] of [[trial.video, '回放'], [trial.transcript, '轨迹']]) {
      if (!file) continue;
      const link = document.createElement('a');
      link.href = `${sims}/media?path=${encodeURIComponent(file)}`;
      link.textContent = name;
      link.target = '_blank';
      link.rel = 'noopener';
      actions.append(link);
    }
    return row;
  }));
  trialKey = version;
  report.hidden = !batch;
  if (batch) report.href = `${api}/status?id=${batch.id}`;
  const liveId = batch?.state === 'running' ? trials.at(-1)?.id : null;
  if (cameraId !== liveId) {
    cameraId = liveId;
    $('trial-camera').hidden = !liveId;
    if (liveId) $('trial-frame').src = `${sims}/live?id=${liveId}&view=agentview`;
    else $('trial-frame').removeAttribute('src');
  }
}

$('trial-frame').addEventListener('error', () => {
  const id = cameraId;
  if (id) setTimeout(() => {
    if (id === cameraId) $('trial-frame').src = `${sims}/live?id=${id}&view=agentview&at=${Date.now()}`;
  }, 1800);
});

async function refresh() {
  try {
    const data = await request(`${api}/status${batchId ? '?id=' + encodeURIComponent(batchId) : ''}`);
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
