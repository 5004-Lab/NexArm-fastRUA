'use strict';
const $ = selector => document.querySelector(selector);
const set = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };
const base = '/fastrua/api/lento/';
const states = {running:'运行中', done:'已结束', stopped:'已停止', failed:'运行失败'};
const names = {external:'外部相机', wrist:'腕部 RGB', depth:'D405 深度图'};
const phases = {observe:'采集观测', policy:'模型推理', ground:'目标定位', review:'等待现场确认', action:'动作执行', result:'任务结果'};
const modelNames = {ready:'推理服务就绪', sleeping:'推理服务待机，首次调用将加载权重', loading:'模型加载中', offline:'模型服务未连接'};
const mm = xyz => xyz?.length === 3 ? xyz.map(x => Math.round(x * 1000)).join(' / ') + ' mm' : '—';
const clock = seconds => [Math.floor(seconds/60), Math.floor(seconds%60)].map(x=>String(x).padStart(2,'0')).join(':');
const gb = n => (n/1e9).toFixed(1);
let mode = 'real', selected = '', token = '', busy = false, status, job, robot, version = 0;
let rendered = '', historyStamp = '', marker = null;
let execute = false, owner = null, confirming = false;
const live = new Map();
const samples = [];
function transfer(files) {
  const now = Date.now();
  if (!samples.length || now - samples.at(-1).time >= 1000) samples.push({time:now, size:files.bytes});
  while (samples.length > 1 && now - samples[0].time > 60000) samples.shift();
  const seconds = (now - samples[0].time)/1000;
  const speed = (files.bytes - samples[0].size)/seconds;
  let info = '下载权重 ' + gb(files.bytes) + ' / ' + gb(files.total) + ' GB';
  if (seconds >= 8 && speed > 0) {
    info += ' · ' + (speed/1e6).toFixed(1) + ' MB/s';
    const mins = Math.ceil((files.total-files.bytes)/speed/60);
    if (seconds >= 20 && mins > 0) info += ' · 预计还需 ' + mins + ' 分钟';
  }
  return info;
}
const options = Array.from({length:10}, (_, n) => new Option('T' + n, n));
$('#index').append(...options);
function error(message='') {
  $('#error').hidden = !message;
  set('#error', message);
}
async function api(path, body) {
  const options = {cache:'no-store', signal:AbortSignal.timeout(12000)};
  if (body) Object.assign(options, {method:'POST', headers:{'Content-Type':'application/json', 'X-Sim-Key':token}, body:JSON.stringify(body)});
  const r = await fetch('/fastrua/api/' + path, options);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || 'HTTP ' + r.status);
  return data;
}
function environment(next, reset=true) {
  execute = next === 'execute';
  mode = execute ? 'real' : next;
  const sim = mode === 'sim';
  $('#sim-input').hidden = !sim;
  $('#real-input').hidden = sim;
  $('#task').disabled = sim;
  $('#seed').disabled = !sim;
  $('#real').setAttribute('aria-pressed', !sim && !execute);
  $('#execute').setAttribute('aria-pressed', execute);
  $('#sim').setAttribute('aria-pressed', sim);
  set('#guard', sim ? 'MuJoCo 闭环 · 不连接真机' : execute ? '现场逐步确认 · 每步最多 40 mm' : '只读相机与位姿 · 不下发动作');
  set('#preview', sim ? '预览场景' : '采集观测');
  set('#run', sim ? '运行仿真' : execute ? '推理并规划' : '开始推理');
  $('#limit').max = sim || execute ? 20 : 4;
  if (reset) $('#limit').value = sim ? 8 : execute ? 15 : 3;
  rendered = '';
}
function controls() {
  const block = busy || !status || !!status.active || !!selected;
  const available = ['ready','sleeping'].includes(status?.model);
  const allowed = !block && !!token && (mode === 'real' || status?.sim);
  $('#run').disabled = !allowed || !available;
  $('#preview').disabled = !allowed;
  $('#stop').disabled = !status?.active || busy || !token || !!selected;
  $('#history').disabled = busy || !!status?.active;
  for (const id of ['#real','#execute','#sim','#limit','#index','#suite','#speed']) $(id).disabled = block;
  $('#task').disabled = block || mode === 'sim';
  $('#seed').disabled = block || mode !== 'sim';
  $('#new').hidden = !selected;
}
function point() {
  const img = $('#analysis img'), pin = $('#point');
  pin.hidden = !marker || img.hidden || !img.naturalWidth;
  if (pin.hidden) return;
  const scale = Math.min(img.clientWidth/img.naturalWidth,img.clientHeight/img.naturalHeight);
  pin.style.left = (img.clientWidth/2 + (marker[0]/1000-.5)*img.naturalWidth*scale) + 'px';
  pin.style.top = (img.clientHeight/2 + (marker[1]/1000-.5)*img.naturalHeight*scale) + 'px';
}
new ResizeObserver(point).observe($('#analysis .wall-frame'));
function tile(name, src, label, placeholder) {
  const el = $('#'+name), img = el.querySelector('img'), empty = el.querySelector('.placeholder');
  const stream = src?.includes('/real/camera?');
  function visible(show) {
    img.hidden = !show;
    empty.hidden = show;
    el.querySelector('.wall-caption span').textContent = show ? label : '';
    empty.textContent = src ? '正在读取画面…' : placeholder;
    if (name === 'analysis') point();
  }
  if (!src) {
    live.delete(name);
    img.removeAttribute('src');
    visible(false);
    return;
  }
  if (img.getAttribute('src') === src) {
    if (img.naturalWidth) visible(true);
    if (!stream || img.naturalWidth || Date.now()-(live.get(name)||0) < 8000) return;
  }
  img.onload = () => visible(true);
  img.onerror = () => {
    img.removeAttribute('src');
    visible(false);
    empty.textContent = stream ? '画面中断，等待重连' : '观测图像暂不可用';
  };
  live.set(name, Date.now());
  img.src = src;
  visible(false);
}
function cameras() {
  const realtime = mode === 'real' && !selected;
  $('.camera-wall').classList.toggle('static', !realtime);
  set('#view-title', selected ? '历史观测' : realtime ? '真机画面' : '仿真画面');
  const frame = (view, n=job?.frame) => job?.cameras?.includes(view) ?
    base + 'frame?' + new URLSearchParams({id:job.id, view, n}) : '';
  for (const [view,key] of Object.entries({external:'external',wrist:'realsense_rgb',depth:'depth'})) {
    if (realtime) {
      const connected = robot?.cameras?.[key]?.status === 'live';
      tile(view, connected ? '/fastrua/api/real/camera?view='+(view === 'wrist' ? 'head' : view) : '',
        '实时', robot ? '未连接' : '正在连接相机…');
    } else tile(view, view === 'depth' ? '' : frame(view), '帧 ' + (job?.frame ?? 0), '等待场景观测');
  }
  const target = job?.turns.findLast(t=>t.receipt?.xy);
  marker = target?.receipt.xy;
  const focus = target?.receipt.camera || job?.camera;
  const caption = target ? target.action.arg : names[focus] || '';
  tile('analysis', frame(focus, target?.frame ?? job?.frame), caption, '采集观测或开始推理后显示');
  set('#frame-info', job?.frame != null ? job.note || (job.depth ? 'RGB-D 已配准' : '仅 RGB') : realtime ? '实时预览' : '请选择仿真任务');
}
function resultText(t) {
  const r = t.receipt;
  if (r.error || r.reason || r.refused) return r.error || r.reason || r.refused;
  if (r.executed) return '已停稳 · TCP ' + mm(r.tcp_m) + ' · 夹爪 ' + r.jaw_ticks + ' 计数' + (r.partial?' · 分段移动':'');
  if (r.xy) return names[r.camera] + ' · ' + r.query + '\n' + r.engine + (r.xyz_m ? '\n基座 XYZ  ' + mm(r.xyz_m) : '\n归一化坐标  ' + r.xy.join(' / '));
  if (r.tcp_m) return (r.blocked ? '路径受阻' : r.reached ? '已到达' : '仿真反馈') + ' · ' + (r.steps || 0) + ' 步\nTCP  ' + mm(r.tcp_m) + '\n夹爪开度  ' + (r.width_m*1000).toFixed(1) + ' mm';
  return '等待反馈…';
}
function turns() {
  const records = job?.turns || [];
  const key = JSON.stringify(records);
  if (rendered === key) return;
  rendered = key;
  const nodes = records.map((t,i) => {
    const row = document.createElement('section'), h = document.createElement('h3');
    const pre = document.createElement('pre'), p = document.createElement('p'), stamp = document.createElement('span');
    h.textContent = '第 ' + (i+1) + ' 轮';
    stamp.textContent = t.timing.seconds + ' s';
    h.append(stamp);
    pre.textContent = t.code;
    p.textContent = resultText(t);
    row.append(h, pre, p);
    return row;
  }).reverse();
  $('#turns').replaceChildren(...nodes);
  $('.process-body').scrollTop = 0;
  const timings = records.flatMap(t => [t.timing,t.receipt?.pointing]).filter(Boolean);
  const seconds = timings.reduce((n,t)=>n+t.seconds,0);
  const tokens = timings.reduce((n,t)=>n+(t.tokens||0),0);
  set('#metrics', timings.length ? '累计推理 ' + seconds.toFixed(2) + ' s · 输出 ' + tokens + ' tokens' : '推理用时与输出长度将在此显示');
}
function reviewStep() {
  const plan = job?.pending;
  const show = execute && !selected && job?.id === status.active && job?.phase === 'review' && !!plan;
  $('#review').hidden = !show;
  $('#confirm').disabled = !show || confirming || busy || owner?.id !== job?.id;
  if (!show) return;
  const left = Math.max(0, Math.ceil(job.expires - Date.now()/1000));
  set('#step-label', '第 ' + job.turn + ' 轮 · ' + (plan.jaw ? (plan.jaw==='open'?'张开夹爪':'闭合夹爪') : '移动机械臂'));
  set('#step-check', plan.jaw ? '当前位置 ' + mm(plan.tcp_m) + ' · 请确认夹爪内外均无人手' :
    'TCP ' + mm(plan.tcp_m) + ' → ' + mm(plan.goal_m) + (plan.partial?' · 仅执行本段':'') +
    ' · 关节角 ' + plan.joints_deg.join(' / ') + '°');
  set('#review-note', owner?.id === job.id ? '请在现场检查路径与桌面净空，远离机械臂。确认后会真实运动，剩余 ' + left + ' 秒。' :
    '需要在发起本次任务的页面确认。');
}
function render() {
  job = status.job?.mode === mode ? status.job : null;
  if (job && !selected && !status.active && !!job.execute !== execute && !job.preview) job = null;
  const running = job?.state === 'running', sim = mode === 'sim', files = status.files;
  const ready = ['ready','sleeping'].includes(status.model);
  const preparation = !files.converted && files.bytes ? (files.done === 18 ? '正在校验或转换模型' :
    transfer(files)) : modelNames[status.model];
  set('#status', running ? job.message : selected ? '历史记录 · ' + states[job.state] :
    (!ready ? preparation : modelNames[status.model]) + (job ? ' · ' + states[job.state] : ''));
  $('#status-dot').className = 'dot' + (job?.state==='failed'?' failed':ready || running?' running':'');
  const arm = robot?.robot;
  set('#connection', sim ? 'LIBERO · MuJoCo' : arm?.connected ? '已连接 · ' + Number(arm.voltage).toFixed(2) + ' V' : '真机未连接');
  set('#pose', 'TCP ' + mm(job?.tcp || (!sim && arm?.tcp?.map(v=>v/1000))));
  set('#count', job ? '轮次 ' + job.turn + ' / ' + job.limit : '轮次 —');
  set('#elapsed', job ? clock(Math.max(0, Math.round((job.ended || Date.now()/1000) - job.started))) : '00:00');
  set('#outcome', sim && job?.steps != null ? job.steps + ' 步 · ' + (job.success ? '成功' : '未达成') : job ? states[job.state] : '');
  set('#instruction', job?.task || (sim ? '预览场景后显示 LIBERO 的任务指令' : $('#task').value));
  const phase = job?.phase || 'observe';
  document.querySelectorAll('[data-phase]').forEach(el=>el.toggleAttribute('aria-current',el.dataset.phase===phase));
  set('#step-title', job?.state === 'failed' ? '任务中断' : job ? phases[phase] : '等待任务');
  $('#step-title').classList.toggle('failed',job?.state==='failed');
  set('#step-note', job?.message || (sim ? '先预览初始场景，再由 Lento 逐轮执行。成功与否由仿真器判定。' :
    '采集当前画面，或让 Lento 根据两路 RGB 图像生成下一步建议。定位使用腕部相机的配准深度。'));
  $('#download').hidden = !job || running;
  if (job) $('#download').href = base + 'record?id=' + job.id;
  set('#log', JSON.stringify({model:status.model, weights:files, perception:status.perception, run:job}, null, 2));
  const stamp = status.history.map(h=>h.id+h.state+h.task).join();
  if (stamp !== historyStamp) {
    const list = status.history.filter(h=>h.state!=='running').map(h=>new Option(
      new Date(h.started*1000).toLocaleString('zh-CN',{hour12:false}) + ' · ' + (h.execute?'执行':h.mode === 'real'?'观测':'仿真') + ' · ' + h.task.slice(0,28), h.id));
    $('#history').replaceChildren(new Option('当前任务',''),...list);
    $('#history').value = selected;
    historyStamp = stamp;
  }
  controls();
  reviewStep();
  cameras();
  turns();
}
async function refresh() {
  const seq = ++version;
  try {
    if (!token) token = (await api('session')).key;
    const next = await api('lento/status' + (selected?'?id='+selected:''));
    if (seq !== version) return;
    status = next;
    if (next.job && (selected || next.active)) {
      if (mode !== next.job.mode || (!next.job.preview && execute !== !!next.job.execute)) environment(next.job.execute?'execute':next.job.mode);
    }
    if (!selected && next.active && next.job.id !== next.active) return;
    render();
  } catch(e) {
    if (seq !== version) return;
    status = null;
    error(e.message);
    controls();
  }
}
async function poll() {
  await refresh();
  setTimeout(poll, status?.active ? 650 : 4000);
}
async function device() {
  if (mode==='real' && !selected && !document.hidden) {
    try {robot = await api('real/status');} catch {robot = null;}
    if (status) render();
  }
  setTimeout(device, 2500);
}
async function submit(preview=false, stop=false) {
  if (busy) return;
  busy = true;
  error();
  controls();
  try {
    const payload = {mode, task:$('#task').value.trim(), execute:execute && !preview, fast:$('#speed').value==='fast',
      limit:execute && preview ? 1 : Number($('#limit').value),
      bench:'libero_' + $('#suite').value + '_t' + $('#index').value, seed:Number($('#seed').value), preview};
    if (stop) await api('lento/stop', {id:status.active});
    else owner = await api('lento/start',payload);
  } catch(e) { error(e.message); token=''; }
  finally { busy=false; await refresh(); }
}
$('#task-form').onsubmit = e => {e.preventDefault(); if (!$('#run').disabled) submit();};
$('#preview').onclick = () => { if ($('#limit').reportValidity() && $('#seed').reportValidity()) submit(true); };
$('#stop').onclick = () => submit(false,true);
$('#history').onchange = e => { selected=e.target.value; error(); refresh(); };
$('#new').onclick = () => { $('#history').value=''; selected=''; error(); refresh(); };
$('#confirm').onclick = async () => {
  if (confirming || $('#confirm').disabled || !owner?.owner || owner.id!==job?.id || selected) return;
  confirming=true;
  $('#confirm').disabled=true;
  try { await api('lento/confirm',{id:job.id,turn:job.turn,owner:owner.owner}); }
  catch(e) { error(e.message); }
  finally { await refresh(); confirming=false; }
};
for (const id of ['sim','real','execute']) $('#'+id).onclick = () => { environment(id); error(); render(); };
$('#wall-mode').onclick = () => {
  const enabled = document.body.classList.toggle('wall-mode');
  $('#wall-mode').setAttribute('aria-pressed', enabled);
  set('#wall-mode',enabled?'退出大屏':'大屏模式');
};
document.addEventListener('keydown',e=>{if (e.key==='Escape' && document.body.classList.contains('wall-mode')) $('#wall-mode').click();});
environment('real');
poll();
device();
