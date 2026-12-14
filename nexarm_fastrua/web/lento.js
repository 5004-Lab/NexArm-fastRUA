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
let instance = '', activeId = null, reconnecting = false;
let toolStatus = null, tcpSample = null, tcpBusy = false, tcpVersion = 0;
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
function connectionNotice(message='') {
  $('#network').hidden = !message;
  set('#network', message);
}
async function api(path, body) {
  const options = {cache:'no-store', signal:AbortSignal.timeout(12000)};
  if (body) Object.assign(options, {method:'POST', headers:{'Content-Type':'application/json', 'X-Sim-Key':token}, body:JSON.stringify(body)});
  let r, data;
  try {
    r = await fetch('/fastrua/api/' + path, options);
    data = await r.json();
  } catch {
    throw new Error(body ? '未收到操作回执，请核对任务状态和现场。不会自动重发操作。' : '工作台连接中断');
  }
  if (!r.ok) throw new Error(data.error || 'HTTP ' + r.status);
  return data;
}
function environment(next, reset=true) {
  execute = next !== 'sim';
  mode = execute ? 'real' : next;
  const sim = mode === 'sim';
  $('#sim-input').hidden = !sim;
  $('#real-input').hidden = sim;
  $('#task').disabled = sim;
  $('#seed').disabled = !sim;
  $('#execute').setAttribute('aria-pressed', execute);
  $('#sim').setAttribute('aria-pressed', sim);
  set('#guard', sim ? 'MuJoCo 闭环 · 不连接真机' : '真机会自动运动，请清空工作区并在现场监看');
  $('#preview').hidden = !sim;
  set('#run', sim ? '运行仿真' : '启动真机自动执行');
  $('#limit').parentElement.hidden = execute;
  $('#limit').min = sim || execute ? 0 : 1;
  if (sim || execute) $('#limit').removeAttribute('max');
  else $('#limit').max = 4;
  if (reset) $('#limit').value = sim ? 8 : execute ? 0 : 3;
  rendered = '';
}
function fieldControls(block) {
  const done = toolStatus?.tcp_verified === true;
  const next = toolStatus?.next_point;
  const enabled = !block && !!token && !done && !!next;
  $('#tcp-panel').hidden = mode !== 'real' || !!selected || !!status?.active;
  $('#tcp-guide').hidden = !next;
  $('#tcp-sample').hidden = !next;
  $('#tcp-sample').disabled = !enabled;
  $('#tcp-save').disabled = !enabled || !tcpSample;
  if (tcpSample && (done || (next && next !== tcpSample.name) || status?.active)) clearSample();
  set('#tcp-heading', done ? 'TCP 核验已通过' : next ?
      '现场核验 TCP · ' + toolStatus.completed + ' / ' + toolStatus.total : '现场核验 TCP');
  set('#tool-check', done ? '启动任务前请移走量具并清空工作区。' : next ?
      '下一点为' + next + '，三维偏差须在 ' + toolStatus.limit_mm + ' mm 以内。' :
      toolStatus?.notice || '正在读取夹持中心核验状态…');
  set('#tcp-sample', tcpBusy ? '处理中…' : tcpSample ? '重新采集' : '采集' + (next || '当前点'));
}
function clearSample() {
  tcpSample = null;
  $('#tcp-form').hidden = true;
  $('#tcp-form').reset();
  $('#tcp-image').removeAttribute('src');
}
function fieldMessage(message, failed=false) {
  $('#tcp-result').hidden = !message;
  $('#tcp-result').classList.toggle('failed', failed);
  set('#tcp-result', message);
}
async function fieldRequest(save) {
  if (tcpBusy || (save ? $('#tcp-save') : $('#tcp-sample')).disabled) return;
  const payload = save ? {
    token:tcpSample.token, x_mm:$('#tcp-x').valueAsNumber, y_mm:$('#tcp-y').valueAsNumber,
    height_mm:$('#tcp-h').valueAsNumber, projection_confirmed:$('#tcp-match').checked
  } : {};
  tcpBusy = true;
  ++tcpVersion;
  fieldMessage('');
  clearSample();
  controls();
  try {
    token = (await api('session')).key;
    const result = await api(save ? 'lento/tcp-verify' : 'lento/tcp-sample', payload);
    if (save) {
      toolStatus = result;
      fieldMessage(result.name + '偏差 ' + result.error_mm.toFixed(2) + ' mm，已保存。' +
        (result.tcp_verified ? '现在可启动真机自动执行，尚未下发动作。' : '请准备下一个点。'));
    } else {
      $('#tcp-image').src = 'data:image/jpeg;base64,' + result.jpeg;
      await $('#tcp-image').decode();
      tcpSample = result;
      set('#tcp-name', result.name + ' · 腕部定格图 · 请保持静止，5 分钟内提交');
      $('#tcp-form').hidden = false;
      $('#tcp-x').focus();
    }
  } catch (e) {
    fieldMessage(e.message, true);
    reconnecting = true;
  } finally {
    ++tcpVersion;
    tcpBusy = false;
    controls();
  }
}
$('#tcp-sample').onclick = () => fieldRequest(false);
$('#tcp-form').onsubmit = e => { e.preventDefault(); fieldRequest(true); };
function controls() {
  const block = busy || tcpBusy || !status || !!status.active || !!selected;
  const available = ['ready','sleeping'].includes(status?.model);
  const allowed = !block && !!token && (mode === 'real' ? toolStatus?.tcp_verified === true : status?.sim);
  fieldControls(block);
  $('#run').disabled = !allowed || !available;
  $('#preview').disabled = !allowed || execute;
  $('#stop').disabled = !activeId || busy || !token || !!selected;
  $('#history').disabled = busy || tcpBusy || !!status?.active;
  for (const id of ['#execute','#sim','#limit','#index','#suite','#speed']) $(id).disabled = block;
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
    img.onload = img.onerror = null;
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
      tile(view, connected ? '/fastrua/api/real/camera?view='+(view === 'wrist' ? 'head' : view)+'&instance='+instance : '',
        '实时', robot ? '未连接' : '正在连接相机…');
    } else tile(view, view === 'depth' ? '' : frame(view), '帧 ' + (job?.frame ?? 0), '等待场景观测');
  }
  const target = job?.turns.findLast(t=>t.action?.name==='ground');
  marker = target?.receipt.error ? null : target?.receipt.xy;
  const focus = target?.receipt.camera || job?.camera;
  const searching = target?.receipt.needs_view && job.state === 'running' && target === job.turns.at(-1);
  const caption = searching ? '重新取景中 · ' + target.action.arg :
    target?.receipt.error ? '未确认目标位置' : target ? target.action.arg : names[focus] || '';
  tile('analysis', frame(focus, target?.receipt.source_frame ?? target?.frame ?? job?.frame), caption, '采集观测或开始推理后显示');
  set('#frame-info', job?.frame != null ? job.note || (job.depth ? 'RGB-D 已配准' : '仅 RGB') : realtime ? '实时预览' : '请选择仿真任务');
}
function oldBoxWarning(t) {
  const r = t?.receipt;
  return r?.outside_workspace && !r.reference && /盒|箱|容器|\b(box|bin|tin|container)\b/i.test(r.query || '')
    ? '旧记录未校验盒口，定位点可能属于其他物体。请勿按该点的偏移量移动盒子。' : '';
}
function resultText(t) {
  const r = t.receipt;
  const warning = oldBoxWarning(t);
  if (warning) return warning;
  if (r.grasp_note && !r.error) return r.grasp_note + '\n实测 TCP  ' + mm(r.fresh_tcp_m || r.tcp_m);
  if (r.unchanged && !r.error) return r.reason + '\n实测 TCP  ' + mm(r.fresh_tcp_m || r.tcp_m);
  if (r.jaw_contact && r.executed && !r.error)
    return '夹爪接触停稳，保持开度 · 夹持状态待画面判断\n实测 TCP  ' + mm(r.fresh_tcp_m || r.tcp_m);
  if (r.error || r.reason || r.refused) {
    const leg = r.segment ? '\n路径段 ' + r.segment + ' / ' + r.segments + ' · 本段目标 ' + mm(r.goal_m) : '';
    const measured = r.tcp_m ? '\n实测 TCP  ' + mm(r.tcp_m) : '';
    const offset = r.error_mm != null ? ' · 偏差 ' + r.error_mm + ' mm' : '';
    const next = r.required_pose_m ? '\n重新规划目标  ' + mm(r.required_pose_m) : '';
    return (r.error || r.reason || r.refused) + leg + measured + offset + next;
  }
  if (r.executed) return '已停稳 · 实测 TCP ' + mm(r.fresh_tcp_m?.length===3?r.fresh_tcp_m:r.tcp_m) +
    (r.error_mm!=null?'\n位置偏差 ' + r.error_mm + ' mm':'');
  if (r.xy) return names[r.camera] + ' · ' + r.query + '\n' + r.engine + (r.selection?' · '+r.selection:'') + (r.xyz_m ? '\n基座 XYZ  ' + mm(r.xyz_m) : '\n归一化坐标  ' + r.xy.join(' / '));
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
    const seeking = t.receipt.needs_view && job.state === 'running' && i === records.length-1;
    const details = (t.views || []).map((view,n) =>
      '取景 ' + (n+1) + ' · ' + view.reason + ' → ' + view.label + ' · ' +
      (view.settled ? 'TCP ' + mm(view.tcp_m) : '未确认停稳'));
    details.push(seeking ? job.message : resultText(t));
    p.textContent = details.join('\n');
    row.append(h, pre, p);
    return row;
  }).reverse();
  $('#turns').replaceChildren(...nodes);
  $('.process-body').scrollTop = 0;
  const timings = records.flatMap(t => [t.timing,t.receipt?.pointing,...(t.view_plans||[]).map(p=>p.timing)]).filter(Boolean);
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
  set('#step-label', '第 ' + job.turn + ' 轮 · ' + (plan.jaw ? (plan.jaw==='open'?'张开夹爪':'闭合夹爪') : '移动机械臂'));
  set('#step-check', plan.jaw ? '当前位置 ' + mm(plan.tcp_m) + ' · 请确认夹爪内外均无人手' :
    'TCP ' + mm(plan.tcp_m) + ' → ' + mm(plan.goal_m) + ' · ' + (plan.waypoints?.length||1) + ' 段' +
    ' · 关节角 ' + plan.joints_deg.join(' / ') + '°');
  set('#review-note', owner?.id === job.id ? '请在现场检查整条路径与桌面净空，远离机械臂。确认后会真实运动。' :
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
  set('#count', job ? '轮次 ' + job.turn + (job.limit ? ' / ' + job.limit : ' · 持续') : '轮次 —');
  set('#elapsed', job ? clock(Math.max(0, Math.round((job.ended || Date.now()/1000) - job.started))) : '00:00');
  set('#outcome', sim && job?.steps != null ? job.steps + ' 步 · ' + (job.success ? '成功' : '未达成') : job ? states[job.state] : '');
  set('#instruction', job?.task || (sim ? '预览场景后显示 LIBERO 的任务指令' : $('#task').value));
  const phase = job?.phase || 'observe';
  document.querySelectorAll('[data-phase]').forEach(el=>el.toggleAttribute('aria-current',el.dataset.phase===phase));
  set('#step-title', job?.state === 'failed' ? '任务中断' : job ? phases[phase] : '等待任务');
  $('#step-title').classList.toggle('failed',job?.state==='failed');
  set('#step-note', oldBoxWarning(job?.turns.at(-1)) || job?.message || (sim ? '先预览初始场景，再由 Lento 逐轮执行。成功与否由仿真器判定。' :
    '输入任务后启动。模型根据两路相机、深度和编码器回执连续执行。请保持页面连接，必要时立即停止。'));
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
    const next = await api('lento/status' + (selected?'?id='+selected:''));
    if (seq !== version) return;
    if (!token || reconnecting || instance !== next.instance) {
      const session = await api('session');
      if (seq !== version) return;
      token = session.key;
      instance = next.instance || '';
    }
    reconnecting = false;
    connectionNotice();
    activeId = next.active;
    status = next;
    if (next.job && (selected || next.active)) {
      if (mode !== next.job.mode || (!next.job.preview && execute !== !!next.job.execute)) environment(next.job.execute?'execute':next.job.mode);
    }
    if (!selected && next.active && next.job.id !== next.active) return;
    render();
  } catch(e) {
    if (seq !== version) return;
    reconnecting = true;
    status = null;
    robot = null;
    connectionNotice(e.message + '，正在自动重连。恢复后只更新状态和画面。');
    set('#connection', '工作台重连中');
    if (mode === 'real' && !selected) cameras();
    controls();
  }
}
async function poll() {
  await refresh();
  setTimeout(poll, reconnecting ? 1100 : status?.active ? 650 : 4000);
}
async function device() {
  if (mode==='real' && !selected && !document.hidden && !tcpBusy) {
    const seq = tcpVersion;
    const [current, readiness] = await Promise.all([
      api('real/status').catch(()=>null),
      api('lento/readiness').catch(()=>({notice:'夹持中心核验状态不可用，正在重连'}))
    ]);
    if (seq === tcpVersion) {
      robot = current;
      if (readiness.tcp_verified === false && toolStatus?.tcp_verified === true) fieldMessage('');
      toolStatus = readiness;
      if (toolStatus.tcp_verified == null && !activeId) reconnecting = true;
      if (status) render();
    }
  }
  setTimeout(device, 2500);
}
async function submit(preview=false, stop=false) {
  if (busy) return;
  busy = true;
  error();
  controls();
  try {
    const payload = {mode, task:$('#task').value.trim(), execute:execute && !preview, automatic:execute && !preview, fast:$('#speed').value==='fast',
      limit:execute ? (preview ? 1 : 0) : Number($('#limit').value),
      bench:'libero_' + $('#suite').value + '_t' + $('#index').value, seed:Number($('#seed').value), preview};
    if (stop) await api('lento/stop', {id:activeId});
    else {
      // A robot gateway restart can rotate the key without restarting the GPU service.
      token = (await api('session')).key;
      owner = await api('lento/start',payload);
      if (payload.automatic && owner.owner) maintain(owner);
    }
  } catch(e) { error(e.message); reconnecting=true; }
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
async function maintain(lease) {
  if (owner !== lease) return;
  try { if ((await api('lento/live',lease)).ended) { await refresh(); return; } }
  catch(e) {
    if (status?.active===lease.id) await refresh();
    if (status?.active!==lease.id) return;
  }
  if (owner===lease && (!status?.active || status.active===lease.id)) {
    if (status?.job?.id===lease.id && status.job.state!=='running') return;
    setTimeout(()=>maintain(lease),800);
  }
}
for (const id of ['sim','execute']) $('#'+id).onclick = () => { environment(id); error(); render(); };
$('#wall-mode').onclick = () => {
  const enabled = document.body.classList.toggle('wall-mode');
  $('#wall-mode').setAttribute('aria-pressed', enabled);
  set('#wall-mode',enabled?'退出大屏':'大屏模式');
};
document.addEventListener('keydown',e=>{if (e.key==='Escape' && document.body.classList.contains('wall-mode')) $('#wall-mode').click();});
window.addEventListener('online', () => refresh());
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
environment('execute');
poll();
device();
