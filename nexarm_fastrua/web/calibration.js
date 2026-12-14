const $ = (id) => document.getElementById(id);
const apiRoot = '/fastrua/api/real/calibration/';
const modes = {
  tcp: {camera:'腕部 D405', view:'head', hint:'自动四姿态标定 · 外部相机选点，腕部 RGB-D 测量。普通十字仅适用于手动模式。'},
  wrist: { camera: '腕部 D405', view: 'head', hint: '固定桌面棋盘，清空机械臂工作区后点击「自动标定」。系统自动调整取景、采样并计算留出误差。' },
  external: { camera: '固定外部 RGB 相机', view: 'external', hint: '固定外部相机，把棋盘刚性安装在末端。采集多个位置、距离及倾斜角度，覆盖画面不同区域。' },
  rgbd: { camera: '腕部 D405', view: 'head', hint: '固定桌面棋盘，清空机械臂工作区后可自动采集近、中、远距离。深度验证需要至少 50 mm 的距离跨度。' },
};
const names = ['J1 底座', 'J2 肩部', 'J3 肘部', 'J4 腕部俯仰', 'J5 腕部滚转'];
let mode = 'wrist';
let id = '';
let selected = '';
let token;
let depth = false;
let data = {};
let pending;
let generation = 0;

function el(kind, text, css) {
  const node = document.createElement(kind);
  if (text !== undefined) node.textContent = text;
  if (css) node.className = css;
  return node;
}

function endpoint(action, params = {}) {
  return `${apiRoot}${action}?${new URLSearchParams({ id, ...params })}`;
}

async function json(url, options) {
  const response = await fetch(url, { cache: 'no-store', ...options });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `HTTP ${response.status}`);
  return result;
}

function feedback(message, error = false) {
  $('feedback').textContent = message;
  $('feedback').dataset.error = error;
}

function stamp(seconds) {
  return new Date(seconds * 1000).toLocaleString('zh-CN', { hour12: false });
}

function updateCamera() {
  const current = modes[mode];
  const tcpMode = mode === 'tcp';
  document.querySelector('.calibration-main').classList.toggle('tcp-mode',tcpMode);
  $('pivot-tools').hidden = $('pivot-result').hidden = $('pivot-external').hidden = !tcpMode;
  if (tcpMode) {
    if (!$('pivot-external').hasAttribute('src')) $('pivot-external').src = '/fastrua/api/real/camera?view=external';
  } else {
    $('reference-clear').hidden = $('reference-mark').hidden = true;
    $('pivot-external').removeAttribute('src');
    $('sample-head').innerHTML = sampleHeaders;
  }
  const view = depth && mode !== 'external' ? 'depth' : current.view;
  const source = `/fastrua/api/real/camera?view=${view}`;
  if ($('live').getAttribute('src') !== source) $('live').src = source;
  $('camera-label').textContent = current.camera;
  $('setup-hint').textContent = current.hint;
  $('live-label').textContent = view === 'depth' ? 'D405 实时深度' : 'RGB 实时画面';
  $('view-toggle').hidden = mode === 'external';
  $('view-toggle').textContent = depth ? '查看 RGB' : '查看深度';
  for (const button of $('modes').children) button.setAttribute('aria-pressed', String(button.dataset.mode === mode));
}

function updateSessions() {
  const options = [new Option('选择会话', '')];
  for (const session of data.sessions || []) {
    if (session.mode === mode) options.push(new Option(`${stamp(session.created_at)} · ${session.columns}×${session.rows} / ${session.square_mm} mm`, session.id));
  }
  const session = data.session;
  if (session && !options.some((option) => option.value === session.id)) {
    options.push(new Option(`${stamp(session.created_at)} · ${session.columns}×${session.rows} / ${session.square_mm} mm`, session.id));
  }
  const menu = $('session');
  const signature = options.map((option) => option.value).join(',');
  if (menu.dataset.options !== signature) {
    menu.replaceChildren(...options);
    menu.dataset.options = signature;
  }
  menu.value = id;
  $('session-info').textContent = session ? `当前棋盘 ${session.columns}×${session.rows} 个内角点，每格 ${session.square_mm} mm` : '';
  $('export').hidden = !session;
  if (session) $('export').href = endpoint('export');
}

function selectSample(identifier) {
  selected = identifier;
  const sample = (data.samples || []).find((item) => item.id === identifier);
  $('preview').hidden = !sample?.image;
  if (sample?.image) {
    const url = endpoint('image', { name: sample.image });
    if ($('preview').getAttribute('src') !== url) $('preview').src = url;
  } else {
    $('preview').removeAttribute('src');
  }
  $('preview-empty').hidden = Boolean(sample?.image);
  $('preview-empty').textContent = sample?.error || '等待采集';
  $('preview-label').textContent = sample ? `${sample.id.replace('sample-', '#')} · ${sample.image?.endsWith('corners.jpg') ? '棋盘角点' : '采集画面'}` : '采集画面';
  $('sample-detail').hidden = !sample?.feedback;
  $('sample-details').textContent = sample?.feedback ? JSON.stringify({ TCP_mm: sample.tcp_mm, 六轴反馈: sample.feedback }, null, 2) : '';
  for (const row of $('samples').rows) row.dataset.selected = String(row.dataset.id === identifier);
}

function renderSamples() {
  const samples = data.samples || [];
  const valid = samples.filter((sample) => !sample.error && !sample.excluded).length;
  const required = data.session?.min_samples;
  $('count').textContent = required ? `有效 ${valid} / 至少 ${required}` : '';
  $('samples-empty').hidden = Boolean(samples.length);
  const signature = JSON.stringify([id, samples]);
  if ($('samples').dataset.rendered !== signature) {
    $('samples').dataset.rendered = signature;
    $('samples').replaceChildren(...samples.toReversed().map((sample) => {
      const row = el('tr');
      row.dataset.id = sample.id;
      const open = el('button', `#${sample.id.split('-')[1]}`);
      open.addEventListener('click', () => selectSample(sample.id));
      const first = el('td');
      first.append(open);
      const quality = sample.error || (sample.depth_summary
        ? `${sample.depth_summary.distance_mm.toFixed(0)} mm · 有效深度 ${sample.depth_summary.valid_percent.toFixed(0)}%`
        : sample.validation_reprojection_max_px == null ? `${sample.resolution?.join('×') || '—'} · 完整棋盘`
          : `留出重投影 ${sample.validation_reprojection_max_px.toFixed(2)} px`);
      const action = el('td');
      if (!sample.error) {
        const exclude = el('button', sample.excluded ? '加入求解' : '排除');
        exclude.dataset.exclude = '';
        exclude.addEventListener('click', () => operate('exclude', { sample: sample.id, excluded: !sample.excluded }));
        action.append(exclude);
      }
      row.append(first, el('td', stamp(sample.at)), el('td', sample.error ? '采集失败' : sample.excluded ? '已排除' : '有效', sample.error ? 'bad-text' : ''), el('td', quality), action);
      return row;
    }));
    const latest = data.automatic?.active ? samples.findLast((sample) => !sample.error) : null;
    selectSample(latest?.id || (samples.some((sample) => sample.id === selected) ? selected : samples.at(-1)?.id || ''));
  }
  return [valid, required];
}

function renderReport() {
  const report = data.report;
  const badge = $('verdict');
  badge.textContent = data.stale ? '样本已变化 · 待复算' : report ? (report.passed ? '精度验证通过' : '未通过') : '待采集';
  badge.dataset.state = report && !data.stale ? (report.passed ? 'good' : 'bad') : '';
  $('metrics').replaceChildren(...(report?.checks || []).map((check) => {
    const item = el('li');
    item.append(el('span', check.label), el('strong', `${check.value.toFixed(2)} ${check.unit}`, check.passed ? '' : 'bad-text'),
      el('small', `${check.passed ? '通过' : '超限'} · ${check.rule} ${check.threshold}`));
    return item;
  }));
  const steps = report?.steps || (report?.error ? [report.error] : []);
  $('calculation-steps').replaceChildren(...steps.map((step) => el('li', step, report?.error ? 'bad-text' : '')));
  $('scope').hidden = !report?.calibration;
  $('scope').textContent = mode === 'rgbd' ? '此报告验证本机工厂 RGB-D 几何在采样距离内的精度。' : '此报告验证留出姿态的几何精度。末端与真实工件的对准需做独立物理验收。';
  $('report-detail').hidden = !report;
  $('report-json').textContent = report ? JSON.stringify(report, null, 2) : '';
  const reports = data.calculations || [];
  $('report-history').hidden = !reports.length;
  const history = reports.map((entry) => {
    const item = el('li');
    const link = el('a', `${stamp(entry.at)} · ${entry.passed ? '通过' : '未通过'}`);
    link.href = endpoint('report', { name: entry.filename });
    link.download = entry.filename;
    item.append(link);
    return item;
  });
  $('reports').replaceChildren(...history);
}

function motionSummary(m) {
  const parts = [stamp(m.at), 'J' + m.joint + ' ' + (m.delta_deg > 0 ? '+' : '') + m.delta_deg + '°'];
  if (m.actual_deg != null) parts.push('实测 ' + m.actual_deg + '° / 目标 ' + m.target_deg + '°');
  if (m.error) parts.push(m.error);
  else if (m.residual_deg != null) parts.push('已停稳，偏差 ' + m.residual_deg + '°');
  if (m.tcp_mm) parts.push('TCP ' + triplet(m.tcp_mm));
  return parts.join(' · ');
}

function renderMotions() {
  const list = data.motions || [], latest = list[0], note = $('jog-feedback');
  const moving = pending === 'jog' || data.busy === 'jog';
  note.dataset.error = !moving && !!latest?.error;
  note.textContent = moving ? '正在点动，等待停稳回执…' : latest ? '上次点动 · ' + motionSummary(latest) : '';
  const rows = list.map(m => el('p', motionSummary(m), m.error ? 'bad-text' : ''));
  $('motions').replaceChildren(...(rows.length ? rows : [el('p', '等待点动。', 'empty')]));
}

function canResume() {
  return data.session?.id === id && ['failed', 'stopped', 'interrupted'].includes(data.automatic?.stage)
    && (!data.report || data.stale) && data.samples?.some((sample) => !sample.error && !sample.excluded);
}

let collecting = false, sampling = null, sampleNote = '', sampleId = '';
let resumeAfter = null, stopGeneration = 0;
const triplet = xyz => xyz ? xyz.map(n => n.toFixed(2)).join(' / ') + ' mm' : '—';
const sampleHeaders = $('sample-head').innerHTML;

// Only explicit one-shot selection submits an image location. The server must identify the marker again.
const external = $('pivot-external');
let reference = null, referenceSession;

let selectionUntil = 0, watchKey = '', watching = false;
const selecting = () => performance.now() < selectionUntil;

function clearSelection() {
  selectionUntil = 0;
  external.classList.remove('selecting');
}

$('tcp-print').onclick = () => { clearSelection(); render(); window.print(); };
$('tcp-select').onclick = () => {
  if (selecting()) clearSelection();
  else {
    selectionUntil = performance.now() + 30000;
    setReference(null);
    collecting = false;
    setTimeout(() => { if (!selecting() && mode === 'tcp') render(); }, 30050);
  }
  render();
};

async function keepOnline() {
  if (!watchKey || watching || document.hidden || mode !== 'tcp') return;
  const key = watchKey;
  watching = true;
  try {
    const res = await post('tcp-watch', {watch:key});
    if (!res.active && key === watchKey) watchKey = '';
  } catch {
    feedback('标定页面与设备通信异常，请现场确认停稳。', true);
  } finally { watching = false; }
}
setInterval(keepOnline, 850);

function leaveAutomatic() {
  clearSelection();
  if (watchKey || pending === 'tcp-auto') {
    watchKey = '';
    ++stopGeneration;
    if (token) fetch(apiRoot+'stop', {
      method:'POST', keepalive:true, headers:{'Content-Type':'application/json','X-Sim-Key':token},
      body:JSON.stringify({id})
    }).catch(()=>{});
  }
}
window.addEventListener('pagehide', leaveAutomatic);
document.addEventListener('visibilitychange', () => {
  if (document.hidden) leaveAutomatic();
  else if (mode === 'tcp') render();
});

async function startAutomatic(x, y) {
  if (pending || document.hidden || !selecting() || $('tcp-select').disabled) return;
  clearSelection();
  collecting = false;
  pending = 'tcp-auto';
  const serial = stopGeneration;
  feedback('');
  render();
  try {
    const res = await post('tcp-auto', {click:[x,y]}, serial);
    if (serial !== stopGeneration || document.hidden || mode !== 'tcp') return;
    referenceSession = res.id;
    setReference({x,y});
    watchKey = res.watch;
    await keepOnline();
  } catch (e) {
    feedback(e.message, true);
    token = undefined;
  } finally {
    pending = undefined;
    await refresh().catch(e=>feedback(e.message,true));
  }
}

function imageBox() {
  if (!external.naturalWidth || !external.naturalHeight) return null;
  const rect = external.getBoundingClientRect();
  const scale = Math.min(rect.width / external.naturalWidth, rect.height / external.naturalHeight);
  if (!scale) return null;
  const width = external.naturalWidth * scale, height = external.naturalHeight * scale;
  return { rect, width, height, left: (rect.width-width)/2, top: (rect.height-height)/2 };
}

function drawReference() {
  if (mode !== 'tcp') return;
  const box = imageBox(), mark = $('reference-mark');
  const locked = data.pivot?.phase === 'automatic' || pending === 'tcp-auto' ||
    (!!data.pivot?.samples?.length && data.pivot.phase !== 'active');
  external.classList.toggle('selecting', selecting());
  external.classList.toggle('markable', !locked);
  $('reference-clear').hidden = !reference || locked;
  $('preview-label').textContent = '外部相机 · ' + (reference ?
    (locked ? '参考点标记已锁定' : '已标记参考点，可点击重选') :
    (locked ? '请对准首次采集的实体点' : '点击标定台顶面十字中心，可选'));
  if (selecting()) $('preview-label').textContent = '点击 23 号标记中心即启动真机自动标定';
  mark.hidden = !reference || !box;
  if (mark.hidden) return;
  mark.style.left = (box.left + reference.x * box.width) + 'px';
  mark.style.top = (box.top + reference.y * box.height) + 'px';
}

function setReference(point) {
  reference = point;
  try {
    if (point && referenceSession) sessionStorage.setItem('tcp-reference', JSON.stringify({id:referenceSession, point}));
    else sessionStorage.removeItem('tcp-reference');
  } catch { /* Private browsing can disable storage. */ }
  drawReference();
}

function displayReference(session) {
  if (session !== referenceSession) {
    referenceSession = session;
    reference = null;
    try {
      const saved = JSON.parse(sessionStorage.getItem('tcp-reference'));
      if (session && saved?.id === session) reference = saved.point;
    } catch { /* The marker is optional. */ }
  }
  drawReference();
}

external.addEventListener('click', e => {
  const box = imageBox();
  if (!box || !external.classList.contains('markable') || mode !== 'tcp') return;
  const x = (e.clientX-box.rect.left-box.left)/box.width, y = (e.clientY-box.rect.top-box.top)/box.height;
  if (x < 0 || x > 1 || y < 0 || y > 1) return;
  if (selecting()) {
    if (e.isTrusted && e.button === 0) startAutomatic(x,y);
  } else setReference({x,y});
});
$('reference-clear').onclick = () => setReference(null);
external.addEventListener('load', drawReference);
new ResizeObserver(drawReference).observe(external);

function renderPivot(busy, ready) {
  const rec = data.pivot || {}, check = data.check || {}, rows = rec.samples || [];
  const open = rec.phase === 'collecting', pendingConfig = rec.phase === 'verifying';
  const auto = rec.phase === 'automatic' || pending === 'tcp-auto';
  const waiting = auto || open || pendingConfig || rec.phase === 'failed';
  const canSelect = !waiting || (open && !rows.length && !collecting);
  if (busy || !ready || !canSelect) clearSelection();
  $('tcp-select').disabled = !!busy || !ready || !canSelect;
  $('tcp-print').disabled = !!busy;
  $('tcp-select').setAttribute('aria-pressed', String(selecting()));
  $('tcp-select').textContent = selecting() ? '取消点选' : '启用点选自动标定';
  $('tcp-auto-tools').dataset.armed = selecting();
  $('tcp-auto-tools').dataset.moving = auto;
  $('tcp-select-hint').textContent = auto ? '自动标定中 · 保持页面可见，随时可停止运动' :
    selecting() ? '已启用 30 秒 · 点击右侧 23 号标记即开始，真机会自动运动' :
    !canSelect ? '结束当前会话后可重新点选' : '点选默认关闭。请清空工作区，现场监看。';
  $('tcp-position').textContent = rec.goal_mm ? '标记基座 XYZ ' + triplet(rec.marker_mm) +
    '  ·  空中参考点 XYZ ' + triplet(rec.goal_mm) : '';
  const passed = rec.phase === 'active' && check.tcp_verified === true;
  const last = data.motions?.[0];
  if (!open || sampleId !== rec.id || (last?.error && resumeAfter !== last.at)) collecting = false;
  id = rec.id || '';
  $('pivot-start').hidden = $('pivot-prepare').hidden = waiting || selecting();
  $('pivot-start').disabled = $('pivot-prepare').disabled = !!busy || !ready;
  $('pivot-pause').hidden = !open || selecting();
  $('pivot-pause').textContent = collecting ? '暂停采集' : '继续自动采集';
  $('pivot-undo').hidden = !waiting || !rows.length || !!rec.method;
  $('pivot-cancel').hidden = !waiting || auto;
  for (const key of ['pivot-undo','pivot-cancel','pivot-pause']) $(key).disabled = !!busy;
  $('export').hidden = !rec.id;
  if (id) $('export').href = endpoint('export');
  $('pivot-message').dataset.error = !!rec.error;
  $('pivot-message').textContent = auto ? rec.message || '正在启动自动标定…' : open ? (collecting ? sampleNote || '等待姿态停稳' : '采集已暂停') :
    rec.error || (passed ? '已保存并通过复核，尚未启动任务' : rec.id ? check.notice || '正在复核' : '等待选择参考点');
  $('pivot-progress').replaceChildren(...['姿态 1','姿态 2','姿态 3','姿态 4','保存与复核'].map((label, i) => {
    const done = i < rows.length || passed;
    const item = el('li', (done ? '✓ ' : '') + label);
    item.dataset.state = done ? 'done' : (i === rows.length && waiting ? 'next' : '');
    return item;
  }));
  $('preview').hidden = $('preview-empty').hidden = true;
  displayReference(waiting ? id : '');
  if (rec.click && waiting && !reference) setReference({x:rec.click[0], y:rec.click[1]});
  $('count').textContent = rows.length + ' / 4';
  $('sample-head').replaceChildren(...['姿态','时间','原始 TCP (mm)','J1–J5 实测角 (°)','残差'].map(s=>el('th',s)));
  $('samples-empty').hidden = !!rows.length;
  $('samples').replaceChildren(...rows.map((s,i) => {
    const tr = el('tr');
    const values = [String(i+1),stamp(s.at),triplet(s.tcp_mm),s.feedback.slice(0,5).map(pair=>(pair[1]/10).toFixed(1)).join(' / '),
      rec.fit ? rec.fit.errors_mm[i].toFixed(2)+' mm' : '—'];
    tr.append(...values.map(v=>el('td',v)));
    return tr;
  }));
  $('samples').dataset.rendered = 'tcp';
  $('verdict').textContent = passed ? '已生效' : auto ? '自动调姿采集' : pendingConfig ? '待复核通过' : rec.phase === 'failed' ? '标定中断' :
    rec.phase === 'active' ? '等待重新核验' : open ? (collecting ? '采集中' : '已暂停') : '待采集';
  $('verdict').dataset.state = passed ? 'good' : rec.error || check.phase === 'mismatch' ? 'bad' : '';
  $('pivot-offset').textContent = triplet(rec.fit?.offset_mm);
  $('pivot-point').textContent = triplet(rec.fit?.reference_mm);
  $('pivot-fit').textContent = rec.fit ? rec.fit.max_mm.toFixed(2)+' mm' : '—';
  $('pivot-check').textContent = rec.error || (rec.fit ?
    [check.notice, check.details, check.retry_s != null ? '等待自动重采' : ''].filter(Boolean).join(' · ') :
    '四点采齐后自动计算，使用现场深度与留出姿态复核。通过前保留原配置。');
  $('pivot-link').hidden = !passed;
  $('calculation-steps').replaceChildren();
  $('auto-log').hidden = $('auto-progress').hidden = true;
}

async function pivotCommand(action, autoCollect = true) {
  if (pending || mode !== 'tcp') return;
  pending = action;
  collecting = false;
  render();
  try {
    if (sampling) await sampling;
    const res = await post(action, {});
    sampleId = res.id || '';
    resumeAfter = null;
    if (action === 'tcp-start' || action === 'tcp-cancel') {
      referenceSession = sampleId;
      setReference(action === 'tcp-start' ? reference : null);
    }
    collecting = autoCollect && action === 'tcp-start';
    sampleNote = res.message || '';
    feedback('');
  } catch (err) {
    feedback(err.message, true);
    token = undefined;
  } finally {
    pending = undefined;
    await refresh().catch(e=>feedback(e.message,true));
  }
}

async function samplePose() {
  if (mode !== 'tcp' || !collecting || pending || document.hidden || sampling || sampleId !== id) return;
  const active = id;
  try {
    sampling = post('tcp-tick', {resume_after: resumeAfter});
    const result = await sampling;
    if (active !== id || mode !== 'tcp' || pending || !collecting) return;
    sampleNote = result.message;
    if (result.paused) {
      collecting = false;
      feedback(sampleNote, true);
      await refresh();
    } else if (result.phase) {
      if (result.phase !== 'collecting') collecting = false;
      await refresh();
    } else $('pivot-message').textContent = sampleNote;
  } catch (e) {
    sampleNote = e.message;
    if (mode === 'tcp') $('pivot-message').textContent = sampleNote;
    token = undefined;
  } finally { sampling = null; }
}

$('pivot-start').onclick = () => pivotCommand('tcp-start');
$('pivot-prepare').onclick = () => pivotCommand('tcp-start', false);
$('pivot-cancel').onclick = () => pivotCommand('tcp-cancel');
$('pivot-undo').onclick = () => pivotCommand('tcp-undo');
$('pivot-pause').onclick = () => {
  collecting = !collecting;
  resumeAfter = collecting ? data.motions?.[0]?.at ?? null : null;
  sampleId = id;
  sampleNote = '';
  render();
};
setInterval(samplePose, 750);

function render() {
  const pivotMode = mode === 'tcp';
  let valid, required;
  if (!pivotMode) {
    updateSessions();
    [valid, required] = renderSamples();
    renderReport();
  }
  const robot = data.robot || {};
  const ready = robot.connected && robot.power_ok && robot.hz > 0 && !robot.moving && !robot.operator_busy && !robot.read_only;
  const busy = pending || (data.busy !== 'tcp-tick' && data.busy) || data.real_active;
  if (pivotMode) renderPivot(busy, ready);
  renderMotions();
  const status = $('robot-status');
  status.textContent = !robot.connected ? '六轴反馈未连接' : !robot.power_ok ? '供电未就绪' : robot.moving ? '机械臂运动中' : robot.operator_busy || data.real_active ? '机械臂被占用' : '六轴反馈在线';
  status.dataset.state = ready ? 'good' : 'bad';
  $('tcp').textContent = robot.connected && robot.tcp ? `TCP ${robot.tcp.map((v) => Number(v).toFixed(1)).join(' / ')} mm` : 'TCP —';
  const tool = robot.tool_pose;
  $('tool-pose').textContent = tool?.rpy_deg ? `R / P / Y ${tool.rpy_deg.map((v) => v.toFixed(1)).join(' / ')}°` : 'R / P / Y —';
  $('tool-offset').textContent = tool ? `${pivotMode ? '控制台原始工具点' : '工具点'} ${tool.tool_frame} · ${tool.offset_mm.join(' / ')} mm` : '工具点 —';
  $('motion-hint').textContent = ready ? '点动会立即移动关节。清空工作区，若仍在晃动请现场急停，排查后再操作。' : status.textContent;
  for (const [index, row] of [...$('joints').children].entries()) {
    const angle = robot.angles?.[index];
    row.querySelector('output').textContent = angle == null ? '—' : `${Number(angle).toFixed(1)}°`;
    for (const button of row.querySelectorAll('button')) button.disabled = Boolean(!id || !ready || busy || (pivotMode && (selecting() || data.pivot?.phase !== 'collecting')));
  }
  $('capture').disabled = Boolean(!id || busy || (mode !== 'rgbd' && !ready) || robot.moving || robot.operator_busy);
  $('solve').disabled = Boolean(!id || busy || valid < required);
  $('capture').textContent = pending === 'capture' || data.busy === 'capture' ? '正在采集…' : '手动采样';
  $('solve').textContent = pending === 'solve' || data.busy === 'solve' ? '正在计算…' : '计算并验证';
  $('auto').hidden = mode === 'external';
  $('auto').disabled = Boolean(!id || !ready || busy);
  $('auto').textContent = canResume() ? '继续自动标定' : '自动标定';
  const activeMotion = ['auto', 'jog'].includes(data.busy);
  $('stop').disabled = !activeMotion && !['jog','auto','tcp-auto'].includes(pending) && !watchKey;
  $('stop').textContent = data.busy === 'auto' ? '停止自动标定' : '停止运动';
  if (!pivotMode) renderAutomatic();
  $('create').disabled = Boolean(busy);
  $('session').disabled = Boolean(busy);
  for (const button of document.querySelectorAll('#modes button, [data-exclude]')) button.disabled = Boolean(busy);
}

function renderAutomatic() {
  const automatic = data.automatic;
  const panel = $('auto-progress');
  panel.hidden = $('auto-log').hidden = !automatic;
  if (!automatic) return;
  const labels = { starting: '准备', recovering: '找回棋盘', planning: '选择姿态', moving: '调姿',
    settled: '已停稳', capturing: '采样', sample: '采样结果', solving: '计算验证',
    done: '标定通过', failed: '标定中断', stopped: '已停止', interrupted: '服务中断' };
  panel.dataset.state = automatic.active ? '' : automatic.stage === 'done' ? 'good' : 'bad';
  const status = [labels[automatic.stage], automatic.message, `有效样本 ${automatic.valid ?? 0} / 目标 ${automatic.target}`];
  for (const [index, id] of ['auto-stage', 'auto-message', 'auto-count'].entries()) {
    if ($(id).textContent !== status[index]) $(id).textContent = status[index];
  }
  const log = $('auto-steps');
  const latest = automatic.steps.at(-1)?.at;
  if (log.dataset.latest !== String(latest)) {
    log.dataset.latest = String(latest);
    log.replaceChildren(...automatic.steps.toReversed().map((event) => {
      const tcp = event.tcp_mm ? ` · TCP ${event.tcp_mm.join(' / ')} mm` : '';
      return el('p', `${stamp(event.at)} · ${labels[event.stage]} · ${event.message}${tcp}`);
    }));
  }
}

async function refresh() {
  const version = ++generation;
  const next = await json(endpoint('status',mode === 'tcp' ? {id:'tcp'} : {}));
  if (version !== generation) return;
  data = next;
  render();
}

async function post(action, fields, initialStop = stopGeneration) {
  token ||= (await json('/fastrua/api/session')).key;
  if (['jog','auto','tcp-auto'].includes(action) && initialStop !== stopGeneration) {
    throw new Error('已取消待发送的运动。');
  }
  return json(`${apiRoot}${action}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Sim-Key': token },
    body: JSON.stringify({ id, ...fields }),
  });
}

async function operate(action, fields = {}) {
  if (action === 'stop') {
    watchKey = '';
    clearSelection();
    ++stopGeneration;
    collecting = false;
    sampleNote = '';
    render();
    try { await post(action, fields); feedback('已请求停止当前运动。'); await refresh(); }
    catch (error) { feedback(error.message, true); }
    return;
  }
  if (pending) return;
  const initialStop = stopGeneration, session = id;
  pending = action;
  if (action === 'jog') sampleNote = '';
  feedback({ create: '正在创建会话…', auto: '正在启动自动标定…', capture: '正在采集并识别棋盘…', solve: '正在求解与计算留出误差…', jog: '正在点动机械臂…' }[action] || '正在更新样本…');
  render();
  try {
    if (sampling) await sampling;
    const result = await post(action, {id:session, ...fields}, initialStop);
    if (action === 'jog') {
      if (result.error || initialStop !== stopGeneration) collecting = false;
      if (initialStop !== stopGeneration) return;
    }
    if (action === 'create' || action === 'auto') {
      id = result.id;
      selected = '';
    }
    if (action === 'capture') selected = result.id;
    feedback(result.error || ({ create: '会话已创建。', auto: '', capture: '样本已保存。', solve: '验证报告已保存。', jog: '点动结束，已收到实测位置。' }[action] ?? '样本选择已更新。'), Boolean(result.error));
  } catch (error) {
    if (action === 'jog') collecting = false;
    feedback(error.message, true);
  } finally {
    pending = undefined;
    await refresh().catch((error) => feedback(error.message, true));
  }
}

for (const [index, name] of names.entries()) {
  const row = el('div', undefined, 'joint');
  row.append(el('span', name), el('output', '—'));
  for (const direction of [-1, 1]) {
    const button = el('button', direction < 0 ? '−' : '+');
    button.disabled = true;
    button.setAttribute('aria-label', `${name} ${direction < 0 ? '减小角度' : '增大角度'}`);
    button.addEventListener('click', () => operate('jog', { joint: index + 1, delta_deg: direction * Number($('step').value) }));
    row.append(button);
  }
  $('joints').append(row);
}

for (const button of $('modes').children) {
  button.addEventListener('click', () => {
    collecting = false;
    leaveAutomatic();
    mode = button.dataset.mode;
    depth = false;
    id = mode === 'tcp' ? '' : data.sessions?.find((session) => session.mode === mode)?.id || '';
    selected = '';
    feedback('');
    updateCamera();
    refresh().catch((error) => feedback(error.message, true));
  });
}
$('view-toggle').addEventListener('click', () => { depth = !depth; updateCamera(); });
$('session').addEventListener('change', (event) => { id = event.target.value; selected = ''; refresh().catch((error) => feedback(error.message, true)); });
$('new-session').addEventListener('submit', (event) => {
  event.preventDefault();
  operate('create', { mode, columns: Number($('columns').value), rows: Number($('rows').value), square_mm: Number($('square').value) });
});
for (const action of ['capture', 'solve', 'stop']) $(action).addEventListener('click', () => operate(action));
$('auto').addEventListener('click', () => operate('auto', { resume: Boolean(canResume()) }));
if (location.hash === '#tcp') mode = 'tcp';
updateCamera();
refresh().then(() => {
  if (mode === 'tcp') return;
  id = data.sessions?.find((session) => session.mode === mode)?.id || '';
  if (id) return refresh();
}).catch((error) => feedback(error.message, true));
setInterval(() => { if (!document.hidden) refresh().catch((error) => feedback(error.message, true)); }, 1800);
