const $ = (id) => document.getElementById(id);
const apiRoot = '/fastrua/api/real/calibration/';
const modes = {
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
  const motions = (data.motions || []).map((motion) => el('p',
    `${stamp(motion.at)} · J${motion.joint} ${motion.delta_deg > 0 ? '+' : ''}${motion.delta_deg}° · ${motion.error || `TCP ${motion.tcp_mm.map((v) => v.toFixed(1)).join(' / ')} mm`}`,
    motion.error ? 'bad-text' : ''));
  $('motions').replaceChildren(...(motions.length ? motions : [el('p', '等待点动。', 'empty')]));
}

function canResume() {
  return data.session?.id === id && ['failed', 'stopped', 'interrupted'].includes(data.automatic?.stage)
    && (!data.report || data.stale) && data.samples?.some((sample) => !sample.error && !sample.excluded);
}

function render() {
  updateSessions();
  const [valid, required] = renderSamples();
  renderReport();
  const robot = data.robot || {};
  const ready = robot.connected && robot.power_ok && robot.hz > 0 && !robot.moving && !robot.operator_busy && !robot.read_only;
  const busy = pending || data.busy || data.real_active;
  const status = $('robot-status');
  status.textContent = !robot.connected ? '六轴反馈未连接' : !robot.power_ok ? '供电未就绪' : robot.moving ? '机械臂运动中' : robot.operator_busy || data.real_active ? '机械臂被占用' : '六轴反馈在线';
  status.dataset.state = ready ? 'good' : 'bad';
  $('tcp').textContent = robot.connected && robot.tcp ? `TCP ${robot.tcp.map((v) => Number(v).toFixed(1)).join(' / ')} mm` : 'TCP —';
  const tool = robot.tool_pose;
  $('tool-pose').textContent = tool?.rpy_deg ? `R / P / Y ${tool.rpy_deg.map((v) => v.toFixed(1)).join(' / ')}°` : 'R / P / Y —';
  $('tool-offset').textContent = tool ? `工具点 ${tool.tool_frame} · ${tool.offset_mm.join(' / ')} mm` : '工具点 —';
  $('motion-hint').textContent = ready ? '点动时保持工作区清空。手动调姿完成后，待机械臂停稳再采样。' : status.textContent;
  for (const [index, row] of [...$('joints').children].entries()) {
    const angle = robot.angles?.[index];
    row.querySelector('output').textContent = angle == null ? '—' : `${Number(angle).toFixed(1)}°`;
    for (const button of row.querySelectorAll('button')) button.disabled = Boolean(!id || !ready || busy);
  }
  $('capture').disabled = Boolean(!id || busy || (mode !== 'rgbd' && !ready) || robot.moving || robot.operator_busy);
  $('solve').disabled = Boolean(!id || busy || valid < required);
  $('capture').textContent = pending === 'capture' || data.busy === 'capture' ? '正在采集…' : '手动采样';
  $('solve').textContent = pending === 'solve' || data.busy === 'solve' ? '正在计算…' : '计算并验证';
  $('auto').hidden = mode === 'external';
  $('auto').disabled = Boolean(!id || !ready || busy);
  $('auto').textContent = canResume() ? '继续自动标定' : '自动标定';
  const activeMotion = ['auto', 'jog'].includes(data.busy);
  $('stop').disabled = !activeMotion;
  $('stop').textContent = data.busy === 'auto' ? '停止自动标定' : '停止运动';
  renderAutomatic();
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
  const next = await json(endpoint('status'));
  if (version !== generation) return;
  data = next;
  render();
}

async function post(action, fields) {
  token ||= (await json('/fastrua/api/session')).key;
  return json(`${apiRoot}${action}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Sim-Key': token },
    body: JSON.stringify({ id, ...fields }),
  });
}

async function operate(action, fields = {}) {
  if (action === 'stop') {
    try { await post(action, fields); feedback('已请求停止当前运动。'); await refresh(); }
    catch (error) { feedback(error.message, true); }
    return;
  }
  if (pending) return;
  pending = action;
  feedback({ create: '正在创建会话…', auto: '正在启动自动标定…', capture: '正在采集并识别棋盘…', solve: '正在求解与计算留出误差…', jog: '正在点动机械臂…' }[action] || '正在更新样本…');
  render();
  try {
    const result = await post(action, fields);
    if (action === 'create' || action === 'auto') {
      id = result.id;
      selected = '';
    }
    if (action === 'capture') selected = result.id;
    feedback(result.error || ({ create: '会话已创建。', auto: '', capture: '样本已保存。', solve: '验证报告已保存。', jog: '点动结束，已收到实测位置。' }[action] ?? '样本选择已更新。'), Boolean(result.error));
  } catch (error) {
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
    mode = button.dataset.mode;
    depth = false;
    id = data.sessions?.find((session) => session.mode === mode)?.id || '';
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
updateCamera();
refresh().then(() => {
  id = data.sessions?.find((session) => session.mode === mode)?.id || '';
  if (id) return refresh();
}).catch((error) => feedback(error.message, true));
setInterval(() => { if (!document.hidden) refresh().catch((error) => feedback(error.message, true)); }, 1800);
