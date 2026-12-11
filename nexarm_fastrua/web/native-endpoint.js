const axes = ['X', 'Y', 'Z'];
const fields = ['actual', 'target', 'command', 'remaining'];
const labels = ['实测位置', '输入目标', '最新下发', '到目标差值'];
const format = value => Number.isFinite(value) ? value.toFixed(1) : '—';

export const tcpTelemetry = `<section class="tcp-telemetry" aria-label="实时末端坐标与指令">
  <div class="tcp-heading"><h3>实时坐标与指令</h3><span>基座坐标 · mm</span></div>
  <table aria-label="末端实测、目标和最新指令">
    <thead><tr><th scope="col">坐标</th>${axes.map(axis => `<th scope="col">${axis}</th>`).join('')}</tr></thead>
    <tbody>${fields.map((field, i) => `<tr data-tcp-field="${field}"><th scope="row">${labels[i]}</th><td>—</td><td>—</td><td>—</td></tr>`).join('')}</tbody>
  </table>
  <div class="tcp-footer"><span id="tcp-motion-status">等待反馈</span><span>距目标 <output id="tcp-distance">—</output></span></div>
  <details class="tcp-command"><summary>最新下发的关节指令</summary><output id="tcp-command-axes">—</output></details>
</section>`;

export function createTcpReadout(twin) {
  const cells = fields.map(field => [...document.querySelectorAll(`[data-tcp-field="${field}"] td`)]);
  const distance = document.querySelector('#tcp-distance');
  const motion = document.querySelector('#tcp-motion-status');
  const commands = document.querySelector('#tcp-command-axes');
  const write = (node, value) => {
    if (node.textContent !== value) node.textContent = value;
  };

  return (state, target) => {
    const actual = state.connected ? state.tcp : null;
    const angles = state.connected ? state.action_angles : null;
    const command = angles ? twin.commandPosition(angles) : null;
    const remaining = actual && target.every(Number.isFinite) ? target.map((value, i) => value - actual[i]) : null;
    const vectors = [actual, target, command, remaining];
    cells.forEach((row, i) => row.forEach((cell, j) => write(cell, format(vectors[i]?.[j]))));
    write(distance, remaining ? `${format(Math.hypot(...remaining))} mm` : '—');
    write(commands, angles ? angles.map((value, i) => `J${i + 1} ${value.toFixed(2)}°`).join(' · ') : '暂无指令');
    const phase = state.motion_phase;
    write(motion, !state.connected ? '等待反馈' : phase ? `执行中 · ${phase.index}/${phase.total} 段` :
      state.moving || state.task || state.board != null ? '执行中' : '待命');
  };
}

export function calibratedJoints(state) {
  const profile = state.fastrua_calibrated_model?.joints;
  return Array.isArray(profile) && profile.length === 6 ? profile : null;
}

export const toRadians = (joint, pulse) => (pulse - joint.zero) * joint.sign / joint.ticks;
export const toPulse = (joint, degrees) => Math.round(joint.zero + degrees * Math.PI / 180 * joint.ticks * joint.sign);

export function jointBounds(profile) {
  return profile.map(joint => [joint.min, joint.max]
    .map(pulse => toRadians(joint, pulse) * 180 / Math.PI)
    .sort((a, b) => a - b));
}
