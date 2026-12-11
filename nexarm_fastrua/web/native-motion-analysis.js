import workcell from './workcell.json';
import { plotSamples } from './telemetry-series.js';

const limit = Math.ceil(workcell.max_reach_mm / 200) * 200;
const lowerZ = Math.floor(workcell.floor_mm / 200) * 200 - 200;
const ticks = (lo, hi) => Array.from({ length: (hi - lo) / 200 + 1 }, (_, i) => lo + i * 200);
export const workspaceAxes = [ticks(-limit, limit), ticks(-limit, limit), ticks(lowerZ, limit)];
const names = ['X', 'Y', 'Z'];
const palette = ['#0072bd', '#d95319', '#00896d', '#7e2f8e', '#a35b00', '#3e5eac', '#bb436a', '#4d6d29'];
const isPoint = point => point?.length === 3 && point.every(Number.isFinite);

export function motionGroups(history, clock, receipts) {
  const start = history[0]?.stamp;
  const clockValid = Number.isFinite(clock?.unix_s) && Number.isFinite(clock?.host_monotonic_s);
  const offset = clockValid ? clock.unix_s - clock.host_monotonic_s : 0;
  const intervals = clockValid ? receipts.filter(row => row.status !== 'refused' && Number.isFinite(row.submitted_at))
    .map(row => ({ row, from: row.submitted_at - offset, until: row.finished_at == null ? Infinity : row.finished_at - offset }))
    .filter(item => item.until >= start && item.from <= history.at(-1)?.stamp)
    .sort((a, b) => a.from - b.from) : [];
  const groups = [];
  let interval = 0;
  let active;
  let previous;
  for (const sample of history) {
    while (interval < intervals.length && (sample.stamp > intervals[interval].until || sample.stamp >= intervals[interval + 1]?.from)) interval++;
    const candidate = intervals[interval];
    const receipt = sample.stamp >= candidate?.from ? candidate.row : null;
    if (!receipt && !sample.moving) {
      if (active && !active.receipt) active.samples.push(sample);
      active = null;
    } else {
      if (!active || active.receipt !== receipt) {
        active = { receipt, samples: [], ordinal: groups.length + 1 };
        if (!receipt && previous && sample.stamp - previous.stamp <= .6 && isPoint(previous.values)) active.samples.push(previous);
        groups.push(active);
      }
      active.samples.push(sample);
    }
    previous = sample;
  }
  return groups.filter(group => group.samples.some(sample => isPoint(sample.values))).slice(-8).map(group => ({
    ...group, id: group.receipt?.id ?? `observed-${group.samples[0].stamp}`,
    title: `M${String(group.ordinal).padStart(2, '0')}`,
    color: palette[(group.ordinal - 1) % palette.length],
    display: plotSamples(group.samples, 3, 400, 36),
  }));
}

export function tracePath(samples, project) {
  let path = '';
  let joining = false;
  for (const sample of samples) {
    if (!isPoint(sample.values)) {
      joining = false;
      continue;
    }
    path += (joining && !sample.breakBefore ? 'L' : 'M') + project(sample.values).join(',');
    joining = true;
  }
  return path;
}

export function saveFile(value, type, filename) {
  const url = URL.createObjectURL(new Blob([value], { type }));
  Object.assign(document.createElement('a'), { href: url, download: filename }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export const motionReportPanel = `<details class="panel motion-report">
  <summary>论文图 · 轨迹投影与末端残差</summary>
  <div class="motion-report-tools"><span>基座坐标系 · 回执残差为目标与最终实测 TCP 的三维距离</span>
    <button type="button" data-motion-report-svg>SVG ↓</button><button type="button" data-motion-report-csv>CSV ↓</button>
  </div>
  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 600" role="img" aria-label="三个坐标平面上的轨迹投影与末端残差"></svg>
</details>`;

function line(x1, y1, x2, y2, stroke = '#dce1e5') {
  return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width=".9"/>`;
}

function label(x, y, value, anchor = 'middle', size = 12) {
  return `<text x="${x}" y="${y}" text-anchor="${anchor}" font-size="${size}">${value}</text>`;
}

function orthographic(groups, x, y, a, b, tag) {
  const limits = workspaceAxes.map(values => [values[0], values.at(-1)]);
  const unit = 196 / (limit * 2);
  const width = (limits[a][1] - limits[a][0]) * unit;
  const height = (limits[b][1] - limits[b][0]) * unit;
  const left = x + 115 - width / 4;
  const bottom = y + 230;
  const dx = v => left + (v - limits[a][0]) * unit;
  const dy = v => bottom - (v - limits[b][0]) * unit;
  const project = v => [dx(v[a]).toFixed(1), dy(v[b]).toFixed(1)];
  let grid = label(x + 12, y + 17, `(${tag})  ${names[a]}–${names[b]} 投影`, 'start', 14);
  for (const tick of workspaceAxes[a]) grid += line(dx(tick), bottom, dx(tick), bottom - height) + label(dx(tick), bottom + 16, tick);
  for (const tick of workspaceAxes[b]) grid += line(left, dy(tick), left + width, dy(tick)) + label(left - 7, dy(tick) + 4, tick, 'end');
  const traces = groups.map(group => `<path d="${tracePath(group.display, project)}" fill="none" stroke="${group.color}" stroke-width="1.55"/>`).join('');
  return grid + `<rect x="${left}" y="${bottom - height}" width="${width}" height="${height}" fill="none" stroke="#35404a"/>` +
    label(left + width / 2, bottom + 34, `${names[a]} (mm)`) + label(left - 24, bottom - height - 8, `${names[b]} (mm)`) + traces;
}

function residualPlot(groups) {
  const x = 525, top = 320, bottom = 511, width = 352;
  const measured = groups.filter(group => Number.isFinite(group.receipt?.residual_mm));
  const values = measured.map(group => group.receipt.residual_mm).sort((a, b) => a - b);
  const unit = Math.max(1, Math.ceil(Math.max(...values, 0) / 4));
  const maximum = unit * 4;
  const py = value => bottom - (bottom - top) * value / maximum;
  const median = values.length ? (values[Math.floor(values.length / 2)] + values[Math.floor((values.length - 1) / 2)]) / 2 : null;
  let svg = label(472, 301, '(d)  末端残差', 'start', 14) +
    label(x + width, 301, median == null ? '有效回执 n = 0' : `n = ${values.length} · 中位数 ${median.toFixed(2)} mm`, 'end');
  for (let i = 0; i <= 4; i++) svg += line(x, py(i * unit), x + width, py(i * unit)) + label(x - 7, py(i * unit) + 4, i * unit, 'end');
  svg += line(x, top, x, bottom, '#35404a') + line(x, bottom, x + width, bottom, '#35404a');
  svg += label(x - 8, top - 7, 'mm', 'end');
  if (median != null) svg += `<line x1="${x}" y1="${py(median)}" x2="${x + width}" y2="${py(median)}" stroke="#68727b" stroke-dasharray="5 4"/>`;
  groups.forEach((group, i) => {
    const value = group.receipt?.residual_mm;
    const center = x + width * (i + .5) / groups.length;
    svg += label(center, bottom + 18, group.title);
    if (Number.isFinite(value)) {
      const fill = group.receipt.status === 'settled' ? group.color : '#fff';
      svg += `<circle cx="${center}" cy="${py(value)}" r="4.5" fill="${fill}" stroke="${group.color}" stroke-width="1.4"><title>${value} mm</title></circle>`;
    }
  });
  return svg + label(x + width / 2, bottom + 38, '运动编号');
}

export function mountMotionReport(panel) {
  const svg = panel.querySelector('svg');
  const exportSvg = panel.querySelector('[data-motion-report-svg]');
  const exportCsv = panel.querySelector('[data-motion-report-csv]');
  let groups = [];
  let changed = true;
  function draw() {
    if (!panel.open || !changed) return;
    changed = false;
    const legend = groups.map((group, i) => line(63 + i * 99, 577, 82 + i * 99, 577, group.color) +
      label(86 + i * 99, 581, group.title, 'start')).join('');
    svg.innerHTML = '<rect width="920" height="600" fill="#fff"/><g fill="#242b30" font-family="Arial, sans-serif">' +
      orthographic(groups, 0, 4, 0, 1, 'a') + orthographic(groups, 460, 4, 0, 2, 'b') +
      orthographic(groups, 0, 284, 1, 2, 'c') + residualPlot(groups) + legend + '</g>';
  }
  panel.addEventListener('toggle', draw);
  exportSvg.onclick = () => saveFile(svg.outerHTML, 'image/svg+xml;charset=utf-8', 'NexArm-motion-figures.svg');
  exportCsv.onclick = () => {
    const rows = ['motion_id,label,source,status,t_s,x_mm,y_mm,z_mm,residual_mm'];
    for (const group of groups) {
      for (const sample of group.samples) {
        if (!isPoint(sample.values)) continue;
        rows.push([group.id, group.title, group.receipt?.source ?? 'controller_motion', group.receipt?.status ?? 'observed',
          (sample.stamp - group.samples[0].stamp).toFixed(4), ...sample.values, group.receipt?.residual_mm ?? ''].join(','));
      }
    }
    saveFile(rows.join('\n'), 'text/csv;charset=utf-8', 'NexArm-motion-samples.csv');
  };
  return value => {
    groups = value;
    changed = true;
    exportCsv.disabled = !groups.length;
    draw();
  };
}
