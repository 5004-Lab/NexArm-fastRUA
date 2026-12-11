import { plotSamples } from './telemetry-series.js';

export const trajectoryPanel = `<figure class="panel scientific-chart trajectory-panel">
  <figcaption class="panel-header">
    <h2>末端三维轨迹</h2>
    <div class="trajectory-tools"><button type="button" data-trajectory-reset>重置视角</button><button type="button" data-trajectory-export class="figure-export">SVG ↓</button></div>
  </figcaption>
  <div class="figure-surface trajectory-surface" tabindex="0" role="group" aria-label="末端实测轨迹，以基座为原点，单位毫米。拖动或方向键旋转，Ctrl 加滚轮缩放。">
    <svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="末端实测三维轨迹"></svg>
    <span class="trajectory-empty">等待末端实测记录</span>
  </div>
  <div class="figure-note trajectory-note"><span>基座坐标 · 拖动旋转 · Ctrl + 滚轮缩放</span><output data-trajectory-summary></output></div>
</figure>`;

const xyz = ['X', 'Y', 'Z'];
const corners = Array.from({ length: 8 }, (_, mask) => xyz.map((_, axis) => (mask >> axis) & 1));
const defaultView = { azimuth: -37.5, elevation: 30, zoom: 1 };
const colors = { box: '#687179', axis: '#24282c', grid: '#dbdfe3', background: '#fff', line: '#0072bd', finish: '#d95319' };
const isPoint = point => point?.length === 3 && point.every(Number.isFinite);
const clamp = (value, lo, hi) => Math.min(hi, Math.max(lo, value));
const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const decimal = value => Number(value.toFixed(2));

function dimension(points, axis) {
  let low = Infinity;
  let high = -Infinity;
  for (const point of points) {
    low = Math.min(low, point[axis]);
    high = Math.max(high, point[axis]);
  }
  const margin = Math.max(5, (high - low) * .08);
  low -= margin;
  high += margin;
  const interval = (high - low) / 3;
  const scale = 10 ** Math.floor(Math.log10(interval));
  const step = scale * [1, 2, 2.5, 5, 10].find(factor => scale * factor >= interval);
  const minimum = Math.floor(low / step) * step;
  const pieces = Math.ceil(high / step) - Math.floor(low / step);
  return Array.from({ length: pieces + 1 }, (_, i) => decimal(minimum + step * i));
}

function projection(bounds, view, width, height) {
  const azimuth = view.azimuth * Math.PI / 180;
  const elevation = view.elevation * Math.PI / 180;
  const right = [Math.cos(azimuth), Math.sin(azimuth), 0];
  const above = [-Math.sin(azimuth) * Math.sin(elevation), Math.cos(azimuth) * Math.sin(elevation), Math.cos(elevation)];
  const toward = [Math.sin(azimuth) * Math.cos(elevation), -Math.cos(azimuth) * Math.cos(elevation), Math.sin(elevation)];
  const center = bounds.map(([low, high]) => (low + high) / 2);
  const half = bounds.map(([low, high]) => (high - low) / 2);
  const size = Math.min((width / 2 - 42) / dot(half, right.map(Math.abs)), (height / 2 - 32) / dot(half, above.map(Math.abs))) * view.zoom;
  const point = world => {
    const offset = world.map((value, i) => value - center[i]);
    return [decimal(width / 2 + size * dot(offset, right)), decimal(height / 2 - size * dot(offset, above))];
  };
  return { point, toward };
}

const segment = (from, to) => `M${from.join(',')}L${to.join(',')}`;
const path = (shape, color, width) => `<path d="${shape}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linejoin="round"/>`;
const circle = ([x, y], radius, color, label) => `<circle cx="${x}" cy="${y}" r="${radius}" fill="${color}" stroke="#fff" stroke-width="1"><title>${label}</title></circle>`;

function gridPlot(ticks, view, width, height) {
  const bounds = ticks.map(values => [values[0], values.at(-1)]);
  const { point, toward } = projection(bounds, view, width, height);
  const world = bits => bits.map((side, i) => bounds[i][side]);
  const back = toward.map(value => value >= 0 ? 0 : 1);
  const box = corners.flatMap(bits => bits.flatMap((side, i) => {
    if (side) return [];
    const other = bits.with(i, 1);
    return segment(point(world(bits)), point(world(other)));
  })).join('');

  let planes = '';
  let guides = '';
  for (let fixed = 0; fixed < 3; fixed++) {
    const [a, b] = [0, 1, 2].filter(axis => axis !== fixed);
    const wall = [back[0], back[1], back[2]];
    const vertices = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([u, v]) => point(world(wall.with(a, u).with(b, v))));
    planes += `<polygon points="${vertices.map(vertex => vertex.join(',')).join(' ')}" fill="#f7f8fa"/>`;
    for (const [axis, parallel] of [[a, b], [b, a]]) {
      for (const value of ticks[axis].slice(1, -1)) {
        const p = world(wall).with(axis, value);
        guides += segment(point(p.with(parallel, bounds[parallel][0])), point(p.with(parallel, bounds[parallel][1])));
      }
    }
  }

  let markings = '';
  let text = '';
  const stageCenter = [width / 2, height / 2];
  for (let i = 0; i < 3; i++) {
    // Select an outer edge of the projected box for each axis.
    const candidates = corners.filter(bits => bits[i] === 0).map(bits => {
      const start = point(world(bits));
      const finish = point(world(bits.with(i, 1)));
      const middle = [(start[0] + finish[0]) / 2, (start[1] + finish[1]) / 2];
      const length = Math.hypot(finish[0] - start[0], finish[1] - start[1]);
      const normal = [(finish[1] - start[1]) / length, (start[0] - finish[0]) / length];
      const distance = dot(normal, middle.map((v, j) => v - stageCenter[j]));
      return { bits, start, finish, middle, length, normal: normal.map(n => n * Math.sign(distance)), distance };
    });
    if (candidates[0].length < 26) continue;
    const edge = candidates.reduce((outer, item) => Math.abs(item.distance) > Math.abs(outer.distance) ? item : outer);
    markings += segment(edge.start, edge.finish);
    const shift = (p, d) => p.map((v, j) => decimal(v + d * edge.normal[j]));
    const every = Math.ceil(ticks[i].length / Math.max(2, Math.floor(edge.length / 35)));
    ticks[i].forEach((value, index) => {
      const mark = point(world(edge.bits).with(i, value));
      markings += segment(mark, shift(mark, 4));
      if (index % every === 0) {
        const [x, y] = shift(mark, 11);
        text += `<text x="${x}" y="${y}" dominant-baseline="central" text-anchor="${edge.normal[0] > .35 ? 'start' : edge.normal[0] < -.35 ? 'end' : 'middle'}">${value}</text>`;
      }
    });
    const [x, y] = shift(edge.middle, 26);
    text += `<text x="${x}" y="${y}" text-anchor="middle" dominant-baseline="central" font-weight="600">${xyz[i]} (mm)</text>`;
  }
  return { point, graphics: planes + path(guides, colors.grid, .8) + path(box, colors.box, .75) + path(markings, colors.axis, .95) + text };
}

export function mountTrajectory(panel) {
  const host = panel.querySelector('.trajectory-surface');
  const svg = host.querySelector('svg');
  const empty = panel.querySelector('.trajectory-empty');
  const summary = panel.querySelector('[data-trajectory-summary]');
  const download = panel.querySelector('[data-trajectory-export]');
  let view = { ...defaultView };
  let samples = [];
  let ticks;
  let points = [];
  let key;
  let frame;
  let drag;

  function draw() {
    frame = undefined;
    const { clientWidth: width, clientHeight: height } = host;
    if (width < 110 || height < 100 || !points.length) return;
    const { point, graphics } = gridPlot(ticks, view, width, height);
    let outline = '';
    let joining = false;
    for (const sample of samples) {
      if (!isPoint(sample.values)) {
        joining = false;
        continue;
      }
      outline += (joining && !sample.breakBefore ? 'L' : 'M') + point(sample.values).join(',');
      joining = true;
    }
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.innerHTML = `<rect width="${width}" height="${height}" fill="${colors.background}"/>
      <g font-family="Arial, sans-serif" font-size="11" fill="${colors.axis}">
      ${graphics}${path(outline, colors.line, 1.7)}
      ${circle(point(points[0]), 3.7, colors.line, `起点 · ${points[0].join(' / ')} mm`)}
      ${circle(point(points.at(-1)), 4.3, colors.finish, `末点 · ${points.at(-1).join(' / ')} mm`)}
      </g>`;
  }

  function repaint() {
    frame ??= requestAnimationFrame(draw);
  }
  new ResizeObserver(repaint).observe(host);

  panel.querySelector('[data-trajectory-reset]').onclick = () => { view = { ...defaultView }; repaint(); };
  download.onclick = () => {
    const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(svg)], { type: 'image/svg+xml;charset=utf-8' }));
    const file = Object.assign(document.createElement('a'), { href: url, download: 'TCP-trajectory.svg' });
    file.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  host.addEventListener('pointerdown', event => {
    if (!points.length || event.button !== 0) return;
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY };
    host.setPointerCapture(event.pointerId);
  });
  host.addEventListener('pointermove', event => {
    if (drag?.id !== event.pointerId) return;
    view.azimuth -= (event.clientX - drag.x) * .55;
    view.elevation = clamp(view.elevation + (event.clientY - drag.y) * .55, -85, 85);
    drag.x = event.clientX;
    drag.y = event.clientY;
    repaint();
  });
  host.addEventListener('lostpointercapture', () => { drag = null; });
  host.addEventListener('wheel', event => {
    if (!event.ctrlKey || !points.length) return;
    event.preventDefault();
    view.zoom = clamp(view.zoom * Math.exp(-event.deltaY * .002), .55, 2.5);
    repaint();
  }, { passive: false });
  const arrows = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, 8], ArrowDown: [0, -8] };
  host.addEventListener('keydown', event => {
    const delta = arrows[event.key];
    if (!delta || !points.length) return;
    event.preventDefault();
    view.azimuth += delta[0];
    view.elevation = clamp(view.elevation + delta[1], -85, 85);
    repaint();
  });

  return (history, seconds, revision, archive) => {
    const tail = history.at(-1)?.stamp;
    const nextKey = `${tail}:${history.length}:${revision}:${seconds}:${archive}`;
    if (key === nextKey) return;
    key = nextKey;
    const start = seconds ? tail - seconds : -Infinity;
    samples = plotSamples(history.filter(sample => sample.stamp >= start), 3, 1600, 155);
    points = samples.map(sample => sample.values).filter(isPoint);
    empty.hidden = Boolean(points.length);
    download.disabled = !points.length;
    if (!points.length) {
      svg.replaceChildren();
      summary.textContent = '';
      return;
    }
    ticks = xyz.map((_, i) => dimension(points, i));
    const end = points.at(-1);
    summary.textContent = `${archive ? '记录' : '实时'} · 末点 ${end.map(v => v.toFixed(1)).join(' / ')} mm`;
    repaint();
  };
}
