import { series } from './paper.js'
export const root = '/fastrua/rl/static/tool-evidence-01/'
export const colors = {
  old: '#ef8e27',
  light: '#e079bf',
  tip: '#0072bd',
  raft: '#6a489d',
  probe: '#127856',
  rejected: '#9d423b',
}
export const splitNames = { train: '训练', validation: '验证', excluded: '剔除', review: '复核' }
export const states = {
  registered: '局部配准',
  image: '仅图像坐标',
  lost: '跟踪中断',
  diverged: '双向分歧',
  glare: '局部不可辨',
  no_anchor: '无连续锚点',
  veto: '语义排除',
}
export function nearestFrame(frames, t) {
  return frames.reduce(
    (best, f, i) => (Math.abs(t - f.time) < Math.abs(t - frames[best].time) ? i : best),
    0,
  )
}
export function focusFrame(row) {
  const i = row.frames.findIndex((f) => f.probe)
  if (i >= 0) return i
  if (row.semantic?.length) return row.semantic[0].i
  return row.frames.reduce(
    (best, f, i) => ((f.cycle ?? -1) > (row.frames[best].cycle ?? -1) ? i : best),
    0,
  )
}
export function trajectoryPlots(row) {
  const list = [
    ['old', '原始光流'],
    ['light', '亮区中心'],
    ['raft', '同起点 RAFT'],
    ['tip', '双向跟踪'],
    ['probe', '轮廓复核'],
  ]
  const line = (fn) =>
    list.flatMap(([key, label], i) => {
      const data = row.frames.map((f) => (f[key] ? fn(f, f[key]) : null))
      return data.some(Boolean)
        ? [
            series(label, data, i, {
              color: colors[key],
              dash: ['8 5', '', '4 4', '', ''][i],
              onlyDots: i === 4 || i === 1,
              r: i === 4 ? 3 : 1.8,
              solid: i === 1,
              width: i === 3 ? 2.7 : 1.85,
            }),
          ]
        : []
    })
  const time = (title, ylabel, lines) => ({
    title,
    xlabel: '原片时间 / s',
    ylabel,
    lines,
    domain: [row.frames[0].time, row.frames.at(-1).time],
  })
  const metrics = row.frames.some((f) => f.probe)
    ? [
        ['linearErr', '锚点插值', 1],
        ['raftErr', '同起点 RAFT', 2],
        ['newErr', '双向跟踪', 3],
      ]
    : [
        ['lightGap', '光流至亮区', 1],
        ['cycle', '光流往返残差', 0],
      ]
  const panels = [
    {
      title: '像平面轨迹',
      xlabel: '水平位置 / px',
      ylabel: '距图底 / px',
      equal: true,
      lines: line((_, p) => [p[0], row.height - p[1]]),
    },
    time(
      '横向坐标',
      'x / px',
      line((d, p) => [d.time, p[0]]),
    ),
    time(
      '纵向坐标',
      'y / px',
      line((d, p) => [d.time, p[1]]),
    ),
  ]
  const errors = metrics.filter(([k]) => row.frames.some((d) => d[k] != null))
  if (errors.length)
    panels.push(
      time(
        row.frames.some((f) => f.probe) ? '非锚点轮廓偏差' : '光流观测诊断',
        '距离 / px',
        errors.map(([key, label, i]) =>
          series(
            label,
            row.frames.map((d) => (d[key] == null ? null : [d.time, d[key]])),
            i,
            {
              onlyDots: true,
              r: 2.45,
              solid: true,
              color: [null, '#787878', colors.raft, colors.tip][i] || '#1d3449',
            },
          ),
        ),
      ),
    )
  return panels
}
export function localPlots(row, run) {
  if (!run) return []
  const range = row.frames.slice(run.lo, run.hi + 1)
  const time = (title, ylabel, key, flag, label, color) => ({
    title,
    xlabel: '原片时间 / s',
    ylabel,
    lines: [
      series(
        '局部坐标',
        range.map((f) => [f.time, f[key]]),
        0,
        { color: colors.tip },
      ),
      series(
        label,
        range.filter((f) => f[flag]).map((f) => [f.time, f[key]]),
        1,
        { onlyDots: true, solid: true, color, r: 4 },
      ),
    ],
  })
  return [
    time('相对推进速度', 'v / px·s⁻¹', 'speed', 'still', '低位移区间', '#b44915'),
    time('横向调整', '偏移 / px', 'lateral', 'turn', '换向点', colors.probe),
  ]
}
