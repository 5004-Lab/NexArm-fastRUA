import { arms, mean } from './retrieval.js'

export const stageNames = ['推进', '换向', '停留']

// Average within a window first. Treat all windows in one video as a single unit in macro mode.
export function stageStats(d, macro) {
  const sets = new Map()
  d.references.forEach((r, i) => {
    const k = macro ? r.source : i
    if (!sets.has(k)) sets.set(k, [])
    sets.get(k).push(i)
  })
  function aggregate(fn) {
    return mean([...sets.values()].map((ids) => mean(ids.map(fn))))
  }
  const rows = Object.entries(arms).map(([arm, label]) => {
    const runs = d.runs.filter((r) => r.arm === arm)
    const pool = (fn) => aggregate((i) => mean(runs.map((r) => fn(r.rows[i], d.references[i]))))
    function confusion(key) {
      const matrix = stageNames.map((_, i) =>
        stageNames.map((_, j) => pool((r) => r.stage[key][i][j])),
      )
      const f1 = matrix.map((row, i) => {
        const div = row.reduce((s, v, j) => s + v + matrix[j][i], 0)
        return div ? (2 * row[i]) / div : 0
      })
      return { matrix, f1, macro: mean(f1) }
    }
    return {
      arm,
      label,
      ...confusion('confusion'),
      head: confusion('headConfusion'),
      dwell: pool((r) => r.metrics.dwell),
      previous: pool((r) => r.previous.dwell),
      oldMismatch: pool((r) => r.previous.slowMismatch),
      mismatch: pool((r) => r.metrics.slowMismatch),
      headError: pool((r, ref) =>
        Math.abs(r.stage.fraction * (ref.times[63] - ref.times[31]) - ref.style.dwell),
      ),
    }
  })
  const constant = aggregate((i) =>
    Math.abs(d.references[i].constantSeconds - d.references[i].style.dwell),
  )
  return { rows, constant }
}
