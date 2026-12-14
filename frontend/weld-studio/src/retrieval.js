export const arms = { real: '真实图谱', shuffled: '打乱图谱', none: '无图谱' }
export const metrics = {
  ade: ['ADE', 5],
  fde: ['FDE', 5],
  amplitude: ['摆幅 / %D', 3],
  frequency: ['频率 / Hz', 3],
  dwell: ['停留 / s', 3],
  slowMismatch: ['低速错时率', 3],
  travel: ['路程 / %D', 2],
}
export const mean = (xs) => xs.reduce((s, x) => s + x, 0) / xs.length
export function validStudy(d, version) {
  const teaching = version === 'v3'
  if (
    d.schema !== (teaching ? 'teaching-v3' : 'retrieval-' + version) ||
    !d.finished ||
    (teaching
      ? !d.freeze || !d.paired || !['test', 'validation'].includes(d.partition)
      : d.replay?.windows !== d.seeds.length * d.validation * Object.keys(arms).length) ||
    !d.seeds.length ||
    new Set(d.seeds).size !== d.seeds.length ||
    d.references.length !== d.validation ||
    d.runs.length !== Object.keys(arms).length * d.seeds.length ||
    new Set(d.references.map((r) => r.code)).size !== d.validation
  )
    throw Error('检索实验记录不完整')
  for (const arm of Object.keys(arms))
    for (const seed of d.seeds) {
      const run = d.runs.find((r) => r.arm === arm && r.seed === seed)
      if (
        !run ||
        run.losses.length !== d.epochs ||
        run.rows.length !== d.validation ||
        run.rows.some(
          (r, i) =>
            r.code !== d.references[i].code ||
            r.pred.length !== 32 ||
            Object.keys(metrics).some(
              (k) =>
                !Number.isFinite(r.metrics[k]) ||
                !Number.isFinite(r.masked[k]) ||
                (arm === 'real' &&
                  (!Number.isFinite(r.pathOnly?.[k]) || !Number.isFinite(r.guideOnly?.[k]))),
            ) ||
            r.retrieved.length !== (arm === 'none' ? 0 : 3),
        )
      )
        throw Error('请核对训练种子和验证窗口')
    }
  return d
}
export function summarise(d, macro = false, field = 'metrics') {
  const keys = d.references.map((r) => r.source)
  const groups = [...new Set(keys)]
  const result = {}
  for (const arm of field === 'pathOnly' || field === 'guideOnly' ? ['real'] : Object.keys(arms)) {
    const runs = d.seeds.map((seed) => d.runs.find((r) => r.arm === arm && r.seed === seed))
    const cols = (result[arm] = {})
    for (const k of Object.keys(metrics)) {
      const values = runs.map((run) => {
        const xs = run.rows.map((r) => r[field][k])
        return macro ? mean(groups.map((g) => mean(xs.filter((_, i) => keys[i] === g)))) : mean(xs)
      })
      const avg = mean(values)
      const sd = Math.sqrt(
        values.reduce((s, v) => s + (v - avg) ** 2, 0) / Math.max(1, values.length - 1),
      )
      cols[k] = { avg, sd, values }
    }
  }
  return result
}
export function compare(a, b) {
  return {
    wins: a.values.filter((v, i) => v < b.values[i] - 1e-12).length,
    gain: b.avg ? (100 * (b.avg - a.avg)) / b.avg : null,
  }
}
// The target codes are used only after evaluation. Each source has one vote.
export function retrievalAgreement(d, field, arm) {
  const label = field === 'mode' ? '体现' : '节律特征'
  const bySource = new Map()
  for (const run of d.runs.filter((x) => x.arm === arm)) {
    for (const [i, r] of run.rows.entries()) {
      const ref = d.references[i]
      const support = r.retrieved.reduce(
        (s, t) => s + (t.labels[label] === ref[field] ? t.weight : 0),
        0,
      )
      if (!bySource.has(ref.source)) bySource.set(ref.source, [])
      bySource.get(ref.source).push(support)
    }
  }
  return 100 * mean([...bySource.values()].map(mean))
}

export function exportRows(d) {
  const keys = Object.keys(metrics)
  return [
    [
      'schema',
      'arm',
      'seed',
      'code',
      'source_sha256',
      ...keys,
      ...keys.map((k) => 'masked_' + k),
      ...keys.map((k) => 'path_only_' + k),
      ...keys.map((k) => 'guide_only_' + k),
      'response',
      'checkpoint_sha256',
    ],
    ...d.runs.flatMap((run) =>
      run.rows.map((r, i) => [
        d.schema,
        run.arm,
        run.seed,
        r.code,
        d.references[i].source,
        ...keys.map((k) => r.metrics[k]),
        ...keys.map((k) => r.masked[k]),
        ...keys.map((k) => r.pathOnly?.[k] ?? ''),
        ...keys.map((k) => r.guideOnly?.[k] ?? ''),
        r.response,
        run.checkpoint,
      ]),
    ),
  ]
}
