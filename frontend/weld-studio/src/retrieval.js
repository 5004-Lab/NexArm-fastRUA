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
  const phase = version === 'phase'
  const stage = version === 'stage'
  const teaching = version === 'v3' || phase || stage
  if (
    d.schema !==
      (stage
        ? 'teaching-stage-v1'
        : phase
          ? 'teaching-phase-v1'
          : teaching
            ? 'teaching-v3'
            : 'retrieval-' + version) ||
    !d.finished ||
    (stage &&
      (!d.fullLock ||
        !d.pilot ||
        !Number.isFinite(d.trainMedian) ||
        d.stageRuns?.length !== d.seeds.length ||
        d.seeds.some(
          (s) => !d.stageRuns.some((v) => v.seed === s && v.group === 'no_state' && v.checkpoint),
        ) ||
        d.references.some(
          (r) =>
            r.state?.length !== 32 || r.speed?.length !== 32 || !Number.isFinite(r.constantSeconds),
        ) ||
        Object.keys(metrics).some((m) => !d.paired?.[m]?.noState || !d.paired?.[m]?.previous))) ||
    (phase &&
      (!d.fullLock ||
        !d.pilot ||
        d.rotationRuns?.length !== d.seeds.length ||
        d.rotationRuns.some((r) => !r.checkpoint || r.group !== 'no_rotation') ||
        new Set(d.rotationRuns.map((r) => r.seed)).size !== d.seeds.length ||
        d.seeds.some((s) => !d.rotationRuns.some((r) => r.seed === s)) ||
        Object.keys(metrics).some(
          (k) => !d.paired?.[k]?.noRotation || !d.paired?.[k]?.previous,
        ))) ||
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
            (stage &&
              (!Number.isFinite(r.style?.dwell) ||
                r.stage?.prob?.length !== 32 ||
                r.stage.state?.length !== 32 ||
                r.stage.speed?.length !== 32 ||
                r.stage.confusion?.length !== 3 ||
                r.stage.headConfusion?.length !== 3 ||
                r.stage.prior?.length !== 32 ||
                !Number.isFinite(r.stage.fraction) ||
                (arm === 'real' &&
                  (r.stage.offSpeed?.length !== 32 || r.stage.offState?.length !== 32)) ||
                Object.keys(metrics).some(
                  (k) =>
                    !Number.isFinite(r.previous?.[k]) ||
                    (arm === 'real' &&
                      ['noState', 'raw', 'stateOnly', 'muteState'].some(
                        (f) => !Number.isFinite(r[f]?.[k]),
                      )),
                ))) ||
            (phase &&
              arm === 'real' &&
              (r.comparison?.guide?.length !== 32 ||
                r.comparison.original?.length !== 32 ||
                r.comparison.without?.signal?.length !== 33 ||
                r.retrieved.some((t) => !Number.isFinite(t.phase?.gain)))) ||
            Object.keys(metrics).some(
              (k) =>
                (phase &&
                  arm === 'real' &&
                  (!Number.isFinite(r.noRotation?.[k]) || !Number.isFinite(r.previous?.[k]))) ||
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
// Group on observed support or on reference duration for post-hoc diagnostics only.
export function phaseSubsets(study, macro) {
  const runs = study.runs.filter((r) => r.arm === 'real')
  const supported = runs[0].rows.map((r) => r.retrieved.some((x) => x.phase.gain > 0))
  const groups = [
    ['启用横向参考', (ref, i) => supported[i]],
    ['未启用横向参考', (ref, i) => !supported[i]],
    ['示范停留 < 0.5 s', (ref) => ref.style.dwell < 0.5],
    ['示范停留 ≥ 0.5 s', (ref) => ref.style.dwell >= 0.5],
  ]
  return groups.flatMap(([label, accept]) => {
    const indices = study.references
      .map((ref, i) => i)
      .filter((i) => accept(study.references[i], i))
    if (!indices.length) return []
    const buckets = new Map()
    for (const i of indices) {
      const id = study.references[i].source
      if (!buckets.has(id)) buckets.set(id, [])
      buckets.get(id).push(i)
    }
    const pool = (read) => {
      const value = (i) => mean(runs.map((r) => read(r.rows[i], study.references[i])))
      return macro
        ? mean([...buckets.values()].map((xs) => mean(xs.map(value))))
        : mean(indices.map(value))
    }
    return [
      {
        label,
        count: indices.length,
        sources: buckets.size,
        errors: ['amplitude', 'frequency', 'dwell'].map((k) =>
          ['metrics', 'noRotation'].map((key) => pool((r) => r[key][k])),
        ),
        ref: pool((r, ref) => ref.style.dwell),
        pred: pool((r) => r.style.dwell),
      },
    ]
  })
}

export function summarise(d, macro = false, field = 'metrics') {
  const keys = d.references.map((r) => r.source)
  const groups = [...new Set(keys)]
  const result = {}
  for (const arm of [
    'pathOnly',
    'guideOnly',
    'noRotation',
    'noState',
    'raw',
    'stateOnly',
    'muteState',
    'previous',
  ].includes(field)
    ? ['real']
    : Object.keys(arms)) {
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
  const extra = d.stageRuns
    ? ['previous', 'noState', 'stateOnly', 'muteState', 'raw']
    : d.rotationRuns
      ? ['noRotation', 'previous']
      : []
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
      ...extra.flatMap((c) => keys.map((k) => c + '_' + k)),
      ...(d.rotationRuns ? ['rotation_control_checkpoint'] : []),
      ...(d.stageRuns
        ? [
            'state_control_checkpoint',
            'target_seconds',
            'generated_seconds',
            'predicted_fraction',
            'constant_seconds',
          ]
        : []),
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
        ...extra.flatMap((c) => keys.map((k) => r[c]?.[k] ?? '')),
        ...(d.rotationRuns
          ? [run.arm === 'real' ? d.rotationRuns.find((z) => z.seed === run.seed).checkpoint : '']
          : []),
        ...(d.stageRuns
          ? [
              run.arm === 'real' ? d.stageRuns.find((z) => z.seed === run.seed).checkpoint : '',
              d.references[i].style.dwell,
              r.style.dwell,
              r.stage.fraction,
              d.references[i].constantSeconds,
            ]
          : []),
        r.response,
        run.checkpoint,
      ]),
    ),
  ]
}
