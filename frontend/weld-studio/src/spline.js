// Matches experience.motion.basis and SplinePolicy.forward. The saved coefficients
// already contain the output scale. Never add channels not observed by the dataset.
export function decode(controls, mask, count = 641) {
  const k = controls.length
  if (k < 4 || count < 2) throw Error('三次样条至少需要四个控制系数')
  const knots = [0, 0, 0, ...Array.from({ length: k - 2 }, (_, i) => i / (k - 3)), 1, 1, 1]
  const details = Array.from({ length: count }, (_, step) => {
    const t = step / (count - 1)
    let b = knots.slice(0, -1).map((x, i) => +(t >= x && t < knots[i + 1]))
    for (let d = 1; d <= 3; d++) {
      b = b.slice(0, -1).map((_, i) => {
        const a = knots[i + d] - knots[i],
          c = knots[i + d + 1] - knots[i + 1]
        return (a ? (b[i] * (t - knots[i])) / a : 0) + (c ? (b[i + 1] * (knots[i + d + 1] - t)) / c : 0)
      })
    }
    if (step === count - 1) b[k - 1] = 1
    const q = mask.map((ok, j) => {
      if (!ok) return null
      const v = controls.reduce((acc, c, i) => acc + b[i] * c[j], 0)
      return j === 0 ? t + v * 4 * t * (1 - t) : v
    })
    return { t, b, q }
  })
  return { q: details.map((x) => x.q), details, knots }
}
