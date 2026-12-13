import * as T from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { root } from './research.js'

const files = new Map()
export function sceneData(name) {
  if (!files.has(name))
    files.set(
      name,
      fetch(root + 'static/ur5e-' + name + '-v1.gz', { cache: 'no-cache' })
        .then(async (res) => {
          if (!res.ok) throw Error('无法读取 UR5e 场景')
          return new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).json()
        })
        .catch((e) => {
          files.delete(name)
          throw e
        }),
    )
  return files.get(name)
}
const quat = (q) => new T.Quaternion(q[1], q[2], q[3], q[0])
const vector = (p) => new T.Vector3(...p)
function geometry(g, m) {
  const [a, b, c] = g.size
  if (g.kind === 6) return new T.BoxGeometry(a * 2, b * 2, c * 2)
  if (g.kind === 3) return new T.CapsuleGeometry(a, 2 * b, 6, 18).rotateX(Math.PI / 2)
  if (g.kind === 5) return new T.CylinderGeometry(a, a, 2 * b, 32).rotateX(Math.PI / 2)
  const geo = new T.BufferGeometry()
  const [v, f] = m.meshes[g.mesh]
  geo.setAttribute(
    'position',
    new T.Float32BufferAttribute(
      v.map((x) => x / 1e5),
      3,
    ),
  )
  geo.setIndex(f)
  geo.computeVertexNormals()
  return geo
}
function release(o) {
  o.traverse((n) => {
    n.geometry?.dispose()
    n.material?.dispose()
  })
  o.clear()
}
// When WebGL is unavailable, still project the MJCF transforms and solved TCP
// positions through OrbitControls. Never substitute a canned arm animation.
function skeleton(canvas) {
  const ctx = canvas.getContext('2d')
  let ratio = 1
  return {
    setPixelRatio(r) {
      ratio = r
    },
    setSize(w, h) {
      canvas.width = w * ratio
      canvas.height = h * ratio
    },
    dispose() {},
    render(scene, camera, bodies, traces) {
      scene.updateMatrixWorld()
      camera.updateMatrixWorld()
      const w = canvas.width,
        h = canvas.height
      ctx.fillStyle = '#f5f9fc'
      ctx.fillRect(0, 0, w, h)
      function at(p) {
        const v = p.clone().project(camera)
        return [((v.x + 1) * w) / 2, ((1 - v.y) * h) / 2]
      }
      function stroke(points, color, width, dashed = false) {
        ctx.strokeStyle = color
        ctx.lineWidth = width * ratio
        ctx.lineCap = 'round'
        ctx.setLineDash(dashed ? [5 * ratio, 4 * ratio] : [])
        ctx.beginPath()
        for (const [i, p] of points.entries()) ctx[i ? 'lineTo' : 'moveTo'](...at(p))
        ctx.stroke()
      }
      for (let i = -8; i <= 8; i++) {
        const v = i / 10
        stroke([vector([v, -0.8, 0]), vector([v, 0.8, 0])], '#dbe5ed', 0.8)
        stroke([vector([-0.8, v, 0]), vector([0.8, v, 0])], '#dbe5ed', 0.8)
      }
      const joints = bodies.slice(1, 9).map((b) => b.getWorldPosition(new T.Vector3()))
      for (let i = 1; i < joints.length; i++) {
        const seg = joints.slice(i - 1, i + 1)
        stroke(seg, '#3b5467', i < 5 ? 15 : 10)
        stroke(seg, i === 2 || i === 5 ? '#66b7dd' : '#bccbd5', i < 5 ? 11 : 6)
      }
      for (const obj of traces.children) {
        if (obj.isLine) {
          const g = obj.geometry,
            p = g.attributes.position
          stroke(
            Array.from({ length: Math.min(p.count, g.drawRange.count) }, (_, i) =>
              new T.Vector3().fromBufferAttribute(p, i),
            ),
            obj.material.color.getStyle(),
            2,
            !!obj.material.isLineDashedMaterial,
          )
        } else {
          stroke([joints.at(-1), obj.position], '#223546', 3)
          ctx.beginPath()
          ctx.arc(...at(obj.position), 4 * ratio, 0, 2 * Math.PI)
          ctx.fillStyle = '#d95319'
          ctx.fill()
        }
      }
    },
  }
}
export function createScene(canvas, m) {
  const context = canvas.getContext('webgl2', {
    antialias: true,
    alpha: false,
    powerPreference: 'high-performance',
  })
  const renderer = context
    ? new T.WebGLRenderer({ canvas, context, antialias: true, alpha: false })
    : skeleton(canvas)
  let pixelRatio = Math.min(1.35, devicePixelRatio)
  renderer.setPixelRatio(pixelRatio)
  let playing = false,
    repaint = 0,
    slowFrames = 0
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(38, 1, 0.006, 20)
  scene.background = new T.Color(0xf4f8fb)
  camera.up.set(0, 0, 1)
  const controls = new OrbitControls(camera, canvas)
  controls.minDistance = 0.12
  controls.maxDistance = 5
  controls.maxPolarAngle = Math.PI * 0.97
  const draw = () => renderer.render(scene, camera, bodies, trajectories)
  const invalidate = () => {
    if (playing || repaint) return
    repaint = requestAnimationFrame(() => {
      repaint = 0
      draw()
    })
  }
  controls.addEventListener('change', invalidate)
  const light = new T.DirectionalLight(0xffffff, 2.1)
  light.position.set(-2, -2, 5)
  const rim = new T.DirectionalLight(0xe5f5ff, 1.4)
  rim.position.set(3, 1, 2)
  scene.add(new T.HemisphereLight(0xffffff, 0xbcc6d8, 1.63), light, rim)
  const bodies = [],
    hinges = []
  for (const spec of m.bodies) {
    const b = new T.Group()
    b.position.fromArray(spec.pos)
    const base = quat(spec.rot)
    b.quaternion.copy(base)
    if (spec.axis) hinges.push({ b, base, axis: vector(spec.axis), ref: spec.ref, j: spec.joint })
    ;(bodies[spec.parent] || scene).add(b)
    bodies.push(b)
  }
  const shapes = new Map()
  if (context)
    for (const g of m.geoms) {
      const shape = g.kind === 7 ? g.mesh : g.kind + ':' + g.size.join(',')
      if (!shapes.has(shape)) shapes.set(shape, geometry(g, m))
      const mesh = new T.Mesh(
        shapes.get(shape),
        new T.MeshStandardMaterial({
          color: new T.Color(...g.rgb).convertSRGBToLinear(),
          roughness: 0.68,
          metalness: 0.15,
          side: T.DoubleSide,
        }),
      )
      mesh.position.fromArray(g.pos)
      mesh.quaternion.copy(quat(g.rot))
      mesh.updateMatrix()
      mesh.matrixAutoUpdate = false
      bodies[g.b].add(mesh)
    }
  const grid = new T.GridHelper(2.2, 22, 0xadbdcc, 0xd7e0e7)
  grid.rotation.x = Math.PI / 2
  scene.add(grid)
  const trajectories = new T.Group(),
    hinge = new T.Quaternion()
  scene.add(trajectories)
  let line,
    tip,
    path,
    center = new T.Vector3(0.55, 0, 0.32)
  function view(v = 'full') {
    const target = v === 'full' ? new T.Vector3(0.35, -0.06, 0.38) : center.clone()
    const cam = {
      full: [1.36, -1.65, 1.05],
      tip: [0.38, -0.47, 0.3],
      top: [0, -0.001, 0.82],
      side: [0.04, -0.8, 0.16],
    }[v]
    camera.position.copy(target).add(vector(cam))
    controls.target.copy(target)
    controls.update()
    draw()
  }
  function tracks(st, k) {
    release(trajectories)
    const active = m.modes[st.weld_mode]
    m.bodies.forEach(({ name }, i) => {
      if (Object.values(m.modes).includes(name)) bodies[i].visible = name === active
    })
    function trace(pts, color, dashed = false) {
      const mat = dashed
        ? new T.LineDashedMaterial({ color, dashSize: 0.006, gapSize: 0.003 })
        : new T.LineBasicMaterial({ color })
      const l = new T.Line(new T.BufferGeometry().setFromPoints(pts.map(vector)), mat)
      if (dashed) l.computeLineDistances()
      trajectories.add(l)
      return l
    }
    trace(st.overlays_3d.obs, 0x687788)
    trace(st.overlays_3d.target, 0x172839, true)
    trace(st.overlays_3d[k], 0x0072bd)
    center = new T.Box3().setFromPoints(st.overlays_3d.target.map(vector)).getCenter(new T.Vector3())
    path = st.tip_trajectories_3d[k].map(vector)
    line = trace(st.tip_trajectories_3d[k], 0xd95319)
    tip = new T.Mesh(new T.SphereGeometry(0.004, 16, 10), new T.MeshBasicMaterial({ color: 0xd95319 }))
    trajectories.add(tip)
  }
  function pose(q, d) {
    for (const { b, base, axis, j, ref } of hinges)
      b.quaternion.copy(base).multiply(hinge.setFromAxisAngle(axis, q[j] - ref))
    const a = Math.floor(d)
    tip.position.lerpVectors(path[a], path[Math.min(a + 1, path.length - 1)], d - a)
    line.geometry.setDrawRange(0, a + 1)
    draw()
  }
  const ro = new ResizeObserver(([e]) => {
    const { width, height } = e.contentRect
    if (!width || !height) return
    camera.aspect = width / height
    camera.updateProjectionMatrix()
    renderer.setSize(width, height, false)
    draw()
  })
  ro.observe(canvas)
  view()
  return {
    reduced: !context,
    setPlayback(active) {
      playing = active
      if (playing) {
        cancelAnimationFrame(repaint)
        repaint = 0
      } else invalidate()
    },
    adjustQuality(fps) {
      slowFrames = fps < 42 ? slowFrames + 1 : 0
      if (slowFrames >= 2 && pixelRatio > 0.76) {
        pixelRatio = Math.max(0.75, pixelRatio * 0.8)
        renderer.setPixelRatio(pixelRatio)
        slowFrames = 0
      }
    },
    view,
    tracks,
    pose,
    dispose() {
      cancelAnimationFrame(repaint)
      controls.removeEventListener('change', invalidate)
      ro.disconnect()
      controls.dispose()
      release(scene)
      renderer.dispose()
    },
  }
}
