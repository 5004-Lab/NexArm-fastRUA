"""Install the shared workbench navigation and responsive native-console layout."""

import argparse
from pathlib import Path
import re
from shutil import copyfile
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nexarm_fastrua.workbench_shell import brand, navigation


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Console layout anchor not found or ambiguous: {old}")
    return source.replace(old, new, 1)


def edit_module(path, marker, replacements):
    source = path.read_text(encoding="utf-8")
    if marker in source:
        return
    for old, new in replacements:
        source = replace_once(source, old, new)
    path.write_text(source, encoding="utf-8")


def install_endpoint(src):
    edit_module(src / "main.js", "${tcpTelemetry}", [
        ("import { createWorkspace }", "import { calibratedJoints, tcpTelemetry } from './fastrua-endpoint.js';\nimport { createWorkspace }"),
        ("import workcell from './workcell.json';\n", ""),
        ('        <div class="current-tcp"><span>当前末端</span><output id="tcp-reading">—</output></div>\n', ''),
        ('        <p id="plan-notice"', '        ${tcpTelemetry}\n        <p id="plan-notice"'),
        ('min="${axis === \'Z\' ? workcell.floor_mm + 5.1 : -workcell.max_reach_mm}" max="${workcell.max_reach_mm}"',
         'min="-600" max="600"'),
        ('<button id="preview-target" type="submit">检查路径</button><button id="move-target" class="primary-button" type="button" disabled>移动到目标</button>',
         '<button id="move-target" class="primary-button" type="button" disabled>移动到目标</button><button id="preview-target" type="submit">预览路径</button>'),
        ('确认目标并检查路径</button><button type="button" id="target-cancel">取消</button><span>选点只修改目标，执行仍需点击“移动到目标”</span>',
         '应用坐标</button><button type="button" id="target-cancel">取消</button>'),
        ('    state = latest;\n', '    state = latest;\n    twin.setJointProfile(calibratedJoints(state), state.fastrua_control_model_signature);\n'),
    ])
    edit_module(src / "workspace.js", "createTcpReadout", [
        ("import workcell from './workcell.json';\nimport { targetKey, nudgeTarget } from './target-space.js';",
         "import { createTcpReadout } from './fastrua-endpoint.js';\nimport { nudgeTarget } from './target-space.js';"),
        ("  const form = $('#target-form');", "  const updateReadout = createTcpReadout(twin);\n  const form = $('#target-form');"),
        ("  let validatedTarget = '';\n", ""),
        ("  const insideWorkspace = ([x, y, z]) => Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) &&\n"
         "    z > workcell.floor_mm + 5 && Math.hypot(x, y, z) <= workcell.max_reach_mm;",
         "  const validTarget = xyz => xyz.every(value => Number.isFinite(value) && Math.abs(value) <= 600);"),
        (" || !insideWorkspace(values()) || validatedTarget !== targetKey(values())", " || !validTarget(values())"),
        ("state.remote_view || working || !state.connected || !insideWorkspace(values())",
         "state.remote_view || working || selecting || !state.connected || !validTarget(values())"),
        ("state.remote_view || !insideWorkspace(values())", "state.remote_view || !validTarget(values())"),
        ("    validatedTarget = '';\n", ""),
        ("    twin.target(insideWorkspace(xyz) ? xyz : null);\n"
         "    const outside = xyz.every(Number.isFinite) && !insideWorkspace(xyz);\n"
         "    setNotice(outside ? '目标超出模型工作空间，请调整坐标' : '', outside ? 'error' : '');",
         "    twin.target(validTarget(xyz) ? xyz : null);\n"
         "    setNotice('');\n"
         "    updateReadout(getState(), xyz);"),
        ("insideWorkspace(values()) ? values() : measured && insideWorkspace(measured)", "validTarget(values()) ? values() : measured && validTarget(measured)"),
        ("        setNotice(insideWorkspace(values()) ? '目标尚未确认。请从不同角度检查 XYZ，再确认并检查路径' : '目标超出模型工作空间，请调整 XYZ', insideWorkspace(values()) ? '' : 'error');\n", ""),
        ("      setNotice('已进入三维编辑：拖动红 X、绿 Y、蓝 Z 箭头，或用毫米步长微调。确认后预检路径');\n", ""),
        ("  $('#target-confirm').onclick = () => request(false);", "  $('#target-confirm').onclick = () => pickMode(false);"),
        ("    setNotice('目标已调整，请确认 XYZ 并重新检查路径');\n", ""),
        ("if (working || getState().remote_view || (move && (!canMove() || selecting || validatedTarget !== targetKey(values()))) || !form.reportValidity()) return;",
         "if (working || selecting || !getState().connected || getState().remote_view || (move && !canMove()) || !form.reportValidity()) return;"),
        ("if (!insideWorkspace(xyz)) return;", "if (!validTarget(xyz)) return;"),
        ("      if (!move && selecting) pickMode(false);\n      validatedTarget = targetKey(xyz);\n", ""),
        ("setNotice(move ? '正在校验并启动…' : '检查路径…');", "setNotice(move ? '正在规划并提交运动…' : '正在预览路径…');"),
        ("运动已提交，等待实测到位", "运动已提交"),
        ("      twin.setPath([]);\n      setNotice(error.message, 'error');",
         "      if (requestRevision === targetRevision) {\n        twin.setPath([]);\n        setNotice(error.message, 'error');\n      }"),
        ("  let showingPhase = false;\n", ""),
        ("      if (state.motion_phase) {\n"
         "        const { name, index, total } = state.motion_phase;\n"
         "        const text = `第 ${index}/${total} 段 · ${name}`;\n"
         "        if (planStatus.textContent !== text) setNotice(text);\n"
         "        showingPhase = true;\n"
         "      } else if (showingPhase) {\n"
         "        setNotice('');\n"
         "        showingPhase = false;\n"
         "      }\n"
         "      if (!state.connected || !state.angles || !state.tcp) {\n"
         "        $('#tcp-reading').textContent = '—';\n"
         "        return;\n"
         "      }\n"
         "      $('#tcp-reading').textContent = state.tcp.map((value, i) => `${axes[i]} ${value.toFixed(1)}`).join('   ');",
         "      updateReadout(state, values());\n"
         "      if (!state.connected || !state.angles || !state.tcp) return;"),
    ])
    install_twin(src)
    install_ranges(src)


def install_twin(src):
    edit_module(src / "twin.js", "setJointProfile", [
        ("import { toScene, fromScene } from './target-space.js';",
         "import { toScene, fromScene } from './target-space.js';\nimport { toPulse, toRadians } from './fastrua-endpoint.js';"),
        ("return { update() {}, view()", "return { update() {}, setJointProfile() {}, commandPosition() {}, view()"),
        ("  let readings;\n", "  let readings;\n  let jointProfile = joints;\n  let profileSignature;\n  let lastCommandKey;\n  let lastCommandPoint;\n"),
        ("  function applyReadings() {\n"
         "    if (!robot || !readings) return;\n"
         "    const values = Object.fromEntries(joints.map((joint, i) => [\n"
         "      joint.joint, joint.sign * (readings[i][0] - joint.zero) / joint.ticks,\n"
         "    ]));\n"
         "    robot.setJointValues(values);\n"
         "  }",
         "  function setEncoderPose(pulses) {\n"
         "    robot.setJointValues(Object.fromEntries(jointProfile.map((joint, i) => [\n"
         "      joint.joint, toRadians(joint, pulses[i]),\n"
         "    ])));\n"
         "  }\n\n"
         "  function applyReadings() {\n"
         "    if (robot && readings) setEncoderPose(readings.map(([pulse]) => pulse));\n"
         "  }"),
        ("  return {\n    update(value) {",
         "  return {\n"
         "    setJointProfile(profile, signature) {\n"
         "      if (signature === profileSignature && Boolean(profile) === (jointProfile !== joints)) return;\n"
         "      profileSignature = signature;\n"
         "      jointProfile = profile ?? joints;\n"
         "      lastCommandKey = undefined;\n"
         "      applyReadings();\n"
         "      invalidate();\n"
         "    },\n"
         "    commandPosition(angles) {\n"
         "      if (!robot || !readings || angles.length !== jointProfile.length || !angles.every(Number.isFinite)) return null;\n"
         "      // The controller reports rounded angles. Recover its last integer encoder command.\n"
         "      const pulses = angles.map((degrees, i) => toPulse(jointProfile[i], degrees));\n"
         "      const key = pulses.join(',');\n"
         "      if (key === lastCommandKey) return lastCommandPoint;\n"
         "      setEncoderPose(pulses);\n"
         "      const point = robot.links.base_link.worldToLocal(flange.getWorldPosition(new THREE.Vector3()));\n"
         "      applyReadings();\n"
         "      lastCommandKey = key;\n"
         "      lastCommandPoint = point.toArray().map(value => value * 1000);\n"
         "      return lastCommandPoint;\n"
         "    },\n"
         "    update(value) {"),
    ])
    edit_module(src / "twin.js", "new THREE.AxesHelper(0.034)", [
        ("    robot.links.gripper_link.add(flange);",
         "    robot.links.gripper_link.add(flange);\n"
         "    flange.add(new THREE.AxesHelper(0.034));"),
    ])


def install_ranges(src):
    edit_module(src / "telemetry.js", "calibratedJoints", [
        ("import { jointAngle } from './joint-units.js';",
         "import { calibratedJoints, jointBounds } from './fastrua-endpoint.js';"),
        ("const limits = joints.map((joint, i) => [jointAngle(i, joint.min), jointAngle(i, joint.max)].sort((a, b) => a - b));",
         "const configuredLimits = jointBounds(joints);"),
        ("const closedAngle = limits[5][1];", "const closedAngle = configuredLimits[5][1];"),
        ('六轴运动范围</h2><span class="chart-unit">模型角度 (°)', '六轴运动范围</h2><span class="chart-unit">软件行程 (°)'),
        ('<table aria-label="各舵机常规角度范围与实测">', '<table aria-label="六轴软件行程上下限与实测">'),
        ('<td>${limits[i][0].toFixed(1)}</td><td><output>—</output></td><td>${limits[i][1].toFixed(1)}</td>',
         '<td class="range-bound">${configuredLimits[i][0].toFixed(1)}</td><td><output>—</output></td><td class="range-bound">${configuredLimits[i][1].toFixed(1)}</td>'),
        ('<footer class="figure-note">常规行程 · 红色实测值表示超出范围</footer>',
         '<footer class="figure-note" id="range-source">来源：本机 joints.json · 红色表示实测超出软件行程</footer>'),
        ("function rangeOption(measured) {", "function rangeOption(measured, limits) {"),
        ("常规范围  ", "软件行程  "),
        ("  const limitRows = [...document.querySelectorAll('[data-limit]')];",
         "  const limitRows = [...document.querySelectorAll('[data-limit]')];\n"
         "  const rangeSource = document.querySelector('#range-source');\n"
         "  let limits = configuredLimits;\n"
         "  let rangeSignature;\n"
         "  let hasProfile = false;"),
        ("rangeOption(angles)", "rangeOption(angles, limits)"),
        ("() => angles?.join(',')", "() => `${hasProfile}:${rangeSignature}:${angles?.join(',')}`"),
        ("      const live = state.connected && state.angles;\n"
         "      if (live && revision === state.revision) return;\n"
         "      if (!live && angles === null) return;",
         "      const profile = calibratedJoints(state);\n"
         "      const signature = state.fastrua_control_model_signature;\n"
         "      const rangeChanged = Boolean(profile) !== hasProfile || signature !== rangeSignature;\n"
         "      if (rangeChanged) {\n"
         "        rangeSignature = signature;\n"
         "        hasProfile = Boolean(profile);\n"
         "        limits = profile ? jointBounds(profile) : configuredLimits;\n"
         "        rangeSource.textContent = (profile ? '控制器标定：J1–J5 原机配置 + 实测，J6 原机配置' : '来源：本机 joints.json') + ' · 红色表示超出软件行程';\n"
         "        limitRows.forEach((row, i) => {\n"
         "          row.cells[1].textContent = limits[i][0].toFixed(1);\n"
         "          row.cells[3].textContent = limits[i][1].toFixed(1);\n"
         "          const joint = (profile ?? joints)[i];\n"
         "          row.title = `配置编码器计数 ${joint.min}–${joint.max}`;\n"
         "        });\n"
         "      }\n"
         "      const live = state.connected && state.angles;\n"
         "      if (!rangeChanged && (live ? revision === state.revision : angles === null)) return;"),
        ("      if (live && !archiveMode) {", "      if (live && !archiveMode && revision !== state.revision) {"),
    ])


def install_motion_dashboard(src):
    move = '<button id="move-joints" class="primary-button" type="submit" disabled>移动关节</button>'
    read = '<button id="read-joint-targets" type="button">取实测</button>'
    edit_module(src / "main.js", "${trajectoryPanel}", [
        ("import { chart, createTelemetry, jointRangeTable } from './telemetry.js';",
         "import { chart, createTelemetry, jointRangeTable } from './telemetry.js';\n"
         "import { trajectoryPanel } from './fastrua-trajectory.js';"),
        (read + "</div>", '<div class="joint-actions">' + move + read + "</div></div>"),
        ('<div class="manual-footer"><span id="manual-state" role="status"></span>' + move + "</div>",
         '<p id="manual-state" class="manual-result" role="status"></p>'),
        ("    ${chart('angle')}\n    ${jointRangeTable()}", "    ${chart('angle')}\n    ${trajectoryPanel}\n    ${jointRangeTable()}"),
    ])
    edit_module(src / "telemetry.js", "mountTrajectory", [
        ("import { calibratedJoints, jointBounds } from './fastrua-endpoint.js';",
         "import { calibratedJoints, jointBounds } from './fastrua-endpoint.js';\n"
         "import { mountTrajectory } from './fastrua-trajectory.js';"),
        ("  const limitRows = [...document.querySelectorAll('[data-limit]')];",
         "  const updateTrajectory = mountTrajectory(document.querySelector('.trajectory-panel'));\n"
         "  const limitRows = [...document.querySelectorAll('[data-limit]')];"),
        ("      plots.forEach(plot => plot());", "      plots.forEach(plot => plot());\n"
         "      updateTrajectory(history.tcp, displaySeconds, historyVersion, archiveMode);"),
    ])
    edit_module(src / "main.js", "${motionReportPanel}", [
        ("import { trajectoryPanel } from './fastrua-trajectory.js';",
         "import { trajectoryPanel } from './fastrua-trajectory.js';\n"
         "import { motionReportPanel } from './fastrua-motion-analysis.js';"),
        ("    ${jointRangeTable()}\n  </div>", "    ${jointRangeTable()}\n  </div>\n  ${motionReportPanel}"),
    ])
    edit_module(src / "telemetry.js", "archiveClock", [
        ("  let archiveMode = false;", "  let archiveMode = false;\n  let archiveClock;"),
        ("  function add(key, stamp, values) {", "  function add(key, stamp, values, moving) {"),
        ("    series.push({ stamp, values });", "    series.push({ stamp, values, moving });"),
        ("updateTrajectory(history.tcp, displaySeconds, historyVersion, archiveMode);",
         "updateTrajectory(history.tcp, historyVersion, archiveMode, archiveClock);"),
        ("        add('tcp', revision, tcp);", "        add('tcp', revision, tcp, state.moving);"),
        ("    load(samples, events = []) {\n      archiveMode = true;",
         "    load(samples, events = [], clock) {\n      archiveMode = true;\n      archiveClock = clock;"),
        ("        add('tcp', stamp, sample.connected ? sample.tcp : null);",
         "        add('tcp', stamp, sample.connected ? sample.tcp : null, sample.moving);"),
    ])
    edit_module(src / "history.js", "?.metadata?.clock", [
        ("    telemetry.load(rows, events);",
         "    telemetry.load(rows, events, sessions.find(session => session.id === selected)?.metadata?.clock);"),
    ])
    edit_module(src / "main.js", "installChartZoom", [
        ("import { motionReportPanel } from './fastrua-motion-analysis.js';",
         "import { motionReportPanel } from './fastrua-motion-analysis.js';\n"
         "import { installChartZoom } from './fastrua-chart-zoom.js';"),
        ("const telemetry = createTelemetry();", "installChartZoom();\nconst telemetry = createTelemetry();"),
    ])
    edit_module(src / "telemetry.js", "jointError", [
        ("  function add(key, stamp, values, moving) {", "  function add(key, stamp, values, moving, jointError) {"),
        ("    series.push({ stamp, values, moving });", "    series.push({ stamp, values, moving, jointError });"),
        ("        add('tcp', revision, tcp, state.moving);",
         "        const jointError = state.action_angles?.map((value, i) => Number.isFinite(value) && Number.isFinite(angles[i]) ? value - angles[i] : null);\n"
         "        add('tcp', revision, tcp, state.moving, jointError);"),
        ("        add('error', revision, state.action_angles?.map((value, i) => value - angles[i]));",
         "        add('error', revision, jointError);"),
        ("        add('tcp', stamp, sample.connected ? sample.tcp : null, sample.moving);",
         "        const jointError = actual && sample.action_angles?.map((value, i) => Number.isFinite(value) && Number.isFinite(actual[i]) ? value - actual[i] : null);\n"
         "        add('tcp', stamp, sample.connected ? sample.tcp : null, sample.moving, jointError);"),
        ("        add('error', stamp, actual && sample.action_angles ? sample.action_angles.map((v, i) => v - actual[i]) : null);",
         "        add('error', stamp, jointError);"),
    ])


def install_gripper(src):
    edit_module(src / "main.js", "${gripperPanel}", [
        ("import { calibratedJoints, tcpTelemetry }", "import { calibratedJoints, tcpTelemetry, gripperPanel, mountGripperControl }"),
        ('        <p id="manual-state" class="manual-result" role="status"></p>\n      </form>',
         '        <p id="manual-state" class="manual-result" role="status"></p>\n      </form>\n      ${gripperPanel}'),
        ("const telemetry = createTelemetry();", "const telemetry = createTelemetry();\nconst updateGripper = mountGripperControl(perform);\nlet lastParkMessage;"),
        ("function render() {", "function render() {\n  updateGripper(state, liveControl() && !busy);"),
        ("&& !state.task && !state.moving && state.board == null;", "&& !state.task && !state.moving && !state.console_motion?.active && state.board == null;"),
        ("    lastResult = state.result;", "    lastResult = state.result;\n"
         "    const park = state.console_motion;\n"
         "    if (park?.action === 'park' && park.message !== lastParkMessage) {\n"
         "      lastParkMessage = park.message;\n"
         "      notice(park.message, park.status === 'interrupted');\n"
         "    }"),
    ])


def install_layout(console):
    path = console / "src/main.js"
    source = path.read_text(encoding="utf-8")
    source, count = re.subn(r'<nav class="page-nav" aria-label="工作台页面">.*?</nav>', navigation(local=True), source, flags=re.S)
    if count != 1:
        raise ValueError("Console navigation location was not found or was ambiguous")
    source, count = re.subn(r'<a class="brand" href="#control" aria-label="NexArm 机械臂实验台">.*?</a>', brand(local=True), source, flags=re.S)
    if count != 1:
        raise ValueError("Console brand location was not found or was ambiguous")
    source = source.replace("import bot from 'lucide-static/icons/bot.svg?raw';\n", "", 1)
    if "id=\"control-history\"" not in source:
        source = replace_once(source, "${historyToolbar}\n<main", "<main")
        source = replace_once(source, '<div class="work-page" id="page-control">',
                              '<div class="work-page" id="page-control">\n'
                              '  <details class="history-panel" id="control-history"><summary>操作记录</summary>${historyToolbar}</details>')
        anchor = '    <nav class="signal-nav" aria-label="遥测信号">'
        source = replace_once(source, anchor, '    <div id="telemetry-history"></div>\n' + anchor)
        anchor = "  if (activePage === 'capture') {"
        source = replace_once(source, anchor, "  const historyHost = $(activePage === 'telemetry' ? '#telemetry-history' : '#control-history');\n"
                              "  const historyBar = $('.history-toolbar');\n"
                              "  if (historyBar.parentElement !== historyHost) historyHost.append(historyBar);\n" + anchor)
        source = source.replace("末端与关节控制</h2>", "末端控制</h2>", 1)
        source = source.replace("<h3>关节控制</h3>", "<h3>关节目标</h3>", 1)
    if "import './fastrua-layout.css';" not in source:
        source = replace_once(source, "import './workbench.css';", "import './workbench.css';\nimport './fastrua-shell.css';\nimport './fastrua-layout.css';")
    for filename, destination in (("shell.css", "fastrua-shell.css"), ("native-layout.css", "fastrua-layout.css"),
                                  ("native-endpoint.js", "fastrua-endpoint.js"), ("native-trajectory.js", "fastrua-trajectory.js"),
                                  ("native-motion-analysis.js", "fastrua-motion-analysis.js"), ("native-chart-zoom.js", "fastrua-chart-zoom.js")):
        copyfile(ROOT / "nexarm_fastrua/web" / filename, path.with_name(destination))
    path.write_text(source, encoding="utf-8")
    install_endpoint(path.parent)
    install_motion_dashboard(path.parent)
    install_gripper(path.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--console-source", type=Path, default=Path("/home/ztl/nexarm-console"))
    install_layout(parser.parse_args().console_source)
