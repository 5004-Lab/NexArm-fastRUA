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
    for filename, destination in (("shell.css", "fastrua-shell.css"), ("native-layout.css", "fastrua-layout.css")):
        copyfile(ROOT / "nexarm_fastrua/web" / filename, path.with_name(destination))
    path.write_text(source, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--console-source", type=Path, default=Path("/home/ztl/nexarm-console"))
    install_layout(parser.parse_args().console_source)
