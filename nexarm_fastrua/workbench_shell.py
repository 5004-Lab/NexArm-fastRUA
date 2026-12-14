"""Navigation shared by the hardware console and the Fast-RUA workspaces."""


PAGES = (
    ("control", "机械臂控制", "#control"),
    ("telemetry", "运动遥测", "#telemetry"),
    ("capture", "数据采集", "#capture"),
    ("actions", "动作组与调试", "#actions"),
    ("real", "Fast-RUA 真机", "/fastrua/real/"),
    ("calibration", "相机标定", "/fastrua/real/calibration/"),
    ("simulation", "Fast-RUA 仿真", "/fastrua/"),
    ("reinforcement", "强化学习", "/fastrua/rl/"),
)


def navigation(active=None, *, local=False, lento=False):
    links = []
    for key, label, href in PAGES:
        if not local and href.startswith("#"):
            href = "/" + href
        attrs = ' aria-current="page"' if key == active else ""
        links.append(f'  <a href="{href}"{attrs}>{label}</a>')
        if key == "real" and lento:
            attrs = ' aria-current="page"' if active == "lento" else ""
            links.append(f'  <a href="/fastrua/lento/"{attrs}>Lento 1.0</a>')
    return '<nav class="page-nav" aria-label="工作台页面">\n' + "\n".join(links) + '\n</nav>'


def brand(*, local=False):
    href = "#control" if local else "/#control"
    return (f'<a class="brand" href="{href}" aria-label="NexArm 机械臂实验台">'
            '<span aria-hidden="true">N</span><b>NexArm</b><i></i><small>机械臂实验台</small></a>')


def render_shell(html, active, *, lento=False):
    return html.replace("<!-- workbench-brand -->", brand()).replace(
        "<!-- workbench-nav -->", navigation(active, lento=lento))
