"""Render a synchronized, downloadable process panel from an archived camera wall."""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import threading
import unicodedata

from .real_replay import STAGES, process_steps, read_events

_EXPORT = threading.Lock()
WIDTH, HEIGHT = 640, 960
INK, MUTED, ACCENT, LINE = '#eff4fb', '#a3b1c5', '#79ceff', '#334254'
PALETTE = dict(zip(STAGES, ('#acb9cd', '#c2abff', '#71d9ce', '#83caff', '#92dfad')))


def stamp(seconds):
    return f'{int(seconds)//60:02}:{int(seconds)%60:02}'


def wrap(text, width):
    for paragraph in text.expandtabs(4).splitlines():
        line, size = '', 0
        for char in paragraph:
            units = 2 if unicodedata.east_asian_width(char) in 'WFA' else 1
            if size + units > width:
                yield line
                line, size = '', 0
            size += units
            line += char
        yield line


@lru_cache(maxsize=16)
def font(size, mono=False):
    from PIL import ImageFont
    path = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf'
    if mono and Path(path).is_file():
        return ImageFont.truetype(path, size)
    for path in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                 '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc', 'msyh.ttc'):
        try:
            return ImageFont.truetype(path, size, index=2 if 'NotoSans' in path else 0)
        except OSError:
            continue
    raise ValueError('导出需要中文字体，请安装 Noto Sans CJK')


def panel(task, current, second):
    from PIL import Image, ImageDraw
    image = Image.new('RGB', (WIDTH, HEIGHT), '#151d29')
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=22, color=INK, mono=False):
        draw.text((x, y), text, font=font(size, mono and text.isascii()), fill=color, anchor='lt')

    def block(y, text, limit, size=22, color=INK, code=False):
        lines = list(wrap(text, int(579 / (size * .61))))
        for i, line in enumerate(lines[:limit]):
            if i == limit-1 and len(lines) > limit:
                line = line[:-2] + '…'
            label(28, y, line, size, color, code)
            y += size + 9
        return y

    now = current or dict(title='正在初始化', english='Initializing the run', stage='初始化', turn=0, text='')
    color = '#ff988a' if now.get('bad') else PALETTE[now['stage']]
    label(28, 26, '当前任务', 20, ACCENT)
    label(410, 26, f"TURN {now['turn']:02}  {stamp(second)}", 20, MUTED, True)
    y = block(66, task, 4, 25) + 18
    draw.line((28, y, 612, y), fill=LINE, width=2)
    y += 24
    for i, stage in enumerate(STAGES):
        x = 28 + i*118
        active = stage == now['stage']
        draw.rounded_rectangle((x, y, x+110, y+58), 5, fill=color if active else '#263344')
        draw.text((x+55, y+20), stage, font=font(20), fill='#122331' if active else MUTED, anchor='mm')
        caption = ('INIT', 'PLAN', 'VISION', 'ACTION', 'RESULT')[i]
        draw.text((x+55, y+43), caption, font=font(14, True), fill='#122331' if active else MUTED, anchor='mm')
    y = block(y+94, now['title'], 2, 28, color) + 5
    y = block(y, now['english'], 2, 22, MUTED) + 14
    if now.get('reply'):
        label(28, y, 'MODEL REPLY', 18, ACCENT, True)
        y += 31
    y = block(y, now['text'], 4, 22) + 16
    for key, heading, tint in [('code', 'PYTHON', '#d4c4ff'), ('output', 'OUTPUT', '#96dfca')]:
        if not now.get(key) or y >= HEIGHT-92:
            continue
        draw.line((28, y, 612, y), fill=LINE, width=2)
        label(28, y+22, heading, 19, ACCENT, True)
        y += 60
        limit = (HEIGHT-y-16)//30
        if key == 'code' and now.get('output'):
            limit = min(3, limit)
        y = block(y, now[key], limit, 21, tint, True) + 16
    return image


def encode(source, dest, job, steps):
    info = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=nb_frames,r_frame_rate', '-of', 'json', str(source)], timeout=20)
    stream = json.loads(info)['streams'][0]
    frames, rate = int(stream['nb_frames']), Fraction(stream['r_frame_rate'])
    args = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-threads', '2', '-i', str(source),
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{WIDTH}x{HEIGHT}',
            '-framerate', str(rate), '-i', 'pipe:0', '-filter_complex_threads', '1',
            '-filter_complex', f'[0:v]scale=-2:{HEIGHT},setsar=1[wall];[1:v]format=yuv420p[hud];'
                               '[wall][hud]hstack=shortest=1', '-an', '-c:v', 'libx264',
            '-preset', 'veryfast', '-crf', '19', '-threads', '2', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(dest)]
    count, previous = 0, None
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for frame in range(frames):
            t = float(frame / rate)
            while count < len(steps) and steps[count]['t'] <= t:
                count += 1
            # The final event may fall between the last frame and the end of the file.
            if frame == frames-1 and job.get('video', {}).get('state') == 'ready':
                count = len(steps)
            key = count, int(t)
            if key != previous:
                data = panel(job['task'], steps[count-1] if count else None, int(t)).tobytes()
                previous = key
            encoder.stdin.write(data)
    if encoder.returncode or not frames:
        raise ValueError('合成视频失败，请检查原始录像')


def report_video(source, job):
    folder = source.parent.parent
    target = source.with_name('report-v3.mp4')
    temp = source.with_name('report-v3.part.mp4')
    with _EXPORT:
        if target.is_file():
            return target
        try:
            encode(source, temp, job, process_steps(job, read_events(folder)))
            temp.replace(target)
        except (ImportError, OSError, subprocess.SubprocessError, KeyError, IndexError) as exc:
            raise ValueError('视频导出失败，请检查录像、磁盘和编码器') from exc
        finally:
            temp.unlink(missing_ok=True)
    return target
