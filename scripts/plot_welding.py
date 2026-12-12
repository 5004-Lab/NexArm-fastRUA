"""Reproduce the entry and smoothing plots from per-seed CSV files without plotting libraries."""
import argparse
import csv
from pathlib import Path
from statistics import mean


def plot(study):
    def data(file):
        with (study/file).open(encoding='utf-8',newline='') as stream:
            return list(csv.DictReader(stream))
    profile=data('entry.csv')
    smooth=[s for s in data('smoothing.csv') if float(s['noise'])==2.25]
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="356" viewBox="0 0 1100 356">',
         '<title>板面对角焊，2.25 倍扰动下的起始误差与平滑惩罚对照</title>',
         '<rect width="1100" height="356" fill="white"/>',
         '<g font-family="Arial, Microsoft YaHei, sans-serif" font-size="14" fill="#172e43">']
    def text(x,y,value,anchor='middle',size=14):
        out.append(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}">{value}</text>')
    def line(x,y,x2,y2,color='#dce2e6',width=1):
        out.append(f'<path d="M{x:.2f} {y:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>')
    blue,red='#0068a3','#c94d06'
    text(56,25,'(a)  起始段的超差比例', 'start',17)
    text(606,25,'(b)  平滑性与合格率', 'start',17)
    text(56,49,'位置误差大于 1.5 mm 的回合占比 (%)','start')
    text(606,49,'全程合格率 (%)','start')
    for left,start,end,ticks,bottom,top,ys in [
            (56,0,40,list(range(0,41,4)),0,100,range(0,101,20)),
            (606,.10,.34,[.10,.14,.18,.22,.26,.30,.34],60,100,range(60,101,10))]:
        def X(x):
            return left+462*(x-start)/(end-start)
        def Y(y):
            return 275-209*(y-bottom)/(top-bottom)
        if left==56:
            out.append('<rect x="56" y="66" width="184.8" height="209" fill="#edf6fc"/>')
        for y in ys:
            text(left-9,Y(y)+5,y,'end')
            line(left,Y(y),left+462,Y(y))
        for x in ticks:
            text(X(x),295,x if left==56 else f'{x:.2f}')
            line(X(x),66,X(x),275)
        out.append(f'<rect x="{left}" y="66" width="462" height="209" fill="none" stroke="#334b5a"/>')
        if left==56:
            for i,(name,color) in enumerate([('PD',blue),('BC+ARS',red)]):
                points=[]
                for arc in range(2,41,2):
                    rows=[s for s in profile if s['method']==name and float(s['arc_mm'])==arc]
                    y=100*sum(int(s['over_1_5_mm']) for s in rows)/sum(int(s['n']) for s in rows)
                    points.append(f'{X(arc):.2f},{Y(y):.2f}')
                dash=' stroke-dasharray="7 3"' if not i else ''
                out.append(f'<polyline points="{" ".join(points)}" stroke="{color}" fill="none" stroke-width="2.5"{dash}/>')
                line(332,88+23*i,360,88+23*i,color,2.5)
                text(368,93+23*i,name+('   λ = 2' if i else ''),'start')
            text(287,320,'距起点的弧长 (mm)')
            text(287,344,'仅放大前 40 mm，底色为前 16 mm')
        else:
            points=[]
            for name,dx,dy in [('PD',-17,-12),('BC+ARS_2.0',4,19),('BC+ARS_0.5',-18,-13),('BC+ARS_0.0',-7,22)]:
                rows=[s for s in smooth if s['method']==name]
                x=X(mean(float(s['smooth']) for s in rows))
                y=Y(100*sum(int(s['passed_count']) for s in rows)/sum(int(s['count']) for s in rows))
                if name=='PD':
                    out.append(f'<rect x="{x-5:.2f}" y="{y-5:.2f}" width="10" height="10" fill="{blue}"/>')
                    text(x+dx,y+dy,'PD')
                else:
                    points.append(f'{x:.2f},{y:.2f}')
                    out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{red}"/>')
                    text(x+dx,y+dy,'λ = '+str(float(name.split('_')[1])))
            out.append(f'<polyline points="{" ".join(points)}" stroke="{red}" fill="none" stroke-dasharray="4 4"/>')
            text(837,320,'动作变化 RMS（归一化）')
            text(837,344,'每点 5 个新种子 × 32 回合，越靠左上越好')
    out.append('</g></svg>')
    (study/'tracking.svg').write_text('\n'.join(out)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('study',type=Path)
    plot(parser.parse_args().study)
