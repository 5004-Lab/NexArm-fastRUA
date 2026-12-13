"""Read-only routes and fixed-seed paired transfer for a reviewed video corpus."""
from __future__ import annotations
import argparse
import json
from .lab_data import SETS, read, write
from .lab_service import at, files

JOINTS=('diagonal','vertical','ring')


def report(dataset=''):
    if not dataset:
        dataset=next((d['id'] for d in files(SETS,'manifest.json')
                      if d.get('state')=='ready' and d.get('format')=='arc-forecast-v1'),None)
    if not dataset:
        return {}
    folder=at(SETS,dataset)
    data=read(folder/'corpus.json')
    data.pop('image_hashes',None)
    examples={clip['id']:[] for clip in data['clips']}
    for split in ('train','val'):
        with (folder/(split+'.jsonl')).open(encoding='utf-8') as stream:
            for row in map(json.loads,stream):
                m=row['meta']
                examples[m['clip']].append(dict(id=row['id'],original=m['original'],offset=m['offset'],
                    times=m['times'],aug=m['aug'],truth=row['messages'][-1]['content'],delta=m['delta']))
    for clip in data['clips']:
        clip['examples']=examples[clip['id']]
        for key in ('points','weights'):
            clip.pop(key)
    data['previews']=[clip['id'] for clip in data['clips'] if (folder/'previews'/(clip['id']+'.jpg')).is_file()]
    if (folder/'transfer.json').exists():
        data['transfer']=read(folder/'transfer.json')
    return data


def sample(dataset,clip,window=''):
    folder=at(SETS,dataset)
    entry=next((c for c in read(folder/'corpus.json')['clips'] if c['id']==clip),None)
    if not entry:
        raise ValueError('片段不存在')
    if window=='timeline':
        return folder/'previews'/(entry['id']+'.jpg')
    relative=entry['sample']
    if window:
        with (folder/(entry['split']+'.jsonl')).open(encoding='utf-8') as stream:
            row=next((r for r in map(json.loads,stream) if r['meta']['clip']==clip and r['id']==window),None)
        if not row:
            raise ValueError('窗口不存在')
        relative=row['images'][0]
    image=(folder/relative).resolve()
    if image.suffix!='.jpg' or not image.is_relative_to((folder/'images').resolve()):
        raise ValueError('示范样本无效')
    return image


def replay(dataset,clip,joint):
    if joint not in JOINTS:
        raise ValueError('未包含这个工件')
    folder=at(SETS,dataset)
    if not any(c['id']==clip for c in read(folder/'corpus.json')['clips']):
        raise ValueError('无效片段')
    return read(folder/'replay'/f'{clip}-{joint}.json')


def previews(dataset,raw):
    """Build separate review contact sheets without changing any training files."""
    import cv2
    import hashlib
    import numpy as np
    from .lab_data import line
    from .weld_corpus import acquire,track
    folder=at(SETS,dataset)
    dest=folder/'previews'
    dest.mkdir(exist_ok=True)
    data=read(folder/'corpus.json')
    sources={i['id']:i for i in data['sources']}
    verified={}
    for clip in data['clips']:
        item=sources[clip['source']]
        shot=item['shots'][int(clip['id'].split('-')[-1])]
        cache=raw/('track-'+hashlib.sha256(line([item['sha256'],shot,'centroid-v2']).encode()).hexdigest()+'.npz')
        if cache.exists():
            with np.load(cache,allow_pickle=False) as samples:
                points,frames=samples['points'],samples['frames']
        else:
            if item['id'] not in verified:
                verified[item['id']]=acquire(item,raw)
            points,frames,_,_=track(verified[item['id']],shot)
        timeline=np.linspace(*clip['range'],36)
        sheet=np.zeros((6*144,6*256,3),np.uint8)
        for j,t in enumerate(timeline):
            k=int(np.argmin(np.abs(points[:,0]-t)))
            if abs(points[k,0]-t)>.31:
                raise ValueError('回放采样与审核范围不符')
            img=frames[k]
            h,w=img.shape[:2]
            factor=min(256/w,144/h)
            ww,hh=round(w*factor),round(h*factor)
            x,y=256*(j%6)+(256-ww)//2,144*(j//6)+(144-hh)//2
            sheet[y:y+hh,x:x+ww]=cv2.resize(img,(ww,hh),interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(dest/(clip['id']+'.jpg')),sheet,[cv2.IMWRITE_JPEG_QUALITY,84]):
            raise OSError('写入回放图失败')


def experiment(dataset,mix):
    from .weld_mix_service import MixedLab
    from .weld_skill import Skills
    folder=at(SETS,dataset)
    dest=folder/'replay'
    dest.mkdir(exist_ok=True)
    mixed=MixedLab()
    mixed.completed(mix)
    study=dict(mix=mix,seed=9971,pairs=32,results=[],skipped=[])
    for c in read(folder/'corpus.json')['clips']:
        for joint in JOINTS:
            try:
                scene=Skills.transfer(c,joint,mix,mixed)
            except ValueError as err:
                study['skipped'].append(dict(clip=c['id'],joint=joint,reason=str(err)))
                continue
            write(dest/f"{c['id']}-{joint}.json",scene)
            tracks=scene['tracks']
            study['results'].append(dict(clip=c['id'],joint=joint,split=c['split'],group=c['group'],
                rmse=[r['rmse'] for r in tracks],passed=[r['success'] for r in tracks],clipped=scene['clipped']))
    write(folder/'transfer.json',study)
    print(len(study['results']),'paired settings;',len(study['skipped']),'excluded')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset')
    parser.add_argument('mix')
    parser.add_argument('--previews',help='Directory containing source videos or local tracking cache')
    args=parser.parse_args()
    experiment(args.dataset,args.mix)
    if args.previews:
        from pathlib import Path
        previews(args.dataset,Path(args.previews))
