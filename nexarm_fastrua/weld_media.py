"""Import the byte-identical source set and make time-indexed browser previews."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
import tarfile
import time

from .weld_archive import RAW,WORK,source_name
from .weld_corpus import CATALOG,digest
from .lab_data import read,write


def import_files(path):
    import shutil
    sources=read(CATALOG)
    folder=RAW/'video'
    folder.mkdir(parents=True,exist_ok=True)
    archive=tarfile.open(path,mode='r:') if path.is_file() else None
    entries=[]
    try:
        for i,s in enumerate(sources,1):
            name=source_name(i,s)
            destination=folder/name
            if not destination.exists():
                tmp=destination.with_suffix('.part')
                if archive:
                    member=archive.getmember(s['file'])
                    if not member.isfile() or member.size!=s['size']:
                        raise ValueError(name)
                    with archive.extractfile(member) as stream,tmp.open('wb') as f:
                        shutil.copyfileobj(stream,f,1024*1024)
                else:
                    shutil.copyfile(path/s['file'],tmp)
                if digest(tmp)!=s['sha256']:
                    raise ValueError('校验失败 '+name)
                tmp.replace(destination)
            if digest(destination)!=s['sha256']:
                raise ValueError('文件冲突 '+name)
            entries.append(dict(s,asset=f'WLD-SRC-{i:04d}',filename=name,state='verified',verified_at=time.time()))
            print(name,'verified',flush=True)
    finally:
        if archive:
            archive.close()
    if len({s['sha256'] for s in entries})!=len(entries):
        raise ValueError('发现重复原片，需要合并来源')
    write(RAW/'index.json',entries)
    return entries


def preview(item):
    import av
    path=RAW/'preview'/(item['asset']+'.mp4')
    if path.exists():
        return path.stat().st_size
    tmp=path.with_suffix('.tmp')
    with av.open(str(RAW/'video'/item['filename'])) as source:
        stream=source.streams.video[0]
        stream.thread_count=2
        scale=min(1.,720/max(stream.width,stream.height))
        with av.open(str(tmp),mode='w',format='mp4',options={'movflags':'+faststart'}) as out:
            encoder=out.add_stream('libx264',rate=12)
            encoder.width=2*round(stream.width*scale/2)
            encoder.height=2*round(stream.height*scale/2)
            encoder.pix_fmt='yuv420p'
            encoder.thread_count=2
            encoder.options={'preset':'veryfast','crf':'22','g':'24','bf':'0'}
            initial=None
            seen=-1
            for frame in source.decode(stream):
                if frame.time is None:
                    continue
                if initial is None:
                    initial=frame.time
                k=round((frame.time-initial)*12)
                if k<=seen:
                    continue
                seen=k
                image=frame.reformat(encoder.width,encoder.height,format='yuv420p')
                image.pts=k
                image.time_base=Fraction(1,12)
                for packet in encoder.encode(image):
                    out.mux(packet)
            for packet in encoder.encode():
                out.mux(packet)
    if seen<1 or abs(seen/12-item['duration'])>max(1.5,item['duration']*.05):
        raise ValueError('预览时长异常')
    tmp.replace(path)
    return path.stat().st_size


def dimensions(entries):
    import av
    for item in entries:
        with av.open(str(RAW/'video'/item['filename'])) as source:
            stream=source.streams.video[0]
            scale=min(1.,800/max(stream.width,stream.height))
            item['analysis']=[round(stream.width*scale),round(stream.height*scale)]
    write(RAW/'index.json',entries)


def generate_previews(entries):
    dimensions(entries)
    (RAW/'preview').mkdir(exist_ok=True)
    count=Counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(preview,i):i for i in entries}
        for future in as_completed(futures):
            item=futures[future]
            try:
                item['preview_bytes']=future.result()
                item['preview']='ready'
            except Exception as e:
                item['preview']='original'
                item['preview_error']=str(e)[:120]
            count[item['preview']]+=1
            print(item['asset'],item['preview'],item.get('preview_error',''),flush=True)
            write(RAW/'index.json',entries)
    print(count)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--import-from',type=Path)
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    rows=import_files(args.import_from) if args.import_from else read(RAW/'index.json')
    if args.preview:
        generate_previews(rows)
