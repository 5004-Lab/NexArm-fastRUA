"""Mirror licensed sources into the isolated welding project. No user-supplied URLs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import time
from . import ROOT
from .lab_data import read,write
from .weld_corpus import acquire,CATALOG,digest

WORK=ROOT/'research'/'WELD-001'
RAW=WORK/'01_sources'
PROVIDERS={'w':'commons','d':'dvids','e':'verbose','h':'meister'}


def source_name(i,item):
    provider=PROVIDERS[item['id'][0]]
    return f"WLD-SRC-{i:04d}_{provider}_{item['id']}{Path(item['file']).suffix}"


def mirror():
    folder=RAW/'video'
    folder.mkdir(parents=True,exist_ok=True)
    cache=RAW/'incoming'
    cache.mkdir(exist_ok=True)
    entries=[dict(item,asset=f'WLD-SRC-{ix:04d}',filename=source_name(ix,item),state='pending')
             for ix,item in enumerate(read(CATALOG),1)]
    def transfer(row):
        dest=folder/row['filename']
        for delay in (0,4,12):
            time.sleep(delay)
            try:
                if dest.exists():
                    if digest(dest)!=row['sha256']:
                        raise ValueError('Check original source hash')
                else:
                    p=acquire(row,cache)
                    os.replace(p,dest)
                return dict(row,state='verified',verified_at=time.time())
            except Exception as exc:
                reason=type(exc).__name__
        return dict(row,state='failed',reason=reason)
    # Seven videos are members of one ZIP. One worker owns this shared download.
    from queue import Queue
    queue=Queue()
    def group(rows):
        for entry in rows:
            queue.put(transfer(entry))
    with ThreadPoolExecutor(6) as pool:
        pool.submit(group,[r for r in entries if r.get('member')])
        for r in entries:
            if not r.get('member'):
                pool.submit(group,[r])
        write(RAW/'index.json',entries)
        for _ in entries:
            record=queue.get()
            entries[next(k for k,x in enumerate(entries) if x['asset']==record['asset'])]=record
            write(RAW/'index.json',entries)
            print(record['asset'],record['state'],record.get('reason',''),flush=True)


if __name__=='__main__':
    mirror()
