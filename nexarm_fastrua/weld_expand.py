"""Append-only source import. The reviewed pilot and its split remain unchanged."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
from .lab_data import read, write
from .weld_archive import RAW, WORK, ROOT
from .weld_media import preview,dimensions
from .weld_corpus import digest

CATALOG=ROOT/'configs/welding_expansion.json'


def ingest():
    extra=read(CATALOG)
    items=read(RAW/'index.json')
    index={x['id']:x for x in items}
    for row in extra:
        if row['id'] in index:
            if row['sha256']!=index[row['id']]['sha256']:
                raise ValueError('source id conflict')
            continue
        if row['sha256'] in {s['sha256'] for s in items}:
            continue
        asset=f'WLD-SRC-{len(items)+1:04d}'
        name=asset+'_'+('archive' if row['id'].startswith('i') else 'dvids')+'_'+row['file']
        out=RAW/'video'/name
        source=RAW/'incoming'/row['file']
        if not out.exists():
            if not source.is_file() or digest(source)!=row['sha256']:
                raise ValueError('source checksum mismatch '+row['id'])
            os.replace(source,out)
        if digest(out)!=row['sha256']:
            raise ValueError('archive checksum mismatch')
        items.append(dict(row,asset=asset,filename=name,state='verified'))
    dimensions(items)
    write(WORK/'00_protocol/expansion_manifest.json',extra)
    with ThreadPoolExecutor(3) as pool:
        for r in pool.map(convert,[r for r in items if r['id'] in {e['id'] for e in extra}]):
            print(r['asset'],r['preview'],flush=True)
    write(RAW/'index.json',items)


def convert(row):
    row['preview_bytes']=preview(row)
    row['preview']='ready'
    return row


if __name__=='__main__':
    ingest()
