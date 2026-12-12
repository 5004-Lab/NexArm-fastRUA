"""Check the upstream action reader without allocating a GPU or exposing hardware."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

from .lab_data import write
from .weld_research import ACTION,WORK,PIN
from .weld_corpus import digest


def validate(repo,processor_path,folder):
    from transformers import AutoProcessor
    rev=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if rev!=PIN:
        raise ValueError('Fast-RUA 版本与实验约定不符')
    spec=importlib.util.spec_from_file_location('rua_decisions',repo/'sft/data.py')
    src=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(src)
    processor=AutoProcessor.from_pretrained(processor_path,local_files_only=True)
    revision=processor_path/'REVISION'
    ref=revision.read_text().strip() if revision.is_file() else ''
    reference=ref=='37561816e66b5b9153b1b64c10968c18c1e6f4a0'
    report=dict(revision=rev,reader='sft/data.py · Decisions',processor=processor_path.name,
                reference_27b=reference,processor_revision=ref,splits={})
    used=set()
    for part in ('train','val'):
        file=folder/(part+'.jsonl')
        ds=src.Decisions(file,processor,max_length=139264)
        output=[]
        for i in range(len(ds)):
            row=ds[i]
            output.append(dict(id=ds.row(i)['id'],tokens=row['input_ids'].numel(),
                               target_tokens=int((row['labels']!=-100).sum())))
        sources={ds.row(i)['meta']['group'] for i in range(len(ds))}
        if not sources or sources & used or len(set(r['id'] for r in output))!=len(ds):
            raise ValueError('来源未隔离或 ID 重复')
        used.update(sources)
        if reference:
            index=folder/(part+'.index.jsonl')
            with file.open('rb') as stream, index.open('w',encoding='utf8',newline='') as out:
                for r in output:
                    offset=stream.tell()
                    buf=stream.readline()
                    if json.loads(buf)['id']!=r['id'] or r['target_tokens']<=0:
                        raise ValueError('决策行与监督标签不一致')
                    out.write(json.dumps(dict(id=r['id'],offset=offset,bytes=len(buf),
                        total_tokens=r['tokens'],target_tokens=r['target_tokens']))+'\n')
            indexed=src.Decisions(file,processor,max_length=139264,length_index=index)
            if indexed.grouping_lengths!=[r['tokens'] for r in output]:
                raise ValueError('上游长度索引检查失败')
        report['splits'][part]=dict(count=len(ds),sha256=digest(file),examples=output)
    write(folder/'reader-audit.json',report)
    print([(p,s['count']) for p,s in report['splits'].items()])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True,type=Path)
    p.add_argument('--processor',required=True,type=Path)
    p.add_argument('--folder',type=Path,default=ACTION)
    args=p.parse_args()
    validate(args.repo.resolve(),args.processor,args.folder)
