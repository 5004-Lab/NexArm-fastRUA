"""Isolated, offline LoRA training on an immutable local dataset."""
from __future__ import annotations

import json
import math
import random
import sys
import time
from zipfile import ZipFile
from .lab_data import SETS, JOBS, read, write, line
from .lab_service import MODEL, at


def train(folder,job):
    dataset=at(SETS,job['dataset'])
    manifest=read(dataset/'manifest.json')
    dpo=job['method']=='dpo'
    forecast=manifest.get('format')=='arc-forecast-v1'
    if forecast:
        from .weld_corpus import CODES, digest
        corpus=read(dataset/'corpus.json')
        job['scope']='arc-forecast-v1'
        job['corpus_sha256']=digest(dataset/'corpus.json')

    def status(phase,**values):
        job.update(phase=phase,updated=time.time(),**values)
        write(folder/'status.json',job)

    status('加载训练组件',state='running')
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, get_peft_model, PeftModel
    if not torch.cuda.is_available():
        raise RuntimeError('没有可用的 CUDA 设备')
    free,_=torch.cuda.mem_get_info()
    if free<12*1024**3:
        raise RuntimeError('可用显存不足 12 GiB，未卸载任何在线模型。请另选空闲训练时段。')
    torch.manual_seed(42)
    rng=random.Random(42)
    status('加载 4B 基座模型',free_mib=free//2**20,device=torch.cuda.get_device_name())
    if forecast:
        expected=next(i['Sha256'] for i in read(MODEL/'.verified.json')['files'] if i['Path']=='model.safetensors')
        if digest(MODEL/'model.safetensors')!=expected:
            raise ValueError('训练基座文件不匹配')
        job['base_sha256']=expected
    processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    base=AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,
        dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa')
    base.config.use_cache=False
    if job.get('parent'):
        model=PeftModel.from_pretrained(base,str(at(JOBS,job['parent'])/'adapter'),is_trainable=True)
    else:
        cfg=LoraConfig(r=job['rank'],lora_alpha=job['rank']*2,lora_dropout=0.,
                       target_modules=['q_proj','k_proj','v_proj','o_proj'],bias='none')
        model=get_peft_model(base,cfg)
    for name,param in model.named_parameters():
        if '.visual.' in name or '.vision_tower.' in name:
            param.requires_grad_(False)
    if not forecast:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=job['lr'])
    status('读取训练与验证集',trainable=sum(p.numel() for p in params))

    def rows(part):
        from hashlib import sha256
        data=(dataset/(part+'.jsonl')).read_bytes()
        if sha256(data).hexdigest()!=manifest['hashes'][part]:
            raise ValueError('数据版本校验失败')
        return [r for r in map(json.loads,data.splitlines()) if not dpo or r.get('rejected')]

    training,validation=rows('train'),rows('val')
    if forecast:
        groups=lambda batch:{r['meta']['group'] for r in batch}
        if not validation or groups(training)&groups(validation) or any(not r['meta']['original'] for r in validation):
            raise ValueError('留出集未按来源隔离')
        tokens=[processor.tokenizer.encode(c,add_special_tokens=False) for c in CODES]
        if any(len(t)!=1 for t in tokens):
            raise ValueError('类别应对应单个词元')
        code_ids=[t[0] for t in tokens]
        job['validation_groups']=sorted(groups(validation))
        job['train_groups']=sorted(groups(training))
        for row in training+validation:
            for name in row['images']:
                image=(dataset/name).resolve()
                if not image.is_relative_to((dataset/'images').resolve()) or digest(image)!=corpus['image_hashes'][name]:
                    raise ValueError('示范帧校验失败')
    if not training:
        raise ValueError('无有效训练样本')
    total=len(training)*job['epochs']
    status('准备训练',total=total,validation_size=len(validation))

    def encode(messages,tools,generate=False):
        return processor.apply_chat_template(messages,tools=tools,tokenize=True,
                    add_generation_prompt=generate,return_dict=True,return_tensors='pt',enable_thinking=False)

    def prepare(row,rejected=False):
        import copy
        messages=copy.deepcopy(row['messages'])
        for message in messages:
            content=message.get('content')
            if isinstance(content,list):
                for part in content:
                    if part.get('type')=='image':
                        path=(dataset/part['image']).resolve()
                        if not path.is_relative_to((dataset/'images').resolve()) or not path.is_file():
                            raise ValueError('图片不属于当前数据集')
                        part['image']=str(path)
        if rejected:
            messages[-1]['content']=row['rejected']
        tools=row.get('tools')
        prefix=encode(messages[:-1],tools,True)['input_ids'][0]
        batch=encode(messages,tools)
        ids=batch['input_ids'][0]
        n=len(prefix)
        if n>=len(ids) or not torch.equal(prefix,ids[:n]):
            raise ValueError(f"样本 {row['id']} 的对话模板前缀不一致，未对提示词计算损失")
        if len(ids)>8192:
            raise ValueError(f"样本 {row['id']} 超出单卡 8192 token 配置，请缩短轨迹后重建")
        inputs={key:value.to('cuda',dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
                for key,value in batch.items() if torch.is_tensor(value)}
        return inputs,n

    def score(row,rejected=False):
        inputs,n=prepare(row,rejected)
        ids=inputs['input_ids']
        # Only the last assistant response is supervised.
        logits=model(**inputs,use_cache=False,logits_to_keep=ids.shape[1]-n+1).logits[0,:-1]
        return -F.cross_entropy(logits.float(),ids[0,n:],reduction='sum' if dpo else 'mean')

    reference={}
    if dpo:
        model.eval()
        with torch.no_grad():
            for i,row in enumerate(training+validation,1):
                reference[row['id']]=float(score(row)-score(row,True))
                status('计算冻结参考模型偏好',reference_step=i,reference_total=len(training)+len(validation))

    def objective(row):
        if not dpo:
            return -score(row),None
        delta=score(row)-score(row,True)-reference[row['id']]
        margin=.1*delta
        return -F.logsigmoid(margin),float(margin.detach())

    def log(**values):
        with (folder/'metrics.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(line(dict(at=time.time(),**values))+'\n')

    @torch.no_grad()
    def assess(epoch,index):
        model.eval()
        predictions=[]
        for row in validation:
            inputs,n=prepare(row)
            ids=inputs['input_ids']
            logits=model(**inputs,use_cache=False,logits_to_keep=ids.shape[1]-n+1).logits[0,:-1].float()
            loss=float(F.cross_entropy(logits,ids[0,n:]))
            scores=logits[0,code_ids]
            truth=row['messages'][-1]['content']
            if int(ids[0,n])!=code_ids[CODES.index(truth)]:
                raise ValueError('标签未对齐')
            pred=CODES[int(scores.argmax())]
            predictions.append(dict(id=row['id'],group=row['meta']['group'],truth=truth,pred=pred,
                correct=pred==truth,loss=loss,prob=scores.softmax(-1).tolist()))
        size=len(predictions)
        values=dict(epoch=epoch,step=index,val_loss=sum(r['loss'] for r in predictions)/size,
                    accuracy=sum(r['correct'] for r in predictions)/size,
                    persistence=sum(r['truth']=='E' for r in predictions)/size,
                    samples=size,predictions=predictions)
        if not math.isfinite(values['val_loss']):
            raise ValueError('留出损失异常')
        log(**values)
        status('独立来源评估结束',val_loss=values['val_loss'],accuracy=values['accuracy'])

    index=0
    if forecast:
        status('冻结基座 · 评估未见来源')
        assess(0,index)
    for epoch in range(1,job['epochs']+1):
        rng.shuffle(training)
        model.train()
        for row in training:
            optimizer.zero_grad(set_to_none=True)
            loss,margin=objective(row)
            if not torch.isfinite(loss):
                raise ValueError('损失值异常，未保存当前权重')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            index+=1
            values=dict(epoch=epoch,step=index,total=total,loss=float(loss.detach()),lr=job['lr'],
                        grad_norm=float(norm),margin=margin,peak_mib=torch.cuda.max_memory_allocated()//2**20)
            log(**values)
            status('偏好优化' if dpo else '监督微调',**values)
        if forecast:
            status('微调后 · 评估未见来源')
            assess(epoch,index)
        elif validation:
            status('留出集评估')
            model.eval()
            with torch.no_grad():
                losses=[float(objective(row)[0]) for row in validation]
            val=sum(losses)/len(losses)
            if not math.isfinite(val):
                raise ValueError('验证损失异常')
            log(epoch=epoch,step=index,val_loss=val)
            status('验证结束',val_loss=val)
        status('保存适配器')
        model.save_pretrained(folder/'adapter',safe_serialization=True,save_embedding_layers=False)
    with ZipFile(folder/'adapter.zip','w') as archive:
        for path in (folder/'adapter').glob('*'):
            if path.is_file():
                archive.write(path,path.name)
        archive.write(dataset/'manifest.json','manifest.json')
        if forecast:
            archive.write(dataset/'corpus.json','corpus.json')
        archive.write(folder/'metrics.jsonl','metrics.jsonl')
        archive.writestr('run.json',line({**job,'state':'completed','phase':'已完成'}))
    status('已完成',state='completed',finished=time.time())


if __name__=='__main__':
    directory=at(JOBS,sys.argv[1])
    record=read(directory/'status.json')
    try:
        train(directory,record)
    except Exception as exc:
        record.update(state='failed',phase='训练中断',finished=time.time(),error=str(exc)[:700])
        write(directory/'status.json',record)
        raise
