// Task design, corpus curation and training share the gateway's session key.
(() => {
  const local = document.body.hasAttribute('data-local');
  const root = api + '/lab/';
  const rows = [];
  const stages = {building:'构建中',ready:'就绪',starting:'准备中',running:'训练中',
    completed:'已完成',interrupted:'已中断',failed:'失败',stopped:'已停止'};
  let catalog, selected, plan, taskText, data, sending=false, reading=false, pending=false;
  let version='', job='', pane='';
  const node = (tag, text) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent=text;
    return e;
  };
  function button(label, action) {
    const e=node('button',label);
    e.type='button'; e.onclick=action;
    return e;
  }
  function alertBox(message='') {
    $('lab-alert').hidden=!message;
    $('lab-alert').textContent=message;
  }
  function options(id,list,empty) {
    const target=$(id), old=target.value;
    const signature=JSON.stringify([empty,list]);
    if (target.dataset.signature===signature) return;
    target.dataset.signature=signature;
    target.replaceChildren(...(empty?[new Option(empty,'')]:[]), ...list.map(([id,text])=>new Option(text,id)));
    if ([...target.options].some(x=>x.value===old)) target.value=old;
  }
  const format = n => Number.isFinite(n)?Number(n.toPrecision(5)).toString():'—';
  function stats(id,values) {
    $(id).replaceChildren(...Object.entries(values).map(([name,value])=>{
      const tile=node('div');
      tile.append(node('small',name),node('strong',value??'—'));
      return tile;
    }));
  }
  function progress(id,step,total) {
    const bar=$(id);
    bar.max=total||1;
    bar.value=step||0;
  }
  function download(name,kind,id,extension) {
    const a=node('a',name);
    a.href=root+'file?'+new URLSearchParams({kind,id});
    a.download=id+'-'+kind+'.'+extension;
    return a;
  }
  function route() {
    pane=location.hash.slice(1) || (location.search.includes('id=')?'rollouts':'tasks');
    if (!['tasks','rollouts','data','train','benchmark','weld','mix','skill','corpus'].includes(pane)) pane='tasks';
    if (local && pane==='rollouts') pane='tasks';
    document.querySelectorAll('[data-pane]').forEach(el=>el.hidden=el.dataset.pane!==pane);
    document.querySelectorAll('.lab-tabs a').forEach(el=>{
      el.setAttribute('aria-current',el.hash==='#'+pane?'page':'false');
      el.hidden=local && el.hash==='#rollouts';
    });
    alertBox();
    if (pane==='data'||pane==='train') refreshLab();
    if (pane==='benchmark') renderBenchmark();
  }
  function display(text, value) {
    taskText=text; plan=value;
    $('plan-source').textContent=value?.source || (value?'任务库标注':'等待解析');
    $('steps').replaceChildren(...(value?describePlan(value):['编辑后请重新解析']).map(s=>node('li',s)));
    $('annotate').disabled=!value || value.kind==='park' || value.reset_before || value.reset_after;
    $('handoff').disabled=!value;
  }
  function showCard(card) {
    selected=card;
    $('card-title').textContent=card.title;
    $('collect').textContent=card.collect;
    $('metric').textContent=card.metric;
    const use = (text,index)=>{
      $('instruction').value=text;
      display(text,card.plan);
      [...$('variants').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===index));
    };
    $('variants').replaceChildren(...card.examples.map((text,i)=>button('说法 '+(i+1),()=>use(text,i))));
    use(card.examples[0],0);
    document.querySelectorAll('#cards button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.id===card.id));
  }
  function filter() {
    const items=catalog.tasks.filter(t=>!$('family').value||t.family===$('family').value);
    $('cards').replaceChildren(...items.map(t=>{
      const b=button(t.title,()=>showCard(t));
      b.append(node('small',t.family));
      b.dataset.id=t.id;
      return b;
    }));
    showCard(items[0]);
  }
  const parse = task => request('/fastrua/api/real/plan',{task},210000).then(r=>r.plan);
  $('family').onchange=filter;
  $('instruction').oninput=()=>display('',null);
  $('parse').onclick=async()=>{
    const text=$('instruction').value;
    $('parse').disabled=true;
    display('',null); alertBox();
    $('plan-source').textContent='解析中…';
    try {
      const result=await parse(text);
      if (text===$('instruction').value) display(text,result);
    } catch(e) {display('',null); alertBox(e.message);}
    finally { $('parse').disabled=false; }
  };
  $('handoff').hidden=local;
  $('handoff').onclick=()=>location.assign('/fastrua/real/?'+new URLSearchParams({task:taskText}));
  function labelPlan(p) {
    if (p.kind==='park'||p.reset_before||p.reset_after) throw Error('请单独标注观察或搬运指令，去掉复位部分');
    return JSON.stringify({kind:p.kind,steps:p.steps},null,2);
  }
  $('annotate').onclick=()=>{
    $('source').value='reviewed';
    sourceChanged();
    $('review-run').value='';
    $('review-task').value=taskText;
    $('chosen').value=labelPlan(plan);
    $('rejected').value=selected.examples.includes(taskText)&&selected.negative?labelPlan(selected.negative):'';
    location.hash='data';
  };
  async function setup() {
    catalog=await request('/fastrua/api/catalog');
    options('family',[...new Set(catalog.tasks.map(t=>t.family))].map(f=>[f,f]),'全部类型');
    filter();
    for (const t of catalog.tasks) {
      const label=node('label'), c=node('input');
      c.type='checkbox'; c.value=t.id; c.checked=true;
      label.append(c,t.title); $('checks').append(label);
    }
    for (const [id,title,text] of catalog.suites) {
      const b=button('',()=>{$('suite').value=id;location.hash='rollouts';});
      b.append(node('strong',title),node('small',text));
      b.disabled=local; $('suites').append(b);
      $('data-suite').add(new Option(title,id));
    }
    if (local) {
      const trainer=document.body.hasAttribute('data-trainer');
      $('gpu').textContent=trainer?'训练服务器 · Fast-RUA 4B':'本地工作台 · 指令数据与焊缝仿真';
      $('training').textContent=trainer?'独立训练服务 · 仅仿真':'连接 5090 后可查看设备与训练状态';
      $('source').querySelector('[value="simulation"]').disabled=true;
    } else {
      const {runs}=await request('/fastrua/api/real/runs');
      for (const r of runs) $('review-run').add(new Option(r.state+' · '+r.task,r.id));
    }
  }

  function sourceChanged() {
    for (const id of ['templates','reviewed','simulation']) $(id).hidden=id!==$('source').value;
  }
  $('source').onchange=sourceChanged;
  $('all-cards').onclick=()=>{
    const inputs=[...$('checks').querySelectorAll('input')], check=inputs.some(c=>!c.checked);
    inputs.forEach(c=>c.checked=check);
  };
  $('review-run').onchange=async()=>{
    const id=$('review-run').value;
    for (const f of ['chosen','rejected','review-task']) $(f).value='';
    if (!id) return;
    try {
      const run=await request('/fastrua/api/real/status?id='+encodeURIComponent(id));
      if ($('review-run').value!==id) return;
      $('review-task').value=run.task;
      const p=run.events?.find(e=>e.phase==='task_plan')?.plan;
      if (p) $('chosen').value=labelPlan(p);
    } catch(e){alertBox(e.message);}
  };
  $('review-task').oninput=()=>{ $('chosen').value=''; $('rejected').value=''; $('review-run').value=''; };
  $('review-parse').onclick=async()=>{
    const task=$('review-task').value;
    try {
      alertBox();
      const p=await parse(task);
      if (task===$('review-task').value) $('chosen').value=labelPlan(p);
    } catch(e){alertBox(e.message);}
  };
  function reviewList(){
    $('review-list').replaceChildren(node('strong','本批 '+rows.length+' 条（刷新前请构建）'),...rows.map((r,i)=>{
      const b=button('移除　'+r.task,()=>{rows.splice(i,1);reviewList();});
      return b;
    }));
  }
  $('review-file').onchange=async e=>{
    const files=[...e.target.files];
    e.target.value='';
    try {
      alertBox();
      if (files.reduce((n,f)=>n+f.size,0)>8000000) throw Error('请分批导入，每次最多 8 MB');
      const batch=[];
      for(const file of files) {
        for(const line of (await file.text()).split(/\r?\n/).filter(t=>t.trim())) {
          const r=JSON.parse(line), m=r.messages;
          if (!Array.isArray(m)||m.length!==3||m[1].role!=='user'||typeof m[1].content!=='string'||
              m[2].role!=='assistant'||typeof m[2].content!=='string'||m[2].tool_calls)
            throw Error('仅可导入本工作台导出的指令计划 JSONL');
          batch.push({task:m[1].content,chosen:JSON.parse(m[2].content),
            rejected:r.rejected?JSON.parse(r.rejected):null,run_id:'import'});
        }
      }
      if (new Blob([JSON.stringify([...rows,...batch])]).size>1999000) throw Error('标注批次过大，请分批构建');
      rows.push(...batch);
      reviewList();
    } catch(e){alertBox(e instanceof SyntaxError?'指令 JSONL 格式有误':e.message);}
  };
  $('add-row').onclick=()=>{
    try {
      const task=$('review-task').value.trim(), rejected=$('rejected').value.trim();
      if (!task) throw Error('请填写原始指令');
      rows.push({task,chosen:JSON.parse($('chosen').value),rejected:rejected?JSON.parse(rejected):null,run_id:$('review-run').value});
      reviewList(); alertBox();
      $('review-run').value='';
      $('review-run').onchange();
    } catch(e){alertBox(e instanceof SyntaxError?'计划 JSON 格式有误':e.message);}
  };
  $('versions').onchange=()=>{version=$('versions').value;refreshLab();};
  $('jobs').onchange=()=>{job=$('jobs').value;refreshLab();};
  function renderData() {
    const ds=data.dataset, st=ds?.stats||{};
    options('versions',data.datasets.map(d=>[d.id,d.name+' · '+d.id.slice(-6)+' · '+stages[d.state]]));
    if (ds) $('versions').value=ds.id;
    $('build').disabled=sending||data.building;
    $('set-phase').textContent=ds?[stages[ds.state],ds.phase,ds.total?ds.current+' / '+ds.total:'',ds.error].filter(Boolean).join(' · '):'选择任务与来源，开始构建第一个版本';
    progress('set-progress',ds?.current,ds?.total);
    stats('set-stats',{'输入样本 / 轨迹':st.input??st.episodes,'训练样本':st.train,'验证样本':st.val,
      '训练偏好对':st.train_pairs,'分组 / 留出':(st.groups??'—')+' / '+(st.val_groups??'—'),'重复':st.duplicates||0,
      '未通过 / 无效':(st.incomplete||0)+(st.not_successful||0)+(st.invalid||0),'图像':st.images||0});
    $('set-actions').replaceChildren();
    if (ds?.state==='ready') {
      $('set-actions').append(download('完整数据 ZIP','dataset',ds.id,'zip'),download('训练 JSONL','train',ds.id,'jsonl'),
        download('验证 JSONL','val',ds.id,'jsonl'),button('去微调',()=>{$('train-set').value=ds.id;strategy();location.hash='train';}));
    }
    const examples=(ds?.preview||[]).map(e=>{
      const item=node('details'), title=node('summary',(e.split==='val'?'验证':'训练')+' · '+e.prompt.slice(0,100));
      item.append(title,node('pre',e.prompt+'\n\n'+e.answer+'\n\n'+JSON.stringify(e.source)));
      return item;
    });
    if (examples.length) examples[0].open=true;
    $('examples').replaceChildren(...(examples.length?examples:[node('small','生成后显示样本、输出和来源。')]));
  }

  function chart(id,metrics,series) {
    const target=$(id);
    const sets=series.map(([key,label,color])=>({label,color,points:metrics.filter(m=>Number.isFinite(m[key])).map(m=>[m.step,m[key]])}));
    const all=sets.flatMap(s=>s.points);
    if (!all.length) {
      target.replaceChildren(node('small','等待真实训练指标。首个优化步结束后开始绘制。'));
      return;
    }
    const max=Math.max(1,...all.map(p=>p[0])), low=Math.min(...all.map(p=>p[1])), high=Math.max(...all.map(p=>p[1]));
    const pad=Math.max((high-low)*0.08,0.00001);
    const x=v=>78+v/max*655, y=v=>235-197*(v-low+pad)/(high-low+2*pad);
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox','0 0 760 280');
    const draw=(tag,attrs,text)=>{
      const e=document.createElementNS(svg.namespaceURI,tag);
      Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));
      if (text!==undefined) e.textContent=text;
      svg.append(e);
    };
    for(let i=0;i<=4;i++){
      const v=low-pad+i*(high-low+2*pad)/4;
      draw('line',{x1:78,x2:733,y1:y(v),y2:y(v),stroke:'#d7e2e9'});
      draw('text',{x:70,y:y(v)+4,'text-anchor':'end'},Number(v.toPrecision(4)));
    }
    const tick=Math.ceil(max/6);
    for(let i=0;i<=max;i+=tick) draw('text',{x:x(i),y:253,'text-anchor':'middle'},i);
    draw('text',{x:380,y:273},'优化步');
    sets.forEach(({label,color,points},i)=>{
      draw('text',{x:78+i*180,y:21,fill:color},'●  '+label);
      draw('polyline',{fill:'none',stroke:color,'stroke-width':1.8,points:points.map(([a,b])=>x(a)+','+y(b)).join(' ')});
      for (const [a,b] of points.length<60?points:points.slice(-1)) draw('circle',{cx:x(a),cy:y(b),r:3,fill:color});
    });
    target.replaceChildren(svg);
  }
  function strategy() {
    if(!data) return;
    const id=$('train-set').value, ds=data.datasets.find(d=>d.id===id);
    const dpo=$('method').value==='dpo';
    $('parent-label').hidden=!dpo;
    options('parent',data.jobs.filter(j=>j.state==='completed'&&j.method==='sft'&&j.dataset===id).map(j=>[j.id,'SFT · '+j.id.slice(-6)+' · r'+j.rank]),'4B 原始权重');
    $('rank').disabled=dpo && !!$('parent').value;
    $('strategy').textContent=dpo?'同一指令对比优选与拒选计划，训练偏好对 '+(ds?.stats.train_pairs||0)+' 组。':
      ds?.source==='simulation'?'根据图像与历史对话学习下一次工具调用。':'从自然语言学习结构化任务计划。';
    $('requirements').textContent=data.missing.length?'当前不可启动 · '+data.missing.join('、'):
      data.active?'已有训练正在运行':!ds?'请先构建数据集':dpo&&!ds.stats.train_pairs?'需要带拒选样本的数据集':'启动时检查显存及仿真占用，不会自动停止推理。';
    $('train-start').disabled=sending||data.active||!!data.missing.length||!ds||(dpo&&!ds.stats.train_pairs);
  }
  $('method').onchange=()=>{$('rate').value=$('method').value==='dpo'?'0.000005':'0.0001';strategy();};
  $('train-set').onchange=$('parent').onchange=strategy;
  function renderTrain() {
    const r=data.run;
    options('train-set',data.datasets.filter(d=>d.state==='ready').map(d=>[d.id,d.name+' · '+d.id.slice(-6)+' · '+d.stats.train+' 条']));
    options('jobs',data.jobs.map(j=>[j.id,j.name+' · '+j.method.toUpperCase()+' · '+j.id.slice(-6)+' · '+stages[j.state]]));
    if(r) $('jobs').value=r.id;
    strategy();
    $('train-stop').disabled=sending||!data.active||!['running','starting'].includes(r?.state);
    $('train-phase').textContent=r?[stages[r.state],r.phase,r.error].filter(Boolean).join(' · '):'没有训练记录';
    progress('train-progress',r?.step,r?.total);
    stats('run-stats',{'优化步':r?r.step+' / '+(r.total||'—'):'—','轮次':r?(r.epoch||0)+' / '+r.epochs:'—','学习率':format(r?.lr),'显存峰值 MiB':r?.peak_mib,
      '训练损失':format(r?.loss),'验证损失':format(r?.val_loss),'梯度范数':format(r?.grad_norm),'偏好差':format(r?.margin)});
    $('run-actions').replaceChildren();
    if (r) $('run-actions').append(node('small',r.model+' · r'+r.rank+' · 数据版本 '+r.dataset.slice(-6)));
    if (data.metrics.length) $('run-actions').append(download('指标 JSONL','metrics',r.id,'jsonl'));
    if(r?.state==='completed') $('run-actions').append(download('适配器 ZIP','weights',r.id,'zip'));
    chart('loss',data.metrics,[['loss','训练损失','#0072bd'],['val_loss','验证损失','#d95319']]);
    $('margin').hidden=r?.method!=='dpo';
    if (!$('margin').hidden) chart('margin',data.metrics,[['margin','相对参考策略的偏好差','#007e62']]);
  }
  async function refreshLab(){
    if(reading){pending=true;return;}
    reading=true;
    try{
      const state=await request(root+'status?'+new URLSearchParams({dataset:version,run_id:job}));
      if (!pending && ((version&&!state.dataset)||(job&&!state.run))){
        $('set-actions').replaceChildren();
        $('run-actions').replaceChildren();
        $('train-stop').disabled=true;
        if (version&&!state.dataset) $('set-phase').textContent='正在读取所选数据版本…';
        if (job&&!state.run) $('train-phase').textContent='正在读取所选训练记录…';
        data=null;
        setTimeout(refreshLab,1200);
      }else if (!pending && JSON.stringify(state)!==JSON.stringify(data)){
        data=state;
        renderData();
        renderTrain();
      }else if(!pending){
        $('build').disabled=sending||data.building;
        strategy();
      }
    }catch(e){alertBox('数据与训练服务暂不可用 · '+e.message);}
    finally{
      reading=false;
      if(pending){pending=false;refreshLab();}
    }
  }
  async function submit(action,payload) {
    if(sending)return;
    sending=true;
    alertBox();
    $('build').disabled=$('train-start').disabled=$('train-stop').disabled=true;
    try {
      const result=await request(root+action,payload,30000);
      if(action==='build'){
        version=result.id;
        $('set-actions').replaceChildren();
        $('set-phase').textContent='正在构建当前版本…';
      }else job=result.id;
    }catch(e){alertBox(e.message);}
    finally{sending=false;refreshLab();}
  }
  $('build').onclick=()=>{
    const source=$('source').value;
    const payload={source,name:$('set-name').value,validation:Number($('split').value)};
    if (source==='reviewed') payload.rows=rows;
    else if (source==='templates') payload.tasks=[...$('checks').querySelectorAll('input:checked')].map(c=>c.value);
    else payload.suite=$('data-suite').value;
    submit('build',payload);
  };
  $('train-start').onclick=()=>submit('train',{dataset:$('train-set').value,method:$('method').value,
    lr:Number($('rate').value),epochs:Number($('epochs').value),rank:Number($('rank').value),
    parent:$('method').value==='dpo'?$('parent').value:null});
  $('train-stop').onclick=()=>submit('stop',{id:data.run.id});
  window.addEventListener('hashchange',route);
  route();
  setup().catch(e=>alertBox(e.message));
  setInterval(()=>{if(!document.hidden && ['data','train'].includes(pane) && (data?.active||data?.building))refreshLab();},1800);
  setInterval(()=>{if(!document.hidden && ['data','train'].includes(pane) && !data?.active && !data?.building)refreshLab();},15000);
})();
