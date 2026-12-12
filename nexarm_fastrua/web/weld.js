// This page only uses the welding simulator. No hardware endpoints or controller commands.
const $=id=>document.getElementById('w-'+id);
const api='/fastrua/api/rl/weld/';
const names={PD:'固定 PD',BC:'行为克隆',Open:'开环前馈',ARS:'强化策略'};
const modes={collect:'采集示范',train:'强化训练',evaluate:'迁移评估'};
const keys=[...document.querySelectorAll('#weld-panel [data-key]')];
const defaults=config();
let graphics,initialized=false,model,tracks,current,series=[],active=null;
let mode='collect',playing=0,revision=0,episodeVersion=0,busy=false,timer;
const fmt=(v,d=2)=>Number.isFinite(v)?v.toFixed(d):'—';
const elem=(tag,text)=>Object.assign(document.createElement(tag),{textContent:text});
const apiCall=(path,body)=>request(api+path,body,25000);
const visible=()=>location.hash==='#weld';
function config(){
  return Object.fromEntries(keys.map(e=>[e.dataset.key,e.type==='number'?Number(e.value):e.value]));
}
function apply(cfg) {
  keys.forEach(e=>{e.value=cfg[e.dataset.key]??.045;});
}
function error(message=''){
  $('error').hidden=!message;
  $('error').textContent=message;
}
function tiles(id,values){
  $(id).replaceChildren(...Object.entries(values).map(([key,value])=>{
    const block=elem('div',key);
    block.append(elem('b',value));
    return block;
  }));
}
function graph(id,values,color,empty,distance=false) {
  const host=$(id);
  if(!values?.length){host.replaceChildren(elem('small',empty));return;}
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 358 124');
  const draw=(tag,attrs,text)=>{
    const n=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
    if(text!==undefined)n.textContent=text;
    svg.append(n);
    return n;
  };
  const lo=distance?0:Math.min(...values)-.005, hi=Math.max(...values,lo+.01)+(distance ? .015 : .005);
  const domain=distance?model.steps:Math.max(1,values.length-1);
  const x=i=>49+292*i/domain, y=v=>100-87*(v-lo)/(hi-lo);
  for(let k=0;k<=3;k++) {
    const v=lo+(hi-lo)*k/3;
    draw('line',{x1:49,y1:y(v),x2:341,y2:y(v),stroke:'#dce5ec'});
    draw('text',{x:44,y:y(v)+4,'text-anchor':'end'},fmt(v,hi-lo<.1?3:2));
  }
  for(let i=0;i<=4;i++){
    const value=(distance?model.config.length:domain)*i/4;
    draw('text',{x:x(i*domain/4),y:117,'text-anchor':'middle'},Number(value.toFixed(1)));
  }
  const limit=id==='errors'?current?.limits?.p95_mm:id==='angles'?current?.limits?.p95_deg:null;
  if(limit && limit<=hi){
    const rule=draw('line',{x1:49,x2:341,y1:y(limit),y2:y(limit),stroke:'#b54242','stroke-dasharray':'5,4'});
    rule.append(draw('title',{},'回合 P95 合格线 '+limit));
  }
  const points=values.map((v,i)=>x(i+(distance?1:0))+','+y(v)).join(' ');
  draw('polyline',{points,stroke:color,fill:'none','stroke-width':1.7});
  draw('circle',{cx:x(values.length-(distance?0:1)),cy:y(values.at(-1)),r:2.6,fill:color});
  if(distance){
    draw('line',{class:'w-crosshair',x1:50,x2:50,y1:10,y2:101,stroke:'#375e77','stroke-dasharray':'3,2'});
    svg.onclick=e=>{
      const point=svg.createSVGPoint();
      point.x=e.clientX;point.y=e.clientY;
      const tick=Math.round((point.matrixTransform(svg.getScreenCTM().inverse()).x-49)*domain/292);
      pause();show(Math.min(values.length-1,Math.max(0,tick-1)));
    };
  }
  host.replaceChildren(svg);
}
function pause(){
  if(playing) cancelAnimationFrame(playing);
  playing=0;
  $('play').textContent='播放';
}
function show(n) {
  const data=tracks?.[$('policy').value];
  const step=data?n+1:n;
  $('frame').value=n;
  graphics.frame(n);
  $('clock').textContent=fmt(step*model.dt,1)+' / '+fmt(model.steps*model.dt,1)+' s';
  const at=model.config.length*step/model.steps;
  const contact=data?.contact && n===data.mm.length-1;
  const verdict=data?(data.passed?' · 回合合格':' · 回合未合格'):'';
  $('state').textContent=(data?names[$('policy').value]:'参考路径')+'　'+fmt(at,1)+' mm'+(contact?' · 发生接触，回合终止':verdict);
  const p=data?.tcp[n]||model.tip[step];
  const coord=p.map(x=>fmt(x,1)).join(' / ');
  $('state').textContent+='　XYZ '+coord;
  for(const marker of document.querySelectorAll('.w-crosshair')){
    for(const key of ['x1','x2']) marker.setAttribute(key,49+292*step/model.steps);
  }
  tiles('readout',{'枪尖误差 mm':fmt(data?.mm[n],3),'枪轴误差 °':fmt(data?.deg[n]),'法向间距 mm':fmt(model.config.gap+(data?.error[n][2]??0))});
}
$('frame').oninput=()=>{pause();show(+$('frame').value);};
$('play').onclick=()=>{
  if(playing){pause();return;}
  if(!model) return;
  if(+$('frame').value>=+$('frame').max)show(0);
  let t=performance.now(),pos=+$('frame').value;
  $('play').textContent='暂停';
  function tick(now) {
    if(!visible()||document.hidden){pause();return;}
    pos+=(now-t)*Number($('rate').value)/1000/model.dt;
    t=now;
    const i=Math.min(+$('frame').max,Math.floor(pos));
    if (+$('frame').value!==i) show(i);
    if (pos>=+$('frame').max) pause();
    else playing=requestAnimationFrame(tick);
  }
  playing=requestAnimationFrame(tick);
};
document.querySelectorAll('#weld-panel [data-view]').forEach(b=>b.onclick=()=>graphics?.view(b.dataset.view));
const preview=document.querySelector('#weld .w-preview');
$('enlarge').onclick=()=>{
  const large=preview.classList.toggle('large');
  $('enlarge').textContent=large?'还原':'放大';
};
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&preview.classList.contains('large')) $('enlarge').click();});

function selectPolicy() {
  pause();
  const data=tracks?.[$('policy').value];
  graphics.setTrace(data);
  $('frame').max=data?data.mm.length-1:model.steps;
  graph('errors',data?.mm,'#ce610c','采集后查看分段误差',true);
  graph('angles',data?.deg,'#7951a5','采集后查看姿态误差',true);
  show(Math.floor(+$('frame').max*(model.config.joint==='ring' ? .14 : .54)));
}
$('policy').onchange=selectPolicy;

async function episode(){
  if(!current || current.state!=='completed')return;
  pause();
  const ticket=++episodeVersion, id=current.id;
  try {
    const data=await apiCall('episode?'+new URLSearchParams({id,index:$('episode').value}));
    if(ticket!==episodeVersion||id!==current?.id)return;
    tracks=data;
    selectPolicy();
  }catch(e){error(e.message);}
}
$('episode').onchange=episode;
function downloads(run) {
  $('download').replaceChildren();
  if (run?.state!=='completed') return;
  const files=[['zip','实验包','zip'],['csv','逐帧数据','csv'],['obj','工件模型','obj'],['scores','回合指标','csv']];
  if(run.action==='train')files.push(['policy','策略','json'],['curve','训练曲线','csv']);
  for(const [kind,label,ext] of files){
    const link=elem('a',label+' ↓');
    link.href=api+'file?'+new URLSearchParams({kind,id:run.id});
    link.download='weld-'+run.id+'-'+kind+'.'+ext;
    $('download').append(link);
  }
}
function result(run) {
  current=run; tracks=null; episodeVersion++;
  $('progress').value=run?.progress||0;
  $('phase').textContent=run?.phase||'未运行';
  if(run?.error)error(run.error);
  const history=run?.curve||[],last=history.at(-1);
  tiles('meta',run?.action==='train'?{'训练回合':last?.train_episodes??0,'最佳迭代':last?.best??'—','评估回合':run.episodes??'—'}:
    {'每组回合':run?.episodes??'—','记录帧数':run?.samples??'—','可用示范帧':run?.usable_steps??'—'});
  graph('rewards',history.map(r=>r.reward),'#007e74','强化训练后显示真实迭代记录');
  downloads(run);
  const table=$('scores');
  table.replaceChildren();
  const entries=Object.entries(run?.state==='completed'?run.summary:{});
  $('policy').replaceChildren(...entries.map(([key])=>new Option(names[key],key)));
  $('episode').replaceChildren(...Array.from({length:run?.episodes||0},(_,i)=>new Option('第 '+(i+1)+' 回合',i)));
  $('policy').disabled=$('episode').disabled=!entries.length;
  if(entries.length){
    $('policy').value=entries.at(-1)[0];
    for(const [key,r] of entries){
      const tr=document.createElement('tr');
      const t=key==='ARS'&&run.action==='evaluate'?'迁移策略':names[key];
      for(const str of [t,r.passed_count+' / '+r.count,fmt(r.rmse,3),fmt(r.p95,3),fmt(r.angle95),r.collisions,fmt(r.smooth,3),fmt(r.reward,4)])
        tr.append(elem('td',str));
      tr.onclick=()=>{$('policy').value=key;selectPolicy();};
      tr.title='回放此策略';
      tr.style.cursor='pointer';
      table.append(tr);
    }
    $('detail').textContent=run.action==='collect'?'只将合格示范用于行为克隆。可切换至强化训练，选择本次示范。':
      '同种子配对测试 · 表中为各回合指标的均值。点击策略行可回放，点击误差曲线定位帧。';
    episode();
  }else {
    $('detail').textContent='采集后对比示范回合，强化训练后对比开环、固定 PD 和学习策略。';
    selectPolicy();
  }
}
function configValid(){
  return keys.every(el=>el.value!==''&&el.checkValidity());
}
async function scene(cfg,run=null) {
  const v=++revision;
  pause();episodeVersion++;
  $('run').disabled=true;
  try{
    if(!graphics) {
      try {
        const {stage}=await import('./weld3d.js');
        if(v!==revision)return;
        graphics=stage($('render'));
      } catch (err) {
        if(v!==revision)return;
        const text=elem('div','三维渲染不可用。请启用 WebGL 2 或刷新页面。仍可训练、回放数据并导出模型。');
        text.className='w-unavailable';
        $('render').replaceChildren(text);
        document.querySelectorAll('#weld-panel [data-view],#w-enlarge').forEach(b=>b.disabled=true);
        graphics={load(){},setTrace(){},frame(){},view(){}};
      }
    }
    const data=await apiCall('scene',cfg);
    if(v!==revision)return;
    model=data;
    if($('joint').options.length===1)
      $('joint').replaceChildren(...Object.entries(model.joints).map(([key,[name]])=>new Option(name,key)));
    apply(cfg);
    $('description').textContent=model.description;
    $('model').textContent=model.joints[cfg.joint][0]+' · '+cfg.length+' mm';
    graphics.load(model);
    result(run);
    controls();
  }catch(e){if(v===revision)error(e.message);}
}

function runName(r) {
  const title=model?.joints?.[r.config.joint]?.[0]||r.config.joint;
  const date=new Date(r.started*1000).toLocaleString('zh-CN',{hour12:false});
  const tag=r.action==='train'?' · λ '+(r.config.smoothness??.045):'';
  return title+' · '+modes[r.action]+tag+' · #'+r.config.seed+' · '+date+(r.state==='failed'?' · 失败':'');
}
function controls(){
  const locked=!!active||busy;
  $('settings').disabled=$('training').disabled=locked;
  $('history').disabled=$('new').disabled=$('reset').disabled=locked;
  $('run').disabled=locked||!model||!configValid()||(mode==='evaluate'&&!$('parent').value);
  $('stop').disabled=!active;
}
function setMode(value,prefer){
  mode=value;
  for(const b of document.querySelectorAll('#weld-panel [data-action]'))b.setAttribute('aria-pressed',b.dataset.action===mode);
  const collect=mode==='collect',train=mode==='train';
  $('count-box').hidden=!collect;
  $('updates-box').hidden=!train;
  $('parent-box').hidden=collect;
  $('load').hidden=collect;
  const sources=series.filter(r=>r.state==='completed'&&r.action===(train?'collect':'train'));
  const options=sources.map(r=>new Option(runName(r),r.id));
  if(train) options.unshift(new Option('从零开始 · 无示范',''));
  if(!options.length) options.push(new Option('请先训练策略',''));
  $('parent').replaceChildren(...options);
  if(sources.some(r=>r.id===prefer))$('parent').value=prefer;
  $('run').textContent=collect?'开始采集':train?'启动强化训练':'评估所选策略';
  sourceChanged();
}
function sourceChanged() {
  const use=$('parent').value;
  $('load').disabled=!use;
  $('hint').textContent=mode==='collect'?'用固定 PD 生成仿真示范，保留失败和接触记录。':mode==='train'?
    (use?'先从所选示范学习，再用 ARS 优化。示范配置须一致，λ 可调。':'从零学习反馈修正量，每轮评估 10 对扰动策略。'):
    '保留策略，改变接头、速度或扰动，使用独立的测试回合。';
  controls();
}
$('parent').onchange=sourceChanged;
for(const b of document.querySelectorAll('#weld-panel [data-action]'))b.onclick=()=>setMode(b.dataset.action,current?.id);
function fresh(cfg) {
  $('history').value='';
  current=null;
  error();
  apply(cfg);
  scene(cfg);
}
$('load').onclick=()=>{
  const old=series.find(r=>r.id===$('parent').value);
  if(old)fresh({...old.config,smoothness:old.config.smoothness??.045});
};
$('new').onclick=()=>{setMode('collect');fresh(defaults);};
$('reset').onclick=()=>fresh(defaults);
keys.forEach(input=>{
  input.onchange=()=>{
    error();
    if(!configValid()){controls();error('请在输入框的有效范围内设置参数');return;}
    fresh(config());
  };
});
function sync(state) {
  active=state.active;
  series=state.runs;
  $('history').replaceChildren(new Option('新实验',''),...series.map(r=>new Option(runName(r),r.id)));
  $('history').value=state.run?.id||'';
  controls();
}
async function load(id) {
  pause();error();
  busy=true;controls();
  try{
    const state=await apiCall('status?id='+encodeURIComponent(id||''));
    let r=state.run;
    if(state.active&&state.active!==r?.id)r=(await apiCall('status?id='+state.active)).run;
    const cfg=r?{...r.config,smoothness:r.config.smoothness??.045}:defaults;
    await scene(cfg,r);
    sync({...state,run:r});
    if(r?.updates)$('updates').value=r.updates;
    if(r?.count)$('count').value=r.count;
    setMode(r?.action||'collect',r?.source);
    if(active) poll();
  }catch(e){error(e.message);}
  finally{busy=false;controls();}
}
$('history').onchange=()=>{if($('history').value)load($('history').value);else fresh(defaults);};
async function poll(){
  clearTimeout(timer);
  if(!active)return;
  try {
    const s=await apiCall('status?id='+active);
    if (s.run && s.run.state!=='running'){
      const prefer=s.run.source;
      sync(s);
      result(s.run);
      setMode(mode,prefer);
      return;
    }
    if(s.run)result(s.run);
  }catch(e){error(e.message);}
  timer=setTimeout(poll,document.hidden?2000:420);
}
$('run').onclick=async()=>{
  if(!configValid() || active || busy)return;
  error();
  const cfg=config();
  busy=true;controls();
  try {
    if(keys.some(k=>cfg[k.dataset.key]!==model.config[k.dataset.key]))await scene(cfg);
    const payload={action:mode,config:cfg,source:mode==='collect'?null:$('parent').value||null};
    if(mode==='collect')payload.count=Number($('count').value);
    if(mode==='train')payload.updates=Number($('updates').value);
    pause();
    active=(await apiCall('start',payload)).id;
    poll();
  }catch(e){error(e.message);}
  finally{busy=false;controls();}
};
$('stop').onclick=async()=>{
  if(!active)return;
  try{ await apiCall('stop',{id:active}); }catch(e){error(e.message);}
};
function route(){
  if(!visible()){pause();return;}
  if(!initialized){initialized=true;load('');}
}
window.addEventListener('hashchange',route);
if(document.readyState==='complete')route();
else window.addEventListener('load',route,{once:true});
