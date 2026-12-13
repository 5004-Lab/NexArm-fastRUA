// Simulation UI. All media stays in the browser, only reviewed projected coordinates leave it.
const $=id=>document.getElementById(id), M=id=>$('m-'+id), H=id=>$('h-'+id);
const root='/fastrua/api/rl/weld/';
const query=params=>new URLSearchParams(params).toString();
const call=(path,payload)=>request(root+path,payload,30000);
const node=(tag,text)=>Object.assign(document.createElement(tag),{textContent:text});
const option=(v,t)=>new Option(t,String(v));
const fill=(el,options)=>el.replaceChildren(...options);
const fmt=(v,n=3)=>Number.isFinite(v)?v.toFixed(n):'—';
const titles={diagonal:'板面对角焊',butt:'平板对接',fillet:'T 形角焊',incline:'斜向角焊',lap:'搭接角焊',vertical:'内角立焊',ring:'管板环焊'};
const names={pd:'固定 PD',single:'单缝 ARS',mixed:'混合 ARS',damped:'混合 + 阻尼'};
const keys=Object.keys(names), colors=['#53657b','#8b52bb','#d9650d','#008074'];
const jointOptions=()=>Object.entries(titles).map(([k,t])=>option(k,t));
const seq=n=>Array.from({length:n},(_,i)=>i);
function message(el,str=''){el.hidden=!str;el.textContent=str;}
function safely(area,fn){
  return async(...args)=>{
    message(area('error'));
    try {await fn(...args);}
    catch(e){message(area('error'),e.message||String(e));}
  };
}
function legend(el,labels,palette=colors){
  el.replaceChildren(...labels.map((l,i)=>{
    const span=node('span',l);span.style.setProperty('--color',palette[i]);return span;
  }));
}
function save(name,data,type){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([data],{type}));a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
function plot(el,series,xmin,xmax,unit,xlabel,palette=colors,click=null) {
  const ns='http://www.w3.org/2000/svg';
  const svg=document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox','0 0 380 130');
  function draw(tag,atts,str){
    const v=document.createElementNS(ns,tag);
    for(const [k,x] of Object.entries(atts))v.setAttribute(k,x);
    if(str!==undefined)v.textContent=str;
    svg.append(v);return v;
  }
  const points=series.flat().filter(Number.isFinite);
  if(!points.length){el.replaceChildren(node('small','等待实验数据'));return;}
  let lo=Math.min(...points),hi=Math.max(...points);
  const margin=Math.max((hi-lo)*.08,.001);
  lo-=margin;hi+=margin;
  if(Math.min(...points)>=0&&lo<(hi-lo)*.5)lo=0;
  const x=f=>49+316*f,y=v=>101-80*(v-lo)/(hi-lo);
  draw('text',{x:6,y:13},unit);draw('text',{x:364,y:13,'text-anchor':'end'},xlabel);
  for(let k=0;k<=3;k++){
    const q=lo+(hi-lo)*k/3;
    draw('line',{x1:49,x2:365,y1:y(q),y2:y(q),stroke:'#dce3ec'});
    draw('text',{x:44,y:y(q)+4,'text-anchor':'end'},fmt(q,hi-lo<.1?3:2));
  }
  for(let k=0;k<=4;k++){
    draw('text',{x:x(k/4),y:120,'text-anchor':'middle'},+(xmin+(xmax-xmin)*k/4).toFixed(2));
    draw('line',{x1:x(k/4),x2:x(k/4),y1:21,y2:101,stroke:'#e4e9ef'});
  }
  for(const [j,row] of series.entries()){
    const coords=[];
    row.forEach((v,i)=>{if(Number.isFinite(v))coords.push([x(i/Math.max(row.length-1,1)),y(v)]);});
    if(!coords.length)continue;
    draw('polyline',{points:coords.map(pt=>pt.join(',')).join(' '),stroke:palette[j],fill:'none','stroke-width':j===series.length-1?2.2:1.45});
    const [cx,cy]=coords.at(-1);
    draw('circle',{cx,cy,r:2.3,fill:palette[j]});
  }
  if(click){
    svg.style.cursor='crosshair';
    svg.onclick=e=>{
      const q=svg.createSVGPoint();q.x=e.clientX;q.y=e.clientY;
      click(Math.min(1,Math.max(0,(q.matrixTransform(svg.getScreenCTM().inverse()).x-49)/316)));
    };
  }
  el.replaceChildren(svg);
}

function player(area,button,slider,clock) {
  let graphic,animation,active,others,period;
  const bar=area(slider),play=area(button),space=area('3d'),box=space.closest('article');
  const pause=()=>{cancelAnimationFrame(animation);animation=0;play.textContent='播放';};
  const frame=n=>{
    if(!active)return;
    const k=Math.max(0,Math.min(active.tcp.length-1,n));bar.value=k;
    graphic?.frame(k);
    if(area===H)syncPhase((k+1)/72);
    if(area===C)syncSource(k/Math.max(1,+bar.max));
    area(clock).textContent=fmt((k+1)*period,1)+' s · '+fmt(active.mm[k],2)+' mm';
  };
  function track(t,extra,step){
    pause();active=t;others=extra;bar.max=t.tcp.length-1;
    graphic?.setTrace(t,others);frame(step);
  }
  async function load(scene){
    pause();active=null;period=scene.dt;
    if(!graphic){
      try{graphic=(await import('./weld3d.js')).stage(space);}
      catch{space.textContent='请启用 WebGL 2 查看模型，仍可查看轨迹和指标。';}
    }
    graphic?.load(scene);
  }
  box.querySelector('[data-fit]').onclick=()=>graphic?.view('iso');
  box.querySelector('[data-zoom]').onclick=e=>{
    const big=box.classList.toggle('full');e.target.textContent=big?'还原':'放大';
  };
  bar.oninput=()=>{pause();frame(+bar.value);};
  play.onclick=()=>{
    if(animation||!active){pause();return;}
    const start=performance.now(),at=+bar.value>=+bar.max?0:+bar.value;
    const tick=now=>{
      const k=at+Math.floor((now-start)/500/period);frame(k);
      if(k>=+bar.max)pause();else animation=requestAnimationFrame(tick);
    };
    animation=requestAnimationFrame(tick);play.textContent='暂停';
  };
  return {load,track,pause,frame};
}
window.addEventListener('keydown',e=>{if(e.key==='Escape')document.querySelector('.wl-stage.full [data-zoom]')?.click();});
const mp=player(M,'play','frame','time'),hp=player(H,'run','step','pos');
const byMethod=(method,i)=>option(method,names[method]);
legend(M('leg'),Object.values(names));
fill(M('method'),keys.map(byMethod));M('method').value='damped';
const defaults=Object.keys(titles).slice(0,5);
let experiment,activeMix,tm,requestID=0,replay,loadingMix=false;
function split(){
  const selected=[];
  M('joints').querySelectorAll('input').forEach(c=>{
    if(c.checked)selected.push(c.value);
    c.nextElementSibling.textContent=c.checked?'训练':'留出';
  });
  M('held').textContent='未见接头 · '+Object.keys(titles).filter(k=>!selected.includes(k)).map(k=>titles[k]).join('、');
  return selected;
}
function settings(cfg){
  M('joints').replaceChildren(...Object.entries(titles).map(([k,t])=>{
    const l=node('label',''),c=document.createElement('input');
    c.type='checkbox';c.value=k;c.checked=cfg.train.includes(k);c.onchange=split;
    l.append(c,document.createTextNode(t),node('small',''));return l;
  }));
  split();
  M('first').value=cfg.seed;M('repeat').value=cfg.seeds.length;M('epochs').value=cfg.epochs;
}
M('default').onclick=()=>settings({train:defaults,seed:2601,seeds:seq(5),epochs:8});
M('default').click();
function progressCurve(){
  const curve=experiment?.curve||[],k=M('metric').value;
  const max=curve.at(-1)?Math.max(...curve.map(v=>v.epoch)):0;
  const data=keys.map(key=>seq(max+1).map(i=>{
    const rows=curve.filter(v=>v.epoch===i);
    return rows.reduce((s,v)=>s+v.methods[key][k],0)/rows.length*(k==='passed'?100:1);
  }));
  plot(M('learning'),data,0,max,{'reward':'验证奖励','passed':'合格率 %','entry':'mm','entry_jitter':'起步抖动'}[k],'混合轮次');
}
M('metric').onchange=progressCurve;
function scoreTable(){
  const kind=M('joint').value,level=+M('level').value;
  if(!experiment?.summary)return;
  const rows=experiment.summary.filter(v=>v.noise===level);
  M('scope').textContent=titles[kind]+' · '+(experiment.config.held.includes(kind)?'未见接头':'训练接头')+' · '+level+' 倍扰动';
  M('scores').replaceChildren(...rows.filter(r=>r.joint===kind).map((r,i)=>{
    const tr=document.createElement('tr');
    if(M('method').value===r.method)tr.className='focused';
    tr.onclick=()=>{M('method').value=r.method;selectTrace();scoreTable();};
    const metrics=[r.entry,r.entry_jitter,r.rmse,r.jitter,r.angle95].map(v=>fmt(v));
    [names[r.method],r.qualified+' / '+r.count,...metrics,r.contacts].forEach((v,j)=>{
      const td=node('td',v);if(!j)td.style.color=colors[i];tr.append(td);
    });return tr;
  }));
  const metric=M('compare').value;
  const value=r=>metric==='passed'?100*r.qualified/r.count:r[metric];
  const max=metric==='passed'?100:Math.max(.001,...rows.map(value));
  M('matrix').replaceChildren(...Object.keys(titles).map(j=>{
    const b=node('button',titles[j]);b.classList.toggle('hold',experiment.config.held.includes(j));
    b.classList.toggle('active',kind===j);
    b.onclick=()=>{M('joint').value=j;getReplay();};
    rows.filter(r=>r.joint===j).forEach((r,i)=>{
      const v=value(r),s=node('span',fmt(v,metric==='passed'?1:3)),bar=node('i','');
      s.title=names[r.method];s.style.setProperty('--color',colors[i]);s.style.setProperty('--width',v/max*70+'%');
      s.prepend(bar);b.append(s);
    });return b;
  }));
}
M('compare').onchange=scoreTable;
function showPlots(){
  const n=+M('window').value;
  for(const [el,field,unit] of [['errors','mm','位置误差 mm'],['jitter','jitter','动作二阶差分']]){
    const traces=replay?keys.map(k=>seq(n).map(i=>field==='jitter'&&!i?null:replay.tracks[k][field][i])):[];
    plot(M(el),traces,2,2*n,unit,'弧长 mm',colors,f=>{mp.pause();mp.frame(Math.round(f*(n-1)));});
  }
}
function selectTrace(){
  if(!replay)return;
  const m=M('method').value;
  const paths=keys.map((k,i)=>({...replay.tracks[k],color:colors[i]}));
  const main=paths.splice(keys.indexOf(m),1)[0];
  mp.track(main,paths,Math.min(+M('frame').value,main.tcp.length-1));
  M('cap').textContent=names[m]+' · '+(main.score.contact?'接触中止':main.score.passed?'合格':'未合格')+' · 起步 RMSE '+fmt(main.score.entry)+' mm · 起步抖动 '+fmt(main.score.entry_jitter);
}
M('method').onchange=()=>{selectTrace();scoreTable();};
M('window').onchange=showPlots;
const getReplay=safely(M,async()=>{
  if(experiment?.state!=='completed')return;
  const id=++requestID;
  mp.pause();replay=null;M('traces').disabled=true;M('cap').textContent='正在重建配对轨迹…';scoreTable();
  const queryData={id:experiment.id,joint:M('joint').value,noise:M('level').value,seed:M('seed').value,episode:M('episode').value};
  const data=await call('mix/replay?'+query(queryData));
  if(id!==requestID)return;
  await mp.load(data.scene);
  if(id!==requestID)return;
  replay=data;selectTrace();showPlots();M('traces').disabled=false;
});
for(const k of ['joint','level','seed','episode'])M(k).onchange=getReplay;
M('traces').onclick=()=>{
  if(!replay)return;
  const rows=['method,step,s_mm,x_mm,y_mm,z_mm,axis_x,axis_y,axis_z,error_mm,deg,jitter,u1,u2,u3,u4,u5'];
  for(const [m,v] of Object.entries(replay.tracks))v.tcp.forEach((p,i)=>rows.push([m,i+1,(i+1)*2,...p,...v.axis[i],v.mm[i],v.deg[i],i?v.jitter[i]:'',...v.action[i]].join(',')));
  save(['weld',experiment.id,M('joint').value,M('level').value,M('seed').value,M('episode').value].join('-')+'.csv',rows.join('\n'),'text/csv');
};
function lockMix(){
  const b=!!activeMix||loadingMix;
  for(const k of ['form','start','default','history'])M(k).disabled=b;
  M('stop').disabled=!activeMix;
}
async function mixStatus(id='',poll=false){
  clearTimeout(tm);
  const state=await call('mix/status?'+query({id}));
  if(state.active&&state.run?.id!==state.active)return mixStatus(state.active);
  activeMix=state.active;lockMix();
  const r=state.run;
  fill(M('history'),state.runs.map(v=>option(v.id,v.config.train.length+' 类 · '+v.config.seeds.length+' 种子 · '+new Date(v.started*1000).toLocaleString()+' · '+({completed:'完成',running:'训练中',stopped:'已停止'}[v.state]||'中断'))));
  if(r){
    M('history').value=r.id;
    if(!poll||r.id!==experiment?.id)settings(r.config);
  }
  experiment=r;
  M('progress').value=r?.progress||0;M('phase').textContent=r?.phase||'等待训练';
  M('tally').textContent='探索 '+(r?.explored||0)+' 回合 · 测试 '+(r?.tested||0)+' 条';
  if(r?.error)message(M('error'),r.error);
  progressCurve();
  const ready=r?.state==='completed';
  M('zip').hidden=!ready;
  for(const k of ['joint','level','method','seed','episode','traces','play','frame'])M(k).disabled=!ready;
  if(ready){
    M('zip').href=root+'mix/file?'+query({id:r.id,kind:'zip'});
    const c=r.config;
    fill(M('joint'),[...c.held,...c.train].map(j=>option(j,titles[j]+(c.held.includes(j)?' · 未见':''))));
    fill(M('level'),c.noise.map(n=>option(n,n+'× 扰动')));M('level').value=c.noise.at(-1);
    fill(M('seed'),c.seeds.map(s=>option(s,'种子 '+s)));
    fill(M('episode'),seq(c.episodes).map(i=>option(i,'回合 '+(i+1))));
    M('frame').value=53;
    await getReplay();
  }else{
    requestID++;mp.pause();replay=null;showPlots();
    M('scope').textContent='训练完毕后统一评估';M('scores').replaceChildren();M('matrix').replaceChildren();
    M('cap').textContent=activeMix?'本轮训练接头 · '+(r?.recent||[]).map(k=>titles[k]).join(' → '):'完成训练后可回放';
    if(!poll){
      const s=await call('scene',{joint:r?.config.train[0]||'diagonal'});
      await mp.load(s);mp.track({tcp:s.tip.slice(1),axis:s.axis.slice(1),mm:seq(s.steps).fill(0)},[],30);
      M('time').textContent='参考路径';
    }
  }
  if(activeMix&&location.hash==='#mix')tm=setTimeout(safely(M,()=>mixStatus(activeMix,true)),750);
}
M('history').onchange=safely(M,()=>mixStatus(M('history').value));
M('start').onclick=safely(M,async()=>{
  loadingMix=true;lockMix();
  try{
    const x=await call('mix/start',{train:split(),seed:+M('first').value,repeat:+M('repeat').value,epochs:+M('epochs').value});
    await mixStatus(x.id);
  }finally{loadingMix=false;lockMix();}
});
M('stop').onclick=safely(M,()=>call('mix/stop',{id:activeMix}));
const video=H('video'),overlay=H('overlay'),pen=overlay.getContext('2d');
function syncPhase(f,fromVideo=false){
  if(!version)return;
  const p=Math.max(0,Math.min(1,f));
  const idx=version.phases.findIndex(r=>r.phase_pct[1]>=100*p);
  const phase=version.phases[idx];
  if(!phase)return;
  [...H('notes').children].forEach((el,i)=>el.classList.toggle('present',idx===i));
  H('synced').textContent=phase.stage+' · 相位 '+fmt(p*100,0)+'% · 段均速 '+fmt(phase.relative_speed,2)+'×　';
  if(fromVideo&&H('sync').checked){
    hp.pause();hp.frame(Math.ceil(p*72)-1);
  }
}
let clip,version,samples=[],versions=[],demo,media,tracking=false,sourceKey,skillTicket=0,videoReady=false;

const hues=['#849eb6','#e47a13','#00766e'];
legend(H('leg'),['增强示例','视频观测','技能拟合'],hues);
fill(H('source'),jointOptions());fill(H('joint'),jointOptions());
H('joint').value='diagonal';
H('notes').replaceChildren(...['起始段','跟踪段','结束段'].map((title,i)=>{
  const d=node('div',''),b=node('button',title),s=node('small',''),a=node('textarea','');
  a.rows=2;a.maxLength=320;a.id='h-note'+i;a.placeholder='观察到… → 调整… → 原因…（可留空）';s.id='h-stat'+i;
  a.setAttribute('aria-label',title+'人工标注');
  b.onclick=()=>{
    const [lo,hi]=[+H('lo').value,+H('hi').value];
    if(videoReady)video.currentTime=lo+(hi-lo)*[0,+H('b1').value,+H('b2').value][i]/100;
  };
  d.append(b,s,a);return d;
}));
function redraw(){
  if(!videoReady)return;
  const t=video.currentTime,w=overlay.width,h=overlay.height;
  H('frame').value=t;H('time').textContent=fmt(t,2)+' s';
  pen.clearRect(0,0,w,h);
  if(!samples.length)return;
  pen.lineWidth=1.6;
  pen.beginPath();
  for(const [,x,y] of samples)pen.lineTo(x,y);
  pen.strokeStyle='#6ccaffb0';pen.stroke();
  if(version){
    const a=version.points[0][0],b=version.points.at(-1)[0];
    syncPhase((t-a)/(b-a),true);
  }
  const prev=samples.filter(([s])=>s<=t+.02);
  if(!prev.length||t>samples.at(-1)[0]+.1)return;
  pen.beginPath();for(const [,x,y] of prev)pen.lineTo(x,y);
  pen.strokeStyle='#ffb347';pen.stroke();
  const [,x,y]=prev.at(-1);
  pen.beginPath();pen.arc(x,y,11,0,2*Math.PI);pen.strokeStyle='#fff';pen.stroke();
}
function videoTick(){
  redraw();
  if(!video.paused)requestAnimationFrame(videoTick);
}
video.onplay=()=>{H('play').textContent='暂停';videoTick();};
video.onpause=()=>{H('play').textContent='播放';};
video.ontimeupdate=()=>{
  if(!tracking&&videoReady){
    if(!video.paused&&video.currentTime>=+H('hi').value)video.pause();
    redraw();
  }
};
video.onseeked=redraw;
H('frame').oninput=()=>{if(!tracking&&videoReady){video.pause();video.currentTime=+H('frame').value;}};
H('play').onclick=safely(H,async()=>{
  if(!videoReady||tracking)return;
  if(video.paused){if(video.currentTime<+H('lo').value||video.currentTime>=+H('hi').value)video.currentTime=+H('lo').value;await video.play();}
  else video.pause();
});
function videoInfo(){
  H('track').textContent=samples.length+' 个观测点 · '+(clip==='commons'?'公开片段取连续亮区质心，可调整起止时间。':'固定机位下先截取直线行进片段，点击弧光位置再提取。请核对漂移和遮挡。视频保留在浏览器。');
  redraw();
}
async function mediaLoad(blob){
  video.pause();videoReady=false;
  if(media)URL.revokeObjectURL(media);
  media=URL.createObjectURL(blob);
  await new Promise((resolve,reject)=>{
    video.onloadeddata=resolve;
    video.onerror=()=>reject(Error('无法解码该视频，请换用浏览器支持的格式'));
    video.src=media;video.load();
  });
  overlay.width=640;overlay.height=Math.round(video.videoHeight*640/video.videoWidth);
  H('frame').max=video.duration;
  videoReady=true;
}
async function publicClip(){
  if(!demo)demo=await request('/fastrua/rl/mig-track.json');
  if(clip!=='commons'||!videoReady)await mediaLoad(await (await fetch('/fastrua/rl/mig.webm')).blob());
  sourceKey=demo.sha256;clip='commons';samples=demo.points.map(r=>r.slice(0,3));
  H('credit').hidden=false;H('lo').value=samples[0][0];H('hi').value=samples.at(-1)[0];
  video.currentTime=13;videoInfo();
}
function clearForm(){
  for(let i=0;i<3;i++){H('note'+i).value='';H('stat'+i).textContent='';}
  H('b1').value=15;H('b2').value=85;H('parent').value='';H('history').value='';
  H('compare').replaceChildren();
  H('synced').textContent='';
  [...H('notes').children].forEach(el=>el.classList.remove('present'));
  H('fit').textContent='未拟合，学习后更新图表与三维回放。';
  H('path').replaceChildren();H('tempo').replaceChildren();H('sim').textContent='';
  H('cap').textContent='等待拟合';hp.pause();H('3d').style.visibility='hidden';
  H('export').disabled=true;version=null;skillTicket++;
}
H('sample').onclick=safely(H,async()=>{clearForm();await publicClip();H('name').value='MIG 公开示范';H('source').value='butt';});
H('import').onclick=()=>H('file').click();
H('file').onchange=safely(H,async()=>{
  const file=H('file').files[0];if(!file)return;
  if(!crypto.subtle)throw Error('本地视频指纹需要 localhost 或 HTTPS');
  const digest=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
  clearForm();
  await mediaLoad(file);
  sourceKey=Array.from(new Uint8Array(digest),b=>b.toString(16).padStart(2,'0')).join('');
  samples=[];anchor=null;clip='user';
  H('credit').hidden=true;H('name').value=file.name.slice(0,60);
  H('lo').value=0;H('hi').value=Math.min(30,video.duration-.05).toFixed(2);
  videoInfo();H('file').value='';
});
let anchor=null;
overlay.onclick=e=>{
  if(!videoReady||clip==='commons'||tracking)return;
  video.pause();
  const rect=overlay.getBoundingClientRect(),scale=Math.min(rect.width/overlay.width,rect.height/overlay.height);
  const x=(e.clientX-rect.left-rect.width/2)/scale+overlay.width/2,y=(e.clientY-rect.top-rect.height/2)/scale+overlay.height/2;
  if(x<0||y<0||x>overlay.width||y>overlay.height)return;
  anchor=[Math.round(x),Math.round(y)];H('lo').value=video.currentTime.toFixed(3);
  samples=[[video.currentTime,...anchor]];videoInfo();
};
function seek(t){
  if(Math.abs(video.currentTime-t)<.00001&&!video.seeking)return Promise.resolve();
  return new Promise((resolve,reject)=>{
    const onStop=()=>{clearTimeout(timeout);resolve();};
    const timeout=setTimeout(()=>{video.removeEventListener('seeked',onStop);reject(Error('视频定位超时'));},6000);
    video.addEventListener('seeked',onStop,{once:true});
    video.currentTime=t;
  });
}
H('extract').onclick=safely(H,async()=>{
  if(!videoReady||tracking)return;
  const lo=+H('lo').value,hi=+H('hi').value;
  if(!(hi-lo>=.6&&lo>=0&&hi<=video.duration))throw Error('请检查片段起止时间');
  if(clip==='commons'){
    samples=demo.points.filter(r=>r[0]>=lo&&r[0]<=hi).map(r=>r.slice(0,3));
    video.currentTime=lo;videoInfo();return;
  }
  if(!anchor)throw Error('在起始帧点击希望跟踪的亮区中心');
  video.pause();tracking=true;
  const locked=['learn','sample','import','play','extract','history','frame'];
  locked.forEach(k=>H(k).disabled=true);
  const buf=document.createElement('canvas');buf.width=overlay.width;buf.height=overlay.height;
  const ctx=buf.getContext('2d',{willReadFrequently:true});
  const steps=Math.min(1200,Math.max(20,Math.round((hi-lo)*12)));
  samples=[];
  let [x,y]=anchor;
  try{
    for(let i=0;i<=steps;i++){
      const t=lo+(hi-lo)*i/steps;
      await seek(t);
      ctx.drawImage(video,0,0,buf.width,buf.height);
      const data=ctx.getImageData(x-24,y-24,49,49).data;
      let sum=0,dx=0,dy=0;
      for(let j=0;j<49*49;j++){
        const p=j*4,a=j%49-24,b=Math.floor(j/49)-24;
        const value=Math.max(0,Math.max(data[p],data[p+1],data[p+2])-210)*Math.exp(-(a*a+b*b)/300);
        dx+=a*value;dy+=b*value;sum+=value;
      }
      if(sum<90)continue;
      x+=Math.round(dx/sum);y+=Math.round(dy/sum);
      samples.push([t,x,y]);H('track').textContent='提取亮区 '+i+' / '+steps;
    }
    if(samples.length<steps*.85||samples[0][0]>lo+.3||samples.at(-1)[0]<hi-.3){
      samples=[];throw Error('连续亮区不足，请缩短片段或重选跟踪起点');
    }
    videoInfo();
  }finally{tracking=false;locked.forEach(k=>H(k).disabled=false);}
});
const simSkill=safely(H,async()=>{
  if(!version)return;
  const order=++skillTicket;
  const mix=H('mix').value;
  const data=await call('skill/replay?'+query({id:version.id,joint:H('joint').value,mix}));
  if(order!==skillTicket)return;
  hp.pause();H('3d').style.visibility='visible';await hp.load(data.scene);
  if(order!==skillTicket)return;
  const chosen=data.tracks.at(-1),pd=data.tracks[0];
  hp.track({...chosen,color:'#e16713'},mix?[{tcp:pd.tcp,color:'#8950b5'}]:[],48);
  H('cap').textContent='绿 · 几何焊缝　蓝虚线 · 示范参考　'+(mix?'紫 · PD　橙 · 阻尼策略':'橙 · PD')+'　回合 1'+(chosen.stop?' · 接触停止':'');
  if(videoReady&&H('sync').checked)redraw();else syncPhase(49/72);
  H('sim').textContent='32 组仿真 · PD '+fmt(pd.rmse)+' mm'+(mix?' · 混合阻尼 '+fmt(chosen.rmse)+' mm':'')+
    ' · 当前策略通过 '+chosen.success+'/32。间距、枪轴与总时长由仿真给定。'+(data.clipped?'端点投影截断 '+data.clipped+' 帧。':'');
});
H('joint').onchange=simSkill;H('mix').onchange=simSkill;
H('sync').onchange=redraw;
H('run').addEventListener('click',()=>video.pause());
H('step').addEventListener('input',()=>{
  video.pause();
  if(!version||!videoReady||!H('sync').checked)return;
  const a=version.points[0][0],b=version.points.at(-1)[0];
  video.currentTime=a+(b-a)*(+H('step').value+1)/72;
});
function renderSkill(r){
  version=r;H('export').disabled=false;
  H('history').value=r.id;H('parent').value=r.id;
  H('source').value=r.joint;H('name').value=r.name;H('count').value=r.count;H('rng').value=r.seed;
  H('lo').value=r.points[0][0];H('hi').value=r.points.at(-1)[0];
  H('b1').value=r.phases[0].phase_pct[1];H('b2').value=r.phases[1].phase_pct[1];
  r.phases.forEach((p,i)=>{
    H('note'+i).value=p.annotation;
    H('stat'+i).textContent='　'+fmt(p.seconds,1)+' s · '+fmt(p.relative_speed,2)+'× 均速 · 横幅 '+fmt(p.transverse_span_pct,1)+'%';
  });
  const rows=[r.augmentations[0]?.trace||[],r.raw,r.path];
  plot(H('path'),rows.map(a=>a.map(p=>p[1]*100)),0,100,'横向偏移 / 缝长 %','时间相位 %',hues);
  plot(H('tempo'),rows.map(a=>a.map((p,i)=>{
    const l=Math.max(0,i-6),h=Math.min(a.length-1,i+6);return (a[h][0]-a[l][0])*200/(h-l);
  })),0,100,'相对速度 ×','时间相位 %',hues);
  const table=document.createElement('table');
  const cellRow=values=>{const tr=node('tr','');for(const item of values)tr.append(node('td',item));table.append(tr);};
  if(r.comparison){
    cellRow(['同源对照','拟合误差 %','二阶差分 RMS %']);
    for(const v of r.comparison)cellRow([v.name,fmt(v.rmse_pct),fmt(v.roughness_pct,4)]);
  }
  H('compare').replaceChildren(table);
  H('fit').textContent=r.points.length+' 点 · '+r.count+' 条增强 · 同源拟合 RMSE 为投影长度的 '+fmt(r.fit_rmse_pct,2)+'% · '+(r.parent?'续训自 '+r.parent.slice(-6):'从零拟合')+'。下次默认从此版本续训。';
  return simSkill();
}
function skillChoices(){
  const opts=()=>versions.map(r=>option(r.id,r.name+' · '+r.count+' Aug · '+r.id.slice(-6)));
  fill(H('history'),[option('','新示范'),...opts()]);
  fill(H('parent'),[option('','从零拟合'),...opts()]);
  H('review').replaceChildren(...versions.map(r=>{
    const el=node('label',''),c=node('input','');c.type='checkbox';c.value=r.id;
    el.append(c,document.createTextNode(r.name+' · '+r.id.slice(-6)));return el;
  }));
}
async function showSkill(id){
  const r=await call('skill/get?'+query({id}));
  if(r.source.sha256===demo.sha256){
    await publicClip();video.currentTime=r.points[Math.floor(r.points.length/2)][0];
  }else if(sourceKey!==r.source.sha256){
    video.pause();videoReady=false;clip='none';video.removeAttribute('src');video.load();
    H('credit').hidden=true;pen.clearRect(0,0,overlay.width,overlay.height);
    H('track').textContent='此版本只保存了投影点。原视频留在本地，重新提取需再次选择视频。';
  }
  sourceKey=r.source.sha256;samples=r.points;
  if(videoReady){video.currentTime=r.points[Math.floor(r.points.length/2)][0];videoInfo();}
  await renderSkill(r);
}
H('history').onchange=safely(H,async()=>{
  if(H('history').value)await showSkill(H('history').value);
  else H('sample').click();
});
H('learn').onclick=safely(H,async()=>{
  H('learn').disabled=true;
  try{
    const r=await call('skill/learn',{source:clip==='commons'?'commons':'user',sha256:sourceKey,
      points:clip==='commons'?undefined:samples,name:H('name').value,joint:H('source').value,parent:H('parent').value,
      seed:+H('rng').value,count:+H('count').value,range:[+H('lo').value,+H('hi').value],
      breaks:[+H('b1').value,+H('b2').value],notes:seq(3).map(i=>H('note'+i).value)});
    versions=await call('skill/list');skillChoices();await renderSkill(r);
  }finally{H('learn').disabled=false;}
});
H('export').onclick=()=>{if(version)save('weld-skill-'+version.id+'.json',JSON.stringify(version),'application/json');};
H('build').onclick=safely(H,async()=>{
  const skills=[...H('review').querySelectorAll('input:checked')].map(c=>c.value);
  if(!skills.length)throw Error('请先勾选要构建的已审核版本');
  H('build').disabled=true;
  try{
    const x=await request('/fastrua/api/rl/lab/build',{source:'welding',skills,reviewed:true,name:'焊工示范 · '+skills.length+' 个来源',validation:20});
    for(let i=0;i<25;i++){
      await new Promise(resolve=>setTimeout(resolve,250));
      const d=(await request('/fastrua/api/rl/lab/status?dataset='+x.id)).dataset;
      if(!d||d.state==='building')continue;
      if(d.state!=='ready')throw Error(d.error||d.phase);
      const link=node('a','下载 JSONL 数据集 ↓');
      link.href='/fastrua/api/rl/lab/file?kind=dataset&id='+x.id;
      H('built').replaceChildren('训练 '+d.stats.train+' 条 · 验证 '+d.stats.val+' 条　',link);
      return;
    }
    H('built').textContent='构建中，请在数据构建页查看。';
  }finally{H('build').disabled=false;}
});
let initialized=false;
const route=async()=>{
  clearTimeout(tm);hp.pause();mp.pause();video.pause();
  const hash=location.hash;
  if(hash==='#mix')await safely(M,()=>mixStatus())();
  if(hash!=='#skill')return;
  await safely(H,async()=>{
    const state=await call('mix/status');
    const options=state.runs.filter(v=>v.state==='completed').map(v=>option(v.id,'混合阻尼 · '+v.config.seed+' / '+v.id.slice(-6)));
    fill(H('mix'),[...options,option('','固定 PD')]);
    if(initialized){await simSkill();return;}
    versions=await call('skill/list');skillChoices();
    await publicClip();H('source').value='butt';
    if(versions.length)await showSkill(versions[0].id);
    else H('export').disabled=true;
    initialized=true;
  })();
};
window.addEventListener('hashchange',route);
if(document.readyState==='complete')route();else window.addEventListener('load',route,{once:true});

// Multi-source welding study. Never send motion commands.
const C=id=>$('c-'+id), clab='/fastrua/api/rl/lab/';
const cp=player(C,'play','step','time');
let corpus,cserial=0,cTimer,crun;
function link(label,url){
  const a=node('a',label);
  a.href=url;
  if(url.startsWith('https://')){a.target='_blank';a.rel='noopener noreferrer';}
  return a;
}
function appendRow(target,cells){
  const tr=node('tr');
  for(const value of cells){
    const td=node('td');td.append(value);tr.append(td);
  }
  C(target).append(tr);
}
function audit(){
  const {sources,clips,stats,transfer,rejects}=corpus;
  const n=new Set(clips.map(c=>c.source)).size;
  C('head').textContent='版本 '+corpus.id+' · '+fmt(sources.reduce((s,v)=>s+v.duration,0)/60,1)+' min 素材';
  C('flow').replaceChildren();
  for(const [title,val,detail] of [
    ['01　采集',sources.length+' 段',n+' 段入选 · 其余保留原因'],
    ['02　提取',clips.length+' 个片段',stats.groups+' 组来源 · 二维投影'],
    ['03　Aug',stats.train-stats.originals+' 个新增','轨迹变换 · 变速 · 观测扰动'],
    ['04　监督微调',stats.train+' 条',stats.originals+' 个原始窗口 · 仅训练集增强'],
    ['05　独立评估',stats.val+' 条',stats.val_groups+' 组留出来源 · 无增强']]){
    const card=node('div');card.append(node('small',title),node('b',val),node('small',detail));C('flow').append(card);
  }
  C('audit').textContent=rejects.length+' 个片段未通过筛选';
  C('rows').replaceChildren();
  for(const s of [...sources].sort((a,b)=>b.rows-a.rows)){
    const title=node('div');
    title.append(link(s.title,s.source),node('small',s.author+' · '+s.license));
    const issues=rejects.filter(r=>r.id.startsWith(s.id+'-'));
    let note=s.process;
    if(issues.length){
      note=node('details');note.append(node('summary',s.process+' · '+issues.length+' 段剔除'));
      for(const bad of issues)note.append(node('small',bad.id+' · '+bad.reason));
    }
    appendRow('rows',[title,s.rows?(s.split==='val'?'留出':'训练'):'未入选',s.accepted,s.rows,note]);
  }
  C('geometry').replaceChildren();
  if(!transfer){C('explain').textContent='尚无几何迁移记录';return;}
  for(const j of ['diagonal','vertical','ring']){
    const items=transfer.results.filter(r=>r.split==='val'&&r.joint===j);
    const mean=k=>items.length?fmt(items.reduce((s,r)=>s+r.rmse[k],0)/items.length):'—';
    appendRow('geometry',[titles[j],items.length*transfer.pairs,mean(0),mean(1)]);
  }
  C('explain').textContent='每个片段使用相同的 32 组扰动。三维参考由视频投影拟合后映射到模拟工件，跟踪由固定 PD 和已训练的混合阻尼策略完成。'+
    '两项实验独立。'+new Set(transfer.skipped.map(r=>r.clip)).size+' 个片段超出工件范围，未计入跟踪统计。';
}
let predictions=[],sourceImage,sourceClip,sourcePhase=0;
function syncSource(phase){
  sourcePhase=phase;
  const enabled=C('sync').checked&&sourceImage?.naturalWidth;
  C('film').hidden=!enabled;C('picture').hidden=!!enabled;
  C('sec').textContent='';
  if(!enabled)return;
  const k=Math.round(phase*35);
  C('film').getContext('2d').drawImage(sourceImage,k%6*256,Math.floor(k/6)*144,256,144,0,0,256,144);
  const [a,b]=sourceClip.range;
  C('sec').textContent='原片约 '+fmt(a+(b-a)*k/35,2)+' s · 36 帧';
}
C('sync').onchange=()=>syncSource(sourcePhase);
const describeCode=code=>code?['减速','稳速','加速'][Math.floor((code.charCodeAt(0)-65)/3)]+' / '+
  ['横向负','直行','横向正'][(code.charCodeAt(0)-65)%3]:'—';
function inspectWindow(){
  const clip=corpus.clips.find(c=>c.id===C('clip').value);
  const w=clip?.examples.find(e=>e.id===C('window').value);
  if(!w)return;
  const params={dataset:corpus.id,clip:clip.id,window:w.id};
  const next=clab+'sample?'+query(params);
  if(C('picture').getAttribute('src')!==next)C('picture').src=next;
  const a=w.aug;
  const details=w.original?'原始窗口':'旋转 '+fmt(a.rotation,1)+'° · 尺度 ×'+fmt(a.scale,2)+' · 时间指数 '+fmt(a.time_power,2)+' · 噪声 σ '+fmt(a.noise,2)+' px';
  const answers=predictions.map((m,i)=>(i?'微调':'基座')+' '+describeCode(m.predictions.find(v=>v.id===w.id)?.pred));
  C('aug').textContent=details+'。标签 '+describeCode(w.truth)+(clip.split==='val'&&answers.length?'。'+answers.join('，'):'');
}
C('window').onchange=()=>{C('sync').checked=false;syncSource(sourcePhase);inspectWindow();};
async function displayClip(){
  const ticket=++cserial,clip=corpus.clips.find(c=>c.id===C('clip').value);
  cp.pause();C('3d').style.visibility='hidden';C('play').disabled=C('step').disabled=true;
  if(!clip)return;
  const s=corpus.sources.find(s=>s.id===clip.source),joint=C('joint').value;
  const params={dataset:corpus.id,clip:clip.id};
  sourceClip=clip;sourceImage=null;
  const hasPreview=corpus.previews?.includes(clip.id)&&corpus.transfer?.results.some(r=>r.clip===clip.id);
  C('sync').disabled=!hasPreview;
  if(!hasPreview)C('sync').checked=false;
  syncSource(0);
  if(hasPreview){
    const pic=new Image();
    pic.onload=()=>{if(ticket===cserial){sourceImage=pic;syncSource(sourcePhase);}};
    pic.src=clab+'sample?'+query({...params,window:'timeline'});
  }
  fill(C('window'),clip.examples.map(w=>option(w.id,(w.original?'原始':'Aug '+w.id.split('-').at(-1))+' · '+fmt(w.offset,2)+'–'+fmt(w.offset+w.times.at(-1),2)+' s')));
  inspectWindow();
  C('source').replaceChildren(link(s.title,s.source),node('br'),s.author+' · '+s.license+' · '+clip.range.join('–')+' s');
  legend(C('legend'),['观测投影','平滑参考'],['#7c8ba1','#007e73']);
  plot(C('line'),[clip.raw,clip.path].map(arr=>arr.map(p=>p[1]*100)),0,100,'横向偏移 / %','片段进度 / %',['#7c8ba1','#007e73']);
  C('caption').textContent=clip.tracked+' 个观测点 · 投影位移 '+fmt(clip.travel,1)+' px · '+clip.rows+' 条样本。横向偏移按起终点距离归一化。';
  C('note').textContent='加载配对轨迹…';C('time').textContent=C('pair').textContent='';
  const t=corpus.transfer;
  if(!t?.results.some(r=>r.clip===clip.id&&r.joint===joint)){
    C('note').textContent=t?.skipped.find(r=>r.clip===clip.id&&r.joint===joint)?.reason||'无回放记录';return;
  }
  const view=await request(clab+'transfer?'+query({...params,joint}),undefined,20000);
  if(ticket!==cserial)return;
  C('3d').style.visibility='visible';
  await cp.load(view.scene);
  if(ticket!==cserial)return;
  const [pd,damped]=view.tracks;
  cp.track({...damped,color:'#df6419'},[{tcp:pd.tcp,color:'#8459b1'}],42);
  C('play').disabled=C('step').disabled=false;
  C('note').textContent='绿 · 焊缝　蓝 · 映射参考　紫 · PD　橙 · 混合阻尼';
  C('pair').textContent='32 组跟踪误差　PD '+fmt(pd.rmse)+' mm · 混合阻尼 '+fmt(damped.rmse)+' mm。几何与枪轴来自仿真。';
}
function chooseClip(){
  const items=corpus.clips.filter(c=>!C('filter').value||c.split===C('filter').value);
  fill(C('clip'),items.map(c=>option(c.id,(c.split==='val'?'留出':'训练')+' · '+c.id+' · '+corpus.sources.find(s=>s.id===c.source).process)));
  const first=items.find(c=>c.source==='w14')||items.find(c=>corpus.transfer?.results.some(r=>r.clip===c.id));
  if(first)C('clip').value=first.id;
  return displayClip();
}
C('filter').onchange=safely(C,chooseClip);
C('clip').onchange=C('joint').onchange=safely(C,displayClip);
function compare(data){
  const r=data.run;
  C('files').replaceChildren(link('数据集 ZIP',clab+'file?kind=dataset&id='+corpus.id));
  C('status').replaceChildren(node('b',r?.phase||'等待训练'),node('span',(r?.step||0)+' / '+(r?.total||'—')+' 步'));
  C('progress').max=r?.total||1;C('progress').value=r?.step||0;
  C('groups').replaceChildren();C('compare').replaceChildren();
  if(!r)return;
  C('files').append(link('指标 JSONL',clab+'file?kind=metrics&id='+r.id));
  if(r.state==='completed')C('files').append(link('LoRA 权重',clab+'file?kind=weights&id='+r.id));
  C('run').textContent=[r.device,r.model,'r = '+r.rank,'学习率 '+r.lr,r.error].filter(Boolean).join(' · ');
  const losses=data.metrics.map(m=>m.loss).filter(Number.isFinite);
  const avg=losses.map((_,i)=>{const v=losses.slice(Math.max(i-9,0),i+1);return v.reduce((s,n)=>s+n)/v.length;});
  plot(C('loss'),[losses,avg],1,losses.length,'训练损失 · 10 步均值','优化步',['#c3d2e1','#006aa3']);
  const evals=data.metrics.filter(m=>m.predictions),base=evals[0],after=evals.length>1?evals.at(-1):null;
  if(!base)return;
  predictions=after?[base,after]:[base];
  inspectWindow();
  for(const [label,v] of [['恒速',base.persistence],['基座',base.accuracy],['微调',after?.accuracy]]){
    const bar=node('div'),track=node('span'),fill=node('i');fill.style.width=((v||0)*100)+'%';track.append(fill);
    bar.append(label,track,node('b',Number.isFinite(v)?fmt(v*100,1)+'%':'—'));C('compare').append(bar);
  }
  const improved=[];
  for(const group of r.validation_groups){
    const scores=m=>m?.predictions.filter(v=>v.group===group)||[];
    const count=m=>m?scores(m).filter(v=>v.correct).length:'—';
    const process=corpus.sources.find(s=>s.group===group&&s.accepted)?.process||group;
    appendRow('groups',[group+' · '+process.split(' · ').slice(0,2).join(' · '),scores(base).length,count(base),count(after)]);
    if(after&&count(after)>count(base))improved.push(group);
  }
  C('diff').textContent=after?'命中增加的来源组为 '+(improved.join('、')||'无')+'。同一片段的窗口有重叠，样本数不能当作独立焊工数。':'训练中，等待独立评估。';
}
async function refreshCorpus(){
  clearTimeout(cTimer);
  if(location.hash!=='#corpus')return;
  if(!corpus?.id){
    corpus=await request(clab+'corpus',undefined,25000);
    if(!corpus.id){message(C('error'),'暂无视频语料版本，请先批量提取示范。');return;}
    C('body').hidden=false;audit();await chooseClip();
  }
  let data=await request(clab+'status',undefined,20000);
  crun=data.jobs.find(j=>j.dataset===corpus.id);
  if(crun&&data.run?.id!==crun.id)data=await request(clab+'status?run_id='+crun.id);
  compare(crun?data:{});
  if(location.hash==='#corpus')cTimer=setTimeout(safely(C,refreshCorpus),data.active?3000:18000);
}
function corpusRoute(){
  cp.pause();clearTimeout(cTimer);
  if(location.hash==='#corpus')safely(C,refreshCorpus)();
}
window.addEventListener('hashchange',corpusRoute);
if(document.readyState==='complete')corpusRoute();else window.addEventListener('load',corpusRoute,{once:true});
