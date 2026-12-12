const $=id=>document.getElementById(id);
const base='/fastrua/rl/research/';
const link=(page,id)=>base+page+(id?'?id='+encodeURIComponent(id):'');
async function get(page,id,body) {
  const res=await fetch(link(page,id),body?{method:'POST',headers:{'Content-Type':'application/json','X-Weld-Key':D.key},body:JSON.stringify(body)}:{});
  const obj=await res.json();
  if (!res.ok) throw Error(obj.error);
  return obj;
}
const esc=x=>String(x??'').replace(/[&<>"']/g,k=>'&#'+k.charCodeAt(0)+';');
const num=(x,n=2)=>Number(x).toFixed(n), pct=x=>num(100*x,1)+'%';
const stamp=x=>String(Math.floor(x/60)).padStart(2,'0')+':'+String(Math.floor(x%60)).padStart(2,'0');
const download=(id,label,page='download')=>'<a class="btn" href="'+link(page,id)+'" download>'+label+' ↓</a>';
const options=(rows,key)=>rows.map(([v,l])=>'<option value="'+esc(v)+'" '+(key===v?'selected':'')+'>'+esc(l)+'</option>').join('');
const tag=s=>s==='val'?'<span class="tag val">留出</span>':'<span class="tag">训练</span>';
const stats=rows=>'<div class="stats">'+rows.map(([v,u,n])=>'<div><span>'+n+'</span><strong>'+v+'<b>'+u+'</b></strong></div>').join('')+'</div>';
const table=(heads,rows)=>'<div class="scroll"><table><thead><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const flow=rows=>'<div class="flow">'+rows.map(([h,b])=>'<div><b>'+h+'</b><small>'+b+'</small></div>').join('<span>⟶</span>')+'</div>';
const steps=rows=>'<ol>'+rows.map(([h,b])=>'<li><div><b>'+h+'</b><div class="caption">'+b+'</div></div></li>').join('')+'</ol>';
const box=(h,body,tools='')=>'<article><div class="title"><h2>'+h+'</h2><div class="row">'+tools+'</div></div>'+body+'</article>';
const pad=b=>'<div class="pad">'+b+'</div>';
const colors=['#0a716d','#e07925','#4069bd','#904ca2'];
const joints={diagonal:'板面对角焊',vertical:'内角立焊',ring:'管板环焊'};
let D,active,clip,overlay,seq=0,view3D,replay,simSeq=0,animation,actions;
const tracks=s=>D.clips.filter(c=>c.video===s.asset);
const find=id=>D.clips.find(x=>x.id===id);
let plots
export function setPlots(value){plots=value}
function chart(arrays,xlabel,ylabel,mark=false,height=216) {
  if(plots)return plots.chart(arrays,xlabel,ylabel,mark)
  const w=560,l=58,r=w-18,t=14,b=height-40;
  const all=arrays.flatMap(a=>a[1]), xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
  const lo=Math.min(...xs),hi=Math.max(...xs),min=Math.min(...ys),max=Math.max(...ys),dy=(max-min||.01)*1.12;
  const X=v=>l+(r-l)*(v-lo)/(hi-lo||1), Y=v=>b-(b-t)*((v-min)/dy+.06);
  let out='<div class="legend">'+arrays.map(([label,_,c])=>'<span><i style="background:'+c+'"></i>'+esc(label)+'</span>').join('')+'</div>';
  out+='<svg class="chart" viewBox="0 0 '+w+' '+height+'" role="img" aria-label="'+esc(ylabel)+'" font-size="12" fill="#395166" text-anchor="middle">';
  for(let i=0;i<=4;i++){
    const x=l+(r-l)*i/4,y=b-(b-t)*i/4;
    out+='<path d="M'+x+' '+t+'V'+b+'M'+l+' '+y+'H'+r+'" stroke="#d9e1e8"/><text x="'+x+'" y="'+(b+16)+'">'+Number(num(lo+(hi-lo)*i/4))+'</text><text text-anchor="end" x="'+(l-6)+'" y="'+(y+4)+'">'+num(min+dy*(i/4-.06),dy<.1?3:2)+'</text>';
  }
  out+='<rect x="'+l+'" y="'+t+'" width="'+(r-l)+'" height="'+(b-t)+'" fill="none" stroke="#546779"/><text transform="translate(11 '+((t+b)/2)+') rotate(-90)">'+ylabel+'</text><text x="'+((r+l)/2)+'" y="'+(b+35)+'">'+xlabel+'</text>';
  for(const [,points,color,dash] of arrays) out+='<polyline points="'+points.map(([x,y])=>num(X(x))+','+num(Y(y))).join(' ')+'" stroke="'+color+'" stroke-width="2" fill="none" stroke-linejoin="round" '+(dash?'stroke-dasharray="5 3"':'')+'/>';
  if(mark) out+='<path '+(mark===true?'id="cursor"':'transform="translate('+X(mark)+' 0)"')+' d="M0 '+t+'V'+b+'" stroke="#394956" stroke-dasharray="4 3"/>';
  return out+'</svg>';
}
function openData(){
  const s=D.sources,ok=s.filter(x=>tracks(x).length), sum=k=>s.reduce((a,x)=>a+x[k],0),n=D.stats;
  $('data').innerHTML=stats([[s.length,'部','原始视频'],[num(sum('duration')/60,1),'分钟','累计时长'],[num(sum('size')/1e9),'GB','原片存储'],[ok.length,'部','通过筛选'],[D.clips.length,'段','可用轨迹'],[n.groups-n.val_groups+' / '+n.val_groups,'组','训练 / 留出来源']])+
  '<div class="bar"><div class="row grow"><button id="prev" aria-label="上一个视频">‹ 上一个</button><select class="grow" id="source" aria-label="选择视频">'+options(s.map(x=>[x.asset,x.asset+' · '+x.title]))+'</select><button id="next">下一个 ›</button></div><div class="row"><span id="assetInfo"></span>'+download('sources','来源清单')+'</div></div>'+
  '<div class="grid">'+box('人类焊接示范','<div id="player"><video id="v" controls playsinline muted preload="metadata"></video><canvas id="overlay"></canvas></div><div id="playtools" class="row track"></div><div id="caption" class="pad caption"></div>','<label class="inline"><input type="checkbox" checked id="show">叠加跟踪点</label><select id="shot" aria-label="选择片段"></select>')+
  box('视频如何转为技能','<div id="extract" class="pad"></div>','<span id="trackId" class="light"></span>')+'</div>'+
  box('原片目录 · '+s.length+' 部','<div id="library"></div>','<input id="query" type="search" placeholder="搜索标题、工艺或编号" aria-label="搜索原片"><select id="filter" aria-label="筛选"><option value="">全部来源</option><option value="train">训练轨迹</option><option value="val">留出轨迹</option><option value="none">未入选</option></select>')+
  '<div class="caption">WELD-001 / 01_sources · 依据 SHA-256 去重。来源组按原始视频关联，无法据此推断焊工人数。原片许可逐条保留，预览为静音转码。</div>';
  $('query').oninput=$('filter').onchange=library;
  $('source').onchange=()=>choose($('source').value);
  for(const [id,d] of [['prev',-1],['next',1]]) $(id).onclick=()=>choose(s[(s.indexOf(active)+d+s.length)%s.length].asset);
  $('shot').onchange=()=>choose(active.asset,$('shot').value);
  $('show').onchange=draw;
  const v=$('v');
  v.onseeked=v.ontimeupdate=draw;
  v.onplay=()=>{const tick=()=>{draw();if(!v.paused)requestAnimationFrame(tick)};tick()};
  new ResizeObserver(draw).observe($('player'));
  choose(s.find(x=>x.id==='w14')?.asset||ok[0].asset);
}
function library(){
  const q=$('query').value.trim().toLowerCase(), f=$('filter').value;
  const rows=D.sources.filter(s=>[s.title,s.id,s.asset,s.process,s.author].join(' ').toLowerCase().includes(q)&&(!f||(tracks(s).length?tracks(s)[0].split:'none')===f));
  $('library').innerHTML=table(['视频编号','原片标题','工艺 / 视角','时长','可用片段','来源分组','许可','文件'],rows.map(s=>[
    '<button data-src="'+s.asset+'">'+s.asset+'</button>',esc(s.title).slice(0,75),esc(s.process),stamp(s.duration),tracks(s).length,tracks(s).length?tag(tracks(s)[0].split):'未入选','<a target="_blank" rel="noopener" href="'+esc(s.source)+'">'+esc(s.license)+'</a>',download(s.asset,'原片','original')]));
  for(const el of $('library').querySelectorAll('button')){
    el.closest('tr').classList.toggle('current',el.dataset.src===active.asset);
    el.onclick=()=>{choose(el.dataset.src);window.scrollTo(0,0)};
  }
}
function choose(asset,id){
  const s=active=D.sources.find(v=>v.asset===asset), list=tracks(s),v=$('v'),n=++seq;
  clip=list.find(x=>x.id===id)||list[0];overlay=null;
  $('source').value=asset;library();
  $('assetInfo').textContent=s.process+' · '+stamp(s.duration);
  $('caption').innerHTML='<strong>'+esc(s.title)+'</strong> · '+esc(s.author)+' · <a target="_blank" rel="noopener" href="'+esc(s.source)+'">'+esc(s.license)+' ↗</a><details><summary>文件与来源追溯</summary>'+esc(s.filename)+' · '+num(s.size/1e6,1)+' MB<br>SHA-256 '+esc(s.sha256)+(s.supplement?'<br>'+esc(s.supplement.reason):'')+'</details>';
  $('shot').innerHTML=list.length?options(list.map((c,i)=>[c.id,'片段 '+(i+1)+' · '+stamp(c.range[0])+' – '+stamp(c.range[1])]),clip.id):'<option>无入选片段</option>';
  $('shot').disabled=$('show').disabled=!clip;
  v.pause();v.onloadedmetadata=()=>{v.currentTime=clip?.range[0]||0;draw()};
  v.src=link('video',asset);
  $('trackId').textContent=clip?.asset||'未入选';
  $('playtools').innerHTML=clip?'<button id="again" class="primary">播放片段</button><span id="time"></span><a class="btn" href="#knowledge">分段经验 ↗</a>'+download(clip.asset,'坐标 CSV','csv'):'<small>可播放完整原片</small>';
  const fails=D.rejects.filter(r=>r.id.startsWith(s.id+'-'));
  const reasons=fails.length?'<details '+(!clip?'open':'')+'><summary>未入选窗口 · '+fails.length+'</summary>'+fails.map(r=>esc(r.id)+'　'+esc(r.reason)).join('<br>')+'</details>':'';
  if(!clip){
    $('extract').innerHTML='<div class="note warn">此视频仅归档，未提取出可用于本次实验的轨迹。</div>'+reasons+'<p>候选窗口需有足够的可见点和投影位移。过长遮挡、转场及反光会干扰弧光跟踪。</p><h3>可查看轨迹的视频</h3><div class="row">'+D.sources.filter(x=>tracks(x).length).map(x=>'<button data-ok="'+x.asset+'">'+esc(x.process)+' · '+x.id+'</button>').join('')+'</div>';
    for(const b of $('extract').querySelectorAll('[data-ok]'))b.onclick=()=>choose(b.dataset.ok);
    return;
  }
  const c=clip;
  $('again').onclick=()=>{v.currentTime=c.range[0];v.dataset.limit=c.id;v.play()};
  v.dataset.limit='';
  $('extract').innerHTML=steps([['定位弧光 · '+c.tracked+' 个有效观测','在标注区域中提取高亮核心，按亮度加权求中心。黄色为观测点，青色为近期轨迹。'],
   [c.fixed?'固定机位 · 使用图像坐标':'相机运动补偿 · 背景支持率 '+pct(c.support), (c.fixed?'保留原始点':'用背景光流中位数扣除画面平移')+'，经中值滤波后，首尾位移为 '+c.travel+' px。'],
   ['按进度对齐 · 201 点重采样','首尾连线作为局部纵轴并归一化长度，拟合横向摆动和速度变化。图示每隔一点取样。']])+
    chart([['观测',c.raw.map((p,i)=>[i,p[1]*100]),'#91aabd'],['技能曲线',c.path.map((p,i)=>[i,p[1]*100]),colors[0]]],'片段进度 (%)','横向偏移 (%)',true,198)+
    '<div class="phases">'+c.knowledge.map(k=>'<button data-position="'+k.start+'">'+k.phase+' · '+num(k.relative_speed)+'×</button>').join('')+'</div><div class="caption">沿焊缝方向的投影速度 / 片段均速，点击定位。</div><div class="divider"></div><div class="row">'+tag(c.split)+'<b>'+c.rows+' 个预测窗口</b><small>'+(c.split==='train'?'只对训练数据做增强':'完全留出，不作增强')+'</small></div><div class="caption">弧光是二维运动代理，无法从中直接测得枪姿、深度或焊缝质量。</div>'+reasons;
  for(const b of $('extract').querySelectorAll('[data-position]'))b.onclick=()=>{v.currentTime=c.range[0]+(c.range[1]-c.range[0])*Number(b.dataset.position)/100}; get('track',c.asset).then(t=>{if(n===seq){overlay=t;draw()}}).catch(e=>$('status').textContent=e.message);
}
function draw(){
  const el=$('overlay'),v=$('v');
  if(!el||!el.clientWidth)return;
  const w=el.width=el.clientWidth*devicePixelRatio,h=el.height=el.clientHeight*devicePixelRatio;
  if(!clip)return;
  const t=v.currentTime,[a,b]=clip.range;
  if(t>=b&&v.dataset.limit===clip.id){v.dataset.limit='';v.pause()}
  const on=t>=a-.05&&t<=b+.05;
  $('time').textContent=num(t,1)+' s · '+(on?clip.knowledge.find(k=>100*(t-a)/(b-a)<=k.end)?.phase||'结束段':'片段外');
  $('cursor')?.setAttribute('transform','translate('+(on?58+484*(t-a)/(b-a):-90)+' 0)');
  if($('cursor'))$('cursor').style.display=on?'':'none';
  if(!on||!$('show').checked||!overlay||!v.videoWidth)return;
  const [aw,ah]=active.analysis,scale=Math.min(w/aw,h/ah),ctx=el.getContext('2d');
  ctx.translate((w-aw*scale)/2,(h-ah*scale)/2);ctx.scale(scale,scale);
  const roi=active.shots[Number(clip.id.split('-').pop())]?.[2];
  if(roi){
    ctx.strokeStyle='#ffffffaa';ctx.lineWidth=1.4;ctx.setLineDash([6,5]);
    ctx.strokeRect(roi[0]*aw/100,roi[1]*ah/100,(roi[2]-roi[0])*aw/100,(roi[3]-roi[1])*ah/100);ctx.setLineDash([]);
  }
  const pts=overlay.points.filter(p=>p[0]<=t+.04&&p[0]>t-2.5),p=pts.at(-1);
  if(!p||t-p[0]>.2)return;
  ctx.strokeStyle='#20f7da';ctx.lineWidth=2.5;ctx.beginPath();pts.forEach(q=>ctx.lineTo(q[3],q[4]));ctx.stroke();
  ctx.beginPath();ctx.arc(p[3],p[4],10,0,2*Math.PI);ctx.strokeStyle='#ffc53a';ctx.stroke();
}
function openKnowledge(){
  if(!$('trackSelect')){
    $('knowledge').innerHTML='<div class="bar"><div class="row"><b>示范轨迹</b><select id="trackSelect">'+options(D.clips.map(c=>[c.id,c.asset+' · '+c.id+' · '+(c.split==='train'?'训练':'留出')]))+'</select><button id="backVideo">定位原视频</button></div><span class="caption">02_tracks → 03_knowledge → 04_dataset</span></div>'+
    '<div class="grid"><div>'+box('三维轨迹重放 · 仿真工件','<div id="sim"><div class="scene"><div id="space"></div></div><div class="pad"><div class="bar"><button id="play3">播放</button><input class="grow" id="timeline" type="range" value="71" min="0" max="71" aria-label="回放帧"><span id="step"></span></div><div id="compare"></div></div></div><div id="simFail" class="pad" hidden></div>','<select id="joint">'+options(Object.entries(joints))+'</select><select id="angle"><option value="iso">三维</option><option value="top">俯视</option><option value="front">正视</option></select>')+
      box('阶段特征 · 人类操作投影','<div id="phases"></div>')+'</div>'+
      box('从观察到可审核的经验','<div class="pad" id="review"></div>')+'</div>';
    $('backVideo').onclick=()=>{const c=find($('trackSelect').value);if(!$('v'))openData();location.hash='data';choose(c.video,c.id)};
    $('trackSelect').onchange=showKnowledge;
    $('joint').onchange=showSim;
    $('angle').onchange=()=>view3D?.view($('angle').value);
    $('timeline').oninput=()=>{stop();frame()};
    $('play3').onclick=()=>{
      if(animation)return stop();
      if(+$('timeline').value===71)$('timeline').value=0;
      $('play3').textContent='暂停';
      animation=setInterval(()=>{$('timeline').value++;frame();if(+$('timeline').value>=71)stop()},65);
    };
  }
  $('trackSelect').value=(clip||D.clips[0]).id;
  showKnowledge();
}
function stop(){clearInterval(animation);animation=null;if($('play3'))$('play3').textContent='播放'}
function frame(){const i=+$('timeline').value;$('step').textContent=(i+1)+' / 72';if(replay&&view3D)view3D.frame(i)}
async function showSim(){
  stop();replay=null;
  const c=find($('trackSelect').value),j=$('joint').value,n=++simSeq;
  const result=D.transfer.results.find(r=>r.clip===c.id&&r.joint===j);
  $('sim').hidden=true;$('simFail').hidden=false;
  $('simFail').textContent='正在加载工件与轨迹…';
  if(!result){
    $('simFail').textContent=(D.transfer.skipped.find(r=>r.clip===c.id&&r.joint===j)?.reason||'没有可用仿真')+'。保留原始二维观测，不进行外推。';return;
  }
  try{
    const [data,{stage}]=await Promise.all([fetch(link('simulation',c.asset)+'&joint='+j).then(r=>r.json()),plots||import('./weld3d.js')]);
    if(n!==simSeq)return;
    replay=data;
    $('simFail').hidden=true;$('sim').hidden=false;
    if(!view3D)view3D=stage($('space'));
    view3D.load(replay.scene);
    const [pd,mix]=replay.tracks;
    view3D.setTrace({...mix,color:colors[1]},[{...pd,color:colors[3]}]);view3D.view($('angle').value);
    $('timeline').value=71;frame();
    if(plots)$('compare').textContent='配对扰动下的跟踪 RMSE 为 PD '+num(result.rmse[0],3)+' mm、混合训练 ARS '+num(result.rmse[1],3)+' mm。空间位置来自仿真工件，视频只提供相对节奏和摆动。';
    else $('compare').innerHTML='<div class="legend"><span><i style="background:'+colors[3]+'"></i>PD · '+num(result.rmse[0],3)+' mm</span><span><i style="background:'+colors[1]+'"></i>混合训练 ARS · '+num(result.rmse[1],3)+' mm</span></div><p class="caption">显示 '+D.transfer.pairs+' 组配对扰动的跟踪 RMSE。三维工件承载视频中的相对节奏与摆动，无法据此还原真实焊枪三维位姿。拖动旋转，滚轮缩放。</p>';
  }catch(e){$('sim').hidden=true;$('simFail').hidden=false;$('simFail').textContent='无法显示三维回放 · '+e.message}
}
async function showKnowledge(){
  const c=find($('trackSelect').value);
  showSim();
  const applicable=D.actions.ledger.some(x=>x.clip===c.id&&x.split==='train'&&x.passed);
  $('phases').innerHTML=table(['相对阶段','速度 / 均速','横摆跨度 / 弦长','观察'],c.knowledge.map(k=>[k.phase+' '+k.start+'–'+k.end+'%',num(k.relative_speed,3)+'×',num(k.span)+'%',k.evidence]))+pad('<span class="caption">阶段由片段进度划分，不代表实际引弧与收弧时刻。速度为沿首尾连线的图像投影速度。</span>');
  $('review').textContent='正在读取标注…';
  const info=await get('track',c.asset);
  if(c.id!==$('trackSelect').value)return;
  const notes=info.notes||{},note=Object.values(notes)[0]||{};
  $('review').innerHTML=tag(c.split)+'　'+c.asset+' · '+num(c.range[0],1)+'–'+num(c.range[1],1)+' s<img class="trip" src="'+link('frame',c.asset)+'" alt="原始预测窗口的三帧历史观测">'+
    '<form id="notes"><label>观察阶段　<select name="phase" id="phase">'+options(c.knowledge.map(k=>[k.phase,k.phase]),note.phase)+'</select></label><div class="note" id="evidence"></div>'+
    [['condition','何时适用 · 观察条件'],['action','采取的动作 · 方向、节奏或停留'],['reason','操作依据 · 可回查的视频证据'],['exception','例外或不确定性'],['reviewer','审核人 / 代号']].map(([f,l])=>'<label>'+l+'<input maxlength="500" name="'+f+'" '+(!['exception','reviewer'].includes(f)?'required':'')+' value="'+esc(note[f])+'"></label>').join('')+
    '<label class="inline"><input type="checkbox" name="include" '+(applicable?'':'disabled')+(note.included?' checked':'')+'>'+(applicable?'已由焊工审核，纳入知识增强训练候选':'无对应训练动作，仅可存研究笔记')+'</label><p><button class="primary">保存新版本</button> <span class="caption" role="status" id="saved">'+esc(note.version)+'</span></p></form>'+
    '<div class="divider"></div><b>知识增强数据集</b><p class="caption">各阶段分别保留最新版。只给已审核的训练决策补充条件、动作、依据和例外，保留原标签及原始验证集。构建后需单独训练。</p><p><button id="build">构建语料版本</button> <span id="built" class="caption" role="status"></span></p><div id="versions"></div>';
  function versions(){$('versions').innerHTML=D.snapshots.map(id=>'<p>'+download(id,id)+'</p>').join('')}
  versions();
  $('phase').onchange=()=>{const k=c.knowledge[$('phase').selectedIndex],r=notes[k.phase]||{},fields=$('notes').elements; for(const f of ['condition','action','reason','exception','reviewer'])fields[f].value=r[f]||'';fields.include.checked=!!r.included;$('saved').textContent=r.version||'';$('evidence').textContent=k.evidence+' · '+k.relative_speed+'× 均速，横摆跨度 '+k.span+'%。请结合原视频标注原因。'};
  $('phase').onchange();
  $('notes').onsubmit=async e=>{
    e.preventDefault();const f=e.currentTarget,result=$('saved');
    try{const row=await get('knowledge',null,{id:c.asset,...Object.fromEntries(new FormData(f)),include:f.elements.include.checked});notes[row.phase]=row;result.textContent='已保存 '+row.version}catch(err){result.textContent=err.message}
  };
  $('build').onclick=async e=>{
    const b=e.currentTarget;b.disabled=true;$('built').textContent='正在构建并用官方读取器检查索引…';
    try{const snap=await get('snapshot',null,{});D.snapshots.unshift(snap.id);versions();$('built').textContent='已加入 '+snap.count+' 条审核经验'}catch(err){$('built').textContent=err.message}finally{b.disabled=false}
  };
}
async function openProtocol(){
  if($('decision'))return;
  const a=D.actions,p=D.pilot,n=D.stats,run=p.run;
  const approved=a.ledger.filter(r=>r.passed).length, reader=D.reader;
  const counted=reader?.reference_27b&&['train','val'].every(k=>reader.splits[k].count===a.counts[k]&&reader.splits[k].sha256===a.hashes[k]);
  $('protocol').innerHTML=flow([['视频来源分组',n.groups+' 组 · 增强前分割'],['轨迹投影',D.clips.length+' 段 · 21 个控制点'],['工件重放',a.ledger.length+' 对 · 各 '+D.transfer.pairs+' 次'],['全通过筛选',approved+' 对 · 含几何对照'],['Action 决策',a.counts.train+' 训练 / '+a.counts.val+' 留出']])+
    '<div class="grid equal">'+box('Fast-RUA · 复现进度',pad(
      steps([['数据构建 · '+(counted?'官方读取器与长度索引已通过':'待核对'), '官方从四套仿真环境筛出成功交互，将观察、历史、简洁计划和 Python 调用拆为决策。这里用二维轨迹在三类焊缝上复算，剔除越界样本及未通过全部扰动的动作。仅对角焊用于训练，训练来源的其他接头仅做几何对照。'],
       ['联合微调 · 未启动','官方参考以 Action 和 VQA 各占 50% 联训，分别归一化损失。关闭思考模式、冻结视觉编码器，动作分支只监督助手输出。参考配置为全局批量 64、2 轮、学习率 10⁻⁵。'],
       ['在线 GRPO · 未启动','官方用 LIBERO 四套任务，同一初始状态采样 8 次，根据终局成败计算组内相对优势，仅学习模型生成的动作。焊接需要先实现可交互仿真工具和独立成功判据。']])+
      '<div class="note warn">本项目的焊接决策为仿真扩展。'+(counted?'已使用 27B 处理器核对格式，无需加载其权重。':'')+'当前 VQA 快照 '+a.vqa+' 条，本机单卡，未配置官方 4B 配方所用的双机 16 卡环境，未做在线策略更新。</div>'+
      '<p class="row">'+(counted?download('reader','监督标签清单'):'')+(D.checked?download('upstream','官方数据检查日志'):'')+'</p><div class="divider"></div><a href="https://roboterax.github.io/Fast-RUA/#abstract" target="_blank" rel="noopener">项目原文 ↗</a>　<a href="https://github.com/RoboTeraX/Fast-RUA/blob/'+a.protocol+'/sft/README.md" target="_blank" rel="noopener">SFT 规程 ↗</a>　<a href="https://github.com/RoboTeraX/Fast-RUA/blob/'+a.protocol+'/rl/README.md" target="_blank" rel="noopener">GRPO 规程 ↗</a>'))+
     box('WLD-ACTION-v001 · 单条决策',pad('<select id="decision" aria-label="决策样本"></select><div id="decisionBody"></div>'),download('dataset','决策包'))+'</div>'+
    box('仿真筛选记录 · 32 次配对扰动', '<details class="pad"><summary>展开 '+a.ledger.length+' 条复算记录与未映射原因</summary>'+table(['片段','接头','分组','通过次数','RMSE (mm)','筛选'],a.ledger.map(r=>[r.clip,joints[r.joint],r.split==='geometry_only'?'仅几何对照':tag(r.split),r.success,num(r.rmse,3),r.passed?'通过':'排除']).concat(D.transfer.skipped.map(r=>[r.clip,joints[r.joint],'—','—','—',esc(r.reason)])))+'</details>')+
    '<div class="bar"><h2>已有探索实验 · '+esc(run.model)+' LoRA</h2><div class="row">'+download('pilot','窗口数据')+download('history','训练日志')+download('lora','适配器')+'</div></div>'+
    '<div class="grid equal">'+box('图像与轨迹同步增强',pad('<div class="row"><select id="family" class="grow" aria-label="选择窗口"></select><select id="variant" aria-label="选择增强"></select></div><div id="augview"></div><p class="caption">先按来源分组，再对训练窗口同步旋转、缩放、平移、变速，并对历史位置加噪。每条用 3 帧历史图像与 5 个历史点预测下一步的相对速度和方向类别。留出组不做增强。</p>'),'<small>'+n.originals+' 原始 + '+(n.train-n.originals)+' 增强 / '+n.val+' 留出</small>')+
    box('实际训练曲线',pad('<div class="caption">'+esc(run.device)+' · rank '+run.rank+' · lr '+run.lr+' · '+run.step+' 步 · 峰值 '+num(run.peak_mib/1024,1)+' GiB</div>'+
    chart([['逐步损失',p.loss.map((x,i)=>[i+1,x]),'#aabbcc'],['10 步均值',p.loss.slice(9).map((_,i)=>[i+10,p.loss.slice(i,i+10).reduce((a,b)=>a+b)/10]),colors[0]]],'优化步','Token loss')+
    '<div class="note">九分类准确率 '+pct(p.accuracy[0])+' → '+pct(p.accuracy[1])+'，验证损失 '+num(p.nll[0],3)+' → '+num(p.nll[1],3)+'。这是早期单步预测实验，未使用上述 Action 语料或在线 GRPO。</div>'),'<span class="tag">已完成</span>')+'</div>';
  const [rows,examples]=await Promise.all([get('actions'),get('examples')]);
  $('decision').innerHTML=options(rows.map((r,i)=>[i,r.id+' · '+(r.part==='train'?'训练':'留出')]));
  $('decision').onchange=()=>{
    const row=rows[$('decision').selectedIndex], [sys,usr,assistant]=row.messages;
    const audit=counted&&reader.splits[row.part].examples.find(e=>e.id===row.id);
    $('decisionBody').innerHTML='<img class="trip" alt="三个历史帧" src="'+link('frame',find(row.meta.clip).asset)+'"><small>图像观测与任务 · '+row.meta.clip+'</small><p>'+esc(usr.content.at(-1).text)+'</p><h3>助手计划与仿真工具调用</h3><p>'+esc(assistant.content)+'</p><pre>'+esc(assistant.tool_calls[0].function.arguments.code)+'</pre><div class="caption">'+(audit?'Decisions @ '+reader.revision.slice(0,8)+' · '+esc(reader.processor)+' · 监督 '+audit.target_tokens+' / '+audit.tokens+' tokens':'待校验')+'。程序为焊接扩展接口，未接入真机。</div>';
  };
  $('decision').onchange();
  const families=new Map();
  for(const r of examples){
    const id=r.id.split('-').slice(0,-1).join('-');
    if(!families.has(id))families.set(id,[]);
    families.get(id).push(r);
  }
  $('family').innerHTML=options(Array.from(families,([k,a])=>[k,k+' · '+(a[0].part==='train'?'训练':'留出')+' · '+a.length+' 版']));
  $('family').onchange=()=>{
    const list=families.get($('family').value);
    $('variant').innerHTML=options(list.map((r,i)=>[i,r.original?'原始':'增强 '+i]));
    $('variant').onchange=()=>{
      const r=list[$('variant').selectedIndex],u=r.aug;
      $('augview').innerHTML='<img class="trip" alt="输入三帧" src="'+link('example',r.id)+'"><div class="caption">旋转 '+num(u.rotation)+'° · 缩放 '+num(u.scale)+'× · 时间幂 '+num(u.time_power)+' · 噪声 '+num(u.noise)+' px</div><pre>'+esc(r.prompt)+'</pre><b>真实标签　'+esc(r.label)+'</b>';
    };
    $('variant').onchange();
  };
  $('family').onchange();
}
function openResults(replayClip){
  if($('case'))return;
  const p=D.pilot, g=D.scores, tests=D.trajectories;
  $('results').innerHTML='<div class="bar"><h2>能否预测未见过的操作轨迹？</h2><div class="row">'+download('evaluation','逐片段 CSV')+download('report','实验 JSON')+download('figures','全部论文图')+'</div></div>'+
    '<div class="grid equal">'+box('人类示范与预测 · 未来 40%',pad('<div id="forecast"></div><p class="caption">以标注片段前 60% 确定局部坐标和弦长 L，预测后 40 步。人类参考为弧光的二维观测，虚线后才计分。检索库只包含训练来源。</p>'),'<select id="case" aria-label="留出示范"></select><button id="watch">回看原片</button>')+
    box('轨迹误差 · 越低越好','<div id="errors"></div>'+pad('<small>ADE 为平均位移误差，FDE 为终点误差，DTW 为动态时间规整代价除以 40，速差为单步位移大小的平均绝对误差。均以 L 归一化。</small><div class="note warn">三个来源等权时，检索加 Aug 的 ADE 为 '+num(g.mean[2][0],4)+'，匀速外推为 '+num(g.mean[0][0],4)+'。当前未观察到总体优势。这里比较轨迹基线，未让 LoRA 生成整段轨迹。</div>'),'<select id="aggregate" aria-label="误差汇总">'+options([['all','来源等权'],['single','当前片段'],...g.groups.map(x=>[x,'来源 '+x])])+'</select>')+'</div>'+
    '<div class="grid equal">'+box('单步分类 · 正确窗口数',table(['留出来源','原始 4B','LoRA','准确率变化'],p.groups.map(k=>[k.group,...k.correct.map(v=>v+' / '+k.n),num((k.correct[1]-k.correct[0])/k.n*100,1)+' 个百分点']))+pad('<p class="caption">原始模型 '+pct(p.accuracy[0])+'，保持基线 '+pct(p.constant)+'，LoRA '+pct(p.accuracy[1])+'。提升全部来自 h1，窗口间相关，不足以证明学会了不同焊工的技能。</p>'))+
    box('接头仿真 · 跟踪 RMSE (mm)',table(['接头','留出片段','PD','混合 ARS'],Object.entries(joints).map(([key,value])=>{
      const rows=D.transfer.results.filter(r=>r.split==='val'&&r.joint===key);
      return [value,rows.length,...[0,1].map(i=>num(rows.reduce((s,r)=>s+r.rmse[i],0)/rows.length,3))];
    }))+pad('<p class="caption">仅统计可迁移的留出片段，各做 32 组配对扰动。该试验评估轨迹控制器，不能代表 Fast-RUA 的操作成功率。</p>'))+'</div>'+
    box('论文图 · 同一份评估数据生成',pad('<img id="figure" class="fig" alt="矢量实验图"><div class="bar"><span class="caption" id="fignote"></span><div id="figlinks" class="row"></div></div>'),'<select id="figpick" aria-label="选择论文图">'+options([['WLD-F01','图 1　留出轨迹对照'],['WLD-F02','图 2　误差分布'],['WLD-F03','图 3　模型和仿真对照']])+'</select>')+
    box('下一步验证 · 轨迹是监督目标，Aug 是增强手段',pad(steps([['锁定独立测试集','补充匿名焊工 ID、接头、工艺和工件编号。先按焊工与工件分组，再留出整类接头，禁止同源片段或增强副本跨组。'],
      ['消融经验与数据增强','相同初始化和训练预算下对照原始模型、轨迹监督、轨迹加 Aug、轨迹加专家知识、二者同时加入。增加错配知识对照，检查模型是否真正依据经验做决策。'],
      ['验证技能迁移','同一初始观测下多步闭环预测，与人工参考及其重复示范的自然差异对比。报告轨迹误差、速度、起步抖动、仿真成功率，按焊工做配对统计及 95% 置信区间。质量结论另需独立焊缝检测。']])));
  $('case').innerHTML=options(tests.map(t=>[t.id,t.id+' · 来源 '+t.group]));
  $('watch').onclick=()=>{const c=find($('case').value);if(replayClip)return replayClip(c,D.sources.find(s=>s.asset===c.video)?.available);if(!$('v'))openData();location.hash='data';choose(c.video,c.id)};
  $('aggregate').onchange=$('case').onchange=()=>{
    const t=tests[$('case').selectedIndex], selected=$('aggregate').value, mode=g.groups.indexOf(selected);
    const scores=mode>=0?g.group_scores[mode]:selected==='single'?t.estimates.map(r=>r.errors):g.mean;
    $('forecast').innerHTML=chart([['人类投影',t.truth.map((q,i)=>[i,q[1]]),colors[0]],...t.estimates.map((m,i)=>[m.name,m.tail.map((q,k)=>[60+k,q[1]]),colors[i+1],true])],'片段进度 (%)','横向位移 / L',60,249);
    $('errors').innerHTML=table(['方法','ADE','FDE','DTW/40','速差'],scores.map((r,i)=>[D.methods[i],...r.map(x=>num(x,4))]));
  };
  $('case').onchange();
  $('figpick').onchange=()=>{
    const id=$('figpick').value;$('figure').src=link('figure',id+'.svg');
    $('fignote').textContent=['6 个留出片段 · 历史和未来共用同一局部坐标。','每个来源单独汇总，保留来源间差异。','训练、单步预测与仿真跟踪分别计量。'][$('figpick').selectedIndex];
    $('figlinks').innerHTML=['svg','pdf','png'].map(e=>download(id+'.'+e,e==='png'?'PNG 600 dpi':e.toUpperCase())).join('');
  };
  $('figpick').onchange();
}
let methods,tabVersion=0;
export function pauseLegacy() {
  $('v')?.pause();
  methods?.pause();
  stop();
  tabVersion++;
}
export async function legacyPage(id, replayClip) {
  pauseLegacy()
  const ticket=tabVersion
  for(const k of ['methods','data','knowledge','protocol','results'])$(k).hidden=k!==id
  if(id==='methods'){
    methods??=await import('./methods.js')
    if(ticket===tabVersion)await methods.open($('methods'))
    return
  }
  if(!D)D=await get('overview')
  if(ticket!==tabVersion)return
  if(id==='data'&&!$('v'))openData()
  if(id==='knowledge')openKnowledge()
  if(id==='protocol')await openProtocol()
  if(id==='results'){
    openResults(replayClip)
    const fig=$('figure')
    fig.style.cursor='zoom-in'
    fig.onclick=()=>{
      const win=$('enlarge')
      win.querySelector('h2').textContent=$('figpick').selectedOptions[0].text
      win.querySelector('button').onclick=()=>win.close()
      const copy=fig.cloneNode(true);copy.removeAttribute('id')
      $('enlarged').replaceChildren(copy);win.showModal()
    }
    const block=fig.closest('article')
    if(block)$('results').querySelector('.bar').after(block)
  }
}
if($('primary')){
 const mode=await get('mode')
 $('primary').innerHTML='<a href="#methods">研究存档</a>'+(mode.legacy?'<a href="#data">原始视频</a><a href="#knowledge">轨迹标注</a><a href="#protocol">训练语料</a><a href="#results">视频轨迹实验</a>':'')
 const route=async()=>{
  const id=mode.legacy&&['data','knowledge','protocol','results'].includes(location.hash.slice(1))?location.hash.slice(1):'methods'
  $('status').textContent=''
  try{await legacyPage(id)}catch(err){$('status').textContent=err.message}
 }
 window.onhashchange=route;await route()
}
