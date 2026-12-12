// Read-only WELD-001 records. Data, plots and downloads share one release identifier.
const $ = id => document.getElementById('wr-' + id);
const escape = s => String(s??'').replace(/[&<>"']/g, k=>'&#'+k.charCodeAt(0)+';');
const fmt = (v,k=2) => v==null ? '缺测' : Number(v).toFixed(k);
const valid = v => Number.isFinite(v);
const mean = a => a.reduce((x,y)=>x+y,0)/a.length;
const quality = {whole:'全段二维候选',partial:'局部二维候选',review:'需复核',image:'仅像面观测'};
const shape = {straight:'直线',diagonal:'斜线',arc:'圆弧',s_curve:'S 形',ring:'环形'};
const cond = {uniform:'均匀段',width_step:'局部变宽',curvature_step:'曲率变化'};
const inks = ['#172f48','#1276be','#d17826','#048979','#92468b'];
const series = ['demo','reference','baseline','corrected'];
const stageNames = ['示范','模型参考','未补偿','残差补偿'];
const options = (rows,value)=>rows.map(([id,name])=>`<option value="${escape(id)}" ${String(id)===String(value)?'selected':''}>${escape(name)}</option>`).join('');
const legend = (labels,colors=inks) => `<div class="legend">${labels.map((name,i)=>`<span><i style="background:${colors[i]}"></i>${escape(name)}</span>`).join('')}</div>`;
const box = (title,body,tools='') => `<article><div class="title"><h2>${title}</h2><div class="row">${tools}</div></div><div class="pad">${body}</div></article>`;
const metric = (label,value,unit) => `<div><span>${label}</span><strong>${value}<b>${unit}</b></strong></div>`;
const table=(headers,rows)=>`<div class="scroll"><table><thead><tr>${headers.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
const sec=n=>Math.floor(n/60)+':'+fmt(n%60,1).padStart(4,'0');
const src=(name,id)=>'/fastrua/rl/research/method-'+name+'?id='+encodeURIComponent(id)+'&release='+encodeURIComponent(data.id);
const download=(id,label)=>data.artifacts.includes(id)?`<a class="btn" href="${src('artifact',id)}" download>${label} ↓</a>`:'';
const badge=(text,alt=false)=>`<span class="tag ${alt?'val':''}">${escape(text)}</span>`;
const dlPlot=(id)=>`<button type="button" data-save="${id}" aria-label="下载${id}矢量图">SVG ↓</button>`;
const clock=(s)=>s>60?fmt(s/60,1)+' 分钟':fmt(s,1)+' 秒';
let data, scene, screen, pane=0, requestNo=0, ticker, frame=0, picked, clipId, currentRows=[];
let azimuth=-.72, elevation=.68, zScale=1, selectedCh=1, show=new Set(series);
let sourceFilter='', pickFilter='all';
let observer;
const cache=new Map();
const isSim=()=>data.kind==='simulation';
const label=()=>isSim()?'仿真示范':'已复核示范';
const names=()=>[label(),...stageNames.slice(1)];
async function json(url) {
  const res=await fetch(url,{cache:'no-store'});
  const obj=await res.json();
  if (!res.ok) throw Error(obj.error||'读取记录失败');
  return obj;
}
export function pause(){
  $('video')?.pause();
  clearInterval(ticker); ticker=null;
  if($('play')) $('play').textContent='播放';
}
function savePlot(id){
  const plot=$(id)?.querySelector('svg');
  if(!plot)return;
  const svg=plot.cloneNode(true);
  const vb=svg.viewBox.baseVal;
  svg.setAttribute('width',vb.width);svg.setAttribute('height',vb.height);
  svg.setAttribute('xmlns','http://www.w3.org/2000/svg');
  const title=document.createElementNS(svg.namespaceURI,'title');
  title.textContent=data.id+' / '+(plot.getAttribute('aria-label')||id)+' / '+(scene?.id||'');
  svg.prepend(title);
  const blob=new Blob([new XMLSerializer().serializeToString(svg)],{type:'image/svg+xml;charset=utf-8'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob);a.download=`${data.id}-${id}.svg`;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),5000);
}
function plot(id, curves, {xLabel='训练轮次',yLabel='',area,colors=inks,x0=1,xMax,xValues,focus,cursor,legendNames}={}) {
  const el=$(id);
  if(!el)return;
  const w=630,h=248,l=72,r=w-26,t=28,b=h-40;
  const vals=curves.flat().filter(valid);
  if(!vals.length){el.textContent='当前数据未观测此项';return}
  const low=Math.min(...vals),high=Math.max(...vals),padding=(high-low)*.085||Math.max(.01,Math.abs(high)*.05);
  const lo=low-padding,hi=high+padding;
  const length=Math.max(...curves.map(a=>a.length));
  const last=xMax??(length-1+x0);
  const x=i=>l+(r-l)*(xValues?(xValues[i]-x0)/(last-x0):i/Math.max(1,length-1)),y=v=>b-(b-t)*(v-lo)/(hi-lo);
  const txt=(xx,yy,k,align='middle',color='#334b60')=>`<text x="${xx}" y="${yy}" text-anchor="${align}" fill="${color}">${escape(k)}</text>`;
  let g=`<rect x="0" y="0" width="${w}" height="${h}" fill="white"/>`;
  if(area)g+=`<rect x="${l+area[0]*(r-l)}" y="${t}" width="${(area[1]-area[0])*(r-l)}" height="${b-t}" fill="#e1f4ee"/>`;
  const ticks=Math.min(6, Math.max(1,length-1));
  for(let i=0;i<=ticks;i++){
    const p=i/ticks;
    const fraction=xMax!=null?p:Math.round(p*(length-1))/Math.max(1,length-1);
    const xx=l+fraction*(r-l);
    if(length===1&&i>0)break;
    g+=`<path d="M${xx} ${t}V${b}" stroke="#dde6ec"/>`+txt(xx,b+17,+(x0+fraction*(last-x0)).toFixed(2));
  }
  for(let i=0;i<=4;i++){
    const v=lo+(hi-lo)*i/4;
    const k=Math.abs(v)<1.e-10?'0':(hi-lo<.001?v.toExponential(2):+v.toFixed(hi-lo>.3?2:hi-lo>.01?4:5));
    g+=`<path d="M${l} ${y(v)}H${r}" stroke="#dce5eb"/>`+txt(l-8,y(v)+4,k,'end');
  }
  g+=`<path d="M${l} ${t}V${b}H${r}V${t}Z" fill="none" stroke="#647c8e"/>`;
  curves.forEach((a,j)=>{
    let d='',start=true;
    a.forEach((v,i)=>{if(!valid(v)){start=true;return}d+=(start?'M':'L')+fmt(x(i))+','+fmt(y(v));start=false});
    g+=`<path d="${d}" stroke="${colors[j]}" stroke-linejoin="round" stroke-width="1.95" fill="none" ${j===0&&curves.length>2?'stroke-dasharray="5 3"':''}/>`;
    if(a.length<=20)a.forEach((v,i)=>{if(valid(v))g+=`<circle cx="${x(i)}" cy="${y(v)}" r="2.65" fill="${colors[j]}"><title>${x0+i} · ${fmt(v,6)}</title></circle>`});
  });
  if(focus!=null)g+=`<path stroke="#a8610f" stroke-dasharray="4 3" d="M${x(focus)} ${t}V${b}"/>`+txt(x(focus),t-9,'选用 '+(focus+1),focus/length<.4?'start':'end','#98530a');
  if(cursor!=null) g+=`<path id="wr-cross-${id}" stroke="#465971" stroke-dasharray="4 2" d="M0 ${t}V${b}" transform="translate(${x(cursor)},0)" data-left="${l}" data-size="${(r-l)/(length-1)}"/>`;
  g+=txt(5,15,yLabel,'start')+txt((l+r)/2,h-3,xLabel);
  if(legendNames)legendNames.forEach((label,j)=>{const xx=r-(legendNames.length-1-j)*104;g+=txt(xx,15,'━ '+label,'end',colors[j])});
  el.innerHTML=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${escape(yLabel)}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="13">${g}</svg>`;
}
function bar(){
  const a=data.archive;
  const p=data.model.pair_counts;
  return `<div class="wr-head"><div><h2>人类运枪经验学习</h2><p class="caption">${escape(data.id)}　/　${escape(data.model.backend)}　/　${isSim()?'仿真动作监督':'人工动作监督'} · 离线执行</p></div>
  <div class="row">${download('plan','配对采集表')}${download('track','轨迹模板')}${download('bundle','研究记录')}</div></div>
  <div class="stats">${a?metric('已存原片',a.videos,'部')+metric('人工操作片段',a.segments,'段')+metric('二维轨迹候选',a.whole+a.partial,'段'):''}
  ${metric('实测人工配对',isSim()?0:data.pairs,'对')}${metric(isSim()?'仿真配对':'人工示范',data.pairs,'对')}${metric('训练 / 验证 / 留出',p.train+' / '+p.val+' / '+p.test,'对')}</div>
  <div class="wr-tabs" role="group" aria-label="三个研究模块">${[
      ['操作经验表征','成对示范','条件变化时，人如何调整动作？'],
      ['连续轨迹生成','关系图嵌入','模型能否学到同样的调整？'],
      ['操作技能迁移','残差强化学习','执行有偏差时，动作还能否复现？']
    ].map(([name,tech,why],i)=>`<button type="button" data-pane="${i}" aria-pressed="${i===pane}"><span class="wr-num">0${i+1}</span><span><strong>${name}</strong><small>${tech} · ${why}</small></span></button>`).join('')}</div>
  <div id="wr-body"></div>
  <div class="wr-bottom caption"><div>${badge('只读快照')}　${escape(data.source)}　→　${escape(data.model_id)}　→　${escape(data.transfer_id)}</div>
  <div class="row">${download('index','视频索引')}${download('evidence','经验记录')}${download('history','训练日志')}${download('results','评估结果')}${download('manifest','SHA-256')}</div></div>`
}
function player(){
  const a=data.archive;
  if(!a) return '';
  return `<div class="wr-two wr-source">${box('现有视频　'+badge('真实素材'),`
    <div class="wr-filters"><input id="wr-find" type="search" aria-label="搜索素材" placeholder="搜索原片、片段、描述或工艺" value="${escape(sourceFilter)}"><select id="wr-quality" aria-label="轨迹筛选">${options([['all','全部片段'],['gas','气保焊 · GMAW / MAG'],['proxy','二维候选'],['image','仅像面观测'],['review','需复核'],['train','图文训练'],['val','图文留出']],pickFilter)}</select></div>
    <div class="wr-strip"><button id="wr-prev" aria-label="上一段">‹</button><select id="wr-clip" aria-label="选择视频片段"></select><button id="wr-next" aria-label="下一段">›</button></div>
    <div class="wr-film"><video id="wr-video" controls preload="metadata" playsinline muted></video><canvas id="wr-overlay" aria-hidden="true"></canvas><span id="wr-videoerror" hidden>离线快照无视频文件，可在 5090 查看片段</span></div>
    <div class="wr-row"><label><input type="checkbox" id="wr-draw" checked> 叠加画面亮点</label><small id="wr-media-time"></small></div>
    <details id="wr-trackcard"><summary>亮点随时间的变化 · 画面坐标</summary>
    <div id="wr-pixel" class="wr-chart"></div>
    <div class="wr-row"><small>按图像宽高归一化，原点在左上。点选曲线可定位视频。</small>${dlPlot("pixel")}</div></details>`,
    '<span id="wr-count" class="caption"></span>')}
    ${box('片段证据',`<div id="wr-evidence"></div><div class="divider"></div>
    <div class="wr-row"><b>筛选结果</b><small>${a.sources} 部原片 · ${clock(a.seconds)}</small></div>
    <div class="wr-meter">${[a.whole,a.partial,a.image||0,a.pending].map((num,i)=>`<span style="width:${100*num/a.segments}%;background:${['#087d71','#cf8e39','#397aca','#d9e4eb'][i]}"></span>`).join('')}</div>
    <div class="wr-row"><small>全段 ${a.whole}</small><small>局部 ${a.partial}</small><small>仅像面 ${a.image||0}</small><small>需复核 ${a.pending}</small></div>
    <div class="note">图文训练 ${a.text.train||0} 段，留出 ${a.text.val||0} 段。亮点轨迹只供复核，操作解释来自片段记录。未标定的高度和枪角不参与动作监督。</div>
    ${a.excluded?`<details><summary>从 ${a.indexed} 段中排除 ${Object.keys(a.excluded).length} 段 · 查看筛选依据</summary>${Object.entries(a.excluded).map(([id,reason])=>`<p class="caption">${escape(id)} · ${escape(reason)}</p>`).join('')}</details>`:''}`,'<span id="wr-tags"></span>')}</div>`;
}
function overlay(){
  const v=$('video'),c=$('overlay');
  if(!c||!picked||!v)return;
  $('media-time').textContent=sec(v.currentTime)+' / '+sec(picked.end-picked.start);
  const w=c.width=v.videoWidth||720,h=c.height=v.videoHeight||404;
  if(!picked.points)return;
  const marker=$('cross-pixel');
  if(marker){
    const k=(v.currentTime-picked.span[0])/(picked.span[1]-picked.span[0]);
    marker.setAttribute("visibility",k>=0&&k<=1?'visible':'hidden');
    marker.setAttribute('transform','translate('+(Number(marker.dataset.left)+Number(marker.dataset.size)*k*(picked.points.length-1))+',0)');
  }
  if(!$('draw').checked)return;
  const points=picked.points.filter(p=>p[0]<=v.currentTime+.04);
  if(!points.length)return;
  const painter=c.getContext('2d');
  painter.beginPath();points.forEach(([,x,y])=>painter.lineTo(x*w,y*h));
  painter.lineWidth=2.5;painter.strokeStyle='#43eed6';painter.stroke();
  const [at,x,y]=points.at(-1);
  if(v.currentTime-at<.25){painter.fillStyle='#ffe377';painter.beginPath();painter.arc(x*w,y*h,5,0,2*Math.PI);painter.fill();painter.strokeStyle='#102935';painter.stroke()}
}
function selectClip(i){
  const row=picked=currentRows[i], v=$('video');
  pause();v.removeAttribute('src');v.load();
  $('clip').selectedIndex=i; $('overlay').width=1;
  $('draw').disabled=!row?.points;
  $('trackcard').hidden=!row?.points;
  $('videoerror').hidden=true;
  $('pixel').innerHTML='';
  if(!row){$('evidence').textContent='未找到匹配的片段';$('tags').innerHTML='';$('media-time').textContent='';return}
  clipId=row.id;
  $('videoerror').hidden=data.media_available;
  if(data.media_available){
    v.src=src('clip',clipId);v.load();
  }
  $('tags').innerHTML=badge(quality[row.quality],row.quality==='review');
  if(row.points){
    plot('pixel',[1,2].map(k=>row.points.map(p=>p[k]*100)),{xValues:row.points.map(p=>p[0]),xLabel:'片段时间 (s)',x0:row.span[0],xMax:row.span[1],cursor:0,yLabel:'图像占比 (%)',colors:[inks[1],inks[2]],legendNames:['X / 宽','Y / 高']});
    $('pixel').onclick=event=>{
      if(!v.readyState)return;
      const rect=$('pixel').getBoundingClientRect();
      const frac=Math.max(0,Math.min(1,((event.clientX-rect.left)*630/rect.width-72)/532));
      v.currentTime=row.span[0]+frac*(row.span[1]-row.span[0]);
    }
  }
  const proxy=row.span?`<p><strong>候选区间</strong>　片段 ${sec(row.span[0])}–${sec(row.span[1])}　<button id="wr-jump">跳到起点</button></p>`:'';
  const safeLink=/^https?:\/\//i.test(row.url)?`<a href="${escape(row.url)}" target="_blank" rel="noreferrer">查看来源 ↗</a>`:'';
  $('evidence').innerHTML=`<div class="wr-code">${escape(row.id)}</div><h3>${escape(row.title)}</h3>
    <div class="caption">原片 ${sec(row.start)}–${sec(row.end)}　·　${escape(row.process)}　${safeLink}</div>
    <div class="wr-copy"><b>操作描述</b><p>${escape(row.caption)}</p></div>
    <div class="caption">${escape(row.observation)}</div>
    <div class="wr-meta"><div>亮点覆盖率 <b>${fmt(row.confidence*100,1)}%</b></div><div>图文用途 <b>${({train:'辅助训练',val:'留出评估'})[row.text_split]||'仅存档'}</b></div></div>
    <p>${escape(row.quality==='partial'?'全段未通过，仅截取连续局部。'+row.reason:row.reason)}</p>${proxy}`;
  if($('jump'))$('jump').onclick=()=>{if(v.readyState)v.currentTime=row.span[0]};
  overlay();
}
function bindPlayer(){
  if(!$('video'))return;
  const v=$('video');
  v.onloadedmetadata=v.ontimeupdate=v.onseeked=$('draw').onchange=overlay;
  v.onerror=()=>{if (v.hasAttribute('src')){$('videoerror').textContent='视频读取失败，请检查媒体目录或网络';$('videoerror').hidden=false}};
  v.onplay=()=>{const tick=()=>{if(v.paused||!v.isConnected)return;overlay();requestAnimationFrame(tick)};tick()};
  observer=new ResizeObserver(overlay);
  observer.observe(v);
  const filter=()=>{
    sourceFilter=$('find').value;pickFilter=$('quality').value;
    const q=sourceFilter.trim().toLowerCase();
    const rows=data.archive.items.filter(r=>[r.id,r.title,r.caption,r.process].join(' ').toLowerCase().includes(q));
    const gas=r=>/GMAW|MAG|MIG|气保焊/i.test(r.process);
    currentRows=rows.filter(r=>pickFilter==='all'||(pickFilter==='proxy'?['whole','partial'].includes(r.quality):pickFilter==='gas'?gas(r):r.quality===pickFilter||r.text_split===pickFilter));
    const id=(currentRows.find(r=>r.id===clipId)||currentRows.find(r=>gas(r)&&r.quality==='whole')||currentRows.find(r=>r.points)||currentRows[0])?.id;
    $('clip').innerHTML=options(currentRows.map(r=>[r.id,r.id.slice(8)+'  ·  '+r.caption]),id);
    $('count').textContent=`${currentRows.length} / ${data.archive.segments} 段`;
    $('prev').disabled=$('next').disabled=currentRows.length<2;
    selectClip($('clip').selectedIndex);
  };
  $('clip').onchange=e=>selectClip(e.target.selectedIndex);
  $('prev').onclick=()=>selectClip(($('clip').selectedIndex+currentRows.length-1)%currentRows.length);
  $('next').onclick=()=>selectClip(($('clip').selectedIndex+1)%currentRows.length);
  $('find').oninput=$('quality').onchange=filter;filter();
}

function scenePicker(){
  const choices=data.items.map(r=>[r.id,shape[r.geometry]+' · '+(r.side==='A'?'A 基准':'B 变化')+' · '+r.id]);
  return `<div class="wr-select wr-row"><div>${badge(label(),isSim())}　<b>留出样例</b>　<small>${data.items.length/2} 对 · 仅用于评估</small></div>
  <div class="row"><select id="wr-case" aria-label="留出示范">${options(choices,scene?.id||data.items.find(r=>r.side==='B').id)}</select>
  <button id="wr-swap">切换 A / B</button>${download('curves','轨迹 CSV')}</div></div><div id="wr-screen" aria-live="polite"></div>`;
}
async function loadScene(id) {
  const seq=++requestNo;
  pause();
  $('screen').textContent='读取轨迹…';
  try{
    if(!cache.has(id))cache.set(id,await json(src('scene',id)));
    if(seq!==requestNo)return;
    scene=cache.get(id);
    const pair=data.items.find(r=>r.pair===scene.pair&&r.id!==scene.id);
    if(!cache.has(pair.id))cache.set(pair.id,await json(src('scene',pair.id)));
    if(seq!==requestNo)return;
    if(pane===0)showRelation(cache.get(scene.relation.clips[0]),cache.get(scene.relation.clips[1]));
    else if(pane===1)showPrediction();
    else showReplay();
  }catch(error){if(seq===requestNo)$('screen').textContent=error.message;console.error(error)}
}
function showRelation(a,b){
  const r=scene.relation, g=scene.graph;
  const rows=data.feature_names.map((name,j)=>[escape(name),fmt(r.A[j],5),fmt(r.B[j],5),fmt(r.delta[j],5)]);
  const timeline=scene.events.map((ev,i)=>`<div style="flex:${ev.end-ev.start}">${['变化前','作用段','变化后'][i]}<small>${fmt(ev.start,1)}–${fmt(ev.end,1)} s</small></div>`).join('');
  const trace=name=>name.series.demo.q.map(p=>p[1]*name.seam_mm);
  const selected=scene.side==='A'?'基准':'局部变化';
  $('screen').innerHTML=`<div class="wr-two">
  ${box('示范差分　'+badge(shape[scene.geometry]+' · '+selected),`
  <div class="wr-phases">${timeline}</div>
  <div id="wr-pairplot" class="wr-chart"></div>
  <div class="caption">按各自时长归一化。阴影标示当前示范的作用区间。A、B 属于同一${isSim()?'仿真操作者':'焊工'}。</div>
  <div class="wr-relation">${[shape[scene.geometry]+'接头',cond[b.condition],'作用段','动作调整','特征差分'].map((text,i)=>`<div><small>${['对象','条件','阶段','动作','经验'][i]}</small><b>${escape(text)}</b></div>`).join('<span>→</span>')}</div>
  <p>${escape(b.description)}${b.reason?'　'+escape(b.reason):''}</p>`,dlPlot('pairplot'))}
  ${box('局部动作如何变化',table(['特征','变化 A','变化 B','B − A'],rows)+`
  <div class="note">每条示范以作用段减去前后两段均值，再做 B − A。位移以焊缝长度 L 归一化，时间按整段时长 T 归一化，角度单位为 rad。</div>
  <div class="caption">推进为 L/T，频率为每段的相对周期数。停留比例和频率是估计值。${isSim()?'仿真差分只检验方法流程，尚无焊工审核的成对证据。':''}</div>`,badge('7 项动作特征'))}
  </div>
  <details class="wr-detail"><summary>展开图结构和训练来源 · ${g.nodes.length} 个节点 · ${g.edges.length} 条有向关系</summary>
  <p>本例的输入先验取自 ${g.count} 对训练示范，来源 ${escape(g.sources.join('、'))}。上表的留出差分只在评估时计算。</p>
  ${table(['特征节点','先验变化','支持度','单位'],data.features.map((k,j)=>[escape(data.feature_names[j]),g.support[j]?fmt(g.delta[j],6):'缺测',fmt(g.support[j],3),escape(data.ontology.units[k])]))}
  <p class="caption">支持度由训练证据数量和离散程度计算，不能解释为成功概率。</p></details>`;
  const ev=scene.events[1], total=scene.series.demo.duration;
  plot('pairplot',[trace(a),trace(b)],{area:[(ev.start-scene.events[0].start)/total,(ev.end-scene.events[0].start)/total],
    xLabel:'归一化时间 (%)',x0:0,xMax:100,yLabel:'横向偏移 (mm)',colors:[inks[1],inks[3]],legendNames:['A 基准','B 变化']});
}
function training(){
  const m=data.model,h=m.selected;
  const nll=m.initial_caption_nll!=null;
  const terms=[['模型',escape(m.backend)],['可训练参数',m.trainable.toLocaleString('zh-CN')],
    ['训练总步数',data.history.trajectory.at(-1).steps],['选中模型','第 '+h.epoch+' 轮'],['训练耗时',clock(m.seconds)]];
  const explain=m.base_sha256?'工件图像和指令进入 Fast-RUA，关系图压缩为 4 个向量，在第 28 个语言块注入。LoRA 更新第 28、32 个块的注意力投影，动作头输出 32 组系数和总时长。':'此快照使用独立轨迹网络。没有加载 Fast-RUA 权重。';
  return `<div class="wr-steps">${terms.map(([a,b])=>metric(a,b,'')).join('')}</div>
   <div class="note">${explain} 训练使用成对差分监督，推理时只读训练库先验和工件信息。${nll?'真实视频以三帧拼图和文字作为辅助监督。':''}</div>
   <div class="wr-two">
    ${box('轨迹学习曲线',`<div id="wr-loss" class="wr-chart"></div><div class="caption">虚线为验证集选中的轮次。按平面误差加 0.01 倍特征误差选模。</div>`,`<select id="wr-curve" aria-label="训练指标"><option value="ade">验证集平面误差</option><option value="train">训练轨迹损失</option><option value="experience">经验差分损失</option><option value="feature">验证集特征误差</option><option value="time">验证集时长误差</option></select>${dlPlot('loss')}`)}
    ${box(nll?'真实视频描述学习':'动作经验学习',`<div id="wr-caption" class="wr-chart"></div><div class="caption">${nll?'选中轮次的留出描述损失从 '+fmt(m.initial_caption_nll,3)+' 降至 '+fmt(h.caption_val,3)+'。此项衡量文字预测。':'验证集的七项动作特征按各自尺度归一化。'}</div>`,dlPlot('caption'))}
   </div>`
}
function bindTraining(){
  const hist=data.history.trajectory;
  const select=data.model.selected.epoch-1;
  const fns={
    ade:['ADE / L',r=>r.validation.ade],
    train:['轨迹损失',r=>r.trajectory],
    experience:['经验差分损失',r=>r.experience],
    feature:['特征 MAE',r=>r.validation.feature_mae],
    time:['时长 MAE (s)',r=>r.validation.time_mae]};
  $('curve').onchange=()=>{
    const [title,fn]=fns[$('curve').value];
    plot('loss',[hist.map(fn)],{yLabel:title,focus:select,colors:[inks[1]]});
  };
  $('curve').onchange();
  if(data.model.initial_caption_nll!=null)plot('caption',[hist.map(h=>h.caption),hist.map(h=>h.caption_val)],
    {yLabel:'平均词元损失',colors:[inks[3],inks[2]],legendNames:['训练','留出']});
  else plot('caption',[hist.map(h=>h.validation.feature_mae)],{yLabel:'特征 MAE',focus:select,colors:[inks[3]]});
}
function comparison(){
  const ids=['standalone','reference','baseline','corrected'].filter(k=>data.metrics[k]);
  const labels={standalone:'独立轨迹网络',reference:data.model.base_sha256?'Fast-RUA 动作头':'模型参考',baseline:'未补偿执行',corrected:'残差补偿执行'};
  return box('相对'+label()+'的留出误差',table(['方法','局部 ADE (mm)','P95 (mm)','特征 MAE','成对差分 MAE'],ids.map(k=>{
    const d=data.metrics[k];return [labels[k],fmt(d.local_ade_mm,4),fmt(d.local_p95_mm,4),fmt(d.feature_mae,5),fmt(d.pair_mae,5)];
  }))+`<div class="caption">同一留出组 ${data.heldout/2} 对、${data.heldout} 条轨迹。局部位置误差按推进、横向、高度三维计算，时长单独评估。后两列均已按特征尺度归一化。越小越好。</div>`,download('results','JSON'))
}
function channelPlot(){
  const ind=Number($('channel').value);selectedCh=ind;
  const qs=series.slice(0,pane===1?2:4).map(k=>scene.series[k].q.map(row=>row[ind]==null?null:row[ind]*(ind<3?scene.seam_mm:180/Math.PI)));
  plot('channelplot',qs,{x0:0,xMax:100,xLabel:'归一化时间 (%)',yLabel:['推进 (mm)','横向 (mm)','高度 (mm)','工作角 (°)','前进角 (°)'][ind],cursor:pane===2?frame:null});
}
function channel(){
  return box('轨迹通道',`<div id="wr-channelplot" class="wr-chart"></div>${legend(names().slice(0,pane===1?2:4))}`,`<select id="wr-channel" aria-label="动作通道">${options(['推进','横向','高度','工作角','前进角'].map((k,i)=>[i,k]),selectedCh)}</select>${dlPlot('channelplot')}`);
}
function showPrediction(){
  const m=data.model;
  $('screen').innerHTML=`<div class="wr-two">${channel()}${box('单条轨迹对照',`<div id="wr-err" class="wr-chart"></div>
  <div class="caption">示范 ${fmt(scene.series.demo.duration)} s　模型 ${fmt(scene.series.reference.duration)} s　样例三维平均误差 ${fmt(mean(scene.errors_mm.reference),4)} mm</div>`,dlPlot('err'))}</div>
  ${comparison()}
  <details class="wr-detail"><summary>查看基座、数据、权重版本</summary>
  ${table(['项目','记录'],[['动作监督',label()],['低秩适配',m.lora_rank?'LoRA r = '+m.lora_rank+' · '+(m.nf4?'NF4':'BF16'):'未加载'],
    ['训练种子',m.seed],['基座 SHA-256',escape(m.base_sha256||'独立网络')],['示范 SHA-256',escape(m.data_sha256)],['图文 SHA-256',escape(m.caption_sha256||'未使用')]])}</details>`;
  $('channel').onchange=channelPlot;channelPlot();
  plot('err',[scene.errors_mm.reference],{x0:0,xMax:100,xLabel:'归一化时间 (%)',yLabel:'局部位置偏差 (mm)',colors:[inks[2]]});
}

function projection(){
  const el=$('space');
  if(!el||!scene)return;
  const w=720,h=350,L=scene.seam_mm,zTop=Math.ceil(L*.1);
  const a=Math.cos(azimuth),b=Math.sin(azimuth),c=Math.cos(elevation),d=Math.sin(elevation);
  const iso=([x,y,z])=>[x*a-y*b,(x*b+y*a)*d-z*c*zScale];
  const x0=L*.55,y0=L*(scene.geometry==='straight'?.14:scene.geometry==='diagonal'?.36:.2);
  const vertices=[-x0,x0].flatMap(x=>[-y0,y0].flatMap(y=>[0,zTop].map(z=>iso([x,y,z]))));
  const maxX=Math.max(...vertices.map(t=>Math.abs(t[0]))),minY=Math.min(...vertices.map(t=>t[1])),maxY=Math.max(...vertices.map(t=>t[1]));
  const sc=Math.min((w-110)/(maxX*2),(h-96)/(maxY-minY||1));
  const p=point=>{const [x,y]=iso(point);return [w/2+x*sc,h/2+(y-(minY+maxY)/2)*sc]};
  const draw=(points,color,width=1,dash='',fill='none')=>`<path d="M${points.map(pt=>p(pt).map(v=>v.toFixed(2)).join(',')).join('L')}" fill="${fill}" stroke="${color}" stroke-width="${width}" stroke-dasharray="${dash}" stroke-linejoin="round" stroke-linecap="round"/>`;
  const title=(point,text,dx=0,dy=0,align='middle')=>`<text x="${p(point)[0]+dx}" y="${p(point)[1]+dy}" text-anchor="${align}" fill="#42566c">${escape(text)}</text>`;
  const A=[-x0,-y0,0],B=[x0,-y0,0],C=[x0,y0,0],D=[-x0,y0,0],E=[-x0,-y0,zTop];
  let g=`<rect width="${w}" height="${h}" fill="#fff"/>`+draw([A,B,C,D,A],'#9db3c3',1,'','#f2f7fa');
  for(let i=-4;i<=4;i++){
    const x=x0*i/5,y=y0*i/5;
    g+=draw([[x,-y0,0],[x,y0,0]],'#cedbe4',.85)+draw([[-x0,y,0],[x0,y,0]],'#cedbe4',.85);
  }
  g+=draw([E,A,B,C],'#627d93',1.25)+title(B,'X (mm)',0,-10)+title(C,'Y (mm)',0,19)+title(E,'Z (mm)',0,-10);
  g+=title([0,-y0,0],'0',0,15)+title(E,fmt(zTop,0),-8,4,'end');
  if(zScale!==1)g+=`<text x="14" y="22" fill="#92601a">Z 轴 × ${zScale}</text>`;
  g+=draw(scene.series.demo.root_mm,'#677e91',1.2,'4 4');
  const order=[2,0,1,3];
  for(const j of order){
    const key=series[j];
    if(!show.has(key))continue;
    const path=scene.series[key].xyz_mm;
    const [x,y]=p(path[frame]);
    g+=draw(path,inks[j],j===0?2.9:1.95,j===0?'7 4':'');
    g+=`<circle cx="${x}" cy="${y}" r="${j===0?5:3.8}" fill="${inks[j]}" stroke="white" stroke-width="1.1"/>`;
  }
  const tip=scene.series.corrected, pt=tip.xyz_mm[frame];
  if(show.has('corrected')&&tip.axis){
    const vector=tip.axis[frame];
    const end=pt.map((v,i)=>v+vector[i]*(zScale===1?L*.115:L*.047));
    g+=draw([pt,end],'#1d4357',3.5)+title(end,'工具轴',7,-5,'start');
  }
  g+=`<text x="${w-12}" y="22" text-anchor="end" fill="#526d81">${escape(shape[scene.geometry])} · L = ${L} mm</text>`;
  el.innerHTML=`<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="工件坐标系的三维轨迹" font-family="Arial, Microsoft YaHei, sans-serif" font-size="13">${g}</svg>`;
  $('point').textContent=pt.map(v=>fmt(v,2)).join(' / ')+' mm';
  $('position').textContent=fmt(frame*100/(tip.q.length-1),1)+'%';
  $('seek').value=frame;
  for(const name of ['channelplot','exec']){
    const line=$('cross-'+name);
    if(line)line.setAttribute('transform','translate('+(Number(line.dataset.left)+Number(line.dataset.size)*frame)+',0)');
  }
}
function methodsComparison(){
  const methods=[data.transfer,...data.comparisons];
  if(methods.length<2)return '';
  let groups=new Map();
  for(const m of methods){
    const mode=m.skill_weight===0?'无经验奖励':m.feedback==='phase'?'分阶段经验反馈':m.feedback==='end'?'仅终点经验反馈':'早期设置';
    if(!groups.has(mode))groups.set(mode,[]);
    groups.get(mode).push(m);
  }
  function stats(samples){
    const ave=mean(samples),sd=Math.sqrt(samples.reduce((s,v)=>s+(v-ave)**2,0)/Math.max(1,samples.length-1));
    return fmt(ave,6)+(samples.length>1?' ± '+fmt(sd,6):'');
  }
  return box('同预算残差策略对照',table(['经验反馈','训练种子','每次迭代数','跟踪 ADE / L','特征 MAE'],Array.from(groups,([mode,rows])=>[
    mode,rows.map(r=>r.seed).sort().join(' / '),[...new Set(rows.map(r=>r.iterations))].join(' / '),
    stats(rows.map(r=>r.after.ade)),stats(rows.map(r=>r.after.feature_mae))
  ]))+`<div class="caption">每个种子按验证回报选取策略。各组使用同一模型参考和扰动序列，显示跨训练种子的均值及样本标准差。仅反映本次局部仿真。</div>`);
}
function showReplay(){
  const rl=data.transfer, hist=data.history.transfer;
  const max=scene.series.demo.q.length-1;
  frame=Math.round(.42*max);
  const toggles=series.map((name,j)=>`<label><input type="checkbox" data-show="${name}" ${show.has(name)?'checked':''}><i style="background:${inks[j]}"></i>${names()[j]}</label>`).join('');
  const hits=scene.series.corrected.probe_hits;
  $('screen').innerHTML=`<div class="wr-two wr-main">
  ${box('工件三维轨迹',`<div class="wr-row legend">${toggles}</div>
  <div id="wr-space" tabindex="0" aria-label="拖动或按方向键旋转三维视角"></div>
  <div class="wr-row"><button id="wr-play" class="primary">播放</button><input type="range" aria-label="轨迹播放进度" id="wr-seek" min="0" max="${max}" value="${frame}" step="1"><b id="wr-position"></b></div>
  <div class="wr-row wr-info"><span>补偿后 XYZ　<b id="wr-point"></b></span><small>拖动旋转 · 图中虚线为工件中心线</small></div>`,
    `<button id="wr-home">重置视角</button><select id="wr-z" aria-label="高度显示比例">${options([[1,'等比例'],[4,'高度 × 4']],zScale)}</select>${dlPlot('space')}`)}
  <div>${channel()}${box('相对示范的执行误差',`<div id="wr-exec" class="wr-chart"></div>${legend(['未补偿','残差补偿'],inks.slice(2,4))}`,dlPlot('exec'))}</div></div>
  <div class="wr-two">
   ${box('残差 PPO · 验证曲线',`<div id="wr-rl" class="wr-chart"></div>
     <div class="caption">种子 ${rl.seed} · ${rl.iterations} 次迭代 · ${rl.episodes.toLocaleString('zh-CN')} 个训练回合。按验证回报选取第 ${rl.selected} 次策略。</div>`,
     `<select id="wr-rlmetric" aria-label="强化学习指标"><option value="reward">回报</option><option value="ade">跟踪偏差</option><option value="feature_mae">经验特征误差</option></select>${dlPlot('rl')}`)}
   ${box('相对模型参考的跟踪误差',table(['留出指标','未补偿','补偿后'],[['ADE / L',fmt(rl.before.ade,6),fmt(rl.after.ade,6)],['特征 MAE',fmt(rl.before.feature_mae,6),fmt(rl.after.feature_mae,6)]])+`
     <h3>当前样例 · 名义位置逆解</h3>${table(['平台','位置解 / 采样点','假设原点 (mm)'],Object.entries(scene.kinematics).map(([name,r])=>[escape(name),r.solved+' / '+r.samples,r.origin_mm.join(' / ')]))}
     <div class="caption">工具轴包络离散接触点 ${hits==null?'未评估':hits.length+' 个'}。只做工件几何和位置逆解，未验证整臂碰撞、关节限位、姿态或真实控制。仿真使用带时滞和偏差的局部跟踪模型。</div>`)}
  </div>${methodsComparison()}${comparison()}`;
  $('channel').onchange=channelPlot;channelPlot();
  plot('exec',[scene.errors_mm.baseline,scene.errors_mm.corrected],{yLabel:'局部偏差 (mm)',xLabel:'归一化时间 (%)',x0:0,xMax:100,colors:inks.slice(2,4),cursor:frame});
  $('rlmetric').onchange=()=>{
    let id=$('rlmetric').value;
    plot('rl',[hist.map(r=>r.validation[id])],{focus:rl.selected-1,xLabel:'策略迭代',yLabel:({reward:'验证回报',ade:'ADE / L',feature_mae:'特征 MAE'})[id],colors:[inks[3]]})
  };
  $('rlmetric').onchange();
  $('seek').oninput=e=>{pause();frame=Number(e.target.value);projection()};
  $('play').onclick=()=>{
    if(ticker){pause();return}
    if(frame>=max)frame=0;
    $('play').textContent='暂停';
    ticker=setInterval(()=>{frame++;projection();if(frame>=max)pause()},Math.max(15,scene.series.corrected.duration*1000/max));
  };
  $('home').onclick=()=>{azimuth=-.72;elevation=.68;zScale=1;$('z').value='1';projection()};
  $('z').onchange=e=>{zScale=Number(e.target.value);projection()};
  screen.querySelectorAll('[data-show]').forEach(el=>el.onchange=()=>{
    if(el.checked)show.add(el.dataset.show);
    else if(show.size===1){el.checked=true;return}
    else show.delete(el.dataset.show);
    projection();
  });
  const el=$('space');
  let drag;
  function rotate(x,y){
    azimuth+=x;elevation=Math.min(1.48,Math.max(.1,elevation+y));projection()
  }
  el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};
  el.onlostpointercapture=()=>{drag=null};
  el.onpointermove=e=>{if(!drag)return;rotate((e.clientX-drag[0])*.008,(e.clientY-drag[1])*.008);drag=[e.clientX,e.clientY]};
  el.onkeydown=e=>{const step={ArrowLeft:[-.08,0],ArrowRight:[.08,0],ArrowUp:[0,.08],ArrowDown:[0,-.08]}[e.key];if(step){e.preventDefault();rotate(...step)}};
  projection();
}
function switchTo(next){
  pause();observer?.disconnect();pane=next;
  screen.querySelectorAll('[data-pane]').forEach(el=>el.setAttribute('aria-pressed',String(Number(el.dataset.pane)===pane)));
  const c=data.collection;
  const plan=c?`<div class="note ${isSim()?'warn':''}"><b>计划采集 · 气体保护焊</b>　${c.operators} 名焊工 × ${c.geometries} 类接头 × ${c.repetitions} 次重复 × ${c.conditions} 种条件 = ${c.planned} 条示范。建议同一焊工交替完成 A、B，按焊工分组留出。${isSim()?'下方为明确标记的仿真样例。':''}</div>`:'';
  $('body').innerHTML=(pane===0?player()+plan:pane===1?training():'')+scenePicker();
  if(pane===0)bindPlayer();
  if(pane===1)bindTraining();
  $('case').onchange=e=>loadScene(e.target.value);
  $('swap').onclick=()=>{
    const r=data.items.find(x=>x.id===$('case').value);
    $('case').value=data.items.find(x=>x.pair===r.pair&&x.id!==r.id).id;
    loadScene($('case').value);
  };
  loadScene($('case').value)
}
export async function open(el){
  screen=el;
  if(data&&$('body'))return;
  el.textContent='读取已发布的研究快照…';
  data=await json('/fastrua/rl/research/methods');
  if(data.standalone)document.querySelectorAll('nav a:not([href="#methods"])').forEach(e=>e.hidden=true);
  el.innerHTML=bar();
  el.onclick=e=>{
    const btn=e.target.closest('button');
    if(!btn)return;
    if(btn.dataset.pane!=null)switchTo(Number(btn.dataset.pane));
    if(btn.dataset.save)savePlot(btn.dataset.save);
  };
  switchTo(0)
}
