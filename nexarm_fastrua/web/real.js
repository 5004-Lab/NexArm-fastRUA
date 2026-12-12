const $=s=>document.querySelector(s);
let token='',selected='',eventKey='',pictureKey='';
let controlState, statusError='', submitting=false;


function renderControls() {
 const busy=!!controlState?.job_active;
 const blocker=statusError||(selected?'查看历史记录中，请返回实时画面后执行任务':controlState?.start_blocker);
 const reason=submitting?'正在提交任务…':blocker||(!controlState?'正在读取机械臂状态…':'机械臂就绪');
 $('#run').disabled=!controlState||!!blocker||submitting;
 $('#task').disabled=busy||submitting;
 $('#stop').disabled=!busy;
 const label=$('#run-status');
 if(label.textContent!==reason)label.textContent=reason;
 label.classList.toggle('blocked',!!blocker&&!busy);
}
const clock=n=>`${String(Math.floor(n/60)).padStart(2,'0')}:${String(Math.floor(n%60)).padStart(2,'0')}`;
const media=p=>'/fastrua/api/real/media?path='+encodeURIComponent(p);
async function api(path,body){const r=await fetch('/fastrua/api/'+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Sim-Key':token},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw Error(d.error||`HTTP ${r.status}`);return d;}
function error(s){$('#error').hidden=!s;$('#error').textContent=s||'';}
function showAnalysis(frame){
 $('#analysis-image').src=media(frame.path);
 $('#analysis-image').hidden=false;
 $('#analysis-empty').hidden=true;
 $('#analysis-caption').textContent=frame.label||frame.camera;
}
function clearAnalysis(){
 $('#analysis-image').removeAttribute('src');
 $('#analysis-image').hidden=true;
 $('#analysis-caption').textContent='';
 $('#analysis-empty').hidden=false;
 $('#frame-info').textContent='';
}

const player=$('#player');
const stages=['初始化','决策','感知','执行','结果'];
const colors=['#acb9cd','#c2abff','#71d9ce','#83caff','#92dfad'];
const states={running:'执行中', completed:'已结束',failed:'执行中断',stopped:'已停止',interrupted:'进程已中断',manual:'手动记录',idle:'等待任务'};
const videoURL=(id,view)=>'/fastrua/api/real/video?'+new URLSearchParams({id,view});
const zipURL=id=>'/fastrua/api/real/archive?id='+encodeURIComponent(id);
const dateOf=r=>new Date(r.started_at*1000).toLocaleString('sv-SE',{hour12:false});
const hasMovie=r=>r.video?.views?.length>0;
let videoKey='', stillFrame=null, playTime=0;

function currentStep(steps,seconds) {
 return steps?.findLast(step=>step.t<=seconds);
}

function showCode(code) {
 const box=$('#hud-code');
 box.replaceChildren();
 for(const part of code.split(/("[^"\n]*"|'[^'\n]*'|\b\d+\.?\d*\b)/g)){
   if(/^["'\d]/.test(part)){
     const span=document.createElement('span');
     span.textContent=part;
     box.append(span);
   }else box.append(part);
 }
}

function showStep(s,seconds,finished=false){
 const step=currentStep(s.steps,finished?Infinity:seconds);
 const time=clock(seconds);
 $('#hud-time').textContent=time;
 $('#elapsed').textContent=time;
 const key=JSON.stringify([s.id,s.state,step,s.notes]);
 if(eventKey===key)return;
 eventKey=key;
 const stage=stages.indexOf(step?.stage||'初始化');
 $('.process').style.setProperty('--stage',step?.bad?'#ff988a':colors[stage]);
 document.querySelectorAll('.stage-tabs span').forEach((el,i)=>{
   if(i===stage)el.setAttribute('aria-current','step');
   else el.removeAttribute('aria-current');
 });
 $('#turn-count').textContent='轮次 '+(step?.turn||0);
 $('#hud-turn').textContent='TURN '+String(step?.turn||0).padStart(2,'0');
 $('#step-title').textContent=step?.title||(s.id?'正在初始化':'等待任务');
 $('#step-en').textContent=step?.english||(s.id?'Initializing the run':'Waiting for a task');
 $('#step-note').textContent=step?.text||'';
 $('#step-reply').hidden=!step?.reply;
 $('#python').hidden=!step?.code;
 $('#output').hidden=!step?.output;
 showCode(step?.code||'');
 $('#hud-output').textContent=step?.output||'';
 $('.process-body').scrollTop=0;
}

function syncVideo(seconds=player.currentTime){
 const s=controlState;
 if(!selected||!s||selected!==s.id||player.hidden||!videoKey)return;
 playTime=seconds||0;
 showStep(s,playTime,player.ended && s.video?.state==='ready');
}
player.ontimeupdate=player.onseeked=player.onloadedmetadata=player.onended=()=>syncVideo();
player.onplaying=()=>{
 if(!player.requestVideoFrameCallback)return;
 const key=videoKey;
 function frame(_,meta){
   if(key!==videoKey||player.paused)return;
   syncVideo(meta.mediaTime);
   player.requestVideoFrameCallback(frame);
 }
 player.requestVideoFrameCallback(frame);
};
player.onerror=()=>{
 if(selected&&videoKey)$('#frame-info').textContent='浏览器无法播放该录像，可通过导出 MP4 查看。';
};

function releasePlayer(){
 if(videoKey){
   videoKey='';
   player.pause();
   player.removeAttribute('src');
   player.load();
 }
 playTime=0;
 stillFrame=null;
}
function showStill(picture){
 const image=$('#still-image');
 image.hidden=!picture;
 if(picture)image.src=media(picture.path);
 else image.removeAttribute('src');
 $('#still-label').textContent=picture?'观测快照 · '+clock(picture.t||0)+' · '+(picture.label||picture.camera):'此记录没有录像或快照';
 stillFrame=picture;
}

function renderStage(s){
 const past=!!selected;
 $('.camera-wall').hidden=past;
 $('.playback').hidden=!past;
 $('#back-live').hidden=!past;
 $('#view-title').textContent=past?(hasMovie(s)?'录像回放':'历史记录'):'真机画面';
 $('#job-label').textContent=s.id?[dateOf(s),s.title||s.id,states[s.state]].join(' · '):'尚未启动';
 $('#instruction').textContent=s.task||$('#task').value.trim()||'等待输入任务';
 $('#instruction').title=$('#instruction').textContent;
 if(!past){
   renderCameras(s.cameras);
   const elapsed=s.started_at?Math.max(0,(s.finished_at||Date.now()/1000)-s.started_at):0;
   showStep(s,elapsed,true);
   return;
 }
 const movie=hasMovie(s);
 player.hidden=!movie;
 $('#still').hidden=movie;
 if(movie){
   const view=s.video.views.includes('all')?'all':s.video.views[0];
   const url=videoURL(s.id,view)+'&play=1';
   if(videoKey!==url){
     releasePlayer();
     videoKey=url;
     player.src=url;
     player.play().catch(()=>{});
   }
   syncVideo(playTime);
 }else{
   if(!stillFrame)showStill(s.pictures?.at(-1));
   showStep(s,stillFrame?.t||s.steps?.at(-1)?.t||0,!stillFrame);
 }
}

function gallery(s){
 const pictures=s.pictures||[],sig=[s.id,...pictures.map(p=>p.path)].join('|');
 if(pictureKey===sig)return;
 pictureKey=sig;
 $('#picture-count').textContent=pictures.length+' 张';
 $('#gallery').replaceChildren(...pictures.map(p=>{
   const button=document.createElement('button'),im=document.createElement('img'),label=document.createElement('small');
   im.src=media(p.path);
   im.loading='lazy';
   label.textContent=p.label||p.camera;
   button.title=label.textContent;
   button.append(im,label);
   button.onclick=()=>{
     if(selected&&videoKey){
       player.pause();
       player.currentTime=p.t||0;
     }else if(selected){
       showStill(p);
       showStep(s,p.t||0);
     }else if(s.state!=='running'){
       selectRun(s.id,p);
     }else window.open(media(p.path),'_blank','noopener');
   };
   return button;
 }));
 if(!selected){
   if(pictures.length)showAnalysis(pictures.at(-1));
   else clearAnalysis();
 }
}

const videoView=$('#video-view'),videoLink=$('#video-download'),videoState=$('#video-state');
function renderVideo(s){
 const state=s.video?.state||(s.id?'missing':'idle'),views=[...(s.video?.views||[])];
 if(views.includes('all'))views.unshift('report');
 const ready=!!s.id&&['ready','partial'].includes(state)&&views.length>0;
 const label={
   idle:'任务自动录像',missing:'本次无录像',recording:'录制中',finalizing:'正在生成视频',
   error:'录像不可用',partial:'部分时段已录制',ready:views.length===6?'5 fps': '部分视角无画面'
 }[state]||'录像不可用';
 if(videoState.textContent!==label)videoState.textContent=label;
 videoState.dataset.state=state;
 videoState.title='随任务自动录制。深度图为伪彩视频，SAM3 画面随模型观测更新。';
 videoView.disabled=!ready;
 for(const option of videoView.options)option.disabled=ready&&!views.includes(option.value);
 if(ready&&!views.includes(videoView.value))videoView.value=views[0];
 videoLink.setAttribute('aria-disabled',String(!ready));
 if(ready){
   videoLink.href=videoURL(s.id,videoView.value);
   videoLink.download='Fast-RUA-'+s.id+'-'+videoView.value+'.mp4';
   videoLink.title='下载所选运行记录的'+videoView.selectedOptions[0].textContent+'视频';
 }else{
   videoLink.removeAttribute('href');
   videoLink.title=label;
 }
}
videoView.onchange=()=>renderVideo(controlState||{});

// The gateway ends an MJPEG response when a camera goes away. Reopen it
// on recovery using the existing status poll, without restarting healthy feeds.
function cameraTile(image, status, name) {
 const empty=image.nextElementSibling || document.createElement('div');
 if (!image.nextElementSibling) {
   empty.className='placeholder';
   image.after(empty);
 }
 let source='', started=0, retryAt=0;
 function placeholder(label, message) {
   image.hidden=true;
   empty.hidden=false;
   empty.textContent=message;
   status.textContent=label;
 }
 function disconnect() {
   source='';
   image.removeAttribute('src');
 }
 function retry() {
   if (!source) return;
   disconnect();
   retryAt=Date.now()+1500;
   placeholder('重连中', name+'画面中断，正在重连…');
 }
 image.onerror=retry;
 placeholder('连接中','正在读取相机状态…');
 return (view, label) => {
   const now=Date.now();
   if (!view) {
     if (source) disconnect();
     retryAt=0;
     placeholder('未连接',name+'未连接，等待设备上线');
     return;
   }
   if (now<retryAt) return;
   if (view!==source) {
     source=view;
     started=now;
     placeholder('连接中','正在连接'+name+'…');
     image.src='/fastrua/api/real/camera?view='+view;
   } else if (image.naturalWidth) {
     image.hidden=false;
     empty.hidden=true;
     status.textContent=label;
   } else if (now-started>8000) {
     retry();
   }
 };
}
const showExternal=cameraTile($('#main-camera'),$('#external-status'),'外部相机');
const showDepth=cameraTile($('#pip-camera'),$('#d405-status'),'深度相机');
const showWrist=cameraTile($('#wrist-camera'),$('#wrist-status'),'腕部相机');

function renderCameras(cameras) {
 const live=key=>cameras?.[key]?.status==='live';
 showExternal(live('external') && 'external','实时');
 showDepth(live('depth') && 'depth','实时深度');
 const usb=live('wrist');
 showWrist(usb?'wrist':live('realsense_rgb') && 'head',usb?'USB RGB':'D405 RGB');
}

function render(s){
 const r=s.robot||{};
 $('#connection').textContent=r.connected?'已连接 · '+Number(r.voltage||0).toFixed(2)+' V':'机械臂未连接';
 $('#connection').style.color=r.connected?'#277348':'#b76744';
 $('#pose').textContent='TCP '+(r.connected&&r.tcp?r.tcp.map(x=>Number(x).toFixed(0)).join(' / '):'—')+' mm';
 const tool=r.tool_pose;
 $('#tool-pose').textContent=tool?.rpy_deg?'R / P / Y '+tool.rpy_deg.map(v=>v.toFixed(1)).join(' / ')+'°':'R / P / Y —';
 $('#tool-offset').textContent=tool?'工具点 '+tool.tool_frame+'  '+tool.offset_mm.join(' / ')+' mm':'工具点 —';
 for(const id of ['#pose','#tool-pose','#tool-offset'])$(id).hidden=!!selected;
 $('#status-dot').className='dot'+(s.state==='running'?' running':s.state==='failed'?' failed':'');
 $('#status').textContent=(selected?'历史记录 · ':'')+(s.state==='running'?s.steps?.at(-1)?.title||'执行中':states[s.state]||s.state);
 renderVideo(s);
 renderStage(s);
 gallery(s);
 if($('#log').textContent!==s.log)$('#log').textContent=s.log||s.notes||'暂无日志';
 $('#download').hidden=!s.id;
 if(s.id)$('#download').href=zipURL(s.id);
}
let timer,requestSeq=0;
async function refresh(picture){
 clearTimeout(timer);
 const seq=++requestSeq,run=selected;
 try {
   const s=await api('real/status'+(run?'?id='+encodeURIComponent(run):''));
   if(seq!==requestSeq||run!==selected||submitting)return;
   if(controlState?.id!==s.id||controlState?.state!==s.state||controlState?.video?.state!==s.video?.state)
     history().catch(e=>error(e.message));
   controlState=s;
   statusError='';
   render(s);
   if(picture&&selected){
     if(videoKey){player.pause();player.currentTime=picture.t||0;}
     else{showStill(picture);showStep(s,picture.t||0);}
   }
 } catch(e) {
   if(seq!==requestSeq)return;
   if(!selected)renderCameras(null);
   statusError='读取状态失败 · '+e.message;
   if(selected)history().catch(()=>{});
 } finally {
   if(seq===requestSeq){
     renderControls();
     timer=setTimeout(refresh,selected?1800:400);
   }
 }
}

let records=[], recordsKey='', editing=null, historySeq=0;
const library=$('#records'),editor=$('#editor');
const locked=r=>r.state==='running'||['recording','finalizing'].includes(r.video?.state);
function selectRun(id,picture){
 const r=records.find(row=>row.id===id);
 selected=r?.state==='running'?'':id;
 $('#history').value=selected;
 releasePlayer();
 renderCameras(null);
 clearAnalysis();
 pictureKey=eventKey='';
 $('#frame-info').textContent='';
 renderVideo({});
 error('');
 refresh(picture);
}
function recordButton(label,action,disabled=false){
 const button=document.createElement('button');
 button.type='button';
 button.textContent=label;
 button.disabled=disabled;
 button.onclick=action;
 return button;
}
function recordLink(label,url){
 const a=document.createElement('a');
 a.textContent=label;
 a.href=url;
 a.download='';
 return a;
}
const checkedIds=new Set();
let trash={count:0},batchBusy=false;
function batchMessage(text='',bad=false){
 const node=$('#batch-message');
 node.hidden=!text;
 node.classList.toggle('bad',bad);
 node.textContent=text;
}
function updateSelection(){
 const boxes=library.querySelectorAll('.record-check:not(:disabled)');
 const count=checkedIds.size;
 const all=$('#check-all');
 all.disabled=!boxes.length||batchBusy;
 all.checked=!!count&&count===boxes.length;
 all.indeterminate=count>0&&!all.checked;
 $('#selected-count').textContent='已选 '+count+' 条';
 for(const id of ['#clear-selection','#batch-delete','#batch-export'])$(id).disabled=!count||batchBusy;
 $('#empty-trash').disabled=!trash.count||batchBusy;
 $('#empty-trash').textContent='清空回收目录 ('+trash.count+')';
}
function setVisibleSelection(value){
 checkedIds.clear();
 for(const box of library.querySelectorAll('.record-check:not(:disabled)')){
   box.checked=value;
   if(value)checkedIds.add(box.value);
 }
 updateSelection();
}
$('#check-all').onchange=e=>setVisibleSelection(e.target.checked);
$('#clear-selection').onclick=()=>setVisibleSelection(false);
async function batchOperation(action){
 if(batchBusy)return;
 const ids=[...checkedIds];
 const clearing=action==='empty_trash',exporting=action==='prepare_export';
 if(clearing){
   if(!trash.count||!confirm('将永久删除回收目录中的全部 '+trash.count+' 条记录及关联录像。此操作无法撤销，确定清空？'))return;
 }else{
   if(!ids.length)return;
   if(!exporting&&!confirm('确定将选中的 '+ids.length+' 条记录及关联录像移入回收目录？'))return;
 }
 batchBusy=true;
 updateSelection();
 batchMessage(exporting?'正在准备导出…':'正在处理…');
 const video=$('#batch-format').value;
 try{
   const result=await api('real/records',clearing?{action,stamp:trash.stamp}:{action,ids,video});
   if(exporting){
     const link=recordLink('下载 ZIP','/fastrua/api/real/archive?batch='+encodeURIComponent(result.batch));
     document.body.append(link);
     link.click();
     link.remove();
     const missing=video==='none'?0:records.filter(r=>ids.includes(r.id)&&!r.video?.views?.includes('all')).length;
     batchMessage('正在打包 '+ids.length+' 条记录，完成后浏览器将下载 ZIP。'+
       (missing?missing+' 条无四视角录像，仅导出记录。':'')+
       (video==='report'?'合成执行过程视频可能需要几分钟。':''));
   }else{
     if(!clearing){
       for(const id of result.deleted)checkedIds.delete(id);
       if(ids.includes(selected||controlState?.id))selectRun('');
     }
     await history();
     batchMessage(clearing?'已永久删除 '+result.removed+' 条回收记录。':'已将 '+result.deleted.length+' 条记录移入回收目录。');
   }
 }catch(e){
   batchMessage(e.message,true);
   await history().catch(()=>{});
 }finally{
   batchBusy=false;
   updateSelection();
 }
}
$('#batch-delete').onclick=()=>batchOperation('batch_delete');
$('#batch-export').onclick=()=>batchOperation('prepare_export');
$('#empty-trash').onclick=()=>batchOperation('empty_trash');
library.onclose=()=>{checkedIds.clear();batchMessage();};
function displayRecords(){
 const term=$('#search').value.trim().toLowerCase(),filter=$('#filter').value;
 const rows=records.filter(r=>{
   const state=r.state==='interrupted'?'failed':r.state;
   return (!filter||(filter==='video'?hasMovie(r):filter===state))&&
     [r.title,r.notes,r.task,r.id,dateOf(r)].join(' ').toLowerCase().includes(term);
 });
 $('#record-count').textContent=rows.length+' / '+records.length+' 条';
 const list=$('#record-list');
 const selectable=new Set(rows.filter(r=>!locked(r)).map(r=>r.id));
 for(const id of checkedIds)if(!selectable.has(id))checkedIds.delete(id);
 list.replaceChildren(...rows.map(r=>{
   const row=document.createElement('article'),info=document.createElement('div'),tools=document.createElement('div');
   row.className='record-row';
   info.className='record-info';
   tools.className='record-actions';
   const title=document.createElement('b');
   title.textContent=r.title||r.task||r.id;
   info.append(title);
   for(const line of [r.title&&r.task,r.notes,[dateOf(r),states[r.state]||r.state,r.id].join(' · ')]){
     if(!line)continue;
     const p=document.createElement('p');
     p.textContent=line;
     info.append(p);
   }
   const view=recordButton(hasMovie(r)?'回放':'查看',()=>{library.close();selectRun(r.id);});
   view.className='primary';
   tools.append(view,recordButton('编辑',()=>openEditor(r),locked(r)),recordLink('导出 ZIP',zipURL(r.id)));
   if(hasMovie(r)){
     const v=r.video.views.includes('all')?'report':r.video.views[0];
     tools.append(recordLink('MP4',videoURL(r.id,v)));
   }
   const remove=recordButton('删除',async()=>{
     if(!confirm('确认删除这条记录及关联录像？将移入服务器回收目录。\n'+dateOf(r)+' · '+(r.title||r.task)))return;
     remove.disabled=true;
     try{
       await api('real/records',{action:'delete',id:r.id});
       if(selected===r.id||(!selected&&controlState?.id===r.id))selectRun('');
       await history();
     }catch(e){alert(e.message);remove.disabled=false;}
   },locked(r));
   remove.className='stop';
   tools.append(remove);
   const check=document.createElement('input');
   check.className='record-check';
   check.type='checkbox';
   check.value=r.id;
   check.checked=checkedIds.has(r.id);
   check.disabled=locked(r);
   check.setAttribute('aria-label','选择 '+title.textContent+' '+dateOf(r));
   if(check.disabled)check.title='执行或录制完成后可选择';
   check.onchange=()=>{
     if(check.checked)checkedIds.add(r.id);
     else checkedIds.delete(r.id);
     updateSelection();
   };
   row.append(check,info,tools);
   return row;
 }));
 if(!rows.length)list.textContent='没有符合条件的记录';
 updateSelection();
}
async function history(){
 const seq=++historySeq;
 const {runs,trash:bin}=await api('real/runs');
 if(seq!==historySeq)return;
 trash=bin||{count:0};
 const signature=JSON.stringify([runs,trash.stamp]);
 if(signature===recordsKey)return;
 recordsKey=signature;
 records=runs;
 $('#history').replaceChildren(new Option('当前任务',''),...runs.map(r=>
   new Option(dateOf(r).slice(5)+' · '+(states[r.state]||r.state)+' · '+(r.title||r.task||r.id),r.id)));
 if(selected&&!runs.some(r=>r.id===selected))selectRun('');
 $('#history').value=selected;
 if(library.open)displayRecords();
}
function openEditor(r){
 editing=r;
 $('#edit-title').textContent=r?'编辑记录':'新增手动记录';
 $('#name').value=r?.title||'';
 $('#record-task').value=r?.task||'';
 $('#record-task').readOnly=!!r&&r.state!=='manual';
 $('#notes').value=r?.notes||'';
 $('#edit-error').textContent='';
 $('#edit-hint').textContent=$('#record-task').readOnly?'原始执行指令和录像保持不变。':'仅保存文字记录，不会启动机械臂。';
 editor.showModal();
}
$('#edit-form').onsubmit=async e=>{
 e.preventDefault();
 const body={action:editing?'edit':'create',id:editing?.id,title:$('#name').value,notes:$('#notes').value};
 if(!$('#record-task').readOnly)body.task=$('#record-task').value;
 $('#edit-save').disabled=true;
 try{
   await api('real/records',body);
   editor.close();
   $('#search').value=$('#filter').value='';
   await history();
   displayRecords();
   refresh();
 }catch(err){
   if(editor.open)$('#edit-error').textContent=err.message;
   else alert(err.message);
 }finally{$('#edit-save').disabled=false;}
};
$('#edit-cancel').onclick=()=>editor.close();
$('#new-record').onclick=()=>openEditor(null);
$('#close-records').onclick=()=>library.close();
$('#search').oninput=$('#filter').onchange=()=>{batchMessage();displayRecords();};
$('#manage').onclick=()=>{
 displayRecords();
 library.showModal();
 history().catch(e=>alert(e.message));
};
$('#history').onchange=()=>selectRun($('#history').value);
$('#back-live').onclick=()=>selectRun('');

let taskPreview=null;
const draft=new URLSearchParams(location.search).get('task');
if(draft) $('#task').value=draft.slice(0,800);
$('#task').oninput=()=>{ taskPreview=null; $('#plan-view').hidden=true; };
$('#templates').onchange=e=>{
 if(e.target.value){ $('#task').value=e.target.value; $('#task').oninput(); e.target.value=''; }
};
$('#parse-task').onclick=async()=>{
 const task=$('#task').value.trim(), box=$('#plan-view');
 $('#parse-task').disabled=true;
 taskPreview=null;
 box.hidden=false;
 box.textContent='正在解析，未下发动作…';
 try{
   const {id,plan}=await api('real/plan',{task});
   if(task!==$('#task').value.trim())return;
   taskPreview={id,task};
   box.textContent=plan.source+' · '+describePlan(plan).map((line,i)=>(i+1)+'. '+line).join('　｜　');
 }catch(e){ box.textContent=e.message; }
 finally{ $('#parse-task').disabled=false; }
};
$('#task-form').onsubmit=async e=>{
 e.preventDefault();
 if($('#run').disabled)return;
 const task=$('#task').value.trim();
 if(!task){$('#task').focus();return;}
 submitting=true;
 error('');
 renderControls();
 try {
   await api('real/start',{task,preview_id:taskPreview?.task===task?taskPreview.id:undefined});
   taskPreview=null;
   $('#plan-view').hidden=true;
   controlState={job_active:true,start_blocker:'已有真机任务正在执行'};
   clearAnalysis();
   renderVideo(controlState);
   releasePlayer();
   selected='';
   $('#history').value='';
   await history();
 } catch(e) {
   error(e.message);
 } finally {
   submitting=false;
   renderControls();
 }
};
$('#stop').onclick=async()=>{
 try{error('');await api('real/stop',{});}catch(e){error(e.message);}
};
$('#wall-mode').onclick=()=>{
 const enabled=document.body.classList.toggle('wall-mode');
 $('#wall-mode').textContent=enabled?'返回工作台':'大屏模式';
 $('#wall-mode').setAttribute('aria-pressed',String(enabled));
};

(async()=>{
 try {
   token=(await api('session')).key;
   api('catalog').then(data=>data.tasks.forEach(t=>$('#templates').add(new Option(t.family+' · '+t.title,t.examples[0])))).catch(e=>error(e.message));
   setInterval(()=>history().catch(e=>error(e.message)),4000);
   await refresh();
 } catch(e) {
   statusError=e.message;
   renderControls();
 }
})();
