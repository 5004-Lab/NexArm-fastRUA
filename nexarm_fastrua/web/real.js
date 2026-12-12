const $=s=>document.querySelector(s);
let token='',selected='',eventKey='',pictureKey='',mode='external';
let controlState, statusError='', submitting=false;
let outputKey='';

function renderControls() {
 const busy=!!controlState?.job_active;
 const blocker=statusError||controlState?.start_blocker;
 const reason=submitting?'正在提交任务…':blocker||(!controlState?'正在读取机械臂状态…':'机械臂就绪');
 $('#run').disabled=!controlState||!!blocker||submitting;
 $('#task').disabled=busy||submitting;
 $('#stop').disabled=!busy;
 const label=$('#run-status');
 if(label.textContent!==reason)label.textContent=reason;
 label.classList.toggle('blocked',!!blocker&&!busy);
}
const clock=n=>`${String(Math.floor(n/60)).padStart(2,'0')}:${String(Math.floor(n%60)).padStart(2,'0')}`;
const phaseNames={model_loading:'正在加载 Fast-RUA 与 SAM3',model_ready:'GPU 模型已就绪',model_request:'Fast-RUA 正在推理',idle:'等待任务',initializing:'连接相机与机械臂',perception:'SAM3 识别与三维测量',observation_reposition:'恢复标定观测姿态',sam3:'SAM3 分割已返回',pick_candidates_filtered:'排除容器内的候选目标',model_decision:'Fast-RUA 模型决策',tool_start:'执行模型工具调用',tool_end:'工具已返回',physical_waypoint:'机械臂真实运动',control_claimed:'控制权已取得',park_started:'机械臂复位中',park_complete:'机械臂已复位',j3_replan:'按实测关节位置调整轨迹',joint_replan:'按实测关节位置调整轨迹',carry_planned:'搬运轨迹已规划',python_result:'Python 调用已返回',container_measured:'容器三维位置已测量',opening_matched:'本次容器开口匹配',model_finish:'任务结果',planning_route:'正在规划路径',path_checked:'运动路径已检查',pick_place_started:'实机任务已启动',observation:'智能体获取真实画面',failed:'执行中断',completed:'本轮执行结束',stopped:'已停止',interrupted:'进程已中断'};
const names={task:'读取任务',state:'读取真实状态',look:'观察真实画面',measure:'SAM3 / 测量目标',goto:'移动机械臂',gripper:'夹爪开合'};
Object.assign(phaseNames,{arrival_correction:'末端到位修正',gripper_prepared:'夹爪已张开',grasp_measured:'抓取点已测量',gripper_receipt:'夹爪回执'});
Object.assign(phaseNames,{task_group:'当前任务组',group_complete:'本组动作结束',item_complete:'单件动作结束',task_plan:'Fast-RUA 任务解析',target_localized:'当前目标已定位',placement_verified:'已确认放置',park_started:'正在回到初始位置',park_complete:'已到初始位置',batch_plan:'连续抓放计划',batch_item:'当前抓放目标'});
const media=p=>'/fastrua/api/real/media?path='+encodeURIComponent(p);
async function api(path,body){const r=await fetch('/fastrua/api/'+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Sim-Key':token},body:JSON.stringify(body)});const d=await r.json();if(!r.ok)throw Error(d.error||`HTTP ${r.status}`);return d;}
function error(s){$('#error').hidden=!s;$('#error').textContent=s||'';}
function detail(parent,title,body){if(body===undefined||body===null||body==='')return;const d=document.createElement('details'),h=document.createElement('summary'),p=document.createElement('pre');h.textContent=title;p.textContent=typeof body==='string'?body:JSON.stringify(body,null,2);d.append(h,p);parent.append(d);}
function entry(title,text,event,details,bad=false){const a=document.createElement('article');a.className='event'+(bad?' error':'');const h=document.createElement('div');h.className='event-head';const b=document.createElement('span'),t=document.createElement('time');b.textContent=title;t.textContent=event.timestamp_estimated?'联调快照':clock(event.t||0);h.append(b,t);a.append(h);if(text){const p=document.createElement('p');p.textContent=text;a.append(p);}details?.(a);return a;}
function timeline(s){const rows=[];for(const e of s.events||[]){
 if(e.phase==='model_decision'){const calls=e.message?.tool_calls||[];rows.push(entry(`第 ${e.turn} 轮 · 模型决策`,e.message?.content||`生成 ${calls.length} 个工具调用 · 推理 ${(e.timing?.total_seconds||0).toFixed(2)}s`,e,a=>{for(const c of calls){let v=c.function.arguments;try{v=JSON.parse(v).code||v;}catch{}detail(a,'模型生成的 Python',v);}}));}
 else if(e.phase==='tool_start')rows.push(entry(`${names[e.name]||e.name} · 执行中`,'',e,a=>detail(a,'调用参数',{args:e.args,kwargs:e.kwargs})));
 else if(e.phase==='tool_end')rows.push(entry(`${names[e.name]||e.name} · ${e.error?'出错':'已返回'}`,e.error||'',e,a=>detail(a,e.error?'错误详情':'工具返回',e.error||e.result),!!e.error));
 else if(e.phase==='physical_waypoint'){
   const tcp=e.actual_xyz?.map(x=>(x*1000).toFixed(1)).join(' / ');
   const goal=e.goal_xyz?.map(x=>(x*1000).toFixed(1)).join(' / ');
   const residual=Number.isFinite(e.error_mm)?` · 距目标 ${e.error_mm.toFixed(1)} mm`:'';
   rows.push(entry(`真实运动 · 路点 ${e.leg}`,`${goal?`目标 ${goal} mm · `:''}实测 TCP ${tcp} mm${residual}`,e,a=>{
     if(e.actual_pulses)detail(a,'六轴编码器',{目标:e.target_pulses,实测:e.actual_pulses});
   }));
 }
 else if(e.phase==='gripper_receipt')rows.push(entry('夹爪回执',
   `目标 ${e.goal_pulse} · 实测 ${e.actual_pulse} 计数 · ${e.elapsed_s.toFixed(2)} s · ${e.note}`,
   e,null));
 else if(e.phase==='waypoint_receipt'&&(!e.reached||e.stage==='clear')){
   const stages={hover:'悬停',grasp:'下探',clear:'离桌',lift:'抬升',place:'放置'};
   const height=Number.isFinite(e.lifted_mm)?`实际抬高 ${e.lifted_mm.toFixed(1)} mm · `:'';
   const title=`${stages[e.stage]||'路点'} · ${e.stage_complete?'可继续':'待对准'}`;
   rows.push(entry(title,`${height}TCP 残差 ${e.error_mm.toFixed(1)} mm`,e,
     a=>detail(a,'目标与实测',e),!e.stage_complete));
 }
 else if(e.phase==='waypoint_receipt')continue;
 else if(Number.isFinite(e.planning_s)){
   const step=e.phase==='container_measured'?'放置路径':'抓取路径预检';
   rows.push(entry(`${step} · ${e.planning_s.toFixed(2)} 秒`,e.note||'已选定可执行的放置点和路线。',e,a=>detail(a,'规划详情',e)));
 }
 else if(e.phase==='sam3')rows.push(entry(e.label||'SAM3 分割',`返回 ${e.detections?.length||0} 个真实分割实例`,e,a=>detail(a,'分割置信度与像素框',e.detections)));
 else if(e.phase==='python_result')rows.push(entry('Python 工具调用已结束',e.error?'执行返回错误':'已收到真实工具反馈',e,a=>{
   if(e.output?.trim()){
     const output=document.createElement('pre');
     output.className='python-stdout';
     output.setAttribute('aria-label','Python 打印输出');
     output.textContent=e.output;
     a.append(output);
   }
   detail(a,'错误详情',e.error);
 },!!e.error));
 else if(e.phase==='model_finish')rows.push(entry(e.verdict?.source==='release_receipt'?'已松爪':'任务结果',e.verdict?.summary||JSON.stringify(e.verdict),e,a=>detail(a,'本轮动作与松爪记录',{verdict:e.verdict,released:e.released})));
 else if(e.phase==='failed')rows.push(entry('执行中断',e.note,e,null,true));
 else if(e.phase==='observation')rows.push(entry(e.label||'智能体观察','已获取真实相机画面',e));
 else rows.push(entry(phaseNames[e.phase]||e.phase,e.note||'',e,a=>detail(a,'过程信息',e)));
 }
 if(s.state!=='running'&&s.id&&s.events?.at(-1)?.phase!=='failed')rows.push(entry(s.state==='completed'?'本轮执行结束':phaseNames[s.state]||s.state,s.visual_result||'以真实图像、工具反馈和模型结果为准。',{t:s.finished_at?s.finished_at-s.started_at:0},null,s.state==='failed'));
 if(!rows.length){const empty=document.createElement('div');empty.className='timeline-empty';empty.textContent='等待运行';rows.push(empty);}
 const panel=$('#timeline'),near=panel.scrollTop+panel.clientHeight>=panel.scrollHeight-90;panel.replaceChildren(...rows);if(near)panel.scrollTop=panel.scrollHeight;
}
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

function setView(view){mode=view;if(view==='sam')document.querySelector('.analysis-tile').classList.add('focused');}

function setHudView(view){
 $('#hud-code').hidden=view!=='code';
 $('#hud-output').hidden=view!=='output';
 $('#hud-show-code').setAttribute('aria-pressed',String(view==='code'));
 $('#hud-show-output').setAttribute('aria-pressed',String(view==='output'));
}

function renderOutput(s){
 const result=s.events?.findLast(e=>e.phase==='python_result'&&e.output?.trim());
 const key=JSON.stringify([s.id,result?.t,result?.output]);
 if(key===outputKey)return;
 outputKey=key;
 $('#hud-output').textContent=result?.output||'';
 $('#hud-show-output').disabled=!result;
 setHudView(result?'output':'code');
}

const videoView=$('#video-view'),videoLink=$('#video-download'),videoState=$('#video-state');
function renderVideo(s){
 const state=s.video?.state||(s.id?'missing':'idle'),views=s.video?.views||[];
 const ready=!!s.id&&['ready','partial'].includes(state)&&views.length>0;
 const label={
   idle:'任务自动录像',missing:'本次无录像',recording:'录制中',finalizing:'正在生成视频',
   error:'录像不可用',partial:'部分时段已录制',ready:views.length===5?'5 fps': '部分视角无画面'
 }[state]||'录像不可用';
 if(videoState.textContent!==label)videoState.textContent=label;
 videoState.dataset.state=state;
 videoState.title='随任务自动录制。深度图为伪彩视频，SAM3 画面随模型观测更新。';
 videoView.disabled=!ready;
 for(const option of videoView.options)option.disabled=ready&&!views.includes(option.value);
 if(ready&&!views.includes(videoView.value))videoView.value=views[0];
 videoLink.setAttribute('aria-disabled',String(!ready));
 if(ready){
   videoLink.href='/fastrua/api/real/video?'+new URLSearchParams({id:s.id,view:videoView.value});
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
 renderCameras(s.cameras);
 const busy=s.state==='running',r=s.robot||{};$('#connection').textContent=r.connected?`已连接 · ${Number(r.voltage||0).toFixed(2)} V`:'机械臂未连接';$('#connection').style.color=r.connected?'#277348':'#b76744';$('#pose').textContent='TCP '+(r.connected&&r.tcp?r.tcp.map(x=>Number(x).toFixed(0)).join(' / '):'—')+' mm';$('#turn-count').textContent='轮次 '+(s.turn||0);$('#elapsed').textContent=s.started_at?clock(Math.max(0,(s.finished_at||Date.now()/1000)-s.started_at)):'00:00';$('#status-dot').className='dot'+(busy?' running':s.state==='failed'?' failed':'');$('#status').textContent=busy?(phaseNames[s.phase]||s.phase):phaseNames[s.state]||s.state;$('#job-label').textContent=s.id?`${s.id}${s.imported?' · 实机联调快照':''}`:'尚未启动';$('#instruction').textContent=s.task||'抓起桌面上竖立的绿色积木，放入绿色容器';$('#outcome').textContent=s.visual_result||(s.verdict?.verdict?.status==='completed'?'动作完成':s.verdict?.verdict?.status)|| (busy?'执行中':s.state==='failed'?'执行中断':s.state==='completed'?'已结束':'尚未运行');$('#outcome').className=s.state==='failed'?'failure':s.verdict?.verdict?.status==='success'?'success':'';
 const tool=r.tool_pose;
 $('#tool-pose').textContent=tool?.rpy_deg?`R / P / Y ${tool.rpy_deg.map(v=>v.toFixed(1)).join(' / ')}°`:'R / P / Y —';
 $('#tool-offset').textContent=tool?`工具点 ${tool.tool_frame}  ${tool.offset_mm.join(' / ')} mm`:'工具点 —';
 renderOutput(s);
 renderVideo(s);
 const decisions=(s.events||[]).filter(e=>e.phase==='model_decision'),last=decisions.at(-1);$('.code-hud').hidden=!last;$('#hud-turn').textContent=`TURN ${String(last?.turn||0).padStart(2,'0')}`;$('#hud-status').textContent=busy?(phaseNames[s.phase]||s.phase):phaseNames[s.state]||s.state;$('#hud-summary').textContent=last?`Fast-RUA-4B-SFT · 推理 ${Number(last.timing?.total_seconds||0).toFixed(2)}s`:'Fast-RUA 生成代码后直接执行真机工具';let code=[];for(const c of last?.message?.tool_calls||[]){try{code.push(JSON.parse(c.function.arguments).code||'');}catch{code.push(c.function.arguments);}}$('#hud-code').textContent=code.join('\n\n')||last?.message?.content||'# 等待模型生成操作代码';
 const active=!s.id?'':!busy?'completed':['model_request','model_decision'].includes(s.phase)?'thinking':['sam3','perception','opening_matched','target_localized','container_measured','observation'].includes(s.phase)?'perception':['physical_waypoint','control_claimed','park_started','observation_reposition','carry_planned','j3_replan','joint_replan','tool_start','tool_end','planning_route','path_checked'].includes(s.phase)?'motion':'initializing';for(const p of document.querySelectorAll('[data-phase]'))p.classList.toggle('active',p.dataset.phase===active);
 $('.task-card').hidden=!s.id;
 const sig=JSON.stringify([s.id,s.state,s.events?.length]);if(sig!==eventKey){eventKey=sig;timeline(s);}if(s.log)$('#log').textContent=s.log;
 const pictures=s.pictures||[],ps=String(s.id||'idle')+'|'+pictures.map(x=>x.path).join('|');if(ps!==pictureKey){pictureKey=ps;$('#picture-count').textContent=pictures.length+' 张';$('#gallery').replaceChildren(...pictures.map(p=>{const b=document.createElement('button'),im=document.createElement('img'),label=document.createElement('small');im.src=media(p.path);im.loading='lazy';label.textContent=p.label||p.camera;b.title=label.textContent;b.append(im,label);b.onclick=()=>{showAnalysis(p);setView('sam');$('#frame-info').textContent=label.textContent+' · '+clock(p.t||0);};return b;}));const last=pictures.at(-1);if(last){showAnalysis(last);}else{clearAnalysis();}}
 $('#download').hidden=!s.id;if(s.id){$('#download').href=media(`${s.id}/events.jsonl`);$('#download').download='Fast-RUA-real-events.jsonl';}
}
async function refresh(){
 try {
   const run=selected;
   const s=await api('real/status'+(run?'?id='+run:''));
   if(run!==selected||submitting)return;
   controlState=s;
   statusError='';
   render(s);
 } catch(e) {
   renderCameras(null);
   statusError='无法读取机械臂状态：'+e.message;
 } finally {
   renderControls();
   setTimeout(refresh,400);
 }
}
async function history(){
 const d=await api('real/runs'),value=$('#history').value;
 $('#history').replaceChildren(new Option('当前任务',''),...d.runs.map(r=>new Option(`${new Date(r.started_at*1000).toLocaleTimeString()} · ${r.imported?'联调快照':r.state}`,r.id)));
 $('#history').value=value;
 return d.runs;
}
$('#history').onchange=()=>{selected=$('#history').value;eventKey='';pictureKey='';renderVideo({});};
$('#hud-show-code').onclick=()=>setHudView('code');
$('#hud-show-output').onclick=()=>setHudView('output');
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
   history().catch(e=>error(e.message));
   await refresh();
 } catch(e) {
   statusError=e.message;
   renderControls();
 }
})();
