const $=s=>document.querySelector(s);
let key='',state={},jobId='',eventsKey='',mediaKey='',videoJob='';
for(let i=0;i<10;i++)$('#task').add(new Option(`任务 ${i}`,String(i)));
const phases={model_loading:'正在加载 Fast-RUA 与 SAM3',initializing:'正在初始化模拟器',thinking:'模型推理中',decision:'模型已生成决策',tools:'正在执行工具调用',perception:'正在识别和测量',planning:'正在检查运动规划',motion:'模拟机械臂正在执行',completed:'本轮运行结束',success:'模拟器判定任务成功',failed:'运行失败',stopped:'已停止',interrupted:'运行已中断',preview:'场景已加载',idle:'等待启动'};
const toolNames={look:'观察画面',image:'读取图像',camera:'读取相机',find:'识别目标',measure:'测量目标',to_world:'像素转三维坐标',to_pixel:'投影到图像',goto:'移动机械臂',gripper:'夹爪开合',wait:'等待仿真',state:'读取状态',task:'读取任务',things:'读取已识别物体',home:'返回初始位姿'};
const clock=n=>`${String(Math.floor(n/60)).padStart(2,'0')}:${String(Math.floor(n%60)).padStart(2,'0')}`;
const media=path=>`/fastrua/api/sim/media?path=${encodeURIComponent(path)}`;
async function request(path,body){
  const r=await fetch(`/fastrua/api/${path}`,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-Sim-Key':key},body:JSON.stringify(body)});
  const data=await r.json();if(!r.ok)throw Error(data.error||data.detail||`HTTP ${r.status}`);return data;
}
function error(message){$('#error').textContent=message||'';$('#error').hidden=!message;}
function failure(s){
  const startup=s.model_startup?.find(e=>e.kind==='model_start_error');if(startup)return startup.text;
  const raw=(s.failure_details||s.result?.errors||[]).join('\n');
  if(/context|token.*budget/i.test(raw))return '模型上下文长度超过服务配置，本轮被接口中断。'+raw;
  if(/out of memory/i.test(raw))return 'GPU 显存不足，推理中断。'+raw;
  if(raw&&s.result?.end==='gateway_error')return '模型服务请求失败：'+raw;
  if(s.state==='failed')return '仿真进程异常退出，请展开原始日志查看具体原因。';
  return '';
}
function ending(s){
  if(s.success===true)return '模拟器已确认任务目标满足。';
  if(failure(s))return failure(s);
  if(s.result?.end==='turn_limit')return `达到 ${s.turn_limit} 轮模型预算，任务目标尚未满足。`;
  if(s.result?.step>=s.result?.step_limit&&!s.success)return '模拟器动作步数已耗尽，任务目标尚未满足。';
  return s.result?.finish?.summary||s.result?.end||'本轮已结束。';
}
const successfulStop=(s,error)=>(s.success===true||s.live?.success===true)&&/the environment reports SUCCESS: the task is complete/i.test(error||'');
function details(parent,title,content){if(!content)return;const d=document.createElement('details'),s=document.createElement('summary'),p=document.createElement('pre');s.textContent=title;p.textContent=content;d.append(s,p);parent.append(d);}
function event(title,text,t,extra,failed=false){
  const d=document.createElement('article');d.className=`event${failed?' error':''}`;
  const h=document.createElement('div');h.className='event-head';const b=document.createElement('span'),tm=document.createElement('time');b.textContent=title;tm.textContent=clock(t||0);h.append(b,tm);d.append(h);
  if(text){const p=document.createElement('p');p.textContent=text;d.append(p);}if(extra)extra(d);return d;
}
function timeline(s){
  const list=[],cells=s.activity||[],byTurn=new Map(cells.map(c=>[c.turn,c])),byCell=new Map(cells.map(c=>[c.cell,c]));
  const ended=new Map((s.events||[]).filter(e=>e.kind==='tool_end'&&e.tool_id).map(e=>[e.tool_id,e]));
  for(const e of s.model_startup||[])list.push(event(e.kind==='model_ready'?'模型已就绪':e.kind==='model_start_error'?'模型启动失败':'GPU 模型加载',e.text,e.t,null,e.kind==='model_start_error'));
  if(s.phase!=='model_loading')list.push(event('初始化场景',`${s.task} · seed ${s.seed} · ${s.mode==='preview'?'场景预览':'Fast-RUA 4B 模型运行'}`,0));
  for(const e of s.events||[]){
    if(e.kind==='sim_open')list.push(event('模拟器已就绪','相机、机械臂和任务初态已加载。',e.t));
    if(e.kind==='reply')list.push(event(`第 ${e.turn} 轮 · 模型决策`,e.text||`已生成 ${(e.calls||[]).length} 个工具调用 · 推理 ${e.seconds||0}s`,e.t));
    if(e.kind==='tool_start'){
      const end=ended.get(e.tool_id),text=end?.error||end?.output|| (e.name==='goto'&&!e.dry_run?'执行真实仿真动作，画面随物理步骤更新。':'');
      const done=successfulStop(s,end?.error);
      list.push(event(`${e.dry_run?'规划预览 · ':''}${toolNames[e.name]||e.name}${end?(done?' · 任务完成':end.error?' · 出错':' · 已返回'):''}`,done?'模拟器目标已满足，动作正常结束。':text.slice(0,250),e.t,d=>{details(d,'调用参数',`${e.args||''} ${e.kwargs||''}`);if(text.length>250)details(d,'完整返回信息',text);},!!end?.error&&!done));
    }
    if(e.kind==='cell_start'){
      const c=byCell.get(e.cell)||byTurn.get(e.turn);
      const done=successfulStop(s,c?.error);
      list.push(event(`第 ${e.turn} 轮 · Python 工具调用`,c?`${done?'任务完成':c.error?'执行出错':'已执行'} · 物理步 ${c.step_before??'—'} → ${c.step_after??'—'}${c.seconds!==undefined?` · ${c.seconds}s`:''}`:'执行中',e.t,d=>{details(d,'模型生成的代码',e.code);if(c){details(d,'工具输出',c.output);details(d,done?'模拟器结束说明':'错误详情',c.error);}},!!c?.error&&!done));
    }
    if(e.kind==='finish')list.push(event('模型结束本轮',e.summary||e.status,e.t));
    if(e.kind==='error')list.push(event('执行错误',e.error||e.traceback||'请展开原始日志查看。',e.t,null,true));
  }
  if(!(s.events||[]).some(e=>e.kind==='cell_start'))for(const c of cells)list.push(event(`模型操作 ${c.cell}`,c.error?'工具调用失败':'工具调用已完成',c.t,d=>{details(d,'代码',c.code);details(d,'输出',c.output);details(d,'错误',c.error);},!!c.error));
  if(s.state!=='running')list.push(event(s.success===true?'任务成功':s.mode==='preview'?'场景预览结束':failure(s)?'执行被中断':s.state==='completed'?'本轮未完成任务':phases[s.state]||s.state,s.mode==='preview'?'可直接运行 Fast-RUA。':ending(s),s.result?.seconds||(s.finished_at?s.finished_at-s.started_at:0),null,!!failure(s)));
  const panel=$('#timeline'),near=panel.scrollTop+panel.clientHeight>=panel.scrollHeight-80;panel.replaceChildren(...list);if(near)panel.scrollTop=panel.scrollHeight;
}
function switchView(replay){$('#live-views').hidden=replay;$('#replay-view').hidden=!replay;$('.code-hud').hidden=replay||!state.events?.some(e=>e.kind==='cell_start'||e.kind==='reply');$('#live-tab').classList.toggle('selected',!replay);$('#replay-tab').classList.toggle('selected',replay);$('#live-tab').setAttribute('aria-pressed',String(!replay));$('#replay-tab').setAttribute('aria-pressed',String(replay));if(!replay)$('#video').pause();}
function render(s){
  state=s;const busy=s.state==='running';
  const lastCode=(s.events||[]).filter(e=>e.kind==='cell_start').at(-1);
  const lastReply=(s.events||[]).filter(e=>e.kind==='reply').at(-1);
  $('#hud-turn').textContent=`TURN ${String(s.turn||0).padStart(2,'0')}`;
  $('#hud-status').textContent=phases[s.phase]||phases[s.state]||s.state;
  $('#hud-summary').textContent=s.phase==='thinking'?`等待下一轮代码${lastReply?` · 上轮推理 ${lastReply.seconds}s`:''}`:lastReply?.text||'模型生成的 Python · 工具与动作实时执行';
  $('#hud-code').textContent=lastCode?.code||'# 等待模型生成第一步操作';
  if(s.id!==jobId){jobId=s.id;eventsKey='';mediaKey='';videoJob='';for(const cam of ['agentview','wrist']){$(`#${cam}`).removeAttribute('src');$(`#${cam}`).hidden=true;$(`#${cam}`).dataset.job='';$(`#${cam}`).nextElementSibling.hidden=false;}$('#video').removeAttribute('src');$('#instruction').textContent='正在加载任务信息…';switchView(false);}
  $('.code-hud').hidden=!$('#replay-view').hidden||!lastCode&&!lastReply;
  $('#preview').disabled=$('#run').disabled=busy||!s.simulator_installed;$('#stop').disabled=!busy;
  $('#status').textContent=!s.simulator_installed?'LIBERO 环境尚未就绪':`${phases[s.phase]||phases[s.state]||s.state}${s.task?` · ${s.task} · seed ${s.seed}`:''}`;
  $('#status-dot').className=`dot ${busy?'running':s.state==='failed'?'failed':''}`;
  $('#turn-count').textContent=`轮次 ${s.turn||0} / ${s.turn_limit||'—'}`;
  $('#step-count').textContent=`物理步 ${s.live?.step??s.result?.step??'—'} / ${s.live?.horizon??s.result?.step_limit??'—'}`;
  $('#elapsed').textContent=s.started_at?clock(Math.max(0,s.state==='running'?Date.now()/1000-s.started_at:s.result?.seconds||(s.finished_at?s.finished_at-s.started_at:0))):'00:00';
  $('#outcome').textContent=s.success===true?'任务成功':s.success===false?'任务未完成':s.mode==='preview'?'场景预览':busy?'进行中':'尚未运行';$('#outcome').className=s.success===true?'success':s.success===false?'failure':'';
  const active=s.phase==='model_loading'?'initializing':['decision','tools'].includes(s.phase)?'thinking':s.phase==='planning'?'motion':['success','failed','stopped','interrupted','completed'].includes(s.phase)?'completed':s.phase;
  for(const chip of document.querySelectorAll('[data-phase]'))chip.classList.toggle('active',chip.dataset.phase===active);
  $('#job-label').textContent=s.task||'';
  if(s.live){for(const cam of ['agentview','wrist']){const im=$(`#${cam}`);if(im.dataset.job!==s.id){im.src=`/fastrua/api/sim/live?id=${s.id}&view=${cam}`;im.dataset.job=s.id;}im.hidden=false;im.nextElementSibling.hidden=true;}$('#live-label').textContent=busy?'● 实时渲染':'最终画面';$('#frame-info').textContent=`第 ${s.live.sequence} 帧 · 仿真时间 ${s.live.sim_seconds}s · ${busy&&s.phase==='thinking'?'等待模型决策，当前姿态保持不变':'随真实物理步骤更新'}`;}
  else if(s.images?.length){for(const cam of ['agentview','wrist']){const p=s.images.find(x=>x.path.includes(cam));if(p){const im=$(`#${cam}`);im.src=media(p.path);im.hidden=false;im.nextElementSibling.hidden=true;}}$('#live-label').textContent='已保存的场景画面';}
  else{$('#live-label').textContent=busy?'正在初始化…':'等待场景';$('#frame-info').textContent='画面来自模拟器实际渲染';}
  const signature=JSON.stringify([s.model_startup?.length,s.events?.length,s.activity?.length,s.state,s.live?.step]);if(signature!==eventsKey&&s.id){eventsKey=signature;timeline(s);}
  if(s.result)$('#instruction').textContent=s.result.instruction||s.result.summary||s.task||'';
  else{const opened=(s.events||[]).find(e=>e.kind==='sim_open');if(opened?.facts?.instruction)$('#instruction').textContent=opened.facts.instruction;}
  const raw=$('#log');if(s.log&&raw.textContent!==s.log)raw.textContent=s.log;
  const signatureMedia=(s.images||[]).map(p=>p.path).join('|');if(signatureMedia!==mediaKey){mediaKey=signatureMedia;$('#gallery').replaceChildren(...(s.images||[]).map(p=>{const a=document.createElement('a'),im=document.createElement('img');a.href=media(p.path);a.target='_blank';im.src=media(p.path);im.loading='lazy';im.alt=p.path.split('/').pop();a.append(im);return a;}));}
  $('#replay-tab').disabled=!s.video_ready;$('#download').hidden=!s.video_ready;
  if(s.video_ready&&videoJob!==s.id){const url=media(`${s.id}/live/process.mp4`);$('#video').src=url;$('#download').href=url;videoJob=s.id;}
}
async function refresh(){try{const s=await request('sim/status');render(s);error(failure(s));}catch(e){error(e.message);$('#status').textContent='仿真服务未连接';}finally{setTimeout(refresh,500);}}
async function start(mode){error('');$('#run').disabled=$('#preview').disabled=true;try{await request('sim/start',{mode,task:`${$('#suite').value}_t${$('#task').value}`,seed:Number($('#seed').value),turns:Number($('#turns').value)});}catch(e){error(e.message);}}
$('#preview').onclick=()=>start('preview');$('#run').onclick=()=>start('agent');$('#stop').onclick=async()=>{try{await request('sim/stop',{});}catch(e){error(e.message);}};
$('#live-tab').onclick=()=>switchView(false);$('#replay-tab').onclick=()=>switchView(true);
(async()=>{try{key=(await request('session')).key;await refresh();}catch(e){error(e.message);}})();
