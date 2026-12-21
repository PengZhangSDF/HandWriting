"use strict";
const $ = id => document.getElementById(id);
const paper = $("paper"), ctx = paper.getContext("2d"), sheet = $("sheet");
const statusText = text => $("status").textContent = text;
let doc, active, pointer, box, ink = "#1c2a38", redo = [], playing = false, frame;
let db, revision = 0, total = 0, origin, writing = 0;
let task = null, guided = true, busy = false;
const epoch = performance.timeOrigin || Date.now() - performance.now();
const finite = n => Number.isFinite(n) ? n : null;

// Keep IndexedDB pages unchanged. Compress only the JSON sent over the tunnel.
async function uploadInk(path, page) {
  const json = JSON.stringify(page);
  let body = json;
  if (json.length >= 128 * 1024 && typeof CompressionStream === "function") {
    try {
      const stream = new Blob([json]).stream().pipeThrough(new CompressionStream("gzip"));
      const packed = await new Response(stream).arrayBuffer();
      if (packed.byteLength < json.length) body = packed;
    } catch { /* Older Safari can still send ordinary JSON. */ }
  }
  async function submit(data) {
    const headers = {"Content-Type":"application/json"};
    if (data !== json) headers["Content-Encoding"] = "gzip";
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 150000);
    try {
      const res = await fetch(path, {method:"POST", headers, body:data, signal:controller.signal});
      return {status:res.status, text:await res.text()};
    } finally {
      clearTimeout(timer);
    }
  }
  const result = await submit(body);
  if (body !== json && [415,422].includes(result.status)) return submit(json);
  return result;
}

function newPage(data) {
  if (data) repairTimeline(data);
  if (data) { guided = !!data.task; if (guided && !task) task = data.task; }
  if (!task || !task.text) guided = false;
  $("task").hidden = !guided;
  $("label").hidden = guided;
  $("mode").hidden = !task || !task.text;
  $("mode").textContent = guided ? "自由书写" : "逐字采集";
  $("fresh").textContent = guided ? "重写" : "新建";
  sheet.classList.toggle("guided",guided);
  $("hint").querySelector("strong").textContent = guided ? "在这里自然写一个「"+task.text+"」" : "用 Apple Pencil 在此书写";
  $("hint").querySelector("small").textContent = guided ? "按平时的大小书写，无需写满画布" : "试着从轻到重画一条线，观察下方压感变化";
  if (guided) {
    $("char").textContent = task.text;
    const stage = {train:"训练",validation:"验证",test:"盲测"}[task.split];
    $("stage").textContent = stage+" · 第 "+(task.index+1)+" / "+task.total+" 字";
    $("message").textContent = "请写「"+task.text+"」，确认后自动保存到电脑";
  }
  doc = data || {
    schema:"paperink/1", source:"webkit-pointer", created:new Date().toISOString(),
    label:guided ? task.text : "", task:guided ? task : undefined,
    epochMs:epoch, canvas:{width:sheet.clientWidth,height:sheet.clientHeight,unit:"css-px"},
    device:{pixelRatio:devicePixelRatio,userAgent:navigator.userAgent,secureContext:isSecureContext,
            coalesced:typeof PointerEvent !== "undefined" && "getCoalescedEvents" in PointerEvent.prototype},
    strokes:[], hover:[]
  };
  origin = epoch - doc.epochMs;
  $("label").value = doc.label;
  redo = [];
  total = doc.strokes.reduce((n,s)=>n+s.points.length,0);
  revision = data ? 1 : 0;
  resize();
  refresh();
  meter(doc.strokes.at(-1));
  statusText(data ? "已恢复本机草稿" : "等待落笔");
}

// Serialize writes in one IndexedDB store. Never rely on the network while writing.
function draft() {
  if (!db) return statusText("本机草稿不可用，请导出");
  statusText("正在保存草稿…");
  try {
    const tx = db.transaction("pages","readwrite");
    const store = tx.objectStore("pages");
    if (doc.strokes.length) store.put(doc,"current");
    else store.delete("current");
    writing++;
    tx.onabort = () => { writing--; statusText("草稿保存失败，请导出"); };
    const n = revision;
    tx.oncomplete = () => {
      writing--;
      if (n === revision && !active) statusText(!total ? "等待落笔" : "草稿在本机");
    };
  } catch { statusText("草稿保存失败，请导出"); }
}
function bootstrap() {
  try {
    const req = indexedDB.open("paperink-v1",1);
    req.onupgradeneeded = () => req.result.createObjectStore("pages");
    req.onerror = () => newPage();
    req.onsuccess = () => {
      db = req.result;
      const get = db.transaction("pages").objectStore("pages").get("current");
      get.onsuccess = () => {
        const old = get.result;
        if (old?.task && task && old.task.index !== task.index) {
          guided = false;
          newPage({...old, task:undefined});
          statusText("旧草稿已保留，请导出后切换至逐字采集");
        } else newPage(old);
      };
      get.onerror = () => newPage();
    };
  } catch { newPage(); }
}

function draw(s,i) {
  paintPoint(ctx,s,i);
}
function paintPoint(ctx,s,i) {
  const p = s.points[i], prev = s.points[i-1];
  ctx.fillStyle = ctx.strokeStyle = s.ink;
  if (prev) {
    ctx.lineWidth = (p.width + prev.width)/2;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(prev.x,prev.y);
    ctx.lineTo(p.x,p.y);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.arc(p.x,p.y,p.width/2,0,2*Math.PI);
  ctx.fill();
}
function clear() { ctx.clearRect(0,0,doc.canvas.width,doc.canvas.height); }
function redraw() {
  clear();
  for (const s of doc.strokes) s.points.forEach((_,i)=>draw(s,i));
}
function resize() {
  if (!doc || !sheet.clientHeight || !sheet.clientWidth) return;
  if (active) end(null,"cancel");
  if (playing) stop();
  if (!doc.strokes.length && !redo.length && !doc.hover.length) {
    doc.canvas.width = sheet.clientWidth;
    doc.canvas.height = sheet.clientHeight;
  }
  const {width:w,height:h} = doc.canvas;
  const scale = Math.min(sheet.clientWidth/w,sheet.clientHeight/h);
  paper.style.width = w*scale+"px";
  paper.style.height = h*scale+"px";
  paper.style.left = (sheet.clientWidth-w*scale)/2+"px";
  paper.style.top = (sheet.clientHeight-h*scale)/2+"px";
  paper.width = Math.round(w*devicePixelRatio);
  paper.height = Math.round(h*devicePixelRatio);
  ctx.setTransform(paper.width/w,0,0,paper.height/h,0,0);
  redraw();
}
function refresh() {
  $("count").textContent = doc.strokes.length;
  $("points").textContent = total;
  $("hint").hidden = !!doc.strokes.length;
  $("undo").disabled = busy || !!active || playing || !doc.strokes.length;
  $("redo").disabled = busy || !!active || playing || !redo.length;
  $("play").disabled = busy || !!active || !doc.strokes.length;
  $("mode").disabled = $("files").disabled = $("fresh").disabled = busy || !!active || playing;
  $("next").disabled = busy || playing || !!active || !total;
}
function meter(s) {
  const a = s?.points || [];
  const p = a.at(-1)?.phase === "up" && a.length>1 ? a.at(-2) : a.at(-1);
  $("pressure").textContent = p?.pressure == null ? "—" : (p.pressure*100).toFixed(1)+"%";
  $("width").textContent = p ? p.width.toFixed(2)+" px" : "—";
  $("angle").textContent = p?.altitude == null ? "—" : Math.round(p.altitude*180/Math.PI)+"°";
  const graph = $("graph"), g = graph.getContext("2d");
  graph.width = Math.round(graph.clientWidth*2);
  graph.height = 54;
  g.lineWidth = 3;
  g.strokeStyle = "#bfcac3";
  g.beginPath();g.moveTo(0,51);g.lineTo(graph.width,51);g.stroke();
  $("tool").textContent = !s ? "等待 Apple Pencil" : s.tool==="mouse" ? "鼠标预览 · 无压感" : "笔输入 · 压力曲线";
  if (s?.tool !== "pen") return;
  const start = Math.max(0,a.length-180);
  g.strokeStyle="#126556";
  g.beginPath();
  for (let i=start;i<a.length;i++) {
    const q = a[i];
    if (q.pressure != null) g.lineTo((i-start)*graph.width/Math.max(20,a.length-start-1),51-48*q.pressure);
  }
  g.stroke();
  if (!active && a.length > 6 && a.slice(0,-1).every(q => q.pressure === a[0].pressure))
    $("tool").textContent = "本笔未检测到压力变化";
}
// Preserve delivery order and rawTime. A batch may overlap the previous
// move or contact. A zero interval has no measurable instantaneous speed.
function timePoint(p, prev, last=prev) {
  if (last && p.t<last.t) {
    p.originalT ??= p.t;
    p.t=last.t;
  }
  const dt=prev && p.t-prev.t;
  p.speed=dt>0 ? 1000*Math.hypot(p.x-prev.x,p.y-prev.y)/dt : null;
}
function repairTimeline(page) {
  let last;
  for (const stroke of page.strokes) {
    let prev;
    for (const p of stroke.points) {
      if (p.rawTime>=1e12 && p.t>=1e12 && Number.isFinite(page.epochMs)) {
        p.originalT ??= p.t;
        p.t=p.rawTime-page.epochMs;
      }
      timePoint(p,prev,last);
      last=prev=p;
    }
  }
}
// Convert both timestamp formats to the same clock for contact tracking.
function eventTime(e) {
  const stamp=finite(e.timeStamp) ?? performance.now();
  return stamp>=1e12 ? stamp-epoch : stamp;
}
function sample(e, phase, rect, tool, page=doc) {
  const t = epoch-page.epochMs+eventTime(e);
  const pen = tool === "pen";
  return {
    x:(e.clientX-rect.left)*page.canvas.width/rect.width,
    y:(e.clientY-rect.top)*page.canvas.height/rect.height,
    clientX:e.clientX,clientY:e.clientY,t,rawTime:e.timeStamp,phase,inputSource:e.inputSource||"pointer",
    pressure:pen ? finite(e.pressure) : null,
    tiltX:pen ? finite(e.tiltX) : null,tiltY:pen ? finite(e.tiltY) : null,
    altitude:pen ? finite(e.altitudeAngle) : null,azimuth:pen ? finite(e.azimuthAngle) : null,
    contactWidth:finite(e.width),contactHeight:finite(e.height),buttons:e.buttons
  };
}
function append(e,phase,coalesced=false) {
  const pts = active.points, prev = pts.at(-1);
  const p = sample(e,phase,box,active.tool);
  p.coalesced = coalesced;
  // The OS normally reports zero pressure on release. Keep measured values intact.
  p.width = phase==="up" && prev && !p.pressure ? prev.width :
    active.baseWidth * (p.pressure == null ? .6 : .12+.88*Math.pow(p.pressure,.7));
  timePoint(p,prev,prev ?? doc.strokes.at(-2)?.points.at(-1));
  pts.push(p);
  draw(active,pts.length-1);
  total++;
}
function startSingle(e) {
  if (!doc || busy || active || playing) return;
  e.preventDefault();
  pointer = e.pointerId;
  box = paper.getBoundingClientRect();
  active = {tool:e.pointerType,ink,baseWidth:Number($("size").value),points:[]};
  doc.strokes.push(active);
  redo = [];
  append(e,"down");
  statusText("正在记录");
  refresh();
  meter(active);
}
let meterFrame;
function moveSingle(e) {
  if (!doc || busy || playing) return;
  if (!active) {
    if (e.pointerType==="pen" && e.buttons===0) {
      doc.hover.push(sample(e,"hover",paper.getBoundingClientRect(),"pen"));
    }
    return;
  }
  if (pointer!==e.pointerId) return;
  const batch = e.getCoalescedEvents?.() || [];
  if (batch.length) batch.forEach(event=>append(event,"move",true));
  else append(e,"move");
  if (!meterFrame) meterFrame=requestAnimationFrame(()=>{
    meterFrame=null;
    if(active) { $("points").textContent = total; meter(active); }
  });
}
function end(e,phase) {
  if (!active || (e && pointer!==e.pointerId)) return;
  const stroke = active;
  if (phase==="up") append(e,"up");
  else {
    stroke.interrupted = true;
    stroke.cancelTime = origin + (e ? eventTime(e) : performance.now());
  }
  active = null;
  pointer = null;
  revision++;
  meter(stroke);
  refresh();
  draft();
}
bindInk(paper,startSingle,moveSingle,e=>end(e,e?.type==="pointerup"?"up":"cancel"));

// iPadOS can deliver both event families for one contact. Use the first
// stream, track the other as a backup and never connect two contacts.
function bindInk(root, begin, move, finish) {
  let pen=null, touch=null, target, last=-Infinity, source=null, token=0;
  const isCanvas=t=>t instanceof HTMLCanvasElement && root.contains(t);
  const stop=e=>{ if(e.cancelable) e.preventDefault(); };
  function wrap(e, t, phase) {
    return {
      target, pointerId:token, pointerType:"pen", button:0, buttons:phase==="up"?0:1,
      type:"pointer"+phase, timeStamp:e.timeStamp,
      clientX:t.clientX, clientY:t.clientY,
      pressure:finite(t.force), altitudeAngle:t.altitudeAngle, azimuthAngle:t.azimuthAngle,
      width:t.radiusX==null?null:t.radiusX*2, height:t.radiusY==null?null:t.radiusY*2,
      inputSource:"stylus-touch", preventDefault:()=>stop(e)
    };
  }
  function clearContact() {
    pen=null; touch=null; target=null; source=null; last=-Infinity;
  }
  function abort() {
    if(source) finish(null);
    clearContact();
  }
  function pointerStart(e) {
    if(!isCanvas(e.target) || !["pen","mouse"].includes(e.pointerType)) return;
    if(e.pointerType==="mouse" && (source || e.button!==0 || e.sourceCapabilities?.firesTouchEvents)) return;
    stop(e);
    if(source==="touch" && pen==null && e.pointerType==="pen" && Math.abs(eventTime(e)-last)<35) {
      pen=e.pointerId;
      return;
    }
    if(source) abort();
    pen=token=e.pointerId;
    source=e.pointerType;
    last=eventTime(e);
    target=e.target;
    begin(e);
  }
  root.addEventListener("pointerdown",pointerStart,{passive:false});
  window.addEventListener("pointermove",e=>{
    if(!source) {
      if(!isCanvas(e.target) || e.pointerType!=="pen") return;
      if((e.buttons&1) && e.pressure>0) {
        // A missing down must not suppress the rest of a stroke.
        pointerStart(e);
      } else if(!e.buttons) move(e);
      return;
    }
    if(e.pointerId!==pen || source==="touch" || e.pointerType!==source || eventTime(e)<last) return;
    if(source==="pen" && e.buttons===0 && !e.pressure) return;
    last=eventTime(e);
    move(e);
  },true);
  function pointerEnd(e) {
    if(e.pointerId!==pen || source==="touch" || e.pointerType!==source || eventTime(e)<last) return;
    if(e.type==="pointercancel" && touch!==null) {
      source="touch";
      return;
    }
    finish(e);
    clearContact();
  }
  window.addEventListener("pointerup",pointerEnd,true);
  window.addEventListener("pointercancel",pointerEnd,true);
  // Capture loss may be dispatched after the next down with a recycled ID.
  // Only an actual end/cancel or a fresh pen contact ends the stroke.
  function onTouch(e) {
    stop(e);
    const stamp=eventTime(e);
    for(const t of Array.from(e.changedTouches)) {
      if(t.touchType!=="stylus") continue;
      if(e.type==="touchstart") {
        if(!isCanvas(t.target)) continue;
        if(source==="pen" && touch==null && Math.abs(stamp-last)<35) {
          touch=t.identifier;
          continue;
        }
        if(source) abort();
        target=t.target;
        source="touch";
        touch=t.identifier;
        token=-(touch+1);
        last=stamp;
        begin(wrap(e,t,"down"));
      } else if(t.identifier===touch && source) {
        if(e.type==="touchmove") {
          if(source==="pen" && stamp-last<32) continue;
          if(stamp<last) continue;
          last=stamp;
          move(wrap(e,t,"move"));
        } else {
          if(e.type==="touchend" && stamp>=last) finish(wrap(e,t,"up"));
          else if(source==="pen") {touch=null;continue;}
          else finish(null);
          clearContact();
        }
      }
    }
  }
  for(const type of ["touchstart","touchmove","touchend","touchcancel"])
    root.addEventListener(type,onTouch,{passive:false});
  root.addEventListener("contextmenu",stop);
  root.addEventListener("dblclick",stop);
  window.addEventListener("blur",abort);
  window.addEventListener("pagehide",abort);
  document.addEventListener("visibilitychange",()=>{if(document.hidden) abort();});
}
window.addEventListener("beforeunload",e=>{
  if (writing || active) {e.preventDefault();e.returnValue="";}
});
$("size").oninput = e=>$("sizeText").textContent=e.target.value+" px";
$("colors").onclick = e=>{
  if (!e.target.dataset.ink) return;
  ink = e.target.dataset.ink;
  for (const b of $("colors").children) b.setAttribute("aria-pressed",b===e.target);
};
$("grid").onclick = ()=> $("grid").setAttribute("aria-pressed",paper.classList.toggle("dots"));
$("label").oninput = e=>{
  if (!doc) return;
  doc.label = e.target.value;
  if (total) {revision++;draft();}
};
function edit(from,to,sign) {
  const s = from.pop();
  to.push(s); total+=sign*s.points.length;
  revision++;
  redraw(); refresh(); meter(doc.strokes.at(-1)); draft();
}
$("undo").onclick=()=>edit(doc.strokes,redo,-1);
$("redo").onclick=()=>edit(redo,doc.strokes,1);
$("fresh").onclick=()=>{
  if (!doc || ((total || redo.length) && !confirm("新建将替换本机草稿。请先保存需要的记录。继续吗？"))) return;
  newPage();draft();
};
function stop() {
  playing=false;
  cancelAnimationFrame(frame);
  $("play").textContent="▷ 回放";
  redraw(); refresh(); meter(doc.strokes.at(-1));
  statusText("回放结束");
}
$("play").onclick=()=>{
  if (playing) return stop();
  playing=true; refresh(); clear();
  $("play").textContent="□ 停止";
  statusText("原速回放");
  const start=performance.now(), zero=doc.strokes[0].points[0].t;
  let i=0,j=0;
  function tick(now) {
    while(i<doc.strokes.length) {
      const s=doc.strokes[i],p=s.points[j];
      if (p.t-zero>now-start) {frame=requestAnimationFrame(tick);return;}
      draw(s,j++);
      if (j===s.points.length) {j=0;i++;}
    }
    stop();
  }
  frame=requestAnimationFrame(tick);
};
$("files").onclick=()=>{
  if (!doc) return;
  $("summary").textContent=(doc.label||"未命名笔迹")+" · "+doc.strokes.length+" 笔 · "+total+" 点 · 悬停 "+doc.hover.length+" 点";
  for(const id of ["save","json","csv","png"]) $(id).disabled=!total;
  $("result").textContent = total ? "通过当前局域网发送本页 JSON，保留全部采样点。" : "写下第一笔后即可保存。";
  $("menu").showModal();
};
$("save").onclick=async()=>{
  const n=revision;
  $("save").disabled=true;
  $("result").textContent="正在保存…";
  try {
    const res=await uploadInk("save", doc);
    if (res.status!==201) throw Error(res.status);
    $("result").textContent="已保存到电脑 · "+res.text;
    if (revision===n) statusText("已保存到电脑");
  } catch {
    $("result").textContent="未确认保存。请先下载 JSON 原稿，检查同一 Wi-Fi 和电脑服务是否在线。";
  } finally { $("save").disabled=false; }
};
function download(ext,blob) {
  const a=document.createElement("a");
  a.href=URL.createObjectURL(blob);
  a.download=(doc?.label?.trim()||"纸上-"+Date.now())+"."+ext;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(()=>URL.revokeObjectURL(a.href),60000);
}
$("json").onclick=()=>download("json",new Blob([JSON.stringify(doc)],{type:"application/json"}));
$("csv").onclick=()=>{
  const keys=Object.keys(doc.strokes[0].points[0]);
  if (!keys.includes("originalT") && doc.strokes.some(s=>s.points.some(p=>p.originalT!=null)))
    keys.push("originalT");
  const rows=[["stroke","point","tool","ink","baseWidth",...keys].join(",")];
  doc.strokes.forEach((s,i)=>s.points.forEach((p,j)=>rows.push([i+1,j+1,s.tool,s.ink,s.baseWidth,...keys.map(k=>p[k])].join(","))));
  download("csv",new Blob(["\uFEFF"+rows.join("\r\n")],{type:"text/csv"}));
};
$("png").onclick=()=>paper.toBlob(blob=>download("png",blob));
$("mode").onclick=()=>{
  if ((total || redo.length) && !confirm("切换将替换当前草稿。确定已保存需要的笔迹吗？")) return;
  guided=!guided;
  newPage();draft();
};
$("next").onclick=async()=>{
  const msg = text => $("message").textContent=text;
  if(doc.strokes.some(s=>s.tool!=="pen")) return msg("请用 Apple Pencil 重写，鼠标预览不计入样本");
  if(doc.strokes.some(s=>s.interrupted)) return msg("有中断笔画，请撤销该笔或重写");
  const pressures = doc.strokes.flatMap(s=>s.points.filter(p=>p.phase!=="up" && p.pressure!=null).map(p=>p.pressure));
  if (new Set(pressures).size<2) return msg("未检测到压感变化，请从轻到重试写，或使用原生版");
  const percent = n => Math.round(n*100)+"%";
  const range = percent(pressures.reduce((a,b)=>Math.min(a,b)))+"–"+percent(pressures.reduce((a,b)=>Math.max(a,b)));
  const info = doc.strokes.length+" 笔 · "+total+" 点 · 压力 "+range;
  busy=true;refresh();msg("正在保存「"+task.text+"」…");
  try {
    const res=await uploadInk("collect", doc);
    if(res.status===409) return msg("该字已提交。请点重写清除旧草稿，再刷新页面");
    if(res.status===400) return msg("记录不完整或时间异常，请重写");
    if(res.status!==201) throw Error(res.status);
    const previous=task.text;
    task=JSON.parse(res.text);
    newPage(); draft();
    if(task.text) msg("「"+previous+"」已存 · "+info+" · 请写「"+task.text+"」");
    else alert("400 字采集已完成，文件已保存在电脑。");
  } catch {msg("未确认保存，请检查网络后重试。草稿已保留");}
  finally {busy=false;refresh();}
};
new ResizeObserver(resize).observe(sheet);
window.addEventListener("DOMContentLoaded", async()=>{
  try {
    task=await (await fetch("progress")).json();
    if (task && window.openFlow && await window.openFlow(task)) return;
  } catch (error) { console.warn(error); }
  if (!task || task.mode) {
    document.body.textContent="采集页未能加载。请检查电脑连接和 Safari 网站存储，再刷新重试。";
    return;
  }
  bootstrap();
});
