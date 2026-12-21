"use strict";

// The recorder and the local pen test use exactly the same events and brush.
const epoch = performance.timeOrigin || Date.now() - performance.now();
const finite = n => Number.isFinite(n) ? n : null;

function webPage(canvas) {
  return {
    schema:"paperink/1", source:"web-pointer", created:new Date().toISOString(), epochMs:epoch,
    canvas:{width:canvas.clientWidth,height:canvas.clientHeight,unit:"css-px"},
    device:{pixelRatio:devicePixelRatio,userAgent:navigator.userAgent,secureContext:window.isSecureContext,
            coalesced:typeof window.PointerEvent?.prototype.getCoalescedEvents==="function"},
    strokes:[],hover:[]
  };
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
function sample(e, phase, rect, tool, page) {
  const t = epoch-page.epochMs+eventTime(e);
  const pen = tool === "pen";
  return {
    x:(e.clientX-rect.left)*page.canvas.width/rect.width,
    y:(e.clientY-rect.top)*page.canvas.height/rect.height,
    clientX:e.clientX,clientY:e.clientY,t,rawTime:e.timeStamp,phase,inputSource:e.inputSource||"pointer",
    pressure:pen && e.pressure>=0 && e.pressure<=1 ? finite(e.pressure) : null,
    tiltX:pen ? finite(e.tiltX) : null,tiltY:pen ? finite(e.tiltY) : null,
    altitude:pen ? finite(e.altitudeAngle) : null,azimuth:pen ? finite(e.azimuthAngle) : null,
    contactWidth:finite(e.width),contactHeight:finite(e.height),buttons:e.buttons
  };
}

function appendInk(page,rect,ctx,e,phase,coalesced=false) {
  const stroke=page.strokes.at(-1), pts=stroke.points, prev=pts.at(-1);
  const p=sample(e,phase,rect,stroke.tool,page);
  p.coalesced=coalesced;
  // Only the rendered width carries over on release. Never infer pressure.
  p.width=phase==="up" && prev && !p.pressure ? prev.width :
    stroke.baseWidth*(p.pressure==null ? .6 : .12+.88*Math.pow(p.pressure,.7));
  timePoint(p,prev,prev ?? page.strokes.at(-2)?.points.at(-1));
  pts.push(p);
  paintPoint(ctx,stroke,pts.length-1);
  return p;
}

function sampleMoves(e,append) {
  // Coalescing is optional, including on LAN HTTP and some embedded browsers.
  let batch;
  try { batch=e.getCoalescedEvents?.(); } catch { /* use the dispatched event */ }
  if(batch?.length) for(const q of batch) append(q,"move",true);
  else append(e,"move");
}

function checkInk(page,{dot=false,timed=false}={}) {
  let min=Infinity,max=-Infinity,count=0;
  for(const s of page.strokes) {
    if(s.tool!=="pen") return {error:"请使用压感笔，鼠标只能预览"};
    if(s.interrupted || s.points.at(-1)?.phase!=="up") return {error:"有中断笔画，请撤销或重写"};
    if(timed && s.points.at(-1).t<=s.points[0].t) return {error:"笔画时间过短，请撤销或重写"};
    for(const p of s.points) {
      if(!Number.isFinite(p.t) || !Number.isFinite(p.rawTime)) return {error:"缺少采样时间，请重写"};
      if(p.phase==="up") continue;
      if(!Number.isFinite(p.pressure) || p.pressure<0 || p.pressure>1)
        return {error:"浏览器未提供有效压感，请换浏览器试笔"};
      min=Math.min(min,p.pressure);
      max=Math.max(max,p.pressure);
      count++;
    }
  }
  // Match paperink.parse's pressure mask. Tiny static punctuation can be a tap.
  const error=max-min>=1e-5 || (dot && max>0) ? "" : "压感未变化，请从轻到重试写或换浏览器";
  return {min,max,count,error};
}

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
  function tipPressed(e) {
    // Buttons 2 and 32 are the barrel and eraser. Some browsers omit the
    // buttons bitmask on genuine pen events while reporting tip pressure.
    if(e.buttons===0) return e.button<=0 && e.pressure>0;
    return (e.buttons&1)!==0 && (e.buttons&32)===0;
  }
  function pointerStart(e) {
    if(!isCanvas(e.target) || !["pen","mouse"].includes(e.pointerType)) return;
    if(e.pointerType==="mouse" && (source || e.button!==0 || e.sourceCapabilities?.firesTouchEvents)) return;
    if(e.pointerType==="pen" && !tipPressed(e)) return;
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
    // Keep Windows pen moves on this canvas when the tip crosses its edge.
    try { target.setPointerCapture?.(pen); } catch { /* window listeners still work */ }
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
    if(source==="pen" && !tipPressed(e)) {
      // Releasing the tip with the barrel button held emits move, not up.
      if(e.button===0 && e.buttons===2) {
        finish(e,"up");
        clearContact();
      }
      return;
    }
    last=eventTime(e);
    move(e);
  },true);
  function pointerEnd(e) {
    if(e.pointerId!==pen || source==="touch" || e.pointerType!==source || eventTime(e)<last) return;
    if(e.type==="pointercancel" && touch!==null) {
      source="touch";
      return;
    }
    finish(e,e.type==="pointerup"?"up":"cancel");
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
          if(e.type==="touchend" && stamp>=last) finish(wrap(e,t,"up"),"up");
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
