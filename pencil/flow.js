"use strict";

// Each cell owns a paperink page. The first down in the next cell seals it.
// Network acknowledgements never control the movement of the pen.
(() => {
  const lines=$("lines"), rows=[], cells=new Map(), outbox=new Map();
  const studioModes=$("studioModes").querySelectorAll("button");
  let storage, plan, current, index, synced, count, start, width, height;
  let stroke, captured, bounds, surface, dirty=0, sending=false, retry, error="", diskError=false;
  let fast=false, renderFrame=0;
  let sentences=false, unit="字", prefix="flow-";
  let latinMode="", route, studio=false;
  const blind=location.hash==="#blind";
  const targeted=location.hash==="#sentences2";
  const batch3=location.hash==="#sentences3";
  const entryHash=location.hash;
  window.addEventListener("hashchange",()=>{
    if (entryHash!==location.hash && !stroke && !dirty && !diskError) location.reload();
  });
  const key=i=>prefix+i;
  const dbRequest=req=>new Promise((resolve,reject)=>{
    req.onsuccess=()=>resolve(req.result);
    req.onerror=()=>reject(req.error);
  });
  const store=()=>storage.transaction("pages").objectStore("pages");
  const taskFor=i=>({...plan[i],total:plan.length,index:i});
  const message=(text,issue=false)=>{
    $("tip").textContent=text;
    $("tip").classList.toggle("issue",issue);
  };
  function syncStatus() {
    const problem=diskError?"草稿写入失败，请勿关闭":error;
    $("sync").textContent=problem || (outbox.size ? "待同步 "+outbox.size+" "+unit :
      dirty ? "保存中…" : "电脑已存 "+synced+" "+unit);
    $("sync").classList.toggle("issue",!!problem);
    $("position").textContent=(index<plan.length?"第 "+(index+1):"已写 "+index)+" / "+plan.length+" "+unit;
    $("filled").style.width=100*synced/plan.length+"%";
    $("classic").disabled=!!stroke || !!outbox.size || !!dirty || !!current?.strokes.length;
    $("switchFlow").disabled=!!stroke || !!outbox.size || !!dirty || diskError;
    if(studio) for(const button of studioModes)
      button.disabled=button.dataset.mode===route || $("switchFlow").disabled;
  }
  function persist(i,value) {
    try {
      const tx=storage.transaction("pages","readwrite");
      const pages=tx.objectStore("pages");
      if (value) pages.put(value,key(i));
      else pages.delete(key(i));
      dirty++;
      tx.oncomplete=()=>{dirty--;syncStatus();};
      tx.onabort=()=>{dirty--;diskError=true;syncStatus();};
    } catch {diskError=true;syncStatus();}
  }
  async function send() {
    if (sending || !outbox.size) return;
    clearTimeout(retry);
    sending=true;
    try {
      while (outbox.size) {
        const [i,page]=outbox.entries().next().value;
        const response=await uploadInk(route,page);
        if ([409,400,413].includes(response.status)) {
          const issue={409:"冲突",400:"校验未通过",413:"数据过大"}[response.status];
          error="第 "+(i+1)+" "+unit+issue+" · 点此备份";
          return;
        }
        if (response.status!==201) throw Error(response.status);
        const next=JSON.parse(response.text);
        if (!Number.isInteger(next.index) || next.index<=i || next.index>plan.length ||
            next.total!==plan.length) throw Error("No acknowledgement");
        synced=next.index;
        outbox.delete(i);
        persist(i,null);
        error="";
        syncStatus();
      }
    } catch {
      error="待同步 "+outbox.size+" "+unit+" · 点击重试";
      retry=setTimeout(send,4000);
    } finally {sending=false;syncStatus();}
  }
  function controls() {
    const hasInk=!!current?.strokes.length;
    for(const id of ["finish","undoPen","restartChar"]) $(id).disabled=!!stroke || !hasInk;
    $("cellSize").disabled=!!stroke || hasInk;
    syncStatus();
  }
  function stats() {
    renderFrame=0;
    const all=current?.strokes || [];
    const s=all.at(-1), p=s?.points.at(-1)?.phase==="up" ? s.points.at(-2) : s?.points.at(-1);
    $("stats").textContent=index===plan.length?"本次采集完成":
      (sentences?"本"+unit+"  ":"「"+plan[index].text+"」  ")+all.length+" 笔  ·  "+all.reduce((n,s)=>n+s.points.length,0)+" 点"+
      (p?.pressure!=null?"  ·  压力 "+Math.round(p.pressure*100)+"%":"");
  }
  function repaint(cell) {
    const c=cell.canvas, page=cell.page;
    const ctx=c.getContext("2d");
    const w=c.clientWidth, h=c.clientHeight;
    c.width=Math.max(1,Math.round(w*devicePixelRatio));
    c.height=Math.max(1,Math.round(h*devicePixelRatio));
    ctx.setTransform(c.width/(page?.canvas.width||w||1),0,0,c.height/(page?.canvas.height||h||1),0,0);
    if (page) for(const s of page.strokes) s.points.forEach((_,i)=>paintPoint(ctx,s,i));
  }
  function line(row,base) {
    for (const [n,cell] of cells) if(cell.node.parentNode===row) cells.delete(n);
    row.replaceChildren();
    row.dataset.base=base;
    for(let j=0;j<count;j++) {
      const i=base+j;
      const node=document.createElement("div");
      node.className="cell";
      row.append(node);
      if (!plan[i]) continue;
      const head=document.createElement("div"), number=document.createElement("small");
      head.className="head";
      number.textContent=i+1;
      if(sentences) number.textContent=latinMode?(plan[i].split==="holdout"?"留出 ":"参考 ")+(i+1):"第 "+(i+1)+" 句";
      if(latinMode==="glyphs") {
        const t=plan[i].text;
        number.textContent=/[0-9]/.test(t)?"数字":/[A-Z]/.test(t)?"大写":/[a-z]/.test(t)?"小写":"符号";
      }
      head.append(number,plan[i].text);
      if(latinMode==="latin" && plan[i].text==="ID: O0Il1") {
        const note=document.createElement("small");
        note.textContent="大写 O、数字 0、大写 I、小写 l、数字 1";
        head.append(note);
      }
      const pad=document.createElement("div"), canvas=document.createElement("canvas");
      pad.className="pad";
      canvas.dataset.index=i;
      pad.append(canvas); node.append(head,pad);
      cells.set(i,{node,canvas,page:i===index?current:null});
    }
  }
  function highlight() {
    if(sentences || latinMode || studio) {
      $("flow").classList.toggle("finished",index===plan.length);
      $("lineComplete").hidden=index!==plan.length;
    }
    for(const [i,cell] of cells) {
      cell.node.classList.toggle("current",i===index);
      cell.node.classList.toggle("done",i<index);
    }
    stats();controls();
  }
  function layout() {
    if (!fast || stroke) return;
    width=lines.clientWidth;height=lines.clientHeight;
    start=index;
    count=sentences?1:Math.max(2,Math.floor(width/Number($("cellSize").value)));
    line(rows[0],start);
    line(rows[1],start+count);
    for (const cell of cells.values()) repaint(cell);
    highlight();
  }
  function invalid(page) {
    if (!page?.strokes.length) return sentences?"请先从绿色标题下的空白行开始写":"请先写绿色提示格中的字";
    let pressure=null, varied=false;
    for (const s of page.strokes) {
      if(s.interrupted) return "有中断笔画，请撤销或重写本"+unit;
      if(route==="han" && s.points.at(-1).t<=s.points[0].t)
        return "笔画时间过短，请撤销或重写本字";
      for (const p of s.points) {
        if(!Number.isFinite(p.t)) return "采样时间缺失，请检查本"+unit;
        if(route==="han" && (!Number.isFinite(p.rawTime) ||
            (p.phase!=="up" && !Number.isFinite(p.pressure))))
          return "缺少压感或时间记录，请重写本字";
        if(p.phase!=="up" && p.pressure!=null) {
          if (pressure!=null && pressure!==p.pressure) varied=true;
          pressure=p.pressure;
        }
      }
    }
    const dot=latinMode==="glyphs" && ".,:;'\"\x60".includes(page.label) && pressure>0;
    return varied || dot ? "" : "压感未变化，请补写或重写本"+unit;
  }
  function advance() {
    const problem=invalid(current);
    if (problem) {message(problem,true);return false;}
    const done=index;
    outbox.set(done,current);
    persist(done,{ready:true,page:current});
    current=null;
    index++;
    // Recycle only the row behind the pen. Never replace the new event target.
    if(index<plan.length && (index-start)%count===0) {
      const previous=rows.find(r=>Number(r.dataset.base)!==index);
      if (previous) {
        line(previous,index+count);
        for(const cell of cells.values()) if(cell.node.parentNode===previous) repaint(cell);
      }
    }
    highlight();
    message(index===plan.length?"全部写完，请等电脑确认保存后再关闭。":
      sentences?(index+1===plan.length?"最后一"+unit+"，写完点「保存当前"+unit+"」":"已收第 "+index+" "+unit+"，写完这行后直接接下一行"):
      "已收「"+plan[done].text+"」 · 继续写「"+plan[index].text+"」"+(index+1===plan.length?"，写完请点保存当前字":""));
    setTimeout(send,0);
    return true;
  }
  function pageFor(cell) {
    return {
      schema:"paperink/1",source:"webkit-pointer",label:plan[index].text,
      [sentences?"sentence":"task"]:taskFor(index),
      created:new Date().toISOString(),epochMs:epoch,
      canvas:{width:cell.canvas.clientWidth,height:cell.canvas.clientHeight,unit:"css-px"},
      device:{pixelRatio:devicePixelRatio,userAgent:navigator.userAgent,secureContext:isSecureContext,
        coalesced:"getCoalescedEvents" in PointerEvent.prototype},
      strokes:[],hover:[]
    };
  }
  function point(e,phase,coalesced=false) {
    const p=sample(e,phase,bounds,"pen",current);
    const pts=stroke.points, prev=pts.at(-1);
    p.coalesced=coalesced;
    p.width=phase==="up" && prev && !p.pressure ? prev.width :
      stroke.baseWidth*(p.pressure==null?.6:.12+.88*Math.pow(p.pressure,.7));
    timePoint(p,prev,prev ?? current.strokes.at(-2)?.points.at(-1));
    pts.push(p);
    paintPoint(surface,stroke,pts.length-1);
  }
  function startPen(e) {
    if (stroke || e.pointerType==="touch" || !e.target.matches("canvas") || index>=plan.length) return;
    e.preventDefault();
    if (e.pointerType!=="pen") return message("连续采集仅记录 Apple Pencil",true);
    const i=Number(e.target.dataset.index);
    if (i!==index && i!==index+1) return message("请按顺序写绿色格「"+plan[index].text+"」",true);
    if (i===index+1 && !advance()) return;
    const cell=cells.get(i);
    if (!current) {current=pageFor(cell);cell.page=current;}
    captured=e.pointerId;
    bounds=cell.canvas.getBoundingClientRect();
    surface=cell.canvas.getContext("2d");
    stroke={tool:"pen",ink:"#1c2a38",baseWidth:Number($("penSize").value),points:[]};
    current.strokes.push(stroke);
    point(e,"down");
    if($("tip").classList.contains("issue")) message(sentences?"换行落笔即保存，句中停顿不限时。":"写完直接落笔到下一格，停笔不会提交。");
    controls();
    if(!renderFrame) renderFrame=requestAnimationFrame(stats);
  }
  function movePen(e) {
    if (!stroke) {
      if (e.pointerType==="pen" && !e.buttons && e.target===cells.get(index)?.canvas) {
        const cell=cells.get(index);
        if (!current) { current=pageFor(cell);cell.page=current; }
        current.hover.push(sample(e,"hover",cell.canvas.getBoundingClientRect(),"pen",current));
      }
      return;
    }
    if(e.pointerId!==captured) return;
    const batch=e.getCoalescedEvents?.() || [];
    if(batch.length) for(const q of batch) point(q,"move",true);
    else point(e,"move");
    if(!renderFrame) renderFrame=requestAnimationFrame(stats);
  }
  function lift(e) {
    if(!stroke || (e && e.pointerId!==captured)) return;
    if(e?.type==="pointerup") point(e,"up");
    else {
      stroke.interrupted=true;
      stroke.cancelTime=epoch-current.epochMs+(e ? eventTime(e) : performance.now());
      message("本笔中断，请撤销后补写",true);
    }
    stroke=null;captured=null;
    persist(index,{ready:false,page:current});
    controls();stats();
    if(width!==lines.clientWidth || height!==lines.clientHeight) layout();
  }
  bindInk(lines,startPen,movePen,lift);
  window.addEventListener("beforeunload",e=>{
    if(fast && (stroke || dirty || (diskError && outbox.size))) {e.preventDefault();e.returnValue="";}
  });
  window.addEventListener("online",send);
  $("sync").onclick=()=>{
    if(error.includes("备份")) download("json",new Blob([JSON.stringify([...outbox.values()])],{type:"application/json"}));
    else send();
  };
  $("cellSize").onchange=layout;
  $("finish").onclick=advance;
  function erase(all) {
    if(stroke || !current) return;
    current.strokes.pop();
    if(all || !current.strokes.length) current=null;
    const cell=cells.get(index);
    cell.page=current;
    persist(index,current?{ready:false,page:current}:null);
    repaint(cell);highlight();
    message("继续写「"+plan[index].text+"」，写好后直接写下一"+(sentences?"行":"格")+"。");
  }
  $("restartChar").onclick=()=>erase(true);
  $("undoPen").onclick=()=>erase(false);
  $("classic").onclick=()=>{location.hash="classic";location.reload();};
  function changeMode(hash) {location.hash=hash;location.reload();}
  $("toSentence").onclick=()=>{if(!active && !writing && !busy) changeMode("sentences");};
  $("toSentence3").onclick=()=>{if(!active && !writing && !busy) changeMode("sentences3");};
  $("switchFlow").onclick=()=>changeMode(latinMode?(sentences?"glyphs":"latin"):(sentences?"characters":"sentences"));
  for(const button of studioModes)
    button.onclick=()=>changeMode(button.dataset.mode==="sentence"?"sentences":button.dataset.mode);
  $("fast").onclick=()=>{
    if(total || active || busy) return statusText("请先提交当前字或新建空白页");
    location.hash=""; location.reload();
  };
  new ResizeObserver(()=>{
    if(fast && (width!==lines.clientWidth || height!==lines.clientHeight)) layout();
  }).observe(lines);

  window.openFlow=async progress=>{
    if(!progress.mode && location.hash==="#classic") return false;
    studio=!!progress.studio;
    if(studio) {
      if(location.hash==="#han" || location.hash==="#symbols")
        progress=await (await fetch(location.hash.slice(1)+"-progress")).json();
      $("flow").classList.add("studio");
      $("studioModes").hidden=false;
      $("switchFlow").hidden=true;
      for(const button of studioModes)
        button.setAttribute("aria-pressed",String(button.dataset.mode===progress.mode));
      $("lineComplete").querySelector("p").textContent="等电脑确认保存后，可在上方切换录入内容或回工作室训练。";
    }
    const profileSentences=progress.mode==="sentence";
    sentences=profileSentences || blind || batch3 || targeted || location.hash==="#sentences" || (!progress.text && location.hash!=="#characters");
    if(studio && !profileSentences) {
      const symbols=progress.mode==="symbols";
      sentences=false;
      latinMode=symbols?"glyphs":"";
      prefix="studio-"+progress.profile+"-"+progress.mode+"-";
      plan=progress.prompts.map(([split,text])=>({split,text,profile:progress.profile}));
      document.title=$("flowTitle").textContent=progress.name+(symbols?" · 英数符号":" · 汉字");
      $("flow").classList.toggle("latin",symbols);
      $("classic").hidden=true;
      $("lineComplete").querySelector("h2").textContent=(symbols?"英数符号":"汉字")+"录入完成";
      message("每格一字，落笔到下一格自动保存。暂停前点「保存当前字」。");
    } else if(progress.mode && !profileSentences) {
      if(location.hash==="#glyphs") progress=await (await fetch("glyphs-progress")).json();
      latinMode=progress.mode;
      sentences=latinMode==="latin";
      unit=sentences?"组":"字";
      prefix="latin-v1-"+progress.profile+"-"+latinMode+"-";
      plan=progress.prompts.map(([split,text])=>({split,text,profile:progress.profile}));
      $("flowTitle").textContent=progress.name+(sentences?" · 英数连写":" · 英数单字");
      $("flow").classList.add("latin");
      $("classic").hidden=true;
      $("switchFlow").textContent=sentences?"选写单字":"返回连写";
      $("lineComplete").querySelector("h2").textContent=sentences?"48 组连写完成":"100 个单字完成";
      $("lineComplete").querySelector("p").textContent="请等右上角显示电脑已存 "+plan.length+" "+unit+"，再关闭页面。";
      if(sentences) {
        $("flow").classList.add("sentences");
        $("sizeLabel").hidden=true;
        $("restartChar").textContent="重写本组";
        $("finish").textContent="保存当前组";
        message("每行照写一组，按平时习惯连写。换行自动保存，最后一组点保存。");
      } else {
        message("每格一个字符，按平时大小写在基线上。请区分大小写、数字和符号。");
      }
    } else if(sentences) {
      unit="句";prefix=batch3?"sentence-batch3-v1-":targeted?"sentence-batch2-v1-":"sentence-v1-";
      $("flowTitle").textContent=batch3?"部件覆盖 · 第3批":targeted?"专项连写 · 第2批":"整句连写";
      $("classic").hidden=true;
      $("sizeLabel").hidden=true;
      $("restartChar").textContent="重写本句";
      $("finish").textContent="保存当前句";
      $("switchFlow").textContent=progress.text?"单字采集":"自由书写";
      $("flow").classList.add("sentences");
      message("一行写一句，换行落笔自动保存。停写前点「保存当前句」。");
      if(profileSentences) {
        prefix="profile-sentence-v1-"+progress.profile+"-";
        document.title=$("flowTitle").textContent=progress.name+" · 中文整句连写";
        $("switchFlow").hidden=true;
        plan=progress.prompts.map(([split,text])=>({split,text,profile:progress.profile}));
      } else {
        if(blind) {
          prefix="blind-v1-";
          $("flowTitle").textContent="长句盲测";
          $("switchFlow").hidden=true;
          message("仅用于验收，按平时速度自然书写。最后三句为重复对照。");
        }
        const [data,status]=await Promise.all((blind?["blind.json","blind-progress"]:batch3?["sentence-batch3.json","sentence3-progress"]:targeted?["sentence-batch2.json","sentence2-progress"]:["sentences.json","sentence-progress"]).map(async path=>(await fetch(path)).json()));
        plan=data.map(text=>({text,split:blind?"blind":batch3?"batch3":"sentence"}));
        progress=status;
      }
    } else {
      if (!progress.text) return false;
      $("fast").hidden=false;
      const data=await (await fetch("plan.json")).json();
      plan=Object.entries(data).flatMap(([split,chars])=>Array.from(chars,text=>({split,text})));
    }
    route=progress.mode || (blind?"blind":batch3?"sentence3":targeted?"sentence2":sentences?"sentence":"collect");
    if(studio) $("flowTitle").textContent=progress.name;
    if((plan[progress.index]?.text??"")!==progress.text || plan.length!==progress.total) return false;
    const req=indexedDB.open("paperink-v1",1);
    req.onupgradeneeded=()=>req.result.createObjectStore("pages");
    storage=await dbRequest(req);
    if(!progress.mode && !sentences && await dbRequest(store().get("current"))) return false;
    index=synced=progress.index;
    const keys=await dbRequest(store().getAllKeys());
    for(const k of keys.filter(k=>String(k).startsWith(prefix)).sort((a,b)=>+a.slice(prefix.length)-b.slice(prefix.length))) {
      const i=Number(k.slice(prefix.length));
      if(i<synced) continue;
      const item=await dbRequest(store().get(k));
      if(!item || i!==index || item.page.label!==plan[i]?.text) break;
      repairTimeline(item.page);
      if(!item.ready) {current=item.page;break;}
      outbox.set(i,item.page);
      index++;
    }
    fast=true;
    document.body.classList.add("continuous");
    $("flow").hidden=false;
    for(let i=0;i<2;i++) {
      const row=document.createElement("div");
      row.className="line";rows.push(row);lines.append(row);
    }
    layout();
    if(current) message("已恢复「"+plan[index].text+"」草稿，可接着写。");
    send();
    return true;
  };
})();
