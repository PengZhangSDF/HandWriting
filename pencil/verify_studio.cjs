// Launch the actual recorder with a disposable writer, then simulate pen events.
const {chromium} = require("playwright-core");
const assert = require("node:assert/strict");
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const proc = spawn("python",["-X","utf8","-u","-c",[
  "from tempfile import TemporaryDirectory",
  "from pathlib import Path",
  "import json",
  "from handwriting import profiles",
  "from handwriting.capture import ink_recorder",
  "with TemporaryDirectory() as folder:",
  " p=profiles.Profile('demo','示例',Path(folder))",
  " profiles.activate(p)",
  " session=ink_recorder.Session(p,'127.0.0.1')",
  " review=ink_recorder.Review(p)",
  " print(json.dumps([session.url,review.url]))",
  " input()",
  " session.close()",
  " review.close()",
  " assert ink_recorder.sentence_progress(p)['index']==40",
  " rows=json.loads(ink_recorder.manifest(p,'sentence').read_bytes())",
  " assert len(rows)==40 and sum(len(r['text']) for r in rows)==330",
  " for i,r in enumerate(rows):",
  "  assert r['path']==f'line-{i+1:04d}.json' and r['writer']=='ipad'",
  "  doc=json.loads((ink_recorder.manifest(p,'sentence').parent/r['path']).read_bytes())",
  "  assert doc['source']=='web-pointer' and doc['canvas']['unit']=='css-px'",
  "  assert doc['sentence']['profile']==p.id and doc['sentence']['index']==i",
  " from handwriting.training import ink_training, latin_model",
  " from handwriting.training.ink_r4_train import collect as load_examples",
  " assert ink_training.inventory()['missing']==''",
  " bank=latin_model.collect()",
  " assert len(bank)==100 and all(latin_model.place(c,a[0]).max()>128 for c,a in bank.items())",
  " from tests.r4_samples import CJK",
  " from handwriting.render import ink_r4_refs",
  " ink_r4_refs.alphabet=lambda: CJK",
  " refs,_=load_examples(p,'inkr4-ipad')",
  " assert refs.keys()==set(rows[0]['text']+''.join(r['text'] for r in ink_recorder.records(p,'han')))",
  " assert all(e.shape[1]==4 for e in refs.values())",
  " flat,_=load_examples(p,'inkr4-photo')",
  " assert flat.keys()==refs.keys() and all(e.shape==(96,96) and e.any() for e in flat.values())"
].join("\n")],{cwd:require("node:path").dirname(__dirname),stdio:["pipe","pipe","inherit"]});

async function checkDevices(p, errors) {
  const [test]=await Promise.all([
    p.context().waitForEvent("page"), p.click("#flow a.devices")
  ]);
  test.on("pageerror",e=>errors.push(e.message));
  const posts=[];
  test.on("request",r=>{if(r.method()==="POST") posts.push(r.url());});
  await test.waitForSelector("#trial");
  // Use Chromium's own pen dispatch, including pointer capture.
  const cdp=await test.context().newCDPSession(test);
  const {x,y}=await test.locator("#trial").boundingBox();
  for(const [type,dx,force] of [["mousePressed",20,.1],["mouseMoved",100,.7],["mouseReleased",120,0]]) {
    await cdp.send("Input.dispatchMouseEvent",{type,x:x+dx,y:y+65,button:"left",
      force,buttons:force?1:0,pointerType:"pen",tiltX:30});
  }
  assert.equal(await test.getAttribute("#verdict","data-state"),"ok");
  const results=await test.evaluate(()=>{
    const c=document.getElementById("trial"), r=c.getBoundingClientRect();
    const verdict=()=>document.getElementById("verdict").dataset.state;
    let time=100;
    function emit(type,pressure,buttons,pointerType="pen",button=0) {
      const e=new PointerEvent("pointer"+type,{bubbles:true,pointerType,pointerId:77,buttons,
        button,pressure,clientX:r.left+time,clientY:r.top+60});
      Object.defineProperty(e,"timeStamp",{value:time+=5});
      Object.defineProperty(e,"getCoalescedEvents",{value:()=>{throw Error("unsupported");}});
      c.dispatchEvent(e);
    }
    const states=[];
    emit("down",.5,1,"touch");
    states.push(verdict());
    emit("down",.5,1,"mouse");
    emit("up",0,0,"mouse");
    states.push(verdict());
    emit("down",.5,1);emit("move",.5,1);emit("up",0,0);
    states.push(verdict());
    emit("down",.1,1);emit("move",.8,1);emit("cancel",0,0);
    states.push(verdict());
    // A barrel click followed by tip down/up while the button is still held.
    emit("down",0,2,"pen",2);emit("move",.1,3);emit("move",.8,3);
    emit("move",0,2);emit("up",0,0,"pen",2);
    states.push(verdict());
    // Touch-only iPadOS path, without PointerEvent or coalescing.
    Object.defineProperty(window,"PointerEvent",{value:undefined});
    for(const [type,force] of [["start",.2],["move",.6],["end",0]]) {
      const e=new Event("touch"+type,{cancelable:true,bubbles:true});
      Object.defineProperty(e,"changedTouches",{value:[{target:c,identifier:9,touchType:"stylus",
        clientX:r.left+time,clientY:r.top+50,force}]});
      Object.defineProperty(e,"timeStamp",{value:time+=5});
      c.dispatchEvent(e);
    }
    states.push(verdict());
    return states;
  });
  assert.deepEqual(results,["issue","issue","issue","issue","ok","ok"]);
  await test.setViewportSize({width:540,height:780});
  await test.fill("#filter","Surface");
  assert.match(await test.innerText("tbody"),/Surface Pro/);
  assert.doesNotMatch(await test.innerText("tbody"),/iPad/);
  assert(await test.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(posts,[]);
  await test.close();
  assert.match(await p.innerText("#stats"),/0 笔/);
  assert.equal(await p.innerText("#sync"),"电脑已存 0 句");
  console.log("PASS isolated pressure test, barrel button, touch-only stylus, support list");
}

(async()=>{
  let browser;
  try {
    const exited=once(proc,"exit");
    const [url,review]=JSON.parse((await once(proc.stdout,"data"))[0].toString());
    browser=await chromium.launch({executablePath:process.env.CHROME_BIN || undefined});
    const p=await browser.newPage({viewport:{width:1024,height:690},hasTouch:true});
    const errors=[];
    p.on("pageerror", e=>errors.push(e.message));
    await p.goto(url);
    await p.waitForSelector(".current canvas");
    assert.equal(await p.innerText("#flowTitle"),"示例");
    assert.match(await p.innerText(".current .head"),/今天的风很轻/);
    assert.match(await p.innerText("#position"),/1 \/ 40 句/);
    assert.equal(await p.innerText("#finish"),"保存当前句");
    await checkDevices(p,errors);
    await p.evaluate(()=>{
      const c=document.querySelector(".current canvas");
      for(const buttons of [2,32]) c.dispatchEvent(new PointerEvent("pointerdown",{
        pointerType:"pen",pointerId:72,buttons,button:buttons===32?5:2,bubbles:true}));
    });
    assert.match(await p.innerText("#stats"),/0 笔/);
    await p.evaluate(()=>{
      const c=document.querySelector(".current canvas"), r=c.getBoundingClientRect();
      for(const [phase,x,pressure] of [["down",20,.5],["move",120,.5],["up",130,0]]) {
        const e=new PointerEvent("pointer"+phase,{bubbles:true,pointerType:"pen",pointerId:72,
          button:0,buttons:pressure?1:0,pressure,clientX:r.left+x,clientY:r.top+50});
        Object.defineProperty(e,"timeStamp",{value:x});
        c.dispatchEvent(e);
      }
    });
    await p.click("#finish");
    assert.match(await p.innerText("#tip"),/压感未变化/);
    assert.match(await p.innerText("#position"),/1 \/ 40 句/);
    await p.click("#restartChar");
    const change=async mode=>{
      await p.click(`#studioModes button[data-mode="${mode}"]`);
      await p.waitForSelector(`#studioModes button[data-mode="${mode}"][aria-pressed=true]`);
    };
    const write=async(start,end)=>p.evaluate(async([start,end])=>{
      for(let i=start;i<=end;i++){
        const canvas=document.querySelector('canvas[data-index="'+i+'"]');
        const rect=canvas.getBoundingClientRect();
        const strokes=i===0 && document.querySelector(".sentences") ? 6 : 1;
        for(let j=0;j<strokes;j++) for(const [type,pressure,x] of [["down",.12,18],["move",.42,30],["up",0,46]]){
          canvas.dispatchEvent(new PointerEvent("pointer"+type,{pointerId:i+1,pointerType:"pen",
            buttons:pressure?1:0,button:0,bubbles:true,pressure,clientX:rect.left+x+j*115,clientY:rect.top+50+x/2}));
          await new Promise(resolve=>setTimeout(resolve,2));
        }
      }
    },[start,end]);
    const saved=(n,unit="字")=>p.waitForFunction(([n,unit])=>document.querySelector("#sync").textContent==="电脑已存 "+n+" "+unit,[n,unit]);
    await write(0,1);
    await saved(1,"句");
    await change("han");
    await saved(0);
    await write(0,3);
    await saved(3);
    await p.reload();
    await p.waitForSelector(".current canvas");
    assert.match(await p.innerText("#stats"),/1 笔/);
    await p.click("#finish");
    await saved(4);
    await change("sentence");
    await saved(1,"句");
    assert.match(await p.innerText("#stats"),/1 笔/);
    await write(2,39);
    await p.click("#finish");
    await saved(40,"句");
    await p.goto(url);
    await p.waitForSelector(".sentences.finished #lineComplete");
    await saved(40,"句");
    await change("symbols");
    await p.waitForSelector(".latin .current canvas");
    await write(0,99);
    await p.click("#finish");
    await saved(100);
    await change("han");
    await p.waitForSelector("#flow:not(.latin) .current canvas");
    await saved(4);
    await p.goto(review);
    await p.waitForSelector("#glyphs .marked");
    assert.match(await p.title(),/示例.*字界复核/);
    assert.equal(await p.locator("#lineSelect option").count(),40);
    assert.equal(await p.locator("#glyphs .marked").count(),5);
    await p.click("#saveReviewed");
    await p.waitForFunction(()=>document.querySelector("#status").textContent.includes("已复核并保存"));
    await p.click("#nextLine");
    await p.waitForFunction(()=>document.querySelector("#prompt").textContent.includes("line-0002"));
    assert.deepEqual(errors,[]);
    proc.stdin.end("\n");
    assert.equal((await exited)[0],0);
    console.log("PASS studio recorder, 40 sentences, drafts, local review, mixed training samples, 100 symbols");
  } finally { if(browser) await browser.close();proc.kill(); }
})().catch(err=>{console.error(err);process.exitCode=1;});
