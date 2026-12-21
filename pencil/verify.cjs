// Run from pencil/ with Playwright available. All data goes to a temporary folder.
const {chromium} = require("playwright-core");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const server = spawn("python", ["-u","-c", [
  "from server import server","import tempfile","from pathlib import Path",
  "with tempfile.TemporaryDirectory() as folder:",
  " with server('127.0.0.1',0,Path(folder)) as s:",
  "  print('http://'+s.host+s.prefix)",
  "  s.timeout=.1",
  "  while not list(Path(folder).glob('*.json')): s.handle_request()",
  "  print('saved',len(list(Path(folder).glob('*.json'))))"
].join("\n")],{cwd:__dirname,stdio:["ignore","pipe","inherit"]});
(async()=>{
  let browser;
  try {
    const url=(await once(server.stdout,"data"))[0].toString().trim();
    browser=await chromium.launch({executablePath:process.env.CHROME_BIN || undefined});
    const page=await browser.newPage({viewport:{width:1194,height:744},hasTouch:true});
    const errors=[];
    page.on("pageerror",e=>{console.error(e);errors.push(e.message)});
    page.setDefaultTimeout(4500);
    await page.goto(url+"#classic");
    await page.waitForFunction(()=>!!doc);
    await page.evaluate(()=>{
      const r=paper.getBoundingClientRect();
      function emit(name,type,x,y,pressure,id=1,events) {
        const e=new PointerEvent("pointer"+name,{pointerType:type,pointerId:id,
           button:0,buttons:pressure?1:0,clientX:r.x+x,clientY:r.y+y,pressure,tiltX:22,tiltY:15});
        if(events) Object.defineProperty(e,"getCoalescedEvents",{value:()=>events});
        paper.dispatchEvent(e);
        return e;
      }
      emit("down","touch",5,5,.5,3);
      emit("move","pen",60,40,0);
      emit("down","pen",80,85,.12);
      emit("move","touch",8,8,.5,3);
      const batch=[1,2].map(i=>new PointerEvent("pointermove",{pointerType:"pen",pointerId:1,
        buttons:1,clientX:r.x+80+i*10,clientY:r.y+85,pressure:.2*i}));
      emit("move","pen",100,85,.4,1,batch);
      for(let i=1;i<=120;i++) emit("move","pen",100+i*4,85+45*Math.sin(i/12),.5+.44*Math.sin(i/15));
      emit("up","pen",580,60,0);
      emit("down","pen",150,300,.5);
      emit("cancel","pen",0,0,0);
    });
    assert.equal(await page.innerText("#count"),"2");
    await page.click("#undo");
    assert.equal(await page.innerText("#count"),"1");
    await page.click("#redo");
    await page.waitForFunction(()=>document.getElementById("status").textContent==="草稿在本机");
    await page.reload();
    await page.waitForFunction(()=>!!doc);
    await page.waitForFunction(()=>document.getElementById("count").textContent==="2");
    await page.click("#play");
    await page.waitForFunction(()=>document.getElementById("status").textContent==="回放结束");
    assert.equal(await page.innerText("#char"),"永");
    await page.click("#next");
    assert.match(await page.innerText("#message"),/中断/);
    await page.setViewportSize({width:820,height:1100});
    await page.click("#files");
    for(const ext of ["json","csv","png"]) {
      const [download] = await Promise.all([page.waitForEvent("download"),page.click("#"+ext)]);
      const bytes=fs.readFileSync(await download.path());
      if(ext==="json") {
        const record=JSON.parse(bytes);
        assert.equal(record.strokes.length,2);
        assert.equal(record.hover.length,1);
        const pts=record.strokes[0].points;
        assert.equal(pts.length,124);
        assert(pts[1].coalesced && pts[2].coalesced);
        assert(pts[1].width<pts[2].width && pts[1].pressure<pts[2].pressure);
        assert.equal(pts[0].tiltX,22);
        assert.equal(pts.at(-1).phase,"up");
        assert.equal(record.strokes[1].interrupted,true);
        assert.equal(record.strokes[1].points.length,1);
      }
      if(ext==="csv") assert.equal(bytes.toString().split("\n").length,126);
      if(ext==="png") assert.equal(bytes.toString("ascii",1,4),"PNG");
    }
    await page.click("form button");
    await page.click("#undo");
    await page.click("#next");
    await page.waitForFunction(()=>document.getElementById("char").textContent==="木");
    await page.reload();
    await page.waitForFunction(()=>document.getElementById("char").textContent==="木");
    assert.equal(await page.innerText("#count"),"0");
    await page.click("#mode");
    const box=await page.locator("#paper").boundingBox();
    await page.mouse.move(box.x+25,box.y+25);
    await page.mouse.down();
    await page.mouse.move(box.x+55,box.y+55);
    await page.mouse.up();
    await page.click("#files");
    await page.click("#save");
    await page.waitForFunction(()=>document.getElementById("result").textContent.includes("已保存到电脑"));
    console.log(await page.innerText("#result"));
    await page.context().setOffline(true);
    await page.click("#save");
    await page.waitForFunction(()=>document.getElementById("result").textContent.includes("未确认"));
    assert.deepEqual(errors,[]);
    console.log("PASS: pen samples, rejection of touch, replay, interruption, persistence, downloads, upload and offline fallback");
  } finally { if(browser) await browser.close();server.kill(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
