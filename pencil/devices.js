"use strict";

// Keep the trial entirely in memory. Never open the production draft store.
const trial=document.getElementById("trial"), ctx=trial.getContext("2d");
const guide=document.getElementById("guide"), verdict=document.getElementById("verdict");
const reading=document.getElementById("reading"), advice=document.getElementById("advice");
const initial=advice.textContent;
const percent=n=>(100*n).toFixed(1)+"%";
let page, bounds;

function showStatus(text,state="",hint=initial) {
  verdict.textContent=text;
  verdict.dataset.state=state;
  advice.textContent=hint;
}
function reset() {
  page=null;
  trial.width=Math.round(trial.clientWidth*devicePixelRatio);
  trial.height=Math.round(trial.clientHeight*devicePixelRatio);
  ctx.setTransform(trial.width/trial.clientWidth,0,0,trial.height/trial.clientHeight,0,0);
  guide.hidden=false;
  reading.textContent="";
  showStatus("等待压感笔");
}
function point(e,phase,coalesced) {
  const p=appendInk(page,bounds,ctx,e,phase,coalesced);
  if(phase!=="up") reading.textContent=p.pressure==null ? "无压力读数" : "压力 "+percent(p.pressure);
}
function start(e) {
  if(e.pointerType!=="pen") return;
  reset();
  guide.hidden=true;
  page=webPage(trial);
  page.strokes.push({tool:"pen",ink:"#126556",baseWidth:8,points:[]});
  bounds=trial.getBoundingClientRect();
  point(e,"down");
  showStatus("正在试笔");
}
function finish(e,phase) {
  if(!page) return;
  if(phase==="up") point(e,"up");
  const {min,max,count,error}=checkInk(page,{timed:true});
  page=null;
  reading.textContent=count ? count+" 点 · "+percent(min)+" – "+percent(max) : "";
  if(error) showStatus("这次试笔未通过","issue",error+"。请用笔尖连续画线，避免按住侧键。");
  else showStatus("检测到笔输入和变化的压感","ok","可关闭此页，返回录入页书写。建议先保存一个汉字，确认电脑能收到。");
}
function otherInput(kind) {
  if(page) return;
  reset();
  showStatus("只检测到"+kind,"issue","请使用配套压感笔。若已用笔尖书写，请确认配对，改用系统浏览器再试。");
}
trial.addEventListener("pointerdown",e=>{
  if(e.pointerType!=="pen") otherInput(e.pointerType==="mouse"?"鼠标":"触摸");
});
trial.addEventListener("touchstart",e=>{
  if(!Array.from(e.changedTouches).some(t=>t.touchType==="stylus")) otherInput("触摸");
});
bindInk(trial,start,e=>{if(page) sampleMoves(e,point);},finish);
// The observer's initial callback can arrive after the first pen down.
new ResizeObserver(()=>{
  if(trial.width!==Math.round(trial.clientWidth*devicePixelRatio) ||
     trial.height!==Math.round(trial.clientHeight*devicePixelRatio)) reset();
}).observe(trial);

const filter=document.getElementById("filter"), rows=document.querySelectorAll("tbody tr");
const normalize=s=>s.toLowerCase().replace(/[\s-]/g,"").replace(/小米平板/g,"pad");
filter.oninput=()=>{
  const query=filter.value.trim().split(/\s+/).map(normalize);
  let matches=0;
  for(const row of rows) {
    const text=normalize(row.textContent);
    row.hidden=!query.every(word=>text.includes(word));
    if(!row.hidden) matches++;
  }
  document.getElementById("noMatch").hidden=matches>0;
};
