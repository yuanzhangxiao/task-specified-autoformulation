(() => {
"use strict";
const $ = id => document.getElementById(id);
const d = JSON.parse($("data").textContent);
$("data").remove();
const groupNames = {
  simulated:"All simulations", included:"Main map available", outside:"Main map outside the library",
  transfer:"Earlier simulator families", physical:"Earlier devices", daisy:"Additional measured devices"
};
const caption = {
  D:"Numerical only", s00:"Guided only", s18:"Fixed 18/6", fixed:"Learned fixed", late:"Same parent",
  learned:"Adaptive", guarded:"Adaptive after 18", local:"Projected gain", race:"Race", switch:"Single switch"
};
const green="#006d62", blue="#355fa0", purple="#874f9e", grey="#172937", amber="#a3471f";
const methods=["learned","s18","D","s00","fixed","guarded","race","local"];
const groups = Object.keys(groupNames).filter(x=>d.tables[x]);
const nfmt = v=>v.toLocaleString("en-US");
function f(v,p=5) {
  if(v==null||!Number.isFinite(v))return "—";
  if(!v)return "0";
  if(Math.abs(v)<0.5*Math.pow(10,-p)||Math.abs(v)>=1e5)return v.toExponential(2);
  return v.toFixed(p);
}
function sig(v,p=5){return (v>0?"+":"")+f(v,p);}
function short(v,p=4) {
  if(!Number.isFinite(v))return "—";
  return Number(v.toPrecision(p)).toString();
}
function el(tag,txt,cls) {
  const node=document.createElement(tag);
  if(cls)node.className=cls;
  if(txt!=null)node.textContent=txt;
  return node;
}
function options(target, entries, selected) {
  const c=$(target);
  c.replaceChildren(...entries.map(([key,label])=>new Option(label,key)));
  if(entries.some(([key])=>String(key)===String(selected)))c.value=String(selected);
}
function words(target,text){ $(target).textContent=text; }
function table(tab,headers,rows,focus=-1) {
  const h=el("thead"), b=el("tbody"), head=el("tr");
  for(const x of headers)head.append(el("th",x));
  h.append(head);
  rows.forEach((r,i)=>{
    const tr=el("tr",null,i===focus?"pick":"");
    r.forEach(c=>{
      const td=el("td");
      if(c instanceof Node)td.append(c); else td.textContent=c;
      tr.append(td);
    });
    b.append(tr);
  });
  tab.replaceChildren(h,b);
}
const ci=v=>v.ci?" The paired 95% interval is ["+sig(v.ci[0])+", "+sig(v.ci[1])+"].":"";
const ties=v=>v.lower+" / "+v.tie+" / "+v.higher;
const pair=(a,b)=>a+" "+b+(a===1?"":"s");
const comparisonName=()=>caption[$("versus").value];
let g,arm,tab,metrics,unit,all,items,current,active=[],spent=24;
let hidden=new Set();
function fillSummary(){
  g=$("population").value;
  arm=$("arm").value;
  tab=d.tables[g];
  metrics=tab[arm];
  unit=$("budget").value;
  const score=m=>metrics.method[m][unit], better=score("learned");
  const effect=better.against.s18;
  const isSmall=g==="physical"||g==="daisy";
  const main=!d.development && g==="simulated" && arm==="LF" && unit==="primary";
  const hint=d.development?"Calibration replay with each system excluded from its own policy. ":
    main?"Prespecified primary contrast. ":unit==="primary"?"Descriptive comparison. ":"Sensitivity check. ";
  words("panelNote",hint + pair(tab.n,"system")+" with two Qwen seeds each. "+
    (isSmall?"Individual equipment records are shown separately below.": "Both seeds are averaged before comparison."));
  const title=effect.mean===0?"The adaptive and fixed rules tie on mean NMSE":
    "Adaptive allocation gives "+f(Math.abs(effect.mean))+(effect.mean<0?" lower":" higher")+" mean NMSE than 18/6";
  $("headline").replaceChildren(el("h2",title));
  const info=[["Adaptive",f(better.error),"Observed fit feedback"],
    ["Fixed 18/6",f(score("s18").error),"Three numerical rounds first"],
    ["Numerical only",f(score("D").error),"No Qwen requests"],
    ["Guided only",f(score("s00").error),"Qwen from the first round"]];
  $("metrics").replaceChildren(...info.map(it=>{
    const box=el("div",null,"metric");
    box.append(el("strong",it[0]),el("span",it[1],"big"),el("small",it[2]));
    return box;
  }));
  let body="Compared with 18/6, adaptive allocation had lower error on "+effect.lower+" systems, tied on "+effect.tie+
    " and had higher error on "+effect.higher+"."+ci(effect);
  if(effect.ci && effect.ci[0]<0 && effect.ci[1]>0)
    body+=" These data are compatible with either direction of the average difference.";
  const versusD=better.against.D;
  body+=" Against numerical search alone, the mean difference is "+sig(versusD.mean)+"."+ci(versusD);
  words("contrast",body);
  table($("comparison"),["Method","Mean NMSE","Median","Lower / tie / higher vs D","Fits","Trials","Guided fits","Nominations"],methods.map(method=>{
    const r=score(method);
    return [caption[method],f(r.error),f(r.median),method==="D"?"Reference":ties(r.against.D),
      unit==="primary"?r.slots.toFixed(0):r.slots.toFixed(2),f(r.trials,1),f(r.guided,2),f(r.sponsored,2)];
  }),0);
  words("how",(unit==="primary"?"Each strategy pays for 24 distinct fits per output and seed, up to 24 parameter trials per fit.":
    "All strategies use the same realized trial cap for each output. A partially completed final fit may spend the last trials. The planned 18/6 split may end early.")+
    " Counts are averages. Nominations count candidates granted priority by Qwen. Guided fits include ordinary edits as well. Lower NMSE is better.");
}
function pathBars(){
  const paths=new Map();
  for(const c of items)for(const seed of [617,829]){
    const rec=c.cases[arm+seed+"_learned"];
    const text=rec.route.map(x=>x.d+"N "+(6-x.d)+"G").join("   ·   ");
    paths.set(text,(paths.get(text)||0)+1);
  }
  const count=2*items.length;
  const blocks=Array.from(paths).sort((a,b)=>b[1]-a[1]).map(([text,tally])=>{
    const box=el("div",null,"route"),track=el("div",null,"bar"),mark=el("i");
    mark.style.width=tally/count*100+"%";
    track.append(mark);
    box.append(el("b",text),track,el("span",tally+" / "+count));
    return box;
  });
  $("pathTable").replaceChildren(...blocks);
  if(d.exchange[g]){
    const ex=d.exchange[g][arm].learned;
    const mix=ex.error, base=metrics.method.s18.primary.error;
    const a=el("p","Using the same mix of schedules but distributing them at random across these systems gives expected NMSE "+f(mix.mixed,6)+". The rule achieved "+f(mix.online,6)+". Matching schedules to systems changed mean error by "+sig(mix.difference,6)+"."+ci(mix),"inset");
    const b=el("p","Of the "+sig(mix.online-base,6)+" total difference from fixed 18/6, "+
       sig(mix.mixed-base,6)+" comes from the schedule mix. Random reassignment preserves the 24-fit budget. Its average parameter trial count is "+f(ex.trials.mixed,1)+" compared with "+f(ex.trials.online,1)+" online.","note");
    $("swap").replaceChildren(a,b);
  }else{
    $("swap").replaceChildren(el("p","These are whole-system exclusion replays. Each system is evaluated with a rule calibrated on the other systems. The schedule exchange diagnostic is reserved for fresh data.","note"));
  }
  words("ruleText", d.development?"The available decision tests use only paid internal errors and projections. The particular rule can vary across these earlier systems.":
    "After four common fits, buy two guided fits. If the guided search leads on the internal score at six, "+
    (arm==="LF"?"buy four numerical and two guided. At twelve finish with the guided search if it still leads, or with numerical fits otherwise.":
      "finish with numerical fits.")+" If it does not lead at six, keep advancing the guided search through fit 18. Finish with the guided search only if it leads at that checkpoint. Here a lead must exceed the tie tolerance.");
  const countMiss=metrics.method.learned.beyond;
  let floor="By replaying both complete searches after the decision we can compute the best attainable internal score. The adaptive rule missed that score by more than the tolerance on at least one run in "+
    countMiss+" of "+tab.n+" systems. This measures a missed opportunity during training. It does not bound forecast error.";
  if(!d.development&&g==="simulated"&&arm==="LF")floor+=" Under independence across systems, the one-sided 95% upper bound on this probability for the simulated mix is "+f(100*tab.diagnostic_risk_upper,1)+"%.";
  words("floor",floor);
}
function svg(tag, attrs={}, text=null) {
  const n=document.createElementNS("http://www.w3.org/2000/svg",tag);
  Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));
  if(text!==null)n.textContent=text;
  return n;
}
function draw(id, x, layers, index, label, opts={}) {
  const parent=$(id),w=Math.max(282,parent.clientWidth-10),h=opts.tall?310:w<600?222:245;
  const margin={l:w<490?58:78,r:w<490?27:42,t:27,b:44};
  const width=w-margin.l-margin.r, height=h-margin.t-margin.b;
  const s=svg("svg",{viewBox:"0 0 "+w+" "+h,role:"img","aria-label":label});
  const ns=layers.flatMap(r=>r.v);
  let min=Math.min(...ns),max=Math.max(...ns);
  if(min===max){min-=Math.max(0.01,Math.abs(min)*0.09);max+=Math.max(0.01,Math.abs(max)*0.09);}
  const pad=(max-min)*0.055;min-=pad;max+=pad;
  if(opts.positive&&min<0)min=0;
  const xs=t=>margin.l+width*(t-x[0])/Math.max(1,x.at(-1)-x[0]);
  const ys=v=>margin.t+height*(max-v)/(max-min);
  const line=(x1,y1,x2,y2,stroke,dash="")=>s.append(svg("line",{x1,y1,x2,y2,stroke,"stroke-dasharray":dash}));
  const text=(x,y,v,anchor="start",color="#536677")=>s.append(svg("text",{x,y,"text-anchor":anchor,fill:color,"font-size":w<480?10:12},v));
  text(12,15,label);
  const p=Math.max(3, Math.ceil(Math.log10(1+Math.abs(max)/(max-min)))+2);
  for(let i=0;i<=4;i++){
    const v=min+(max-min)*i/4, y=ys(v);
    line(margin.l,y,w-margin.r,y,"#e1e7e9");
    text(margin.l-8,y+4,short(v,Math.min(7,p)),"end");
  }
  const ticks=w<520?4:6;
  for(let i=0;i<=ticks;i++){
    const t=x[Math.round((x.length-1)*i/ticks)];
    text(xs(t),h-margin.b+18,t,"middle");
  }
  text(w/2,h-5,opts.axis||"Sample","middle");
  if(min<0&&max>0)line(margin.l,ys(0),w-margin.r,ys(0),"#a8b6bc","4 3");
  for(const layer of layers){
    const positions=layer.v.map((v,i)=>xs(x[i]).toFixed(2)+","+ys(v).toFixed(2));
    const paint={stroke:layer.color,"stroke-linejoin":"round","stroke-linecap":"round","stroke-width":layer.size||2.3,fill:"none"};
    if(layer.dash)paint["stroke-dasharray"]=layer.dash;
    s.append(svg("polyline",{...paint, points:positions.join(" ")}));
    if(layer.dots&&layer.v.length<150)layer.v.forEach((v,i)=>{
      s.append(svg("circle",{cx:xs(x[i]),cy:ys(v),fill:layer.color,r:layer.radius||2.4}));
    });
  }
  const cursor=xs(x[index]);
  line(cursor,margin.t,cursor,h-margin.b,"#617684","4 3");
  for(const layer of layers) s.append(svg("circle",{cx:cursor,cy:ys(layer.v[index]),r:4.3,stroke:"white","stroke-width":1.5,fill:layer.color}));
  if(opts.seek){
    s.style.cursor="crosshair";
    parent.onpointerdown=ev=>{
      const box=s.getBoundingClientRect();
      const frac=((ev.clientX-box.left)*w/box.width-margin.l)/width;
      const near=x[0]+Math.max(0,Math.min(1,frac))*(x.at(-1)-x[0]);
      let pos=0; x.forEach((v,i)=>{if(Math.abs(v-near)<Math.abs(x[pos]-near))pos=i;});
      opts.seek(pos);
    };
  }
  parent.replaceChildren(s);
}
function sweep(){
  const col=$("splitAxis").value, k=Number($("split").value);
  const s=metrics.sweep, changed=metrics.method.learned.primary[col];
  const points=s[col].map((_,i)=>i);
  words("allocText",k+" numerical  /  "+(24-k)+" guided");
  draw("splitPlot",points,[{v:s[col],color:blue,dots:true},{v:points.map(()=>changed),color:green,dash:"7 5"}],k,
    $("splitAxis").selectedOptions[0].textContent,{positive:true,axis:"Numerical fits first",seek:i=>{$("split").value=i; sweep();}});
  words("splitTip","Fixed "+k+"/"+(24-k)+" (blue) gives "+short(s[col][k],7)+". Adaptive (green dashed) gives "+short(changed,7)+
    ". The first four fits are shared, so splits 0 through 4 agree. All points here use 24 fits. The curve is diagnostic and was never used to select a schedule on these held-out data.");
  const stop=d.stop[g][arm], other=stop.error.against.learned;
  words("singleSwitch","If we allow just one handoff from numerical to guided fitting, the training-calibrated rule gives mean NMSE "+
    f(stop.error.mean)+", a difference of "+sig(other.mean)+" from adaptive fitting with a return option."+ci(other));
}
function depthTable(){
  const names=["s18","learned","D","s00",...(d.lateId?["late"]:[])];
  const n=items.length*2;
  const rows=names.map(name=>{
    let missed=0,fourth=0,paid=0,overlap=0;
    for(const c of items)for(const seed of [617,829]){
      const trial=c.cases[name==="D"?"D":arm+seed+"_"+name];
      const extent=trial.order.filter(v=>Math.abs(v)>18).length;
      if(extent===0)missed++;
      paid+=extent;
      if(c.checks[trial.audit].limits.length===4)fourth++;
      if(trial.model===c.cases[arm+seed+"_s00"].model)overlap++;
    }
    return [caption[name],missed+" / "+n,f(paid/n,2),fourth+" / "+n,overlap+" / "+n];
  });
  table($("depth"),["Method","Missed round four","Mean fits in round four","Selected four terms","Same record as guided only"],rows,0);
  words("depthNote","Descriptive check after scoring, using all 24 fits. Counts include both seeds for each output. The numerical search repeats unchanged across seeds. The round is the position within a search, even when a fit was paid for later. Term counts omit the constant. Record identity includes the fitted parameters and their provenance.");
}
function finalRound(){
  depthTable();
  const panel=d.last[g];
  $("late").hidden=!panel;
  if(!panel)return;
  const cell=panel[arm];
  table($("end"),["Last-round choices","Mean NMSE","Equal trials","Different fits¹","Different equation¹","Nomination retained¹"],["D","L","LF"].map(v=>{
    const t=panel[v];
    return [v==="D"?"Numerical only":v==="L"?"L · State":"LF · State and function",f(t.error),f(t.matched),
      ...["new_fits","changed","selected_nomination"].map(k=>v==="D"?"—":t[k]+" / "+panel.runs)];
  }),arm==="LF"?2:1);
  words("lateNote","¹ Counts are output–seed runs with at least one change from D, or with a retained nomination. For "+arm+
    " the difference from numerical search is "+sig(cell.against.D.mean)+"."+ci(cell.against.D)+
    " The equal-trial column uses a separate common cap for these three strategies. Choose “Same parent” below to inspect these equations.");
}
function updateControls() {
  const old=$("system").value;
  const sorter=$("sort").value;
  const v=sorter.startsWith("d")?"D":"s18";
  const delta=x=>x[arm].learned.error-x[arm][v].error;
  all.sort((a,b)=>sorter==="name"?a.system.localeCompare(b.system,"en",{numeric:true}):
    (delta(a)-delta(b))*(sorter.toLowerCase().endsWith("better")?1:-1));
  options("system",all.map(x=>[x.system,x.system]),old);
  table($("bySystem"),["System","NMSE · D","Guided only","18/6","Adaptive","Adaptive − 18/6"],
    all.map(q=>{
      const btn=el("button",q.system);
      btn.onclick=()=>{$("system").value=q.system; $("allRows").open=false; channels();$("examples").scrollIntoView();};
      return [btn,...["D","s00","s18","learned"].map(k=>f(q[arm][k].error,6)),
        sig(q[arm].learned.error-q[arm].s18.error,6)];
    }));
  channels();
}
function channels() {
  const eligible=items.filter(q=>q.label.system===$("system").value);
  options("channel",eligible.map(x=>[x.key,x.label.output+1]),$("channel").value);
  refreshCase();
}
function candidate(tag){
  const k=tag==="D"?"D":arm+$("seed").value+"_"+tag;
  const trial=current.cases[k], model=current.models[trial.model];
  return {trial,model,tag,label:caption[tag],color:tag==="D"?blue:tag==="learned"?green:purple,
    dash:tag==="D"?"5 4":tag==="learned"?"":"11 4 2 4"};
}
function refreshCase(){
  current=items.find(q=>q.key===$("channel").value);
  const seed=$("seed").value;
  active=["D",$("versus").value,"learned"].map(candidate);
  hidden.clear();
  words("caseName",current.label.system+" · Seed "+seed);
  $("permalink").href="#case="+current.key+"&seed="+seed+"&arm="+arm+"&versus="+$("versus").value;
  words("caseTask",current.description);
  options("event",current.events.map((e,i)=>[i,(i+1)+" of "+current.events.length]),$("event").value);
  $("legend").replaceChildren(...[{tag:"obs",label:"Observed",color:grey},...active].map(q=>{
    const label=el("label");
    const box=el("input");box.type="checkbox"; box.checked=true;box.style.accentColor=q.color;
    box.onchange=()=>{if(box.checked)hidden.delete(q.tag);else hidden.add(q.tag); curve();};
    const marker=el("i");marker.style.borderColor=q.color;if(q.dash)marker.style.borderTopStyle="dashed";
    label.append(box,marker,q.label);
    return label;
  }));
  const focus=active[2].model.slot;
  spent=focus||24;
  events();
  traces();
  explain();
  laws();
  statements();
}
function events(){
  const data=current.events[+$("event").value];
  $("tick").max=data.ticks.length-1;
  const v=data.curves;
  const a=v[active[1].trial.model],b=v[active[2].trial.model];
  let i=0;
  a.forEach((_,j)=>{if(Math.abs(a[j]-b[j])>Math.abs(a[i]-b[i]))i=j;});
  if(a[i]===b[i]) i=Math.floor(a.length/2);
  $("tick").value=i;
  curve();
}
function curve(){
  const n=+$("event").value,ev=current.events[n],v=ev.curves,i=+$("tick").value;
  const observed={tag:"obs",label:"Observed",color:grey,v:v.obs,size:1.15,dots:true,radius:1.75};
  const curves=[observed,...active.map(m=>({...m,v:v[m.trial.model]}))];
  const shown=curves.filter(x=>!hidden.has(x.tag));
  words("tickText",ev.ticks[i]);
  if(shown.length){
    draw("curves",ev.ticks,shown,i,"Sensor output",{tall:true,axis:"Sample index",seek:p=>{$("tick").value=p; curve();}});
  }else {
    const blank=el("p","Select at least one series above.","inset");
    blank.style.lineHeight="1.5";$("curves").replaceChildren(blank);
    $("curves").onpointerdown=null;
  }
  const scores=el("table"),box=el("div",null,"scroll");
  const rows=curves.map(x=>{
    const k=el("strong",x.label);
    k.style.color=x.color;
    return [k,short(x.v[i],7),x.model?f(x.model.byEvent[n],6):"—",
        x.model?f(x.model.error,6):"—",x.model?f(x.model.training,6):"—"];
  });
  table(scores,["Series","Value at sample "+ev.ticks[i],"Record NMSE","All held-out records","Refit training NMSE"], rows,3);
  box.append(scores);$("readings").replaceChildren(box);
  const same=[];
  for(let j=1;j<curves.length;j++){
    const prev=curves.slice(1,j).find(x=>x.v.every((u,k)=>u===curves[j].v[k]));
    if(prev)same.push(curves[j].label+" overlaps "+prev.label);
  }
  words("same",(same.length?same.join(". ")+". ":"")+"Click the plot to move the cursor. Initially it marks the largest displayed disagreement between adaptive fitting and "+comparisonName().toLowerCase()+
    ", or the midpoint for overlapping curves. Displayed values are rounded."+(ev.length>ev.ticks.length?" The plot shows a sample of "+ev.ticks.length+" of "+ev.length+" points, including all extrema. Scores use all points.":""));
}
function traces(){
  const tapeBoxes=active.map(x=>{
    const base=el("div",null,"tape");
    const header=el("div");
    const n=el("strong",x.label);n.style.color=x.color;
    const r=x.trial;
    header.append(n,el("span",(24-r.guided)+" numerical · "+r.guided+" guided · "+r.funded+" prioritized for Qwen · "+r.trials+" trials","small"));
    const bar=el("div",null,"blocks");
    let box;
    r.order.forEach((v,i)=>{
      if(i%6===0){box=el("div");bar.append(box);}
      const title=(v>0?"Numerical":"Guided")+" round "+Math.ceil(Math.abs(v)/6)+", offer "+Math.abs(v)+", payment "+(i+1)+", current best internal NMSE "+f(r.trajectory[i+1],6);
      const b=el("button",v>0?"N":"G",v<0?"guided":"");
      if(i+1===x.model.slot)b.classList.add("won");
      if(i+1===spent)b.classList.add("active");
      b.title=title;b.setAttribute("aria-label",x.label+" "+title);
      b.onclick=()=>{spent=i+1;mark();};
      box.append(b);
    });
    base.append(header,bar);
    return base;
  });
  $("tapes").replaceChildren(...tapeBoxes);
  mark();
}
function mark(){
  document.querySelectorAll(".blocks").forEach(box=>box.querySelectorAll("button").forEach((b,i)=>{
    b.classList.toggle("active",i+1===spent);
  }));
  const rows=active.map(x=>x.label+" "+f(x.trial.trajectory[spent],6));
  words("paid","Lowest available internal NMSE after "+pair(spent,"fit")+"  ·  "+rows.join("  /  ")+
    ". The final choice may be slightly simpler than the minimum. Slot zero is the constant model.");
  if(spent<4)$("zoom").checked=false;
  const start=$("zoom").checked?4:0;
  const x=[...Array(25).keys()].slice(start);
  draw("scorePath",x,active.map(z=>({...z,v:z.trial.trajectory.slice(start),dots:true,radius:1.7})),spent-start,
    "Best internal NMSE after each fit",{axis:"Paid fits",positive:true,seek:i=>{spent=i+start;mark();}});
}
function explain(){
  const labels={
    guided_leads:"Guided search leads?",
    guided_projects_better:"Better initial projection?",
    stalled:"No material progress?",
    fitting_agrees:"Do the two scores agree?"
  };
  const axes={guided_leads:["Numerical","guided"],guided_projects_better:["Numerical","guided"],
    stalled:["Before","after"],fitting_agrees:["Estimation leader","best internal"]};
  const cells=active[2].trial.decisions.map(c=>{
    const v=c.errors||c.projections;
    const note=c.question?axes[c.question][0]+" "+f(v[0])+"    /    "+axes[c.question][1]+" "+f(v[1]):"—";
    return [c.at?("After "+c.at+" fits"):"Initial", labels[c.question]||"Precomputed block",note,
      c.question?(c.answer?"Yes":"No"):"—",c.d+" numerical + "+(6-c.d)+" guided"];
  });
  table($("reason"),["Decision point","Question","Available evidence","Answer","Next six fits"],cells);
}
function laws(){
  words("units","Time is measured in samples (one sample spans "+short(current.dt,6)+" time units). All memory states start at zero. Inputs are divided by their estimation RMS, in channel order, "+
    current.rms.map(u=>short(u,6)).join(", ")+". The derivative is per sample. Each h contributes to the same output. Equations are rounded for display.");
  $("equations").replaceChildren(...active.map(x=>{
    const block=el("article"); block.style.borderTopColor=x.color;
    const model=x.model;
    const title=el("h4",x.label);title.style.color=x.color;
    block.append(title,el("p","Chosen at fit "+model.slot+" · "+f(model.reserve,6)+" internal NMSE","small"),el("pre",model.law));
    if(x.tag!=="D")block.append(el("p",(x.tag==="late"?"The first 22 fits match numerical search.":x.trial.ordinary?"The full numerical winner was available.":"The full numerical winner was unavailable.")+
      " "+pair(model.retained,"prioritized term")+" retained.","small"));
    if(model.fallback)block.append(el("p","Refit fallback recorded.","warn"));
    const limits=current.checks[x.trial.audit].limits;
    const divergent=limits.flatMap((l,i)=>l.bounded===false?["h"+(i+1)]:[]);
    if(divergent.length)block.append(el("p","Under sustained input, unbounded component growth in "+divergent.join(", ")+".","small warn"));
    return block;
  }));
}
function statements(){
  const seed=$("seed").value, rows=current.proposals[seed], forms=current.operators[seed];
  const boxes=rows.map((x,i)=>{
    const block=el("div",null,"claim");
    block.append(el("h4","H"+(i+1)+" · "+x.name),el("p",x.hypothesis,"quote"),
      el("p",x.driver+" → "+x.mode+" · Sign "+x.sign+" · Doubling "+x.doubling,"small"));
    for(const candidate of active.slice(1)){
      const claim=current.checks[candidate.trial.audit].statements[i];
      if(!claim)continue;
      const result=claim.joint;
      const ratio=result&&Number.isFinite(result.ratio)?" · peak ratio "+short(result.ratio):"";
      const summary=result?" · "+claim.indices.map(k=>"h"+(k+1)).join(", ")+" · sign "+(result.sign||"uncertain")+ratio:"";
      block.append(el("p",candidate.label+" · "+claim.status+summary,
        claim.status==="consistent"?"fine":claim.status==="contradicted"?"warn":"small"));
    }
    if(arm==="LF") {
      const allowed=forms.filter(y=>y.route==="h"+(i+1)).map(y=>y.raw+" ("+y.status+")");
      if(allowed.length)block.append(el("p","Suggested functions · "+allowed.join(" · "),"small"));
    }
    return block;
  });
  $("hypotheses").replaceChildren(...(boxes.length?boxes:[el("p","No validated Qwen statement for this response. The guided searches can continue with ordinary edits.")]));
}
function recovery(count){
  const names=["learned","s18","guarded","s00","D"];
  const a=count.learned, n=a.known_structure;
  table($("kept"),["Method","18-fit winner available","24-fit winner available","Different equation from numerical"],names.map(m=>{
    const x=count[m];
    return [caption[m],...[x.held_core,x.held_d,x.different_from_d].map(v=>v+" / "+x.runs)];
  }),0);
  $("recovery").hidden=!n;
  if(!n)return;
  const extra=a.truth.specific_suggestion;
  const message=extra?" A new Qwen function matched the main shape on that path in "+pair(extra,"run")+".":
    " No newly admitted Qwen function matched the main shape on that path.";
  words("eligible","Only the two groups with known two-path models support this check. Qwen suggested the simulator’s main input and memory type in "+
    a.truth.nominated_role+" of "+n+" eligible runs."+(arm==="LF"?message:"")+
    " The table includes ordinary functions chosen by numerical search. We count both seeds at 24 fits and use simulator labels only after forecasting.");
  table($("roleTable"),["Method","Main path","Both paths","Only those paths","Main function"],names.map(m=>{
    const x=count[m].truth;
    return [caption[m],x.chosen_role,x.both_roles,x.exact_roles,x.true_single_map];
  }),0);
}
function checks(){
  const tbl=el("table");
  const count=metrics.counts;
  recovery(count);
  table(tbl,["Selected method","Consistent","Contradicted","Mixed","Unresolved","Absent","Models with a nomination","New map"],["learned","s18","s00","guarded","race","local"].map(m=>{
    const x=count[m];
    return [caption[m],...["consistent","contradicted","mixed","unresolved","absent"].map(k=>x.claims[k]||0),x.sponsored+" / "+x.runs,x.new_map+" / "+x.runs];
  }),0);
  $("auditTable").replaceChildren(tbl);
  const a=count.learned;
  const accepted=a.funded_claims;
  const added=Object.values(accepted).reduce((x,y)=>x+y,0);
  const prior=Object.values(a.claims).reduce((x,y)=>x+y,0);
  words("meaning","Across "+a.runs+" output–seed choices, the adaptive rule prioritized at least one Qwen fit in "+a.bought+
    " and retained at least one in "+a.sponsored+". Of "+prior+" proposals, "+added+" had a retained term directly prioritized by that nomination. Within this subset, "+
    (accepted.consistent||0)+" were consistent, "+(accepted.contradicted||0)+" contradicted and "+(added-(accepted.consistent||0)-(accepted.contradicted||0))+
    " mixed or unresolved. A new map is a retained function outside the ordinary menu. These counts use 24 fits.");
  const cost=d.cost;
  words("cost","The whole "+(d.development?"earlier":"prospective")+" study used "+nfmt(cost.requests)+
    " cached Qwen calls with "+nfmt(cost.all_tokens)+" total tokens, including prompts. Identical proposals were reused across policies. A numerical-only run needs no LLM calls. All "+
    nfmt(cost.cold)+" separate checks of fitting decisions reproduced the search with public descriptions removed and the sampling time reset after proposals were fixed.");
  words("pins","Method  "+d.method+"\nComparison  "+d.scores+"\nSingle switch  "+d.switchId+
    (d.exchangeId?"\nSchedule exchange  "+d.exchangeId:"")+(d.lateId?"\nCommon parent  "+d.lateId:""));
}
function change(){
  fillSummary();
  const include=x=>g==="simulated"?["included","outside","transfer"].includes(x):x===g;
  all=d.systems.filter(x=>include(x.group));
  items=d.cases.filter(x=>include(x.label.group));
  sweep();finalRound();pathBars();updateControls();checks();
}
words("phase",d.development?"Development replay":"Prospective comparison");
options("population",groups.map(n=>[n,groupNames[n]+" ("+d.tables[n].n+")"]),"simulated");
options("versus",["s18",...(d.lateId?["late"]:[]),"s00","fixed","guarded","switch","race","local"].map(n=>[n,caption[n]]),"s18");
$("population").onchange=change;
$("arm").onchange=change;
$("budget").onchange=fillSummary;
$("split").oninput=sweep;
$("splitAxis").onchange=sweep;
$("sort").onchange=()=>{$("system").selectedIndex=-1; updateControls();};
$("system").onchange=channels;
$("channel").onchange=refreshCase;
$("seed").onchange=refreshCase;
$("versus").onchange=refreshCase;
$("event").onchange=events;
$("tick").oninput=curve;
$("zoom").onchange=()=>{spent=Math.max(4,spent);mark();};
let delayed=0;
window.addEventListener("resize",()=>{clearTimeout(delayed);delayed=setTimeout(()=>{sweep();curve();mark();},100);});
function follow(){
  const query=new URLSearchParams(location.hash.slice(1));
  const c=d.cases.find(x=>x.key===query.get("case"));
  if(!c)return;
  const pick=(id,val)=>{if(Array.from($(id).options).some(z=>z.value===val))$(id).value=val;};
  pick("population",c.label.group);pick("arm",query.get("arm"));pick("seed",query.get("seed"));pick("versus",query.get("versus"));
  change();pick("system",c.label.system);channels();pick("channel",c.key);refreshCase();
  $("examples").scrollIntoView();
}
change(); follow(); window.addEventListener("hashchange",follow);
})();
