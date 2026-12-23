"use strict";
(() => {
const $ = id => document.getElementById(id);
const {cases, models, summary:s, training, coverage:cv, qa, pins} = JSON.parse($("data").textContent);
const d = s.diagnostics, audit = qa.independent;
const entries = Object.entries(cases).sort(([a,x],[b,y])=>y.val-x.val || a.localeCompare(b));
const groups = [...new Set(entries.map(([,v])=>v.panel))];
const panel = key => String(groups.indexOf(key)+1).padStart(2,"0");
const nice = n => n.replace(/^phase_c_/,"").replace(/_v\d+$/,"").replaceAll("_"," ").replace(/\b[a-z]/g,c=>c.toUpperCase());
const num = (x,n=5) => x==null?"—":x===0?"0":Math.abs(x)<1e-4||Math.abs(x)>=1e5?x.toExponential(n-1):String(+x.toPrecision(n));
const int = x=>x.toLocaleString("en-US");
const ratio = pair=>pair?.[1]?int(pair[0])+" / "+int(pair[1]):"—";
const say = (id,value)=>{$(id).textContent=value;};
const node = (kind,words="",cls="")=>{
  const el = document.createElement(kind);
  el.textContent=words;
  if(cls) el.className=cls;
  return el;
};
const line = (message,cls="note")=>node("p",message,cls);
function button(words,act,cls="link"){
  const b=node("button",words,cls);
  b.type="button";
  b.addEventListener("click",act);
  return b;
}
function select(id,items,value){
  $(id).replaceChildren(...items.map(([k,text])=>new Option(text,k)));
  $(id).value=String(value);
}
function table(el,header,rows){
  const t=node("table");
  const insert=(r,cells,kind)=>cells.forEach(v=>{
    const td=node(kind);
    td.append(v??"—");
    r.append(td);
  });
  insert(t.createTHead().insertRow(),header,"th");
  const body=t.createTBody();
  for(const row of rows) insert(body.insertRow(),row,"td");
  el.replaceChildren(t);
  return body;
}
const features={end:"Final value",high_height:"Peak height",high_timing:"Peak time",high_pattern:"Double peak",low_height:"Trough depth",low_timing:"Trough time",low_pattern:"Double trough"};
const partNames={time:"Time of extreme",level:"Level at observed extreme",extreme:"Level at own extreme",turn1:"First turn",turn2:"Middle turn",turn3:"Third turn",swing_first:"First swing at observed times",swing_second:"Second swing at observed times",own_first:"First swing at own turns",own_second:"Second swing at own turns",end:"Level at end"};
const choiceText = n=>nice(n)+" · Panel "+panel(cases[n].panel);
function metric(title,value,desc){
  const el=node("div","","metric");
  el.append(node("span",title),node("strong",value),node("small",desc));
  $("cards").append(el);
}
metric("Mean validation NMSE",num(s.mean,6),s.variants+" variants · training "+num(training.mean,5));
metric("Equal-panel mean",num(s.panel_mean,6),s.panels+" numerical panels");
metric("Scored forecasts",ratio([s.event_summary.scored,s.event_summary.events]),s.fallbacks+" fallbacks · "+s.event_summary.failed+" failures");
metric("Complete features",ratio(d.complete),"All applicable criteria per feature");

const nextFrame = dest=>requestAnimationFrame(()=>dest.scrollIntoView({block:"start"}));
let current=entries[0][0], target=cases[current].targets[0], index=0;
function show(id,move=true){
  for(const b of document.querySelectorAll("[data-page]")){
    const on=b.dataset.page===id;
    b.classList.toggle("active",on);
    b.setAttribute("aria-current",on?"page":"false");
    $(b.dataset.page).hidden=!on;
  }
  if(move) window.scrollTo(0,0);
}
for(const b of document.querySelectorAll("[data-page]")){
  b.onclick=()=>{
    if(b.dataset.page==="sample") openCase(current,target,index);
    else {history.replaceState(null,"","#"+b.dataset.page);show(b.dataset.page);}
  };
}

function draw(t,obs,fit,{limits,wide=false,clip=null,name="",single=false,series="Error"}={}){
  const fig=node("figure"), ns="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(ns,"svg");
  const W=wide?960:520, H=wide?262:216, L=76, R=W-16, T=13, B=H-34;
  svg.setAttribute("viewBox","0 0 "+W+" "+H);
  svg.setAttribute("role","img");
  svg.setAttribute("aria-label",name);
  function add(type,attrs,text){
    const el=document.createElementNS(ns,type);
    for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
    if(text!==undefined)el.textContent=text;
    svg.appendChild(el);
    return el;
  }
  const [start,stop]=clip??[0,t.length-1];
  const cut=a=>a.slice(start,stop+1);
  const xx=cut(t),ys=cut(obs),fs=cut(fit);
  const [lo,hi]=limits??[Math.min(...ys,...fs),Math.max(...ys,...fs)];
  const span=(hi-lo)||Math.max(1,Math.abs(hi))*.05;
  const min=lo-.085*span, max=hi+.085*span;
  const x=v=>L+(v-xx[0])/(xx.at(-1)-xx[0])*(R-L);
  const y=v=>B-(v-min)/(max-min)*(B-T);
  const segment=(a,b,c,e,color,width=1)=>add("line",{x1:a,y1:b,x2:c,y2:e,stroke:color,"stroke-width":width});
  const label=(a,b,v,align)=>add("text",{x:a,y:b,"text-anchor":align,fill:"#47606d","font-size":wide?12:13},v);
  const ticks=(a,b,k)=>{
    const r=(b-a)/k,p=10**Math.floor(Math.log10(r));
    const step=([1,2,2.5,5,10].find(h=>p*h>=r)??10)*p;
    const list=[];
    for(let i=0;i<=k+1;i++){
      const h=(Math.ceil(a/step)+i)*step;
      if(h>b+1e-10*Math.abs(step))break;
      list.push(h);
    }
    return list;
  };
  for(const v of ticks(min,max,6)){
    segment(L,y(v),R,y(v),v===0?"#96b0b5":"#dce7e6");
    label(L-8,y(v)+4,num(v,6),"end");
  }
  const steps=wide?9:5;
  for(let i=0;i<=steps;i++){
    const v=xx[0]+(xx.at(-1)-xx[0])*i/steps;
    label(x(v),B+19,num(v,4),i===steps?"end":i===0?"start":"middle");
  }
  segment(L,B,R,B,"#a3b7bc");
  const path=(a,color,dash,width)=>{
    const points=a.map((v,i)=>x(xx[i]).toFixed(3)+","+y(v).toFixed(3)).join(" ");
    add("polyline",{points,fill:"none",stroke:color,"stroke-width":width,"stroke-dasharray":dash,"stroke-linejoin":"round","stroke-linecap":"round"});
  };
  path(ys,"#1b465a","none",2.2);
  if(!single)path(fs,"#bf4e19","5 4",2.3);
  const mark=segment(L,T,L,B,"#377967");
  mark.setAttribute("visibility","hidden");
  const caption=node("figcaption");
  const hint="Time on horizontal axis · Move across the curve to inspect values";
  caption.textContent=hint;
  svg.addEventListener("pointermove",e=>{
    const point=svg.createSVGPoint();point.x=e.clientX;point.y=e.clientY;
    const xr=point.matrixTransform(svg.getScreenCTM().inverse()).x;
    let i=0;
    for(let j=1;j<xx.length;j++)if(Math.abs(x(xx[j])-xr)<Math.abs(x(xx[i])-xr))i=j;
    mark.setAttribute("x1",x(xx[i]));mark.setAttribute("x2",x(xx[i]));mark.setAttribute("visibility","visible");
    caption.textContent="t "+num(xx[i],6)+(single?"  ·  "+series+" "+num(ys[i],6):"  ·  Observed "+num(ys[i],6)+"  ·  Forecast "+num(fs[i],6)+"  ·  Error "+num(fs[i]-ys[i],5));
  });
  svg.onpointerleave=()=>{mark.setAttribute("visibility","hidden");caption.textContent=hint;};
  fig.append(svg,caption);
  return fig;
}

const vals=entries.flatMap(([,v])=>[v.train,v.val]).filter(x=>x>0);
const floor=vals.length?Math.floor(Math.log10(Math.min(...vals))):-8;
const ceil=vals.length?Math.max(floor+1,Math.ceil(Math.log10(Math.max(...vals)))):0;
const percent=v=>100*((v>0?Math.log10(v):floor)-floor)/(ceil-floor);
function ladder(a,b){
  const r=node("div","","rail");
  r.style.setProperty("--grid-width",100/(ceil-floor)+"%");
  const bar=node("i","","segment");
  bar.style.left=Math.min(percent(a),percent(b))+"%";
  bar.style.width=Math.abs(percent(a)-percent(b))+"%";
  r.append(bar);
  for(const [x,cls] of [[a,"dot old"],[b,"dot"]]){
    const el=node("i","",cls);
    el.style.left=percent(x)+"%";
    r.append(el);
  }
  return r;
}
function roster(){
  const words=$("filter").value.toLowerCase().trim().split(/\s+/);
  const ordered=entries.filter(([name])=>words.every(w=>choiceText(name).toLowerCase().includes(w)));
  if($("sort").value==="panel")ordered.sort((a,b)=>panel(a[1].panel).localeCompare(panel(b[1].panel)));
  if($("sort").value==="name")ordered.sort((a,b)=>a[0].localeCompare(b[0]));
  const axis=node("div","","axis");
  axis.append(node("span","1e"+floor),node("span","NMSE"),node("span","1e"+ceil));
  const body=table($("overviewTable"),["Variant","Train",axis,"Validation","Features"],ordered.map(([name,v])=>{
    const title=node("div");
    const open=()=>openCase(name);
    title.append(button(nice(name),open),node("small","Panel "+panel(v.panel)+" · "+v.events.length+" events"));
    return [title,num(v.train,4),ladder(v.train,v.val),node("strong",num(v.val,5)),ratio(v.counts.complete)];
  }));
  [...body.rows].forEach((row,i)=>{
    row.cells[2].className="chartcell";
    row.style.cursor="pointer";
    row.onclick=e=>{if(!e.target.closest("button"))openCase(ordered[i][0]);};
  });
  if(!ordered.length)$("overviewTable").append(line("No matching variants. Clear the search to see the full roster."));
}
$("filter").oninput=roster;
$("sort").onchange=roster;
roster();
const worst=entries.flatMap(([name,c])=>c.events.map((e,i)=>({name,e,i}))).sort((a,b)=>b.e.nmse-a.e.nmse)[0];
const wy=Object.keys(worst.e.per_target).sort((a,b)=>worst.e.per_target[b]-worst.e.per_target[a])[0];
$("spot").append(node("h2","Largest event error"),line(nice(worst.name)+" · "+worst.e.event+" · "+wy),
  draw(worst.e.schedule.time,worst.e.observed[wy],worst.e.predicted[wy],{name:wy}),
  line("Event NMSE "+num(worst.e.nmse)+" · Median across events "+num(s.event_summary.median)),
  button("Inspect this event →",()=>openCase(worst.name,wy,worst.i)));
const key=node("div","","legend");
key.append(node("span","Observed"),node("span","Forecast","fc"));
$("spot").children[2].before(key);
for(const [k,label] of Object.entries(features)){
  const pair=d.features[k];
  if(!pair?.[1])continue;
  const r=node("div","","minirow"),bar=node("div","","meter"),fill=node("i");
  fill.style.width=100*pair[0]/pair[1]+"%";
  bar.append(fill);r.append(node("span",label),bar,node("b",ratio(pair)));$("features").append(r);
}
say("patterns","This check looks for a smaller peak before the highest peak. The detector found that pattern in "+ratio(cv.peak_pair_found)+" forecasts where it was observed and "+ratio(cv.extra_peak_pair)+" where it was absent. Passing also requires accurate timing and swings.");
$("responses").append(line(ratio(d.contrasts)+" output comparisons met both tolerances.",""),
  line(audit.pairs+" pairs of schedules underlie the comparisons. Auxiliary histories also changed in "+audit.pairs_with_changed_auxiliaries+" pairs. Results with unchanged auxiliaries met tolerance in "+ratio(cv.no_auxiliary_change)+" output comparisons."),
  line(d.rare[1]?ratio(d.rare)+" designated rare responses passed.":"There were no eligible comparisons of designated rare responses.","noteBox alert"));
say("replication","The "+s.variants+" variants contain "+cv.validation_panels+" numerical validation panels. Counting each panel once gives "+cv.events_once_per_validation_panel+" event entries. Some panels can share target histories.");

const units=(c,y)=>c.formal.channels.find(q=>q.name===y)?.unit||"";
const val=(n,k)=>cases[n].events[k];
const errors=(e,y)=>e.predicted[y].map((v,i)=>v-e.observed[y][i]);
const options=entries.map(([n])=>[n,choiceText(n)]);
function remember(){
  const hash=new URLSearchParams({variant:current,target,event:cases[current].events[index].event});
  history.replaceState(null,"","#"+hash.toString());
}
function openCase(name,y,i,scroll=true){
  const c=cases[name];
  current=name;
  target=c.targets.includes(y)?y:c.targets[0];
  index=c.events[i]?i:0;
  select("variant",options,current);
  select("target",c.targets.map(x=>[x,x]),target);
  say("focusLabel",nice(name));
  say("panel","Panel "+panel(c.panel));
  const inputLabels=Object.entries(c.contrasts.inputs);
  const dormant=inputLabels.filter(([,d])=>d.status==="unexcited").map(([k])=>k);
  const overview="Training NMSE "+num(c.train)+" · Validation NMSE "+num(c.val)+" · "+c.train_events+" training and "+c.events.length+" validation events · "+models[name].equations.states.length+" differential states";
  $("description").replaceChildren(line(overview));
  const partners=entries.filter(([n,x])=>n!==name&&x.panel===c.panel);
  $("partners").replaceChildren();
  $("partners").hidden=!partners.length;
  if(partners.length){
    $("partners").append("Other specifications on this panel");
    for(const [n,x] of partners)$("partners").append(button(nice(n)+" · "+num(x.val),()=>openCase(n),"link"));
  }
  if(dormant.length)$("description").append(line("No variation in validation for "+dormant.join(", ")+". These forecasts do not test a response to this input.","noteBox alert"));
  table($("targetTable"),["Target","Training SD",...c.events.map(e=>e.event),"Mean NMSE"],c.targets.map(k=>[
    button(k+(units(c,k)?"  ("+units(c,k)+")":""),()=>openCase(name,k,index,false),k===target?"active sm":"sm"),
    num(c.scales[k]),...c.events.map((e,j)=>button(num(e.per_target[k]),()=>{openCase(name,k,j,false);nextFrame($("focus"));})),
    num(c.per_target[k])]));
  $("targetTable").append(line("Each event column gives the target’s NMSE. Click a value for its curve and checks."));
  show("sample",false);
  plotGrid();focus();comparisons();remember();
  if(scroll) nextFrame($("sample"));
}
$("variant").onchange=()=>openCase($("variant").value,undefined,0,false);
$("target").onchange=()=>openCase(current,$("target").value,index,false);
function shift(k){
  const i=options.findIndex(([n])=>n===current);
  openCase(options[(i+options.length+k)%options.length][0],target,index,false);
}
$("previous").onclick=()=>shift(-1);
$("next").onclick=()=>shift(1);
$("same").onchange=plotGrid;
$("error").onchange=plotGrid;
function plotGrid(){
  const c=cases[current], err=$("error").checked;
  const all=c.events.flatMap(e=>err?[0,...errors(e,target)]:[...e.observed[target],...e.predicted[target]]);
  const limits=$("same").checked?[Math.min(...all),Math.max(...all)]:null;
  $("plots").replaceChildren();
  $("sample").querySelector(".legend").hidden=err;
  c.events.forEach((e,i)=>{
    const el=node("article","","card plot"+(i===index?" selected":""));
    const groups=Object.values(e.criteria[target].groups);
    const failed=groups.filter(t=>t.missed.length).length;
    const row=node("div","","row"), title=target+" · "+e.event;
    const message=groups.length?(groups.length-failed)+" / "+groups.length+" features":"No features tested";
    row.append(node("h3",title),node("span",message,"pill"+(failed?" miss":"")));
    const range=err?[...errors(e,target),0]:[];
    const data=err?errors(e,target):e.observed[target];
    const options={name:title,limits:limits??(err?[Math.min(...range),Math.max(...range)]:null),single:err};
    const note=err?"Prediction error · ":"";
    const foot=node("div","","row");
    foot.append(line(note+"RMSE "+num(e.rmse[target])+" "+units(c,target)),
      button("Inspect →",()=>{index=i;plotGrid();focus();remember();nextFrame($("focus"));},"sm"));
    el.append(row,draw(e.schedule.time,data,err?data:e.predicted[target],options),foot);
    $("plots").append(el);
  });
}
function focus(){
  const c=cases[current],e=val(current,index), {groups,checks}=e.criteria[target], time=e.schedule.time;
  const labels=c.landmarks.find(x=>x.target===target&&x.trajectory_id===e.event);
  const criteria=[];
  for(const [key,g] of Object.entries(groups)){
    for (const comp of g.checks){
      const q=checks[comp];
      const desc=partNames[comp.replace(/^(?:high|low)_/,"")];
      criteria.push([features[key],desc,num(q.observed,6),num(q.predicted,6),
        q.tolerance!=null?"± "+num(q.tolerance,5):"0.5–2 × observed",
        node("b",q.ok?"Pass":"Miss",q.ok?"ok":"warn")]);
    }
  }
  say("eventTitle",e.event+" · "+target+" · "+num(e.per_target[target])+" NMSE");
  const chart=(clip,label)=>{
    $("from").value=String(time[clip?.[0]??0]);
    $("to").value=String(time[clip?.[1]??time.length-1]);
    say("rangeNotice","");
    const legend=node("div","","legend");
    legend.append(node("span","Observed"),node("span","Forecast","fc"));
    const unit=units(c,target);
    const text=[label,unit, "RMSE "+num(e.rmse[target]), "Start error "+num(e.start_error[target]),"Training SD "+num(c.scales[target])].filter(Boolean);
    const close=$("closeup");
    close.replaceChildren(line(text.join("  ·  ")),legend,draw(time,e.observed[target],e.predicted[target],{clip,wide:true,name:target+" detail"}));
    const msg=labels?.observed_pair;
    if(msg||labels?.predicted_pair){
      const times=p=>p?p.times.map(x=>num(x)).join(" → "):"none detected";
      close.append(line("Earlier peak → dip → highest peak. Observed "+times(msg)+" · Forecast "+times(labels.predicted_pair),"noteBox"));
    }
  };
  $("range").onsubmit=evt=>{
    evt.preventDefault();
    const a=time.findIndex(t=>t>=Number($("from").value));
    const b=time.findLastIndex(t=>t<=Number($("to").value));
    if(a<0||b<=a){say("rangeNotice","Choose at least two samples within this event.");return;}
    chart([a,b],"Selected interval");
  };
  $("zoom").replaceChildren(button("Full event",()=>chart(null,"Full event"),"sm"));
  for(const key of ["high","low"]){
    const ts=[1,2,3].map(j=>checks[key+"_turn"+j]?.observed);
    if(ts[0]==null)continue;
    for(const j of [0,1]){
      const a=time.indexOf(ts[j]),b=time.indexOf(ts[j+1]);
      if(a<0||b<=a)continue;
      const pad=Math.max(2,Math.ceil((b-a)*0.6));
      const title=(key==="high"?"Peak":"Trough")+" pair · "+(j===0?"first":"second")+" swing";
      $("zoom").append(button(title,()=>chart([Math.max(0,a-pad),Math.min(time.length-1,b+pad)],title),"sm"));
    }
  }
  chart(null,"Full event");
  table($("components"),["Feature","Check","Observed","Forecast","Tolerance","Result"],criteria);
  if(!criteria.length)$("components").append(line("No distinct feature was measurable on this trace."));
  equations(e);
  const helper=node("div","","scroll");
  table(helper,["Input","Support","Varying schedules"],Object.entries(c.contrasts.inputs).map(([key,info])=>[key,info.status.replaceAll("_"," "),info.varying_ids.join(", ")||"None"]));
  const spec=$("spec");
  spec.replaceChildren(helper,line("All auxiliary signals and inputs below were supplied for the full event. Only initial target values were supplied."));
  for(const field of ["inputs","auxiliaries"]){
    for(const [key,values] of Object.entries(e.schedule[field])){
      const card=node("div");
      card.append(node("h4",key+" · "+field+"  "+units(c,key)),draw(time,values,values,{single:true,series:key,name:key,wide:true}));
      card.querySelector("figcaption").textContent="Supplied signal";
      spec.append(card);
    }
  }
  spec.append(node("pre",JSON.stringify({initial:e.schedule.initial,covariates:e.schedule.covariates,formal_task:c.formal,assumptions:c.assumptions},null,2)));
}
function equations(e){
  const m=models[current],q=m.equations, initial=q.initial[index];
  const format=x=>String(x).replace(/(?:\d+\.\d+|\d+e[+-]\d+)(?:e[+-]\d+)?/gi,v=>num(+v,6));
  const coords=(arr,p)=>arr.map((name,i)=>p+(i+1)+" ↔ "+name).join("     ");
  const short=q.short?.dynamics?q.short:q;
  const lines=[...(short.shared||[]),...(q.edits||[]),...short.dynamics,...short.outputs];
  const el=$("equations");
  el.replaceChildren(line("The q variables are the solver’s internal states. Each u is a supplied signal in solver coordinates. State names indicate roles. Internal coordinates may be rescaled or shifted. The clock s can differ from the public time t."),
    node("pre",coords(q.states,"q")+"\n"+coords(q.signals,"u")),
    node("pre",lines.map(format).join("\n\n")),
    node("h3",e.event+" · Solver initialization"),
    node("pre","q(0) = ["+initial.state.map(v=>num(v,6)).join(", ")+"]\n"+
      "u(0) = ["+initial.supplied.map(v=>num(v,6)).join(", ")+"]\n"+
      "ds/dt = "+(Array.isArray(initial.ds_dt)?"varies by interval":num(initial.ds_dt,6))),
    line("Six significant digits shown. Shared expressions abbreviate repeated calculations. Use the sealed model archive for numerical replay."));
  const raw=node("details");
  raw.append(node("summary","Full precision and numerical checks"),node("pre",JSON.stringify({...m,equations:{...q,short:undefined,initial}},null,2)));
  el.append(raw);
}

function comparisons(){
  const c=cases[current], pairs=c.contrasts.pairs.filter(p=>p.target===target);
  const el=$("contrastView");
  $("contrast").hidden=!pairs.length;
  if(!pairs.length){
    el.replaceChildren(line("No schedules for this target met the matching conditions. A missing comparison supplies no evidence for or against an input response.","noteBox"));
    return;
  }
  const entries=pairs.map((p,k)=>[k,(p.adequate?"Pass · ":"Miss · ")+p.driver+" · "+p.on+" − "+p.off]);
  const first=Math.max(0,pairs.findIndex(p=>!p.adequate));
  select("contrast",entries,first);
  function change(){
    const q=pairs[+$("contrast").value], a=c.events.find(e=>e.event===q.off),b=c.events.find(e=>e.event===q.on);
    const delta=k=>b[k][target].map((y,i)=>y-a[k][target][i]);
    const note=q.changed_auxiliaries.length?"Auxiliary histories also changed for "+q.changed_auxiliaries.join(", ")+". This pair does not isolate the input’s effect.":"Auxiliary histories match.";
    const legend=node("div","","legend");
    legend.append(node("span","Observed difference"),node("span","Forecast difference","fc"));
    el.replaceChildren(
      line((q.adequate?"Pass. ":q.informative?"Outside tolerance. ":"Insufficient signal. ")+note,q.adequate?"noteBox":"noteBox alert"),
      line("At the largest measured separation (t = "+num(q.peak_time)+"), the observed change was "+num(q.observed)+" and the predicted change was "+num(q.predicted)+". Response RMSE "+num(q.rmse)+" · Measured RMS "+num(q.rms)+"."),
      legend,draw(a.schedule.time,delta("observed"),delta("predicted"),{wide:true,name:target+" difference"}));
  }
  $("contrast").onchange=change;
  change();
}
const a=$("audit");
a.append(
  line(qa.source_checks+" public sources verified independently. All "+s.event_summary.scored+" forecasts used the selected models. No fitting or equation changes took place after the method was frozen.","noteBox"),
  line(int(cv.histories)+" output trajectories · "+int(cv.scored_samples)+" post-start target values. The largest discrepancy with a second integration method was "+num(qa.max_alternate_gap_sd,4)+" training SD. The largest coarse-to-fine difference was "+num(qa.max_grid_gap_sd,4)+" training SD.",""),
  line("The largest initial discrepancy across "+audit.measured+" enforced starts was "+num(audit.max_measured_gap,4)+". For the remaining "+(cv.histories-audit.measured)+" outputs, "+audit["other_gaps_gt_1e-8"]+" start differences exceeded 10⁻⁸ in magnitude. The largest was "+num(audit.max_other_gap,6)+" in the target’s original units.",""),
  line(cv.seen_schedule+" complete validation requests occurred in training. "+cv.seen_inputs+" requests had the same clock and external inputs as a training request. Initial targets, auxiliary signals and fixed covariates also contribute to the full request.",""),
  line("The validation batch contains "+cv.validation_panels+" distinct numerical panels. "+(cv.matching_partition?"The groups match the training partition.":"The validation grouping differs from the training partition. The registered score uses training groups.")+" Counts include repeated presentations of numerical data.",""));
const stats=node("div","","scroll");
table(stats,["Registered statistic","Training","Validation"],[
  ["Variant mean NMSE",num(training.mean,8),num(s.mean,8)],
  ["Equal-panel mean NMSE",num(training.panel_mean,8),num(s.panel_mean,8)],
  ["Mean across events",num(training.event_summary.mean,8),num(s.event_summary.mean,8)],
  ["Median across events",num(training.event_summary.median,8),num(s.event_summary.median,8)],
  ["Largest event NMSE",num(training.event_summary.worst,8),num(s.event_summary.worst,8)],
  ...Object.entries({complete:"Complete features",individual:"Individual checks",contrasts:"Input responses",rare:"Designated rare responses"}).map(([key,label])=>[label,ratio(training.diagnostics[key]),ratio(d[key])]),
  ["Structural paths represented",training.paths.represented??0,s.paths.represented??0],
  ["Scientific judgments unresolved",training.specifications.unresolved??0,s.specifications.unresolved??0]
]);
a.append(stats);
say("pins",JSON.stringify(pins,null,2));
function navigate(){
  const loc=location.hash.slice(1), params=new URLSearchParams(loc),name=params.get("variant");
  if(name&&Object.hasOwn(cases,name)){
    const i=cases[name].events.findIndex(e=>e.event===params.get("event"));
    openCase(name,params.get("target"),i,false);
  }else show(loc==="verification"?loc:"overview",false);
}
window.addEventListener("hashchange",navigate);
navigate();
})();
