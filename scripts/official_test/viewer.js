"use strict";
(() => {
const $ = id => document.getElementById(id);
const d=JSON.parse($("data").textContent), cases=d.cases, names=Object.keys(cases);
const t=d.test, totals=d.counts, groups=totals.groups, qa=d.audit, diag=t.diagnostics;
const int=x=>x.toLocaleString("en-US");
const fmt=(x,n=5)=>x==null?"—":x===0?"0":Math.abs(x)<.0001||Math.abs(x)>=1e6?x.toExponential(n-1):String(Number(x.toPrecision(n)));
const ratio=([a,b])=>b?int(a)+" / "+int(b):"—";
const say=(id,value)=>{$(id).textContent=value};
const familyOrder=["T1","T2","CSTR","Alien","Basin"];
const order=(n,m)=>{
  const a=cases[n],b=cases[m];
  return familyOrder.indexOf(a.family)-familyOrder.indexOf(b.family)||
    a.label.localeCompare(b.label)||a.presentation.localeCompare(b.presentation);
};
const sorted=names.slice().sort(order);
const label=n=>cases[n].label+(cases[n].presentation==="single"?"":" · "+cases[n].presentation);
const find=(l,p)=>names.find(n=>cases[n].label===l&&cases[n].presentation===p);
const title=e=>({
  test_meal_20g_t0:"20 g meal",test_meal_180g_t0:"180 g meal",
  test_meal_90g_t180:"90 g at minute 180",test_three_30g_meals:"Three 30 g meals",
  test_initial_gp_minus12_insulin_plus20:"Changed initial levels",
  test_strong_orthogonal:Object.keys(e.schedule.inputs).length===1?"Four 30 g meals":"90 g meal and infusion",
  test_cf_extrapolation:"Larger feed step",test_fast_multisine:"Fast oscillations",
  test_delayed_pulse:"Delayed pulse",test_opposing_tf_tjf:"Opposing temperatures",
  test_initial_extrapolation:"Changed initial value",test_combined_shift:"Combined shift",
  test_amplitude_extrapolation:"Larger pulse",test_fast_frequency:"Fast sine",
  test_unseen_chirp:"Changing frequency",test_delayed_multi_pulse:"Late pulses",
  low_upstream:"Low start · upstream",low_local:"Low start · local",low_both:"Low start · both",
  wet_neither:"Wet start · no storm",wet_local:"Wet start · local",wet_both:"Wet start · both"
})[e.protocol]||e.protocol;
function el(tag,words="",style=""){
  const x=document.createElement(tag);x.textContent=words;
  if(style)x.className=style;
  return x;
}
const para=msg=>el("p",msg,"note");
function choose(id,list,value){
  $(id).replaceChildren(...list.map(([v,w])=>new Option(w,v)));$(id).value=value;
}
function link(msg,fn,style="link"){
  const x=el("button",msg,style);x.type="button";x.onclick=fn;return x;
}
function table(dest,head,rows){
  const x=el("table"),header=x.createTHead().insertRow(),body=x.createTBody();
  for(const title of head)header.append(el("th",title));
  for(const row of rows){
    const tr=body.insertRow();
    for(const [i,v] of row.entries()){
      const cell=tr.insertCell();
      cell.dataset.label=head[i];
      if(v instanceof Node)cell.append(v);else cell.textContent=v;
    }
  }
  $(dest).replaceChildren(x);
}
const status=b=>el("span",b?"Pass":"Miss",b?"pass":"miss");
const obsColor="#0c485c",fitColor="#c14b1b";
function bounds(arr){
  const lo=Math.min(...arr),hi=Math.max(...arr);
  const pad=(hi-lo)*.09||Math.max(1,Math.abs(lo)*.1);
  return [lo-pad,hi+pad];
}
function chart(times,y,p,{limits,large=false,small=false,active=true,caption="",mark=null,series="Forecast",kind="Trajectory"}={}){
  const fig=el("figure"),svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
  const wide=large&&window.innerWidth>=720;
  const W=wide?1100:small?388:518,H=wide?326:small?178:214;
  const l=wide?76:62,r=W-16,h=H-32,b=13,fs=wide?13:14;
  svg.setAttribute("viewBox","0 0 "+W+" "+H);
  svg.setAttribute("role","img");svg.setAttribute("aria-label",kind);
  function draw(tag,props,txt){
    const item=document.createElementNS(svg.namespaceURI,tag);
    for(const k in props)item.setAttribute(k,props[k]);
    if(txt!==undefined)item.textContent=txt;
    svg.append(item);return item;
  }
  const [lo,hi]=limits||bounds(p?y.concat(p):y);
  const xx=t=>l+(t-times[0])/(times.at(-1)-times[0])*(r-l);
  const yy=v=>h-(v-lo)/(hi-lo)*(h-b);
  const line=(x1,y1,x2,y2,stroke,width=1,dash="")=>draw("line",{x1,y1,x2,y2,stroke,"stroke-width":width,"stroke-dasharray":dash});
  const text=(x,y,v,a="middle")=>draw("text",{x,y,"text-anchor":a,"font-size":fs},v);
  const rawStep=(hi-lo)/(wide?6:4.5),base=10**Math.floor(Math.log10(rawStep));
  const step=base*[1,2,2.5,5,10].reduce((a,b)=>Math.abs(a-rawStep/base)<Math.abs(b-rawStep/base)?a:b);
  const startTick=Math.ceil(lo/step);
  for(let j=0;j<12 && startTick+j<=Math.floor(hi/step);j++){
    const i=startTick+j,v=i*step,py=yy(v);
    line(l,py,r,py,i?"#d8e4e5":"#a1b5b6");text(l-7,py+4,fmt(v,5),"end");
  }
  const ticks=wide?6:4;
  for(let i=0;i<=ticks;i++){
    const v=times[Math.round((times.length-1)*i/ticks)];
    text(xx(v),h+21,fmt(v,4),i===0?"start":i===ticks?"end":"middle");
  }
  const path=(v,color,dash,width)=>draw("path",{d:v.map((a,i)=>(i?"L":"M")+xx(times[i]).toFixed(2)+" "+yy(a).toFixed(2)).join(""),fill:"none",stroke:color,"stroke-linejoin":"round","stroke-linecap":"round","stroke-width":width,"stroke-dasharray":dash});
  path(y,obsColor,"",wide?2.85:2.6);
  if(p)path(p,fitColor,"6 4",wide?2.5:2.3);
  const axis=mark===null?null:line(xx(mark),b,xx(mark),h,"#526b6e",1.2,"4 3");
  fig.append(svg);
  if(!active)return fig;
  svg.setAttribute("tabindex",0);
  const read=el("figcaption",caption);
  fig.append(read);
  const rule=line(l,b,l,h,"#426a77",1.3);
  const dots=[y,p].filter(Boolean).map((_,i)=>draw("circle",{r:4,stroke:"white",fill:i?fitColor:obsColor,"stroke-width":1.6}));
  let i=0;
  function show(idx){
    i=Math.max(0,Math.min(times.length-1,idx));
    rule.setAttribute("x1",xx(times[i]));rule.setAttribute("x2",xx(times[i]));
    rule.style.display="";if(axis)axis.style.display="none";
    dots.forEach((dot,k)=>{dot.style.display="";dot.setAttribute("cx",xx(times[i]));dot.setAttribute("cy",yy(k?p[i]:y[i]));});
    read.textContent="t "+fmt(times[i],6)+"   ·   "+(p?"Observed":series)+" "+fmt(y[i],6)+(p?"   ·   "+series+" "+fmt(p[i],6)+"   ·   Error "+fmt(p[i]-y[i],5):"");
  }
  function clear(){
    rule.style.display="none";dots.forEach(x=>x.style.display="none");
    if(axis)axis.style.display="";
    read.textContent=caption;
  }
  svg.onpointermove=ev=>{
    const pos=((ev.clientX-svg.getBoundingClientRect().left)*W/svg.getBoundingClientRect().width-l)/(r-l);
    const target=times[0]+pos*(times.at(-1)-times[0]);
    let j=0;
    for(let k=1;k<times.length;k++)if(Math.abs(target-times[k])<Math.abs(target-times[j]))j=k;
    show(j);
  };
  svg.onfocus=()=>show(i);svg.onpointerleave=clear;svg.onblur=clear;
  svg.onkeydown=ev=>{if(["ArrowRight","ArrowLeft"].includes(ev.key)){ev.preventDefault();show(i+(ev.key==="ArrowRight"?1:-1));}};
  clear();return fig;
}

function cards(id,items){
  for(const [title,v,explanation] of items){
    const box=el("div");box.append(el("span",title),el("b",v),el("small",explanation));
    $(id).append(box);
  }
}
const limitsFor=list=>bounds(list.flatMap(([e,k])=>e.observed[k].concat(e.predicted[k])));
function example(id,n,i,k,heading,limits){
  const e=cases[n].events[i],a=el("article");
  a.append(el("h3",heading),para("NMSE "+fmt(e.per_target[k])+"   ·   RMSE "+fmt(e.rmse[k],4)+(id==="meals"?" pmol/L":"")),
    chart(e.schedule.time,e.observed[k],e.predicted[k],{limits,caption:"Time"+(id==="meals"?" in minutes":"")+" · Move across the curve for values",kind:heading}),
    link("Inspect event and model →",()=>inspect(n,k,i)));
  $(id).append(a);
}
const device=find("Alien device hard","functional");
const mealA=find("T2 canonical easy","named"),mealB=find("T2 canonical hard","named");
function intro(){
  say("lead","The models selected on training data forecast every event. Mean NMSE rose from "+fmt(d.validation.mean,4)+" on validation to "+fmt(t.mean,4)+" on test. Most of the error came from the hard alien device.");
  cards("hero",[
    ["Mean test NMSE",fmt(t.mean,5),"28 equally weighted variants"],
    ["Panel mean",fmt(t.panel_mean,5),"16 groups of shared data"],
    ["Median event",fmt(t.event_summary.median,4),"Worst event "+fmt(t.event_summary.worst,4)],
    ["Forecasts",t.event_summary.scored+" / "+t.event_summary.events,"No fallback or refitting"]
  ]);
  say("cause","The model missed the response to a fast sine wave and to a signal that oscillated faster over time. Together, across both descriptions, they contributed "+(100*totals.largest_four_share).toFixed(1)+"% of the total error. A single pulse with larger amplitude had an NMSE of "+fmt(cases[device].events[0].nmse,4)+".");
  const arr=cases[device].events,devRange=limitsFor([[arr[1],"v01"],[arr[2],"v01"]]);
  for(const i of [1,2])example("hard",device,i,"v01","Hard device · "+title(arr[i]),devRange);
  const families=[...familyOrder.map(k=>[k==="Alien"?"Alien device":k,groups.family[k]]),["All variants",{...t,test:t.mean,feature:diag.complete,response:diag.contrasts,train:d.training.mean,validation:d.validation.mean}]];
  table("families",["Family","Variants","Train","Validation","Test NMSE","Features","Responses"],families.map(([key,v])=>[key,v.variants,fmt(v.train),fmt(v.validation),el("strong",fmt(v.test)),ratio(v.feature),ratio(v.response)]));
  const all=names.filter(n=>cases[n].family==="T2").flatMap(n=>cases[n].events);
  const sum=items=>items.reduce((acc,u)=>acc+u.nmse,0);
  say("mealInfo","A single large meal accounted for "+(100*sum(all.filter(e=>e.protocol==="test_meal_180g_t0"))/sum(all)).toFixed(1)+"% of the error across T2 presentations. Here the named hard model came closer to the peak. Both panels use a common vertical scale and show insulin in pmol/L.");
  const range=limitsFor([mealA,mealB].map(n=>[cases[n].events[1],"I"]));
  for(const n of [mealA,mealB])example("meals",n,1,"I",cases[n].label,range);
}

let model=device,target="v01",idx=1;
function listScores(){
  let list=sorted.filter(n=>$("filter").value==="All"||cases[n].family===$("filter").value);
  if($("sort").value==="error")list.sort((a,b)=>cases[b].test-cases[a].test);
  if($("sort").value==="change")list.sort((a,b)=>cases[b].test-cases[b].validation-cases[a].test+cases[a].validation);
  table("fullTable",["Panel and view","Train","Validation","Test","Median","Worst","Features","Responses"],list.map(n=>{
    const c=cases[n],arr=c.events.map(e=>e.nmse).sort((a,b)=>a-b);
    const i=c.events.findIndex(e=>e.nmse===arr.at(-1));
    const y=c.targets.slice().sort((a,b)=>c.events[i].per_target[b]-c.events[i].per_target[a])[0];
    return [link(label(n),()=>inspect(n,y,i)),fmt(c.train),fmt(c.validation),el("strong",fmt(c.test)),fmt((arr[2]+arr[3])/2),fmt(arr.at(-1)),ratio(c.counts.complete),ratio(c.counts.contrasts)];
  }));
}
const unit=(c,y)=>c.formal.channels.find(v=>v.name===y)?.unit||"";
const unitText=(c,y)=>unit(c,y)?" "+unit(c,y):"";
const featureName={end:"Final value",high_height:"Peak height",high_timing:"Peak time",high_pattern:"Two peaks",low_height:"Trough depth",low_timing:"Trough time",low_pattern:"Two troughs"};
const checkName=k=>({
  end:"Final level",time:"Time",level:"At measured time",extreme:"At own extreme",turn1:"First turn",turn2:"Second turn",turn3:"Third turn",swing_first:"First change",swing_second:"Second change",own_first:"Own first change",own_second:"Own second change"
})[k.replace(/^(high|low)_/,"")]||k;
function equationView(c,e){
  const m=d.models[model],q=m.equations,short=q.short?.dynamics?q.short:q;
  const start=q.initial[idx],box=$("eq");
  const fmtList=xs=>xs.map(v=>fmt(v,7)).join(", ");
  const def=(xs,prefix)=>xs.map((name,i)=>prefix+(i+1)+" ↔ "+name).join("     ");
  const raw=[...(short.shared||[]),...q.edits,...short.dynamics,...short.outputs];
  const equations=raw.map(line=>line.replace(/(?:\d+\.\d+|\d+e[+-]\d+)(?:e[+-]\d+)?/gi,x=>fmt(+x,7)));
  box.replaceChildren(para("Training choice "+m.choice+" · "+q.states.length+" differential coordinates. The solver uses internal states q and supplied signals u which can be scaled. The public time t and internal time s can differ. Coefficients are shown to seven significant digits."),
    el("pre",def(q.states,"q")+"\n"+def(q.signals,"u")),el("pre",equations.join("\n\n")),
    el("h3",e.event+" · Initial values"),
    el("pre","q(0) = ["+fmtList(start.state)+"]\nu(0) = ["+fmtList(start.supplied)+"]\nds/dt = "+(Array.isArray(start.ds_dt)?"varies by interval":fmt(start.ds_dt,7))),
    para("Largest discrepancy under an alternate integration rule was "+fmt(m.alternate_gap_sd[idx])+" training SD on this event. Path check "+c.paths+". Scientific assessment "+c.conclusion+"."));
  const details=el("details");
  details.append(el("summary","Full precision for this event"),el("pre",JSON.stringify({...m,equations:{...q,initial:start,short:undefined}},null,2)));
  box.append(details);
}
function focus(){
  const c=cases[model],e=c.events[idx],time=e.schedule.time,obs=e.observed[target],pred=e.predicted[target];
  const resid=$("resid").checked;
  say("caption",title(e)+" · "+target);
  say("metrics","Target NMSE "+fmt(e.per_target[target])+"   ·   RMSE "+fmt(e.rmse[target])+unitText(c,target)+"   ·   Initial error "+fmt(e.start_error[target],4)+"   ·   Event NMSE "+fmt(e.nmse)+"   ·   Variant NMSE "+fmt(c.test));
  const delta=pred.map((v,i)=>v-obs[i]);
  const fig=chart(time,resid?delta:obs,resid?null:pred,{
    large:true,kind:target+" in "+title(e),series:resid?"Error":"Forecast",
    caption:(resid?"Forecast minus observation":"Solid observed · Dashed forecast")+"    /    Move over the plot or focus and use arrow keys."
  });
  $("focus").replaceChildren(fig);
  const limits=$("share").checked?limitsFor(c.events.map(a=>[a,target])):null;
  $("all").replaceChildren(...c.events.map((a,i)=>{
    const card=link("",()=>inspect(model,target,i),"card");
    card.setAttribute("aria-pressed",String(i===idx));
    card.append(el("strong",title(a)),el("span",a.event+" · NMSE "+fmt(a.per_target[target]),"note"),
      chart(a.schedule.time,a.observed[target],a.predicted[target],{small:true,active:false,limits,kind:title(a)+" · "+target}));
    return card;
  }));
  const criteria=e.criteria[target],rows=[];
  for(const [kind,v] of Object.entries(criteria.groups)){
    for(const k of v.checks){
      const test=criteria.checks[k];
      rows.push([featureName[kind],checkName(k),fmt(test.observed),fmt(test.predicted),
        "tolerance" in test?"± "+fmt(test.tolerance,4):"0.5× to 2×",status(test.ok)]);
    }
  }
  table("features",["Feature","Check","Observed","Forecast","Tolerance","Result"],rows);
  const mark=c.landmarks.find(p=>p.trajectory_id===e.event&&p.target===target);
  const times=p=>p?p.times.map(v=>fmt(v,5)).join(", "):"no resolved pair";
  say("landmarks","Peak, trough and second peak times. Observed "+times(mark.observed_pair)+". Predicted "+times(mark.predicted_pair)+". A feature passes when all its checks pass.");
  const matched=c.contrasts.pairs.filter(p=>p.target===target);
  if(matched.length)table("matches",["Driver","Reference","Other","Time","Observed","Forecast","RMSE","Other signals changed","Response"],
    matched.map(q=>[q.driver,q.off,q.on,fmt(q.peak_time),fmt(q.observed),fmt(q.predicted),fmt(q.rmse),
      q.changed_auxiliaries.join(", ")||"None",q.informative?status(q.adequate):"Weak signal"]));
  else $("matches").replaceChildren(para("No eligible within-test comparison for this target."));
  equationView(c,e);
  $("signals").replaceChildren();
  for(const key of ["inputs","auxiliaries"])for(const [k,values] of Object.entries(e.schedule[key])){
    const box=el("div");
    box.append(el("h3",k+unitText(c,k)),chart(time,values,null,{series:k,kind:k,caption:key==="inputs"?"Supplied input":"Supplied auxiliary"}));
    $("signals").append(box);
  }
  say("spec",JSON.stringify({variant:model,protocol:e.protocol,initial:e.schedule.initial,
    covariates:e.schedule.covariates,formal:c.formal,assumptions:c.assumptions},null,2));
}
function inspect(n,y,i,scroll=true){
  const c=cases[n];model=n;target=y;idx=i;
  $("variant").value=n;
  choose("target",c.targets.map(k=>[k,k+unitText(c,k)]),y);
  choose("event",c.events.map((e,index)=>[String(index),e.event+" · "+title(e)]),String(i));
  if(location.hash!=="#curves")location.hash="curves";
  else {focus();if(scroll)window.scrollTo(0,0);}
}
function pulse(){
  const n=$("pCase").value,p=d.pulses[n],a=p.test.metric;
  const limits=bounds(Object.values(p).flatMap(v=>v.observed.concat(v.predicted)));
  $("delta").replaceChildren();
  $("levels").replaceChildren();
  for(const event of ["training","test"]){
    const x=p[event],m=x.metric,card=el("article");
    const heading=event==="training"?"Training infusion":"Stronger test infusion";
    card.append(el("h3",heading+" · minute "+fmt(m.peak_time)),
      para("Observed "+fmt(m.observed)+"   ·   Predicted "+fmt(m.predicted)+" pmol/L"),
      chart(x.time,x.observed,x.predicted,{limits,mark:m.peak_time,kind:heading,caption:"Time in minutes · RMSE "+fmt(m.rmse,4)+" pmol/L"}));
    $("delta").append(card);
  }
  say("pulseHelp","At minute "+fmt(a.peak_time)+", the error for the stronger infusion was "+fmt(a.error_at_peak,4)+" pmol/L. "+
    (a.changed_auxiliaries.length?"Additional supplied signals changed ("+a.changed_auxiliaries.join(", ")+").":"No supplied auxiliary changed.")+
    " The registered test-only schedule comparisons contain no such matched pair.");
  table("pulseTable",["View","Observed at 44","Predicted at 44","Observed at 37","Predicted at 37","Test RMSE","Test check"],sorted.filter(k=>k in d.pulses).map(k=>{
    const {training:{metric:b},test:{metric:m}}=d.pulses[k];
    return [link(label(k),()=>{$("pCase").value=k;pulse();window.scrollTo(0,0)}),fmt(b.observed),fmt(b.predicted),fmt(m.observed),fmt(m.predicted),fmt(m.rmse),status(m.adequate)];
  }));
  const x=p.test,range=bounds([...x.observed_on,...x.predicted_on,...x.observed_off,...x.predicted_off]);
  for(const part of ["off","on"]){
    const card=el("article"),heading=part==="off"?"Meal only · Training reference":"Meal plus infusion · Test";
    card.append(el("h3",heading),chart(x.time,x["observed_"+part],x["predicted_"+part],
      {limits:range,mark:a.peak_time,kind:heading,caption:"Insulin in pmol/L · Time in minutes"}));
    if(part==="on")card.append(link("Inspect the test equation →",()=>inspect(n,a.target,cases[n].events.findIndex(e=>e.event===a.on))));
    $("levels").append(card);
  }
}

function checks(){
  const box=$("checks");
  const grid=(id,titles,rows)=>{
    const target=el("div","","scroll");target.id=id;box.append(target);table(id,titles,rows);
  };
  box.append(el("p","Each model received the formal task, target values at the start and the permitted signals. All later target values were withheld until the forecasts were recorded. The model was fixed on all training events, with zero language-model calls during evaluation."),
    el("p","For each target, divide errors by the population standard deviation of its training values including starts. Average squared errors over post-start times, then over targets, events and variants. The panel mean first groups repeated variants by their numerical training data."));
  const v=[d.training,d.validation,t];
  grid("scoresQA",["Quantity","Training","Validation","Test"],[
    ["Events",...v.map(r=>r.event_summary.events)],["Mean across variants",...v.map(r=>fmt(r.mean,7))],
    ["Mean across panels",...v.map(r=>fmt(r.panel_mean,7))],["Mean across events",...v.map(r=>fmt(r.event_summary.mean,7))],
    ["Median event",...v.map(r=>fmt(r.event_summary.median,6))],["Worst event",...v.map(r=>fmt(r.event_summary.worst,6))],
    ["Complete features",...v.map(r=>ratio(r.diagnostics.complete))],["Individual criteria",...v.map(r=>ratio(r.diagnostics.individual))],
    ["Matched responses",...v.map(r=>ratio(r.diagnostics.contrasts))],["Numerical fallbacks",...v.map(r=>r.fallbacks)]
  ]);
  box.append(el("h2","What the test covers"),
    el("p","The 24 originally reserved variants scored "+fmt(groups.source.reserved.test,6)+". Four basin variants scored "+fmt(groups.source["new storms"].test,6)+" on the separately registered storms. The frozen method predates those storms. Earlier protocols were visible to developers. These are held-out events in familiar systems."),
    el("p","Counting each numerical panel once gives "+totals.one_view_events+" event entries. The same physical event can underlie multiple panels. No complete test request was seen in training or validation. The clock and external inputs matched training in "+totals.overlap.train.seen_inputs+" cases and validation in "+totals.overlap.val.seen_inputs+" cases with other context changed."),
    el("h2","Trajectory features and matched responses"));
  grid("feats",["Feature","Training","Validation","Test"],
    Object.keys(featureName).map(k=>[featureName[k],...v.map(r=>ratio(r.diagnostics.features[k]||[0,0]))]));
  box.append(el("p","The forecasts showed two peaks in "+ratio(totals.peak_pair)+" traces with an observed pair and in "+ratio(totals.extra_pair)+" without one. The full pattern check requires all three turning times and both changes in level, measured at the observed and predicted turns."),
    el("p",qa.pairs+" pairs of schedules yielded "+qa.pair_outputs+" target comparisons. The model passed "+ratio(totals.contrasts.same_auxiliaries)+" with unchanged auxiliaries and "+ratio(totals.contrasts.changed_auxiliaries)+" with changing auxiliaries. Two comparisons with negligible signals count in the denominator. A failed comparison in a disconnected control does not imply a missing causal path."),
    el("h2","Numerical audit"),
    el("p","A separate calculation reconstructed all "+int(totals.scored_samples)+" scored samples from the issued arrays and matched the recorded scores. One worker and four workers produced byte-identical prediction files. The maximum discrepancy under a second integration formula was "+fmt(Math.max(...Object.values(d.models).flatMap(m=>m.alternate_gap_sd)),4)+" training SD."),
    el("p","For "+qa.measured+" model coordinates set directly from measurements, the largest initial error was "+fmt(qa.max_measured_gap,4)+". Of "+(qa.forecast_histories-qa.measured)+" other target starts, "+qa.other_gaps_gt_1e_8+" differed by more than 10⁻⁸, all for disposal on T2-easy. The largest gap was "+fmt(qa.max_other_gap,5)+" mg/kg/min. Starting samples are displayed but excluded from NMSE."));
  say("pins",JSON.stringify(d.receipts,null,2));
}
function render(){
  const requested=location.hash.slice(1);
  const active=["scores","curves","insulin","methods"].includes(requested)?requested:"results";
  for(const section of document.querySelectorAll("main>section"))section.hidden=section.id!==active;
  for(const a of document.querySelectorAll("nav a")){
    if(a.hash==="#"+active)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");
  }
  if(active==="curves")focus();
  if(active==="insulin")pulse();
  if(active==="scores")listScores();
  window.scrollTo(0,0);
}
intro();checks();
choose("filter",["All",...familyOrder].map(k=>[k,k]),"All");
choose("pCase",sorted.filter(n=>n in d.pulses).map(n=>[n,label(n)]),mealB);
choose("variant",sorted.map(n=>[n,label(n)]),model);
choose("target",[[target,target]],target);
choose("event",cases[device].events.map((e,i)=>[String(i),e.event+" · "+title(e)]),String(idx));
$("variant").onchange=()=>{const n=$("variant").value;inspect(n,cases[n].targets[0],0)};
$("target").onchange=()=>inspect(model,$("target").value,idx);
$("event").onchange=()=>inspect(model,target,Number($("event").value));
$("back").onclick=()=>inspect(model,target,(idx+5)%6);
$("forward").onclick=()=>inspect(model,target,(idx+1)%6);
$("resid").onchange=$("share").onchange=focus;
$("filter").onchange=$("sort").onchange=listScores;
$("pCase").onchange=pulse;
for(const b of document.querySelectorAll("[data-go]"))b.onclick=()=>{location.hash=b.dataset.go;};
window.addEventListener("hashchange",render);
render();
})();
