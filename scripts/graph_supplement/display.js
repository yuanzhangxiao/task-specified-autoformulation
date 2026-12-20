"use strict";
function keyLabels(id,names){
  const wrap=$(id);wrap.replaceChildren();
  for(const [s,name] of Object.entries(names)){
    const tag=element("span");tag.append(element("i",null,s),document.createTextNode(name));wrap.append(tag);
  }
}
const tasks=Object.keys(S.by).sort((a,b)=>title(a).localeCompare(title(b)));
const coupled=tasks.filter(k=>Object.values(S.by[k]).some(x=>x.full&&x.omitted));
const effectNames={lag:"Delayed level",rise:"Rising response",initial:"Reference and start",intact:"Intact"};
const family={v3:"Recovery",v4:"Inhibition"};
const routes={v3:"Cubic recovery",v4:"Lagged inhibition"};
const fmt5=x=>fmt(x,5);
const equal=(a,b)=>Math.abs(a-b)<1e-10;
const rawNames=a=>a.map(n=>[n,title(n)]);
function events(id,name,preferred=null){
  const options=Object.keys(S.by[name]).map(k=>[k,k]);
  selectList(id,options);
  if(preferred&&preferred in S.by[name])$(id).value=preferred;
}
function peakList(peaks){return peaks?peaks.map(p=>cut(p.time)).join(", ")||"none":"–";}
function trace(){
  const key=$("pulse").value;
  const eid=$("example").value;
  const box=S.by[key][eid];
  const full=$("side").value==="full";
  const a=box[$("side").value];
  const target=a.target;
  const id=$("path").value;
  const t=box.row.time;
  const conventional=key===S.example?.name;
  const unit=conventional?"Time (min)":"Time";
  const code=target+(conventional?" ("+S.example.units[target]+")":"");
  const sourceNames=a.ports.map((v,i)=>["input"+i,"Direct · "+v]);
  const names={...effectNames,...Object.fromEntries(sourceNames)};
  const source=id in names?id:(sourceNames[0]?.[0]||"lag");
  selectList("path",[...sourceNames,["rise",names.rise],["lag",names.lag]]);
  $("path").value=source;
  const p=a.parts;
  keyLabels("pieces",{revised:"Level",previous:"Rise",extra:"Direct",forcing:"Start"});
  keyLabels("curves",{observed:"Measured",revised:"Intact",previous:"With deletion"});
  $("parts").replaceChildren();$("changes").replaceChildren();
  const parts=[{s:"forcing",name:names.initial,y:p.initial},{s:"previous",name:names.rise,y:p.rise},{s:"revised",name:names.lag,y:p.lag}];
  if(sourceNames.length)parts.push({s:"extra",name:"Direct sum",y:t.map((_,i)=>sourceNames.reduce((s,[k])=>s+p[k][i],0))});
  plot("parts",{label:code,caption:"Additive contributions",time:t,series:parts,unit});
  const peakPairs=a.peaks.intact?[["revised",a.peaks.intact],["previous",a.peaks[source]]]:[];
  plot("changes",{label:code,caption:full?"All-event fit":"Omitted event",time:t,series:[
    {s:"observed",name:"Measured",y:box.row.targets[target]},{s:"previous",name:"Without term",y:a.series[source]},{s:"revised",name:"Intact",y:a.series.intact}],unit,peaks:peakPairs});
  const near=$("nearby");
  near.replaceChildren();
  let dip="";
  const measuredPeaks=a.peaks.observed;
  if(measuredPeaks&&measuredPeaks.length>=2){
    const from=measuredPeaks[0].time;
    const to=measuredPeaks[1].time;
    const pad=(to-from)*.25;
    const left=t.findIndex(x=>x>=from-pad);
    const right=1+t.findLastIndex(x=>x<=to+pad);
    const cropped=v=>v.slice(left,right);
    const depth=(values,peaks)=>{
      const i=t.indexOf(peaks[0].time),j=t.indexOf(peaks[1].time);
      return values[i]-Math.min(...values.slice(i,j+1));
    };
    const observed=box.row.targets[target];
    if (a.peaks.intact.length>=2) {
      dip=" The drop from the first peak to the next valley is "+fmt(depth(observed,measuredPeaks),2)+" in the data and "+fmt(depth(a.series.intact,a.peaks.intact),2)+" in the intact model"+(conventional?" (pmol/L)":"")+".";
    }
    plot(near,{label:"First two measured maxima",caption:"Detail · "+code,time:cropped(t),unit,
        series:[{s:"observed",name:"Measured",y:cropped(observed)},{s:"previous",name:"Without term",y:cropped(a.series[source])},{s:"revised",name:"Intact",y:cropped(a.series.intact)}]});
  }
  const terms=["intact","rise","lag",...sourceNames.map(o=>o[0])];
  const outcome=k=>a.peaks[k]?.length??"–";
  const rows=terms.map(k=>[k==="intact"?"Intact":"Remove "+names[k],outcome(k),peakList(a.peaks[k]),num(a.loss[k],a.loss.intact)]);
  rows.unshift(["Measured",outcome("observed"),peakList(a.peaks.observed),"–"]);
  table("drop",["Source removed","Peaks","Peak times",target+" NMSE"],rows);
  text("pathInfo",eid+" · "+(full?"The fit includes this event.":"This event is excluded from fitting.")+
    (a.chosen?" The primary rule chose this compact model.":" The compact graph was a comparison. The primary rule kept its earlier graph.")+
    dip+(conventional&&eid===S.example.event&&!full?" There was no nonzero administration in this fitting subset. The direct gain was unidentified.":""));
  const lost=a.peaks.intact&&a.peaks[source].length<a.peaks.intact.length;
  const change=equal(a.loss[source],a.loss.intact)?"leaves NMSE unchanged":(a.loss[source]<a.loss.intact?"lowers":"raises")+" NMSE from "+fmt5(a.loss.intact)+" to "+fmt5(a.loss[source]);
  text("insight","Removing "+names[source].toLowerCase()+" "+change+(lost?" and removes at least one peak.":".")+
    " Peak count uses 2% prominence and a roughness floor. A dash means no informative peak check.");
}
const dataset=task=>Object.values(S.by[task]);
function meanAt(task,scope,k){
  return avg(dataset(task).map(e=>e[scope][k]));
}
function panel(){
  const tableRows=tasks.map(k=>[title(k),dataset(k).length,fmt5(meanAt(k,"event","original")),
    fmt5(meanAt(k,"event","final")),fmt5(meanAt(k,"command","original")),
    fmt5(meanAt(k,"command","after")),fmt5(meanAt(k,"command","final"))]);
  table("panels",["Public prompt","n","Event · original","Event · inner","Command · original","Command · segments","Command · inner"],tableRows);
  const rows=Object.values(S.by).flatMap(r=>Object.values(r));
  text("scope",rows.length+" trajectories across "+tasks.length+" public descriptions · Training data only · Four omissions per split");
  const d=S.devices[0];
  text("reading","For "+title(d)+", inner selection changes event-split mean NMSE from "+fmt5(meanAt(d,"event","original"))+" to "+fmt5(meanAt(d,"event","final"))+". With grouped commands it changes the segment-enabled mean from "+fmt5(meanAt(d,"command","after"))+" to "+fmt5(meanAt(d,"command","final"))+". The two device wordings repeat the same numerical experiment.");
}
function inspect(){
  const q=S.by[$("task").value][$("example2").value];
  const row=q.row, a=q[$("split").value];
  const choice=a.choices;
  const last=choice?routes[choice.nested]:display(a.method);
  text("which",a.fold+" · "+display(a.method)+" "+fmt5(a.original)+" NMSE. "+(choice?"After inner comparison, "+last+" gives "+fmt5(a.final)+".":"The comparison leaves this graph unchanged."));
  const group=$("targets"),controls=$("stimuli");
  group.replaceChildren();controls.replaceChildren();
  const names={observed:"Observed",previous:"Original choice"};
  if(choice)names.revised="Inner choice";
  keyLabels("eventLegend",names);
  for(const [k,y] of Object.entries(row.targets)){
    const series=[{s:"observed",name:"Measured",y},{s:"previous",name:"Original",y:a.default[k]}];
    if(choice)series.push({s:"revised",name:"Inner",y:a.candidates[choice.nested][k]});
    plot(group,{time:row.time,label:k,series});
  }
  for(const [k,y] of Object.entries(row.inputs)){
    plot(controls,{time:row.time,label:k,series:[{s:"forcing",name:"Input",y}],caption:"Command"});
  }
}
function jump(name,side,eid){
  $("task").value=name;events("example2",name,eid);$("split").value=side;inspect();
  $("which").scrollIntoView({block:"center"});
}
function detail(){
  const task=$("deviceName").value;
  const side=$("deviceSplit").value;
  const r=dataset(task).map(q=>({...q,...q[side]}));
  const groups=[...new Set(r.map(q=>q.fold))].sort();
  const err=(entries,k)=>avg(entries.map(q=>q.nmse[k]));
  table("folds",["Group","Inner · recovery","Inner · inhibition","Training choice","Inner choice","Omitted · recovery","Omitted · inhibition"],groups.map(id=>{
    const rows=r.filter(q=>q.fold===id).sort((a,b)=>b.final-a.final);
    const q=rows[0];
    const tag=element("button",id);tag.onclick=()=>jump(task,side,q.row.trajectory_id);
    return [tag,fmt(q.inner.v3),fmt(q.inner.v4),family[q.choices.risk],family[q.choices.nested],fmt(err(rows,"v3")),fmt(err(rows,"v4"))];
  }));
  const choice=k=>fmt(err(r,k));
  text("loopNote","Across "+r.length+" events, recovery alone scores "+choice("v3")+", inhibition alone "+choice("v4")+", the sensitivity rule "+choice("risk")+" and inner selection "+choice("nested")+". These are scores of fixed policies. The data do not identify a unique mechanism.");
  const limits=S.limits[task][side];
  const upper=limits.mean;
  table("limits",["Sensitivity","Inner choice","Hindsight · group","Hindsight · event","Hindsight · mix per event"],[
    ["risk","nested","fold_fixed","event_fixed","event_segment"].map(k=>fmt(upper[k]))
  ]);
  const [hard,bound]=Object.entries(limits.events).sort((a,b)=>b[1].segment-a[1].segment)[0];
  const actual=S.by[task][hard][side].nmse;
  text("hardest",hard+" · Even the best weighted average on this event scores "+fmt(bound.segment)+
    " NMSE. The two models score "+fmt(actual.v3)+" and "+fmt(actual.v4)+". A better selector alone cannot beat this bound with these two trajectories.");
  const gain=q=>q.nmse.risk-q.nmse.nested;
  const gainExample=[...r].sort((a,b)=>gain(b)-gain(a))[0];
  const worst=[...r].sort((a,b)=>b.final-a.final)[0];
  const top=gain(gainExample)>1e-10?gainExample:[...r].sort((a,b)=>a.final-b.final)[0];
  $("extremes").replaceChildren();
  for(const [q,cap] of [[top,gain(top)>1e-10?"Largest gain over sensitivity":"Lowest remaining error"],[worst,"Largest remaining error"]]){
    const body=element("div");$("extremes").append(body);
    body.append(element("h3",cap));
    const labels=element("div",null,"legend");labels.id="legend-"+$("extremes").children.length;body.append(labels);
    keyLabels(labels.id,{observed:"Measured",previous:"Recovery",revised:"Inhibition"});
    const [k,y]=Object.entries(q.row.targets)[0];
    plot(body,{time:q.row.time,label:q.row.trajectory_id,caption:family[q.choices.nested]+" · "+fmt(q.final),series:[
      {s:"observed",name:k,y},{s:"previous",name:"Recovery",y:q.candidates.v3[k]},{s:"revised",name:"Inhibition",y:q.candidates.v4[k]}]});
    const [name,command]=Object.entries(q.row.inputs)[0];
    plot(body,{time:q.row.time,label:name,series:[{s:"forcing",name:"Command",y:command}],height:142});
  }
}
function interval(v){
  return "["+(Math.floor(v.lower*1e6)/1e6).toFixed(6)+", "+(Math.ceil(v.upper*1e6)/1e6).toFixed(6)+"]";
}
function timeRows(){
  const packet=S.retiming[$("timingSplit").value].packets;
  const k=$("timingTask").value;
  const event=$("timingEvent").value;
  const item=packet[k].events[event];
  const values=item.results;
  const names={prior:"Previous pipeline",selected:"Revised choice",v3:routes.v3,v4:routes.v4,nested:"Inner comparison"};
  table("timingOne",["Issued graph","Forecast NMSE","Best within 5%","Best with any timing"],["prior","selected","v3","v4","nested"].filter(key=>key in values).map(key=>{
    const d=values[key];
    return [names[key],fmt(d["0.05"].original,6),interval(d["0.05"]),interval(d["1.0"])];
  }));
  const t=S.by[k][event].row.time;
  const example=S.example&&k===S.example.name;
  const name=example?" minutes":" time units";
  const limit=values.prior["1.0"].lower;
  const wins=values.selected["0.05"].original<limit-1e-12;
  text("timingDetail","For this event 5% is "+cut(.05*(t[t.length-1]-t[0]))+name+". "+
    (wins?"The revised choice beats the earlier trajectory even if its timing could be chosen after seeing the observations.":"On this event the bound alone cannot establish a gain beyond changes to timing."));
}
function timePanel(){
  const packet=S.retiming[$("timingSplit").value].packets;
  const wins=tasks.filter(key=>packet[key].means.selected["0.05"].original<packet[key].means.prior["1.0"].lower-1e-12);
  table("timingTable",["Task","Previous","Best within 5%","Best with any timing","Revised","Beyond timing"],tasks.map(key=>{
    const m=packet[key].means;
    const rows=Object.values(packet[key].events);
    const count=counts(rows.map(r=>r.results.selected["0.05"].original<r.results.prior["1.0"].lower-1e-12));
    return [title(key),fmt(m.prior["0.05"].original,6),interval(m.prior["0.05"]),interval(m.prior["1.0"]),fmt(m.selected["0.05"].original,6),count+" / "+rows.length];
  }));
  text("timingText","On "+wins.length+" of "+tasks.length+" descriptions the revised forecast averages less error than the best possible retiming of the earlier curves. The last column counts individual events for which the same conclusion holds.");
  timeRows();
}
function timing(){
  if(!S.retiming){$("timing").hidden=true;$("timingNav").hidden=true;return;}
  selectList("timingTask",rawNames(tasks));
  if(S.example)$("timingTask").value=S.example.name;
  events("timingEvent",$("timingTask").value,S.example?.event);
  $("timingSplit").onchange=timePanel;
  $("timingTask").onchange=()=>{events("timingEvent",$("timingTask").value,$("timingEvent").value);timeRows();};
  $("timingEvent").onchange=timeRows;
  for(const k of ["event","command"])$("hashes").append(element("p","Timing bounds by "+k+" · "+S.retiming[k].receipt));
  timePanel();
}
function clocks(){
  const reps=Object.entries(S.clock).filter(([id])=>id.endsWith("/omitted"));
  const cols=["prior","refit","raw","profile","selected"];
  table("clock",["Task","Graph","Parent","Refit","Direct rank","After refit adjustment","Protected"],reps.map(([id,v])=>{
    const [task,g]=id.split("/");
    return [title(task),display(g),...cols.map(q=>fmt5(v[q].mean))];
  }));
  const retained=counts(reps.map(([id,v])=>v.selected.mean<v.refit.mean-1e-10));
  text("speedNote","The protected rule beats refitting alone on "+retained+" of "+reps.length+" graph and prompt combinations. The same examples recur under different labels. A local ranking does not guarantee a gain on a new command.");
  for(const [k,v] of Object.entries({"Path audit":S.effects.receipt,"Timing controls":S.timing,"By event":S.original.nested,"By command":S.grouped.nested})){
    $("hashes").append(element("p",k+" · "+v));
  }
}
function init(){
  selectList("pulse",rawNames(coupled));
  selectList("task",rawNames(tasks));selectList("deviceName",rawNames(S.devices));
  if(S.example){
    $("pulse").value=S.example.name;
    $("task").value=$("deviceName").value=S.example.device;
  }
  const selected=S.example?.event;
  events("example",$("pulse").value,selected);events("example2",$("task").value);
  const worst=dataset($("task").value).sort((a,b)=>b.command.final-a.command.final)[0];
  $("example2").value=worst.row.trajectory_id;
  $("pulse").onchange=()=>{events("example",$("pulse").value,$("example").value);trace();};
  $("task").onchange=()=>{events("example2",$("task").value);inspect();};
  for(const k of ["side","example","path"])$(k).onchange=trace;
  for(const k of ["example2","split"])$(k).onchange=inspect;
  for(const k of ["deviceName","deviceSplit"])$(k).onchange=detail;
  trace();panel();inspect();detail();clocks();timing();
}
let timer;
window.addEventListener("resize",()=>{clearTimeout(timer);timer=setTimeout(()=>{trace();inspect();detail();},160)});
init();
