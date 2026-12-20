function graphs(){
  const {device,balance}=S.example;
  const ds=S.by[device];
  const m=summary(device);
  const rows=[];
  const held=Object.entries(ds);
  const parts=[...new Set(held.map(([id,q])=>q.events.fold))].sort();
  for(const fold of parts){
    const batch=held.filter(([id,v])=>v.events.fold===fold);
    const q=S.reviews[device+"/"+fold];
    const chosen=batch[0][1].events.methods.selected;
    const gain=arm=>avg(batch.map(([,r])=>r.events.error[arm]));
    rows.push([fold,fmt(q.review.before.risk),fmt(q.review.after.risk),display(chosen),
               fmt(gain("panel")),fmt(gain("challenger")),fmt(gain("selected"))]);
  }
  table("loopTable",["Omitted group","Training score · first","Training score · lagged","Automatic choice","Omitted · first","Omitted · lagged","Omitted · chosen"],rows);
  const worst=held.slice().sort((a,b)=>b[1].events.error.selected-a[1].events.error.selected)[0];
  const best=held.slice().sort((a,b)=>(b[1].events.error.prior-b[1].events.error.selected)-(a[1].events.error.prior-a[1].events.error.selected))[0];
  text("loopResult","The procedure improved "+m.selected.better+" of "+held.length+" forecasts. Mean NMSE fell from "+fmt(m.prior.mean)+" to "+fmt(m.selected.mean)+". Always using the lagged model gives "+fmt(m.challenger.mean)+". Seeing that difference after scoring cannot justify replacing the chosen forecast. Below are the largest gain and the worst chosen forecast.");
  legend("deviceLegend",{observed:"Observed",previous:"Previous",revised:"Automatic",extra:"Lagged model when different"});
  for(const [i,[key,q]] of [best,worst].entries()){
    const pane=element("div");
    $("deviceCases").append(pane);
    pane.append(element("h3",i?"Largest remaining error":"Largest reduction in error"));
    const target=Object.keys(q.out)[0], source=Object.keys(q.inputs)[0];
    const e=q.events, label=e.methods.selected;
    plot(pane,{time:q.t,label:key+" · "+display(label),
      series:traces(q,target,"events",label===e.methods.challenger?"":"challenger"),
      caption:"NMSE "+fmt(e.error.prior,3)+" → "+fmt(e.error.selected,3)});
    plot(pane,{time:q.t,label:"Command · "+source,series:[{s:"forcing",y:q.inputs[source],name:"Command"}],height:137});
    pane.append(linked(device,"Open this event",key));
  }
  legend("balLegend",{observed:"Observed",previous:"Previous",revised:"Automatic choice"});
  for(const id of balance){
    const cases=Object.entries(S.by[id]);
    const [key,q]=cases.sort((a,b)=>b[1].events.error.selected-a[1].events.error.selected)[0];
    const target=Object.keys(q.out)[0], e=q.events;
    const pane=element("div");$("balances").append(pane);
    pane.append(element("h3",title(id)));
    plot(pane,{time:q.t,label:key+" · "+target,series:traces(q,target),dots:true,
      caption:"NMSE "+fmt(e.error.prior)+" → "+fmt(e.error.selected)});
    pane.append(linked(id,"Inspect the largest remaining error",key));
  }
  text("balanceFinding","These are the worst remaining events for each description. The selected balance uses the same three state roles in both cases, without needing the extra measured histories on the easier variant. Predicted and observed curves are nearly coincident. Use the residual view to see their differences.");
}
function roster(){
  const order=$("sort").value, filter=$("filter").value;
  const rows=keys.map(name=>{
    const m=summary(name);
    const d=m.selected.mean-m.prior.mean;
    return {name,m,d};
  }).filter(({name,m,d})=>filter==="all" || (filter==="focus"?S.missing.includes(name):Math.abs(d)>1e-10));
  rows.sort((a,b)=>{
    if(order==="selected")return b.m.selected.mean-a.m.selected.mean;
    if(order==="improve")return a.d-b.d;
    if(order==="loss")return b.d-a.d;
    return title(a.name).localeCompare(title(b.name));
  });
  table("suite",["Task","Events","Previous","First revision","Additional family","Chosen","Strict","Median","Worst"],rows.map(({name,m})=>[
    linked(name),S.summary[name].n,fmt(m.prior.mean),fmt(m.panel.mean),fmt(m.challenger.mean),
    num(m.selected.mean,m.prior.mean,"strong"),fmt(m.strict.mean),fmt(m.selected.median),fmt(m.selected.worst)
  ]));
}
function loadEvents(first=null){
  const id=$("task").value, rows=S.by[id];
  const list=Object.keys(rows).sort((a,b)=>rows[b].events.error.selected-rows[a].events.error.selected);
  selectList("event",list.map(k=>[k,k+"   ·   "+fmt(rows[k].events.error.selected)]));
  if(first&&Object.hasOwn(rows,first))$("event").value=first;
}
function inspect(){
  const id=$("task").value, key=$("event").value;
  const role=$("role").value, compare=$("extra").value;
  const series=S.by[id][key], showOld=$("showOld").checked, residual=$("residual").checked;
  const v=series[role];
  const chosen=v.methods.selected;
  const recKey=id+"/"+v.fold;
  const tokens=[(role==="events"?v.fold:"Training fit")+"   ·   "+display(chosen),
    "NMSE "+fmt(v.error.selected,6),"Previous "+fmt(v.error.prior,6)];
  if(compare)tokens.push($("extra").selectedOptions[0].text+" "+fmt(v.error[compare],6));
  text("caseText",tokens.join("     /     "));
  const marks={};
  if(!residual)marks.observed="Observed";
  if(showOld)marks.previous="Previous";
  if(compare)marks.extra=display(v.methods[compare]);
  marks.revised="Chosen";
  legend("caseLegend",marks);
  $("caseCurves").replaceChildren();$("drivers").replaceChildren();
  for(const target of Object.keys(series.out)){
    plot("caseCurves",{label:(residual?"Residual · ":"")+target,time:series.t,height:290,
      series:traces(series,target,role,compare,residual,showOld),caption:"Target NMSE "+fmt(v.per.selected[target],6)});
  }
  for(const [type,sources] of [["Input",series.inputs],["Auxiliary",series.aux]]){
    for(const [name,y] of Object.entries(sources)){
      plot("drivers",{label:type+" · "+name,time:series.t,series:[{s:"forcing",y,name}],height:196});
    }
  }
  const warnings=[...v.warnings];
  if(v.missing.length)warnings.push("The input varied only outside this fitting subset. Its effect is unresolved for "+v.missing.join(", ")+".");
  const delta=Object.entries(v.start_delta).filter(([k,y])=>Math.abs(y)>1e-10);
  if(delta.length)warnings.push("Generated first output minus observation, excluded from NMSE · "+delta.map(([k,y])=>k+" "+cut(y)).join(", "));
  if(compare&&chosen===v.methods[compare])warnings.push("The two selected options use the identical curve.");
  text("alerts",warnings.join("  "));
  text("caseID",recKey);
  const info=S.reviews[recKey];
  text("caseModel",JSON.stringify({curve:chosen,graph:S.models[recKey]||"Earlier model. Refer to the fit export for the complete graph.",alternative:info.alternative,review:info.review,assessment:info.status},null,2));
}
function checks(){
  const v=S.verification;
  const verified=v?Object.values(v.integrations):[];
  const n=verified.reduce((sum,x)=>sum+x.count,0);
  let main="The reporting code recomputed every plotted NMSE from the stored observations and trajectory values.";
  if(n)main+=" An independent adaptive integration compared "+n+" graph trajectories with the original solver. The largest difference was "+Math.max(...verified.map(x=>x.worst[0])).toExponential(3)+" fitting standard deviations.";
  if(v?.prior.n)main+=" Rebuilding the earlier procedure exactly reproduced "+v.prior.exact+" of "+v.prior.n+" reference forecasts and "+v.prior.scientific_report_matches+" original scientific reports.";
  text("checksText",main);
  text("checksID",JSON.stringify({fits:S.fit,issued:S.issued,scores:S.scores,verification:v},null,2));
}
function begin(){
  overview();
  if(S.example){pulse();graphs();}else for(const e of document.querySelectorAll(".feature"))e.hidden=true;
  roster();checks();
  selectList("task",keys.slice().sort((a,b)=>title(a).localeCompare(title(b))).map(k=>[k,title(k)]));
  if(S.example)$("task").value=S.example.name;
  loadEvents(S.example?.event);inspect();
  $("task").onchange=()=>{loadEvents();inspect();};
  for(const id of ["role","event","extra","showOld","residual"])$(id).onchange=inspect;
  for(const id of ["sort","filter"])$(id).onchange=roster;
  $("drivers").parentElement.ontoggle=e=>{if(e.target.open)inspect();};
  document.documentElement.dataset.ready="true";
}
begin();
