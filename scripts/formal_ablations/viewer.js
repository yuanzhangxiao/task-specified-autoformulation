"use strict";
(() => {
const $ = id=>document.getElementById(id);
const el = (tag,text="",cls="")=>{
  const v=document.createElement(tag);
  v.textContent=text;
  if(cls) v.className=cls;
  return v;
};
const txt=(id,x)=>{$(id).textContent=x;};
const n=(x,p=5)=>x==null?"—":x===0?"0":Math.abs(x)<1e-5?x.toExponential(p-1):String(+x.toPrecision(p));
const fixed=x=>x.toFixed(6);
const delta=x=>x===0?"0":(x>0?"+":"−")+n(Math.abs(x),4);
const num=x=>x.toLocaleString("en-US");
const rate=x=>x==null?"—":(x>0?"+":"")+(100*x).toFixed(2)+"%";
const hit=p=>p[1]?num(p[0])+" / "+num(p[1]):"—";
const style=d=>d>0?"bad":d<0?"good":"";
const nice=x=>x.replace(/^phase_c_/,"").replace(/_v\d+$/,"").replaceAll("_"," ").replace(/\b[a-z]/g,v=>v.toUpperCase()).replace(/\bCstr\b/g,"CSTR");
const brief=x=>nice(x).replace("Unknown Device Mechanism ","").replace("Controlled Reactor Mechanism ","").replace("Anonymous System Task ","Anonymous ").replace("Anonymous System ","Anonymous ").replace("Dalla Man ","").replace(" Obfuscated","").replace(/ (Rates|Reset)$/,"");
const pretty=x=>JSON.stringify(x,null,2);
function select(id,options,chosen){
  $(id).replaceChildren(...options.map(([value,label])=>new Option(label,value)));
  if(options.some(x=>String(x[0])===String(chosen))) $(id).value=String(chosen);
}
function button(label,action,cls="text"){
  const b=el("button",label,cls);b.type="button";b.addEventListener("click",action);return b;
}
function metric(label,value,detail){
  const box=el("div");
  box.append(el("span",label),el("strong",value),el("small",detail));
  return box;
}
function table(target,headers,rows,active=-1){
  const t=el("table"), h=t.createTHead().insertRow();
  headers.forEach(text=>{const x=el("th",text); x.scope="col";h.append(x);});
  const body=t.createTBody();
  rows.forEach((row,i)=>{
    const tr=body.insertRow();
    if(i===active) tr.className="active";
    for(const cell of row) tr.insertCell().append(cell??"—");
  });
  (typeof target==="string"?$(target):target).replaceChildren(t);
}
const data=JSON.parse($("payload").textContent), s=data.analysis;
const {cases,series,equations,order}=data, titles=s.conditions;
const names=Object.keys(cases).sort(), panels=[...new Set(names.map(k=>cases[k].panel))];
const panel=k=>String(panels.indexOf(cases[k].panel)+1).padStart(2,"0");
const links=Object.values(s.expansions.sites);
const pairsByArm=data.contrasts.map(k=>[k,s.val.pairs[k]]);
const menu=order.map(a=>[a,titles[a]]);
const splitName=x=>x==="val"?"Validation":"Training";
const all=k=>s.val.pairs[k].subsets.all;
const initial="parent__frozen";
const methods={
  parent:"Start after automatic construction and the parent’s original fit.",
  coefficients:"Retain only the opening groups of two, three and three coefficient fits.",
  refit:"Hold structure fixed. Allow 18 coefficient attempts and up to two focused response refits.",
  equations:"Use eight initial refits and two rounds of up to three added terms. Keep the simplest qualifying solution.",
  no_route:"Also allow focused refitting for a missed response. Stop before adding a route.",
  frozen:"After an unsuccessful focused refit, consider up to four routes to correct a response. Preserve earlier successes.",
  unprotected:"Remove only the individual shape veto throughout the search. Continue measuring those checks and protecting responses.",
  extra:"From the frozen choice, try one bounded pass on recurrent training errors. At most one new revision is retained.",
  first_20b:"Offer only the 20B options in the first round. Recompute the subsequent deterministic round and response search.",
  first_combined:"Rank 20B and library options together in round one. Repeat downstream decisions.",
  last_20b:"Keep the first round. Replace the deterministic menu with 20B suggestions in round two.",
  last_combined:"Keep the first round. Rank 20B and library options together in round two."
};
function overview(){
  const v=s.val.arms.frozen,p=all(initial),a=all("refit__frozen"),e=all("frozen__extra");
  $("headline").replaceChildren(
    metric("Frozen validation NMSE",fixed(v.overall.mean),num(v.overall.event_summary.events)+" events · "+names.length+" presentations"),
    metric("Change from parent",rate(p.relative),p.material.lower+" lower · "+p.material.tied+" tied · "+p.material.higher+" higher"),
    metric("Change from refit only",rate(a.relative),"Same ceiling on attempts"),
    metric("Validation features",hit(v.matches.feature),"Under the frozen method"));
  const eq=all("refit__equations"), orderCheck=p.changes.order;
  txt("finding","Most of the improvement came during equation expansion. Through that step the optimizer used "+
    num(s.effort.equations.calls)+" evaluations, close to the "+num(s.effort.refit.calls)+
    " used by the longer refit with fixed equations. The change in mean validation NMSE was "+
    rate(eq.relative)+" relative to that refit. The two searches had different limits and screening costs.");
  const moved=s.val.pairs[initial].tasks;
  const drivers=panels.map(k=>{
    const members=names.filter(x=>cases[x].panel===k).sort((a,b)=>a.localeCompare(b));
    return [members.reduce((t,key)=>t+moved[key].delta,0),members];
  }).sort((a,b)=>a[0]-b[0]).slice(0,2);
  const share=drivers.reduce((t,x)=>t+x[0],0)/(names.length*p.delta);
  const summaries=drivers.map(x=>x[1].map(brief).join(" / ")).join(" and ");
  txt("drivers","From parent to frozen model, "+(100*share).toFixed(1)+"% of the total reduction came from two of the "+
    panels.length+" numerical panels. They were "+summaries+". "+
    (p.panel_range_without_one?.[1]<0?"The mean improvement persisted when we gave panels equal weight and omitted any one panel.":""));
  txt("featureResult","Relative to the parent, revision gained "+p.changes.feature.gained+
    " complete validation features and lost "+p.changes.feature.lost+
    ". The separate check for a dip between two peaks dropped from "+orderCheck.from+" to "+orderCheck.to+
    " of "+orderCheck.total+". See “Dip at measured times” in the trajectory viewer.");
  txt("additional","One extra pass used "+num(s.effort.extra.incremental_calls)+
    " more optimizer evaluations and changed mean NMSE by "+rate(e.relative)+". "+
    e.material.lower+" of "+e.variants+" presentations improved beyond tolerance. "+
    "Complete validation features gained "+e.changes.feature.gained+" and lost "+e.changes.feature.lost+".");
  table("policies",["Policy","Train NMSE","Val. NMSE","Equal panel","Worst event","Features","Responses","+ Terms","Calls"],
    order.map(k=>{
      const a=s.val.arms[k], b=s.effort[k], x=a.overall;
      const key=k==="frozen"?initial:k==="coefficients"?"parent__coefficients":data.contrasts.find(id=>["frozen__"+k,k+"__frozen"].includes(id))||
        ("frozen__"+k);
      return [button(titles[k],()=>{ $("pair").value=key; $("split").value="val"; setPair(true); location.hash="paired"; }),
        fixed(s.train.arms[k].overall.mean),fixed(x.mean),fixed(x.panel_mean),n(x.event_summary.worst),hit(a.matches.feature),hit(a.matches.contrast),b.terms,num(b.calls)];
    }),order.indexOf("frozen"));
  table("definitions",["Policy","Change to the search"],menu.map(([k,t])=>[t,methods[k]]));
}
const describe={
  parent:"All variants with a constructed parent.",refit:"Refitting leaves the equation structure fixed.",
  coefficients:"A coefficient checkpoint precedes all equation expansion.",
  equations:"The equation checkpoint ends before intervention-directed fitting.",
  focused:"The opportunity set includes every presentation that triggered a focused refit, even if it succeeded before graph repair.",
  no_route:"Both policies allow the same focused refits. Only the alternative can add a graph route.",
  unprotected:"Protection is enabled in the alternative. It can change which earlier fits reach later steps.",
  extra:"Only recurrent training errors can trigger the additional pass."
};
const groups={
  feature:"Complete features",individual:"Individual checks",contrast:"Responses",
  isolated:"No auxiliary change",rare:"Rare responses",order:"Double peak ordering"
};
function setPair(reset){
  const pair=s[$("split").value].pairs[$("pair").value];
  const labels={all:"All presentations",opportunity:"Eligible for this step",requested:"Training trigger active"};
  select("subset",Object.entries(pair.subsets).filter(([,g])=>g.variants>0).map(([k,v])=>[k,labels[k]+" ("+v.variants+")"]),reset?"all":$("subset").value);
  match();
}
function match(){
  const part=$("split").value, id=$("pair").value, subset=$("subset").value;
  const entry=s[part].pairs[id], a=entry.left,b=entry.right;
  const res=entry.subsets[subset], {lower,tied,higher}=res.material;
  const included=names.filter(k=>{
    if(subset==="all")return true;
    if(!entry.tasks[k].eligible)return false;
    return subset==="opportunity"||links.some(x=>x.name===k&&x.requested&&x.round===(entry.scope.startsWith("first")?1:2));
  });
  if(included.length!==res.variants) throw Error("Different opportunity counts");
  txt("pairWhy",(describe[entry.scope]||"Only one expansion round changes. An empty proposer menu offers no new terms in that round.")+" "+
    "The comparison includes "+res.variants+" presentations, "+res.panels+" numerical panels and "+res.events+" "+splitName(part).toLowerCase()+" events.");
  $("pairFacts").replaceChildren(
    metric("Mean NMSE change",delta(res.delta),rate(res.relative)+" relative to reference"),
    metric("Lower / tied / higher",lower+" / "+tied+" / "+higher,"Material change by presentation"),
    metric("Changed forecasts",included.filter(k=>entry.tasks[k].different_forecast).length+" / "+included.length,"Any changed sample"),
    metric("Events improved / worse",res.event_counts.lower+" / "+res.event_counts.higher,res.event_counts.tied+" inside the tolerance"));
  const fmt=(name,x,y)=>[name,fixed(x),fixed(y),el("span",delta(y-x),style(y-x))];
  table("weights",["Weight per","Reference","Alternative","Change"],[
    fmt("Presentation",res.left,res.right),fmt("Panel",res.panel_left,res.panel_right),
    fmt("Event",res.event_left,res.event_right),fmt("Worst event",res.worst_left,res.worst_right)]);
  const range=res.panel_range_without_one;
  txt("sensitivity","With no tolerance, "+res.raw.lower+" presentations had lower error and "+res.raw.higher+" had higher error."+
    (range?" Excluding each panel in turn shifts the equal-panel difference between "+delta(range[0])+" and "+delta(range[1])+". This is a sensitivity check on the same predictions.":""));
  table("changes",["Measure","Before","After","Gained","Lost"],Object.entries(groups).map(([k,label])=>{
    const m=res.changes[k];return [label,hit([m.from,m.total]),hit([m.to,m.total]),m.gained,m.lost];
  }));
  const byName=entry.tasks, extent=Math.max(...included.map(k=>Math.abs(byName[k].delta)),1e-14);
  included.sort((l,r)=>byName[l].delta-byName[r].delta||l.localeCompare(r));
  table("effects",["Presentation","Panel","Before","After","Change","← Lower · Higher →","Material","Features + / −","Response + / −"],
    included.map(k=>{
      const r=byName[k], w=(49*Math.abs(r.delta)/extent), bar=el("div","","bar"),v=el("span","",style(r.delta));
      v.style.width=w+"%";v.style.left=(r.delta<0?50-w:50)+"%";bar.append(v);bar.setAttribute("aria-hidden","true");
      const changes=x=>r.changes[x].gained+" / "+r.changes[x].lost;
      const link=button(brief(k),()=>showLargest(k,part,a,b,true));link.title=k;
      return [link,panel(k),n(r.left),n(r.right),el("span",delta(r.delta),style(r.delta)),bar,
        r.material,changes("feature"),changes("contrast")];
    }));
  txt("selection","The table is ordered by the change in error. The highlighted example below uses the largest absolute presentation change.");
  const focus=included.slice().sort((l,r)=>Math.abs(byName[r].delta)-Math.abs(byName[l].delta))[0];
  showLargest(focus,part,a,b,false);
}

function svgNode(type,attrs,parent,label){
  const x=document.createElementNS("http://www.w3.org/2000/svg",type);
  Object.entries(attrs).forEach(([k,v])=>x.setAttribute(k,v));
  if(label!=null) x.textContent=label;
  parent.append(x);
  return x;
}
function draw(id,time,observed,ref,alt,unit,error=false){
  const body=$(id), shade=["#142f39","#b04913","#006e7a"], W=Math.max(body.clientWidth,340), H=W>650?350:283;
  const plot=svgNode("svg",{viewBox:"0 0 "+W+" "+H,tabindex:"0",role:"img","aria-label":"Trajectory chart. Arrow keys inspect samples."},body);
  const l=72, r=W-20, bottom=H-40, top=20;
  const rows=error?[observed.map(()=>0),diff(ref,observed),diff(alt,observed)]:[observed,ref,alt];
  const all=rows.flat(), lower=Math.min(...all),upper=Math.max(...all);
  const margin=(upper-lower)*.08||Math.abs(upper)*.1||1, low=lower-margin,high=upper+margin;
  const x=t=>l+(r-l)*(t-time[0])/(time.at(-1)-time[0]);
  const y=v=>bottom-(bottom-top)*(v-low)/(high-low);
  const steps=W>700?6:4;
  for(let j=0;j<=5;j++){
    const v=low+(high-low)*j/5;
    svgNode("line",{x1:l,y1:y(v),x2:r,y2:y(v),stroke:"#dde7e7"},plot);
    svgNode("text",{x:l-9,y:y(v)+4,"text-anchor":"end"},plot,n(v,4));
  }
  for(let j=0;j<=steps;j++){
    const t=time[0]+(time.at(-1)-time[0])*j/steps;
    svgNode("text",{x:x(t),y:H-18,"text-anchor":j===steps?"end":"middle"},plot,n(t,4));
  }
  svgNode("text",{x:r,y:13,"text-anchor":"end"},plot,unit+" · time →");
  for(const k of [1,2,0]){
    let d="";
    rows[k].forEach((v,i)=>{d+=(i?" L":"M")+x(time[i]).toFixed(2)+" "+y(v).toFixed(2);});
    svgNode("path",{d,fill:"none",stroke:shade[k],"stroke-width":[1.75,3.5,2.3][k],"stroke-linecap":"round","stroke-linejoin":"round",
      "stroke-dasharray":["1.2 4.5","10 6","none"][k]},plot);
  }
  const hair=svgNode("line",{stroke:"#647d82","stroke-width":.8,y1:top,y2:bottom},plot);
  const dots=rows.map((_,i)=>svgNode("circle",{r:4.5,fill:shade[i],stroke:"#fff","stroke-width":1},plot));
  const readout=el("div","","readout");
  let index=0;
  function cursor(i){
    index=Math.min(time.length-1,Math.max(0,i));
    const u=x(time[index]);
    for(const name of ["x1","x2"]) hair.setAttribute(name,u);
    dots.forEach((d,k)=>{d.setAttribute("cx",u);d.setAttribute("cy",y(rows[k][index]));});
    readout.replaceChildren(el("span","t = "+n(time[index],7)),
      el("span","Observed "+n(observed[index],7)),
      el("span",(error?"Reference error ":"Reference ")+n(rows[1][index],7),"first"),
      el("span",(error?"Alternative error ":"Alternative ")+n(rows[2][index],7),"second"));
  }
  plot.addEventListener("pointermove",e=>{
    const box=plot.getBoundingClientRect();
    const u=(e.clientX-box.left)*W/box.width;
    let k=0;
    for(let i=1;i<time.length;i++) if(Math.abs(x(time[i])-u)<Math.abs(x(time[k])-u)) k=i;
    cursor(k);
  });
  plot.addEventListener("keydown",e=>{
    if(!["ArrowLeft","ArrowRight","Home","End"].includes(e.key)) return;
    e.preventDefault();
    cursor(e.key==="Home"?0:e.key==="End"?time.length-1:index+(e.key==="ArrowLeft"?-1:1));
  });
  cursor(ref.reduce((best,c,i)=>Math.abs(c-alt[i])>Math.abs(ref[best]-alt[best])?i:best,0));
  body.replaceChildren(plot,readout);
}
const diff=(a,b)=>a.map((v,i)=>v-b[i]);
const pred=(e,k,y)=>series[e.forecasts[k][y]];
const obs=(e,y)=>series[e.observed[y]];
const get=(split,arm,k)=>s[split].arms[arm].tasks[k];
const view=()=>({k:$("case").value,part:$("part").value,i:+$("sample").value,y:$("target").value,a:$("a").value,b:$("b").value});
function options(k,part,i,y){
  const c=cases[k];
  $("case").value=k;$("part").value=part;
  select("sample",c[part].events.map((e,j)=>[j,e.id]),i);
  select("target",c.targets.map(t=>[t,t]),y);
}
function jump(k,part,i,y,a,b,scroll=true,focusPair=null){
  $("a").value=a;$("b").value=b;$("quantity").value="levels";
  options(k,part,i,y);compare(focusPair);
  if(scroll) $("event").scrollIntoView();
}
function showLargest(k,part,a,b,scroll){
  const xs=get(part,a,k).events,ys=get(part,b,k).events;
  let max=-1, index, target;
  xs.forEach((e,i)=>cases[k].targets.forEach(y=>{
    const gap=Math.abs(e.loss[y]-ys[i].loss[y]);
    if(gap>max){max=gap;index=i;target=y;}
  }));
  jump(k,part,index,target,a,b,scroll);
}
function criteria(e,a,b,y){
  const x=e.criteria[a][y], z=e.criteria[b][y], rows=[];
  const show=row=>el("span",n(row.predicted,6)+(row.ok?" ✓":" ×"),row.ok?"good":"bad");
  for(const [key,item] of Object.entries(x.groups)){
    for(const test of item.checks){
      const c=x.checks[test];
      rows.push([nice(key),nice(test),n(c.observed,6),"tolerance" in c?"± "+n(c.tolerance,5):"0.5× to 2×",show(c),show(z.checks[test])]);
    }
  }
  if(rows.length) table("criteria",["Feature","Component","Observed","Tolerance","Reference","Alternative"],rows);
  else $("criteria").replaceChildren(el("p","No measured feature exceeded the activity threshold for this output and event.","note"));
}
function turns(d,e,y,a,b){
  const check=arm=>d.landmarks[arm].find(z=>z.trajectory_id===e.id&&z.target===y);
  const m=check(a);
  $("turningBlock").hidden=!m;
  if(!m)return;
  const indices=m.observed_pair.indices, times=m.observed_pair.times;
  const measured=y=>indices.map(j=>n(y[j],7));
  table("turning",["Curve",...times.map(t=>"At t = "+n(t)),"Own turning times","Order retained"],[
    ["Observed",...measured(obs(e,y)),times.map(t=>n(t)).join(", "),"—"],
    ...[a,b].map(arm=>{
      const row=check(arm);
      return [titles[arm],...measured(pred(e,arm,y)),row.predicted_pair?.times.map(t=>n(t)).join(", ")||"No pair",row.reversal_retained?"Yes":"No"];
    })
  ]);
}
function trace(k){
  const info=data.traces[k], body=$("trace");
  if(!info.step){
    body.replaceChildren(el("p","There was no change in the best provisional checkpoint during the refit or expansion rounds. The later simplification and response decisions can still differ."));
    return;
  }
  const block=el("div","","scroll");
  table(block,["Event","Target","Check","Observed","Allowed","Protected","Without veto"],info.reasons.map(q=>[
    q.event,q.target,nice(q.criterion),n(q.observed,7),n(q.minimum,7)+" to "+n(q.maximum,7),n(q.retained,7),n(q.alternative,7)
  ]));
  body.replaceChildren(el("p","This trace always compares training with and without feature protection. Given identical candidates, the protected search kept "+
    info.protected+" (NMSE "+n(info.nmse_kept,7)+"). Without protection the best eligible trial was "+
    info.alternative+" ("+n(info.nmse_alternative,7)+"). These are intermediate fits. Later proposals can differ."),block);
}
function equationLines(m){
  const q=m.equations, r=q.short?.dynamics?q.short:q;
  return [...(r.shared||[]),...(q.edits||[]),...r.dynamics,...r.outputs];
}
function formulas(k,part,i,a,b){
  const same=s.models[a][k].formula===s.models[b][k].formula;
  txt("same",brief(k)+" · "+cases[k][part].events[i].id+" · "+(same?"Identical fitted models.":"Different fitted models. Coefficients alone can account for such a change."));
  $("formula").replaceChildren(...[a,b].map((arm,j)=>{
    const card=el("article"), ref=s.models[arm][k], m=equations[ref.token], q=m.equations;
    const p=i+(part==="train"?0:m.training_count), start=q.initial[p];
    const labels=(values,prefix)=>values.map((v,idx)=>prefix+(idx+1)+" ↔ "+v).join("   ");
    const other=new Set(equationLines(equations[s.models[j?a:b][k].token]));
    const expr=el("pre");
    for(const raw of equationLines(m)) expr.append(el("span",String(raw).replace(/(?:\d+\.\d+|\d+e[+-]\d+)(?:e[+-]\d+)?/gi,v=>n(+v,7)),other.has(raw)?"":"changed"));
    const detail=el("details");
    detail.append(el("summary","Full precision and model identifiers"),
      el("pre",pretty({ref,solver:{...q,initial:start,short:undefined},integrationGapSD:m.alternate_gap_sd[p]})));
    const w=s.work[arm][k];
    card.append(el("h3",titles[arm],j?"second":"first"),
      el("p","Choice "+ref.choice+" · Added "+w.states+" state(s), "+w.edges+" route edge(s) and "+w.terms+" term(s).","note"),
      el("pre",labels(q.states,"q")+"\n"+labels(q.signals,"u")),expr,el("h3","Initialization"),
      el("pre","q(0) = ["+start.state.map(x=>n(x,7)).join(", ")+"]\n"+
        "u(0) = ["+start.supplied.map(x=>n(x,7)).join(", ")+"]\n"+
        "ds/dt = "+(Array.isArray(start.ds_dt)?"varies by interval":n(start.ds_dt,7))),detail);
    return card;
  }));
}
function compare(focusPair=null){
  const {k,part,i,y,a,b}=view(),c=cases[k],e=c[part].events[i],unit=c.units[y]||"target units";
  const error=$("quantity").value==="error";
  txt("title",e.id+"  ·  "+y+" ("+unit+")");
  $("legend").replaceChildren(el("span",error?"Zero error":"Observed","obs"),el("span",titles[a],"first"),el("span",titles[b],"second"));
  draw("curve",series[e.time],obs(e,y),pred(e,a,y),pred(e,b,y),unit,error);
  table("trajectoryFacts",["Policy","Output NMSE","RMSE","Initial error","Event NMSE","Presentation NMSE","Training SD"],[a,b].map(arm=>{
    const v=get(part,arm,k),m=v.events[i];
    return [titles[arm],n(m.loss[y],7),n(m.rmse[y],6),n(pred(e,arm,y)[0]-obs(e,y)[0]),n(m.nmse,7),n(v.summary.mean,7),n(v.scales[y])];
  }));
  turns(c[part],e,y,a,b); criteria(e,a,b,y); trace(k); formulas(k,part,i,a,b);
  const contrasts=c[part].contrasts[a].filter(r=>r.target===y);
  $("contrastBlock").hidden=!contrasts.length;
  if(contrasts.length){
    const index=contrasts.findIndex(q=>focusPair?q.driver===focusPair.driver&&q.off===focusPair.off&&q.on===focusPair.on:q.on===e.id||q.off===e.id);
    select("contrast",contrasts.map((q,j)=>[j,q.driver+" · "+q.on+" − "+q.off+(q.mandatory?" · rare":"")]),Math.max(0,index));
    compareResponses();
  }
}
function compareResponses(){
  const {k,part,y,a,b}=view(), d=cases[k][part];
  const c=d.contrasts[a].filter(q=>q.target===y)[+$("contrast").value];
  const r=d.contrasts[b].find(z=>["target","driver","on","off"].every(p=>z[p]===c[p]));
  const [on,off]=[c.on,c.off].map(e=>d.events.find(x=>x.id===e));
  if(on.time!==off.time) throw Error("Different clocks in response");
  const curves=[a,b].map(arm=>diff(pred(on,arm,y),pred(off,arm,y)));
  txt("contrastNote",c.changed_auxiliaries.length?"These supplied auxiliary histories also change across the pair — "+c.changed_auxiliaries.join(", ")+". The input effect cannot be isolated from this pair.":"The other supplied auxiliary histories agree across this pair.");
  draw("contrastPlot",series[on.time],diff(obs(on,y),obs(off,y)),...curves,cases[k].units[y]);
  table("contrastScore",["Policy","Time","Observed Δ","Predicted Δ","Waveform RMSE","Sign","Adequate"],[c,r].map((x,j)=>[
    titles[j?b:a],n(x.peak_time),n(x.observed,6),n(x.predicted,6),n(x.rmse,6),x.sign_ok?"Correct":"Wrong",x.adequate?"Yes":"No"
  ]));
}

function exampleButtons(){
  const list=$("examples");
  const link=(label,fn)=>{list.append(button(label,fn,"pill"));};
  for(const [key,part,label] of [["no_route__frozen","val","Graph repair"],["frozen__extra","val","Extra pass"]]){
    const v=s[part].pairs[key];
    const most=names.filter(k=>v.tasks[k].different_fit).sort((x,y)=>Math.abs(v.tasks[y].delta)-Math.abs(v.tasks[x].delta))[0];
    if(most)link(label,()=>showLargest(most,part,v.left,v.right,false));
  }
  const rare=[],timing=[],dips=[];
  for(const k of names){
    const t=cases[k].train;
    const v=cases[k].val;
    for(const r of v.landmarks.parent){
      const x=v.landmarks.frozen.find(q=>q.trajectory_id===r.trajectory_id&&q.target===r.target);
      if(r.reversal_retained&&!x.reversal_retained&&x.predicted_pair){
        dips.push([k,v.events.findIndex(e=>e.id===r.trajectory_id),r.target]);
      }
    }
    t.contrasts.frozen.forEach(c=>{
      if(!c.mandatory)return;
      const u=t.contrasts.unprotected.find(q=>["target","driver","off","on"].every(z=>q[z]===c[z]));
      if(u.adequate!==c.adequate) rare.push([Math.abs(c.rmse-u.rmse),k,c]);
    });
    t.events.forEach((e,i)=>cases[k].targets.forEach(y=>{
      const x=e.criteria.frozen[y].checks,z=e.criteria.unprotected[y].checks;
      for(const key of ["high_time","low_time"]){
        if(x[key]?.ok && !z[key].ok && z[key].predicted!=null)timing.push([Math.abs(z[key].predicted-x[key].observed)/x[key].tolerance,k,i,y]);
      }
    }));
  }
  if(dips.length){
    const [k,i,y]=dips.sort((a,b)=>a[0].length-b[0].length)[0];
    link("Dip at measured times",()=>jump(k,"val",i,y,"parent","frozen",false));
  }
  const largest=x=>x.sort((a,b)=>b[0]-a[0]||a[1].length-b[1].length)[0];
  if(rare.length){
    const [,k,q]=largest(rare);
    link("Rare response",()=>{
      jump(k,"train",cases[k].train.events.findIndex(x=>x.id===q.on),q.target,"frozen","unprotected",false,q);
      $("traceBlock").open=true;
    });
  }
  if(timing.length){
    const [,k,i,y]=largest(timing);
    link("Lost timing check",()=>jump(k,"train",i,y,"frozen","unprotected",false));
  }
  for(const q of links){
    if(!Object.values(q.choices["20b"].fits).some(r=>r.retained&&r.term?.source==="20b"))continue;
    const arm=q.round===1?"first_20b":"last_20b";
    link("Retained 20B operation",()=>showLargest(q.name,"val","frozen",arm,false));break;
  }
}
function proposals(){
  const {usage:u,rounds:d}=s.expansions,m=d.all.all;
  txt("modelFinding",u.requests+" distinct training requests covered "+m.sites+" expansion decisions. "+
    u.valid+" yielded usable replies. "+(u.finish.length||0)+" reached the generation limit. "+
    "The same reply was reused for byte-identical requests. "+num(u.tokens)+" tokens were consumed, with "+num(u.generated)+" generated.");
  const rows=[];
  for(const [j,name] of [["all","Both rounds"],["first","First"],["last","Second"]]){
    for(const src of ["bank","20b","combined"]){
      const g=d[j].all, q=g[src];
      rows.push([name,src==="bank"?"Library":src==="20b"?"20B only":"Combined",g.sites,src==="bank"?"—":g.valid,
        q.offers,q.new_fitted,q.new_admitted,q.new_selected,q.selected_sites,num(q.calls)]);
    }
  }
  table("proposalTotals",["Round","Menu","Sites","Usable 20B","All offers","New fitted","New eligible","New kept","Sites keeping any","Calls"],rows);
  const part=el("p","New counts refer to operations supplied by 20B outside the deterministic library. Eligible means at least one fitted checkpoint passed the checks. Kept means the operation was present in the final model. Across the "+d.all.requested.sites+
    " sites where the training trigger fired, "+d.all.requested.valid+" had usable replies. Counts by site include reused replies.","note");
  $("proposalTotals").after(part);
  const sub=[];
  let tally=0, empty=0;
  for(const j of [1,2]){
    const key="frozen__"+(j===1?"first":"last")+"_20b";
    for(const good of [true,false]){
      const cohort=links.filter(t=>t.round===j&&(t.status==="valid")===good);
      const effects=cohort.map(t=>s.val.pairs[key].tasks[t.name]);
      const counts=["lower","tied","higher"].map(x=>effects.filter(r=>r.material===x).length);
      if(good) tally+=counts[1];else empty+=counts[0]+counts[2];
      sub.push([j,good?"Usable":"Unusable",effects.length,...counts,
        effects.filter(r=>r.different_fit).length]);
    }
  }
  txt("availability",tally+" of "+m.valid+" sites with a usable answer tied the deterministic result within the specified tolerance. "+
    empty+" material differences arose where a missing answer left the round empty. Later stages could still refit or revise the incumbent.");
  table("strata",["Round","Reply","Decisions","Lower","Tied","Higher","Changed fit"],sub);
  const choices=links.map((v,i)=>[i,brief(v.name)+" · round "+v.round+" · "+v.status]);
  let target=links.findIndex(r=>Object.values(r.choices["20b"].fits).some(q=>q.retained));
  if(target<0)target=links.findIndex(r=>r.status==="valid");
  select("site",choices,Math.max(0,target));
  site();
}
function site(){
  const record=links[+$("site").value],rows=[];
  for(const source of ["bank","20b","combined"]){
    const item=record.choices[source];
    const attempts=Object.values(item.fits).sort((a,b)=>a.tag.localeCompare(b.tag));
    item.terms.forEach((v,i)=>{
      const fit=attempts[i];
      rows.push([source==="bank"?"Library":source==="20b"?"20B only":"Combined",
        el("code",v?.operation||"Unused"),v?.template||"—",v?.settings?.map(x=>n(x,4)).join(", ")||"—",fit.calls,
        fit.admitted.length?"Yes":v?"No":"—",fit.retained?"Yes":v?"No":"—"]);
    });
  }
  txt("suggestions",(record.requested?"The original trigger fired. ":"The original trigger did not fire. ")+
    (record.status==="valid"?record.active+" proposals supplied an eligible argument setting.":"No usable proposal. Generation ended with "+record.reason+"."));
  table("operations",["Menu","Operation","Argument","Settings","Calls","Admitted","Kept"],rows);
  txt("rawSite",pretty(record));
}
function screening(){
  const c=s.construction, d=c.reasons, a=c.early,b=c.late;
  txt("preFinding","The graph checks excluded "+(b.fits-a.fits)+" equations in "+c.with_exclusions+" of "+c.applicable+
    " supported menus. Public requirements alone excluded "+(d.public||0)+", training differences alone excluded "+(d.training||0)+
    " and both excluded "+(d.both||0)+". The separate numerical lower bound excluded "+(d.error_bound||0)+
    " additional equations. Both orders admitted the same "+c.accepted+" fitted candidates and reproduced the same best losses.");
  $("preCosts").replaceChildren(
    metric("Fits before → after",num(b.fits)+" → "+num(a.fits),rate(a.fits/b.fits-1)+" with early checks"),
    metric("Objective evaluations",num(b.calls)+" → "+num(a.calls),rate(a.calls/b.calls-1)+" with early checks"),
    metric("CPU seconds",b.cpu.toFixed(1)+" → "+a.cpu.toFixed(1),"Measured locally"),
    metric("Repairs shortlisted",hit([c.repairs_shortlisted,c.shortlist]),c.parents_containing_repair+" parents contained an exact repair"));
  table("preTable",["Presentation","Fit first","Check first","Accepted","Public only","Training only","Both","Additional bound","Repaired finalists"],
    names.map(name=>{
      const v=c.tasks[name];
      if(!v.applicable)return [brief(name),nice(v.reason),...Array(7).fill("—")];
      return [brief(name),v.late.fits,v.early.fits,v.accepted,...["public","training","both","error_bound"].map(k=>v.reasons[k]||0),
        hit([v.repairs_shortlisted,v.shortlist])];
    }));
}
function verification(){
  const v=s.checks.frozen, q=Object.values(s.checks).flatMap(x=>Object.values(x)), root=$("verification");
  root.append(el("p","Each policy supplied "+v.train.events+" training events and "+v.val.events+
    " validation events. That is "+num(v.val.histories)+" validation target trajectories and "+
    num(v.val.scored_samples)+" post-initial validation samples per policy. All used their committed primary recommendations."),
    el("p","An independent arithmetic check reproduced the NMSEs to within "+n(Math.max(...q.map(r=>r.max_nmse_gap)),4)+
    ". A separate numerical integration checked "+num(Object.keys(equations).length)+" distinct replay records. The largest pointwise gap across both splits was "+
    n(s.max_alternate_gap,4)+" training standard deviations."));
  txt("hashes",pretty({collection:data.artifact_sha256,analysis:s.artifact_sha256,training:s.training,issued:s.issued,scored:s.scored,
    arithmetic:s.arithmetic,equations:s.equations}));
}
function init(){
  overview();
  select("pair",pairsByArm.map(([key,q])=>[key,titles[q.left]+" → "+titles[q.right]]),initial);
  select("case",names.map(k=>[k,brief(k)+" · Panel "+panel(k)]),names[0]);
  select("a",menu,"parent");select("b",menu,"frozen");
  $("pair").onchange=()=>setPair(true);$("split").onchange=()=>setPair(false);$("subset").onchange=match;
  for(const k of ["part","case"])$(k).onchange=()=>{
    options($("case").value,$("part").value,0,$("target").value);compare();
  };
  for(const k of ["a","b","sample","target","quantity"])$(k).onchange=()=>compare();
  $("reverse").onclick=()=>{const {a,b}=view();$("a").value=b;$("b").value=a;compare();};
  $("contrast").onchange=compareResponses;
  $("site").onchange=site;
  setPair(true); exampleButtons(); proposals(); screening(); verification();
  $("problem").hidden=true;
  let repaint;
  window.addEventListener("resize",()=>{
    clearTimeout(repaint);
    repaint=setTimeout(()=>{
      const pos=$("contrast").value;compare();
      if(!$("contrastBlock").hidden){$("contrast").value=pos;compareResponses();}
    },120);
  });
}
window.addEventListener("error",e=>{ $("problem").hidden=false; txt("problem","Display error. "+e.message); });
try{init();}catch(error){$("problem").hidden=false;txt("problem","Could not render the complete report. "+error.message);throw error;}
})();
