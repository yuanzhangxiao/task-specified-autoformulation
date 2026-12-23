"use strict";
(() => {
const $ = id => document.getElementById(id);
const {cases, summary:s, neutral, command, changes, additional:a, numbered, invariance} = JSON.parse($("data").textContent);
const {parent:base, final:end, previous:old} = s.all;
const arms = ["parent","final",...(old?["previous"]:[])];
const names = {parent:"Initial", final:"Final", previous:"Earlier rehearsal", refit:"Refit", expanded:"Equation search",simple:"Simplification"};
const palette = {measured:"#243637",parent:"#c35521",previous:"#77539f",final:"#006b5c"};
const features = {end:"Final value",high_height:"Peak height",high_timing:"Peak timing",high_pattern:"Double peak",
                  low_height:"Trough depth",low_timing:"Trough timing",low_pattern:"Double trough"};
const by = x=>x.replaceAll("_"," ");
const title = c=>by(c.name.replace(/^phase_c_/,"").replace(/_v[0-9]+$/,""));
const format = (v,n=5)=>v===null||v===undefined?"—":v===0?"0":
  Math.abs(v)<0.0001||Math.abs(v)>1e5?v.toExponential(n-1):String(+v.toPrecision(n));
const ratio = z=>z && z[1]?z[0].toLocaleString("en-US")+" / "+z[1].toLocaleString("en-US"):"—";
const noun=(n,nm)=>n+" "+nm+(n===1?"":"s");
const pct = (x,y)=> y?format(100*x/y,3)+"%":"—";
const text=(id,v)=>{$(id).textContent=v;};
function tag(kind,words="",cls=""){
  const v=document.createElement(kind);
  v.textContent=words;
  if(cls) v.className=cls;
  return v;
}
function pick(words,onClick){
  const el=tag("button",words,"pick");
  el.type="button";
  el.addEventListener("click",onClick);
  return el;
}
function table(id,headers,rows){
  const t=tag("table");
  const h=t.createTHead().insertRow();
  headers.forEach(v=>h.append(tag("th",v)));
  const b=t.createTBody();
  for (const cells of rows){
    const r=b.insertRow();
    for(const value of cells) {
      const td=r.insertCell();
      td.append(value??"—");
      if(value?.className==="track") td.className="trackcell";
    }
  }
  $(id).replaceChildren(t);
  return b;
}
function options(id, entries,selected){
  const nodes=entries.map(([key,title])=>new Option(title,key));
  $(id).replaceChildren(...nodes);
  if(selected!==undefined) $(id).value=String(selected);
}
function metric(label,value,hint){
  const col=tag("div","","metric");
  col.append(tag("span",label),tag("b",value),tag("small",hint));
  $("metrics").append(col);
}
function interventionMatch(x,y){
  return x.driver===y.driver&&x.target===y.target&&x.on===y.on&&x.off===y.off;
}
function rareInputs(){
  const rows=[];
  cases.forEach((c,i)=>{
    for(const p of c.stats.final.contrasts.pairs.filter(x=>x.mandatory)){
      const prediction=k=>c.stats[k].contrasts.pairs.find(x=>interventionMatch(p,x))?.predicted;
      const j=c.probes.findIndex(q=>interventionMatch(q.pair,p));
      const choose=pick(title(c),()=>{
        select(i);
        column=p.target;
        $("target").value=column;
        sample=c.events.findIndex(e=>e.id===p.on);
        $("parent").checked=true;
        $("previous").checked=!!old;
        plotAll();
        if(j>=0)interventions(j);
        $("paired").open=true;
        $(j>=0?"paired":"case").scrollIntoView();
      });
      const result=tag("strong",p.adequate?"Pass":p.informative?"Miss":"Unresolved",p.adequate?"good":p.informative?"bad":"");
      rows.push([choose,p.driver+" → "+p.target,format(p.peak_time),
        format(p.observed),format(prediction("parent")),format(p.predicted),
        ...(old?[format(prediction("previous"))]:[]),p.changed_auxiliaries.join(", ")||"None",result]);
    }
  });
  $("rare").hidden=!rows.length;
  if(rows.length)table("rareRows",["Variant","Input → target","Time","Observed","Initial","Final",...(old?["Earlier"]:[]),"Also changed","Final check"],rows);
}
function overview(){
  const markers = cases.reduce((acc,c)=>acc+c.details.curves,0);
  const src = new Set(cases.map(c=>c.details.source_sha256)).size;
  const formal = new Set(cases.map(c=>c.details.semantics)).size;
  const diff = s.matched.parent;
  const better = diff.practical.lower||0;
  const worse = diff.practical.higher||0;
  text("subtitle",noun(src,"public document")+" · "+noun(formal,"distinct formal task")+" · "+noun(end.models,"training run")+". Each used the same construction and revision policy. Validation and test data were kept closed.");
  metric("Training events",end.events,markers+" target trajectories");
  metric("Mean training NMSE",format(end.mean),format(end.median)+" median across variants");
  metric("Features captured",pct(...end.complete),ratio(end.complete)+" measurable");
  metric("Paired responses",pct(...end.contrasts),ratio(end.contrasts)+" met both tests");
  const gains=a.changes.parent.features;
  text("summary","Training error fell materially in "+noun(better,"variant")+", stayed within the comparison margin in "+(diff.practical.tie||0)+" and rose materially in "+worse+". Revision captured "+noun(gains.gained||0,"additional feature")+" and lost "+noun(gains.lost||0,"previously captured feature")+".");
  table("mainTable",["Model","Mean NMSE","Panel mean","Median","Worst variant","Worst event","Features","Responses"],
    arms.map(k=>[tag("strong",names[k],k==="final"?"good":""),format(s.all[k].mean),format(s.grouped.means[k]),format(s.all[k].median),format(s.all[k].worst),format(s.all[k].worst_event),ratio(s.all[k].complete),ratio(s.all[k].contrasts)]));
  const c=$("compare");
  c.append(tag("p","Across "+noun(end.models,"variant")+" there are "+noun(s.grouped.n,"numerical panel")+". The panel mean gives each distinct set of trajectories equal weight."));
  if(old){
    const r=s.matched.previous.practical;
    c.append(tag("p","Compared with the earlier rehearsal, "+noun(r.lower||0,"variant")+" improved materially, "+(r.tie||0)+" tied and "+(r.higher||0)+" worsened. The earlier results were read only after the new choices were fixed."));
  }
  table("rates",["Feature","Initial","Final","Capture rate"],Object.entries(features).filter(([k])=>end.features[k]).map(([k,label])=>{
    const z=end.features[k],bar=tag("div","","track"),fill=tag("span");
    fill.style.width=pct(...z); bar.append(fill);bar.title=fill.style.width;
    return [label,ratio(base.features[k]),ratio(z),bar];
  }));
  const rs = [
    ["All paired outputs",b=>b.contrasts],
    ["Informative outputs",b=>[b.contrasts[0],b.informative]],
    ["Rare input · designated output",b=>b.rare],
    ["Rare input · all outputs pass",b=>[b.rare_outputs.complete,b.rare_outputs.groups]],
    ["Rare input · each output",b=>[b.rare_outputs.adequate,b.rare_outputs.outputs]],
  ];
  table("responses",["Comparison","Initial","Final"],rs.map(([desc,f])=>[desc,ratio(f(base)),ratio(f(end))]));
  text("context",end.auxiliaries_changed+" of "+end.contrasts[1]+" comparisons also changed auxiliary histories. A close match can come from those histories. Inspect the fixed-auxiliary simulations for each model below.");
  function note(title,body){
    const p=tag("p");
    p.append(tag("strong", title+" "),body); $("readout").append(p);
  }
  const outcomes=values=>Object.entries(values).map(([name,n])=>n+" "+by(name)).join(", ");
  note("Task input.","A reviewed reading of each public document supplied the scientific roles and requirements. The search used the same rules and budget throughout. No optional extra repair was run.");
  if(numbered)note("Channel names.","The solver saw numbered symbols in declaration order. The original labels are restored here. Reversing alphabetical order left the numerical inputs unchanged.");
  if(invariance)note("Independent repeat.", "After relabeling and refitting from scratch in anonymous folders, "+invariance.construction+" of "+invariance.variants+" initial model sets, "+invariance.decision+" final decisions and "+invariance.matching+" of "+invariance.events+" complete forecasts matched exactly.");
  const targeted=cases.filter(c=>c.repairs.length);
  if(targeted.length){
    const passed=targeted.filter(c=>c.repairs.some(t=>t.response_passed));
    const selected=targeted.filter(c=>c.repairs.some(t=>t.selected));
    const missed=targeted.filter(c=>!passed.includes(c)&&c.repairs.every(t=>t.predicted!==null&&Math.abs(t.predicted-c.review.focus.observed)>0.2*Math.abs(c.review.focus.observed)));
    const full=missed.filter(c=>c.repairs.some(t=>t.rmse!==null&&t.rmse<=0.5*c.review.focus.rms));
    const gap=missed.length?" In "+noun(missed.length,"variant")+", no attempt matched the largest observed change. Of these, "+full.length+" had a fit that met the RMSE tolerance over the response interval.":"";
    note("Targeted intervention repairs.", "Among "+noun(targeted.length,"variant")+" with attempted repairs, "+passed.length+" had a checkpoint that matched the response on the main grid. The algorithm accepted a repair in "+noun(selected.length,"variant")+"."+gap+" Inspect individual attempts in each model’s revision history.");
  }
  note("Structural evidence.", "Path checks recorded "+outcomes(s.paths)+". Scientific assessments remain separate ("+outcomes(s.conclusions)+"). No measurement-error model was assumed.");
  const blocked=cases.filter(c=>c.graph.necessary_conditions==="fails_conditional_exact_interpolation");
  if(blocked.length){
    const bounds=blocked.flatMap(c=>c.graph.obstructions.map(p=>p.minimum_worst_error/c.scales[p.target]));
    note("Exact matching.",noun(blocked.length,"variant")+" had at least one pair of readings that the graph cannot match exactly under the stated initial and input histories. The largest lower bound on the resulting error was "+format(Math.max(...bounds),3)+" training standard deviations. This check treats even tiny recorded differences as exact.");
  }
  if(old){
    const z=Object.values(changes);
    note("Earlier rehearsal.", "The required or excluded paths changed in "+z.filter(r=>r.changed).length+" variants. "+z.filter(r=>r.earlier_under_current==="represented").length+" of the earlier fitted graphs meet the current path checks. Rebuilding from scratch reproduced "+z.filter(r=>r.identical_curves).length+" entire variants exactly."+(numbered?" Both the task representation and numerical order changed.":""));
  }
  if(command){
    const driverCount=k=>Object.values(command.uses[k]||{}).reduce((x,y)=>x+y,0);
    const tested=driverCount("required");
    const excluded=driverCount("excluded");
    let message="When a single input changed against a fixed background, "+(command.uses.required?.exceeds_grid_gap||0)+" of "+tested+" required inputs produced a response larger than the observed numerical discrepancy in at least one context.";
    if(excluded)message+=" For "+(command.uses.excluded?.identical||0)+" of "+excluded+" excluded inputs, all trajectories were unchanged in both contexts.";
    const failed=Object.values(command.items).flatMap(rows=>rows.flatMap(p=>p.contexts)).filter(q=>q.status==="numerical_fallback").length;
    note("Command sensitivity.",message+" A detectable response can still be small or inaccurate."+(failed?" We excluded "+noun(failed,"numerical fallback")+" on synthetic schedules.":""));
  }
  note("Complexity.", "The final choices add "+noun(s.complexity[2],"term")+" and "+noun(s.complexity[0],"dynamic state")+" in total. The largest change to a single model is "+noun(a.max_added_terms,"added term")+". Revision used "+noun(s.budget.attempts||0,"fit attempt")+" across "+noun(s.adapted,"compatible model")+".");
  if(neutral) note("Renaming control.",neutral.same_curves+" of "+neutral.curves+" trajectories matched exactly after refitting with neutral symbols and folder names. "+neutral.exact+" of "+neutral.variants+" entire variants were identical. This control keeps channel order and mathematical roles fixed.");
  note("Input use.", "For "+a.matched+" input–output combinations, the report shows the strongest matched intervention. In "+a.crossed+" comparisons the model was probed in two different auxiliary contexts. "+a.missing_probes+" conditional predictions were unavailable.");
  text("stamp","Training only · Formal task record "+s.review.slice(0,14)+" · Verified model archive "+s.archive.slice(0,14)+" · Scores "+s.artifact_sha256.slice(0,14));
}
let active, column, sample, probe, residual=false;
function roster(){
  const query=$("filter").value.trim().toLowerCase();
  const rows=cases.map((c,i)=>[c,i]).filter(([c])=>[title(c),c.name,c.panel].some(str=>str.toLowerCase().includes(query)));
  const key=$("sort").value;
  rows.sort(([x],[y])=>key==="name"?title(x).localeCompare(title(y)):key==="panel"?x.panel.localeCompare(y.panel):
    key==="terms"?y.numbers.added_terms-x.numbers.added_terms:key==="gain"?y.differences.parent.difference-x.differences.parent.difference:
    y.numbers.final-x.numbers.final);
  text("visible",rows.length+" of "+cases.length);
  const body=table("board",["Variant","Panel","Initial","Final",...(old?["Earlier"]:[]),"Features","Responses","States","Terms added","Paths"],
    rows.map(([c,i])=>{
      const n=c.numbers;
      const v=pick(title(c),()=>{select(i);$("case").scrollIntoView();});
      const col=n.vs_parent==="lower"?"good":n.vs_parent==="higher"?"bad":"";
      return [v,n.panel.slice(0,6),format(n.parent),tag("strong",format(n.final),col),...(old?[format(n.previous)]:[]),ratio([n.features,n.applicable]),ratio([n.adequate,n.pairs]),n.dynamic_states, n.added_terms,by(n.path_check)];
    }));
  for(let j=0;j<rows.length;j++) if(rows[j][0]===active)body.rows[j].classList.add("current");
}
function mkSVG(node,attrs={}){
  const obj=document.createElementNS("http://www.w3.org/2000/svg",node);
  for (const [k,v] of Object.entries(attrs)) obj.setAttribute(k,v);
  return obj;
}
function plot(t,lines,label,mini=false,hover=false){
  const narrow=window.innerWidth<650;
  const W=mini?230:narrow?412:940, H=mini?91:narrow?280:298;
  const l=mini?4:76,r=W-(mini?4:22),u=mini?5:14,d=H-(mini?5:36);
  let mx=-Infinity,mn=Infinity;
  for (const line of Object.values(lines))for(const v of line){mx=Math.max(mx,v);mn=Math.min(mn,v);}
  const pad=(mx-mn||Math.max(1,Math.abs(mx))*.015)*.1;
  mn-=pad; mx+=pad;
  const x=q=>l+(r-l)*(q-t[0])/(t[t.length-1]-t[0]);
  const y=v=>d-(d-u)*(v-mn)/(mx-mn);
  const g=mkSVG("svg",{viewBox:"0 0 "+W+" "+H,role:"img","aria-label":label});
  const line=(x1,y1,x2,y2,c="#dce6e3")=>g.append(mkSVG("line",{x1,y1,x2,y2,stroke:c,"stroke-width":1}));
  function lab(x,y,value,anchor="middle"){
    const el=mkSVG("text",{x,y,"text-anchor":anchor,class:"lab"});
    el.textContent=value;g.append(el);
  }
  if(!mini){
    for(let i=0;i<=4;i++){
      const val=mn+(mx-mn)*i/4;
      line(l,y(val),r,y(val));
      lab(l-8,y(val)+4,format(val,mx-mn<.005*Math.abs(mx)?7:4),"end");
    }
    const nx=narrow?4:8;
    for(let j=0;j<=nx;j++){
      const q=t[0]+(t[t.length-1]-t[0])*j/nx;
      lab(x(q),d+18,format(q,4));
    }
    lab(r,d+33,"time","end");
  }
  if(mn<0&&mx>0)line(l,y(0),r,y(0),"#b4c5c1");
  const path=(vs,c,w,dash="")=> {
    const path=vs.map((v,i)=>(i?"L":"M")+x(t[i]).toFixed(3)+" "+y(v).toFixed(3)).join("");
    g.append(mkSVG("path",{d:path,stroke:c,"stroke-width":w,fill:"none","stroke-dasharray":dash,"stroke-linejoin":"round"}));
  };
  if(lines.previous)path(lines.previous,palette.previous,mini?1.4:2.4,"3 4");
  if(lines.parent)path(lines.parent,palette.parent,mini?1.6:2.2,mini?"4 3":"8 4");
  path(lines.final,palette.final,mini?1.9:2.8);
  if(lines.measured){
    path(lines.measured,palette.measured,mini ? 0.7 : 1, "2 3");
    const step=Math.max(1,Math.ceil(t.length/(mini?23:84)));
    for(let j=0;j<t.length;j+=step){
      g.append(mkSVG("circle",{cx:x(t[j]),cy:y(lines.measured[j]),r:mini?1.35:2,fill:palette.measured,stroke:"white","stroke-width":.4}));
    }
  }
  if(hover){
    const marker=mkSVG("line",{x1:l,x2:l,y1:u,y2:d,stroke:"#507873","stroke-dasharray":"3 2",opacity:"0"});
    g.append(marker);
    const tip="Move over the plot for sample values. The horizontal axis uses the supplied time grid.";
    function reset(){text("hover",tip);marker.setAttribute("opacity","0");}
    g.addEventListener("pointermove",e=>{
      const box=g.getBoundingClientRect(),left=(e.clientX-box.left)*W/box.width;
      let j=0;
      for(let i=1;i<t.length;i++)if(Math.abs(x(t[i])-left)<Math.abs(x(t[j])-left))j=i;
      const parts=Object.entries(lines).map(([k,v])=>(names[k]||"Observed")+" "+format(v[j],7));
      text("hover","t = "+format(t[j],7)+"   ·   "+parts.join("   ·   "));
      marker.setAttribute("x1",x(t[j]));marker.setAttribute("x2",x(t[j]));marker.setAttribute("opacity","1");
    });
    g.addEventListener("pointerleave",reset);reset();
  }
  return g;
}
function switchOn(k){
  return k==="final"||$(k).checked;
}
function curve(i){
  const observed=active.events[i].targets[column], lines={};
  if(!residual) lines.measured=observed;
  for (const k of arms) if(switchOn(k)){
    let values=active.curves[k][i][column];
    if(residual)values=values.map((v,j)=>v-observed[j]);
    lines[k]=values;
  }
  return lines;
}
function showSample(i,scroll=false){
  sample=i; $("event").value=String(i);
  const row=active.events[i], grid=$("thumbs").children;
  for(let j=0;j<grid.length;j++)grid[j].setAttribute("aria-pressed",String(j===sample));
  $("plot").replaceChildren(plot(row.time,curve(sample),row.id+" · "+column,false,true));
  const unit=active.formal.channels.find(v=>v.name===column).unit;
  const label=(residual?"Prediction − observation · ":"")+column+(unit?" ("+unit+")":"");
  const stamps=[tag("strong",label),tag("span","Target NMSE for this event","dim")];
  for(const k of arms)if(switchOn(k))stamps.push(tag("span",names[k]+" "+format(active.stats[k].events[row.id][column]),k==="final"?"good":""));
  $("curveScore").replaceChildren(...stamps);
  const j=Object.keys(active.scales).sort().indexOf(column);
  const record=k=>active.stats[k].shapes.find(test=>test.row===i&&test.output===j).tests;
  const first=record("parent"), final=record("final");
  if(!Object.keys(final).length)text("checks","This curve has no eligible excursion under the fixed feature rule.");
  else table("checks",["Check","Measured","Initial","Final","Tolerance","Result"],
    Object.entries(final).map(([name,f])=>[by(name),format(f.observed),format(first[name]?.predicted),format(f.predicted),f.tolerance?"± "+format(f.tolerance):"× 0.5 to 2",tag("strong",f.ok?"Pass":"Miss",f.ok?"good":"bad")]));
  equations();
  if(scroll)$("case").scrollIntoView();
}
function plotAll(){
  const mini=$("thumbs"); mini.replaceChildren();
  text("measured",residual?"Predicted − observed":"● Observed");
  $("residual").setAttribute("aria-pressed",String(residual));
  text("residual",residual?"Plot levels":"Plot residuals");
  for(const [i,ev] of active.events.entries()){
    const b=tag("button");
    b.type="button";
    const bar=tag("div","","bar");
    bar.append(tag("b",ev.id),tag("span",format(active.stats.final.events[ev.id][column],4)));
    b.append(bar,plot(ev.time,curve(i),ev.id,true));
    b.addEventListener("click",()=>showSample(i,true));
    mini.append(b);
  }
  showSample(sample);
}
function largest(y){
  return active.events.reduce((p,r,i,rows)=>active.stats.final.events[r.id][y]>active.stats.final.events[rows[p].id][y]?i:p,0);
}
function interventions(index){
  probe=index;
  const data=active.probes;
  const empty=!data.length;
  $("single").hidden=!command;
  if(command){
    const targets=Object.keys(active.scales).sort();
    const rows=[];
    for(const item of command.items[active.name]){
      if(!item.contexts.length)rows.push([item.name,item.use,"—",...targets.map(()=>"—"),"—","Unavailable"]);
      for(const ctx of item.contexts)rows.push([item.name,item.use,ctx.base+" ← "+ctx.donor,...targets.map(y=>format(ctx.effects[y]?.max_sd)),format(ctx.grid_gap_sum),by(ctx.status)]);
    }
    table("control",["Command","Policy","Context ← donor",...targets,"Grid gap","Comparison"],rows);
  }
  text("pairInfo",empty?"No two training events met the matching rule. The data do not isolate a command by this comparison.":
    "Each row uses the pair with the largest measured RMS difference for an input and target. A is the reference event and B the comparison. Differences are B minus A at the time of the largest absolute observed difference, starting at the first command change. The last two columns hold all auxiliary histories fixed at A or B. Choose a row to inspect its full paired response.");
  $("responseGrid").replaceChildren();$("pairPlot").replaceChildren();
  if(empty)return;
  const body=table("responseGrid",["Input → target","A","B","Time","Measured","Initial","Final","Aux at A","Aux at B"],data.map((z,i)=>{
    const p=z.pair;
    const ref=active.stats.parent.contrasts.pairs.find(v=>interventionMatch(p,v));
    return [pick(p.driver+" → "+p.target,()=>interventions(i)),p.off,p.on,format(p.peak_time),format(p.observed),format(ref?.predicted),
      tag("strong",format(p.predicted),p.adequate?"good":p.informative?"bad":""),format(z.with_off_aux?.at_extreme),format(z.with_on_aux?.at_extreme)];
  }));
  body.rows[index].classList.add("current");
  const p=data[index].pair;
  const indices=[p.off,p.on].map(id=>active.events.findIndex(e=>e.id===id));
  const series={};
  for(const k of ["measured",...arms.filter(switchOn)]){
    const [a,b]=indices.map(j=>k==="measured"?active.events[j].targets[p.target]:active.curves[k][j][p.target]);
    series[k]=b.map((v,j)=>v-a[j]);
  }
  const explanation = p.changed_auxiliaries.length?
    "Auxiliary histories also changed ("+p.changed_auxiliaries.join(", ")+").":"The auxiliary histories were the same.";
  const status=p.adequate?"Meets both thresholds.":p.informative?"Outside tolerance.":"Signal too small to judge.";
  const unit=active.formal.channels.find(c=>c.name===p.target).unit;
  const title=p.driver+" → "+p.target+" · Difference across events"+(unit?" ("+unit+")":"");
  const legend="Black dots show observations and teal shows the final model."+(series.parent?" Orange shows the initial model.":"")+(series.previous?" Purple shows the earlier rehearsal.":"");
  $("pairPlot").append(tag("h3",title),tag("p",status+" Response RMSE "+format(p.rmse)+" on a measured RMS of "+format(p.rms)+". "+explanation,"note"),
    plot(active.events[indices[0]].time,series,title),tag("p",legend+" The plot uses each event’s supplied auxiliary histories.","note"));
}
function equations(){
  const q=active.equations, top=$("eqSummary");
  const initial=q.initial?.[sample], old=active.initial_model;
  const short=q.short?.dynamics?q.short:q;
  top.replaceChildren();
  if(q.dynamics){
    top.append(tag("p","Each q denotes an internal coordinate and each u a supplied signal in the solver’s coordinates. The internal clock s can differ from the public time t. Repeated arithmetic is written once as a shared expression.","note"));
    const labels=(array,prefix)=>array.map((v,i)=>prefix+(i+1)+" ↔ "+v).join("    ");
    top.append(tag("pre",[labels(q.states,"q"),labels(q.signals,"u")].join("\n")));
    const lines=[...(short.shared||[]),...(q.edits||[]),...short.dynamics,...short.outputs];
    const round=v=>String(v).replace(/(?:\d+\.\d+|\d+e[+-]\d+)(?:e[+-]\d+)?/gi,x=>format(+x,6));
    top.append(tag("pre",lines.map(round).join("\n\n")));
    if(initial){
      const state="q(0) = ["+initial.state.map(v=>format(v,6)).join(", ")+"]";
      const rate="ds/dt = "+(Array.isArray(initial.ds_dt)?"variable, see full precision":format(initial.ds_dt,6));
      top.append(tag("h3",active.events[sample].id+" · Start"),tag("pre",state+"\n"+rate));
    }
    if(q.input_binding)top.append(tag("pre",JSON.stringify(q.input_binding,null,2)));
    top.append(tag("p","Values are rounded to six significant digits for display. Use the exported model for the exact signal transformations and numerical replay.","note"));
  }else top.append(tag("pre",JSON.stringify(q.source,null,2)));
  text("full",JSON.stringify({...q,initial:initial||q.initial,short:undefined},null,2));
  text("initialModel",JSON.stringify({...old,initial:old.initial?.[sample]||old.initial},null,2));
}
function trialHistory(){
  const p=active.review.focus, trials=active.repairs;
  $("trials").hidden=!trials.length;
  $("trialList").open=false;
  $("trialTable").replaceChildren();
  if(!trials.length)return;
  const radius=0.2*Math.abs(p.observed);
  text("trialInput",p.driver+" → "+p.target+" · "+p.on+" minus "+p.off+" at time "+format(p.peak_time)+". Observed change "+format(p.observed)+", allowed range "+format(p.observed-radius)+" to "+format(p.observed+radius)+". Response RMSE must be at most "+format(0.5*p.rms)+".");
  const total=new Set(trials.map(t=>t.attempt)).size;
  const correct=trials.filter(t=>t.response_passed).length;
  const kept=trials.find(t=>t.selected);
  text("trialResult",noun(total,"fit")+" yielded "+noun(trials.length,"checkpoint")+". "+correct+" met both response tolerances on the main grid. "+(kept?"The algorithm selected "+kept.checkpoint+".":"The algorithm retained the model from simplification."));
  const kind={refit:"Refit",direct:"Direct",lag:"Filtered",both:"Direct + filtered",difference:"Direct − filtered"};
  const outcome=t=>{
    if(t.selected)return "Selected";
    if(!t.violations)return "Qualified";
    const errors=t.violations.split(" | ");
    const reasons=[];
    if(errors.includes("missed_response"))reasons.push("Response missed");
    else if(errors.includes("coarse_response"))reasons.push("Second grid failed");
    if(errors.some(r=>r.startsWith("feature/")))reasons.push("Lost feature");
    if(errors.some(r=>r!=="missed_response"&&r!=="coarse_response"&&!r.startsWith("feature/")))reasons.push("Other checks failed");
    return reasons.join(", ");
  };
  const body=table("trialTable",["Checkpoint","Edit","Change","RMSE","Mean NMSE","Outcome"],trials.map(t=>[t.checkpoint,kind[t.edit]||by(t.edit),format(t.predicted),format(t.rmse),format(t.nmse,6),outcome(t)]));
  trials.forEach((t,i)=>{
    if(t.selected)body.rows[i].classList.add("current");
    if(t.violations)body.rows[i].cells[5].title=t.violations;
  });
}
function history(){
  const {review:r,numbers:n,graph:g}=active;
  const stages=["parent","refit","expanded","simple","final"];
  if(r.stages.parent)table("stages",["Selection step","Choice","Mean NMSE"],stages.filter(k=>r.stages[k]).map(k=>[names[k],r.stages[k].id,format(r.stages[k].nmse,7)]));
  else text("stages","This equation stayed with its initial constructor.");
  const decisions={no_failed_informative_response:"No informative response required repair.",no_qualifying_repair:"No intervention repair met all requirements.",graph_repaired:"Changing the graph repaired the response.",refit_repaired:"Refitting the coefficients repaired the response."};
  text("editInfo", "Construction used "+by(active.method)+". "+(decisions[r.outcome]||by(r.outcome)+".")+" Relative to the initial model, the final model adds "+noun(n.added_states,"dynamic state")+", "+noun(n.added_connections,"connection")+" and "+noun(n.added_terms,"term")+". Attempts below count revision work only.");
  $("work").replaceChildren();
  trialHistory();
  if(r.effort&&Object.keys(r.effort).length)table("work",["Revision","Fit attempts","Solver calls"],["refit","expand","focused","route"].filter(k=>r.effort[k]).map(k=>[k,r.effort[k].attempts,r.effort[k].calls]));
  text("reading",active.details.review);
  table("channels",["Symbol","Role","Unit","Domain","Input use"],active.formal.channels.map(c=>[c.name,by(c.role),c.unit||"—",c.domain==="unspecified"?"—":c.domain,c.use||"—"]));
  text("assumptions","Initialization uses "+by(active.formal.initialization)+". "+active.details.assumptions.join(" "));
  text("predicates",JSON.stringify(active.formal.mechanisms,null,2));
  text("task",JSON.stringify(active.formal,null,2));
  text("references",Object.entries(active.details.citations).map(([k,refs])=>by(k)+" lines "+refs.join(", ")).join(" · "));
  text("sourceText",active.prompt.split("\n").map((v,j)=>String(j+1).padStart(3)+"  "+v).join("\n"));
  text("graphInfo",active.limitations.join(" "));
  text("graph",JSON.stringify({current:g,comparison:changes[active.name]},null,2));
}
function select(i){
  active=cases[i];$("variant").value=String(i);
  const n=active.numbers, targets=Object.keys(active.scales).sort();
  column=targets.reduce((best,y)=>active.stats.final.per_target[y]>active.stats.final.per_target[best]?y:best,targets[0]);
  sample=largest(column);
  options("target",targets.map(y=>[y,y]),column);
  options("event",active.events.map((r,j)=>[j,r.id]),sample);
  text("reportName",title(active));
  text("identifier","Panel "+n.panel.slice(0,6)+" · "+noun(n.events,"event")+" · "+noun(n.dynamic_states??"unreported","differential state")+" · "+noun(n.added_terms,"added term"));
  const f=$("finding");
  const shapes=n.applicable?"The final fit captured "+ratio([n.features,n.applicable])+" measurable features.":"No feature check applied.";
  const response=n.pairs?"It matched "+ratio([n.adequate,n.pairs])+" paired responses.":"No training events met the pairing rule.";
  const paths=n.path_check==="represented"?"The graph passed the path checks.":"The path assessment is “"+by(n.path_check)+"”.";
  f.replaceChildren(tag("p","Mean NMSE "+format(n.parent,6)+" → "+format(n.final,6)+". "+shapes+" "+response+" "+paths));
  f.append(tag("p","NMSE by target · "+targets.map(y=>y+" "+format(active.stats.final.per_target[y])).join("    ·    ")));
  if(active.graph.necessary_conditions==="fails_conditional_exact_interpolation"){
    const bound=q=>q.minimum_worst_error/active.scales[q.target];
    const w=active.graph.obstructions.reduce((p,q)=>bound(p)>bound(q)?p:q);
    f.append(tag("p","Exact matching is impossible for "+w.target+" in "+w.pair.join(" and ")+" at time "+format(w.time)+" under the recorded histories. On at least one run the absolute error must reach "+format(w.minimum_worst_error)+" ("+format(bound(w),3)+" training standard deviations).","note"));
  }
  if(neutral){
    const z=neutral.details[active.name];
    f.append(tag("p",z.exact?"All trajectories matched exactly after channel renaming.":"After renaming, "+z.same_curves+" of "+z.curves+" curves matched exactly. The maximum difference was "+format(z.maximum_sd)+" training standard deviations.","note"));
  }
  plotAll();
  const focused=active.probes.findIndex(q=>q.pair.mandatory);
  interventions(focused<0?0:focused);
  history();roster();
  document.body.dataset.ready="true";
}
overview();
rareInputs();
options("variant",cases.map((c,i)=>[i,title(c)]));
$("earlier").hidden=!old;
$("variant").onchange=()=>select(+$("variant").value);
$("event").onchange=()=>showSample(+$("event").value);
$("target").onchange=()=>{
  column=$("target").value;sample=largest(column);plotAll();
  const index=active.probes.findIndex(v=>v.pair.target===column);
  if(index>=0)interventions(index);
};
$("worst").onclick=()=>showSample(largest(column));
$("residual").onclick=()=>{residual=!residual;plotAll();};
$("filter").oninput=roster;
$("sort").onchange=roster;
for(const k of ["parent","previous"])$(k).onchange=()=>{plotAll();interventions(probe);};
select(cases.reduce((j,c,i,items)=>c.numbers.final>items[j].numbers.final?i:j,0));
})();
