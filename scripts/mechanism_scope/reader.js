"use strict";
// Keep scientific text and model output as text nodes, including expandable evidence.
const $=id=>document.getElementById(id);
const data=JSON.parse($("data").textContent);
const systems=data.systems;
const modes=["paired","direct"];
const title={paired:"Two questions",direct:"Direct reading"};
const names={A1:"Glycolysis",A2:"Iodide reaction",A3:"Josephson junction",A4:"Respiration",A5:"Trimolecular reaction",A6:"Pumped laser",A7:"Binocular rivalry",A8:"Incubation",chemotaxis:"Chemotaxis"};
const label=s=>(s.system.startsWith("A")?s.system+" · ":"")+(names[s.system]||s.system);
const armTitle={previous_control:"Earlier refit",previous_revision:"Earlier revision",strict:"Earlier strict review",control:"Refit",required_only:"Required only",combined:"Full search"};
const pretty=v=>String(v).replaceAll("_"," ");
const format=(x,d=5)=>{
  if(x===null||x===undefined) return "—";
  if(x===0) return "0";
  if(Math.abs(x)<.0001 || Math.abs(x)>=1e4) return x.toExponential(2);
  return String(Number(x.toPrecision(d)));
};
const frac=(a,b)=>a+" / "+b;
const focus=()=>$("focus").value, other=()=>$("other").value;
const mode=()=>$("reader").value, prefix=m=>m==="direct"?"direct_":"";
const policy=(k,m=mode())=>prefix(m)+k+"/primary";
const which=()=>systems[Number($("system").value)];
const entry=(s,p)=>s.table[p];
const trial=(s,p)=>s.trials[entry(s,p).key];
const element=(tag,t,cls)=>{
  const v=document.createElement(tag);
  if(t!==null&&t!==undefined)v.textContent=t;
  if(cls)v.className=cls;
  return v;
};
const fill=(id,v)=>$(id).replaceChildren(v);
const text=(id,v)=>$(id).textContent=v;
function select(id,pairs,value){
  const box=$(id);
  box.replaceChildren();
  for(const [k,t] of pairs)box.add(new Option(t,String(k)));
  if([...box.options].some(v=>v.value===String(value)))box.value=String(value);
}
function table(headings,rows,numeric=false){
  const t=element("table",null,numeric?"num":"");
  const h=t.createTHead().insertRow();
  headings.forEach(str=>h.append(element("th",str)));
  const b=t.createTBody();
  for(const values of rows){
    const tr=b.insertRow();
    for(const value of values){
      const td=tr.insertCell();
      if(value instanceof Node)td.append(value);
      else td.textContent=value??"—";
    }
  }
  return t;
}
function details(h,child){
  const d=element("details"),v=element("div");
  d.append(element("summary",h));v.append(child);d.append(v);
  return d;
}
function badge(v){
  let type="neutral";
  if(["supported","represented","required","consistent","present"].includes(v))type="ok";
  if(["contradicted","forbidden","conflict","conflicting","bypass","opposed"].includes(v))type="bad";
  if(["unclear","ambiguous","unresolved","review","inconsistent","undecided"].includes(v))type="unc";
  if(["optional","unstated","permitted"].includes(v))type="info";
  return element("span",pretty(v),"flag "+type);
}
function support(r){return badge(r.supported?"supported":r.covered===false||r.grade==="supported"?"review":r.grade);}
function link(i){
  const button=element("button",label(systems[i]),"link");
  button.addEventListener("click",()=>jump(i,true));
  return button;
}
function name(p){
  const [tag,variant]=p.split("/");
  const arm=tag.replace(/^direct_/,"");
  const suffix={primary:"",reference:" · numerical",scientific:" · supported alternative"}[variant]||"";
  return (armTitle[arm]||pretty(arm))+suffix;
}
function card(head,n,summary){
  const d=element("div",null,"box");
  d.append(element("strong",head),element("b",n),element("span",summary));
  return d;
}
function overview(){
  const p=data.policies, a=p.previous_revision,b=p.combined,c=p.direct_combined;
  const m=mode(), r=data.readers[m], col=prefix(m);
  $("cards").replaceChildren(
    card("Mean validation NMSE",format(p[col+"combined"].validation,6),frac(p[col+"combined"].events-p[col+"combined"].fallbacks,p[col+"combined"].events)+" validation events forecast without fallback"),
    card("Passed automatic checks",[a.support,b.support,c.support].join("  →  "),"Systems out of "+a.systems+" · Earlier, two questions, direct reading"),
    card("Fixed fitting budget",r.arms.combined.work.attempts+" per arm","Additional attempts across all systems, after a shared candidate pool")
  );
  const v=r.ablation;
  text("takeaway",title[m]+" changed "+v.reselected+" of "+a.systems+" full-search model choices relative to the earlier revision. With the earlier equations held fixed, "+v.hold+" would pass the new reading. After reselection, "+v.final+" pass. Forecasts remain available when the scientific judgment is incomplete.");
  const rows=systems.map((s,i)=>[link(i),...["control","required_only","combined"].map(t=>format(entry(s,policy(t)).validation)),support(entry(s,"previous_revision/primary")),...modes.map(t=>support({...entry(s,policy("combined",t)),covered:s.analysis[t].scope.coverage.cited_all_bullets}))]);
  rows.push(["All systems",...["control","required_only","combined"].map(t=>format(p[col+t].validation,6)),...[a,b,c].map(t=>frac(t.support,t.systems))]);
  const grid=table(["System","Refit","Required only","Full search","Earlier","Two questions","Direct"],rows,true);
  grid.tBodies[0].rows[systems.length].className="total";
  grid.tBodies[0].rows[Number($("system").value)].className="selected";
  fill("performance",grid);
  const div=$("ablation");
  div.replaceChildren(element("p","An edit can have several motivations. We replace it with its paired refit only when none of them is classified as required. Review means a disputed or incomplete reading. Grouping by the reasons for replacing edits keeps those cases separate from optional ones."));
  const ats=systems.map((s,i)=>{
    const h=s.analysis[m].delta;
    const origins=Object.entries(h.triggers).map(([key,n])=>pretty(key)+" × "+n).join(" · ");
    return [link(i),origins||"No added revision",pretty(h.tag),format(h.gain)];
  });
  div.append(table(["System","Revision motivations","Withheld","NMSE gain"],ats));
  div.append(element("p","Gain is required-only error minus full-search error. Positive favors keeping the extra hypotheses. These are conditional comparisons within the original candidate pools.","dim mt"));
  const order=["previous_control","previous_revision","strict","control","required_only","combined","direct_control","direct_required_only","direct_combined"];
  fill("allArms",table(["Reading","Arm","Support","Training","Validation","Events","Fallbacks"],order.map(k=>{
    const l=k.startsWith("direct_")?title.direct:k.startsWith("previous_")||k==="strict"?"Earlier":title.paired,x=p[k];
    return [l,name(k+"/primary"),frac(x.support,x.systems),format(x.loss),format(x.validation),x.events,x.fallbacks];
  })));
  const arms=["control","required_only","combined"].map(k=>name(k+"/primary")+" "+r.arms[k].work.calls.toLocaleString("en-US"));
  text("budget","Recorded objective calls for "+title[m].toLowerCase()+". "+arms.join(" · ")+". Each system uses "+systems[0].training.length+" complete training trajectories. The three policies share fitted realizations. A refit reused in a comparison counts toward that policy’s budget.");
}
const propertyTitles={hidden_relay:"Upstream hidden state",exclusive_relay:"Exclusive hidden path",negative_relay:"Negative mediated path",positive_relay:"Positive mediated path",positive_path:"Positive contribution",negative_path:"Negative contribution",negative_loop:"Negative feedback loop",positive_loop:"Positive feedback loop",return_loop:"Feedback via hidden state",inhibitory_return:"Inhibitory return",excitatory_return:"Excitatory return",increases_rate:"Direct increase in rate",decreases_rate:"Direct decrease in rate",shared_loss:"Joint consumption",limited_production:"Resource-limited production",adaptation:"Recovery under sustained change",opposition:"Opposing action",accumulation:"Internal accumulation",formal_paths:"Formal inputs and paths"};
const prop=k=>propertyTitles[k]||pretty(k);
const ends=c=>c.source==="*"?"All":c.source===c.target?c.source:c.source+" → "+c.target;
function model(s,p){
  const r=entry(s,p), doc=trial(s,p),f=doc.equation.render;
  const view=element("div");
  const h=element("h3",name(p)+"   ");
  h.append(support(r));view.append(h);
  view.append(element("p","Training "+format(r.loss)+"   ·   Validation "+format(r.validation)+"   ·   "+r.key,"dim"));
  view.append(element("pre",f.equations.join("\n")));
  const body=element("pre",[...f.axes,...f.starts].join("\n"));
  if(f.converted) body.append("\n\n"+(Array.isArray(f.converted)?f.converted.join("\n"):typeof f.converted==="string"?f.converted:JSON.stringify(f.converted,null,2)));
  view.append(details("Scaling and initial conditions",body));
  const review=doc.review;
  const paragraph=element("p","Independent reading   ","dim");
  paragraph.append(badge(review.verdict));view.append(paragraph);
  return view;
}
function caseView(){
  const s=which(),m=mode(),a=s.analysis[m];
  text("systemName",label(s));
  const lines=new Map();
  for(const c of [...a.scope.clauses,...a.scope.audit_only]){
    if(c.origin!=="outside requirements")lines.set(c.citation,c.quote);
  }
  $("statements").replaceChildren();
  for(const [k,q] of [...lines].sort((x,y)=>x[0].localeCompare(y[0],undefined,{numeric:true}))){
    const quote=element("blockquote");
    quote.append(element("b",k),q.replace(/^\s*[-*•]\s*/u,""));$("statements").append(quote);
  }
  const fmt=Object.entries(s.aliases).map(([n,v])=>n+" = "+pretty(v));
  const graph=a.scope.formal.map(([x,y,t])=>x+" → "+y+" ("+pretty(t)+")");
  text("formal",fmt.join("   ·   ")+".   Formal paths include "+graph.join(", ")+".");
  const state=a.pool.combined;
  const meaning={interpretation_gap:"The text left an unresolved reading or an uncovered bullet. The automatic checker withheld endorsement.",supported_in_band:"A fully supported fit was available in the near-optimal training band.",supported_outside_band:"At least one supported fit lies outside the band. The forecast uses the numerical choice.",no_supported_fit:"No model in the full search passed every scientific check."};
  text("decision",title[m]+". "+(meaning[state.decision]||pretty(state.decision))+" "+state.supported+" of "+state.qualified+" fitted realizations passed all checks and "+state.in_band+" were in the band.");
  const groups=[policy("combined"),policy("required_only"),policy("control"),"previous_revision/primary","strict/primary","previous_control/primary"];
  for(const g of ["combined","required_only","control"]){
    for(const kind of ["reference","scientific"]){
      const n=prefix(m)+g+"/"+kind;
      if(s.table[n]&&s.table[n].key!==s.table[policy(g)].key)groups.push(n);
    }
  }
  const opts=groups.map(p=>[p,name(p)]);
  select("focus",opts,policy("combined"));
  select("other",opts,policy("control"));
  select("signal",s.targets.map(t=>[t,pretty(t)]),s.targets[0]);
  modelView();
}
function modelView(){
  const s=which(),m=mode(),a=s.analysis[m],row=trial(s,focus());
  $("equations").replaceChildren(model(s,focus()),model(s,other()));
  const current=row[m];
  const verdict=current.grade;
  const prior=focus().startsWith("previous_")||focus().startsWith("strict/");
  text("pool","The table checks the first equation with "+title[m].toLowerCase()+". "+(prior?"Its card shows the earlier judgment. ":"")+
       "The active reading "+(verdict.supported?"endorses this equation.":"withholds endorsement.")+
       (a.scope.issues.length?" Text issues include "+a.scope.issues.map(v=>v.map(pretty).join(" ")).join(", ")+".":""));
  const rows=current.evidence.map(c=>[c.citation||"Formal",prop(c.kind),ends(c),badge(c.role),badge(c.presence||c.status),["required","forbidden"].includes(c.role)?badge(c.status):"—",c.votes?c.votes.map(pretty).join(" · "):"—"]);
  fill("requirements",table(["Source","Property","Route","Role","Presence","Check","Three readings"],rows));
  const body=$("reason");
  body.replaceChildren(element("p",row.review.reason||"No separate review was requested for this equation."));
  if(row.review.units)for(const u of Object.values(row.review.units)){
    const detail=element("div");detail.append(element("p",u.reason));
    for(const fact of u.evidence) detail.append(element("p",fact.ref+" · "+fact.detail,"dim"));
    body.append(details("Independent unit "+u.citation+" · "+pretty(u.verdict),detail));
  }
  for(const c of current.evidence){
    body.append(details(prop(c.kind)+" · "+ends(c)+" · "+pretty(c.role),element("pre",JSON.stringify(c,null,2))));
  }
  plots();
}
function svgLine(event,target,left,right){
  const ns="http://www.w3.org/2000/svg";
  const draw=(kind,fields,txt)=>{
    const e=document.createElementNS(ns,kind);
    for(const [k,v] of Object.entries(fields))e.setAttribute(k,String(v));
    if(txt!==undefined)e.textContent=txt;
    return e;
  };
  const t=event.clock, obs=event.measurements[target], lo=event.models[left][target], ro=event.models[right][target];
  let bottom=Infinity,top=-Infinity;
  for(const v of [...obs,...lo,...ro]){bottom=Math.min(bottom,v);top=Math.max(top,v);}
  const pad=top===bottom?Math.max(.01,.005*Math.abs(top)):.065*(top-bottom);
  top+=pad;bottom-=pad;
  const x=i=>80+425*(t[i]-t[0])/(t.at(-1)-t[0]);
  const y=v=>17+167*(1-(v-bottom)/(top-bottom));
  const chart=draw("svg",{viewBox:"0 0 540 219",role:"img","aria-label":target+" · "+event.name});
  chart.append(draw("title",{},event.name+" / "+target));
  for(let j=0;j<=4;j++){
    const h=17+167*j/4;
    chart.append(draw("line",{x1:80,y1:h,x2:505,y2:h,stroke:"#dfe7eb","stroke-width":1}));
    chart.append(draw("text",{x:70,y:h+4,"text-anchor":"end"},format(top-(top-bottom)*j/4,4)));
    chart.append(draw("text",{x:80+425*j/4,y:205,"text-anchor":"middle"},format(t[0]+j*(t.at(-1)-t[0])/4,4)));
  }
  function path(series,color,extra){
    chart.append(draw("path",{d:series.map((v,i)=>(i?"L":"M")+x(i).toFixed(2)+" "+y(v).toFixed(2)).join(""),fill:"none",stroke:color,"stroke-width":2.4,"stroke-linejoin":"round",...extra}));
  }
  path(ro,"#ae4d0b",{"stroke-dasharray":"7 4"});
  path(lo,"#125da1",{});
  const inc=Math.max(1,Math.ceil(t.length/30));
  for(let i=0;i<t.length;i++)if(i%inc===0||i===t.length-1)chart.append(draw("circle",{cx:x(i),cy:y(obs[i]),r:2.3,fill:"#162f47",stroke:"white","stroke-width":.63}));
  return chart;
}
function plots(){
  const s=which(),left=entry(s,focus()).key,right=entry(s,other()).key,target=$("signal").value;
  text("blue","━ "+name(focus()));text("rust","┄ "+name(other()));
  const rows=s[$("split").value];
  const same=rows.every(r=>r.models[left][target].every((x,i)=>x===r.models[right][target][i]));
  text("same",same?"These curves coincide exactly for the selected output.":"The two curves use the same supplied inputs and initial observations.");
  const grid=$("plots");
  grid.replaceChildren();
  for(const r of rows){
    const dev=r.measurements[target], err=k=>format(dev.slice(1).reduce((sum,v,i)=>sum+((v-r.models[k][target][i+1])/s.scale[target])**2,0)/(dev.length-1));
    const box=element("div",null,"plot");
    box.append(element("b",pretty(r.name)),element("p","Output NMSE    "+err(left)+"    /    "+err(right),"dim"));
    box.append(svgLine(r,target,left,right));
    grid.append(box);
  }
}

function audit(){
  const reviewed=data.reviews;
  const records=systems.flatMap((s,i)=>Object.entries(s.initial_review).filter(([,r])=>r.initial).map(([id,r])=>({i,id,r})));
  const methods=["previous","paired","direct"];
  const methodLabel=t=>t==="previous"?"Earlier":title[t];
  const grid=methods.map(k=>{
    const kept=records.filter(({r})=>r[k].supported);
    const grouped=status=>{
      const z=records.filter(({r})=>r.reference.verdict===status);
      return frac(z.filter(({r})=>r[k].supported).length,z.length);
    };
    return [methodLabel(k),frac(kept.length,records.length),...reviewed.levels.map(grouped)];
  });
  fill("reviewTable",table(["Reader","Endorsed",...reviewed.levels.map(v=>"Of "+pretty(v))],grid,true));
  text("auditText","Each column counts automatic endorsements within that independent category. The original "+records.length+" equations include the earlier selections and one contrasting structure when available. Repeated equations count once. An unresolved review is not a contradiction.");
  fill("reviewRows",table(["System","Slot","Panel","Earlier","Two questions","Direct","Independent review"],
    records.map(({i,r})=>{
      const v=r.reference;
      return [link(i),r.slot,r.challenge?"Contrast":"Earlier pair",...methods.map(k=>support(r[k])),details(pretty(v.verdict),element("span",v.reason))];
    })));
  const rows=[];
  for(let i=0;i<systems.length;i++) {
    const s=systems[i],v=modes.map(m=>s.analysis[m].transitions);
    rows.push([link(i),v[0].n,v[0].both+v[0].lost,...v.flatMap(q=>[q.both+q.gained,q.gained,q.lost])]);
  }
  rows.push(["All fits",...rows[0].slice(1).map((_,j)=>rows.reduce((a,v)=>a+v[j+1],0))]);
  const c=$("transitions");
  c.replaceChildren(element("p","Each row covers all numerically eligible parameter realizations across both pools. Multiple starts can share a structure. Gains and losses use the earlier judgment for the same equation and coefficients."));
  c.append(table(["System","Total","Earlier","Two questions","Gained","Lost","Direct","Gained","Lost"],rows,true));
  const movement=[];
  systems.forEach((s,i)=>modes.forEach(m=>{
    const detail=s.analysis[m].explanation;
    if(!detail)return;
    for(const what of ["lost","gained"]){
      for(const r of detail[what]){
        const obs=r.blocked.map(([role,k,source,target,status])=>pretty(role)+" "+prop(k)+" ("+ends({source,target})+") · "+pretty(status)).join(" / ");
        movement.push([link(i),title[m],pretty(what),r.n,pretty(r.reason),obs||"—"]);
      }
    }
  }));
  c.append(element("p","For a loss, read the obstacle under the new reader. For a gain, read the earlier obstacle that no longer prevented endorsement. Each realization counts once per reader. Missing coverage takes priority over individual model checks.","dim mt"),
    table(["System","Reader","Support","Count","Obstacle","Affected checks"],movement));
  const wrap=$("directClaims");
  const z=data.clauses;
  const heading=["Reader","Earlier nominations","Property grid"];
  wrap.replaceChildren(element("p",z.note),table(heading,modes.map(m=>[title[m],...["claims","grid"].map(h=>frac(z[h][m].role,z[h][m].n))])));
  for(const h of ["claims","grid"]){
    const v=z[h];
    wrap.append(details(h==="claims"?"Earlier nominations":"All applicable properties on the grid",
      table(["System","Proposition","Two questions","Direct","Independent reading"],v.rows.map(r=>{
        const i=systems.findIndex(s=>s.key===r.key);
        return [link(i),prop(r.kind)+" · "+ends(r)+" · "+r.citation,badge(r.paired),badge(r.direct),details(pretty(r.reference),element("span",r.reason))];
      }))));
  }
}
function words(){
  const reader=m=>data.readers[m].language;
  const scores=m=>reader(m).blind.results;
  const truth=Object.keys(scores("paired").by_truth).sort();
  const rows=modes.map(m=>{
    const s=scores(m);
    return [title[m],frac(s.role,s.n),frac(s.exact,s.n),frac(s.paired_role,s.pairs),s.overreach,s.missed,s.reversed];
  });
  fill("language",table(["Reader","Three roles","Four labels","Both in pair","Extra restrictions","Missed restrictions","Reversed"],rows,true));
  text("wordsNote","Three roles group silence and explicit permission together as optional. Four labels keep them separate. Both in pair requires the right role for each statement. A reversal swaps required and forbidden. Extra and missed restrictions count only crossings between a binding and a nonbinding decision.");
  const pairBox=$("pairs");
  const part=reader("paired").blind.rows.slice().sort((a,b)=>String(a.pair).localeCompare(String(b.pair)));
  const lookup=new Map(reader("direct").blind.rows.map(r=>[r.id,r]));
  pairBox.replaceChildren(table(["Reference","Statements",...modes.map(t=>title[t]+" · three roles")],
    truth.map(k=>[pretty(k),scores("paired").by_truth[k].n,...modes.map(t=>scores(t).by_truth[k].role)])));
  const test=table(["Pair","Statement","Property","Reference","Two questions","Direct"],part.map(r=>{
    const q=lookup.get(r.id);
    const label=[prop(r.probe.kind),r.aliases[r.probe.source],r.aliases[r.probe.target]].join(" · ");
    return [r.pair,details(r.statement,element("span",r.why)),label,badge(r.reference),badge(r.read),badge(q.read)];
  }));
  test.className="prose";pairBox.append(test);
  const control=$("oldQuestions"), old=reader("paired").comparison;
  control.replaceChildren(element("p","The earlier readers asked only whether a particular property was required. They had no field for exclusive mediation. On the common questions, an explicit prohibition also means the property is not required. This binary comparison cannot establish that a reader understood a ban."));
  const pairedRows=[];
  for (const [key,src,caption] of [["original","paired","Earlier checklist"],["omission","paired","Earlier omission prompt"],["scoped","paired",title.paired],["scoped","direct",title.direct]]){
    const v=reader(src).comparison.results[key];
    const prior=reader(src).prior;
    const prev=key==="original"?"earlier":key;
    pairedRows.push([caption,frac(v.correct,old.n),v.overreach,v.omission,v.unclear,...["original","contrast"].map(k=>frac(prior[k].results[prev],prior[k].results.n))]);
  }
  control.append(table(["Reader","Common blind","Extra","Missed","Unclear","Old controls","Old contrasts"],pairedRows,true));
  control.append(element("p","Each earlier checklist prompt inspects several properties. Each new prompt is told which single property to judge. They share the same text on common items. Their costs differ.","dim"));
  const box=$("replay");
  const g=data.graph;
  box.replaceChildren(element("p","The graph checker verified "+g.implications+" implications on "+g.states.toLocaleString("en-US")+" signed graphs over seven possible edges. Each converse had a counterexample. This finite check tests graph semantics. It cannot certify the language reader."));
  box.append(table(["Converse counterexample","Graphs"],Object.entries(g.converse_failures).map(([n,v])=>[pretty(n),v]),true));
  box.append(element("p","For each reader we stripped system names and text after interpretation. The revision choices, candidate checks and model selections reproduced. This does not assess how Qwen handles a change in names.","mt"));
  box.append(table(["Source","Calls","Tokens","Unfinished or invalid public votes"],[...modes.map(m=>{
    const v=reader(m);
    return [title[m],v.usage.calls,v.usage.tokens,v.activity.public.votes.invalid||0];
  }),["Both prior prompts",reader("paired").previous_usage.calls,reader("paired").previous_usage.tokens,"—"]],true));
  box.append(element("p","One complete trajectory is one event. Three votes are repeated samples of the same model and can share mistakes. No posterior probability is inferred from a vote fraction.","dim mt"));
  box.append(element("pre",modes.map(k=>title[k]+"\nSelection "+data.readers[k].selection+"\nPredictions "+data.readers[k].predictions+"\nScores "+data.readers[k].validation).join("\n\n")));
}
function logic(){
  const d=data.witnesses;
  const pairs=d.decisions;
  const items=rows=>Object.keys(rows).map(k=>[k,prop(k)]).sort((a,b)=>a[1].localeCompare(b[1]));
  function draw(){
    const p=$("given").value,q=$("query").value;
    const record=pairs[p][q],nodes=$("examples");
    const label={optional:"Possible with or without the second property.",required:"The first implies the second in this family.",forbidden:"The two are incompatible in this family."};
    text("logicResult",label[record.role]+" We found "+record.with+" systems with the second property and "+record.without+" without it.");
    nodes.replaceChildren();
    for(const k of ["with","without"]){
      const block=element("div",null,"box"),v=record.witness[k];
      block.append(element("strong",(k==="with"?"With":"Without")+" · "+prop(q)),element("pre",v?v.equations.join("\n"):"No such equation in the finite family."));
      nodes.append(block);
    }
    const count=d.properties*(d.properties-1);
    text("logicCounts","We enumerated "+d.assignments.toLocaleString("en-US")+" signed coefficient assignments and retained "+d.retained+" driven systems. Of "+count+" ordered questions, "+d.status.optional+" had witnesses on both sides, "+d.status.required+" only with the proposed property and "+d.status.forbidden+" only without it.");
  }
  function populate(){
    select("query",items(pairs[$("given").value]),$("query").value||"exclusive_relay");draw();
  }
  select("given",items(pairs),"hidden_relay");
  $("given").addEventListener("change",populate);
  $("query").addEventListener("change",draw);
  populate();
}
function jump(i,scroll=false){
  $("system").value=String(i);
  overview();caseView();
  if(scroll)$("case").scrollIntoView({block:"start"});
}
function start(){
  const anchor=location.hash.slice(1);
  const i=systems.findIndex(s=>s.system===anchor);
  const first=systems.findIndex(s=>s.analysis.paired.delta.tag==="optional"&&s.analysis.paired.delta.gain>0);
  const initial=i>=0?i:first>=0?first:0;
  select("system",systems.map((s,j)=>[j,label(s)]),initial);
  select("caseReader",modes.map(m=>[m,title[m]]),mode());
  for(const k of ["reader","caseReader"])$(k).addEventListener("change",e=>{
    $("reader").value=$("caseReader").value=e.target.value;
    overview();caseView();
  });
  $("system").addEventListener("change",()=>jump(Number($("system").value)));
  for(const k of ["focus","other"])$(k).addEventListener("change",modelView);
  for(const k of ["signal","split"])$(k).addEventListener("change",plots);
  jump(initial,i>=0);
  audit();words();logic();
  document.documentElement.dataset.ready="true";
}
try{start();}catch(err){
  text("error","The report could not be loaded. "+err.message);
  throw err;
}
