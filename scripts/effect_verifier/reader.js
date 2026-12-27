"use strict";
const el = id => document.getElementById(id);
const DATA = JSON.parse(el("payload").textContent);
el("payload").textContent = "";
const {systems,primary,secondary,sweep,neutral}=DATA;
const fmt = n => n==null?"—": n===0?"0": Math.abs(n)<1e-4 || Math.abs(n)>=1e4 ? n.toExponential(3) : String(+n.toPrecision(5));
const num = n=>Number(n).toLocaleString("en-US");
const escapeText = x => String(x ?? "").replace(/[&<>"']/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const words = s => s==="undefined_intervention" ? "no applicable intervention" : escapeText(String(s).replaceAll("_"," "));
const tag = names => names.map(x=>"<code>"+escapeText(x)+"</code>").join(" → ");
const content = (id,body)=>{el(id).innerHTML=body;};
const explanation = (name,value) => "<details><summary>"+escapeText(name)+"</summary><pre>"+escapeText(JSON.stringify(value,null,2))+"</pre></details>";
const pill=(kind,text)=>{
  const category = ["consistent","represented","supported","supported_in_band"].includes(kind)?"good":
    ["conflict","bypass","conflicting"].includes(kind)?"bad":"maybe";
  return '<span class="pill '+category+'">'+words(text||kind)+'</span>';
};
const badge = r=>r.supported ? pill("supported","endorsed") : pill("unresolved","withheld");
function table(labels,rows,numeric=[]){
  const row=(r,cell) => r.map((x,i)=>'<'+cell+(numeric.includes(i)?' class="num"':'')+'>'+x+'</'+cell+'>').join("");
  return '<div class="tablebox"><table><thead><tr>'+row(labels,"th")+"</tr></thead><tbody>"+
    rows.map(r=>"<tr>"+row(r,"td")+"</tr>").join("")+"</tbody></table></div>";
}
const definitions={
  formal_paths:"Formal input and pathway checks",upstream:"Internal relay",exclusive_relay:"Every route goes through an internal stage",
  increases_rate:"Direct positive rate change",decreases_rate:"Direct negative rate change",
  positive_relay:"Positive relay",negative_relay:"Negative relay",accumulation:"Accumulation",
  shared_loss:"Shared loss",inhibitory_return:"Inhibitory return",excitatory_return:"Excitatory return",
  positive_path:"Positive path",negative_path:"Negative path",weakening:"History weakens the target",
  reinforcement:"History reinforces the target",adaptation:"Return toward the prior level",opposition:"Counteraction",
  higher_level:"Higher output",lower_level:"Lower output",limited_production:"Depletable source",path:"Connection",return_loop:"Feedback loop"
};
const title = s => escapeText(definitions[s]||s);
const methodLabel = {
  process:"Earlier process checks",two_step:"Earlier two-step reader",direct:"Earlier direct reader",
  routes:"Primary reading · structural proxies",effects:"Primary reading · integrated",
  analytic:"Primary reading · proof required for effects",reverse:"Definitions in reverse order"
};
function slug(i,slot="",pair="",event=0,label=""){
  return '<button type="button" class="jump" data-pick="'+i+'" data-slot="'+escapeText(slot)+'" data-pair="'+escapeText(pair)+'" data-event="'+Number(event)+'">'+escapeText(label||systems[i].name)+'</button>';
}
function examples(){
  // Display only. Select illustrative contrasts by their measured properties.
  const cards={};
  const card=(name,heading,body,actions)=>'<div class="tile"><div class="kicker">'+escapeText(name)+'</div><h3>'+heading+'</h3><p class="minor">'+body+'</p><div class="inline line">'+actions+'</div></div>';
  for(const [i,s] of systems.entries()){
    const w=s.models[s.original];
    for(const [slot,m] of Object.entries(s.models)){
      for(const p of m.pairs){
        const a=p.source,b=p.target, pair=a+"/"+b;
        const here=(label,event)=>slug(i,slot,pair,event,label);
        const reference=label=>slug(i,s.original,pair,0,label);
        if(!m.winner&&a===b&&!cards.history){
          const id=pair+"/weakening";
          const old=w.probe[id]?.effects, other=m.probe[id]?.effects;
          if(old?.status==="consistent"&&other?.basis==="opposite_on_grid"){
            cards.history=card(s.name,"History can act in opposite directions",
              'Holding '+escapeText(s.aliases[a])+' slightly higher makes the hidden states suppress its subsequent rate in the selected fit. The alternative gives a positive response. Its largest scaled value is only '+fmt(other.effect.sample.peak)+'. The two graphs use different vertical scales.',
              reference("Selected "+s.original)+here("Alternative "+slot));
          }
        }
        if(!cards.bypass&&!m.winner&&m.original.checks.some(x=>x.veto&&x.source===a&&x.target===b)&&
          w.original.checks.some(x=>x.kind==="exclusive_relay"&&x.source===a&&x.target===b&&x.status==="consistent")){
          cards.bypass=card(s.name,"A second route matters",
            'Both models have an internal stage. The alternative also allows a direct route. That route conflicts with the word “only”. The selected equation passes the route check. The full scientific reading is a separate decision.',
            reference("Selected "+s.original)+here("Bypass "+slot));
        }
        if(!cards.level&&m.winner&&m.endpoint==="rate"&&p.directions.via==="positive"&&p.directions.free==="mixed"){
          const x=decode(m.plot.answers[pair],"free");
          const start=m.plot.start;
          const j=s.events.findIndex((e,u)=>{
            const r=x.subarray(start[u]+1,start[u+1]);
            return Math.max(...r)>1e-6&&Math.min(...r)<-1e-6;
          });
          if(j>=0)cards.level=card(s.name,"A positive rate contribution can coexist with a dip",
            'Increasing '+escapeText(s.aliases[a])+' contributes positively to the rate through internal states. Let all states evolve and the change in '+escapeText(s.aliases[b])+' crosses zero. Compare the bottom two plots.',
            here("View "+s.events[j].name,j));
        }
      }
    }
  }
  content("guide",Object.values(cards).join(""));
  el("examples").hidden=Object.keys(cards).length===0;
}
function why(s){
  if(s.primary.supported) return s.result.checks.slice(1).map(r=>title(r.kind)).join(" · ");
  if(s.decision==="supported_outside_band") return "Passing alternative outside the band";
  if(s.decision==="no_supported_fit") return "No fully passing fit";
  return Object.entries(s.complete).map(([a,n])=>n<3?escapeText(a)+" had "+n+"/5 complete readings":null).filter(Boolean).join(" · ")||"Disputed obligation";
}
function overview(){
  const q=primary.stats, p=q.selectors.effects,n=systems.length;
  const head=[
    [p.same+" / "+n,"Forecasts unchanged","Same model after reselection"],
    [p.endorsed+" / "+n,"Scientifically endorsed","All binding checks supported"],
    [(p.decisions.interpretation_gap||0)+" / "+n,"Incomplete readings","Scientific decision withheld"],
    [q.pool.n+" / "+q.all.n,"Fits eligible for reselection","Other fits are diagnostic controls"]
  ];
  content("headline",head.map(([v,h,txt])=>'<div><div class="big">'+v+"</div><strong>"+h+"</strong><p>"+txt+"</p></div>").join(""));
  content("board",table(["System","Forecast","Train NMSE","In band / pool","Earlier","Integrated","Basis for this decision"],
    systems.map((x,i)=>{
      const s=x.main;
      return [slug(i),"<code>"+escapeText(s.primary.key)+"</code>",fmt(s.primary.loss),s.count.band+" / "+s.count.qualified,badge(s.earlier),badge(s.primary),why(s)];
    }),[2,3]));
  const cf=systems.filter(x=>!!x.main.counter.choice);
  const same=cf.filter(x=>x.main.counter.choice.key===x.main.primary.key);
  content("summaryNote",'<p class="minor">NMSE is the normalized mean squared error over training schedules. Each system contributes once to the mean of '+fmt(p.mean_training)+'. The band is the near-minimum range defined below. The earlier column uses the previous process checks, including the earlier reading.</p>'+
    '<div class="note"><strong>What if we rejected conflicts first?</strong> We also excluded every fit with a detected conflict, minimized unresolved findings and then used the same numerical tie breaks. With a complete reading, this gave '+same.length+' identical choices out of '+cf.length+'. Incomplete readings still led to abstention on the scientific question. <a href="#method">See the rule and a counterexample.</a></div>');
  for(const a of document.querySelectorAll("[data-pick]")){
    a.addEventListener("click",()=>{
      el("case").value=a.dataset.pick;chooseCase();
      if(a.dataset.slot){el("fit").value=a.dataset.slot;chooseFit(false);}
      if(a.dataset.pair){
        el("event").value=a.dataset.event;el("pair").value=a.dataset.pair;choosePlot();
      }
      el("inspect").scrollIntoView();
    });
  }
}
const item=()=>systems[+el("case").value];
const model=()=>item().models[el("fit").value];
function choices(id,pairs,pref){
  const box=el(id);
  box.innerHTML=pairs.map(([v,t])=>'<option value="'+escapeText(v)+'">'+escapeText(t)+'</option>').join("");
  if(pref!=null && pairs.some(x=>String(x[0])===String(pref))) box.value=String(pref);
  else box.value=String(pairs[0][0]);
}
function chooseCase(){
  const s=item();
  choices("fit",Object.entries(s.models).sort((a,b)=>Number(b[1].winner)-Number(a[1].winner)||a[1].loss-b[1].loss).map(([k,m])=>[k,k+(m.winner?" · selected":" · alternative")]),s.original);
  choices("event",s.events.map((e,i)=>[i,e.name]),0);
  const info=Object.entries(s.statements).map(([src,msg])=>'<div class="clause"><b>'+escapeText(src)+'</b> &nbsp; '+escapeText(msg.replace(/^- /,""))+' <span class="pill">'+Number(s.main.complete[src]||0)+'/5 complete readings</span></div>').join("");
  const issues=s.main.issues.length ? '<p class="minor">'+s.main.issues.map(words).join(" · ")+'</p>':"";
  const bound=s.main.formal.map(r=>tag(r.slice(0,2))+" ("+words(r[2])+")");
  const votes=s.main.readings.map(v=>[
      escapeText(v.citation),tag([v.source,v.target]),title(v.kind),
      Object.entries(v.votes).map(([k,a])=>words(k)+" "+a.length).join(", "),
      words(v.role)
  ]);
  const cf=s.main.counter, min=s.main.minimum;
  const lookup=Object.entries(s.aliases).map(([a,b])=>"<code>"+escapeText(a)+"</code> = "+escapeText(b)).join(" &nbsp; · &nbsp; ");
  content("public",'<div class="tile"><h3>'+escapeText(s.name)+' · public mechanism text</h3>'+info+issues+
    '<div class="caption">'+lookup+"</div>"+
    '<details><summary>Public inputs, formal pathways and reader votes</summary>'+
    '<p>Required inputs &nbsp; '+(s.main.inputs.map(escapeText).join(", ")||"None listed")+'</p><p>Formal constraints &nbsp; '+(bound.join(", ")||"None listed")+"</p>"+
    (votes.length?table(["Clause","Pair","Reading","Votes out of five","Treatment"],votes):"<p>No valid proposition with complete coverage.</p>")+
    '<p class="minor">Only complete responses count. A stronger statement can support a weaker consequence. A two-vote dispute or an unaccounted exclusion can block endorsement even if another requirement passes.</p></details>'+
    '<details><summary>Numerical selection in this system</summary><p>Minimum training NMSE '+fmt(min)+'. The allowed upper limit is '+fmt(min+Math.max(1e-4,.05*min))+'. Of '+s.main.count.qualified+' eligible fits, '+s.main.count.supported+' received endorsement across the full pool. '+s.main.count.checklist_in_band+' of those fell within the near-minimum band.</p>'+
    '<p>The alternative conflict-first rule found '+cf.feasible+' fits with no detected conflicts. '+(cf.choice?'It chose '+escapeText(cf.choice.key)+' with '+cf.min_unresolved+' unresolved findings.':'The public reading was incomplete or no model remained.')+'</p></details></div>');
  chooseFit(false);
  const rs=document.querySelectorAll("#board tbody tr");
  rs.forEach((tr,i)=>tr.classList.toggle("on",i===+el("case").value));
}
function namePair(a,b){
  return item().aliases[a]+(a===b?" · own history":" → "+item().aliases[b]);
}
function support(x){
  if(x.kind==="formal_paths") return x.missing.length?"Missing "+escapeText(JSON.stringify(x.missing)):"Formal paths and inputs";
  const r=x.positive,p=r.structure||r, d=p.detail||{};
  const text=[words(x.basis)];
  if(x.veto)text.push("active bypass");
  if(d.active_paths?.bypass?.length) text.push(d.active_paths.bypass.map(tag).join(", "));
  if(d.counts?.matched_steps) text.push(d.counts.consistent+" / "+d.counts.matched_steps+" matched changes");
  if(r.effect){
    const v=r.effect;
    text.push(words(v.grid)+" · "+words(v.quantity));
    text.push("peak |response| "+fmt(v.sample.peak));
  }
  return text.join(" · ");
}
function tested(original){
  return table(["Binding statement","Role","Source and target","Finding","Evidence"],
    original.checks.map(a=>[(a.citation?escapeText(a.citation)+" · ":"")+title(a.kind),
      words(a.role),a.kind==="formal_paths"?"All":tag([a.source,a.target]),pill(a.status),support(a)]));
}
function chooseFit(retain){
  const s=item(), m=model(),e=m.display;
  let pref=retain ? el("pair").value : null;
  const pairs=m.pairs.map(p=>[p.source+"/"+p.target,namePair(p.source,p.target)]);
  const first=s.main.clauses.find(x=>pairs.some(z=>z[0]===x.source+"/"+x.target));
  if(!pref&&first)pref=first.source+"/"+first.target;
  else if(!pref)pref=pairs.find(v=>v[0].startsWith("u"))?.[0];
  choices("pair",pairs,pref);
  const reason=m.verdict==="supported"?"All binding checks passed with complete coverage.":
    m.verdict==="conflict"?"At least one binding check found a specific conflict.":
      !m.original.covered?"The scientific reading was incomplete. A pass on the checks below cannot fill the gap.":"At least one binding check lacked a sufficient witness.";
  const o=m.original.optional;
  const note=m.sensitive?.length ? '<div class="note"><strong>Coordinate-sensitive sign</strong> Changing the orientation of a signed hidden axis can change this finding without changing the forecast. See the <a href="#reflection">reflection control</a>. No grade was changed.</div>':"";
  content("outcome",'<div class="inline line"><h3>'+escapeText(el("fit").value)+' · '+(m.winner?'selected fit':'alternative')+'</h3>'+pill(m.verdict)+'<b>Training NMSE '+fmt(m.loss)+'</b></div>'+
    '<p class="caption">'+reason+'</p>'+tested(m.original)+note+
    '<p class="minor">Optional findings kept outside selection &nbsp; '+(o.length?o.map(a=>title(a.kind)+" "+pill(a.status)).join(" "):"none")+
    '. Earlier process verdict &nbsp; '+pill(m.earlier)+'. Same reading without interventions &nbsp; '+pill(m.routes)+'. Proof required for effects &nbsp; '+pill(m.proof)+'.</p>');
  const eq=[...e.equations,"",...e.starts].join("\n");
  const review=m.review;
  content("math",'<div class="cols"><div class="tile"><h3>Fitted equations</h3><div class="caption">'+e.axes.map(escapeText).join(" · ")+'</div><pre class="eq">'+escapeText(eq)+'</pre>'+
    (e.converted?'<details><summary>In original units</summary><pre>'+escapeText(e.converted)+'</pre></details>':"")+'</div>'+
    '<div class="tile"><div class="inline"><h3>Earlier blind AI review</h3>'+pill(review.verdict)+'</div><p class="summary">'+escapeText(review.reason)+'</p>'+
    '<div class="minor">'+(review.limitations||[]).map(escapeText).join(" ")+'</div>'+explanation("Reviewer evidence by clause",review.units)+'</div></div>'+
    explanation("Formal findings and numerical evidence",m.original)+
    (m.secondary?'<details><summary>Exploratory sentence reading for this fit</summary><p>'+ (m.secondary.covered?"Complete reading.":"Incomplete reading.")+' '+badge(m.secondary)+'</p>'+tested(m.secondary)+'</details>':""));
  choosePlot();
}


const decode = (o,k)=>{
  if(typeof o[k]!=="string")return o[k];
  const b=Uint8Array.from(atob(o[k]), c=>c.charCodeAt(0));
  const d=new DataView(b.buffer);
  const values=Float32Array.from({length:b.length/4},(_,i)=>d.getFloat32(4*i,true));
  o[k]=values;
  return values;
};
const palette=["#116d78","#bc502b","#665795","#405269"];
function plot(titleText,caption,t,items,zero=false){
  const W=495,H=235,left=77,right=12,top=12,bottom=36;
  let lo=zero?0:Infinity,hi=zero?0:-Infinity;
  for(const [,a] of items){
    if(a.length!==t.length)throw Error("Different plotting lengths");
    for(const y of a){
      if(!Number.isFinite(y))throw Error("Nonfinite chart data");
      lo=Math.min(lo,y);hi=Math.max(hi,y);
    }
  }
  const width=hi-lo||Math.abs(hi)||1;
  lo-=.075*width;hi+=.075*width;
  const px=v=>left+(W-left-right)*(v-t[0])/(t[t.length-1]-t[0]);
  const py=v=>top+(H-top-bottom)*(hi-v)/(hi-lo);
  const line=(x,y,u,v,c)=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'"/>';
  const label=(x,y,t,a)=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+escapeText(t)+'</text>';
  let svg="";
  const tick=n=>Math.abs(n)<1e-16&&width>1e-8?"0":Math.abs(n)>1e4||(n!==0&&Math.abs(n)<.001)?n.toExponential(1):String(+n.toPrecision(4));
  // Mark zero itself when visible. Equally spacing the extrema would easily
  // put a label for a small nonzero value on top of the zero line.
  const unit=10**Math.floor(Math.log10((hi-lo)/4));
  const step=[1,2,2.5,5,10].map(x=>x*unit)
    .reduce((a,b)=>Math.abs((hi-lo)/a-4)<Math.abs((hi-lo)/b-4)?a:b);
  const start=Math.ceil(lo/step),end=Math.floor(hi/step);
  for(let i=0;i<=Math.min(end-start,8);i++){
    const y=(start+i)*step;
    svg+=line(left,py(y),W-right,py(y),"#dfe6eb")+label(left-7,py(y)+4,tick(y),"end");
  }
  for(let i=0;i<=4;i++){
    const x=t[0]+(t[t.length-1]-t[0])*i/4;
    svg+=label(px(x),H-18,tick(x),i===4?"end":"middle");
  }
  if(hi>0&&lo<0)svg+=line(left,py(0),W-right,py(0),"#779598");
  svg+=label((W+left)/2,H-2,"Time","middle");
  let legend="";
  for(const [name,values,index,dotted] of items){
    const color=palette[index], dash=dotted?' stroke-dasharray="6,4"':"";
    const points=t.map((x,i)=>px(x).toFixed(2)+","+py(values[i]).toFixed(2)).join(" ");
    svg+='<polyline fill="none" stroke-width="2.2" stroke="'+color+'"'+dash+' points="'+points+'"/>';
    legend+='<span><i style="border-color:'+color+';border-top-style:'+(dotted?"dashed":"solid")+'"></i>'+escapeText(name)+'</span>';
  }
  return '<article class="plot"><h4>'+escapeText(titleText)+'</h4><p class="caption">'+escapeText(caption)+'</p><svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+escapeText(titleText)+'">'+svg+'</svg><div class="legend">'+legend+'</div></article>';
}
// An analytic teaching example. It has no access to the study or its selector.
function stepState(k,d,t){
  const rise=-Math.expm1(-t), lag=t*Math.exp(-t);
  return {z:-k*rise, frozen:d*rise, y:(d-k)*rise+k*lag};
}
function illustrateStep(){
  const k=Number(el("stepGain").value), d=Number(el("stepDirect").checked);
  el("stepVal").value=k.toFixed(2);
  const term=k===0?"":k===1?" − u":" − "+k+"u";
  el("stepMath").textContent="ż = −z"+term+",   ẏ = −y"+(d?" + u":"")+" + z";
  const t=Array.from({length:241},(_,i)=>i/30), a=t.map(x=>stepState(k,d,x));
  content("stepPlots",
    plot("1  ·  Contributions to the rate of y","Hold y fixed. Separate the present input from its history.",
      t,[["Hidden contribution",a.map(r=>r.z),1],["Direct contribution",t.map(()=>d),3,true]],true)+
    plot("2  ·  Change in the level of y","Allow y to move. Compare the output with and without hidden motion.",
      t,[["Whole model",a.map(r=>r.y),0],["Hidden state blocked",a.map(r=>r.frozen),3,true]],true));
  const route=k ? (d?"Both routes are active. The model violates a demand for action <em>only</em> through z.":"The only route passes through z.") :
    (d?"Only the direct route is active.":"No route transmits the input.");
  const level=!d ? (k?"The output falls and settles below zero.":"The output is unchanged.") :
    !k?"The output rises monotonically.":
    k===1?"The output peaks at t = 1 and stays positive at every finite t &gt; 0, approaching zero in the limit.":
    k<1?"The output rises, then partly recovers. It stays above zero.":
    "The output rises, then falls through zero and settles below it.";
  const center=stepState(k,d,1);
  content("stepReading","<p><b>"+route+"</b> "+level+"</p><p>At t = 1, the hidden contribution to the rate is <b>"+
    center.z.toFixed(3)+"</b> and the total change in the level is <b>"+center.y.toFixed(3)+
    "</b>. The long-run change in the level is <b>"+(d-k).toFixed(2)+"</b>.</p>");
}

function choosePlot(){
  const s=item(),m=model(),i=+el("event").value;
  const event=s.events[i],pair=el("pair").value,[a,b]=pair.split("/");
  const y=s.aliases[b],x=s.aliases[a],t=event.time;
  const start=m.plot.start[i],end=m.plot.start[i+1];
  const signals=m.plot.answers[pair], trace=k=>decode(signals,k).subarray(start,end);
  const predictions=decode(m.plot.forecasts[i],y), series=[["Observed",decode(event.data,y),3],["Fitted",predictions,1,true]];
  if(!m.winner)series.push(["Selected",decode(s.models[s.original].plot.forecasts[i],y),0,true]);
  const direct=m.endpoint==="rate", external=a.startsWith("u");
  const charts=[plot("Training fit · "+y,"Observed units. Lines may coincide.",t,series)];
  if(a!==b)charts.push(plot((external?"Supplied input · ":"Measured signal · ")+x,"Observed units. The probe adds a small sustained change.",t,[["Recorded",decode(event.data,x),3]]));
  charts.push(plot("Internal contribution to the "+(direct?"rate":"readout"),"Small change in "+x+". Scaled units per unit change.",t,[["Through hidden states",trace("via"),0]],true));
  if(external)charts.push(plot("Free output response","Level sensitivity in scaled units for "+y+".",t,[["Free",trace("free"),1],["Hidden path held fixed",trace("frozen"),2,true]],true));
  content("plotHead",'<h3>Training evidence &nbsp;·&nbsp; '+escapeText(event.name)+'</h3><p class="caption">The fitted curve uses the original preparation. The intervention graphs show derivatives of the model prediction with respect to the size of the imposed change. They are separate from the observed data.</p>');
  content("plots",charts.join(""));
  const field=m.pairs.find(x=>x.source===a&&x.target===b);
  const describe=k=>{const c=field.events[k];return ["negative","positive","mixed","quiet"].filter(x=>c[x]).map(u=>c[u]+" "+u).join(" · ")||"Unresolved";};
  content("probeExplain",'<p class="minor">Internal contribution across all schedules &nbsp; <b>'+describe("via")+'</b>. '+
    (external?'Free output &nbsp; <b>'+describe("free")+'</b>. The second comparison holds the hidden trajectory on its unperturbed path while allowing measured states to respond.':'A measurement held on a prescribed trajectory has no independent free response in this probe.')+'</p>');
  const list = Object.entries(m.probe).filter(([key])=>key.startsWith(pair+"/"));
  const results = list.map(([key,x])=>{
    const id=key.split("/")[2];
    const asked=m.original.checks.find(q=>q.source===a&&q.target===b&&q.kind===id);
    return [title(id),asked?words(asked.role):"—",pill(x.routes.status),pill(x.effects.status),words(x.effects.basis)];
  });
  content("probe",'<details><summary>Explore '+list.length+' mathematical questions for this pair</summary>'+
    '<p>The comparisons below ask whether each positive statement holds. A prohibition reverses the question. Only binding requirements enter selection. All other questions are hypothetical.</p>'+
    table(["Positive statement","Role in main reading","Structural proxy","Integrated","Basis"],results)+
    '<p>“Unresolved” includes effects with changing signs, insufficient numerical resolution and absence of a sufficient witness.</p></details>');
}
function method(){
  content("mathNote",'<div class="note"><strong>How strong is the evidence?</strong> An active bypass can contradict an exclusive route directly. Some equations also admit an analytic proof about their response. Otherwise the verifier reports what it can establish on the sampled training schedules. If an effect is too small to resolve, the verifier leaves it open.</div>'+
    '<details><summary>Derivation of the hidden contribution</summary><p>For measured states <i>y</i>, hidden states <i>z</i> and inputs <i>u</i>, let <i>w = (y,u)</i>. Suppose <i>dy/dt = f(w,z)</i> and <i>dz/dt = g(w,z)</i>. Hold the other measured paths fixed and add a small constant displacement to coordinate <i>j</i> of <i>w</i>. Differentiation at zero displacement gives</p>'+
    '<pre>dE/dt = g_z E + g_w eⱼ       E(0) = 0\nhidden contribution = f_z E</pre>'+
    '<p>The matrices are derivatives along the fitted path. For an algebraic readout, use its hidden derivative after substitution into the dynamics. The result is a level sensitivity. For a sustained input change with free motion, differentiate the whole system. For nonlinear dynamics these sensitivities describe local effects.</p></details>'+
    '<details><summary>When can routes cancel exactly?</summary><p>Consider two hidden states obeying dz₁/dt = u − z₁ and dz₂/dt = u − z₂ with the same initial value. The combination z₁ − z₂ always vanishes, even though both routes exist. Different decay rates could break this cancellation.</p>'+
    '<p>More generally let D, b and c be the constant hidden dynamics matrix, loading column and readout row. The hidden impulse response is c exp(Dt) b. For n hidden coordinates it vanishes at all times if and only if c D<sup>j</sup> b = 0 for j from 0 to n − 1. By the Cayley–Hamilton theorem every higher power of D is a combination of those first n powers. This result for linear systems does not rule out a nonlinear response when the first derivative vanishes.</p></details>');
  content("selector",'<p>First find the minimum training loss across all numerically valid fits. Keep the models in the following global range.</p>'+
    '<pre class="eq">loss ≤ minimum + max(0.0001, 0.05 × minimum)</pre>'+
    '<p>Within that range prefer a fully supported model. This requires a complete reading, zero binding conflicts and zero unresolved binding findings. Break ties by retaining the existing parent first, then by model complexity, loss and stable identifier. Optional scientific ideas never count toward the decision.</p>'+
    '<p>Without a supported model in the range, keep the original numerical reference forecast with a scientific warning. A fully supported model further away is reported separately. Within that set, use the same loss band and simplicity order again.</p>'+
    '<div class="note"><strong>Illustration</strong> A forecast with loss 0.0200 has one conflict. A second fit at 0.0205 has no conflicts but one unresolved obligation. A third at 0.0260 passes every check. With a complete reading and the first fit as the numerical reference, the algorithm keeps the first forecast without endorsement and shows the third as the scientific alternative. A hard no-conflict rule minimizing unresolved findings over all fits would choose the third. The near-minimum range ends at 0.0210.</div>');
  const terms=Object.entries(DATA.vocabulary).map(([key,v])=>[title(key),escapeText(v)]);
  content("terms",'<p>We use the same 21 predicates on each system. A path must be active. A hidden relay also needs a measurable combined contribution when its internal nodes are all hidden. For a sustained increase, one-sided numerical support requires a resolved change in the requested direction and no resolved opposite sample. Both signs or no resolved signal leave the sign open. A response with the opposite sign alone conflicts on that grid.</p>'+
    '<p>Traces are recalculated with a finer integration grid. The scaled discrepancy must be at most 10⁻⁵. A future sample is resolved beyond twice its discrepancy plus a numerical floor of at least 10⁻¹⁰. An analytic witness and numerical evidence of opposite signs trigger review. Grid evidence cannot certify all future times.</p>'+
    table(["Predicate","Meaning"],terms));
}


function coordinateControl(){
  const audit=DATA.orientation;
  if(!audit)return;
  const c=audit.counts;
  const examples=systems.flatMap((s,i)=>Object.entries(s.models).filter(([,m])=>m.sensitive.length)
    .map(([k])=>slug(i,k,"",0,s.name+" · "+k)));
  const rows=[
    ["Explicit differential fits",c.binding,c.binding_sensitive],
    ["Of these, eligible for reselection",c.in_pool,c.in_pool_sensitive],
    ["Of these, in the near-minimum band",c.in_band,c.in_band_sensitive],
    ["Of these, selected",c.selected,c.selected_sensitive]
  ];
  content("reflection",'<h3 class="line">Can a change of coordinates flip the answer?</h3>'+
    '<p>Replace a signed hidden variable z by −z throughout the same equations and initial conditions. The last arrow into the measured variable changes sign. In a complete feedback loop the two sign changes cancel. A physically specified amount can fix the orientation. We left all declared nonnegative stocks alone.</p>'+
    '<p>Only one primary requirement asked about the sign of the returning leg alone. Across its fits, the following counts show when the answer depends on the orientation of an explicit signed coordinate.</p>'+
    table(["Scope of this requirement","Tests","Sensitive to orientation"],rows,[1,2])+
    '<p>Across the entire study we reflected every signed axis together and reintegrated '+num(c.reintegrated)+' fits. The largest scaled difference in predictions was '+fmt(audit.max_discrepancy.predictions)+'. The largest scaled difference in the controlled hidden contribution was '+fmt(audit.max_discrepancy.via)+'. The sign audit covers every possible reflection of signed axes without enumerating all combinations.</p>'+
    '<p class="minor">This post-decision diagnostic changed no forecast or grade. It does not license reversing a measured or physically anchored quantity. '+c.unassessed_binding+' applicable fit lacked an explicit differential declaration.</p>'+
    (examples.length?'<p>Examples in the earlier review &nbsp; '+examples.join(" · ")+"</p>":""));
}
function compare(){
  const stats=primary.stats, a=sweep.all, baseline=stats.selectors.effects;
  const answers=Object.entries(DATA.applied);
  const total=k=>answers.reduce((a,[,r])=>a+(r[k]||0),0);
  const testedRows=answers.map(([k,r])=>[title(k),r.total,r.consistent||0,r.conflict||0,r.unresolved||0,r.intervention||0]);
  const meth=Object.entries(methodLabel).map(([name,label])=>{
    const s=stats.selectors[name];
    return [escapeText(label),s.endorsed,s.decisions.interpretation_gap||0,stats.pool[name].supported,stats.all[name].supported,primary.classes.represented[name].supported,primary.classes.conflict[name].supported];
  });
  content("policies",'<p class="lead">The first three policies use earlier interpretations. Compare structural and integrated evidence on the same primary reading to isolate the verifier. The proof sensitivity still permits ordinary structural checks.</p>'+
    table(["Method","Endorsed / "+systems.length,"Text gaps","Pool / "+stats.pool.n,"All / "+stats.all.n,"Review + / "+primary.classes.represented.n,"Review − / "+primary.classes.conflict.n],meth,[1,2,3,4,5,6])+
    '<p class="minor">Each count except text gaps is an endorsement count. The last two columns are subsets of the review panel. “Review +” means the independent AI reviewer saw the required mechanism. “Review −” means it found a conflict.</p>'+
    '<div class="note"><strong>Effect of the intervention check alone</strong> &nbsp; '+primary.changes+' binding finding changed across '+num(stats.all.n)+' fits after holding the public reading fixed. The same model was returned on '+baseline.same+' of '+systems.length+' systems. The intervention check can provide new evidence while leaving a decision intact.</div>'+
    '<h3 class="line">How often did a public claim actually call for this test?</h3>'+
    '<p>Of '+num(total("total"))+' checks, '+total("intervention")+' used a response calculation. Of these, '+total("analytic")+' had analytic support and '+total("training_grid")+' had support on the sampled grid. A structural conflict or a failed recovery check can settle a question before an intervention is needed.</p>'+
    table(["Question","Checks","Consistent","Conflict","Open","Used response"],testedRows,[1,2,3,4,5])+
    '<p class="minor">The unit here is one binding check on one fitted equation. Formal requirements are grouped once per fit. One fit can receive several checks. Passing a part of an incompletely translated requirement cannot endorse the whole.</p>');
  const tab = ["represented","conflict","unresolved"].map(x=>{
    const g=primary.classes[x],w=g.effects;
    return [words(x),g.n,w.supported,w.conflict,w.unresolved];
  });
  const misses=systems.flatMap((s,i)=>Object.entries(s.models).filter(([,m])=>m.review.verdict==="represented"&&m.verdict==="conflict")
    .map(([k])=>slug(i,k,"",0,s.name+" · "+k)));
  content("panel",'<h3 class="line">Earlier blind AI review</h3><p>Use the same 24 equations and the same sealed judgments for all comparisons. Only a subset was selected for forecasting.</p>'+
    table(["Reviewer","Total","Verifier supports","Verifier conflicts","Verifier unresolved"],tab,[1,2,3,4])+
    '<p class="minor">The reviewer was another AI agent familiar with the public tasks. Its judgments illustrate agreement and failure modes. They do not establish experimental truth.</p>'+
    '<p>Cases in which the reviewer saw the mechanism while the automatic checks found a conflict &nbsp; '+misses.join(" &nbsp; · &nbsp; ")+'</p>');
  const n=a.properties.opposition.from_support;
  const path=a.cross_checks;
  const v=a.properties.weakening.from_support;
  const tests=[
    ["Apparent opposition in the graph","Opposition in the free response",n],
    ["Negative feedback in the graph","Negative contribution from own history",v],
    ["Positive path","Persistently higher output",path.positive_path_to_level],
    ["Negative path","Persistently lower output",path.negative_path_to_level],
    ["Opposition in the free response","Return toward the previous level",path.opposition_to_recovery]
  ];
  const rows=tests.map(([x,y,r])=>[escapeText(x),escapeText(y),Object.values(r).reduce((x,y)=>x+y,0),r.consistent||0,r.conflict||0,r.unresolved||0]);
  content("hypothetical",'<h3 class="line">If we ask a stronger question</h3>'+
    '<p>The '+num(a.questions)+' hypothetical checks cover every compatible question on the '+a.fits+' fits, including restarts of '+a.structures+' distinct structural signatures. They were run after decisions were fixed. They did not participate in selection.</p>'+
    table(["Given this observation","Does this other claim hold?","Questions","Supported","Contrary","Open"],rows,[2,3,4,5])+
    '<p class="minor">These are questions about channel pairs. A row can include repeated starts or several pairs on the same equation. A contrary answer means the stronger assertion would be misleading. It is not a count of models violating a stated requirement.</p>');
  const p=primary.roles;
  let text='<p>The primary reader classified '+p.correct+' of '+p.n+' independent sentence controls correctly. The focus proposition was withheld from the reader. It needed to extract the proposition before classifying whether it was required, forbidden or nonbinding.</p>';
  const roles=Object.entries(p.by_role).map(([k,w])=>[words(k),Object.values(w).reduce((a,b)=>a+b,0),w[k]||0,w.unresolved||0,Object.entries(w).filter(([key])=>key!==k&&key!=="unresolved").reduce((a,[,b])=>a+b,0)]);
  text+=table(["Control type","Sentences","Correct","Unresolved","Other label"],roles,[1,2,3,4]);
  if(secondary){
    const sec=secondary.stats.selectors.effects;
    text+='<h3 class="line">Exploratory rerun with the entire statement as the citation</h3>'+
      '<p>After seeing the main results, we repeated every reading and removed the need to copy an exact span. The instructions and encoding both changed. We kept the same candidates and numerical checks. No outcomes were combined across readers.</p>'+
      table(["System","Main reading","Sentence reading","Reason under the sentence reading"],systems.map((w,i)=>[slug(i),badge(w.main.primary),badge(w.second.primary),why(w.second)]))+
      '<p>The new reading endorsed '+sec.endorsed+' selected models, reproduced '+sec.same+' forecast choices and answered '+secondary.roles.correct+' of the '+secondary.roles.n+' statement controls correctly. On the earlier blind review panel, it endorsed '+secondary.classes.represented.effects.supported+' of '+secondary.classes.represented.n+' represented, '+secondary.classes.conflict.effects.supported+' of '+secondary.classes.conflict.n+' conflicting and '+secondary.classes.unresolved.effects.supported+' of '+secondary.classes.unresolved.n+' unresolved fits. This comparison is exploratory.</p>';
  }
  const matched=DATA.agreement.filter(x=>x.identical.length);
  if(matched.length){
    const sum=k=>matched.reduce((t,row)=>t+row[k],0);
    const evidence=matched.map(a=>[escapeText(a.system)+" · "+escapeText(a.line),
      a.identical.map(([role,id])=>words(role)+" <code>"+escapeText(id)+"</code>").join("<br>"),
      a.main+" / "+a.n,a.repeat+" / "+a.n]);
    text+='<h3 class="line">Agreement about the properties, disagreement about completeness</h3>'+
      '<p>For '+matched.length+' of '+DATA.agreement.length+' statements, <b>every reply under both prompts</b> returned the same nonempty set of roles and properties. The reader marked '+sum("main")+' of '+sum("n")+' complete under the original instructions and '+sum("repeat")+' of '+sum("n")+' under the second instructions. These self-reports affect whether the checks can endorse a model.</p>'+
      table(["Statement","Identical list","Original complete","Second complete"],evidence,[2,3])+
      '<p class="minor">This comparison counts parsed lists before applying the coverage rule. Agreement is possible even if all readings omit the same condition. No decisions were changed.</p>';
  }
  content("extra",text);
  content("auditNote",'<h3 class="line">How far does this transfer?</h3>'+
    '<p>All '+neutral.models+' fits reproduced their evidence across '+num(neutral.ports)+' source and target pairs and '+num(neutral.starts)+' training initializations. The independent rebuild used neutral signal names after equation binding. The '+neutral.inherited+' inherited parent models used their original system builder. Reversing processing order and removing scientific labels after interpretation also reproduced the decisions.</p>'+
    '<p>The verification layer uses channel roles, graph structure, fitted equations and training schedules. Its vocabulary only covers the stated mathematical questions. It cannot establish that a hidden quantity is physically identical to the quantity named in a task or that all compatible models agree.</p>'+
    explanation("Source seals for the audit",DATA.seals));
}
examples();
compare();
coordinateControl();
overview();
choices("case",systems.map((v,i)=>[i,v.name]),0);
el("case").addEventListener("change",chooseCase);
el("fit").addEventListener("change",()=>chooseFit(true));
el("event").addEventListener("change",choosePlot);
el("pair").addEventListener("change",choosePlot);
method();
el("stepGain").addEventListener("input",illustrateStep);
el("stepDirect").addEventListener("change",illustrateStep);
el("stepReset").addEventListener("click",()=>{
  el("stepGain").value=1;
  el("stepDirect").checked=true;
  illustrateStep();
});
illustrateStep();
chooseCase();
document.body.dataset.ready="yes";
