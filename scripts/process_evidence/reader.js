/* The study renderer is downstream of the sealed decisions and never runs at selection. */
"use strict";
const page = JSON.parse(document.querySelector("#data").textContent);
const $ = k => document.getElementById(k);
const html = (k,s) => { $(k).innerHTML = s; };
const esc = v => String(v).replaceAll("&","&amp;").replaceAll("<","&lt;")
    .replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#39;");
const pretty = v => String(v).replaceAll("_"," ");
const num = (v,n=5) => {
  if (v == null || !Number.isFinite(v)) return "—";
  if (!v) return "0";
  return Math.abs(v)<1e-5 || Math.abs(v)>=1e5 ?
    v.toExponential(Math.max(1,Math.min(n-1,3))).replace("e-","e−") : String(+v.toPrecision(n));
};
const systems = page.systems;
const policies = page.policies;
const names = {A1:"Glycolysis",A2:"Iodide reaction",A3:"Josephson junction",A4:"Respiration", A5:"Trimolecular reaction", A6:"Pumped laser",
  A7:"Binocular rivalry", A8:"Incubation", chemotaxis:"Chemotaxis"};
const label = s => (s.system.startsWith("A") ? s.system+" · ":"")+(names[s.system]||s.system);
const policiesText = {
  legacy:"Earlier pipeline",recheck:"Earlier fits, new checks",strict_old:"Earlier fits, strict checks",
  refit:"Refit · ordinary",refit_c:"Refit · response focus",control:"Same graphs refitted",
  extend:"Revised · ordinary",extend_c:"Revised · response focus",
  flows:"Revised · differential only",combined:"Revised graphs",strict:"Revised · strict checks"
};
const title = a => (policiesText[a.split("/")[0]]||a)+(a.endsWith("scientific")?" · scientific alternative":"");
const primary="combined/primary";
const chip = v => {
  const cat = ["represented","supported","consistent","pass"].includes(v) ? "good" :
    ["conflict","conflicting","contradicted"].includes(v) ? "bad" :
    v==="unresolved" || v==="unclear" ? "mid" : "";
  return `<span class="pill ${cat}">${esc(pretty(v))}</span>`;
};
const table = (heads,rows,tail="",cls="") => `<table class="${cls}"><thead><tr>${
  heads.map(h=>" <th scope='col'>"+esc(h)+"</th>").join("")}</tr></thead>
  <tbody>${rows.join("")}</tbody>${tail?"<tfoot>"+tail+"</tfoot>":""}</table>`;
const tr = (...items) => "<tr>"+items.map(v=>"<td>"+v+"</td>").join("")+"</tr>";
function opt(el,pairs,def) {
  el.replaceChildren(...pairs.map(([id,name])=>new Option(name,id,false,id===def)));
}
function eq(s,policy) { return s.trials[s.table[policy].key]; }
const promptNames = {shared_loss:"Common loss",accumulation:"Hidden accumulation",
  adaptation:"Return while input persists",opposition:"Opposing response",upstream:"Upstream intermediate"};
const nice = k => promptNames[k]||pretty(k);
const yes = (a,b) => a+" / "+b;
const introText = {
 A1:"The supplied signal feeds an internal pool that produces ADP. The previously selected equation remains in place.",
 A2:"The new model depletes the hidden stock and measured iodide through the same process. The requirement only says that an evolving hidden level removes iodide. Depletion of the hidden level was a productive additional hypothesis.",
 A3:"Both models are extremely accurate. The revision removes the leak and direct input to the latent state exactly. The remaining conflict is with a proposed input-to-phase route. Restoring feedback through voltage already explains opposition.",
 A4:"The refitted comparison lacks an oxygen-dependent consumption term that drains both quantities. The revision supplies that shared loss. Three validation trajectories improved. Zoom in on the positive pulse to see the exception.",
 A5:"The measured output draws from a hidden stock that receives the external supply. The strict audit also asks for a pure integral, a stronger condition than an evolving stock.",
 A6:"The stimulated gain depends on the internal population and the measured output. The earlier graph is retained.",
 A7:"The two feedback loops and mutual inhibition are present. The strict reading asks for an additional common loss. This illustrates how an extra interpretation can change a grade without changing an equation.",
 A8:"The measured fraction still receives new arrivals only through an intermediate stage. The exclusive pathway passes. A separate pure accumulation test remains unresolved because the intermediate also loses material.",
 chemotaxis:"The new observation equation lets activity respond to the current stimulus while a hidden integral corrects it. All four validation curves improve. The held-input limit shown below assumes that the stimulus stays constant indefinitely."
};
const focusFromUrl = location.hash.startsWith("#system-")?location.hash.slice(8):"A4";
let state = {sys: systems.find(s=>s.system===focusFromUrl)||systems[0],
             page:0, output:0, zoom:null};
function buildOverview() {
  const a=policies.control, b=policies.combined;
  const drop=100*(1-b.validation/a.validation);
  html("headlines",`<div><label>Mean validation NMSE</label><strong>${num(a.validation,3)} → ${num(b.validation,3)}</strong>
     <p class="sub">${drop.toFixed(1)}% lower across all ${b.events} forecasts. ${b.fallbacks} fallbacks.</p></div>
    <div><label>Passed the full automatic checklist</label><strong>${a.support} → ${b.support} of ${b.systems}</strong>
    <p class="sub">${b.grade.unresolved} unresolved and ${b.grade.conflicting} with a conflict under the stricter reading.</p></div>
    <div><label>Mechanism represented in Orion’s review</label>
      <strong>${a.review.represented} → ${b.review.represented} of ${b.systems}</strong>
      <p class="sub">Independent AI review of the equations. Physical identity remains open.</p></div>`);
  const rows=systems.map(s=>{
    const c=s.table[primary], a=s.table["control/primary"], l=s.table["legacy/primary"];
    return `<tr data-sys="${esc(s.system)}"><td><button class="link" data-jump="${esc(s.system)}">${esc(label(s))}</button></td>
      <td>${num(l.validation,4)}</td><td>${num(a.validation,4)}</td><td class="em">${num(c.validation,4)}</td>
      <td>${chip(c.grade)}</td><td>${chip(eq(s,primary).review.verdict)}</td></tr>`;
  });
  html("overall",table(["System","Earlier","Refitted","Revised","Automatic · revised","Orion · revised"],rows,
      tr("All systems",num(policies.legacy.validation),num(a.validation),num(b.validation),
          b.support+" supported",b.review.represented+" represented"),"visit"));
  opt($("system"),systems.map(v=>[v.system,label(v)]),state.sys.system);
}
function auditTables() {
  const p=page.reading.panels;
  const rows=[];
  for(const [group,text] of [["real","Public bullets"],["controls","Initial controls"],["fresh","Fresh controls"]]) {
    for(const k of ["original","critique"]) {
      const r=p[group][k];
      rows.push(tr(text,k==="original"?"First":"Omission",r.tp,r.fp,r.tn,r.fn,r.unclear_positive+r.unclear_negative,yes(r.correct,r.total)));
    }
  }
  html("language",table(["Panel","Question","True +","False +","True −","False −","Unclear","Correct"],rows,"","small"));
  html("differences",table(["System","Property","Reader","First","Omission"],
    systems.flatMap(s=>s.survey.filter(r=>r.original!==r.critique || r.original!==(r.expected?"required":"allowed"))
    .map(r=>tr(esc(label(s))+" · "+esc(r.line),esc(nice(r.kind)),chip(r.reading),chip(r.original),chip(r.critique)))),"","small"));
  html("artificial",table(["Panel","Sentence","Property","Required","First","Omission"],
    page.reading.examples.map(r=>`<tr><td>${r.panel==="fresh"?"Fresh":"Initial"} ${+r.index+1}</td>
      <td class="wrap">${esc(r.text)}</td><td>${esc(nice(r.kind))}</td><td>${r.expected?"Yes":"No"}</td>
      <td>${chip(r.original)}</td><td>${chip(r.critique)}</td></tr>`),"","small"));
  html("conditional",`<b>Keep the second question as an audit.</b> It reduced extra obligations on the public statements, but accuracy on fresh controls fell from ${yes(p.fresh.original.correct,p.fresh.original.total)} to ${yes(p.fresh.critique.correct,p.fresh.critique.total)}. Applying it only to the earlier suggestions would make ${policies.combined.conditional.consistent} of ${systems.length} revised choices consistent under a weaker reading. That conditional count cannot replace the original checklist. No forecast changed.`);
  const compare=["legacy","recheck","control","extend","extend_c","flows","combined","strict"];
  html("ablation",table(["Selection","Training","Validation","Automatic","Orion","Forecasts"],
    compare.map(k=>{
      const v=policies[k];
      return tr(k==="combined"?`<b>${esc(policiesText[k])}</b>`:esc(policiesText[k]),
            num(v.loss),num(v.validation),yes(v.support,v.systems),yes(v.review.represented,v.systems),v.events);
    })));
  const {fit:f,nominations:n}=page.work, orig=page.costs.original, extra=page.costs.extra;
  const z=policies.combined;
  html("checks",`<article class="card"><h3>Equal fit caps, different work</h3>
    <p class="small">The graph search proposed ${n.emitted} candidates and retained ${n.accepted} after removing ${n.duplicate} duplicates and ${n.invalid} invalid entries. The shortlist received ${f.combined.attempts} attempts per arm, counting failures.</p>
    <div class="box">${table(["Arm","Eligible","Evaluations","Audits"],["control","combined"].map(k=>tr(k==="control"?"Refit":"Revision",f[k].eligible,f[k].calls,f[k].audits)),"","small")}</div>
    <p class="note">Revision also used ${n.stock_regressions} stock and ${n.response_regressions} observation regressions for screening. Equal fit caps do not imply equal total runtime.</p></article>
    <article class="card"><h3>Checks on the evidence</h3><p class="small">The training nomination replay gave the same graphs, starts and contrasts with names, units and prose masked after role assignment. Reversing processing order reproduced the predictions.</p>
    <p class="small">A separate DOP853 solver rechecked ${z.replicated} primary trajectories. The largest difference was ${num(z.max_sd,3)} training standard deviations. We independently recomputed ${page.score_count} event scores including repeated policies.</p>
    <p class="note">Qwen made ${orig.calls} initial calls and ${extra.calls} follow-up calls. Only the first round informed construction.</p></article>`);
  html("controls",table(["Process","Generator","Refit NMSE","Revised NMSE","Selected family"],
    page.controls.slice().sort((a,b)=>a.claim.localeCompare(b.claim)||Number(a.outside)-Number(b.outside))
    .map(c=>tr(esc(nice(c.claim)),c.outside?"Outside · atan":"In library",num(c.summary.control.forecast),num(c.summary.combined.forecast),esc(pretty(c.summary.combined.family))))));
  $("ids").textContent="Development study · training lock "+page.lock+" · validation manifest "+page.pins.scores;
}

function signLabel(grade,supported) {
  return grade==="supported" && !supported ? "missing citation" : grade;
}
function idsFor(s){
  const split=$("split").value;
  const list=["control/primary","legacy/primary","flows/primary","extend_c/primary","control/scientific","legacy/scientific"];
  const seen=new Set(), options=[];
  for(const name of [...list,...Object.keys(s.table)]) {
    if(!(name in s.table)||name===primary||name.endsWith("reference")) continue;
    const key=s.table[name].key;
    // Always show how the two natural comparisons behaved, even when identical.
    if(seen.has(key)&&!list.slice(0,2).includes(name)) continue;
    seen.add(key);
    options.push([name,title(name)+" · "+key]);
  }
  if(split==="training" && s.stationary?.fixed)options.push(["stationary","Exact equilibrium · training only"]);
  return options;
}
function choosePanel() {
  const s=state.sys;
  const options=idsFor(s);
  opt($("other"),options, options.some(a=>a[0]===$("other").value)?$("other").value:"control/primary");
  $("focusTitle").textContent=label(s);
  html("clauses",Object.entries(s.clauses).map(([k,b])=>`<blockquote><span class="kicker">${esc(k)} · Public task</span> ${esc(b.quote.replace(/^\s*-\s*/,""))}</blockquote>`).join(""));
  $("story").textContent=introText[s.system]||"";
  for(const r of document.querySelectorAll("[data-sys]"))r.classList.toggle("here",r.dataset.sys===s.system);
  html("choices",table(["Comparison","Equation","Train","Validation","Automatic","Orion"],
     Object.entries(s.table).filter(([k])=>!k.endsWith("reference")).map(([name,d])=>tr(esc(title(name)),esc(d.key),num(d.loss,4),num(d.validation,4),chip(signLabel(d.grade,d.supported)),chip(s.trials[d.key].review.verdict))),"","small"));
  const a=Object.entries(s.work).map(([name,c])=>tr(esc(pretty(name)),c.graphs,c.attempts,c.eligible,c.calls,c.audits));
  const certs=s.nominated.certificates||[];
  const notes=Object.values(s.order), used=s.nominated.counts||{};
  html("audit",`<p class="small">${used.emitted||0} proposals, ${used.accepted||0} retained before shortlisting. New search triggers include ${esc(s.requirements.triggers.map(nice).join(", ")||"none")}. A trigger may yield no admissible edit.</p>`+
    (a.length?`<div class="box">${table(["Objective","Graphs","Attempts","Eligible","Evaluations","Audits"],a,"","small")}</div><p class="sub">An appended “-c” marks a fit with the added response objective.</p>`:"")+
    (certs.length?`<h4>Lower bound on training NMSE for an ordered response</h4>
       <p class="sub">If the input histories are ordered and starts and other forcing agree, some graphs must preserve or reverse output order. The bound applies only to graphs with a certified sign pattern. Each row concerns one target and driver. The rows are not additive.</p>
       <div class="box">${table(["Ordered input","Output","Response","NMSE floor","Tight knots"],
       certs.map(c=>tr(esc(s.aliases[c.source]),esc(s.aliases[c.target]),c.direction===1?"Same order":"Reverse",num(c.nmse),yes(c.tight_intervals,c.knots))),"","small")}</div>
       <p class="sub">${notes.length} eligible fits with positive bounds were checked against their own floors. The bounds informed nomination only.</p>`:""));
  equations();
  plots();
}
function implication(s,t) {
  const {held_limit:h,pure:p,coordinates:coords}=t.consequences;
  let out="";
  if(p&&p.shape==="sin"){
    out+=`<h4>In the original measured units</h4>
     <pre>φ = ${num(p.hidden_multiplier,7)} · z1\nφ(0) ≈ ${num(p.hidden_start,7)}\ndφ/dt ≈ ${num(p.integral_rate,7)} · V\ndV/dt ≈ ${num(p.driver,7)} · I − ${num(-p.self,7)} · V\n        − ${num(-p.feedback,7)} · sin(φ)</pre>
     <p class="sub">V is voltage and I is the supplied bias. The phase offset can shift by full periods. The restoring slope depends on phase. The simple integral is one compatible interpretation.</p>`;
  }
  if(h?.status==="attracting"){
    const v=t.held[0];
    out+=`<h4>What the equation implies</h4>
      <p class="small">When the input stops changing, the feedback points toward ${num(h.level,7)}. The measured starting range is ${num(h.start_range[0],7)} to ${num(h.start_range[1],7)}. The largest gap is ${num(h.max_initial_gap,5)}.</p>`;
    if(h.ceiling) out+=`<p class="sub">The fitted upper level in original units is ${num(h.ceiling,11)}. Rounding can obscure the gap between the highest observation and that ceiling.</p>`;
    if(v) out+=`<p class="sub">${yes(v.absolute,v.eligible)} informative validation movements return toward the start. There are ${v.controlled.pairs} matched constant-input controls in validation.</p>`;
  }
  if(coords?.length){
    const first=coords[0], yesCount=coords.filter(v=>v.removable).length;
    out+=`<p class="sub"><b>Shared preparation.</b> ${first.different_starts} distinct measured starts span ${first.rank} of ${first.dimension} directions in their differences. Of ${coords.length} shared processes, ${yesCount} can individually be removed from the hidden rates by affine changes of coordinates that preserve these common hidden starts. This only addresses the specified decomposition.</p>`;
  }
  return out;
}
function formula(r) {
  return "<pre>"+[r.axes.join("\n"),r.equations.join("\n"),r.starts.join("\n")].map(esc).join("\n\n")+"</pre>"+
      (r.converted?"<details><summary>Original units</summary><pre>"+esc(r.converted)+"</pre></details>":"");
}
function eqArticle(s,a,theme) {
  if(a==="stationary") {
    const t=s.stationary;
    return `<article class="card"><p class="kicker">Exploratory · training only</p><h3>Exact stationary control</h3>${formula(t.equation.render)}
      <p>Training NMSE ${num(t.fixed.nmse,6)}. A flat response under a constant input fixed the equilibrium. We removed one free coefficient and retained the original graph and initial optimizer proposal.</p>
      <p class="sub">${t.fixed.recovery.counts.consistent} of ${t.fixed.recovery.counts.pairs} joint response tests passed. This exploratory constraint did not enter selection or validation.</p></article>`;
  }
  const c=s.table[a], t=s.trials[c.key], v=t.review;
  const grades=t.grades.map(g=>{
    const name=nice(g.kind);
    const direction=g.source===g.target?s.aliases[g.target]:s.aliases[g.source]+" → "+s.aliases[g.target];
    const ct=g.counts;
    let reason=g.reason||"";
    if(ct?.pairs)reason="Matched training comparisons "+yes(ct.consistent,ct.pairs)+".";
    if(g.kind==="negative_relay" && g.status==="conflict" && !g.routes?.length)
      reason="The fitted model lacks the inferred intermediate route.";
    return `<div class="ruleline"><div class="flex"><span>${esc(g.citation)} · ${esc(name)} · ${esc(direction)}</span>${chip(g.status)}</div>${reason?"<p>"+esc(reason)+"</p>":""}</div>`;
  });
  const conditional=t.conditions;
  const k=conditional.optional.length;
  return `<article class="card">
    <p class="kicker ${theme}">${a===primary?"Revision":esc(title(a))} · ${esc(c.key)}</p>
    <h3>Train ${num(c.loss,4)} &nbsp; · &nbsp; Validation ${num(c.validation,4)}</h3>
    <p class="eqtag">${esc(t.label)} &nbsp;·&nbsp; ${t.cost[0]} hidden &nbsp;·&nbsp; ${t.cost[1]} processes</p>
    ${formula(t.render)}
    <div class="flex small"><b>Automatic</b>${chip(signLabel(c.grade,c.supported))}</div>
    <div class="flex small"><b>Orion</b>${chip(v.verdict)}</div>
    <p class="small">${esc(v.reason)}</p><p class="note">${esc(v.qualification)}</p>
    ${implication(s,t)}
    <details><summary>Strict checks on this equation</summary><p class="sub">We checked the same fitted equation against the enhanced list, including any supplementary assumptions.</p>
    ${grades.join("")}
    <p class="note">With the follow-up language check, ${k} of these tests would be optional. The conditional grade would be ${esc(conditional.conditional)}.</p></details>
    </article>`;
}
function equations(){
  const s=state.sys;
  const same=$("other").value!=="stationary" && s.table[$("other").value].key===s.table[primary].key;
  const compare=eqArticle(s,$("other").value,"amber");
  let right=eqArticle(s,primary,"teal");
  if(same)right=`<article class="card"><h3>Same fitted equation</h3>
       <p>The revision search retained this exact choice. Both forecasts overlap. Its automatic grade in the revision is ${chip(s.table[primary].grade)}.</p>
       <p class="sub">Select an alternative above to inspect other equations when available.</p></article>`;
  html("equations",compare+right);
}

function eventName(k) {
  const text=pretty(k.replace(/^(train|validation)_/,"")).replace(/(\d+)p(\d+)/g,"$1.$2")
     .replace(/\bp(\d+)\b/,"period $1").replace(/\bnu(\d)/,"frequency $1")
     .replace(/\br(\d)/,"rate $1");
  return text.charAt(0).toUpperCase()+text.slice(1);
}
function trace(event,target,other) {
  const number=(truth,x)=>truth.slice(1).reduce((a,b,i)=>a+((b-x[i+1])/state.sys.settings.sd[target])**2,0)/(truth.length-1);
  const e=event, s=state.sys, obs=e.measurements[target];
  const model=e.models[s.table[primary].key][target];
  const before=other==="stationary"?e.stationary[target]:e.models[s.table[other].key][target];
  return {obs,model,before,a:number(obs,before),b:number(obs,model)};
}
function graph(host,e,target,data,h,err) {
  const clock=e.clock, last=clock.length-1;
  const W=state.zoom===null?510:Math.min(920,Math.max(480,innerWidth-90)),H=293,L=69,R=W-12,T=12,B=204,IT=225,IB=256;
  const X=i=>L+(R-L)*(clock[i]-clock[0])/(clock[last]-clock[0]);
  const diff=values=>err?values.map((v,i)=>v-data.obs[i]):values;
  const m=diff(data.model), b=diff(data.before), obs=diff(data.obs);
  const fixed=h && !err?[h.level]:[];
  const all=[...m,...b,...obs,...fixed], lo=Math.min(...all),hi=Math.max(...all);
  const pad=(hi-lo)*.07||Math.max(1e-6,Math.abs(lo)*.05);
  const Y=v=>B-(B-T)*(v-lo+pad)/(hi-lo+2*pad);
  const xy=(v,i)=>X(i).toFixed(2)+","+v.toFixed(2);
  const line=(s,c,extra="")=>`<polyline class="trace" points="${s.map(xy).join(" ")}" stroke="${c}" stroke-width="2.2" ${extra}/>`;
  let g="";
  for(let j=0;j<=4;++j){
    const v=(lo-pad)+(hi-lo+2*pad)*j/4,y=Y(v);
    g+=`<line class="tick" x1="${L}" x2="${R}" y1="${y}" y2="${y}"/>
      <text text-anchor="end" x="${L-8}" y="${y+4}">${num(v,4)}</text>`;
    const x=(R-L)*j/4+L;
    g+=`<text x="${x}" y="273" text-anchor="${j===4?"end":j===0?"start":"middle"}">${num(clock[0]+(clock[last]-clock[0])*j/4,4)}</text>`;
  }
  if(fixed.length)g+=line(clock.map(()=>Y(fixed[0])),"#7853ba",'stroke-dasharray="1 5"');
  if(err)g+=line(clock.map(()=>Y(0)),"#718993",'stroke-dasharray="1 4"');
  g+=line(m.map(Y),"#007369")+line(b.map(Y),"#c36329",'stroke-dasharray="7 5"');
  if(!err) {
    g+=`<polyline class="trace" points="${obs.map(Y).map(xy).join(" ")}" stroke="#142d39" stroke-opacity=".54" stroke-width=".9"/>`;
    for(let i=0;i<=last;i+=Math.max(1,Math.floor(last/40))) {
      g+=`<circle cx="${X(i)}" cy="${Y(obs[i])}" r="2.1" fill="#142d39"/>`;
    }
  }
  const commands=Object.entries(e.inputs);
  g+=`<rect x="${L}" width="${R-L}" y="${IT-5}" height="${IB-IT+10}" rx="3" fill="#edf1fb"/>
     <text text-anchor="end" x="${L-7}" y="245">Input</text>`;
  commands.forEach(([,vals],index)=>{
    const min=Math.min(...vals),max=Math.max(...vals);
    g+=line(vals.map(v=>max===min?(IT+IB)/2:IB-(IB-IT)*(v-min)/(max-min)),index?"#98579c":"#405cbe",index?'stroke-dasharray="3 3"':"");
  });
  const title=esc(target+" · "+eventName(e.name));
  host.innerHTML=`<svg class="plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}" tabindex="0">
    <title>${title}</title>${g}<text x="${(L+R)/2}" y="290" text-anchor="middle">Elapsed time</text>
    <line class="marker" y1="${T}" y2="${IB}" opacity="0" stroke="#466678"/></svg>
    <div class="hoverread" aria-live="off"></div>`;
  const svg=host.querySelector("svg"),mark=svg.querySelector(".marker"),note=host.querySelector(".hoverread");
  let i=0;
  function move(n) {
    i=Math.min(last,Math.max(0,n));
    mark.setAttribute("x1",X(i));mark.setAttribute("x2",X(i));mark.setAttribute("opacity","0.78");
    note.textContent=`t ${num(clock[i])} · measured ${num(data.obs[i])} · comparison ${num(data.before[i])} · revised ${num(data.model[i])} · ${commands.map(([k,v])=>pretty(k)+" "+num(v[i])).join(" · ")}`;
  }
  function reset() {
    mark.setAttribute("opacity","0");note.textContent=commands.map(([k,v])=>`${pretty(k)}  [${num(Math.min(...v))}, ${num(Math.max(...v))}]`).join(" · ");
  }
  function pointer(ev) {
    const box=svg.getBoundingClientRect(),x=(ev.clientX-box.left)*W/box.width;
    let left=0,right=last;
    while (left<right) {
      const mid=(left+right)>>1;
      if (X(mid)<x)left=mid+1;else right=mid;
    }
    move(left&&x-X(left-1)<X(left)-x?left-1:left);
  }
  svg.addEventListener("pointermove",pointer);
  svg.addEventListener("pointerdown",pointer);
  svg.addEventListener("pointerleave",reset);
  svg.addEventListener("keydown",ev=>{
    if(ev.key==="ArrowLeft"||ev.key==="ArrowRight") {
      ev.preventDefault();move(i+(ev.key==="ArrowLeft"?-1:1)*(ev.shiftKey?10:1));
    }
  });
  svg.addEventListener("blur",reset);
  reset();
}
function plots() {
  const s=state.sys,mode=$("split").value,a=$("other").value,err=$("residual").checked;
  const name=a==="stationary"?"Exact equilibrium":title(a);
  const unit=s.units[s.targets[state.output]]||"";
  const h=eq(s,primary).consequences.held_limit;
  const hasLimit=h?.status==="attracting";
  const count=Math.ceil(s[mode].length/4);
  const numPage=state.page;
  const paginate=Array.from({length:count},(_,i)=>`<button data-page="${i}" aria-pressed="${numPage===i}">${4*i+1}–${Math.min(4*i+4,s[mode].length)}</button>`);
  $("pages").hidden=count===1 && s.targets.length===1;
  html("pages",(count>1?paginate.join(""):"")+(s.targets.length>1?s.targets.map((v,i)=>`<button data-output="${i}" aria-pressed="${i===state.output}">${esc(pretty(v))}</button>`).join(""):""));
  html("legend",`<span><i class="pts"></i>${err?"Zero error":"Observed"}</span><span><i class="ref"></i>${esc(name)}</span>
     <span><i></i>Revised</span>${!err && hasLimit?'<span><i class="limit"></i>Held-input limit</span>':""}`);
  $("plotNote").textContent=pretty(s.targets[state.output])+" ("+unit+"). "+(err?"Error is forecast minus measurement. ":"")+
     "Each plot shows the target’s NMSE and a scaled view of the input below. Move across a curve or use the arrow keys for values.";
  const collection=$("plots");
  collection.replaceChildren();
  collection.classList.toggle("wide",state.zoom!==null);
  const visible=s[mode].slice(numPage*4,numPage*4+4);
  visible.forEach((e,i)=>{
    if(state.zoom!==null && i!==state.zoom)return;
    const card=document.createElement("article");card.className="card";
    const y=s.targets[state.output], data=trace(e,y,a);
    const ix=numPage*4+i+1;
    const eventLabel=mode==="validation"?eventName(e.name):"Training "+ix+" · "+pretty(e.name);
    card.innerHTML=`<div class="flex"><h4>${esc(eventLabel)}</h4><button class="figbutton" data-zoom="${i}">${state.zoom===null?"Enlarge":"Show all"}</button></div>
      <div class="plotnums"><span class="amber">Comparison ${num(data.a,4)}</span>
      <span class="teal">Revised ${num(data.b,4)}</span></div><div class="graph"></div>`;
    graph(card.querySelector(".graph"),e,y,data,hasLimit?h:null,err);
    collection.append(card);
  });
  const target=s.stationary?.fixed;
  const div=$("stationary");
  if(!target){div.hidden=true;div.replaceChildren();return;}
  const fit=s.stationary, grades=Object.values(fit.by_objective);
  const shared=grades.reduce((n,w)=>n+w.paired,0);
  div.hidden=false;
  html("stationary",`<h3>What if exact recovery is required?</h3>
    <p>A separate training-only control detected one flat trajectory under constant input. In this scalar family the observation is a strictly increasing function of the hidden state at fixed input. Matching a constant level therefore fixes one coefficient. The estimated equilibrium becomes ${num(target.equilibrium.root,7)}, and the chosen model’s training NMSE rises from ${num(fit.free.nmse)} to ${num(target.nmse)}.</p>
    <p>${shared} pairs of fits survived numerical checks with and without the restriction. All ${shared} had larger training errors under exact recovery. The original validation forecast stays in place.</p>
    <button class="link" id="compare-stationary">Compare these fits on the training controls →</button>`);
  $("compare-stationary").onclick=()=>{
    $("split").value="training";state.page=Math.floor(s.stationary.controls.fixed[0]/4);
    state.zoom=null;choosePanel();$("other").value="stationary";plots();equations();
    $("curves").scrollIntoView();
  };
}
function jump(id,scroll=true){
  const s=systems.find(v=>v.system===id);
  if(!s)return;
  state={sys:s,page:0,output:0,zoom:null};
  $("system").value=id;
  $("other").value="control/primary";
  $("split").value="validation";
  $("residual").checked=false;
  choosePanel();
  if(scroll)$("curves").scrollIntoView();
}
document.addEventListener("click",ev=>{
  const b=ev.target.closest("button"); if(!b)return;
  if(b.dataset.jump)return jump(b.dataset.jump);
  if(b.dataset.page!==undefined){state.page=+b.dataset.page;state.zoom=null;plots();}
  if(b.dataset.output!==undefined){state.output=+b.dataset.output;plots();}
  if(b.dataset.zoom!==undefined){state.zoom=state.zoom===null?+b.dataset.zoom:null;plots();}
});
$("system").onchange=ev=>jump(ev.target.value,false);
$("split").onchange=()=>{state.page=0;state.zoom=null;choosePanel();};
$("other").onchange=()=>{equations();plots();};
$("residual").onchange=()=>plots();
buildOverview();auditTables();choosePanel();
if(location.hash.startsWith("#system-"))$("curves").scrollIntoView();
document.body.dataset.status="ready";
