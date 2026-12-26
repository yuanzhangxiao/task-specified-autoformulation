"use strict";
const $=id=>document.getElementById(id);
const data=JSON.parse($("raw").textContent), stats=data.stats, m=stats.table, systems=data.systems;
const names={A1:"Glycolysis", A2:"Inhibitory reaction", A3:"Josephson junction",A4:"Respiration",A5:"Schnakenberg reaction",A6:"Pumped laser", A7:"Binocular rivalry", A8:"Epidemic",chemotaxis:"Chemotaxis"};
const H="H-old", P="H-protected-old", J="J/primary", HR="H+/primary", JR="J+/primary", U="HJ/primary", W="HJ+/primary", S="HJ+/scientific", T="J/scientific", D="D-old", F="F-old";
const label={[H]:"Previous hybrid",[P]:"Previous protected",[J]:"Joint construction",[HR]:"Previous + refit",[JR]:"Joint + refit",[U]:"Both pools",[W]:"Both pools + refit",[S]:"Scientific alternative",[T]:"Alternative before refit",[D]:"Coupled deterministic",[F]:"Input-driven deterministic"};
const active=[H,P,J,HR,JR,U,W], ids=Object.keys(systems).sort();
const colors={[H]:"#4366ad",[P]:"#b65725",[J]:"#8f459c",[HR]:"#31588d",[JR]:"#a75f88",[U]:"#587441",[W]:"#007567",[S]:"#976509",[T]:"#794c84",[D]:"#6a4a23",[F]:"#6d737c"};
const dash={[H]:"8 4",[P]:"3 4",[J]:"10 4 2 4",[U]:"4 4",[S]:"7 3",[T]:"10 4 2 4"};
const sysName=c=>(c.startsWith("A")?c+" · ":"")+(names[c]||c);
const escapeHTML=s=>String(s).replace(/[&<>"']/g,v=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[v]));
const fmt=(x,n=4)=> x==null?"—":(x===0?"0":(Math.abs(x)<0.0001||Math.abs(x)>1e4)?x.toExponential(2):Number(x.toPrecision(n)).toString());
const fixed=x=>x.toFixed(5);
const diff=(p,q)=>(100*(1-q/p)).toFixed(1)+"%";
const text=(id,t)=>{$(id).textContent=t;};
const fill=(id,html)=>{$(id).innerHTML=html;};
function table(headers,rows,emphasis=-1) {
  return '<div class="scroll"><table><thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+
    rows.map((r,i)=>'<tr'+(i===emphasis?' class="accent"':'')+'>'+r.map(t=>'<td>'+t+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function chip(status) {
  const ok=["consistent","supported","represented"].includes(status);
  const warn=["unresolved","coverage gap"].includes(status);
  return '<span class="pill '+(ok?'ok':warn?'warn':'fail')+'">'+escapeHTML(status)+'</span>';
}
const grade=r=>r.supported?"supported":r.grade==="supported"?"coverage gap":r.grade;
const summary=(p,c)=>m[p].systems[c];
const chosen=(c,p)=>systems[c].choice[p].key;
const card=(title,value,context)=>'<div class="card"><strong>'+title+'</strong><div class="value">'+value+'</div><small>'+context+'</small></div>';
const N=ids.length;
const transition=r=>(r.before_pass?"Pass":"Incomplete")+" → "+(r.after_pass?"pass":"incomplete");
function decompose(){
  const idx=r=>r.left+"|"+r.right;
  const pairs=[...new Map(data.paired.map(r=>[idx(r),label[r.left]+" → "+label[r.right]]))];
  options("contrast",pairs,H+"|"+J);
  const show=()=>{
    const rows=data.paired.filter(r=>idx(r)===$("contrast").value);
    const {left,right}=rows[0];
    const lines=rows.map(r=>[transition(r),escapeHTML(r.systems),r.n*4,fixed(r.before_nmse),fixed(r.after_nmse),fixed(r.contribution)]);
    lines.push(["All cases",N+" systems",N*4,fixed(m[left].mean),fixed(m[right].mean),fixed(m[left].mean-m[right].mean)]);
    fill("contribution",table(["Automatic verdict","Systems","Events","Before","After","Contribution to reduction"],lines,lines.length-1));
  };
  $("contrast").onchange=show;
  show();
  const past=data.earlier.map(r=>[transition(r),r.switched?"Changed":"Same",r.fits,r.events,fixed(r.before_nmse),fixed(r.after_nmse)]);
  const prior=stats.paired_decisions;
  past.push(["All cases","",prior.hybrid_assignments,prior.events,fixed(prior.hybrid_before),fixed(prior.hybrid_after)]);
  fill("old_groups",table(["Earlier verdict","Choice","Half fits","Forecasts","Before","After"],past,past.length-1)+
    '<p class="small">The four switches involved one half of binocular rivalry, both halves of the epidemic and one half of chemotaxis. The percentages describe the change in the mean. The unchanged groups also made prediction errors. Counts here use the earlier checklist.</p>');
}
function tables(){
  fill("stats",card("Matched search",diff(m[H].mean,m[J].mean),"lower mean validation NMSE with the same 20 attempts")+
    card("Combined search",fixed(m[W].mean),"mean validation NMSE with two pools and extra fitting")+
    card("Automatic checks",m[W].supported+" / "+N,"primary models passed with citation coverage")+
    card("Separate review",m[W].reviews.represented+" / "+N,"primary models represented the public mechanisms"));
  const max=Math.max(...active.map(a=>m[a].mean));
  fill("methods",table(["Training procedure","Slots per system","Train","Validation","Mean NMSE","Median system","Automatic","Review"],
    active.map(p=>[label[p],([U,W].includes(p)?"40":"20")+([HR,JR,W].includes(p)?" + refit":""),fixed(m[p].train),'<div class="track"><div class="bar" style="width:'+(m[p].mean/max*100)+'%"></div></div>',
     "<b>"+fixed(m[p].mean)+"</b>",fixed(m[p].median),m[p].supported+"/"+N,(m[p].reviews.represented||0)+"/"+N]),active.indexOf(W)));
  fill("systems",table(["System","Previous","Protected","Joint","Joint + refit","Both + refit","Automatic","Review"],
    ids.map(c=>['<button class="link" data-key="'+escapeHTML(c)+'">'+escapeHTML(sysName(c))+'</button>',...[H,P,J,JR,W].map(p=>fmt(summary(p,c).validation)),chip(grade(systems[c].choice[W])),chip(summary(W,c).review)])));
  $("systems").querySelectorAll("button").forEach(b=>b.onclick=()=>choose(b.dataset.key));
  text("retention","On glycolysis, joint construction raised validation NMSE from "+fmt(summary(H,"A1").validation)+" to "+fmt(summary(J,"A1").validation)+". The larger pool kept the earlier structure. Its choice used only training data. Across all systems the combined search with extra fitting lowered the mean by "+diff(m[H].mean,m[W].mean)+" at a higher cost.");
  text("refits","Extra fitting on the previous graphs moved the mean from "+fixed(m[H].mean)+" to "+fixed(m[HR].mean)+". On the epidemic system it left the shortcut in place. Joint construction reached "+fmt(summary(J,"A8").validation)+" with the delay, then the same graph reached "+fmt(summary(JR,"A8").validation)+" after refitting.");
  const cat=stats.fitting;
  fill("stages",table(["Fitting opportunities","Slots","Graph and data screen","Numerically valid","Checklist pass","Pass at either point"],
    ["H","J"].map(a=>[a==="H"?"Previous hybrid":"Joint construction",cat[a].fits,cat[a].candidate,cat[a].eligible,cat[a].pass,cat[a].pass_with_recovery]),1)+
    '<p class="small">Counts exclude inherited parents. Two starts count separately. The graph and data screen has been applied retrospectively to the old offers. The last two columns count automatic tests only, including the incomplete respiration checklist. The final column retains an original point if refitting loses support.</p>');
  const nums=stats.counts;
  const total=(a,k)=>data.graphs.filter(r=>r.arm===a).reduce((sum,r)=>sum+r[k],0);
  const graphHeaders=["Source","Graphs","Paths possible","Both screens","Checklist pass","Pass with extra fitting","Pass at either fit"];
  const graphKeys=["graphs","witness","both","original_pass","refit_pass","pass_at_either"];
  const graphName=a=>a==="H"?"Previous hybrid":"Joint construction";
  fill("unique",table(graphHeaders,["H","J"].map(a=>[graphName(a),...graphKeys.map(k=>total(a,k))]),1)+
    '<p class="small">Each graph can combine several processes. Of the '+total("H","original_pass")+' previous graphs passing the checklist, '+total("H","original_pass_and_excluded")+' could not exactly reproduce the clean data under the model assumptions. Retaining earlier parameter values saved '+total("J","lost_without_retention")+' joint graphs whose refit alone lost support.</p>');
  fill("pergraph",table(graphHeaders,data.graphs.map(r=>[escapeHTML(sysName(r.system))+" · "+graphName(r.arm),...graphKeys.map(k=>r[k])])));
  fill("construct",'<h3>From proposals to fitting</h3><p>The program tried '+nums.emitted.toLocaleString("en-US")+' graphs before removing '+nums.duplicate+' duplicates, '+nums.invalid+' invalid proposals and '+nums.excluded+' graphs inconsistent with exact reproduction under the assumptions. It found '+nums.joint+' without a missing structural witness. A diversity rule chose 90.</p><p>The '+cat.J.fits+' joint attempts included '+stats.origins.algorithm+' algorithm proposals, '+stats.origins.qwen+' original Qwen proposals and '+stats.origins.qwen_edit+' deterministic revisions of Qwen proposals. The same Qwen readings guided all joint attempts.</p>');
  fill("mechanism",'<h3>A graph can have the right paths and still fail</h3><p>A model forced to increase cannot reproduce a decrease. The least squared error among all nondecreasing curves bounds what that model can achieve. A different check uses pairs with identical forcing and shared hidden starts. Without feedback into the hidden dynamics, two solutions of the same scalar ODE cannot exchange order under uniqueness.</p><p>These tests can rule out an exact match on clean trajectories. A graph surviving them still needs fitted coefficients, active effects and appropriate behavior.</p>');
  const labels={registered:"Registered search",without_additional_checks:"Remove extracted checks",without_exact_exclusions:"Remove exact-data elimination",without_sketches:"Remove Qwen graph offers"};
  fill("ablations",table(["Training replay","Graphs","Same graph as registered","Survive both screens"],Object.keys(labels).map(k=>{
    const a=stats.ablation[k];return [labels[k],a.structures,a.same_as_registered,a.both];
  }),0)+'<p class="small">We also replaced all channel names, removed the prose and masked unit labels after interpretation. All '+stats.masked+' graph and start assignments remained identical. This control leaves the interpretation, typed roles and mathematical grammar fixed.</p>');
  fill("breakdown",table(["System","Old eligible","Old passes","Joint eligible","Joint passes","Joint with refit"],ids.map(c=>{
    const a=systems[c].flow;return [escapeHTML(sysName(c)),a.H.eligible,a.H.pass,a.J.eligible,a.J.pass,a.J.pass_with_recovery];
  })));
  const old=stats.paired_decisions;
  fill("old",'<h3>All '+old.decisions+' earlier decisions</h3>'+table(["Before → after","Pools"],[
    ["Pass → pass",old.both_supported],["Incomplete → pass",old.improved_support],["Pass → incomplete",old.lost_support],["Incomplete → incomplete, switched",old.switched_incomplete],["Incomplete → incomplete, same",old.unchanged_incomplete]])+
    '<p>No passing choice was lost. The old protection policy prioritized the fewest conflicts even among incomplete candidates.</p>');
  fill("delta",'<h3>The hybrid mean used '+old.events+' forecasts</h3><p>Both selectors passed the original checklist on ten half fits, covering 80 requests. Both supplied numerical results for the remaining 64 requests too, including any fallbacks.</p><p>Four of the '+old.hybrid_assignments+' hybrid half fits switched between two incomplete candidates. Those four decisions affected '+old.affected_events+' requests. The other '+(old.events-old.affected_events)+' were unchanged.</p><p>This accounts for the full increase from <strong>'+fixed(old.hybrid_before)+'</strong> to <strong>'+fixed(old.hybrid_after)+'</strong> in the earlier experiment. None of those events is a validation observation in this report.</p>');
  const c=stats.contrasts.find(c=>c.left===H&&c.right===J);
  const drops=Object.values(c.omit_each);
  const common=stats.contrasts.find(c=>c.left===W&&c.right===S);
  fill("verification",'<ul><li>All '+(N*4)+' requests received primary curves. Reversing the processing order reproduced the predictions and scores exactly. A second solver reproduced the selected trajectories to within '+fmt(stats.integrator_gap)+' training standard deviations.</li>'+
    '<li>All policies use post-start squared error divided by each target’s full training variance. We average over time, targets, events and systems in sequence.</li>'+
    '<li>Leaving one system out of the <em>mean</em> after scoring, the matched reduction ranges from '+fmt(Math.min(...drops))+' to '+fmt(Math.max(...drops))+'. This is a sensitivity analysis. It involves no refitting.</li>'+
    '<li>In each pool the new selector kept the numerical choice unless a passing model was available inside the training tolerance. The tolerance is the larger of 0.0001 and 5% of the minimum training NMSE. It changed '+stats.switches.length+' choices in this comparison.</li>'+
    '<li>On the same '+common.systems.length+' systems with a scientifically eligible option under the combined procedure, the primary models averaged '+fixed(common.before)+' and the supported alternatives averaged '+fixed(common.after)+'. They differed only on chemotaxis. Respiration had an interpretation gap.</li></ul>');
  text("pins",Object.entries(data.pins).map(([k,v])=>k+"    "+v).join("\n"));
  decompose();
}

function options(where,entries,chosenValue) {
  const elem=$(where);
  elem.replaceChildren(...entries.map(([k,v])=>new Option(v,k)));
  if (chosenValue!==undefined) elem.value=chosenValue;
}
function order(c){
  const rec=systems[c].choice;
  const out=[W,J,H,P,HR,JR,U,D,F];
  if(rec[S]&&rec[S].key!==rec[W].key) out.splice(1,0,S);
  if(rec[T]&&rec[T].key!==rec[J].key) out.splice(2,0,T);
  return out;
}
function choose(c,scroll=true){
  $("system").value=c;
  const v=systems[c], ps=order(c);
  options("event",v.forecast.map((r,i)=>[String(i),r.name.replaceAll("_"," ")]),"0");
  options("method",ps.map(p=>[p,label[p]+" · "+v.choice[p].key]),W);
  const draw=[W,H,P,J];if(ps.includes(S))draw.splice(1,0,S);
  const checked=new Set();
  fill("lines",ps.map(p=>{
    const key=chosen(c,p);
    const used=draw.includes(p)&&!checked.has(key);
    if(used)checked.add(key);
    return '<label><input type="checkbox" value="'+p+'" '+(used?'checked':'')+'><span class="swatch" style="border-color:'+colors[p]+';border-top-style:'+(dash[p]?'dashed':'solid')+'"></span>'+label[p]+'</label>';
  }).join(""));
  fill("evidence",'<div class="row"><h3>'+escapeHTML(sysName(c))+'</h3><span class="badge">'+v.targets.length+' measured output'+(v.targets.length>1?'s':'')+'</span></div>'+
    '<ul>'+v.requirements.map(t=>'<li>'+escapeHTML(t.slice(2))+'</li>').join('')+'</ul>'+
    (v.unbound.length?'<div class="note">The extracted checks did not cite the following requirement. Scientific endorsement was withheld.<br>'+v.unbound.map(escapeHTML).join('<br>')+'</div>':''));
  $("residual").setAttribute("aria-pressed","false");
  redraw();inspect();
  if(scroll) $("viewer").scrollIntoView({block:"start"});
}
function plot(name,t,series,isError) {
  let lo=Infinity,hi=-Infinity;
  for (const s of series) for(const v of s.y){lo=Math.min(lo,v);hi=Math.max(hi,v);}
  const span=hi-lo || Math.max(1,Math.abs(lo))*.2;
  if(hi===lo){lo-=span*.5;hi+=span*.5;}
  const mobile=window.innerWidth<620, width=mobile?565:1030,height=mobile?320:284,
      l=mobile?91:90,r=width-26,top=14,bt=height-47,
      dx=(r-l)/(t[t.length-1]-t[0]), x=v=>l+(v-t[0])*dx, dy=(bt-top-12)/(hi-lo),
      y=v=>bt-6-(v-lo)*dy;
  let svg='<svg role="img" aria-label="'+escapeHTML(name)+' for each selected model" viewBox="0 0 '+width+' '+height+'">';
  for(let i=0;i<=4;i++){
    const v=lo+(hi-lo)*i/4,yy=y(v);
    svg+='<line x1="'+l+'" x2="'+r+'" y1="'+yy+'" y2="'+yy+'" stroke="#d6e1de"/><text text-anchor="end" x="'+(l-10)+'" y="'+(yy+4)+'">'+fmt(v,4)+'</text>';
    const tv=t[0]+i*(t[t.length-1]-t[0])/4,xx=x(tv);
    svg+='<text text-anchor="middle" x="'+xx+'" y="'+(bt+17)+'">'+fmt(tv,4)+'</text>';
  }
  svg+='<text x="'+((r+l)/2)+'" y="'+(bt+39)+'" text-anchor="middle">Time</text>';
  if(isError)svg+='<line x1="'+l+'" x2="'+r+'" y1="'+y(0)+'" y2="'+y(0)+'" stroke="#162f35" stroke-dasharray="2 3"/>';
  for(const s of series){
    if(s.dot)continue;
    svg+='<path d="'+s.y.map((v,i)=>(i?'L':'M')+x(t[i]).toFixed(2)+' '+y(v).toFixed(2)).join(" ")+'" stroke="'+s.color+'" stroke-width="'+(s.primary?2.8:2.2)+'" fill="none" stroke-dasharray="'+(s.dash||'none')+'" stroke-linecap="round" stroke-linejoin="round"><title>'+escapeHTML(s.name)+'</title></path>';
  }
  for(const s of series){
    if(!s.dot||isError)continue;
    for(let i=0;i<t.length;i+=Math.max(1,Math.floor(t.length/45))){
      svg+='<circle cx="'+x(t[i])+'" cy="'+y(s.y[i])+'" r="3.2" fill="#172e37" stroke="white" stroke-width=".9"><title>t = '+fmt(t[i])+', '+fmt(s.y[i],6)+'</title></circle>';
    }
  }
  return '<div class="chart"><strong>'+escapeHTML(name)+'</strong>'+svg+'</svg></div>';
}
function redraw(){
  const c=$("system").value,v=systems[c], r=v.forecast[Number($("event").value)],res=$("residual").getAttribute("aria-pressed")==="true";
  const ps=Array.from($("lines").querySelectorAll("input:checked")).map(e=>e.value);
  if(!ps.length){$("lines").querySelector("input").checked=true;ps.push(W);}
  const cols=new Set(ps.map(p=>chosen(c,p)));
  let html="";
  for(const t of v.targets){
    const y=r.measurements[t], entries=[{name:"Observed",dot:true,y:res?y.map(()=>0):y}],seen=new Set();
    for(const p of ps){
      const k=chosen(c,p);
      if(seen.has(k))continue;
      seen.add(k);
      const model=r.models[k][t];
      entries.push({name:label[p],y:res?model.map((n,i)=>n-y[i]):model,color:colors[p],dash:dash[p],primary:p===W});
    }
    html+=plot(t+(res?" · prediction minus observation":""),r.clock,entries,res);
  }
  fill("plots",html);
  text("residual",res?"Show trajectories":"Show prediction errors");
  text("chartnote",(res?"Error is in the original units.":"Black dots show a sample of the observations.")+
    " All "+r.clock.length+" times are used for rendering. Scoring excludes the start."+
    (cols.size<ps.length?" Identical choices share a line.":"")+" Closely matching curves can overlap.");
  const q=$("method").value;
  fill("single",table(["Select equation","Slot","Train NMSE","Event NMSE","All four","Automatic","Review"],order(c).map(p=>{
    const rec=summary(p,c);
    return ['<button class="link" data-p="'+p+'">'+escapeHTML(label[p])+'</button>',escapeHTML(v.choice[p].key),fmt(rec.training),fmt(v.nmse[p][r.name]),fmt(rec.validation),chip(grade(v.choice[p])),chip(rec.review)];
  }),order(c).indexOf(q)));
  $("single").querySelectorAll("button").forEach(x=>x.onclick=()=>{ $("method").value=x.dataset.p;selectEq(); });
}
const checks={positive_relay:"Positive path through memory", negative_relay:"Negative path through memory",
    exclusive_relay:"All routes pass through memory", hidden_relay:"Path through memory", limited_production:"Shared depletion and production",
    increases_rate:"Positive rate effect",decreases_rate:"Negative rate effect", negative_loop:"Negative feedback through memory",
    positive_loop:"Positive feedback through memory",return_loop:"Feedback",shared_loss:"Shared loss",adaptation:"Recovery under a sustained input"};
function selectEq(){
  const selected=$("method").value;
  $("lines").querySelectorAll("input").forEach(e=>{ if(e.value===selected)e.checked=true; });
  redraw();inspect();
}
function inspect(){
  const c=$("system").value,v=systems[c],p=$("method").value,slot=v.choice[p].key,d=v.hypotheses[slot],eq=d.equations;
  const source={algorithm:"Algorithm",qwen:"Qwen proposal",qwen_edit:"Qwen proposal with a deterministic revision",parent:"Shared incumbent"};
  const left='<h3>'+escapeHTML(label[p])+' · '+escapeHTML(slot)+'</h3><p class="statline">'+escapeHTML(source[d.origin]||d.origin)+
    (slot.endsWith("+")?" · refitted coefficients":"")+'</p><div class="fixed">'+escapeHTML(eq.equations.join("\n"))+'</div>'+
    '<p class="small">Coordinates and initial values</p><div class="fixed">'+escapeHTML(eq.axes.concat(eq.starts).join("\n"))+'</div>'+
    (eq.converted?'<details><summary>Convert the observed variables to original units</summary><div class="fixed">'+escapeHTML(eq.converted)+'</div><small>Hidden coordinates admit different choices of scale. Coefficients here are rounded for display.</small></details>':'');
  const right='<div class="row"><h3>Automatic findings</h3>'+chip(grade(v.choice[p]))+'</div>'+
   '<p class="small">We evaluate each clause for this fitted realization.</p>'+
   table(["Requirement","Effect","Result"],d.automatic.map(g=>{
     let more=g.episodes?' ('+g.episodes[0]+'/'+g.episodes[1]+')':"";
     if(g.veto)more+=" · bypass";
     return [escapeHTML(checks[g.kind]||g.kind)+more,escapeHTML(g.source+" → "+g.target),chip(g.status)];
   }))+'<div class="row"><h3>Orion’s separate review</h3>'+chip(d.public.joint)+'</div><p class="report">'+escapeHTML(d.public.reason)+'</p>'+
   '<details><summary>Read the mechanism assessment</summary><ul>'+Object.entries(d.public.requirements).map(([k,s])=>'<li>'+escapeHTML(k)+' '+chip(s)+'</li>').join("")+'</ul>'+
   '<p class="small">'+(d.public.mode==="audited_field"?"The review used the equations and a numerical audit of their rates on training data.":"Orion reviewed the rendered incumbent equations.")+'</p></details>';
  fill("details",'<div class="box">'+left+'</div><div class="box">'+right+'</div>');
}
tables();
options("system",ids.map(c=>[c,sysName(c)]));
$("system").onchange=()=>choose($("system").value,false);
$("method").onchange=selectEq;
$("event").onchange=redraw;
$("lines").onchange=redraw;
$("residual").onclick=()=>{$("residual").setAttribute("aria-pressed",$("residual").getAttribute("aria-pressed")==="true"?"false":"true");redraw();};
choose(ids.includes(location.hash.slice(1))?location.hash.slice(1):"A8",false);
let resize;
window.addEventListener("resize",()=>{clearTimeout(resize);resize=setTimeout(redraw,100);});
