"use strict";
const $ = id => document.getElementById(id);
const DATA = JSON.parse($("dataset").textContent);
const {cases,labels,summary,scores,examples,studies}=DATA;
const names=labels.names, keys=labels.order;
const safe=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt = v => v === undefined || v === null ? "—" : (v===0 ? "0" : (Math.abs(v)<.0001 || Math.abs(v)>1e4 ? v.toExponential(3) : Number(v.toPrecision(5)).toString()));
const title=s=>String(s).replaceAll("_"," ");
const chip=(s,c="")=>'<span class="badge '+c+'">'+safe(title(s))+'</span>';
const grade=s=>chip(s, ({represented:"good",consistent:"good",conflict:"red",unresolved:"caution",supported:"good",proved:"good",ruled_out:"red"})[s]||"");
const escRows=xs=>xs.map(s=>'<td>'+s+'</td>').join("");
function table(head,rows) {
  return '<table><thead><tr>'+head.map(t=>'<th>'+safe(t)+'</th>').join("")+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+escRows(r)+'</tr>').join("")+'</tbody></table>';
}
function options(el,items,value) {
  el.replaceChildren(...items.map(([v,t])=>new Option(t,v)));
  if(value!==undefined && items.some(x=>String(x[0])===String(value)))el.value=value;
}
function array(src) {
  if (src instanceof Float32Array)return src;
  const text=atob(src), raw=Uint8Array.from(text,x=>x.charCodeAt(0));
  if(new Uint16Array(Uint8Array.of(1,0).buffer)[0]===1)return new Float32Array(raw.buffer);
  const view=new DataView(raw.buffer);
  return Float32Array.from({length:text.length/4},(_,i)=>view.getFloat32(i*4,true));
}
function get(obj,k){
  if(typeof obj[k]==="string")obj[k]=array(obj[k]);
  return obj[k];
}
const selected=k=>Object.values(cases[k].models).find(m=>m.selected);
const pick=() => $("system").value;
const item=() => cases[pick()].models[$("model").value];
const where=(f,s,t)=>f.pairs.findIndex(p=>p.source===s && p.target===t);
function overview(){
 const t=summary.totals,q=summary.control;
 const numbers=[
  [t.fits.toLocaleString("en-US"),"fitted equations, "+t.structures+" structures"],
  [t.pairs.toLocaleString("en-US"),"source and target combinations"],
  [q.initial_correct+" / "+studies.length,"initial signs correct on controls"],
  [q.global_correct+" / "+studies.length,"all-lag signs proved, "+q.global_withheld+" withheld"]];
 $("intro").innerHTML=numbers.map(([a,b])=>"<div><b>"+a+"</b><span>"+safe(b)+"</span></div>").join("");
 $("stories").innerHTML=examples.map((x,i)=>'<div class="card"><h3>'+safe(names[x.k])+'</h3><p>'+safe(x.text)+'</p><button id="story'+i+'">Inspect '+safe(x.name)+'</button></div>').join("");
 examples.forEach((x,i)=>$("story"+i).onclick=()=>show(x.k,x.source,x.target,x.index,x.focus));
 $("visual").onclick=()=>show(...labels.pairs.self,0,120);
 const rows=keys.map((k,i)=>{
  const f=selected(k);
  const n=f.pairs.filter(p=>p.measurements.free).reduce((v,p)=>v+p.measurements.free.event_counts.mixed,0);
  const d=f.pairs.filter(p=>p.measurements.free).length*f.starts;
  return ['<button class="jump" id="go'+i+'">'+safe(names[k])+'</button>', '<code>'+safe(f.slot)+'</code>',fmt(f.training),f.old.supported?grade("supported"):chip("withheld","caution"),grade(f.review.verdict),n+" / "+d];
 });
 $("systemTable").innerHTML=table(["System","Selected","Training NMSE","Earlier endorsement","Blinded review","Reversals within schedule¹"],rows)+'<p class="small" style="padding:12px">¹ Number of input, target and schedule combinations with responses in both directions in the freely evolving fit. A reversal can be scientifically appropriate.</p>';
 keys.forEach((k,i)=>$("go"+i).onclick=()=>show(k,cases[k].u[0],cases[k].y[0]));
 const worst=Object.entries(summary.reversing_tasks).sort((a,b)=>b[1]-a[1])[0];
 $("facts").innerHTML="<strong>Why duration matters.</strong> In "+t.local_positive_sustained_mixed+" of the "+summary.grid.local.positive+" combinations with a positive immediate internal return, the sustained internal contribution had both signs. All "+t.reverses_in_event+" reversed within at least one schedule. These span "+t.reversing_fits+" fits of "+t.reversing_structures+" structures. "+worst[1]+" came from "+safe(names[worst[0]])+". Repeated fits of one structure are related observations.";
 const methods=[
  ["Any influence","A path exists",scores.baselines.path],
  ["Any influence","Exact cancellation test",scores.methods.identity],
  ["Initial sign","Last link only",scores.baselines.last],
  ["Initial sign","Immediate product only",scores.baselines.point],
  ["Initial sign","First nonzero moment",scores.methods.initial],
  ["Sign over all lags","Sign agreement over all walks",scores.baselines.walks],
  ["Sign over all lags","Scalar kernel certificates",scores.methods.global]
 ];
 $("controls").innerHTML='<div class="scroll">'+table(["Question","Rule","Correct","Wrong","Withheld"], methods.map(([label,n,r])=>[label,n,r.right,r.wrong,r.abstain]))+'</div><p>Orion prepared these cases and released the answer key after the predictions were sealed. They include equivalent representations. The cases test mathematics and cannot estimate how often a scientific mechanism is correct in nature.</p><p>Changing the internal coordinates changed the last-link result on '+scores.baselines.last.changed+' controls. The exact calculations and certificates stayed identical. A zero immediate product missed '+scores.delayed+' delayed effects.</p>';
 options($("example"),studies.map((v,i)=>[i,"Control "+(i+1)+" · "+v.input.b.length+" hidden states · "+title(v.estimate.certificate.global)]));
 $("example").onchange=example; example();
 const counts=summary.confirmed, r=summary.discrepancies, audit=summary.label_check;
 $("checks").innerHTML='<ul><li><strong>Variable names and ordering.</strong> We gave every channel a neutral label, and reversed the order within each role where possible ('+audit.permuted+' fits). All '+audit.pairs+' source–target and '+audit.routes+' route assessments remained identical. The '+audit.traces+' sets of review curves agreed to within '+fmt(audit.max_discrepancy)+'. This checks the effect calculation after binding the equations.</li><li><strong>Direct perturbations.</strong> Direct simulations at small positive doses confirmed '+counts.first_agree+' of '+t.review+' variational calculations. One remained unresolved. A separate three-dose extrapolation with the same thresholds confirmed '+counts.second_agree+' of '+t.review+'. Maximum scaled discrepancy '+fmt(r.second)+'.</li><li><strong>Nonlinear coordinates.</strong> A nonlinear transformation of all hidden states preserved all tested responses within tolerance in '+counts.transformed+' of '+t.review+' review cases. Maximum scaled difference '+fmt(r.transformed)+'.</li><li><strong>Time resolution.</strong> '+t.initial_unresolved_grid+' fits initially exceeded the grid tolerance. '+t.extra_mesh_below_tolerance+' converged on finer grids. The original counts retain all warnings.</li><li><strong>Large opposing terms.</strong> '+t.split_recovered+' decompositions lost accuracy when adding large contributions. Computing the coupled total independently recovered all '+t.stable_agreement+' within tolerance against a 72-digit sensitivity calculation. Only the sensitivity equations used extra precision. The original forecasts are unchanged.</li></ul>';
}
function example(){
 const r=studies[+$("example").value],z=r.estimate.certificate;
 $("exampleInfo").innerHTML='<pre>'+safe(["D = "+JSON.stringify(r.input.D),"b = "+JSON.stringify(r.input.b),"c = "+JSON.stringify(r.input.c),"First n moments = "+z.moments.slice(0,r.input.b.length).join(", "),"Reduced polynomial, ascending powers = "+z.polynomial.join(", ")].join("\n"))+'</pre>'+table(["Quantity","Calculated","Answer key"],[["identity","Cancellation"],["initial","Initial sign"],["global","Sign over all lags"]].map(([k,t])=>[t,safe(title(z[k])),safe(title(r.answer[k]))]))+'<p class="small">Certificate · '+safe(title(z.proof))+'</p><p>'+safe(r.answer.reason)+'</p>';
}
const colors=["#007265","#1d5d9e","#a33e25","#465f70"];
let plots=[];
function svg(titleText,sub,x,lines,zero=true) {
 const width=505,H=232,x0=74,x1=482,y0=17,y1=194;
 let lo=zero?0:Infinity,hi=zero?0:-Infinity;
 for(const v of lines){for(const z of v[1]){lo=Math.min(lo,z);hi=Math.max(hi,z);}}
 if(!(hi>lo)){lo-=.5;hi+=.5;}
 const pad=(hi-lo)*.065;
 hi+=pad;lo-=pad;
 const X=p=>x0+(p-x[0])/(x[x.length-1]-x[0])*(x1-x0),Y=p=>y1-(p-lo)/(hi-lo)*(y1-y0);
 function tick(n){
  if(Math.abs(n)<1e-9*(hi-lo))return "0";
  return Math.abs(n)>=10000 ||Math.abs(n)<.001?n.toExponential(1):String(+n.toPrecision(3));
 }
 const index=plots.length;plots.push({x,lines,X,Y,x0,x1,width});
 let content='<svg role="img" aria-label="'+safe(titleText)+'" viewBox="0 0 '+width+' '+H+'" data-plot="'+index+'">';
 for(let ii=0;ii<5;ii++){
  const a=lo+(hi-lo)*ii/4,b=x[0]+(x[x.length-1]-x[0])*ii/4;
  content+='<path stroke="#d9e2e8" d="M'+x0+' '+Y(a)+'H'+x1+' M'+X(b)+' '+y0+'V'+y1+'"/><g fill="#385668" font-size="13"><text text-anchor="end" x="'+(x0-7)+'" y="'+(Y(a)+4)+'">'+tick(a)+'</text><text text-anchor="middle" x="'+X(b)+'" y="215">'+(+b.toPrecision(4))+'</text></g>';
 }
 if(lo<=0&&hi>=0)content+='<path d="M'+x0+' '+Y(0)+'H'+x1+'" stroke="#8397a5"/>';
 lines.forEach(([n,w,c,d])=>{
  const path=Array.from(w,(v,i)=>(i===0?'M':'L')+X(x[i]).toFixed(2)+' '+Y(v).toFixed(2)).join('');
  content+='<path stroke="'+colors[c]+'" fill="none" stroke-width="2.25" stroke-linejoin="round" d="'+path+'" '+(d?'stroke-dasharray="5 3"':'')+'/>';
 });
 content+='<g id="cursor'+index+'"></g></svg>';
 return '<div class="plot"><h4>'+safe(titleText)+'</h4><p class="small">'+safe(sub)+'</p>'+content+'<div class="legend" id="legend'+index+'"></div></div>';
}
function position(){
 const i=+$("time").value;
 $("which").textContent="t = "+fmt(plots[0].x[i]);
 plots.forEach(({x,lines,X,Y},j)=>{
    const p=X(x[i]);
    $("cursor"+j).innerHTML='<path stroke="#53727f" stroke-dasharray="3 3" d="M'+p+' 17V194"/>'+lines.map(([n,w,c])=>'<circle cx="'+p+'" cy="'+Y(w[i])+'" r="4.2" fill="'+colors[c]+'" stroke="white"/>').join("");
    $("legend"+j).innerHTML=lines.map(([n,w,c,d])=>'<span><i style="border-color:'+colors[c]+';border-top-style:'+(d?'dashed':'solid')+'"></i>'+safe(n)+' <b>'+fmt(w[i])+'</b></span>').join("");
 });
}
function curveClick(ev){
 const area=ev.currentTarget,rect=area.getBoundingClientRect(),p=plots[+area.dataset.plot];
 const value=((ev.clientX-rect.left)/rect.width*p.width-p.x0)/(p.x1-p.x0);
 const t=p.x[0]+value*(p.x[p.x.length-1]-p.x[0]);
 let i=0;
 for(let j=1;j<p.x.length;j++)if(Math.abs(p.x[j]-t)<Math.abs(p.x[i]-t))i=j;
 $("time").value=i;position();
}
function show(k,s,t,i=0,j){
 $("system").value=k;systemChanged(s,t,i,j);$("explore").scrollIntoView();
}
function systemChanged(s,t,i=0,j){
 const k=pick(), g=cases[k];
 options($("model"),Object.values(g.models).sort((a,b)=>b.selected-a.selected).map(r=>[r.slot,(r.selected?"Selected · ":"Alternative · ")+r.slot]),selected(k).slot);
 options($("event"),g.events.map((e,id)=>[id,e.trajectory_id]),i);
 $("claims").innerHTML='<div class="key">Public mechanism requirement</div>'+Object.values(g.claims).map(txt=>'<blockquote>'+safe(txt.replace(/^-\s*/,""))+'</blockquote>').join("");
 modelChanged(s,t,j);
}
function modelChanged(s,t,j){
 const k=pick(),c=cases[k],f=item();
 const pairs=f.pairs.map((p,i)=>[i,c.names[p.source]+" → "+c.names[p.target]]);
 let design=where(f,s,t);if(design<0)design=where(f,c.u[0],c.y[0]);
 options($("pair"),pairs,design);
 const focusPair=f.pairs[design];c.selectedPair=[focusPair.source,focusPair.target];
 $("caseLabel").innerHTML='<h3>'+safe(names[k])+' &nbsp; · &nbsp; '+safe(f.slot)+'</h3><p class="small">Training NMSE <b>'+fmt(f.training)+'</b> &nbsp; '+(f.old.supported?grade("supported"):chip("endorsement withheld","caution"))+'</p>';
 const r=f.review, eq=r.render;
 const blocked=f.old.blocked.map(b=>safe(title(b.property))+" ("+safe(c.names[b.source])+" → "+safe(c.names[b.target])+", "+safe(title(b.status))+")");
 const why=blocked.length?"The earlier checker withheld endorsement over "+blocked.join(", ")+".":"All earlier mandatory checks passed.";
 $("decisions").innerHTML='<p><b>Earlier automatic decision.</b> '+why+'</p><p><b>Independent AI reading.</b> '+grade(r.verdict)+' &nbsp; '+safe(r.reason)+'</p><p class="small">The earlier checks are formal interpretations of the public requirement. The response calculations below ask what the fitted equations actually do. They do not change either judgment.</p>';
 const tableData=m=>'<div class="card"><b>'+safe(m.slot)+(m.selected?" · Selected":" · Alternative")+'</b><pre>'+safe([...m.review.render.equations,...m.review.render.starts].join("\n"))+'</pre></div>';
 $("equation").innerHTML='<p class="small">'+safe(eq.axes.join("  ·  "))+'</p><div class="two">'+[f,...Object.values(c.models).filter(x=>x.slot!==f.slot)].map(tableData).join("")+'</div><p class="small">Equations are rounded for display. The experiment used the saved numerical coefficients.</p>';
 $("review").innerHTML='<p class="small">'+r.limitations.map(safe).join(" ")+'</p><div class="scroll">'+table(["Calculation","Finding","Maximum scaled error"],[["Positive doses",r.first.outcome,fmt(maxerr(r.first))],["Three-dose follow-up",r.second.outcome,fmt(maxerr(r.second))],["Nonlinear coordinates",r.transformed.agrees?"agrees":"review",fmt(maxerr(r.transformed))]])+'</div>';
 $("proposals").innerHTML='<p>The earlier checker tested structural and process proposals. The extra column asks a separate question about the combined response. An optional probe does not create a new requirement.</p><div class="scroll">'+table(["Earlier proposal","Prior finding","Additional question","Analytic","On training grid"],f.companions.map(h=>{
  const q=h.effect;
  const label={via:"Internal contribution",direct:"Immediate contribution",frozen:"Output with hidden motion blocked",alignment:"Alignment of effects"};
  return [safe(title(h.kind))+'<br><small>'+safe(c.names[h.source]+" → "+c.names[h.target])+'</small>',grade(h.status),q?safe(label[q.quantity]+" · "+title(q.request)):safe(title(h.scope)),q?grade(q.analytic):"—",q?safe(title(q.grid)):"—"];
 }))+'</div><p class="small">A signed question requires a weak sign throughout and activity somewhere. The interval starts at intervention. A weak bound allows complete inactivity. For exclusivity the extra question tests zero output response when hidden motion is blocked. A zero result cannot disprove all direct wiring. Negative alignment tests opposition only. Adaptation requires additional evidence of recovery.</p>';
 pairChanged(j);
}
function maxerr(r){return r.errors?Math.max(...Object.values(r.errors)):null;}
function pairChanged(j){
 const f=item(),p=f.pairs[+$("pair").value],c=cases[pick()],n=c.names;
 const role=c.u.includes(p.source),rate=f.endpoint==="rate";
 const left=role?"Increase "+n[p.source]+" by a small constant amount after preparation. The change stays in place on top of the original schedule.":"Hold "+n[p.source]+" slightly above its fitted path. Allow hidden states to respond. This is a mathematical intervention on a measured state.";
 const target=rate?"the growth rate of "+n[p.target]:"the observed level of "+n[p.target];
 const right=rate?"The controlled effect concerns "+target+". Other measured variables follow the original fit. The hidden term is what remains if the source is restored just at the instant of measurement.":"This output is algebraic. Its level depends on a moving internal state and the current input. It cannot be clamped as a separate dynamic state.";
 $("explanations").innerHTML='<div class="card"><h4>What changed?</h4><p>'+safe(left)+'</p></div><div class="card"><h4>What is measured?</h4><p>'+safe(right)+'</p></div>';
 const stats={...p.measurements},b=p.bounds;
 let warns=[];
 if(p.decomposition){
    const d=p.decomposition;
    for(const k of ["relay","return"])stats[k]=d.stats[k];
    if(d.cancellation>1e5)warns.push("The two separated routes can be much larger than the coupled response and almost cancel. We computed their sum in 72-digit arithmetic and verified an independent calculation of the total. The plotted components are rounded and should never be summed by hand.");
 }
 if(f.held_limit?.status==="attracting")warns.push("For an input held fixed, this observation law has an attracting output level of "+fmt(f.held_limit.level)+" in the original units. The observed starting range is "+f.held_limit.start_range.map(fmt).join(" to ")+". Compensation does not require an exact return to every starting value.");
 if(!role)warns.push("The source is a measured state. The free-response experiment is defined for supplied inputs only.");
 $("warnings").innerHTML=warns.map(w=>'<p class="note">'+safe(w)+'</p>').join("");
 const labels={direct:"Direct partial",local:"Immediate hidden return",via:"Sustained hidden effect",clamped:"Controlled total",free:"Free output",frozen:"Output with hidden changes blocked",contrast:"Free minus blocked",alignment:"Blocked times difference",relay:"Directly driven internal route",return:"Routes via measured to hidden"};
 const rows=Object.keys(labels).filter(k=>stats[k]).map(k=>{
    let v=stats[k], ev=v.event_counts;
    return [labels[k],safe(title(b[k]?.bound||"—")),safe(title(v.direction)),fmt(v.min),fmt(v.max),[ev.positive,ev.negative,ev.mixed,ev.quiet].join(" / ")];
 });
 const proof=p.certificate.kernel;
 let note=proof?'<p>Internal impulse response · '+grade(proof.global)+' &nbsp; '+safe(title(proof.proof))+'</p><pre>'+safe("First moments  "+proof.moments.slice(0,Math.min(4,proof.moments.length)).join(", ")+"\nFirst nonzero order  "+(proof.order??"none"))+'</pre>':"<p>The relevant hidden derivatives vary with the trajectory. Analytic signs, where available, apply while the solution exists in the inferred region.</p>";
 $("evidence").innerHTML=note+'<div class="scroll">'+table(["Quantity","Weak bound","Grid sign","Minimum","Maximum","Schedules + / − / both / quiet"],rows)+'</div><p class="small">Ranges exclude the preparation point. Signs use two integration grids. Quiet means no change above the numerical threshold. An unknown bound means the analytic test was inconclusive. “Immediate” is the initial response per unit duration of the hidden route. Its units differ from those of a sustained response.</p>';
 draw(j);
}
function draw(j){
 plots=[];
 const f=item(),c=cases[pick()],m=+$("event").value,index=+$("pair").value;
 const e=c.events[m],p=f.pairs[index],n=c.names[p.target],
       s=f.trace.rows[index].series,base=f.trace.sizes.slice(0,m).reduce((x,y)=>x+y,0),end=base+f.trace.sizes[m];
 const x=get(e,"time"), curve=k=>get(s,k).subarray(base,end);
 const actual=get(e.targets,n),pred=get(f.predicted[m],n);
 let figures=[
    svg("Original training curve",n.replaceAll("_"," ")+" · observed units, elapsed time",x,[["Fitted",1],["Observed",3]].map(([name,i])=>[name,i===1?pred:actual,i,i===3]),false),
    svg("Controlled change in "+(f.endpoint==="rate"?"rate":"level"),"Separate the paths at each instant · scaled units",x,[["Direct",curve("direct"),3,true],["Through hidden states",curve("via"),0],["Sum",curve("clamped"),1,true]])
 ];
 if("free" in s){
    figures.push(svg("Freely evolving output","Level sensitivity · scaled units",x,[["Hidden motion blocked",curve("frozen"),3,true],["Free",curve("free"),1]]));
    if("relay" in s){
        figures.push(svg("Separate contributions","Level sensitivity · the total is calculated independently",x,[["Measured only",curve("bypass"),3,true],["Input to hidden first",curve("relay"),0],["Measured to hidden at least once",curve("return"),2,true]]));
    }else{
        figures.push(svg("Change through the internal state","Output with internal motion minus blocked output",x,[["Difference",curve("contrast"),2]]));
    }
 }else{
    figures.push(svg("Immediate hidden return","Product of local slopes · per unit duration",x,[["Immediate",curve("local"),3]]));
    figures.push(svg("Sustained hidden contribution","Rate sensitivity · scaled units",x,[["Through hidden states",curve("via"),0]]));
 }
 $("plots").innerHTML=figures.join("");
 document.querySelectorAll("[data-plot]").forEach(el=>el.onclick=curveClick);
 $("time").max=x.length-1;
 $("time").value=j??Math.round(x.length/4);
 position();
}
function start(){
 overview();
 options($("system"),keys.map(k=>[k,names[k]]));
 $("system").onchange=()=>systemChanged();
 $("model").onchange=()=>{
   const p=cases[pick()].selectedPair;
   if(p)modelChanged(p[0],p[1]);else modelChanged();
 };
 $("pair").onchange=()=>{
    const p=item().pairs[+$("pair").value];
    cases[pick()].selectedPair=[p.source,p.target];pairChanged();
 };
 $("event").onchange=()=>draw();
 $("time").oninput=position;
 const x=examples[0];
 $("system").value=x.k;systemChanged(x.source,x.target,x.index,x.focus);
 document.documentElement.dataset.ready="true";
}
try{start();}catch(error){$("error").textContent="Could not load the complete local report. "+error.message;throw error;}
