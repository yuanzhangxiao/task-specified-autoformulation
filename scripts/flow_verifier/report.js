"use strict";
const $=id=>document.getElementById(id);
function fail(error){$("error").textContent="The report could not load a record. "+(error.message||error); $("error").hidden=false;document.body.dataset.problem="yes";}
window.addEventListener("error",e=>fail(e.error||e.message));
window.addEventListener("unhandledrejection",e=>fail(e.reason));
const data=JSON.parse($("data").textContent);
$("data").remove();
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmt=(x,n=5)=>x===null||x===undefined?"—":x===0?"0":Math.abs(x)<.0001||Math.abs(x)>=1e5?x.toExponential(Math.min(n-1,3)):Number(x.toPrecision(n)).toString();
const key=k=>k?'<span class="key">'+esc(k)+'</span>':"—";
const print=x=>'<pre>'+esc(typeof x==='string'?x:JSON.stringify(x,null,2))+'</pre>';
const words=x=>String(x??"").replaceAll("_"," ");
const tagNames={consistent:"Supported",conflict:"Conflict",supported:"Supported",conflicting:"Conflict",interpretation_gap:"Reading gap",unresolved:"Open",provisional:"Provisional",all_conflict:"All conflict",bypass:"Bypass",no_fit:"No fit",unsupported:"Unsupported",stable:"Stable",open:"Open"};
function tag(k,label){
 const code=["consistent","supported","stable"].includes(k)?"good":["conflict","conflicting","all_conflict","bypass"].includes(k)?"bad":["provisional","open","unresolved"].includes(k)?"open":"";
 return '<span class="tag '+code+'">'+esc(label||tagNames[k]||words(k))+'</span>';
}
const labels={route_via:"Ordered passage",gain_via:"Two positive actions",common_loss:"Shared loss",removal_via:"Inhibitory return",exclusive_production:"Stage before every entry",accumulated_opposition:"Opposing accumulator",opposing_recovery:"Recovery due to the same state",formal_paths:"Public graph requirements",weakening:"Self-weakening",negative_path:"Inhibitory path",path:"Path",time:"Time of maximum excursion",peak:"Peak excursion",recovery:"Fraction recovered"};
const reasons={same_actor:"The same evolving quantity connects both legs.",different_actors:"The evidence uses different participants on different steps.",incomplete_counteraction:"The held-state comparison did not confirm every step.",no_identified_transfer:"No identifiable active transfer.",membership_uncertain:"A possible transfer cannot be classified.",measurement_or_matching:"Insufficient measurement contrast or matching control.",no_shared_integrator_witness:"No common integrator carrying the opposition was established.",no_resolved_signal:"The weakening effect is unresolved.",all_entries_mediated:"All identified entries pass through the required stage.",same_loss_rate:"One process supplies both losses.",activity_or_orientation:"The signs or simultaneous activity are uncertain.",no_ordered_route:"The declared graph has no route in the required order.",accumulator_opposes:"The accumulator contributes an opposing response.",same_actor_recovers:"One state contributes to recovery on every matched step.",signed_route:"An inhibitory connection was checked on the fitted graph.",no_joint_loss_witness:"A shared depletion rate could not be established.",unconfirmed_transmission:"The transmission check was inconclusive.",no_process_ledger:"The model does not identify a specific transfer."};
function table(head,rows,nums=[]){
 const make=(cols,h)=>"<tr>"+cols.map((c,i)=>"<"+h+(nums.includes(i)?' class="num"':"")+">"+c+"</"+h+">").join("")+"</tr>";
 return "<table><thead>"+make(head.map(esc),"th")+"</thead><tbody>"+rows.map(r=>make(r,"td")).join("")+"</tbody></table>";
}
function options(id,items,value){
 const box=$(id); box.replaceChildren();
 items.forEach(([k,v])=>box.add(new Option(v,String(k))));
 if(value!=null&&items.some(([k])=>String(k)===String(value)))box.value=String(value);
}
const choices=Object.fromEntries(data.conditions.map(x=>[x.pool,x]));
const rowsFor=(panel)=>data.conditions.filter(r=>r.panel===panel).sort((a,b)=>a.name.localeCompare(b.name));
const archive=rowsFor("archive"),dev=rowsFor("conditions"),linked=rowsFor("linked");
const poolName={archive:"Original",conditions:"Development",linked:"Supplementary"};
function goButton(r,name=r.title){return '<button data-pool="'+esc(r.pool)+'">'+esc(name)+'</button>';}
const stats=(a,b)=>'<div><span class="metric-name">'+esc(a)+'</span><b>'+b+'</b></div>';
const distribution=(n,d,caption)=>'<div class="meter"><span>'+esc(caption)+'</span><div class="track"><span style="width:'+(100*n/Math.max(1,d))+'%"></span></div><b>'+n+(d&&d!==1?" / "+d:"")+'</b></div>';
const blocks=new Map();
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
async function decode(encoded){
 const reader=new Blob([bytes(encoded)]).stream().pipeThrough(new DecompressionStream("gzip"));
 return await new Response(reader).json();
}
async function getBlock(id){
 if(!blocks.has(id)){
  const [detail,curves]=await Promise.all([decode(data.details[id]),decode(data.series[id])]);
  if(blocks.size>=4)blocks.delete(blocks.keys().next().value);
  blocks.set(id,{detail,curves});
 }
 return blocks.get(id);
}
function trace(p,i,j){
 const [n,y,t]=p.shape;
 if(i<0||i>=n||j<0||j>=y)throw Error("Missing trajectory");
 const q=i*y+j,off=2*q*t;
 p.dv??=new DataView(bytes(p.values).buffer);
 let code=0;
 const ans=[];
 for(let k=0;k<t;k++){
  code=(code+p.dv.getUint16(off+2*k,true))&65535;
  ans.push(p.base[q]+code*p.scale[q]);
 }
 return ans;
}
const ink="#213748",teal="#007868",rust="#bc5627",violet="#78539c";
function legend(lines){
 return lines.map(l=>'<span><i class="swatch'+(l.dash?' dashed':'')+'" style="color:'+l.color+'"></i>'+esc(l.name)+'</span>').join("");
}
function plot(lines,description,mini=false){
 const mobile=window.innerWidth<665;
 const W=mini?255:mobile?410:1040, H=mini?98:mobile?265:315;
 const L=mini?5:mobile?70:98, R=mini?5:mobile?19:33, T=mini?6:15, B=mini?5:46;
 let min=Infinity,max=-Infinity,t0=Infinity,t1=-Infinity;
 for(const l of lines){
  if(l.t.length!==l.y.length||l.t.length<2)throw Error("Incorrect plot dimensions");
  for(let i=0;i<l.y.length;i++){min=Math.min(min,l.y[i]);max=Math.max(max,l.y[i]);}
  t0=Math.min(t0,l.t[0]);t1=Math.max(t1,l.t.at(-1));
 }
 if(![min,max,t0,t1].every(Number.isFinite)||t1<=t0)throw Error("Invalid plot value or clock");
 const pad=(max-min||Math.abs(max)*.03||1)*.07;
 min-=pad;max+=pad;
 const x=v=>L+(W-R-L)*(v-t0)/(t1-t0),y=v=>T+(H-B-T)*(max-v)/(max-min);
 let html='<svg viewBox="0 0 '+W+' '+H+'" width="100%" role="img" aria-label="'+esc(description)+'"><title>'+esc(description)+'</title>';
 if(!mini){
  const digits=Math.max(4,Math.min(8,Math.ceil(Math.log10((Math.abs(max)||1)/(max-min)))+3));
  for(let i=0;i<=4;i++){
   const u=min+(max-min)*i/4,k=y(u);
   html+='<path d="M'+L+' '+k+' H'+(W-R)+'" stroke="#dae3df" stroke-width="1"/><text text-anchor="end" x="'+(L-10)+'" y="'+(k+4)+'">'+fmt(u,digits)+'</text>';
  }
  const n=mobile?4:8;
  for(let i=0;i<=n;i++){
   const t=t0+(t1-t0)*i/n;
   html+='<text x="'+x(t)+'" y="'+(H-26)+'" text-anchor="middle">'+fmt(t,4)+'</text>';
  }
  html+='<text x="'+((W+L-R)/2)+'" y="'+(H-4)+'" text-anchor="middle">Time</text>';
 }
 for(const l of lines){
  if(!l.dots){
   const path=l.y.map((v,i)=>(i?"L":"M")+x(l.t[i]).toFixed(2)+' '+y(v).toFixed(2)).join("");
   html+='<path fill="none" stroke="'+l.color+'" stroke-width="'+(mini?2:l.width||2.5)+'" stroke-linejoin="round" '+(l.dash?'stroke-dasharray="7 5"':'')+' d="'+path+'"/>';
  }else{
   const radius=mini?1.05:l.t.length>400?1.5:2;
   html+='<path stroke="'+l.color+'" opacity=".63" stroke-linecap="round" stroke-width="'+(2*radius)+'" d="'+l.y.map((v,i)=>"M"+x(l.t[i]).toFixed(2)+" "+y(v).toFixed(2)+"h.001").join("")+'"/>';
  }
 }
 return html+"</svg>";
}

const pretty=r=>r.title+" · "+r.name;
const section=(node)=>$(node).scrollIntoView({block:"start"});
function byGrade(r,grade,count){
 if(!count)return "0";
 const why=r.title+" · View the lowest training error among "+count+" "+tagNames[grade].toLowerCase()+" fits";
 return '<button data-pool="'+esc(r.pool)+'" data-grade="'+grade+'" aria-label="'+esc(why)+'" title="'+esc(why)+'">'+count+'</button>';
}
function systemList(){
 $("roster").innerHTML=table(["System","Forecast","Training NMSE","Forecast tests","Pass","Open","Conflict","Endorsed model under the full reading"],
 archive.map(r=>[goButton(r),key(r.forecast),fmt(r.forecast_nmse,6),tag(r.forecast_grade),byGrade(r,"supported",r.passed),byGrade(r,"unresolved",r.open),byGrade(r,"conflicting",r.contradicted),r.endorsement?key(r.endorsement)+(r.endorsement===r.forecast?" · same":" · separate"):tag(r.lead_grade)]),[2,4,5,6]);
 const summary=data.summary.comparison;
 $("selectorTable").innerHTML=table(["Pools","Complete readings","Supported","Provisional","All conflict","Reading gap","Forecast changes vs prior"],
 Object.entries(poolName).map(([k,v])=>{const a=summary[k],s=a.lead;return [v,a.coverage+" / "+a.pools,s.supported||0,s.provisional||0,s.all_conflict||0,s.interpretation_gap||0,a.prior_forecast_changes];}),[1,2,3,4,5,6]);
 const common=summary.conditions;
 $("swapText").innerHTML="Across the 136 conditions, both scientific rankings chose the same <strong>"+common.matching_endorsements+" supported models</strong>. Every one of the 21 provisional leads was already the numerical forecast. Forcing a change would affect eight conditions with a separate, supported alternative. On just those eight, the mean training NMSE would move from <strong>"+fmt(common.replacements.forecast_nmse)+" to "+fmt(common.replacements.lead_nmse)+"</strong>. The original chemotaxis comparison is shown separately below.";
 $("swap").innerHTML=table(["Pool","Condition","Forecast","NMSE","Scientific lead","NMSE","Difference"],
 [...archive,...dev,...linked].filter(r=>r.lead_differs).map(r=>[poolName[r.panel],goButton(r,r.name),key(r.forecast),fmt(r.forecast_nmse),key(r.lead),fmt(r.lead_nmse),fmt(r.lead_minus_forecast)]),[3,5,6]);
 const api=data.summary.interface;
 $("api").textContent="An independent recomputation from typed model records and public inputs agreed with the replay on "+api.agrees+" of "+Object.values(api).reduce((a,b)=>a+b,0)+" selected vectors and separate alternatives. Each public statement is checked against its quoted text. Numerical evidence is computed after the reading is supplied.";
 $("provenance").textContent=JSON.stringify(data.summary,null,2);
}
const groups=["Clean","Sparse","1% noise","5% noise","10% noise"];
const group=r=>r.percent?r.percent+"% noise":r.stride>1?"Sparse":"Clean";
function grid(){
 const filter=(id,item)=>!$(id).value||$(id).value===item;
 const rows=dev.filter(r=>filter("systemFilter",r.system)&&filter("statusFilter",r.lead_grade)&&filter("dataFilter",group(r)));
 $("filtered").textContent=rows.length+" conditions · "+rows.filter(r=>r.passed).length+" with a candidate passing the executable tests · "+rows.filter(r=>r.endorsement).length+" with full support.";
 $("grid").innerHTML=table(["Condition","Measurement","Forecast","NMSE","Pass / slots","Scientific lead","Full reading"],
 rows.map(r=>[goButton(r,r.name),group(r),key(r.forecast),fmt(r.forecast_nmse),r.passed+" / "+r.selectable,key(r.lead),tag(r.lead_grade)]),[3,4]);
}
function filterStudy(){
 const v=data.summary.presentation.conditions;
 $("responseCosts").innerHTML=table(["Provisional choice","Clear returns","Mean NMSE","Median peak / observed peak","Mean absolute recovery error"],
  [["prior","Before filtering"],["replacement","With required behavior"]].map(([k,title])=>{
   const a=v[k];
   return [title,a.matched+" / "+v.paired_steps,fmt(a.mean_nmse),fmt(100*a.raw_median_peak_ratio,4)+"%",fmt(a.raw_mean_absolute_fraction_error)];
  }),[1,2,3,4]);
 $("replacements").innerHTML=table(["Condition","Prior lead","Clear returns","New lead","Clear returns","New NMSE"],
  dev.filter(r=>["replaced","withheld"].includes(r.presentation)).map(r=>[
   goButton(r,r.name),key(r.lead),r.prior_reproduced+" / "+r.prior_informative,
   r.new_lead?key(r.new_lead):tag("open","Withheld"),
   r.new_lead?r.replacement_reproduced+" / "+r.replacement_informative:"—",fmt(r.new_lead_nmse)
  ]),[2,4,5]);
}
function filters(){
 options("systemFilter",[["","All nine systems"],...archive.map(r=>[r.system,r.title])]);
 options("statusFilter",[["","All outcomes"],...["supported","provisional","all_conflict","interpretation_gap"].map(s=>[s,tagNames[s]])]);
 options("dataFilter",[["","All measurements"],...groups.map(s=>[s,s])]);
 for(const id of ["systemFilter","statusFilter","dataFilter"])$(id).onchange=grid;
 grid();
}
function challenges(){
 const get=id=>data.controls.find(r=>r.id===$(id).value);
 $("example").innerHTML=["control","against"].map(id=>{
  const r=get(id),t=JSON.parse(r.input);
  const model=t.flows?t.flows.map((f,i)=>"v"+(i+1)+" = "+[f.gain,...f.factors].join(" · ")+"    →    "+f.effects.join(", ")).join("\n"):
    "Time          "+t.time.join(", ")+"\nDeparture     "+t.departure.join(", ")+"\nUncertainty   ±"+t.radius+"\nRequired      ["+t.lower+", "+t.upper+"]";
  return '<article><h3>'+esc(r.id+" · "+(labels[r.kind]||words(r.kind)))+'</h3>'+
   tag(r.final)+' <span class="caption">Expected '+esc(tagNames[r.expected]||r.expected)+'</span>'+
   print(model)+'<p>'+esc(r.explanation)+'</p><p class="caption">'+
   (r.first?"Initial finding · "+esc(tagNames[r.first]||r.first):"Follow-up control")+
   '</p><details><summary>Formal input and evidence</summary>'+print(t)+print(JSON.parse(r.evidence))+'</details></article>';
 }).join("");
}
function showChallenge(id){
 const other={x14:"x16",x16:"x14",x18:"x19",x19:"x20",x20:"x19",x26:"x25",x32:"x30"};
 $("control").value=id;$("against").value=other[id]||"x16";challenges();
}
function controlled(){
 const rows=data.controls.map(r=>[r.id,r.id+" · "+(labels[r.kind]||words(r.kind))+" · "+tagNames[r.final]]);
 for(const id of ["control","against"]){options(id,rows);$(id).onchange=challenges;}
 showChallenge("x14");
 $("calibration").innerHTML=table(["Intervals","Panels","All levels contained","Any feature missed","Any unresolved only"],
   [["point","Pointwise 95%"],["simultaneous","Simultaneous 95%"]].map(([k,v])=>{const g=data.calibration[k];
   return [v,g.n,fmt(100*(1-g.levels_outside/g.n),5)+"%",g.features_outside,g.open_only];}),[1,2,3,4]);
}
async function countDetails(){
 const v={},u={};
 for(const r of dev){

  const d=await decode(data.details[r.pool]);
  if(r.lead_grade==="provisional"){
   for(const c of d.candidates[r.lead].checks.filter(c=>c.status==="unresolved"))u[c.basis]=(u[c.basis]||0)+1;
  }
  if(!d.observations.length)continue;
  const label=group(r),a=(v[label]??=[0,0]);
  a[0]+=d.observations.filter(t=>t.established).length;
  a[1]+=d.observations.length;
 }
 $("resolution").innerHTML=groups.filter(k=>v[k]).map(k=>distribution(...v[k],k)).join("");
 const short={measurement_or_matching:"Measured response uncertain",incomplete_counteraction:"Counteraction not established",no_identified_transfer:"Unidentified transfer",no_shared_integrator_witness:"No common accumulator",no_resolved_signal:"Weakening not established"};
 $("reasons").innerHTML=Object.entries(u).sort((a,b)=>b[1]-a[1]).map(([k,n])=>distribution(n,22,short[k]||words(k))).join("")+'<p class="caption">22 findings. One candidate had two open tests.</p>';
 document.body.dataset.counted="yes";
}
let current,version=0,solvers=[];
function sidebar(){
 const {r}=current;
 $("poolNotes").textContent=r.name+" · "+r.admitted+" admitted vectors · "+r.selectable+" selectable · "+r.passed+" passing the executable tests · "+(r.covered?"complete public reading":"part of the public wording remains untested");
 $("current").textContent=r.title;
}
const indexOrder=(r,d)=>[...new Set([r.forecast,r.lead,r.endorsement,...d.equations_shown].filter(Boolean))];
function tagCandidate(r,m,k){
 return k+" · "+(k===r.forecast?"forecast · ":"")+(k===r.endorsement?"endorsed · ":k===r.lead?"initial lead · ":k===r.new_lead?"alternative · ":"")+fmt(m.loss)+" · "+(m.eligible?tagNames[m.grade]:"diagnostic");
}
async function openPool(id,scroll=false,grade=null){
 const n=++version,r=choices[id];
 if(!r)throw Error("Unknown selected pool");
 $("note").textContent="Opening fitted equations…";
 $("cohort").value=r.panel;
 options("pool",rowsFor(r.panel).map(x=>[x.pool,r.panel==="archive"?x.title:pretty(x)]),id);
 const [{detail:d,curves:z},separate]=await Promise.all([getBlock(id),solverData]);
 if(n!==version)return;
 solvers=separate.filter(s=>s.pool===id);
 current={r,d,z};
 sidebar();
 if(r.presentation==="replaced")$("poolNotes").innerHTML+='<p class="callout">Additional behavior check · '+key(r.lead)+' reproduced '+r.prior_reproduced+' of '+r.prior_informative+' clear returns. The provisional alternative '+key(r.new_lead)+' reproduced '+r.replacement_reproduced+'. The forecast and original verdict are unchanged.</p>';
 if(r.presentation==="withheld")$("poolNotes").innerHTML+='<p class="callout">After requiring every clear return, no provisional candidate remains. The forecast is shown for diagnosis.</p>';
 const slots=indexOrder(r,d);
 const selected=grade?slots.filter(k=>d.candidates[k].eligible&&d.candidates[k].grade===grade)
   .sort((a,b)=>d.candidates[a].loss-d.candidates[b].loss||a.localeCompare(b))[0]:r.forecast;
 if(!selected)throw Error("Missing eligible example");
 options("model",slots.map(k=>[k,tagCandidate(r,d.candidates[k],k)]),selected);
 options("channel",z.targets.map((k,i)=>[i,k]));
 options("event",z.events.map((k,i)=>[i,k]));
 $("note").textContent="Model selector shows "+slots.length+(slots.length===1?" fitted vector":" fitted vectors")+(r.panel==="archive"?". Diagnostics outside the eligible slots are marked.":". All other fitted vectors appear in the companion tables.");
 if(grade)$("note").textContent="Lowest training NMSE in the selected group · "+tagNames[grade]+". "+$("note").textContent;
 setupCompare();
 document.querySelectorAll("tr.chosen").forEach(x=>x.classList.remove('chosen'));
 document.querySelectorAll("button[data-pool]").forEach(b=>{if(b.dataset.pool===id)b.closest("tr").classList.add("chosen");});
 if(scroll)section("inspect");
 document.body.dataset.loaded=id;
}
function setupCompare(){
 const {r,d}=current,k=$("model").value;
 const alt=k===r.forecast?(r.endorsement||r.new_lead||r.lead):r.forecast;
 options("compare",[["","No comparison"],...indexOrder(r,d).filter(m=>m!==k).map(m=>[m,tagCandidate(r,d.candidates[m],m)])],alt&&alt!==k?alt:"");
 model();
}
function coreCurve(i,y){
 const {z}=current,k=$("model").value,a=$("compare").value;
 const lines=[
  {t:z.index.map(j=>z.time[j]),y:trace(z.recorded,i,y),name:"Observed "+z.targets[y],color:ink,dots:true},
  {t:z.time,y:trace(z.predicted[k],i,y),name:k,color:teal}
 ];
 if(a)lines.push({t:z.time,y:trace(z.predicted[a],i,y),name:a,color:rust,dash:true});
 return lines;
}
function trajectory(){
 const {r,d,z}=current,idx=+$("event").value,y=+$("channel").value,k=$("model").value;
 const list=coreCurve(idx,y);
 $("legend").innerHTML=legend(list);
 $("trajectory").innerHTML=plot(list,z.events[idx]+" · "+z.targets[y]);
 const f=d.candidates[k].features.find(x=>x.event===idx&&x.target==="y"+(y+1));
 $("dataNote").textContent=z.index.length+" measured levels · "+z.time.length+" model times · "+z.targets[y]+". Absolute errors for "+k+" on "+z.events[idx]+" in peak excursion "+fmt(f.peak_error)+", peak time "+fmt(f.time_error)+" and recovery fraction "+fmt(f.recovery_error)+".";
 $("multiples").innerHTML=z.events.map((title,i)=>'<button class="'+(i===idx?"picked":"")+'" data-event="'+i+'">'+esc(title)+plot(coreCurve(i,y),title,true)+'</button>').join("");
}

function equations(eq,header){
 const lines=eq.equations.join("\n")+"\n\n"+eq.starts.join("\n")+"\n\n"+eq.axes.join("\n");
 return key(header)+print(lines)+(eq.converted?'<details><summary>Original time and measurement units</summary>'+print(eq.converted)+'</details>':"");
}
function evidence(c){
 const e=c.evidence||{},w=e.witness||{},notes=[];
 if(c.kind==="formal_paths")notes.push(c.missing.length?"Missing public paths · "+c.missing.length:"The required public graph paths are present.");
 else notes.push(reasons[c.basis]||words(c.basis)+".");
 if(w.path)notes.push("Route "+w.path.join(" → ")+".");
 if(e.entries)for(const v of e.entries){
  notes.push("Flow "+(v.index+1)+" · "+v.donor+" → "+v.entry+" · "+words(v.result)+".");
 }
 if(e.domain_certificate?.from_zero?.length)notes.push("Boundary sign proof for zero start · "+e.domain_certificate.from_zero.join(", ")+".");
 if(e.matched)notes.push("Ordinary returns reproduced for "+e.reproduced+" of "+e.matched+" matched steps.");
 if(e.attribution)for(const [k,v] of Object.entries(e.attribution))notes.push(k+" contributed on "+v.filter(r=>r.pass).length+" of "+v.length+" steps with resolved evidence.");
 return [esc(labels[c.kind]||words(c.kind))+(c.citation?" · "+esc(c.citation):""),esc(c.role),tag(c.status),esc(notes.join(" "))];
}
function clauses(){
 const {r,d}=current;
 let lines=data.statements.filter(s=>s.task===r.task);
 $("claims").innerHTML=lines.map(s=>{
  const open=JSON.parse(s.remaining);
  return "<blockquote>"+esc(s.words)+"</blockquote><p class='small'>"+esc(s.explanation)+"</p>"+
    (open.length?'<div class="callout"><strong>Outside the formal test</strong>'+open.map(x=>"<p>"+esc(x)+"</p>").join("")+"</div>":"");
 }).join("")+'<details><summary>Public channels and formal reading</summary>'+print(JSON.parse(lines[0].channels))+print(d.program)+'</details>';
}
function model(){
 const {r,d,z}=current,k=$("model").value,m=d.candidates[k],a=$("compare").value;
 const status=k===r.endorsement?tag("supported","Endorsed"):!m.eligible?tag("","Diagnostic only"):!r.covered?tag("interpretation_gap"):k===r.lead?tag("provisional"):k===r.new_lead?tag("provisional","Provisional alternative"):m.grade==="supported"?tag("supported","Other supported fit"):tag("","No endorsement");
 $("candidate").innerHTML=stats("Fitted model",key(k)+(k===r.forecast?" · forecast":""))+stats("Training NMSE",fmt(m.loss,7))+stats("Tests",tag(m.grade))+stats("Full reading",status)+(a?stats("Other NMSE",fmt(d.candidates[a].loss,7)):"");
 $("equations").innerHTML=equations(z.equations[k],k)+(a?'<hr>'+equations(z.equations[a],a):"");
 clauses();
 const rows=[...m.checks,...m.optional];
 $("evidence").innerHTML='<h3>Evidence for '+key(k)+'</h3><div class="scroll">'+table(["Property","Role","Finding","Evidence"],rows.map(evidence))+'</div><p class="caption">Prior tests · '+tag(m.previous)+' &nbsp; Revised · '+tag(m.grade)+' &nbsp; Requiring both sets · '+tag(m.both)+(d.separate[k]?" &nbsp; Independently reproduced from fitted records.":"")+'</p>'+'<details><summary>Details of every check</summary>'+print(rows)+'</details>';
 const check=m.checks.findIndex(c=>c.kind==="opposing_recovery");
 $("attribution").hidden=!d.observations.length||check<0;
 if(!$("attribution").hidden){
   const e=m.checks[check].evidence;
   const idx=Object.values(e.attribution||{}).flatMap(v=>v.map((item,i)=>[item,i])).find(([w])=>!w.pass)?.[1]??0;
   options("step",d.observations.map((p,i)=>[i,z.events[p.on]+" against "+z.events[p.off]+" · "+(p.established?"resolved observation":"open observation")]),idx);
   const sol=solvers.filter(q=>q.slot===k&&q.index===check);
   options("precision",[["","Registered test"],...sol.map(q=>[q.actor,"Two solvers · "+q.actor])]);
   clampPlot();
 }
 trajectory();
}
function clampPlot(){
 const {r,d,z}=current,k=$("model").value,m=d.candidates[k],i=+$("step").value;
 const o=d.observations[i],f=m.returns[i];
 const check=m.checks.findIndex(c=>c.kind==="opposing_recovery");
 const e=m.checks[check].evidence;
 const fine=solvers.find(q=>q.slot===k&&q.index===check&&q.actor===$("precision").value);
 const point=fine?.points?.[i];
 const block=d.charts[k]?.find(l=>l.category==="checks"&&l.check===check);
 const chart=fine?point?.chart:block?.chart?.[i];
 let message="";
 if(chart){
   if(o.on!==chart.on||o.off!==chart.off)throw Error("Mismatched counterfactual");
   const output=+o.target.slice(1)-1;
   const measured=trace(z.recorded,o.on,output),indices=new Map(z.index.map((a,j)=>[a,j]));
   const lines=[{t:chart.time,y:chart.index.map(ix=>measured[indices.get(ix)]),dots:true,name:"Measured intervention",color:ink}];
   chart.labels.forEach((a,j)=>lines.push({t:chart.time,y:trace(chart.series,0,j),name:j===0?"Fitted control":j===1?"Intervention":a+" held to control",color:["#53698c",teal,rust,violet][j]||ink,dash:j!==1}));
   message='<div class="legend">'+legend(lines)+'</div>'+plot(lines,"Measured and fitted response with and without a held state");
   if(chart.labels.length===2)message+='<p class="caption">The held-state comparison had a numerical or domain issue, so only the two ordinary simulations are shown. Select the two-solver check if available.</p>';
 }else message+='<p class="caption">There is no usable held-state overlay for this candidate in the viewer. The numerical checks below are the original results.</p>';
 const held=Object.entries(e.attribution||{}).map(([name,test])=>{
   const b=test[i];
   return [esc(name),tag(b.pass?"supported":"open",words(b.reason)),fmt(b.absolute_benefit),fmt(b.benefit),fmt(b.adjusted_tolerance)];
 });
 if(fine&&point){
   message+='<div class="callout"><b>Separate numerical sensitivity</b><p>Supported steps for '+esc(fine.actor)+' · '+fine.points.filter(p=>p.pass).length+' / '+fine.points.length+'. Maximum scaled solver disagreement on this step · '+fmt(point.between_relative)+'. Change relative to the recorded trajectory · '+fmt(point.recorded_relative)+'. This check never changes a registered decision.</p></div>';
   if(point.rk)message+='<div class="scroll">'+table(["Integrator","Contribution","Closer to start","Closer to control","Adjusted tolerance"],[["RK4",point.rk],["DOP853",point.adaptive]].map(([a,b])=>[a,tag(b.pass?"supported":"open",words(b.reason)),fmt(b.absolute_benefit),fmt(b.benefit),fmt(b.adjusted_tolerance)]),[2,3,4])+'</div>';
 }else{
   if(held.length)message+='<div class="scroll">'+table(["Held state","Contribution","Closer to start","Closer to control","Adjusted tolerance"],held,[2,3,4])+'</div>';
   const g=e.numerics?.[i];
   if(g?.max_change){
    message+='<p class="caption">Changed-input trajectory · maximum change after refinement '+fmt(g.max_change[1])+' · original allowance '+fmt(g.allowed[1])+'.</p>';
    if(g.max_change[1]>g.allowed[1])message+='<p class="callout">The refined curve moved too far from the recorded curve to certify this step.'+($("precision").options.length>1?' Choose “Two solvers” to inspect the separate high-precision comparison.':'')+'</p>';
   }
 }
 const responses=[["Measured change",o.raw],["Ordinary fit",f.raw],["Measured minus control",o.adjusted],["Fit minus control",f.adjusted]];
 message+='<div class="scroll">'+table(["Series","Peak excursion","Time of peak","Fraction recovered","Possible fraction"],responses.map(([title,x])=>[title,fmt(x.peak),fmt(x.time),fmt(x.fraction),x.bounds?x.bounds.map(u=>fmt(u)).join(" to "):"Open"]),[1,2,3,4])+'</div><p class="caption">For this step the start is the last measured sample before the input change. The response is followed to the last measurement on its plateau. “Closer” compares the ordinary endpoint with the held-state endpoint. Positive values indicate a smaller error.</p>';
 $("clamp").innerHTML=message;
}
const solverData=decode(data.solvers);
async function init(){
 systemList();controlled();filters();filterStudy();
 $("cohort").onchange=()=>openPool(rowsFor($("cohort").value)[0].pool);
 $("pool").onchange=()=>openPool($("pool").value);
 $("model").onchange=()=>{$("note").textContent=$("note").textContent.replace(/^Lowest training NMSE.*?\. /,"");setupCompare();};
 $("compare").onchange=model;
 for(const id of ["channel","event"])$(id).onchange=trajectory;
 for(const id of ["step","precision"])$(id).onchange=clampPlot;
 document.addEventListener("click",e=>{
  const b=e.target.closest("button"); if(!b)return;
  const q=b.dataset;
  if(q.pool)openPool(q.pool,true,q.grade);
  if(q.system)openPool(archive.find(x=>x.system===q.system).pool,true);
  if(q.control){showChallenge(q.control);section("controls");}
  if(q.event!==undefined){$("event").value=q.event;trajectory();section("viewer");}
 });
 const example=archive.find(q=>q.lead_differs)||archive[0];
 await Promise.all([openPool(example.pool),countDetails()]);
 document.body.dataset.ready="true";
}
const ready=init();
ready.catch(fail);
