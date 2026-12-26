"use strict";
(() => {
const el = id => document.getElementById(id);
const data = JSON.parse(el("data").textContent);
const {systems, results} = data;
const ids = Object.keys(systems);
const policies = ["F","D","H"];
const all = ["original",...policies];
const names = {original:"Original replay",F:"Input-driven",D:"Coupled",H:"Hybrid",observed:"Observed"};
const color = {observed:"#142e3e",original:"#a86615",F:"#4f6eb1",D:"#04766b",H:"#893991"};
let arm = "H", active = null;
const safe = x => String(x).replace(/[&<>"']/g, s => ({"<":"&lt;",">":"&gt;","&":"&amp;",'"':"&quot;","'":"&#39;"}[s]));
const fmt = (v,n=5) => v==null || !Number.isFinite(v) ? "—" : v===0 ? "0" : (Math.abs(v)<10**(1-n) || Math.abs(v)>=1e4) ? v.toExponential(3) : String(+v.toFixed(n));
const signed = v => Math.abs(v)<1e-12 ? "tie" : (v>0?"+":"")+fmt(v);
const groupName = k => (k.match(/^A\d+$/)? k+" · ":"")+systems[k].title;
const title = a => '<span style="color:'+color[a]+'">'+names[a]+'</span>';
const fill = (id,list) => el(id).replaceChildren(...list.map(([k,v]) => new Option(v,k)));
function table(headers,rows){
 return '<thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody>';
}
const tr = (list,cls="") => '<tr class="'+cls+'">'+list.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
const modeText = {omitted:"Each event was predicted from a fit to the other eight. The two directions receive equal weight.",A:"Fit on the eight even positions, starting with position 0. Forecast the eight odd positions.",B:"Fit on the eight odd positions. Forecast the eight even positions.",full:"The same sixteen events fitted and evaluated each system. These errors measure reconstruction."};
function board(){
 leverage();
 const key=el("summary").value, s=results.summary[key];
 el("context").textContent=modeText[key];
 el("metrics").innerHTML=all.map(a=>'<div class="stat" style="--ink:'+color[a]+'"><p>'+names[a]+'</p><b>'+fmt(s[a].mean)+'</b><small>Mean NMSE · median '+fmt(s[a].median)+'</small></div>').join("");
 const c=s["H-D"], d=s["D-F"];
 el("comparisonText").textContent="Against input-driven memory, the coupled policy had lower error on "+d.lower+" systems, tied on "+d.ties+" and had higher error on "+d.higher+". Against the coupled policy, the hybrid had lower error on "+c.lower+", tied on "+c.ties+" and had higher error on "+c.higher+".";
 el("board").innerHTML=table(["System",...all.map(title),"Coupled − input","Hybrid − coupled"],ids.map((k,i)=>{
  const best=Math.min(...policies.map(a=>s[a].systems[k]));
  const cell=a=>'<td class="'+(a!=="original" && Math.abs(s[a].systems[k]-best)<=1e-12?"best":"")+'">'+fmt(s[a].systems[k])+'</td>';
  return '<tr class="'+(el("case").value===k?"selected":"")+'"><td><button data-id="'+i+'">'+safe(groupName(k))+'</button></td>'+all.map(cell).join("")+'<td>'+signed(d.systems[k])+'</td><td>'+signed(c.systems[k])+'</td></tr>';
 }));
 el("sensitivity").textContent="Green marks the lowest matched error. Ties use 10⁻¹² in NMSE. Weighting the seven related groups equally gives "+policies.map(a=>names[a].toLowerCase()+" "+fmt(s[a].mean_by_group)).join(", ")+". Leaving out one system at a time moves the hybrid minus coupled mean from "+fmt(c.leave_one_system[0])+" to "+fmt(c.leave_one_system[1])+".";
}
function leverage(){
 const key=el("summary").value,s=results.summary[key],gap=s["H-D"].systems;
 const largest=ids.reduce((i,j)=>Math.abs(gap[i])>Math.abs(gap[j])?i:j);
 const excluded=a=>ids.filter(k=>k!==largest).reduce((x,k)=>x+s[a].systems[k],0)/(ids.length-1);
 el("leverage").textContent=groupName(largest)+" changed the average the most. Excluding this system for sensitivity gives "+fmt(excluded("D"))+" for coupled and "+fmt(excluded("H"))+" for hybrid. The main score includes every system.";
}
function summary(){
 const s=results.summary.omitted;
 el("headline").textContent="Nine dynamical systems, 144 omitted training events and 20 fitting slots per policy per fit. Each model starts at the measured target values and then simulates the entire trajectory. No validation or test data were used.";
 const costs=results.policy_cost;
 el("costs").innerHTML=table(["Policy","Fit slots","Passed checks","Qwen slots","Qwen passed","Solver trials","CPU seconds","ODE forecasts¹","Worst NMSE¹"],
 policies.map(a=>{
   const c=costs[a];
   return tr([title(a),c.slots,c.qualified,c.qwen_slots,c.qwen_qualified,c.local+c.rollout,fmt(c.cpu,1),s[a].eligible+" / "+s[a].n,fmt(s[a].worst_event)]);
 }));
 el("footer").textContent="Training only · Public specifications and event schedules · Score record "+data.pin;
}

function current(){
 const k=el("case").value, sys=systems[k], index=+el("event").value;
 const ev=sys.events[index], t=el("target").value, mode=el("mode").value;
 const run=ev[mode], sheet=sys[run.fit];
 return {k,sys,index,ev,t,run,sheet,mode};
}
function system(k,idx=0){
 el("case").value=k;
 const sys=systems[k];
 fill("event",sys.events.map((v,i)=>[i,"#"+i+" · "+v.id]));
 el("event").value=idx;
 fill("target",sys.targets.map(t=>[t,t]));
 draw(); board();
}
function changeEvent(i){
 const n=current().sys.events.length;
 el("event").value=(i+n)%n;
 draw();
}
function chooseCase(k){
 const cohort=el("summary").value;
 el("mode").value=cohort==="full"?"full":"omitted";
 system(k,cohort==="A"?1:0);
 el("trajectories").scrollIntoView();
}
function graph(node,series,xs,format,aria,inspect=false){
 const w=Math.max(260,el("curve").getBoundingClientRect().width);
 const h=inspect?(w<560?245:330):103;
 const left=w<450?55:72, right=20, bottom=27, top=13;
 const values=series.flatMap(a=>a.values);
 let lo=Math.min(...values), hi=Math.max(...values);
 const pad=(hi-lo||Math.abs(lo)||1)*0.055;
 lo-=pad; hi+=pad;
 const xx=x=>left+(x-xs[0])*(w-left-right)/(xs.at(-1)-xs[0]);
 const yy=y=>h-bottom-(h-bottom-top)*(y-lo)/(hi-lo);
 let svg='<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="'+safe(aria)+'"><g font-size="'+(w<520?11:12)+'" fill="#52697a">';
 const nt=inspect?5:1;
 for(let j=0;j<=nt;j++){
  const y=lo+(hi-lo)*j/nt, s=yy(y);
  svg+='<path stroke="#dae4e4" d="M'+left+','+s+'H'+(w-right)+'"/><text text-anchor="end" x="'+(left-8)+'" y="'+(s+4)+'">'+safe(format(y))+'</text>';
 }
 const ticks=w<520?4:8;
 for(let i=0;i<=ticks;i++){
  const x=xs[0]+(xs.at(-1)-xs[0])*i/ticks;
  svg+='<text x="'+xx(x)+'" text-anchor="middle" y="'+(h-7)+'">'+fmt(x,3)+'</text>';
 }
 svg+='</g>';
 for(const {values:v,id,col,dash} of series){
  const path=v.map((y,i)=>(i?'L':'M')+xx(xs[i]).toFixed(2)+' '+yy(y).toFixed(2)).join('');
  svg+='<path fill="none" stroke="'+col+'" stroke-width="'+(id==="observed"?3.2:2.2)+'" stroke-linejoin="round" stroke-dasharray="'+dash+'" d="'+path+'"/>';
  if(id==="observed"){
   const stride=Math.max(1,Math.round(xs.length/(w<520?16:29)));
   for(let i=0;i<xs.length;i+=stride) svg+='<circle cx="'+xx(xs[i])+'" cy="'+yy(v[i])+'" r="2.6" stroke="'+col+'" fill="#fff" stroke-width="1.35"/>';
  }
 }
 if(inspect) svg+='<path id="guide" stroke="#70908a" stroke-dasharray="3 3" d="M0,'+top+'V'+(h-bottom)+'"/>';
 node.innerHTML=svg+'</svg>';
 if(inspect){
  function at(i){
   el("guide").setAttribute("transform","translate("+xx(xs[i])+" 0)");
   el("readout").innerHTML='<b>Time '+fmt(xs[i])+'</b>'+series.map(s=>'<span>'+title(s.id)+' '+fmt(s.values[i])+'</span>').join("");
  }
  node.onpointermove=e=>{
   const rect=node.getBoundingClientRect();
   const x=xs[0]+((e.clientX-rect.x)*w/rect.width-left)*(xs.at(-1)-xs[0])/(w-left-right);
   const i=xs.reduce((best,v,j)=>Math.abs(v-x)<Math.abs(xs[best]-x)?j:best,0);
   at(i);
  };
  at(Math.floor(xs.length/2));
 }
}

function charts(){
 const {ev,t,run}=current(), ts=ev.time;
 const lines=[{id:"observed",values:ev.observed[t],col:color.observed,dash:""}];
 for(const a of all){
  if(el("on-"+a).checked) lines.push({id:a,values:run.curves[a][t],col:color[a],dash:{original:"3 4",F:"7 4",D:"",H:"13 3"}[a]});
 }
 graph(el("curve"),lines,ts,x=>fmt(x,4),t+" against time",true);
 const traces=Object.entries(ev.inputs).map(([id,v],i)=>{
  const low=Math.min(...v), high=Math.max(...v);
  return {id,col:["#235270","#ad4c3b","#7e749c","#187752"][i%4],values:v.map(x=>(x-low)/(high-low||1)),dash:i%2?"6 3":"",low,high};
 });
 const target=el("force");
 if(traces.length){
   graph(target,traces,ts,()=>"", "Supplied signals against time");
   target.insertAdjacentHTML("beforeend",'<div class="line">'+traces.map(s=>'<small style="color:'+s.col+'">'+safe(s.id)+' · '+(s.high===s.low?"fixed at "+fmt(s.low):fmt(s.low)+" to "+fmt(s.high))+'</small>').join("")+'</div>');
 }else target.replaceChildren();
}
function draw(){
 const {k,sys,index,ev,t,run,mode}=current();
 const label=a=>!a.scientific_eligible?"Numerical only":a.fallback?"Backup ODE":"ODE";
 el("title").textContent=groupName(k);
 differences(sys);
 el("plotTitle").textContent=t+" over time";
 el("fitTag").textContent=mode==="omitted"?"Fit "+run.fit+" · Forecast from eight other events":"Reconstruction · All 16 events in fitting";
 el("route").textContent="Row "+index+" · "+ev.id+" · "+ev.time.length+" samples including the measured start";
 el("rowScores").innerHTML=table(["Policy","Source", "Returned", "Target NMSE", "Event NMSE"],all.map(a=>{
   const o=run.scores[a];
   const src=o.origin==="qwen"?"Qwen "+o.method:o.method;
   return tr([title(a),safe(src),safe(label(o)),fmt(o.targets[t]),fmt(o.nmse)]);
 }));
 el("eventTable").innerHTML=table(["Row","Fit",...all.map(title)],sys.events.map((e,i)=>{
   const row=e[mode];
   return tr(['<button data-event="'+i+'">#'+i+' · '+safe(e.id)+'</button>',row.fit,...all.map(a=>fmt(row.scores[a].nmse)+(row.scores[a].scientific_eligible?"":" *"))],i===index?"selected":"");
 }));
 charts();
 active=null;
 inspectModel();
}
function differences(sys){
 const {contrasts,starts,sustained}=sys.behavior;
 const rows=[];
 let unknown=0;
 for(const [k,e] of Object.entries(contrasts.H)){
  if(!e.observed){unknown++;continue;}
  for(let t=0;t<e.times.length;t++){
   rows.push(tr([safe(e.target),e.indices.join(" − "),fmt(e.times[t]),fmt(e.observed[t]),...all.map(a=>fmt(contrasts[a][k]?.response?.predicted?.[t]))]));
  }
 }
 let html='<h3>Largest measured contrasts per requirement</h3><div class="scroller"><table>'+table(["Output","Rows","Time","Measured",...all.map(title)],rows)+'</table></div>';
 if(unknown) html+='<p class="muted">'+unknown+' requirement(s) had no suitable comparison.</p>';
 if(starts.length){
  html+='<h3>One target started at a different level</h3><div class="scroller"><table>'+
   table(["Start → outcome","Rows","Time","Measured",...all.map(title)],starts.map(e=>tr([safe(e.source+" → "+e.target),e.pair.join(" − "),fmt(e.time),fmt(e.observed),...all.map(a=>fmt(e[a]))])))+'</table></div>';
 }
 if(sustained.length){
   const peak=v=>fmt(v.height,4)+" → "+fmt(v.tail,4);
   html+='<h3>Excursion → final deviation under sustained input</h3><p class="muted">Subtract the level just before the change. A return toward zero after a real excursion supports compensation.</p><div class="scroller"><table>'+
    table(["Row","Output","Window","Measured",...all.map(title)],sustained.map(e=>tr([e.event,safe(e.target),fmt(e.onset)+"–"+fmt(e.last),peak(e.observed),...all.map(a=>peak(e[a]))])))+'</table></div>';
 }
 el("behavior").innerHTML=html;
}
function math(t){
 if(!t) return '<p class="muted">No fitted system of equations is available for this slot.</p>';
 return '<pre id="math">'+safe([t.axes,t.equations,t.starts].map(b=>b.join("\n")).join("\n\n"))+'</pre>'+
  (t.converted?'<details open><summary>Same equations in original time and measured units</summary><pre>'+safe(t.converted)+'</pre><small>Like terms are combined. The hidden scale is a convention. Rescaling preserves every measured trajectory.</small></details>':"")+
  (t.roles.length?'<div class="pieces">'+t.roles.map(safe).join("<br>")+'</div>':"")+
  (t.hypothesis?'<div class="block"><b>Qwen’s proposed interpretation</b><br>'+safe(t.hypothesis)+'</div><small>The equations determine the actual effects. A name alone cannot establish this interpretation.</small>':"");
}
function evidence(r){
 if(!r) return '<p>No qualified fitted graph to inspect.</p>';
 let html='<p>States driven by a simulated target &nbsp; <b>'+safe(r.target_driven.join(", ")||"none")+'</b><br>Links between hidden states &nbsp; <b>'+safe(r.hidden_links.map(p=>p.join(" → ")).join(", ")||"none")+'</b></p>';
 for(const p of r.paths){
  html+='<div class="block"><b>'+safe(p.from+" → "+p.to)+'</b>';
  for(const [key,descr] of [["relay","Via a hidden state"],["feedback","Return to the target"],["bypass","Avoiding all hidden states"]]){
   if(p[key].length)html+='<br>'+descr+' &nbsp; '+safe(p[key].map(v=>v.join(" → ")).join(", "));
  }
  html+='</div>';
 }
 const cycles=Object.values(r.loops).flat();
 if(cycles.length) html+='<div class="block"><b>Feedback signs</b><br>'+cycles.map(l=>safe(l.path.join(" → ")+"  ("+l.product+")")).join("<br>")+'</div>';
 if(r.paths.some(p=>p.relay.length && p.bypass.length)) html+='<p class="warn">A path remains after removing all hidden states. Any requirement that this effect pass exclusively through an intermediate would fail.</p>';
 html+='<h3>Qwen’s reading of the public text</h3>';
 for(const c of r.claims){
   const label=c.kind==="hidden_relay" && c.status==="consistent"?"relay present · exclusivity unchecked":c.status;
   html+='<div class="block"><b class="'+(c.status==="conflict"?"warn":c.status==="consistent"?"good":"")+'">'+safe(label)+'</b> · '+
    safe(c.kind.replaceAll("_"," ")+" · "+c.source+" → "+c.target)+'<br>“'+safe(c.quote)+'”<br><small>'+c.seeds.length+' of 3 readings'+(c.reason?' · '+safe(c.reason):"")+'</small></div>';
 }
 if(!r.claims.length)html+='<p class="muted">No quoted claim met the agreement rule. This leaves the prose unassessed.</p>';
 html+='<p class="muted">Only the displayed claims were checked. A relay can coexist with a direct route. Signs are partial derivatives on sampled fitting states. Feedback need not be an upstream relay.</p>';
 html+='<details><summary>Fitted partial derivatives</summary><div class="scroller"><table>'+
 table(["Effect on a rate","Sign","Min","Max"],r.arrows.map(e=>tr([safe(e.source+" → "+e.target),e.active?safe(e.sign):"inactive",fmt(e.min),fmt(e.max)])))+
 '</table></div></details>';
 return html;
}
function inspectModel(){
 const {k,sys,run,sheet}=current(), selected=sheet.arms[arm].primary;
 const key=active||selected, rec=sheet.list[key];
 const desc=t=>t.origin==="qwen"?"Qwen "+t.name:t.name.replaceAll("_"," ");
 el("equationHeading").textContent=groupName(k)+" · "+(run.fit==="full"?"Full training":"Fit "+run.fit);
 el("switch").innerHTML=policies.map(a=>'<button data-arm="'+a+'" aria-pressed="'+(a===arm)+'">'+names[a]+'</button>').join("")+
 (key!==selected?'<button data-arm="'+arm+'">Return to selected model</button>':"");
 el("which").textContent="Selected "+selected+" · "+desc(sheet.list[selected])+". "+(key===selected?"": "Inspecting alternative "+key+". Curves above still show the selected model. ")+
 (run.scores[arm].fallback?"The selected equations failed for this event. The plot shows the backup.":"");
 el("mathArea").previousElementSibling.textContent=(key===selected?"Selected model":"Alternative")+" · "+desc(rec);
 el("mathArea").innerHTML=math(rec.text);
 el("fitInfo").textContent="Fitting NMSE "+fmt(rec.loss,7)+" · "+(rec.issues.length?rec.issues.join(", "):"Passed the numerical and graph checks.")+" Coefficients displayed to seven significant digits.";
 el("evidence").innerHTML=evidence(rec.graph);
 el("source").textContent=sys.text;
 el("earlier").textContent=sys.historic.join("\n");
 const p=sheet.arms.D.primary, q=sheet.arms.H.primary;
 const changed=sheet.order.D.filter(i=>!sheet.order.H.includes(i));
 const excluded=changed.includes(p);
 const identity=p===q?"Both chose the same model.":q.startsWith("q")?"The hybrid chose a Qwen proposal.":"Both chose deterministic models.";
 el("slotEffect").textContent="The hybrid gave "+changed.length+" of 20 slots to Qwen. "+(excluded?"That displaced "+p+", the coupled policy’s selection. ":"The coupled choice was available to both. ")+identity;
 const inBand=sheet.arms[arm].in_band;
 if(inBand && inBand!==selected){
   el("evidence").insertAdjacentHTML("beforeend",'<div class="callout">Another in-band model has stronger support for the quoted claims. The selection stayed fixed.<p><button data-pick="'+safe(inBand)+'">Inspect '+safe(inBand)+'</button></p></div>');
 }
 el("answers").innerHTML=sheet.nominations.map(o=>{
   const key="q"+o.seed, starts=sheet.order.H.filter(id=>id.startsWith(key+"-"));
   const text=starts.map(id=>{
     const option=sheet.list[id];
     return '<button data-pick="'+safe(id)+'">'+safe(id)+(id===sheet.arms.H.primary?" · selected":"")+" · "+(option.issues.length?"failed":fmt(option.loss))+'</button>';
   }).join(" ");
   return '<div class="block"><b>Seed '+safe(o.seed)+' · '+safe(o.status)+'</b> '+safe(o.reason||"")+
     (o.displaced?' · replaces '+safe(o.displaced.join(" and ")):"")+'<br>'+safe(o.hypothesis||"No readable sketch.")+
     '<div class="muted">'+safe((o.hidden||[]).map((h,i)=>"z"+(i+1)+" as "+h.role).join(" · "))+'</div>'+text+'</div>';
 }).join("")+'<small>Losses use this assignment’s fitting rows. Select a fitted start to inspect its equations. A graph can pass the formal test even when it misses a requirement in the prose.</small>';
 el("options").innerHTML='<div class="scroller"><table>'+table(["Slot","Model","Fit NMSE","Checks","Trials"],sheet.order[arm].map(id=>{
   const v=sheet.list[id], issues=v.issues;
   return tr(['<button data-pick="'+safe(id)+'">'+safe(id)+'</button>',safe(desc(v)),fmt(v.loss),issues.length?safe(issues.join(", ")):id===selected?"Selected":sheet.arms[arm].band.includes(id)?"Within tolerance":"Passed",v.work.local+v.work.rollout],key===id?"selected":"");
 }))+'</table></div><small>The common parent is retained within the tolerance whenever eligible. A start that fails a check consumes its slot.</small>';
}

function notes(){
 const c=results.policy_cost;
 const n=Object.values(systems).flatMap(z=>z.full.nominations);
 const count=key=>n.filter(v=>v.status===key).length;
 const picked=Object.values(systems).filter(s=>s.full.arms.H.primary.startsWith("q"));
 const winners=picked.map(s=>s.title).join(" and ");
 const controls=policies.map(a=>systemsArray(a)).join(" · ");
 function systemsArray(a){
   const k=Object.values(systems).filter(v=>v.full.list[v.full.arms[a].primary].graph?.target_driven.length).length;
   return names[a]+" "+k+" / "+ids.length;
 }
 el("note").innerHTML='<p>¹ Counts refer to omitted events with an eligible ODE. The worst event includes fallbacks. All means include all events. An asterisk in the event table marks a numerical-only result. The original replay corrects the earlier export and uses its original computation budget.</p>'+
 '<p><b>Matched fitting.</b> Each policy receives one existing parent and 20 slots per assignment. Input-driven memory uses ten deterministic graphs at two starts each. The coupled policy retains four of the graphs and adds six that can use the current simulated targets or other latent states. The hybrid retains its first 12 slots and can exchange the other eight for up to four Qwen graphs, each with two starts. Unused invitations retain their deterministic slot.</p>'+
 '<p>A slot allows up to 36 trial points plus three checks. Identical jobs were reused, requiring '+c.distinct.slots+' distinct fits. The CPU seconds shown charge reused work to each policy. Passing candidates within the larger of 0.0001 NMSE and 5% of the best fitting loss qualify for the simplicity comparison. An eligible parent in that band takes precedence. The fitted system uses only initial targets and permitted inputs at forecast time.</p>'+
 '<p><b>Qwen3.8-27B.</b> '+data.calls+' calls consumed '+data.tokens.toLocaleString("en-US")+' reported tokens and '+fmt(data.seconds,1)+' seconds of generation time outside the fitting budget. Of '+n.length+' proposed graphs, '+count("invited")+' reached fitting, '+count("rejected")+' were rejected and '+count("duplicate")+' were duplicates. The full-data hybrid selected Qwen graphs on '+safe(winners)+'. Three other calls per system read the text. A claim needed two votes and exact quoted evidence. Claims did not affect ranking.</p>'+
 '<p><b>Full fits with a target driving a hidden rate.</b> '+safe(controls)+'. No external measurements of targets were supplied after initialization.</p>'+
 '<p><b>Scores.</b> For each target, average the squared error after the measured start and divide by the target variance across the fitting events including starts. Average targets, events and then systems equally. The sensitivity calculation first pairs A1 with A5 and A2 with A4, giving seven groups. This is a training-only revision on known problems. The graph language and optimizer are bounded. Low error cannot establish a physical interpretation.</p>';
}
el("legend").innerHTML=title("observed")+" · points"+all.map(a=>'<label style="color:'+color[a]+'"><input type="checkbox" checked id="on-'+a+'" style="accent-color:'+color[a]+'">'+names[a]+'</label>').join("");
el("legend").onchange=charts;
el("summary").onchange=board;
el("case").onchange=()=>system(el("case").value);
for(const id of ["event","target","mode"]) el(id).onchange=draw;
el("prev").onclick=()=>changeEvent(current().index-1);
el("next").onclick=()=>changeEvent(current().index+1);
document.addEventListener("click",e=>{
 const b=e.target.closest("button");
 if(!b) return;
 if(b.dataset.id!=null)chooseCase(ids[+b.dataset.id]);
 if(b.dataset.arm){arm=b.dataset.arm;active=null;inspectModel();}
 if(b.dataset.pick){
  active=b.dataset.pick;
  if(active.startsWith("q"))arm="H";
  inspectModel();el("model").scrollIntoView();
 }
 if(b.dataset.event!=null){changeEvent(+b.dataset.event);el("trajectories").scrollIntoView();}
});
fill("case",ids.map(k=>[k,groupName(k)]));
summary();notes();
function extreme(sign){
 const rows=ids.flatMap(k=>systems[k].events.map((ev,i)=>({k,i,v:sign*(ev.omitted.scores.D.nmse-ev.omitted.scores.H.nmse)})));
 const {k,i}=rows.reduce((best,r)=>r.v>best.v?r:best);
 arm="H";el("mode").value="omitted";
 system(k,i);
}
el("improve").onclick=()=>extreme(1);
el("regress").onclick=()=>extreme(-1);
extreme(1);
window.addEventListener("resize",charts);
})();
