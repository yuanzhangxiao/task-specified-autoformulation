const $=id=>document.getElementById(id), data=JSON.parse($('dataset').textContent);
const names=data.titles, tasks=Object.keys(names).sort();
const panels={joint:'Earlier pool',small:'Smaller pool',current:'Current pool'};
const arms={keep:'Keep',refit:'Refit only',static:'Fixed edits',feedback:'Adaptive',guard:'Guarded †',original:'Original checks',refined:'Refined checks'};
const groups={all:'All interventions',operational:'Selected parents',best_conflicting:'Best conflicting parents',best_unresolved:'Best unresolved parents',missing_route:'Distinct missing routes'};
const types={formal_paths:'Formal constraints',weakening:'Self-weakening',negative_path:'Negative influence',route_via:'Ordered route',gain_via:'Positive relay',removal_via:'Inhibitory relay',accumulated_opposition:'Accumulation and opposition',common_loss:'Shared loss',exclusive_production:'Mediated production only',opposing_recovery:'Opposing response and recovery'};
const grade={supported:'Supported',consistent:'Supported',unresolved:'Unresolved',conflict:'Conflict',conflicting:'Conflict'};
const methods=p=>p==='current'?['original','refined']:['keep','refit','static','feedback','guard'];
const title=k=>k.startsWith('A')?k+' · '+names[k]:names[k];
const show=(where,html)=>{$(where).innerHTML=html};
const esc=x=>String(x??'').replace(/[&<>"']/g,k=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[k]));
const fmt=(x,d=5)=> x==null?'–':(x===0?'0':(Math.abs(x)<0.0001||Math.abs(x)>=1e5?x.toExponential(Math.max(1,d-3)):String(+x.toPrecision(d))));
const sum=(a,f=x=>x)=>a.reduce((s,r)=>s+f(r),0);
const avg=a=>sum(a)/a.length;
const ratio=(v,m)=>String(v)+'/'+m;
const plain=s=>String(s||'').replaceAll('_',' ');
function options(to, list, key){
  const a=$(to);
  a.replaceChildren(...list.map(([k,v])=>new Option(v,k)));
  if(key!=null && list.some(([k])=>String(k)===String(key)))a.value=String(key);
}
function table(head,rows){
  return '<table><thead><tr>'+head.map(k=>'<th scope="col">'+esc(k)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
const mk=(p,m,kind='forecast')=>p+'/'+m+'/'+kind;
const nameOf=k=>arms[k.split('/')[1]]+(k.endsWith('alternative')?' · separate alternative':'');
const verdict=x=>'<span class="swatch '+esc(x)+'">'+esc(grade[x]||x)+'</span>';
const cohort=(p,m)=>data.summary.find(r=>r.panel===p&&r.method===m);
const score=(s,key)=>data.models.find(x=>x.system===s&&mk(x.panel,x.method,x.role)===key);
const metrics=(s,m,p='joint')=>score(s,mk(p,m)).validation;
const card=(n,head,text)=>'<div><strong>'+n+'</strong><b>'+head+'</b><p>'+text+'</p></div>';
const poolText={
 joint:'The earlier pool contains 662 selectable vectors across nine systems. It includes earlier LLM proposals and deterministic joint models with refits. Four selected forecasts triggered construction. Each fitting method received 80 starts. The later process extensions were withheld.',
 small:'The smaller pool starts from ten templates with two starts per system. It contains 168 eligible fits out of 180 attempts. Five selected forecasts triggered construction, giving each fitting method 100 starts. This is a repeated analysis of the same tasks.',
 current:'The strongest archived pool contains 760 selectable vectors. Only one primary check remained unresolved. Repeating its intervention test with a finer integration grid and a second solver resolved the numerical disagreement at fixed coefficients. All forecast trajectories stayed identical. No new graph needed a fit here.'
};
function setup(){
 const keep=cohort("joint","keep"), fixed=cohort("joint","static"), adapt=cohort("joint","feedback"), full=cohort("current","refined");
 const agreement=tasks.filter(s=>score(s,mk("joint","static")).fit===score(s,mk("joint","feedback")).fit).length;
 const delta=tasks.map(s=>[s,metrics(s,"keep")-metrics(s,"feedback")]).sort((a,b)=>b[1]-a[1]);
 const [last,portion]=delta[0], total=sum(delta,r=>r[1]);
 const other=m=>avg(tasks.filter(s=>s!==last).map(s=>metrics(s,m)));
 $("takeaway").textContent="Editing equations repaired failed checks that additional fitting could not resolve. The adaptive and fixed searches selected the same fitted model on "+agreement+" of "+tasks.length+" systems in the earlier pool. Both searches used the scientific requirements.";
 show("headline",card(keep.supported+' → '+adapt.supported+' / '+adapt.systems,'Passed the executable checks','Earlier pool with adaptive edits. Refitting alone reached '+ratio(cohort('joint','refit').supported,adapt.systems)+' and fixed edits reached '+ratio(fixed.supported,fixed.systems)+'.')+
 card(fmt(keep.mean_validation,4)+' → '+fmt(adapt.mean_validation,4),'Mean validation NMSE','Fixed edits scored '+fmt(fixed.mean_validation,4)+'. The existing full pool scored '+fmt(full.mean_validation,4)+' with unchanged forecasts.')+
 card(ratio(adapt.endorsed,adapt.systems),'Fully supported formal readings','Seven readings still require a scientific interpretation or property that the verifier cannot establish.'));
 const concentration=total>0?esc(names[last])+' contributed '+Math.round(100*portion/total)+'% of the reduction in mean error.':'The largest individual reduction was on '+esc(names[last])+'.';
 show("scope",'<strong>'+concentration+'</strong> On the other eight systems the mean changed from '+fmt(other('keep'),4)+' to '+fmt(other('feedback'),4)+'. The nine-system median went from '+fmt(keep.median_validation,4)+' to '+fmt(adapt.median_validation,4)+'. This comparison measures performance on familiar development tasks.');
 if(data.prior)replication();
 const lost=data.lost;
 $("returnLosses").textContent="Across refitting, fixed edits and adaptive edits, "+lost.count+" otherwise retained starts lost at least one previously matched response direction. Of those, "+lost.passing+" passed all executable checks and "+lost.competitive+" also met the starting parent's accuracy tolerance.";
 options("task",tasks.map(s=>[s,title(s)]),last);
 options("pool",Object.entries(panels));
 options("sample",Object.entries(panels).filter(([k])=>k!=='current'));
 options("arm",methods("joint").slice(1).map(x=>[x,arms[x]]),'feedback');
 renderPanel("joint");
 modelMenu();groupMenu();resources();
}
function replication(){
 const prior=data.prior, audit=prior.audit, counts=audit.menus.counts;
 $("version").textContent=" / Corrected ranking · exploratory";
 $("replication").hidden=false;
 $("contrast").textContent="The first comparison treated "+counts.changed+" missing regression errors as measured zeros. We kept all "+counts.entries.toLocaleString('en-US')+" entries in "+counts.menus+" menus and placed unmeasured proposals after measured ones within each group. The "+audit.fits.identical.toLocaleString('en-US')+" numerical fits common to both versions agreed exactly. Each row refers to a nine-system pool.";
 const rows=data.summary.filter(r=>["static","feedback","guard"].includes(r.method));
 show("previous",table(["Pool and method","Checks before","Checks after","Mean NMSE before","Mean NMSE after","Changed NMSE"],rows.map(r=>{
   const a=prior.summary.find(q=>q.panel===r.panel&&q.method===r.method);
   const changed=prior.models.filter(v=>v.panel===r.panel&&v.method===r.method&&v.validation!==metrics(v.system,r.method,r.panel)).map(v=>esc(names[v.system]));
   return [panels[r.panel]+' · '+arms[r.method],ratio(a.supported,a.systems),ratio(r.supported,r.systems),fmt(a.mean_validation),fmt(r.mean_validation),changed.join(', ')||'None'];
 })));
}
function renderPanel(panel){
 show("panels",Object.entries(panels).map(([k,v])=>'<button data-panel="'+k+'" aria-pressed="'+(panel===k)+'">'+v+'</button>').join(''));
 $("panels").querySelectorAll("button").forEach(b=>b.onclick=()=>{renderPanel(b.dataset.panel);$('pool').value=b.dataset.panel;modelMenu()});
 $("panelInfo").textContent=poolText[panel];
 const why={
   joint:'<strong>What changed between the searches?</strong> The fixed search ranks all ten proposals from the requirements and training evidence. Adaptive search also uses the failed findings and first five pairs of fits. The guarded rule requires competitive progress before reallocating slots. We introduced it after seeing an adaptive training failure in the first study.',
   small:'<strong>How can a forecast differ from the passing alternative?</strong> On a partial reading the forecast selector can prefer a simpler fit in the accuracy band. The best model passing the available checks is reported separately. Only forecasts count in the means.',
   current:'<strong>Why a grade changed without a new fit.</strong> The chemotaxis model already reproduced the required return direction in all twelve training comparisons. The numerical attribution of one return to the hidden state was unreliable. Two higher-accuracy integrations agreed at the same coefficients across all twelve comparisons.'
 };
 show("why",why[panel]);
 const ms=methods(panel);
 show("outcomes",table(['Search','Executable','Any pass','Full reading','Train mean','Validation mean','Validation median','Highest system'],
   ms.map(m=>{
     const v=cohort(panel,m), a=data.decisions.filter(c=>c.method===m&&c.panel===panel&&c.supported_any).length;
     return ['<strong>'+arms[m]+'</strong>',ratio(v.supported,v.systems),ratio(a,v.systems),ratio(v.endorsed,v.systems),fmt(v.mean_train),fmt(v.mean_validation),fmt(v.median_validation),fmt(v.worst_system)];
   })));
 show('systems',table(['Validation NMSE',...ms.map(m=>arms[m])],tasks.map(s=>[
   '<button class="link" data-system="'+esc(s)+'">'+esc(title(s))+'</button>',
   ...ms.map(m=>{const r=score(s,mk(panel,m));return fmt(r.validation)+' <i aria-label="'+grade[r.grade]+'" title="'+grade[r.grade]+'" class="'+r.grade+'"></i>'})])));
 $("systems").querySelectorAll('button').forEach(b=>b.onclick=()=>{ $("task").value=b.dataset.system;$("pool").value=panel;modelMenu();$("curves").scrollIntoView() });
 compareEvents(panel);
}
function compareEvents(panel){
 const [base,chosen]=(panel==="current"?["original","refined"]:["keep","feedback"]).map(m=>mk(panel,m));
 const events=tasks.flatMap(s=>{
   const v=data.tasks[s].validation;
   const loss=(k,i)=>avg(Object.values(v.nmse[k][i]));
   return v.observed.map((r,i)=>{
     const old=loss(base,i), value=loss(chosen,i);
     return {s,i,id:r.trajectory_id,old,value,delta:value-old};
   });
 });
 const worse=events.filter(r=>r.delta>0).sort((a,b)=>b.delta-a.delta);
 const better=events.filter(r=>r.delta<0).sort((a,b)=>a.delta-b.delta);
 const jump=(text,v)=>'<button type="button" class="link" data-event="'+v.i+'" data-task="'+esc(v.s)+'">'+text+' · '+esc(title(v.s))+' · '+esc(v.id)+'</button> '+fmt(v.old)+' → '+fmt(v.value);
 const n=events.length;
 const links=[worse.length?jump("Largest increase",worse[0]):"",better.length?jump("Largest decrease",better[0]):""].filter(Boolean);
 show('eventsCompared','<strong>'+esc(nameOf(chosen))+' across '+n+' validation trajectories</strong> compared with the starting forecast. NMSE fell on '+better.length+', rose on '+worse.length+' and stayed unchanged on '+(n-better.length-worse.length)+'. These are repeated events within the same '+tasks.length+' systems. The counts include small numerical differences.'+
   (links.length?'<p>'+links.join('<br>')+'</p>':''));
 $("eventsCompared").querySelectorAll("button").forEach(b=>b.onclick=()=>{
   $("task").value=b.dataset.task;
   $("pool").value=panel;
   $("split").value="validation";
   $("display").value="level";
   modelMenu();
   $("method").value=chosen;
   $("event").value=b.dataset.event;
   repaint();
   $("curves").scrollIntoView();
 });
}
function modelMenu(){
  const s=$("task").value, p=$("pool").value, task=data.tasks[s];
  const opts=methods(p).flatMap(m=>["forecast","alternative"].map(r=>mk(p,m,r))).filter(k=>task.policies[k]&&k!==mk(p,methods(p)[0]));
 const prior=$("method").value; const initial=mk(p,p==="current"?"refined":"feedback");
  options("method",opts.map(k=>[k,nameOf(k)]), opts.includes(prior)?prior:initial);
  eventMenu();
}
function selection(){
 const s=$("task").value, p=$("pool").value, base=mk(p,methods(p)[0]), chosen=$("method").value;
 const t=data.tasks[s], split=$("split").value, v=t[split], index=+$("event").value;
 const slot=k=>split==="validation"?k:t.policies[k].fit;
 const series=k=>v.curves[split==="validation"?v.series[k]:slot(k)][index];
 const error=k=>v.nmse[slot(k)][index];
 return {s,p,base,chosen,t,split,v,index,slot,series,error};
}
function eventMenu(){
  const {v,split}=selection();
  const old=$("event").value;
  options("event",v.observed.map((z,j)=>[j,z.trajectory_id]),$("event").dataset.where===split?old:0);
  $("event").dataset.where=split;
  repaint();
}
function repaint(){
 const {s,p,base,chosen,t,v,split,slot,index}=selection();
 const a=score(s,base), b=score(s,chosen), c=t.policies[chosen], forecast=chosen.endsWith('/forecast');
 const aux=!forecast?'This is the separate supported alternative. It was excluded from the headline means.':'';
 const active=split==='validation'? 'Validation':'Training';
 show("focus",'<h3>'+esc(title(s))+' · '+esc(nameOf(chosen))+'</h3><p><strong>'+active+' NMSE '+fmt(a[split])+' → '+fmt(b[split])+'</strong> over all '+v.observed.length+' events. '+(c.fit===t.policies[base].fit?'These two choices have identical equations and coefficients. ':'')+aux+'</p>');
 show("chips",v.observed.map((event,i)=>'<button data-i="'+i+'" aria-pressed="'+(i===index)+'" title="'+esc(event.trajectory_id)+' · '+fmt(avg(Object.values(v.nmse[slot(chosen)][i])))+'">'+(i+1)+' &nbsp; '+fmt(avg(Object.values(v.nmse[slot(chosen)][i])),3)+'</button>').join(''));
 $("chips").querySelectorAll('button').forEach(b=>b.onclick=()=>{$("event").value=b.dataset.i;repaint()});
 draw();
 show("pair",'<div class="pair">'+fitPanel(t,base,"Starting forecast")+fitPanel(t,chosen,nameOf(chosen))+'</div>');
 const notes=Object.values(t.requirements);
 const remaining=notes.flatMap(q=>q.remaining);
 show("interpret",'<details open><summary>Public requirements and limits of this reading</summary>'+notes.map(r=>'<blockquote>'+esc(r.quote)+'</blockquote><p>'+esc(r.explanation)+'</p>').join('')+(remaining.length?'<strong>Still open</strong><ul>'+remaining.map(q=>'<li>'+esc(q)+'</li>').join('')+'</ul>':'<p>The formal reading covers the public requirement. Support here concerns this fitted realization and the stated checks.</p>')+'</details>');
 rounds(s,p,chosen);
}

function draw(){
 const {v,index,base,chosen,error,series,split}=selection(),obs=v.observed[index];
 const plots=$('plots');
 plots.replaceChildren();
 for(const [y,truth] of Object.entries(obs.targets)){
    const raw=[truth,series(base)[y],series(chosen)[y]];
    const residual=$("display").value==='error';
    const values=residual?raw.map(curve=>curve.map((e,i)=>e-truth[i])):raw;
    const note='Event NMSE '+fmt(error(base)[y])+' → '+fmt(error(chosen)[y]);
    chart(plots,obs.time,values,residual?y+' · residual':y,note);
 }
 for(const [k,x] of Object.entries(obs.inputs))chart(plots,obs.time,[x],k,'External input');
 if(split==='validation' && v.fallbacks[chosen][index])plots.insertAdjacentHTML("afterbegin",'<p class="note">Fallback forecast used on this event.</p>');
}
function chart(plots,time,values,label,note){
 const box=document.createElement("div");box.className='chart';plots.append(box);
 const mini=values.length===1;
 const w=Math.max(270,box.clientWidth-(window.innerWidth<750?20:36)), h=mini?131:(w<480?212:256),left=64,right=w-16,top=14,bottom=h-35;
 const all=values.flat(),mn=Math.min(...all),mx=Math.max(...all),space=mx>mn?(mx-mn)*0.087:Math.max(Math.abs(mx)*.05,.05),lo=mn-space,hi=mx+space;
 const xs=t=>left+(t-time[0])/(time.at(-1)-time[0])*(right-left),ys=v=>bottom-(v-lo)/(hi-lo)*(bottom-top);
 const nY=mini?2:4,nX=w<480?3:6;
 let grid='';
 for(let i=0;i<=nY;i++){
   const v=lo+i*(hi-lo)/nY,y=ys(v);
   grid+='<path d="M '+left+' '+y+' H '+right+'" stroke="#e2e9eb"/><text x="'+(left-8)+'" y="'+(y+4)+'" text-anchor="end">'+fmt(v,4)+'</text>';
 }
 for(let i=0;i<=nX;i++){
   const t=time[0]+i*(time.at(-1)-time[0])/nX,x=xs(t);
   const anchor=i===nX?'end':(i===0?'start':'middle');
   grid+='<text x="'+x+'" y="'+(bottom+19)+'" text-anchor="'+anchor+'">'+fmt(t,4)+'</text>';
 }
 const lines=values.map(a=>a.map((v,i)=>(i?'L':'M')+xs(time[i]).toFixed(2)+' '+ys(v).toFixed(2)).join(' '));
 const path=(i,style)=>'<path d="'+lines[i]+'" '+style+' fill="none" stroke-linejoin="round" stroke-linecap="round"/>';
 const marks=mini?path(0,'stroke="#49606b" stroke-width="2"'):
   path(2,'stroke="#006aa5" stroke-width="3.3"')+path(1,'stroke="#b1591f" stroke-width="2.1" stroke-dasharray="6 5"')+
   path(0,'stroke="#132c38" stroke-width="1.25"')+time.map((t,i)=>i%Math.ceil(time.length/34)?'':'<circle cx="'+xs(t)+'" cy="'+ys(values[0][i])+'" r="2.35" fill="#142e39" stroke="white" stroke-width=".7"/>').join('');
 box.innerHTML='<div class="heading"><strong>'+esc(label)+'</strong><span class="small">'+esc(note)+'</span></div><svg tabindex="0" role="img" aria-label="'+esc(label+' against event time. Use the left and right arrow keys for values.')+'" viewBox="0 0 '+w+' '+h+'"><g class="axis">'+grid+'</g>'+marks+'<path class="pointer" stroke="#5b7c89" stroke-width="1" stroke-dasharray="3 4"/></svg><output></output>';
 let pos=Math.floor(time.length/2);const svg=box.querySelector("svg");
 function point(i){
   pos=Math.min(time.length-1,Math.max(0,i));
   const txt=mini?['input']:['observed','starting','comparison'];
   const X=xs(time[pos]);
   box.querySelector(".pointer").setAttribute("d","M "+X+" "+top+" V "+bottom);
   box.querySelector("output").textContent='Time '+fmt(time[pos],6)+'  ·  '+values.map((y,j)=>txt[j]+' '+fmt(y[pos],8)).join('  ·  ');
 }
 svg.onpointermove=e=>{
   const r=svg.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*w;
   let i=0;
   for(let j=1;j<time.length;j++)if(Math.abs(xs(time[j])-x)<Math.abs(xs(time[i])-x))i=j;
   point(i);
 };
 svg.onkeydown=e=>{
   if(["ArrowRight","ArrowLeft"].includes(e.key)){e.preventDefault();point(pos+(e.key==="ArrowRight"?1:-1)*(e.shiftKey?10:1))}
 };
 point(pos);
}
function equations(doc){
 return '<pre>'+esc(doc.equations.join('\n')+'\n'+doc.starts.join('\n')).trim()+'</pre><p class="small">'+esc(doc.axes.join('  ·  '))+'</p>';
}
function findings(rows){
 return rows.map(q=>{
   const route=q.kind==='formal_paths'?'':[q.source,q.actor==='none'?'':q.actor,q.target].filter(x=>x).join(' → ');
   const desc=[q.citation||'',route,plain(q.basis||''),q.refined?'reviewed at finer numerical resolution':''].filter(x=>x).join(' · ');
   const evidence=q.details.map(x=>'<div class="small">'+esc(x)+'</div>').join('');
   return '<div class="find"><span class="between"><b>'+esc(types[q.kind]||plain(q.kind))+'</b>'+verdict(q.status)+'</span>'+(desc?'<div>'+esc(desc)+'</div>':'')+evidence+'</div>';
 }).join("");
}
function fitPanel(t,k,name){
 const v=t.policies[k], item=t.fits[v.fit], sens=t.sensitivity[v.fit], ev=t.reports[v.key];
 const tests=v.use_original?ev.coarse:ev.checks;
 const diff = sens.length?'<div class="sheet">'+table(["Process","Gain","NMSE if removed"],sens.map(r=>{
   const f=r.term, tag=f.effects.join(', ')+' ← '+f.shape+'('+(f.factors.join(', ')||'1')+')';
   return [esc(tag),fmt(r.gain),r.issues.length?'Invalid rollout':fmt(r.loss_after)];
 }))+'</div>':'<p>Integral readouts use the verifier’s separate intervention test.</p>';
 const text=v.supported?'Supported under this formal reading':(v.grade==='supported'?'Executable checks passed, interpretation incomplete':'Forecast only');
 return '<div class="panel"><h4>'+esc(name)+'</h4><div class="between">'+verdict(v.grade)+'<span class="small">Training NMSE '+fmt(v.loss)+'</span></div><p>'+text+'</p>'+
     equations(item)+'<div class="meta">'+esc(v.name)+' · '+esc(v.fit)+'</div><p><b>Binding requirements</b></p>'+findings(tests)+
     (ev.optional.length?'<p>Optional hypotheses</p>'+findings(ev.optional):'')+
     '<details><summary>Turn off one process at a time</summary><p class="small">Set one gain to zero across all training events with the others fixed. For a shared rate both ends disappear together. An invalid trajectory stays marked. This local test cannot establish necessity after refitting.</p>'+diff+'</details></div>';
}
function rounds(s,p,chosen){
 const method=chosen.split('/')[1], rows=data.calls.filter(r=>r.panel===p&&r.system===s&&r.method===method);
 if(!rows.length){
  $("invitations").textContent=p==='current'?'No edit was needed in the current pool.':'No new fits were issued for this choice.';
  return;
 }
 const hits=[];
 for(let i=0;i<rows.length;i+=2){
    const pair=rows.slice(i,i+2), row=pair[0];
    const value=r=>!r.eligible?'Invalid':fmt(r.loss,4)+(r.competitive?' ✓':r.passes?' *':r.protected?'':' ×');
    hits.push([String(row.wave)+' / '+(1+i/2),esc(row.slot.slice(0,-2)),esc(plain(row.operator)),esc(plain(row.kind)),esc(row.via),...pair.map(value)]);
 }
 show("invitations",'<details><summary>All '+rows.length+' starts for this parent</summary><p>✓ passed and within parent tolerance. * passed outside tolerance. × lost protection. A bare number means a valid fit without full executable support. The final digit of a model slot gives the start, 0 or 1.</p><div class="sheet">'+table(['Round / pair','Slot','Operator','Origin','From','Start 0','Start 1'],hits)+'</div></details>');
}

function groupMenu(){
  const p=$("sample").value, rows=data.counts.filter(r=>r.panel===p);
  options("cohort",Object.entries(groups).filter(([k])=>rows.some(r=>r.group===k)),$('cohort').value||'best_conflicting');
  caseMenu();
}
function caseMenu(){
 const p=$('sample').value, cohort=$("cohort").value;
 const rows=data.counts.filter(r=>r.panel===p&&r.group===cohort);
 const ms=methods(p).slice(1);
 show("capacity",table(["Search","Parents","Systems","Any pass","In tolerance","In updated band","New graph"],
   ms.map(m=>{
    const r=rows.find(x=>x.method===m);
    return [arms[m],r.parents,r.systems,r.pass,r.competitive,r.updated_band,r.best_new_graph];
   })));
 const selected=Object.entries(data.cases).filter(([,r])=>{
    const c=r.details.feedback;
    return r.panel===p && (cohort==='all'||cohort==='operational'&&c.operational||cohort==='missing_route'&&c.route||cohort==='best_'+c.stratum);
 }).sort((a,b)=>a[1].system.localeCompare(b[1].system)||a[1].parent.localeCompare(b[1].parent));
 const example=selected.find(([,r])=>r.after.feedback.prior)||selected[0];
 const current=selected.find(([k])=>k===$('case').value)||example;
 options("case",selected.map(([k,r])=>[k,title(r.system)+' · '+r.parent+' · '+grade[r.before.grade]]),current[0]);
 budgetCurve();
 trace();
}
function budgetCurve(){
 const p=$('sample').value,group=$('cohort').value,metric=$("threshold").value;
 const rows=data.prefixes.filter(v=>v.panel===p&&v.group===group);
 const counts=[...new Set(rows.map(r=>r.pairs))].sort((a,b)=>a-b);
 const total=rows[0].parents;
 const lines=methods(p).slice(1).map(m=>[arms[m],...counts.map(n=>{
    const r=rows.find(z=>z.method===m&&z.pairs===n), part=r[metric]/total;
    return '<span class="countBar" style="--pc:'+Math.round(100*part)+'%">'+r[metric]+'</span>';
 })]);
 show("budgetCurve",table(["Pairs · "+total+" parents",...counts],lines));
}
function example(r,head){
 return '<div class="panel"><h4>'+esc(head)+'</h4><div class="between">'+verdict(r.grade)+'<span>Training '+fmt(r.loss)+'</span></div>'+
   equations(r.equations)+findings(r.checks)+'</div>';
}
function trace(){
 const c=data.cases[$('case').value], method=$("arm").value, r=c.after[method], stats=c.details[method];
 const tip=r.result==='supported'?'The example is the lowest-loss protected descendant passing the executable checks.':r.result==='protected_only'?'No passing repair. The diagnostic shows the lowest-loss protected descendant.':'No protected fit to show.';
 const caution=stats.operational?'This parent triggered the operational search. The forecast selector above can still favor an earlier fit.':'This is an auxiliary case. The new fits for this parent could not alter the forecast.';
 const why=stats.pass ?(stats.competitive?'Within':'Outside')+' the parent limit of '+fmt(stats.parent_ceiling)+'.':'';
 const header='<p>'+esc(caution)+'</p><div class="note"><strong>'+esc(tip)+'</strong> '+esc(why)+' '+stats.passes+' of 20 starts passed after protection. '+stats.admissions+' were numerically eligible and preserved the previously supported checks.</div>';
 const prefix=r.slot?' · '+esc(r.slot)+' · '+esc(plain(r.operator)):'';
 const mid=r.prior?example(r.prior,"Intermediate · "+r.prior.slot+" · "+plain(r.prior.operator)):'';
 const next=r.slot?example(r,'Candidate'+prefix):'';
 const changes=r.change;
 const message= changes&&!changes.changed_representation?
   '<p class="small">From the starting model, '+changes.kept+' process terms kept, '+changes.removed.length+' removed and '+changes.added.length+' added in these coordinates. Gains were refitted. Separate terms can have the same net effect.</p>':'';
 const single=data.isolated?.[$('case').value]?.[method];
 const isolated=single?'<p class="single">With this parent alone, the selector chose <strong>'+esc(single.choice==='input'?'the original model':single.choice)+'</strong> · '+esc(grade[single.grade])+' · Training NMSE '+fmt(single.loss)+'.</p>':'';
 show("trace",header+isolated+'<div class="'+(mid?'cards':'pair')+'">'+example(c.before,'Starting model · '+c.parent)+mid+next+'</div>'+message);
}
function resources(){
 const controls=methods('joint').slice(1);
 const groups=['conflicting','unresolved'].map(g=>{
   const rows=Object.values(data.cases).filter(c=>c.before.grade===g);
   return [grade[g],rows.length,new Set(rows.map(c=>c.system)).size,rows.filter(c=>c.details.feedback.operational).length,
    ...controls.map(m=>ratio(rows.filter(c=>c.details[m].competitive).length,rows.length))];
 });
 show('byGrade',table(['Initial finding','Parents','Systems','Operational',...controls.map(m=>arms[m])],groups));
 if(data.isolated){
   $("alone").hidden=false;
   const selected=['conflicting','unresolved'].map(g=>{
     const ids=Object.keys(data.cases).filter(k=>data.cases[k].before.grade===g);
     return [grade[g],...controls.map(m=>ratio(ids.filter(k=>data.isolated[k][m].grade==='supported').length,ids.length))];
   });
   show('singleGrade',table(['Initial finding',...controls.map(m=>arms[m])],selected));
 }
 const rows=data.work.filter(v=>v.group==='all');
 const receipts=rows.filter(r=>r.method==='feedback');
 const shared=data.counts.filter(v=>v.group==='operational'&&v.method==='feedback');
 const firstShared=sum(shared,v=>v.first_common),slots=sum(shared,v=>v.parents)*5;
 const use=data.overlap.filter(v=>v.group==="operational"&&v.method==="feedback");
 const picks=sum(use,r=>r.selected_child), both=sum(use,r=>r.selected_child_tried_by_fixed);
 const hit=m=>sum(data.overlap.filter(v=>v.group==='all'&&v.method===m),r=>r.new_in_band);
 const n=sum(receipts,v=>v.parents);
 show("resource",'<p>Each of the '+n+' construction interventions received ten nominations with two starts per method. Each start used at most 108 optimizer evaluations, including local windows. Failed and duplicate starts counted. A repeated numerical problem reused an immutable fit. “Calls” counts charged optimizer evaluations. Additional scientific and integration checks also took computation.</p>'+
  '<p>The adaptive and fixed methods shared <strong>'+ratio(firstShared,slots)+' first-round nominations</strong> across the operational interventions. The fixed search also tried '+both+' of the '+picks+' exact fits that adaptive search selected as new forecasts.</p>'+
  '<p>Across all '+n+' interventions, '+hit('static')+' fixed and '+hit('feedback')+' adaptive searches found a passing model inside the updated pool tolerance on a graph absent from the starting pool. These interventions overlap across systems.</p>'+
  '<p>Some graphs have a starting vector from a preliminary regression. Others use shorter windows before full trajectories. The window and whole-trajectory columns count objective evaluations, including reused fits.</p>');
 show('budget',table(['Pool and method','Starts','Eligible','Protected','Passed','Window','Whole','Calls','Audit integrations'],
  ['joint','small'].flatMap(p=>methods(p).slice(1).map(m=>{
   const r=rows.find(v=>v.panel===p&&v.method===m);
   return [panels[p]+' · '+arms[m],r.starts,r.eligible,r.protected,r.passes,...[r.window,r.whole,r.calls,r.audit_integrations].map(x=>x.toLocaleString('en-US'))];
 }))));
 const references=data.prior?{earlierReview:data.prior.review,comparison:data.prior.pair}:{};
 show('seals',Object.entries({...data.seals,...references}).map(([k,h])=>'<p>'+esc(k)+'<br><code>'+esc(h)+'</code></p>').join(''));
}
function listen(){
 for(const k of ['task','pool'])$(k).onchange=()=>{
   if(k==='pool')renderPanel($('pool').value);
   modelMenu();
 };
 for(const k of ['split','method'])$(k).onchange=eventMenu;
 $('event').onchange=repaint;
 $('display').onchange=draw;
 $('sample').onchange=groupMenu;
 $('cohort').onchange=caseMenu;
 $('threshold').onchange=budgetCurve;
 $('case').onchange=trace;
 $('arm').onchange=trace;
 let resize;
 window.addEventListener('resize',()=>{clearTimeout(resize);resize=setTimeout(draw,90)});
}
setup();
listen();
