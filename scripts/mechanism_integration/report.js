"use strict";
const study=JSON.parse(document.getElementById('atlas').textContent);
const extraChecks=study.origin;
const cases=study.systems, names=Object.keys(cases), view={system:'A4',mode:'hybrid',comparison:'hybrid'};
const titles={ A1:"Yeast glycolysis", A2:"Iodide reaction", A3:"Josephson junction",
 A4:"Nutrient and oxygen", A5:"Trimolecular reaction", A6:"Pumped laser", A7:"Binocular rivalry",
 A8:"Incubation", chemotaxis:"Chemotaxis" };
// Authored summaries of these results. No text in this file enters a constructor.
const discussion={
 A1:"A single hidden pool carries the effect of the supply to ADP. Its calibrated signal tracks F6P overall. Opposite orderings at two times rule out an exact single-coordinate identification at the fitted parameters.",
 A2:"The original forecast did not establish an active removal route through a common participant. The new process consumes both quantities at a shared rate. The hidden coordinate closely tracks chlorite under changed inputs.",
 A3:"The revision turns the response into the input of an accumulator. The accumulator then opposes the response. The phase measurements support its shape, while its scale is free in the fitted equations.",
 A4:"The earlier equations lacked a common loss. The revision subtracts one rate from both stocks. This captures an important dependency while still missing the observed oxygen level during part of the motion.",
 A5:"The required input route was already present. The fitted internal state predicts Y on the extra sensor panel, with small but measurable departures from exact calibration.",
 A6:"The hybrid tied two separate rate coefficients in a Qwen sketch, so the same term now moves both populations. The other search chose a saturating transfer. Both pass the gain test. The inversion measurements distinguish their hidden states.",
 A7:"Both readings require weakening and mutual inhibition. They leave the choice of adaptation variables open. Qwen nominations displaced the two starts of the best algorithmic model. The hybrid forecast came from a different algorithmic proposal.",
 A8:"New production passes through z2 in the fitted equations. The two fitted flows transfer an equal rate out of one state and into another. The expanded reading never explicitly links a measured quantity to the hidden role, so the comparison with the exposed fraction remains exploratory.",
 chemotaxis:"The revision uses an integrated return term and a direct input term in a transformed output. It reproduced all twelve requested responses after numerical refinement, up from ten. Those contrasts share a control. The recovery coordinate is signed and should not be read literally as a methylation level."
};
const colours={measured:'#192d37',algorithm:'#b94713',hybrid:'#00715e',refit:'#65519c',start:'#b94713',proxy:'#456993',grid:'#dfe5e3'};
const measured=['Observed',colours.measured,'dot'], algo=['Algorithm alone',colours.algorithm,'dash'], hyb=['Hybrid',colours.hybrid,'solid'];
const by=id=>document.getElementById(id), put=(id,h)=>{by(id).innerHTML=h};
const escapeHTML=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const e=escapeHTML, entries=Object.entries, vals=Object.values, mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const fmt=(v,d=4)=>v==null?'—':Math.abs(v)<1e-4&&v!==0?Number(v).toExponential(2).replace("e-","e−"):String(+Number(v).toPrecision(d));
const pct=v=>v==null?'—':fmt(100*v,3)+'%';
const words=s=>e(String(s??'').replaceAll('_',' '));
const heading=s=>s==='chemotaxis'?'Chemotaxis':s+' · '+titles[s];
const chip=(text,css='good')=>`<span class="${css}">${e(text)}</span>`;
const selectOptions=(id,opts)=>put(id,opts.map(([key,label])=>`<option value="${e(key)}">${e(label)}</option>`).join(''));
const btn=(s,name=heading(s),sensor='')=>`<button class="text" data-go="${e(s)}" data-sensor="${e(sensor)}">${e(name)}</button>`;
function table(headers,rows){
 return `<table><thead><tr>${headers.map(h=>`<th scope="col">${h}</th>`).join('')}</tr></thead><tbody>${rows.map(([values,css])=>`<tr class="${css||''}">${values.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
function legend(defs){return defs.map(([name,c,k])=>`<span><i class="${k}" style="--c:${c}"></i>${e(name)}</span>`).join('')}
function figure(title,right,t,series,zero=false) {
 const W=530,H=220,l=63,r=15,top=16,bottom=37,w=W-l-r,h=H-top-bottom;
 let ys=series.flatMap(v=>v[1]);
 if(!t.length || !ys.every(Number.isFinite)||series.some(v=>v[1].length!==t.length)) throw Error("Misaligned plot "+title);
 let low=Math.min(...ys), high=Math.max(...ys);
 if(zero){high=Math.max(Math.abs(low),Math.abs(high));low=-high;}
 const pad=high===low?0.1*Math.max(1,Math.abs(low)):(high-low)*.06;
 high+=pad;low-=pad;
 const fx=a=>l+(a-t[0])/(t.at(-1)-t[0])*w,fy=a=>top+(high-a)/(high-low)*h;
 let lines='';
 for(let j=0;j<=4;j++){
   const u=top+h*j/4,x=l+w*j/4;
   lines+=`<path d="M${l} ${u}h${w}" stroke="${zero&&j===2?'#839b98':colours.grid}"/><text x="${l-8}" y="${u+4.5}" text-anchor="end">${fmt(high-(high-low)*j/4,4)}</text><text x="${x}" y="${H-17}" text-anchor="middle">${fmt(t[0]+(t.at(-1)-t[0])*j/4,4)}</text>`;
 }
 let data='';
 for(let [[label,c,style],xs] of series){
   if(style==='dot'){
     const step=Math.max(1,Math.floor(xs.length/42));
     data+=`<path stroke-width="1" opacity=".54" stroke="${c}" fill="none" d="M${xs.map((y,i)=>fx(t[i]).toFixed(2)+' '+fy(y).toFixed(2)).join('L')}"/>`
     data+=xs.map((y,i)=>i%step===0||i===xs.length-1?`<circle cx="${fx(t[i])}" cy="${fy(y)}" r="2.45" fill="white" stroke="${c}" stroke-width="1.35"><title>t = ${fmt(t[i])} · ${e(label)} ${fmt(y,6)}</title></circle>`:'').join('');
   }else{
     data+=`<path fill="none" stroke="${c}" stroke-width="${style==='solid'?2.65:2.1}" stroke-linejoin="round" stroke-dasharray="${style==='dash'?'7 3':style==='short'?'3 3':'none'}" d="M${xs.map((y,i)=>fx(t[i]).toFixed(2)+' '+fy(y).toFixed(2)).join('L')}"><title>${e(label)}</title></path>`;
   }
 }
 return `<figure><figcaption><b>${e(title)}</b><span>${e(right)}</span></figcaption><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${e(title+' over time. '+right)}" fill="#485e67" font-size="12.5">${lines}${data}<text x="${l+w/2}" y="${H-1}" text-anchor="middle" font-size="11.5">Time</text></svg></figure>`;
}
function controls(id,options,current,cb){
 put(id,options.map(([key,v])=>`<button value="${e(key)}" aria-pressed="${key===current}">${e(v)}</button>`).join(''));
 by(id).querySelectorAll("button").forEach(el=>el.onclick=()=>cb(el.value));
}
const methods=[['hybrid','Hybrid'],['algorithm','Algorithm alone']];
const mtitle=k=>methods.find(a=>a[0]===k)[1];
const policies=[['initial','Initial'],['refit','Refit'],['revision','Revision']];
function forecastMean(system,method,policy){return mean(cases[system].validation.map(v=>v.models[method+'/'+policy].nmse))}
function part(c,k,x){
 const i=c.train.slice(0,k).reduce((a,v)=>a+v.time.length,0);
 return x.slice(i,i+c.train[k].time.length);
}
function introduction(){
 let r=study.summary["hybrid/revision"],i=study.summary["hybrid/initial"];
 let stats=[[i.pass+' → '+r.pass,'Systems passing executable checks, out of 9'],[fmt(i.mean,3)+' → '+fmt(r.mean,3),'Mean validation NMSE, hybrid'],['3 → 6','Linked sensors with a qualifying participant, out of 6'],[r.endorsed+' / 9','Complete formal readings supported']];
 put('stats',stats.map(([k,v])=>`<div class="stat"><div>${k}</div><span>${e(v)}</span></div>`).join(''));
 const c=cases.A6,v=c.validation.find(q=>q.name.endsWith('sine_p12')),s=c.sensors.inversion;
 const event=1,hidden=x=>part(c,event,x);
 put('laserLegend',legend([measured,algo,hyb]));
 put('laser',figure('Photon count · validation','Sine input, period 12',v.time,[
   [algo,v.models["algorithm/revision"].predicted.photon_number],[hyb,v.models["hybrid/revision"].predicted.photon_number],[measured,v.targets.photon_number]
 ])+figure('Inversion · extra sensor',c.train[event].name,c.train[event].time,[
   [algo,hidden(s.methods.algorithm.prediction)],[hyb,hidden(s.methods.hybrid.prediction)],[measured,hidden(s.observed)]
 ]));
 put('laserNote',`The left curves nearly coincide. Mean validation NMSE was ${fmt(forecastMean('A6','algorithm','revision'))} for algorithm alone and ${fmt(forecastMean('A6','hybrid','revision'))} for hybrid. Across the 16 sensor events the corresponding calibration errors were <b>${fmt(s.methods.algorithm.nmse)}</b> and <b>${fmt(s.methods.hybrid.nmse)}</b>. The extra sensor played no role in selection.`);
 let rows=[];
 for(const [method,m] of methods){
  for(const [p,name] of policies){
   let q=study.summary[method+'/'+p];
   rows.push([[m+' · '+name,q.initial+q.starts,fmt(q.train,5),`<b>${fmt(q.mean,5)}</b>`,fmt(q.median,5),q.pass+'/'+q.count,q.endorsed+'/'+q.count],p==='revision'?'active':'']);
  }
 }
 put('scoreTable',table(['Search and policy','Starts','Mean train','Mean validation','Median system','Checks passed','Full support'],rows));
}
function overview(){
 const m=view.comparison;
 controls('filters',methods,m,k=>{view.comparison=k;overview()});
 let rows=names.map(s=>{
   const vals=policies.map(([k])=>forecastMean(s,m,k));
   const diff=1-vals[2]/vals[1];
   const used=cases[s].cards[m].strategies.revision.additional_starts;
   const scale=Math.max(0,Math.min(100,diff*100));
   const short=`<span class="track ${used?'':'idle'}"><i style="width:${scale}%"></i></span>`;
   return [[btn(s), ...vals.map(v=>fmt(v,5)),short,used?(diff>.9999?'&gt;99.99%':pct(diff)):'unchanged',used||'—']];
 });
 put('systems',table(['Select a system','Initial','Refit','Revision','Reduction vs refit','Reduction','Extra starts'],rows));
 renderSensors();showAllocation();showSpecificity();
}
function showSpecificity(){
 if(!study.specificity)return;
 const m=view.comparison, p=study.specificity, summary=p.summary[m];
 const rows=names.filter(n=>p.cases[m][n].comparison).map(n=>{
   const row=p.cases[m][n], c=row.comparison, {specific:g,broad:b}=row.models;
   const rank=g.new?.rank?.broad, pair=rank==null?'—':fmt(g.new.rank.specific)+' / '+rank;
   const flag=x=>x.passed?chip('Pass'):chip(x.grade[0].toUpperCase()+x.grade.slice(1)+(x.alternative?' *':''),'open');
   return [[btn(n),rank>g.starts/2?'<b>'+pair+'</b>':pair,c.shared_keys,
            fmt(g.validation,5),fmt(b.validation,5),flag(g),flag(b)]];
 });
 const scores=['specific','broad'].map(k=>{
   const x=summary.by_arm[k];
   return [[k==='specific'?'Requirement-guided':'Broad',x.distinct_offers,x.starts,x.calls,x.failed,fmt(x.revised_nmse,6),fmt(x.nmse,6),x.passes,x.full]];
 });
 let html='<h3>Does the requirement help choose an edit?</h3>'+
   '<p>Both searches reopened the same four models. One used the cited requirement to generate and rank edits. The other combined the options for every legal single requirement without knowing which one applied. Both fitted ten choices twice, then used the same verifier and selection rule.</p>';
 html+='<div class="tablebox">'+table(['Edit search · '+mtitle(m),'Options','Starts','Fitter calls','Failed starts','NMSE · 4','NMSE · 9','Passes · 9','Full support · 9'],scores)+'</div>';
 html+='<p class="note">Options count structures before fitting, summed over the four searches. NMSE averages either the four revised systems or all nine. Guidance yielded lower error on '+summary.specific_lower+' of '+summary.paired_events+' validation events, equal error on '+summary.equal+' and higher error on '+summary.specific_higher+' compared with broad search. The five unchanged systems contribute 20 ties by design.</p>';
 const displaced=names.flatMap(n=>{
   const winner=p.cases[m][n].models.specific, r=winner.new?.rank;
   if(!r||r.broad==null||r.broad<=winner.starts/2)return [];
   return [btn(n)+' moved from rank <b>'+r.broad+'</b> in the broad queue to <b>'+r.specific+'</b> with guidance.'+
       (winner.new.same_start_available?.broad?' Both queues included the same solver start.':'')];
 });
 if(displaced.length)html+='<p>The winning structure for '+displaced.join(' The winning structure for ')+'</p>';
 html+='<div class="tablebox">'+table(['Revised system','Rank · guided / broad','Shared picks','Guided NMSE','Broad NMSE','Guided check','Broad check'],rows)+'</div>';
 html+='<p class="note">Rank shows where the guided winner’s structure appeared in each queue. Fitting stopped after the first ten structures. Shared picks count common structures among the ten choices. Across the four systems, '+summary.shared_recipes+' fitting requests also shared the same start. '+(summary.missing_from_broad===0?'Every guided structure was available in the broad search.':'Some guided structures were unavailable to the broad search.')+' This follow-up tests how to spend a fixed fitting allowance. It leaves the original models, trigger and final checks in place.</p>';
 const alternatives=names.flatMap(n=>entries(p.cases[m][n].models).flatMap(([k,x])=>
   !x.passed&&x.alternative?[heading(n)+' ('+(k==='broad'?'broad':'guided')+') retained a passing alternative at training NMSE '+fmt(x.alternative.training_loss,5)+'. The selected forecast fit had training NMSE '+fmt(x.training_loss,5)+'.']:[]));
 if(alternatives.length)html+='<p class="note">* '+alternatives.join(' ')+'</p>';
 put('specificity',html);
}
function showAllocation() {
 if(!study.allocation)return;
 const m=view.comparison, q=study.allocation[m], rel=q.comparisons.relative_to.trigger;
 const labels=[['stop','Stop'],['trigger','Unmet checks'],['training_loss','Largest training errors'],['uniform','Uniform draw, expectation'],['all','Revise all'],['hindsight','Best in hindsight']];
 const rows=labels.map(([policy,title])=>{
   const pick=q.policies[policy],all=entries(pick.weights),n=all.reduce((v,[,p])=>v+p,0);
   const who=all.filter(([,p])=>p===1).map(([k])=>k==='chemotaxis'?'Chemotaxis':e(k)).join(', ');
   const use=policy==='all'?'All nine':policy==='uniform'?'Any '+q.count:who||'—';
   const starts=all.reduce((acc,[k,p])=>acc+q.paired[k].spend.starts*p,0);
   const calls=all.reduce((acc,[k,p])=>acc+q.second_calls[k]*p,0);
   return [[title, use, fmt(starts), n?fmt(calls,6):'—',fmt(pick.mean,6),fmt(pick.passed,3),fmt(pick.endorsed,3)],policy==='trigger'?'active':''];
 });
 const supported=q.comparisons.schedules.filter(v=>names.every(k=>q.paired[k][v.extended.includes(k)?'spend':'stop'].passed)).length;
 let html='<h3>Which four systems merit a second search?</h3><p>We ran the same second search for every system in a separate comparison, after locking the original choices. The only decision here is where to spend the extra starts. The uniform row averages every way to choose four systems. Hindsight uses validation scores and is only a reference.</p>';
 html+='<div class="tablebox">'+table(['Allocation · '+mtitle(m),'Systems revised','Extra starts','Fitter calls','Mean validation','Checks passed','Full support'],rows)+'</div>';
 html+='<p class="note">Of '+q.size+' allocations, '+supported+' passed every executable check on every system. Compared with revising on unmet checks, '+rel.better+' had lower forecast error, '+rel.equal+' had equal error and '+rel.worse+' had higher error. Counts describe this fixed panel. Actual fitter calls varied because optimization could finish early.</p>';
 html+='<p>The unmet-check and largest-error rules both chose the iodide, nutrient and chemotaxis models. Those three searches account for 99.7% of the gain over stopping. Revising the junction as the fourth choice secured one more executable pass. Compared with prioritizing the largest training errors, mean validation error was 2.26% lower for the hybrid and 4.14% higher for the algorithm alone.</p>';
 put('allocation',html);
}

function sensorRows(need){
 const rows=[];
 for(const s of names){
  const c=cases[s], m=view.comparison;
  for(const [name,sensor] of entries(c.sensors)){
   const v=sensor.methods[m];
   if(v.linked!==need)continue;
   const take=stage=>c.cards[m].strategies[stage].forecast.sensors.channels[name];
   const ref=take("revision").references;
   const old=need?take("initial").role.affine:take("initial").exploratory_any_coordinate.affine;
   const range=entries(v.coordinate).filter(([key])=>!v.linked||v.eligible.includes(key)).map(([,q])=>q.relaxed.fraction_of_range).filter(x=>x!=null);
   const id=Object.keys(v.selection).join(', '), sign=v.polarity.includes(-1)?' (−)':'';
   const units=need&&study.units?vals(study.units[s][m][name].coordinates).map(x=>x.relaxed?.fraction_of_range?.value).filter(x=>x!=null):[];
   rows.push([[btn(s,name,name),s==='chemotaxis'?'Chemotaxis':s,e(id+sign),old==null?'No witness':fmt(old),`<b>${fmt(v.nmse)}</b>`,fmt(v.contrast),fmt(ref.observed),fmt(ref.clock),range.length?pct(Math.min(...range)):'—',...(need&&study.units?[units.length?pct(Math.min(...units)):'—']:[])]]);
  }
 }
 return table(['Sensor','System','Coordinate','Initial','Revised','Contrast','Observed proxy','Clock','Monotone*',...(need&&study.units?['Units only*']:[])],rows);
}
function renderSensors(){
 controls('sfilter',methods,view.comparison,k=>{view.comparison=k;overview()});
 put('roleScores',sensorRows(true));
 put('otherScores',sensorRows(false));
}


function modelBox(c,method,stage,heading){
 const w=c.cards[method].strategies[stage], f=w.forecast;
 const origin=w.origin[0], text=origin.origin==='qwen_edit'?'Edited Qwen sketch':origin.origin==='rebuild'?'Rebuilt equations':'Algorithmic nomination';
 return `<div class="card ${stage==='revision'?'new':''}"><div class="label">${e(heading)}</div><p><strong>${text}</strong> · ${words(origin.label)}<br><span class="small">${e(w.origin.map(v=>v.slot).join(' / '))} &nbsp; · &nbsp; Training NMSE ${fmt(f.training_nmse)}</span></p><pre>${e(f.equations.join('\n'))}</pre>
 ${chip(f.status==='supported'?'Executable checks passed':f.status,f.status==='supported'?'good':'open')} <span class="small">Validation NMSE ${fmt(forecastMean(c.system,method,stage),5)}</span></div>`;
}
function checkTable(initial,final){
 const rows=final.checks.map((r,i)=>{
   const before=initial.checks[i], key=r.role==='required'?'Binding':'Optional';
   const status=x=>chip(x.status,x.status==='consistent'?'good':'open');
   const reason=x=>words(x.basis||(!x.missing?.length?'complete':'incomplete'));
   return [[words(r.kind)+`<div class="small">${key} · ${e(r.source)} → ${e(r.target)}</div>`,
     status(before)+`<div class="small">${reason(before)}</div>`,
     status(r)+`<div class="small">${reason(r)}</div>`,
     e(r.participants.join(', ')||'—'),r.matched!=null?`${before.reproduced}/${before.matched} → ${r.reproduced}/${r.matched}`:'—']];
 });
 return table(["Requirement","Initially","After search","Participant","Responses"],rows);
}
function scope(card){
 let out=vals(card.open_clauses).flat();
 return out.length?`<p class="callout"><b>Open interpretation.</b> ${out.map(e).join(' ')}</p>`:'<p class="callout"><b>All obligations in this reading were executable.</b> Support applies to the supplied reading. The interpretation of a particular hidden coordinate can still be uncertain.</p>';
}
function internal(card,decision){
 const f=decision.forecast;
 const r=f.transmission;
 let html=`<p>The scheduled fitting pool used ${card.initial_starts} starts, with ${card.computed} distinct computations and ${card.eligible} eligible starts. Revision used ${decision.additional_starts} more starts.</p>`;
 const gates=f.checks.filter(x=>x.conditional_interaction==='conditional_witness');
 if(gates.length)html+=`<p>A nonzero target-dependent term and the net interaction carry the required sign in the same modeled context. This supports the interpretation of ${words(gates[0].kind)} in these equations. Its zero-level comparison may be hypothetical.</p>`;
 if(f.rescalings.length){
   html+=`<p>Rescaling can hide the units of a state. Each change below rescales the indicated coordinate and its associated coefficients while preserving the observable equations.</p>`;
   html+=table(['Free group','Multiplier','Within fit bounds','Max output change in SD'],f.rescalings.map(v=>[[e(v.states.join(', ')),v.factor,v.same_fitting_bounds?'Yes':'No',fmt(v.max_output_shift_sd)]]));
 }else{
   html+=`<p>${f.scale_status==='no_free_component'?'The shared rate ties each hidden coordinate to a measured output under the tested rescaling.':'The rate rescaling test does not cover this output representation.'} This cannot certify uniqueness.</p>`;
 }
 if(r.model_only.length){
   html+=`<p>On ${r.matched_pairs} matched command pairs the runtime exchanged a hidden trajectory in both directions inside the fitted equations and checked for a numerically resolved change in the output. The pairs overlap and represent simulated interventions only.</p>`;
   html+=table(['Input','Exchanged state','Target','Detected / attempted'],r.model_only.map(v=>[[e(v.input),e(v.via),e(v.target),`${v.directions.detected||0} / ${vals(v.directions).reduce((a,b)=>a+b,0)}`]]));
 }
 let refined=f.checks.filter(x=>x.before_refinement);
 if(refined.length)html+=refined.map(x=>`<p>Before numerical refinement the finding was “${words(x.before_refinement.status)}” (${words(x.before_refinement.basis)}). The final basis is ${words(x.basis)}. The response count and the attribution test are separate.</p>`).join('');
 return html;
}
function renderCase(s,method=view.mode,reset=true){
 view.system=s;view.mode=method;
 const c=cases[s],card=c.cards[method],initial=card.strategies.initial, last=card.strategies.revision;
 controls('tabs',names.map(k=>[k,k==='chemotaxis'?'Chemotaxis':k+' '+titles[k]]),s,id=>renderCase(id));
 controls('mode',methods,method,k=>renderCase(s,k,false));
 put('caseName',e(heading(s)));
 put('caseGrade',last.forecast.supported_reading?chip('Complete reading supported'):chip('Open physical interpretation','open'));
 const texts=vals(card.reading).map(q=>`<blockquote>${e(q.quote)}</blockquote>`).join('');
 put('interpret',`${texts}<p>${discussion[s]}</p>`+scope(card));
 const aliases=entries(card.aliases).map(([k,a])=>e(k)+' = '+e(a.channel)+' / '+fmt(a.divisor,6));
 put('alias',`s = time / ${fmt(card.time_divisor)} &nbsp; · &nbsp; ${aliases.join(' &nbsp; · &nbsp; ')}<br>Each observed state starts from the supplied initial observation. Hidden coordinates are in model units.`);
 const other=method==='hybrid'?'algorithm':'hybrid';
 if(last.changed_equations){
  put('equations',modelBox(c,method,'initial',mtitle(method)+' · initial')+modelBox(c,method,'revision',mtitle(method)+' · after revision'));
  put('refit',`<details><summary>Same-budget refit and the other construction method</summary><div class="grid">${modelBox(c,method,'refit',mtitle(method)+' · refit')+modelBox(c,other,'revision',mtitle(other)+' · after revision')}</div></details>`);
 }else{
  put('equations',modelBox(c,method,'revision',mtitle(method)+' · retained')+modelBox(c,other,'revision',mtitle(other)+' · retained'));
  put('refit','<p class="note">All executable obligations passed at the first stage. The controls and the final policy retained each method’s initial model.</p>');
 }
 put('verifier',`<div class="tablebox">${checkTable(initial.forecast,last.forecast)}</div>`);
 put('internal',internal(card,last));
 const prevEvent=by('event').value,prevSensor=by('sensor').value;
 selectOptions('event',c.validation.map((q,i)=>[i,q.name.replace(/^validation_/,'').replaceAll('_',' ')]));
 by('event').value=reset?String(c.validation.map(x=>x.models[method+'/revision'].nmse).reduce((best,v,i,a)=>v>a[best]?i:best,0)):prevEvent;
 selectOptions('sensor',Object.keys(c.sensors).map(k=>[k,k.replaceAll('_',' ')]));
 if(!reset)by('sensor').value=prevSensor;
 renderValidation();renderSensor(reset);
}
function renderValidation(){
 const c=cases[view.system],m=view.mode,x=c.validation[Number(by('event').value)];

 const reworked=c.cards[m].strategies.revision.changed_equations;
 const lines=reworked?[[['Initial',colours.start,'dash'],m+'/initial'],[['Refit',colours.refit,'short'],m+'/refit'],[['Revised',colours.hybrid,'solid'],m+'/revision']]:[[algo,'algorithm/revision'],[hyb,'hybrid/revision']];
 put('forecastLegend',legend([measured,...lines.map(k=>k[0])]));
 let html='';
 for(const [target,ys] of entries(x.targets)){
  const active=x.models[m+'/revision'],d=lines.map(([color,method])=>[color,x.models[method].predicted[target]]);
  const residuals=d.map(([color,p])=>[color,p.map((a,j)=>a-ys[j])]);
  html+=figure(target,mtitle(m)+' NMSE '+fmt(active.per_output[target]),x.time,[...d,[measured,ys]]);
  html+=figure('Forecast minus observation','Same event · original units',x.time,residuals,true);
 }
 put('trajectory',html);
 let text=lines.map(([def,key])=>e(def[0])+' '+fmt(x.models[key].nmse,6)).join(' &nbsp; · &nbsp; ');
 put('forecastNote',`Event NMSE &nbsp; / &nbsp; ${text}. On initial load, the explorer shows the largest hybrid forecast error for nutrient dynamics. Exact overlaps can hide one or more lines. Errors below plot precision can disappear when subtracting rounded samples. Scores use the original trajectories.`);
}
function boundHtml(sensor){
 let html=`<h4>Could a nonlinear calibration explain every reading?</h4><p>Allow any single monotone function, increasing or decreasing. The minimum possible worst absolute error is half the largest forced reversal for the better direction. All extra readings may be used for this separate lower bound. The intervals span both solver resolutions with padding, providing a sensitivity analysis.</p>`;
 html+=table(['Coordinate','Held-out affine NMSE','Best monotone NMSE*','Fixed max error','Relaxed max error'],entries(sensor.coordinate).map(([key,z])=>[[e(key),fmt(z.level),fmt(z.least_squares.lower),pct(z.fixed),pct(z.relaxed.fraction_of_range)]]));
 html+='<p class="note">* Lower endpoint of the computed in-sample minimum squared error, normalized by the variance of the sensor. The last two columns give the minimum worst absolute error as a fraction of its range. The error can be nonzero at floating-point precision. No tolerance for physical equivalence was imposed.</p>';
 for(const [z,q] of entries(sensor.coordinate)){
  if(!sensor.selection[z])continue;
  const r=q.relaxed, best=r.orientations[0],pair=r.directions[best].pair;
  if(!pair){html+=`<p>For ${e(z)}, no forced order contradiction remains. A successful calibration alone cannot establish physical identity.</p>`;continue;}
  html+=`<details><summary>${e(z)} · two observations that force at least ${fmt(r.error,5)} absolute error</summary><p>Even in the more favorable ${e(best)} direction, these ordered intervals force a measurement discrepancy. Sample numbers start at zero.</p>`;
  html+=table(['Event','Time','Sample','Coordinate interval','Sensor reading'],pair.map(el=>[[e(el.event),fmt(cases[view.system].train.find(t=>t.name===el.event).time[el.sample],7),el.sample,`[${fmt(el.low,9)}, ${fmt(el.high,9)}]`,fmt(el.observation,8)]]));
  html+=`<p>At least one prediction must miss by half the measurement gap, ${fmt(r.error,6)}. This is conditional on the supplied coordinate intervals. No alternate fit or mechanism is excluded.</p></details>`;
 }
 return html;
}
// Compare a typed decimal to the exact rational error, including an open boundary.
function errorBudget(text) {
 const token=text.trim();
 const parts=/^\+?(?:(\d+)(?:\.(\d*))?|\.(\d+))(?:[eE]([+-]?\d{1,3}))?$/.exec(token);
 if(!parts||token.length>48)return null;
 const fraction=parts[3]||parts[2]||'';
 const scale=fraction.length-Number(parts[4]||0);
 return [BigInt((parts[1]||'0')+fraction)*10n**BigInt(Math.max(-scale,0)),10n**BigInt(Math.max(scale,0))];
}
function withinBudget(budget,fit) {
 const [n,d=1n]=fit.error.exact.split('/').map(BigInt);
 const gap=budget[0]*d-budget[1]*n;
 return gap>0n||(fit.attained&&gap===0n);
}
function reviewUnits(c,mode,name) {
 const measurements=study.units?.[view.system][mode][name].coordinates;
 if(!measurements||!Object.keys(measurements).length){put('units','');return;}
 const checked=entries(measurements).filter(([,q])=>q.fixed&&q.relaxed);
 let html='<h4>Could this be the measured quantity in different units?</h4>';
 html+='<p>Test one positive multiplier for all events and times, with zero offset. The two rows responsible for the largest unavoidable error can come from different events. This calculation uses all readings and keeps the equations and parameters fixed.</p>';
 const witness=(key,fit)=>fit.witness.filter(w=>w.event!=null).map(w=>{
   const t=c.train.find(event=>event.name===w.event).time[w.sample];
   return [[e(key),e(w.event),fmt(t,7),fmt(w.lower,9),fmt(w.reading,9)]];
 });
 for(const [key,q] of checked){
   const f=q.fixed,r=q.relaxed;
   const g=f.gain_at_floor;
   const ratio=v=>{const [n,d=1]=v.split('/').map(Number);return fmt(n/d,7)};
   const gain=g&&g.lower===g.upper?(' at a multiplier of <b>'+ratio(g.lower)+'</b>'):'';
   html+='<p>For <b>'+e(key)+'</b>, the smallest possible worst error is <b>'+fmt(f.error.value,8)+'</b>'+gain+'. With the numerical allowance the bound is '+fmt(r.error.value,10)+' ('+pct(r.fraction_of_range?.value)+' of the sensor range).</p>';
   html+='<div class="tablebox">'+table(['Coordinate','Event','Time','Fitted value',e(name)],witness(key,f))+'</div>';
 }
 if(checked.length){
   html+='<div class="review"><label>Allowed absolute error <input id="unitBudget" type="text" maxlength="48" inputmode="decimal" autocomplete="off" placeholder="sensor units"></label><p id="unitResult" aria-live="polite"></p></div>';
 }
 put('units',html);
 if(!checked.length)return;
 const update=()=>{
   const text=by('unitBudget').value.trim(),budget=errorBudget(text),dest=by('unitResult');
   const qualify=(method)=>checked.some(([,q])=>withinBudget(budget,q[method]));
   if(!text){dest.dataset.verdict='open';dest.textContent='No error tolerance was supplied. Try one to test compatibility without changing any fit.';return;}
   if(!budget){dest.dataset.verdict='invalid';dest.textContent='Enter a finite nonnegative decimal, optionally with an exponent.';return;}
   if(qualify('fixed')){dest.dataset.verdict='compatible';dest.textContent='At least one positive multiplier meets this tolerance on the fitted trajectories. The physical interpretation remains a hypothesis.';}
   else if(qualify('relaxed')){dest.dataset.verdict='sensitive';dest.textContent='Only the relaxed intervals admit a multiplier. The result depends on numerical resolution.';}
   else{dest.dataset.verdict='incompatible';dest.textContent='No positive multiplier meets this tolerance, even with the numerical allowance. A different fitted state or a different observation model could still work.';}
 };
 by('unitBudget').oninput=update;update();
}
function renderSensor(reset=false){
 const c=cases[view.system],m=view.mode,name=by('sensor').value,s=c.sensors[name],z=s.methods[m];
 if(reset){
  selectOptions('trainEvent',c.train.map((v,i)=>[i,v.name]));
  by('trainEvent').value=String(z.by_event.reduce((best,v,i,a)=>v>a[best]?i:best,0));
 }
 const i=+by('trainEvent').value,t=c.train[i].time,p=x=>part(c,i,x);
 const d=c.cards[m].strategies.revision.forecast.sensors.channels[name],observed=p(s.observed);
 put('sensorLegend',legend([measured,algo,hyb,['Observed proxy',colours.proxy,'short']]));
 put('sensorVisual',figure(name,'Mean over events '+fmt(z.nmse),t,[[algo,p(s.methods.algorithm.prediction)],[hyb,p(s.methods.hybrid.prediction)],[measured,observed]])+
 figure('Contemporaneous comparison','Mean over events '+fmt(d.references.observed),t,[[['Observed proxy',colours.proxy,'short'],p(s.reference.observed)],[measured,observed]]));
 const info=z.linked?chip('Participant specified'):chip('Exploratory association only','open');
 const choice=entries(z.selection).map(([k,n])=>e(k)+' on '+n+' groups').join(', ');
 const orientation=z.polarity.map(x=>x===1?'positive':x===-1?'negative':'zero').join('/');
 let calibrations=entries(z.coordinate).filter(([k])=>z.selection[k]).map(([key,val])=>`${e(name)} ≈ ${fmt(val.gain,6)} × ${e(key)} ${val.offset<0?'−':'+'} ${fmt(Math.abs(val.offset),5)}`);
 let v=`<p>${info} &nbsp; ${mtitle(m)} selected ${choice} with ${orientation} orientation. The left plot shows a prediction calibrated on the other groups. The right plot uses the best single observed signal chosen the same way and can see contemporaneous measurements.</p>
 <p><b>Full-panel calibration for illustration</b> &nbsp; ${calibrations.join(' &nbsp; · &nbsp; ')}. This map uses every event and is separate from the plotted, cross-validated predictions.</p>`;
 const pos=extraChecks[c.system][m][name];
 if(z.linked)v+=`<p>The affine error is ${fmt(z.nmse)}. Restricting the map to a nonnegative multiple with no offset gives ${fmt(d.role.positive_origin)}. On ${z.pairs} command pairs the contrast ratio is ${fmt(z.contrast)}. Holding both command groups out prevents using their sensor readings to calibrate that difference.</p>`;
 else v+=`<p>No required participant was bound to this sensor. An excellent match can suggest a hypothesis, but cannot supply the missing link. A nonnegative map through the origin gives NMSE ${fmt(pos.nmse)} and selects ${e(Object.keys(pos.selection_counts).join(', '))}. The exploratory contrast ratio is ${fmt(z.contrast)} on ${z.pairs} pairs.</p>`;
 put('sensorNote',v);put('bound',boundHtml(z));reviewUnits(c,m,name);
}


function signName(i){return i<0?'opposite directions':'same direction'}
function labelModel(rows){
 if(rows.some(q=>q.endsWith('/alternative')))return 'Earlier alternative';
 if(rows.some(q=>q.startsWith('algorithm'))&&rows.some(q=>q.startsWith('hybrid')))return 'Revised fit';
 return rows[0].startsWith('hybrid')?'Hybrid':'Algorithm alone';
}
function showExperiments(){
 let cards=[];
 for(let s of names){
  for(let test of cases[s].probes){
   let q=test.proposal,r=test.outcome,labels=test.labels.map(labelModel);
   if(r.status!=='conditional_sign_test'){cards.push(`<article class="mini"><h3>${heading(s)}</h3>${words(r.status)}</article>`);continue;}
   let lines=['same','opposite'].map(k=>{
    let row=q.comparisons[k],v=r.values[k];
    return `<div class="sign"><div><b>${e(row.events[0])} − ${e(row.events[1])}</b><br><span class="small">${fmt(v[0],5)} − ${fmt(v[1],5)}</span></div><div>t = ${fmt(row.time)}<br>Δ ${v[0]>v[1]?'+':''}${fmt(v[0]-v[1],4)}</div></div>`;
   }).join('');
   cards.push(`<article class="mini"><div class="label">${e(heading(s))}</div>
    <h3>${words(r.sensor)}</h3>${lines}
    <p>${e(labels[0])} predicts <b>${signName(q.predictions[0])}</b>. ${e(labels[1])} predicts <b>${signName(q.predictions[1])}</b>.</p>
    ${chip(labels[r.compatible_signs]+' agrees on signs')}
    <p class="small">Error radius &nbsp; ${fmt(r.radius)} sensor units</p>
    <button class="text" data-go="${e(s)}">See model evidence ↗</button></article>`);
  }
 }
 put('tests',cards.join(''));
 const twin=study.control,t=twin.fast[0].map((_,j)=>j*twin.step);
 const fast=['Fast relay',colours.algorithm,'dash'],slow=['Slow relay',colours.hybrid,'solid'];
 put('relayLegend',legend([fast,slow]));
 const reset=()=>{
   const start=Number(by('relayStart').value), {b,d}=twin;
   const curve=(base,rate)=>base.map((v,i)=>v+start*Math.exp(-rate*t[i]));
   const at=Math.log(b/d)/(b-d),gap=start*(Math.exp(-d*at)-Math.exp(-b*at));
   put('twinGraphics',figure('Visible output','First command · y(0) = '+start,t,[[slow,curve(twin.alternative[0],b)],[fast,curve(twin.y[0],d)]])+
     figure('Hidden responses','Both relay starts stay at zero',t,[[slow,twin.slow[0]],[fast,twin.fast[0]]]));
   put('resetResult',start===0?'At zero the outputs coincide for every possible command, even though the internal states differ.':
     `At time <b>${fmt(at,3)}</b>, the fast relay’s output is <b>${fmt(Math.abs(gap),4)} ${gap>0?'above':'below'}</b> the slow relay’s output. This is the largest separation. The command is unchanged.`);
 };
 by('relayStart').onchange=reset;
 reset();
 put('twinDetails',`With b = ${twin.b} and d = ${twin.d}, the largest numerical output gap from zero was ${fmt(twin.max_visible_gap)}. A sensor for either hidden state selected the matching stage on all five omitted inputs. The wrong stages scored ${fmt(twin.audits.fast.levels.slow)} and ${fmt(twin.audits.slow.levels.fast)}. A change of units alone produced a tie. A constant sensor left the comparison unresolved.`);
 put('hashes',entries(study.source).map(([k,v])=>`<div><b>${e(k)}</b> &nbsp; ${e(v)}</div>`).join(''));
}
function go(system,sensor=''){
 if(!names.includes(system))return;
 renderCase(system,view.comparison);
 if(sensor && Object.hasOwn(cases[system].sensors,sensor)){
   by('sensor').value=sensor;
   renderSensor(true);
   by('sensor').scrollIntoView({block:'start'});
 }else by("inspect").scrollIntoView({block:'start'});
}
document.addEventListener("click",event=>{
 const b=event.target.closest('[data-go]');
 if(b)go(b.dataset.go,b.dataset.sensor);
});
by('event').onchange=renderValidation;
by('trainEvent').onchange=()=>renderSensor(false);
by('sensor').onchange=()=>renderSensor(true);
introduction();overview();renderCase('A4');showExperiments();
document.documentElement.dataset.ready="yes";
