"use strict";
(() => {
  const el = id => document.getElementById(id);
  const data = JSON.parse(el("studyData").textContent);
  el("studyData").remove();
  const safe = x => String(x??"—").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const text = x => safe(String(x).replaceAll("_"," "));
  const num = (x,n=4) => x==null?"—":x===0?"0":(Math.abs(x)<.0001||Math.abs(x)>=1e4)?x.toExponential(2):Number(x.toPrecision(n)).toString();
  const caps = x => x[0].toUpperCase()+x.substring(1);
  const nameOf = id => data.primary.find(x=>x.system===id).name;
  const labels = {all_conflict:"All conflict", interpretation_gap:"Open text", provisional:"Provisional",supported:"Supported",consistent:"Pass",unresolved:"Unresolved",conflict:"Conflict",conflicting:"Conflict",agrees:"Agrees",differs:"Differs",fails:"Fails",bypass:"Bypass"};
  const color = k => ["supported","consistent","agrees"].includes(k)?"yes":["conflict","conflicting","fails","bypass","all_conflict"].includes(k)?"no":["provisional","unresolved","differs"].includes(k)?"maybe":"";
  const pill = (k,label) => '<span class="pill '+color(k)+'">'+safe(label||labels[k]||k)+'</span>';
  const rowlink = (id,code,label) => '<button class="link" data-view="'+id+'" data-key="'+safe(code)+'">'+safe(label)+'</button>';
  function table(headers,rows,ids=[]){
    const number = i => headers[i][0]==="#";
    const cell = (name,value,i)=>'<'+name+(number(i)?' class="numeric"':'')+'>'+value+'</'+name+'>';
    return '<table><thead><tr>'+headers.map((h,i)=>cell("th",safe(number(i)?h.slice(1):h),i)).join("")+
      '</tr></thead><tbody>'+rows.map((cells,index)=>'<tr'+(ids[index]?' data-row="'+safe(ids[index])+'"':'')+'>'+
        cells.map((x,i)=>cell("td",x??"—",i)).join("")+'</tr>').join("")+'</tbody></table>';
  }
  function options(id,list,chosen){
    const target=el(id);
    target.replaceChildren(...list.map(([v,t])=>new Option(t,v,false,String(v)===String(chosen))));
  }
  const breakdown = [[14,"Supported in band","#076b61"],[10,"Supported outside","#338e7a"],[10,"Provisional","#ab6c23"],[5,"All conflict","#b34c43"],[97,"Open text","#8ba4ae"]];
  el("breakdown").innerHTML='<div class="stack" aria-hidden="true">'+breakdown.map(([v,_,c])=>'<span style="--n:'+v+';background:'+c+'"></span>').join("")+'</div><div class="legend">'+breakdown.map(([v,t,c])=>'<span><i class="key" style="background:'+c+'"></i><b>'+v+'</b> '+t+'</span>').join("")+'</div>';
  el("primaryTable").innerHTML=table(["System","Choice","#Training NMSE","#Passed / pool","#Contrasts","Whole mechanism"],
    data.primary.map(p=>[rowlink("archive",p.key,p.name),safe(p.original),num(p.loss),p.grades.supported+" / "+p.pool,
      (p.behavior.tally.agrees||0)+" / "+p.behavior.entries,pill(p.complete.status)]),data.primary.map(p=>p.key));

  el("behavior").innerHTML="<h3>Do matching behaviors guarantee the mechanism?</h3>"+
    '<div class="scroll">'+table(["Executable result","#All behaviors agree","#Only size or timing differs","#At least one failed response"],
      ["supported","unresolved","conflicting"].map(k=>[pill(k),...["agrees","differs","fails"].map(a=>data.cross[k+" / "+a]||0)]))+
    '</div><p class="small">These are all 873 fitted vectors, including repeated structures and starts. Of 37 conflicts with matching behavior, 30 changed under a hidden-axis sign convention. The other seven lacked the requested route or sign in the reaction or laser model. Among the 391 passing fits, 182 missed or reversed at least one required response and 36 others missed only size or timing.</p>';

  const unique=arr=>Array.from(new Set(arr));
  const cnt=(rows,fn)=>rows.filter(fn).length;
  const groups=unique(data.fresh.map(r=>r.condition));
  const order=["Original","More measurements","Names hidden","Changed law, anonymous","Changed law, named","Every 2 samples","Every 4 samples","1% noise","5% noise","10% noise"];
  groups.sort((a,b)=>order.indexOf(a)-order.indexOf(b));
  el("cohorts").innerHTML=table(["Conditions","#Pools","#At least one passes checks","#Full wording covered","#Full support","#Provisional"],
    groups.map(g=>{
      const q=data.fresh.filter(x=>x.condition===g);
      return [safe(g),q.length,cnt(q,x=>x.declared.status==="supported"),cnt(q,x=>x.complete.status!=="interpretation_gap"),cnt(q,x=>x.complete.status==="supported"),cnt(q,x=>x.complete.status==="provisional")];
    }));
  options("bySystem",[["","All systems"],...data.primary.map(p=>[p.system,p.name])],"");
  options("byGroup",[["","All conditions"],...groups.map(t=>[t,t])],"");
  options("byResult",[["","All decisions"],...["supported","provisional","all_conflict","interpretation_gap"].map(v=>[v,labels[v]])],"");
  function poolTable(){
    const rows=data.fresh.filter(r=>(!el("bySystem").value||r.system===el("bySystem").value)&&
      (!el("byGroup").value||r.condition===el("byGroup").value)&&
      (!el("byResult").value||r.complete.status===el("byResult").value)&&
      (!el("changed").checked||r.complete.different_from_forecast));
    el("matches").textContent=rows.length+" of "+data.fresh.length+" conditions · Select a row for curves and equations.";
    el("poolTable").innerHTML=table(["Condition","#Passed / fitted","Checks only","Full reading","#Forecast NMSE","#Science NMSE"],
      rows.map(r=>[rowlink("probes",r.token,r.name),(r.grades.supported||0)+" / "+r.models,pill(r.declared.status),pill(r.complete.status),
         num(r.complete.forecast_loss),num(r.complete.choice_loss)]),rows.map(r=>r.token));
    return rows;
  }
  poolTable();
  const sum=(seq,k)=>seq.reduce((a,x)=>a+Number(x[k]),0);
  const pair=data.renaming;
  el("names").innerHTML='<p>The suite includes '+pair.length+' pairs with matched numerical conditions and different wording. The fit receipts matched in '+sum(pair,"matched")+' of '+sum(pair,"slots")+' slots. The required test lists matched in '+sum(pair,"same_tests")+' pairs and the coverage judgment matched in '+sum(pair,"same_coverage")+'. In contrast, masking names <em>after</em> fixing the interpretation changed no grades. A named pool can carry an identity obligation absent from the anonymous text.</p>';
  el("links").innerHTML=table(["System","#Active path before → after","#Ordered witness after","#Passed before → after","#Best NMSE before","#Best NMSE after"],
    data.paired.map(r=>[rowlink("participant",r.packet,nameOf(r.system)),r.arcs?r.original_active_route+" → "+r.linked_active_route+" / "+r.linked_admitted:"—",
      r.linked_ordered_witness==null?"—":r.linked_ordered_witness+" / "+r.linked_admitted,
      r.original_checks_passed+" → "+r.linked_checks_passed,num(r.original_best_loss),num(r.linked_best_loss)]),data.paired.map(r=>r.packet));
  el("diagnosis").innerHTML='<p>All six affected systems gained active paths, and five gained fits passing the executable part. No additional full endorsement followed. In three of these five, a hidden-relay test cannot on its own establish the role of a measured intermediate. All four ordered-path tasks had at least one matching chain. The new fits lowered the best available training NMSE in seven systems and raised it in one. The four-output library was already at capacity, so the rivalry probes stayed unchanged.</p>'+
    '<div class="callout"><h3>A close fit with two unresolved effects</h3><p>The linked junction fit r12 reached NMSE 3.22 × 10<sup>−7</sup>. Its phase rate is almost proportional to voltage. Yet the accumulator check examined a hidden state with a small decay term. The opposition check saw mixed signs. The conflict-free alternative r14 settled one more check but had NMSE 0.0715. The shared physical pathway remains unverified in both.</p><button data-case="junction">Inspect r12 and r14</button></div>';
  const traces=["routes","effects","analytic"];
  const methods=["Graph and process","With interventions","Require analytic support for positive effects"];
  const tests=data.controls;
  el("controlList").innerHTML=unique(tests.map(c=>c.pair)).map(id=>{
    const q=tests.filter(c=>c.pair===id);
    const t=q[0];
    const mark=q.map(x=>x.modes.effects.status===x.expected?"Correct":x.modes.effects.status==="unresolved"?"Open":"Wrong");
    return '<details><summary>'+safe(id)+' · '+caps(text(t.role))+' · '+text(t.property.split("/").at(-1))+' &nbsp; <small>'+mark.join(" / ")+'</small></summary>'+
      q.map(c=>'<div class="control"><div><strong>Known answer &nbsp; '+pill(c.expected)+'</strong><pre>dx/dt = Ax + bu\nA = '+safe(JSON.stringify(c.A))+'\nb = '+safe(JSON.stringify(c.b))+'</pre></div><div><p>'+safe(c.reason)+'</p>'+
        '<div class="tags">Graph '+pill(c.modes.routes.status)+' &nbsp; With intervention '+pill(c.modes.effects.status)+'</div><p class="small">'+text(c.modes.effects.basis)+'</p></div></div>').join("")+'</details>';
  }).join("");
  el("ablation").innerHTML=table(["Verification method","#Archived fits passing","#Fresh fits passing","#Fresh pools with a pass","#Full support"],
    ["formal",...traces].map((v,i)=>{
      const a=data.evaluations.primary[v],b=data.evaluations.fresh[v];
      return [safe(i===0?"Authors’ channel and route checks":methods[i-1]),a.declared.all_grades.supported||0,
        b.declared.all_grades.supported||0,b.declared.outcomes.supported||0,b.complete?.outcomes.supported??"—"];
    }));
  el("ablation").insertAdjacentHTML("afterend",'<p class="small">Admission already required the formal paths. With an unchanged interpretation, interventions changed 12 grades in the archive and 87 in the fresh panel. In both panels some conflicts became unresolved. A higher pass rate alone cannot measure verification accuracy.</p>');
  el("comparison").innerHTML=table(["Reader and scope","#Pass of 14 represented","#Pass of 8 conflicting","#Pass of 2 open","#No reading / 24"],
    ["qwen_declared","independent_declared","qwen_complete","independent_complete"].map(k=>{
      const row=data.agreement[k];
      const withheld=Object.entries(row).reduce((a,[z,n])=>a+(z.endsWith("interpretation_gap")?n:0),0);
      return [(k.startsWith("qwen")?"Qwen":"Supplied")+" · "+(k.endsWith("complete")?"full wording":"nonempty checks"),
        ...["represented","conflict","unresolved"].map(k=>row[k+" / supported"]||0),withheld];
    }));
  el("comparison").insertAdjacentHTML("afterend",'<p class="small">The two readings shared six distinct assertions. On the same equations, the verifier gave the same outcome in all '+Object.values(data.common).reduce((a,b)=>a+b,0)+' matched checks. This is a consistency test, not an independent estimate of accuracy.</p>');

  function bytes(text){
    const s=atob(text),a=new Uint8Array(s.length);
    for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);
    return a;
  }
  const blobs=new Map();
  async function unpack(type,id){
    const key=type+":"+id;
    if(!blobs.has(key)){
      const src=new Blob([bytes(data.blocks[type][id])]).stream().pipeThrough(new DecompressionStream("gzip"));
      blobs.set(key,await new Response(src).json());
    }
    return blobs.get(key);
  }
  function series(packed,event,target){
    const [ne,ny,n]=packed.shape;
    if(event>=ne||target>=ny||event<0||target<0)throw Error("Bad series request");
    const i=event*ny+target, off=2*i*n;
    packed.dv??=new DataView(bytes(packed.values).buffer);
    const base=packed.base[i],scale=packed.scale[i];
    let code=0;
    const v=[];
    for(let j=0;j<n;j++){
      code=(code+packed.dv.getUint16(off+2*j,true))&65535;
      v.push(base+code*scale);
    }
    return v;
  }
  const colors=["#182f42","#00816d","#ce6127"];
  const intervals=[
    ["Whole event",0,1],["First 10%",0,.1],["First half",0,.5],
    ["Middle half",.25,.75],["Second half",.5,1],["Last 10%",.9,1]
  ];
  function draw(block,which,event,target,both,interval,response=null){
    const c=block.curves, [_,left,right]=intervals[interval];
    const begin=response?.first??Math.round((c.time.length-1)*left);
    const end=response?.last??Math.round((c.time.length-1)*right);
    const t=c.time.slice(begin,end+1);
    const width=Math.max(250,Math.floor(which.clientWidth||600));
    const h=width>510?286:245, L=width>=460?76:60, R=18,T=17,B=40;
    const first=c.index.findIndex(i=>i>=begin),last=c.index.findLastIndex(i=>i<=end);
    function trace(values,start,stop,observed){
      const seq=series(values,event,target);
      if(!response)return seq.slice(start,stop+1);
      const k=observed?c.index.indexOf(response.base):response.base;
      if(k<0)throw Error("Missing reference");
      const off=response.controlled?series(values,response.off,target):null;
      return seq.slice(start,stop+1).map((v,i)=>v-seq[k]-(off?off[i+start]-off[k]:0));
    }
    const observed=trace(c.recorded,first,last,true);
    const indices=c.index.slice(first,last+1).map(i=>i-begin);
    const models=which.dataset.keys.split("|").filter(Boolean).map(q=>trace(c.predicted[q],begin,end,false));
    const values=observed.concat(...models);
    const radius=response?.radius||0;
    if(response)values.push(0,Math.min(...observed)-radius,Math.max(...observed)+radius);
    let a=Math.min(...values),b=Math.max(...values);
    const pad=(b-a || Math.max(1e-9,Math.abs(b)))*.095;
    a-=pad;b+=pad;
    const x=i=>L+(width-L-R)*(t[i]-t[0])/(t.at(-1)-t[0]);
    const y=v=>T+(h-B-T)*(b-v)/(b-a);
    const pt=(i,v)=>x(i).toFixed(2)+","+y(v).toFixed(2);
    let s='<svg role="img" aria-label="'+safe(c.targets[target]+" · "+c.events[event])+'" viewBox="0 0 '+width+' '+h+'" width="'+width+'" height="'+h+'">';
    if(response){
      if(radius){
        const band=sign=>observed.map((v,j)=>pt(indices[j],v+sign*radius));
        s+='<polygon fill="#d7e4ee" points="'+band(1).concat(band(-1).reverse()).join(" ")+'"/>';
      }
      s+='<path fill="none" stroke-dasharray="3 3" stroke="#6f807e" d="M'+L+','+y(0)+'H'+(width-R)+'"/>';
    }
    for(let i=0;i<=4;i++){
      const v=a+(b-a)*i/4, yy=y(v);
      s+='<path fill="none" stroke="#e4eaec" d="M'+L+','+yy+'H'+(width-R)+'"/><text text-anchor="end" x="'+(L-8)+'" y="'+(yy+4)+'">'+num(v,3)+'</text>';
    }
    const ticks=width>=500?5:3;
    for(let i=0;i<=ticks;i++){
      const j=Math.round((t.length-1)*i/ticks);
      s+='<text x="'+x(j)+'" text-anchor="'+(i===ticks?"end":i===0?"start":"middle")+'" y="'+(h-14)+'">'+num(t[j],4)+'</text>';
    }
    for(let i=0;i<models.length;i++){
      const path=models[i].map((v,j)=>pt(j,v)).join(" ");
      s+='<polyline points="'+path+'" stroke="'+colors[1+i]+'" fill="none" stroke-width="'+(i===0?2.9:2.2)+'" stroke-linejoin="round" '+(i===0?"":'stroke-dasharray="7 4"')+'/>';
    }
    const step=Math.ceil(observed.length/(width>500?85:45));
    for(let j=0;j<observed.length;j++){
      if(j%step===0 || j===observed.length-1)s+='<circle cx="'+x(indices[j])+'" cy="'+y(observed[j])+'" r="2.1" stroke="white" stroke-width=".65" fill="'+colors[0]+'"/>';
    }
    s+='<rect x="'+L+'" y="'+T+'" height="'+(h-B-T)+'" width="'+(width-L-R)+'" fill="transparent"/></svg>';
    which.innerHTML=s+'<div class="small live" aria-live="off">Time on horizontal axis · Dots show a subset of measurements. Point to inspect all sampled times.</div>';
    const svg=which.firstElementChild;
    svg.addEventListener("pointermove",ev=>{
      const xx=ev.clientX-svg.getBoundingClientRect().left;
      const u=t[0]+(xx-L)/(width-L-R)*(t.at(-1)-t[0]);
      const i=t.findIndex(v=>v>=u);
      const j=i<0?t.length-1:(i>0 && u-t[i-1]<t[i]-u?i-1:i), pos=indices.indexOf(j);
      which.lastElementChild.textContent="t = "+num(t[j],6)+"   ·   Observed "+(pos<0?"unsampled":num(observed[pos],6)+(radius?" ± "+num(radius):""))+(response?"   ·   Model ":"   ·   First ")+num(models[0][j],6)+(both?"   ·   Second "+num(models[1][j],6):"");
    });
  }
  function modelText(m){
    const e=m.eq;
    const lines=e.converted || [e.axes,e.equations,e.starts].map(x=>Array.isArray(x)?x.join("\n"):x).filter(Boolean).join("\n\n");
    return '<pre>'+safe(lines)+'</pre>';
  }
  const basis={active_bypass:"Active bypass",absence_by_structure:"Absent by structure",integration:"Numerical refinement inconclusive",
    analytic:"Analytic effect",graph:"Equation or graph",mixed_signs:"Both signs observed",opposite_on_grid:"Opposite direction on the grid",
    no_resolved_signal:"No resolved effect",training_grid:"Tested on the training grid",reachability:"Active path test",
    matched_schedules:"Compared matched schedules",no_matched_schedules:"No matching schedules",scope_or_resolution:"Inconsistent evidence"};
  const words={weakening:"Net weakening",negative_path:"Inhibitory path",path:"Influence",limited_production:"Production limited by depletion",
    positive_path:"Positive path",positive_relay:"Positive mediated effect",upstream:"Upstream state before target",
    opposition:"Opposes the input effect",accumulation:"Accumulating internal quantity",inhibitory_return:"Inhibitory return",
    adaptation:"Return toward baseline",shared_loss:"Loss shared by two states",formal_paths:"Public channels and pathways"};
  el("gaps").innerHTML=table(["System","What the verifier can ask","What remains open"],
    data.primary.filter(p=>p.incomplete.length).map(p=>{
      const bullets=Object.values(data.readings[p.key].bullets);
      const questions=bullets.flatMap(b=>b.answer.items.map(z=>z.property.split("/").at(-1)));
      return [rowlink("archive",p.key,p.name),questions.map(v=>safe(words[v]||v.replaceAll("_"," "))).join("<br>"),
        bullets.flatMap(b=>b.unencoded).map(safe).join("<br>")];
    }));
  function card(t,k,row,label){
    const m=t.models[k],reading=data.readings[t.program];
    const c=m.binding.map(q=>{
      const roles=q.source==="*"?"":safe(reading.aliases[q.source])+" → "+safe(reading.aliases[q.target]);
      const line=q.citation?safe(q.citation)+" · ":"";
      return '<div class="finding">'+pill(q.status)+' '+safe(words[q.kind]||q.kind)+'<br><span class="small">'+line+roles+
        (roles?" · ":"")+safe(q.basis?(basis[q.basis]||q.basis.replaceAll("_"," ")):"Structural contract")+'</span></div>';
    }).join("");
    const badge=m.open?'<p class="alert">'+(m.open.includes("axis_sign")?"The conclusion depends on the sign convention of a hidden coordinate.":"A named measured intermediate needs a separate check. A hidden state cannot establish that identity.")+'</p>':"";
    const marking=m.eligible?(m.near?"Within the forecast band":"Outside the forecast band"):"Audited outside the selection pool";
    return '<div><h3>'+safe(label)+' · '+safe(k)+'</h3><div class="tags">'+pill(m.grade)+
      '<strong> NMSE '+safe(num(m.loss,6))+'</strong></div><div class="small">'+marking+'</div>'+
      modelText(m)+badge+c+'<p class="small">Grades apply to the executable assertions only.</p></div>';
  }
  function readingUI(program){
    const spec=data.readings[program],parts=Object.entries(spec.bullets);
    return '<details><summary>Read the public mechanisms and the supplied interpretation</summary>'+
      parts.map(([line,q])=>'<div class="quote">'+safe(line)+' · '+safe(q.statement)+'</div><ul>'+
        q.answer.items.map(a=>'<li>'+safe(a.role)+' <code>'+safe(a.property)+'</code> — '+safe(q.basis[a.property].reason)+'</li>').join("")+
        '</ul>'+q.unencoded.map(s=>'<p class="alert">'+safe(s)+'</p>').join("")).join("")+
        '<p><b>Channel aliases</b> &nbsp; '+Object.entries(spec.aliases).map(([a,b])=>safe(a)+" = "+safe(b)).join(" &nbsp; · &nbsp; ")+'</p>'+
        '<pre>'+safe(JSON.stringify(spec.formal,null,2))+'</pre></details>';
  }
  const current={},sequence={};
  const sections={archive:"primary",probes:"fresh",participant:"linked"};
  const tableIDs={archive:"primaryTable",probes:"poolTable",participant:"links"};
  function update(area){
    const info=current[area],q=info.block;
    const v=id=>el(area+id).value;
    const key=v("First"),alt=v("Second");
    const event=Number(v("Time")),target=Number(v("Target"));
    const plot=el(area+"Plot");
    plot.dataset.keys=key+(alt?"|"+alt:"");
    const title=k=>(area==="participant"?(k.startsWith("Base ")?"":"Linked "):"")+k;
    const legend=["Measured",title(key),...(alt?[title(alt)]:[])];
    el(area+"Legend").innerHTML=legend.map((t,i)=>'<span><i class="key" style="background:'+colors[i]+'"></i>'+safe(t)+(i===2?" (dashed)":"")+'</span>').join("")+'<b>'+safe(q.curves.targets[target])+'</b>';
    draw(q,plot,event,target,!!alt,Number(v("Window")));
    el(area+"Cards").innerHTML='<div class="'+(alt?"cols two":"")+'">'+card(q,key,info.row,title(key)===key?"First model":"First · linked")+
       (alt?card(q,alt,info.row,title(alt)===alt?"Second model":"Second · linked"):"")+'</div>';
    if(q.contrasts){
      const controls=q.contrasts.map(c=>{
        const entry=k=>q.models[k].behavior.find(r=>r.contrast===c.key);
        const result=k=>pill(entry(k).grade)+" "+num(entry(k).replay);
        const names=q.curves.events;
        return [rowlink(area+"Time",names.indexOf(c.active),c.active)+" / "+rowlink(area+"Time",names.indexOf(c.control),c.control),
          safe(c.measure)+" · "+safe(c.target),num(entry(key).truth)+" "+safe(entry(key).unit),result(key),alt?result(alt):"—"];
      });
      el(area+"Contrasts").innerHTML='<h3>Independent response checks</h3><p class="small">Choose an event to plot it. Grades also account for timing where specified.</p><div class="scroll">'+table(["Events","Reading","Observed","First","Second"],controls)+'</div>'+
        '<details><summary>What was measured?</summary>'+q.contrasts.map(c=>'<p>'+safe(c.key)+' · '+safe(c.question)+'</p>').join("")+'</details>';
    }
  }
  function targetEvent(area){
    const q=current[area].block;
    let i=0;
    const id=q.curves.events[Number(el(area+"Time").value)];
    const c=q.contrasts?.find(t=>[t.active,t.control].includes(id));
    if(c)i=q.curves.targets.indexOf(c.target);
    if(i>=0)el(area+"Target").value=String(i);
    update(area);
  }
  function fail(err){
    el("problem").hidden=false;
    el("problem").textContent="Could not open a chart. Use a current browser with local gzip support. "+String(err);
    document.body.dataset.error=String(err);
  }

  async function show(area,id,scroll=false,preset={}){
    const ticket=sequence[area]=(sequence[area]||0)+1;
    const pane=el(area),prefix=sections[area];
    const archived=area==="archive", supplement=area==="participant";
    const row=(archived?data.primary:data.fresh).find(x=>(x.key||x.token)===id);
    const original=await unpack(prefix,id);
    const q={...original,models:{...original.models},curves:{...original.curves,predicted:{...original.curves.predicted}}};
    let ref="";
    if(supplement){
      const base=await unpack("fresh",id);
      for(const [k,v] of Object.entries(base.models)){
        const slot="Base "+k;
        q.models[slot]=v;q.curves.predicted[slot]=base.curves.predicted[k];
      }
      ref="Base "+base.result.declared.forecast;
    }
    if(ticket!==sequence[area])return;
    const full=q.result.complete,part=q.result.declared;
    const first=preset.first||q.original||full.forecast;
    const list=Object.keys(q.models).sort((a,b)=>q.models[a].loss-q.models[b].loss||a.localeCompare(b));
    const next=[ref,full.choice,part.choice,part.forecast,q.alternate?.alternative].find(k=>k&&k!==first);
    const alt=preset.second??next??(archived?list.find(k=>k!==first&&q.models[k].grade!=="supported"):"");
    if(!q.models[first]||(alt&&!q.models[alt]))throw Error("Missing model in "+id);
    const desc=k=>[k,(supplement&&!k.startsWith("Base ")?"Linked ":"")+k+"  ·  "+num(q.models[k].loss)+"  ·  "+labels[q.models[k].grade]];
    const selected=(area==="archive")?data.primary.map(x=>[x.key,x.name]):(supplement?data.paired.map(x=>[x.packet,nameOf(x.system)]):data.fresh.map(x=>[x.token,x.name]));
    const caption=archived?row.name:supplement?nameOf(row.system)+" · measured links":row.name;
    const solution=(scope,label)=>'<div class="tags"><strong>'+label+'</strong> &nbsp; '+pill(scope.status)+(scope.choice?' '+safe(scope.choice)+' · NMSE '+num(scope.choice_loss,5):"")+
      (scope.status==="provisional"?" · "+scope.min_unresolved+" unresolved":"")+'</div>';
    const menu=(code,label,wide=false)=>'<label class="'+(wide?"wide":"")+'">'+label+'<select id="'+area+code+'"></select></label>';
    const caution=full.status==="interpretation_gap"?'<p class="alert">No full endorsement. '+safe(Object.values(data.readings[q.program].bullets).flatMap(r=>r.unencoded)[0]||"At least one statement is not covered.")+'</p>':"";
    const warning=q.alternate&&q.alternate.alternative?'<p class="alert">Sign-sensitive result. The alternative '+safe(q.alternate.alternative)+' lacks that flag at training NMSE '+num(q.alternate.alternate_loss)+'. It is available in the model menu.</p>':"";
    const scrollItem=el(tableIDs[area]);
    scrollItem.querySelectorAll("[data-row]").forEach(o=>o.classList.toggle("selected",o.dataset.row===id));
    current[area]={block:q,row,id};
    pane.hidden=false;
    pane.innerHTML='<h3>'+safe(caption)+'</h3>'+solution(full,"Full mechanism")+solution(part,"Executable portion")+
      '<div class="small">Numerical forecast '+safe(full.forecast)+' · NMSE '+num(full.forecast_loss,5)+' &nbsp; | &nbsp; '+
      (archived?q.result.models+" audited fits, including "+q.result.pool+" in selection.":"Menus show distinct forecasts and scientific choices, including provisional ones.")+'</div>'+
      caution+warning+readingUI(q.program)+'<div class="viewOptions">'+menu("Case",archived?"System":"Condition")+menu("Window","Time window")+menu("First","First model · training NMSE and grade")+menu("Second","Compare with")+menu("Time","Training event")+menu("Target","Measured target")+'</div>'+
      '<div id="'+area+'Legend" class="legend"></div><div id="'+area+'Plot" class="plot"></div><div id="'+area+'Cards"></div><div id="'+area+'Contrasts"></div>';
    options(area+"Case",selected,id);
    options(area+"Window",intervals.map(([label],i)=>[i,label]),0);
    options(area+"First",list.map(desc),first);
    options(area+"Second",[["","No comparison"],...list.map(desc)],alt||"");
    const evt=q.contrasts?.find(c=>c.key===preset.contrast)?.active||q.contrasts?.[0]?.active;
    const event=preset.event??Math.max(0,q.curves.events.indexOf(evt));
    options(area+"Time",q.curves.events.map((k,i)=>[i,k]),event);
    options(area+"Target",q.curves.targets.map((k,i)=>[i,k]),0);
    el(area+"Case").onchange=e=>show(area,e.target.value).catch(fail);
    for(const v of ["First","Second","Target","Window"])el(area+v).onchange=()=>update(area);
    el(area+"Time").onchange=()=>targetEvent(area);
    targetEvent(area);
    if(scroll)pane.scrollIntoView({block:"start"});
  }
  const contrasts=data.sampling.cases;
  let sample,serial=0;
  function replot(){
    if(!sample)return;
    const {row,block,target}=sample;
    const index=Number(el("samplingPair").value),p=row.observations[index],key=el("samplingFit").value;
    const controlled=el("samplingMode").value==="controlled";
    const radius=data.sampling.q*row.sigma*Math.sqrt((controlled?2:1)*(p.base?2:1));
    const plot=el("samplingPlot");
    plot.dataset.keys=key;
    draw(block,plot,p.on,target,false,0,{...p,controlled,radius});
    const t=block.curves.time;
    const fit=row.responses[key];
    const verdict=!p.established?"Data inconclusive":fit[index]===p.established?"Direction and some return reproduced":fit[index]===0?"No clear simulated return":"Simulated return in the opposite direction";
    const view=controlled?"controlled":"absolute", measured=row.size.observed[index][view];
    const pct=v=>v==null?"undetermined":(v*100).toFixed(1)+"%";
    const bound=radius?(measured.lower===null?" · fraction uncertain":" · bounds "+pct(measured.lower)+" to "+pct(measured.upper)):"";
    el("sampleExtent").innerHTML="<b>Measured return "+pct(measured.fraction)+bound+"</b><b>Model return "+pct(row.size.simulations[key][index][view])+"</b>";
    el("samplingCaption").textContent=verdict+" in the joint test of both views. Displaying "+block.curves.targets[target]+" during the held input. Reference t = "+num(t[p.base],5)+", step starts at "+num(t[p.start],5)+", last measurement at "+num(t[p.last],5)+". "+(radius?"Band ±"+num(radius,4)+" at sampled times.":"Measurements are exact.");
    el("samplingJump").onclick=()=>show("probes",row.packet,true,{event:p.on,first:key,second:""}).catch(fail);
  }
  async function sampleCase(){
    const id=++serial;
    const row=contrasts[Number(el("samplingCase").value)];
    const block=await unpack("fresh",row.packet);
    if(id!==serial)return;
    const c=block.curves,names=data.readings[block.program].aliases;
    const keys=Object.keys(c.predicted);
    const lead=row.choice||block.result.complete.forecast;
    const title=k=>k+(k===row.choice?" · Scientific lead":"")+(k===block.result.complete.forecast?" · Forecast":"");
    options("samplingFit",keys.map(k=>[k,title(k)]),lead);
    options("samplingPair",row.observations.map((p,i)=>[i,c.events[p.on]+" / "+c.events[p.off]+(p.established?"":" · Inconclusive")]),0);
    sample={row,block,target:c.targets.indexOf(names[row.target])};
    replot();
  }
  const start=contrasts.findIndex(r=>r.choice&&r.sigma>0&&r.established===r.pairs);
  options("samplingCase",contrasts.map((r,i)=>[i,r.condition]),Math.max(start,0));
  el("samplingCase").onchange=()=>sampleCase().catch(fail);
  for(const id of ["samplingMode","samplingFit","samplingPair"])el(id).onchange=replot;
  const chosen=(id)=>data.primary.find(x=>x.system===id).key;
  const freshId=(name)=>data.fresh.find(x=>x.name===name).token;
  // These are reporting links to post-decision examples. They cannot score or select.
  const examples={
    reaction:["archive",chosen("A5"),{second:"refit-07-1",contrast:"order"}],
    incubation:["archive",chosen("A8"),{}],
    mesh:["archive",chosen("A1"),{second:"j03"}],
    rivalry:["probes",freshId("A7_canonical_named_hard_s2"),{}],
    provisional:["probes",freshId("chemotaxis_canonical_named_hard_p05_r2"),{}],
    orientation:["probes",freshId("A2_canonical_anonymous_hard"),{}],
    junction:["participant",freshId("A3_canonical_named_easy"),{second:"r14"}]
  };
  function example(id,scroll){
    const [area,key,params]=examples[id];
    return show(area,key,scroll,params);
  }
  document.addEventListener("click",ev=>{
    const button=ev.target.closest("button");
    if(!button)return;
    const d=button.dataset;
    if(d.case)example(d.case,true).catch(fail);
    if(d.view==="archiveTime"){
      el(d.view).value=d.key;targetEvent("archive");el("archivePlot").scrollIntoView({block:"center"});
    }else if(d.view)show(d.view,d.key,true).catch(fail);
  });
  for(const id of ["byGroup","bySystem","byResult","changed"])el(id).onchange=()=>{
    const rows=poolTable();
    if(!rows.length){el("probes").hidden=true;return;}
    show("probes",rows[0].token).catch(fail);
  };
  let timer;
  window.addEventListener("resize",()=>{
    clearTimeout(timer);
    timer=setTimeout(()=>{for(const a of Object.keys(current))if(!el(a).hidden)update(a);replot();},110);
  });
  Promise.all([sampleCase(),...["reaction","rivalry","junction"].map(x=>example(x,false))]).then(()=>{
    document.body.dataset.ready="yes";
  }).catch(fail);
})();
