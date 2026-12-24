"use strict";
const $ = (id) => document.getElementById(id);
const {summary:S, cases:all, seeds, digest} = JSON.parse($("payload").textContent);
const A=["D","L","LF"], colors={observed:"#1d2f3a", D:"#3861ad",L:"#b75213",LF:"#047b6c",preferred:"#047b6c",rival:"#8a4694"};
const label={observed:"Observed",D:"D",L:"L",LF:"LF",preferred:"Preferred",rival:"Alternative"};
const groups={physical:"Measured devices",included:"Law in fixed menu", outside:"Law outside fixed menu",transfer:"New draws of earlier families",simulated:"All simulated systems"};
const order=Object.keys(groups).filter(g=>S.panels[g]);
function el(tag,text,cls){
  const item=document.createElement(tag);
  if(text!=null) item.textContent=String(text);
  if(cls) item.className=cls;
  return item;
}
function view(id,...items){$(id).replaceChildren(...items);}
function say(id,s){$(id).textContent=s;}
function options(id,pairs){view(id,...pairs.map(([value,name])=>new Option(name,value)));}
function table(id,heads,rows){
  const t=el("table"),h=t.createTHead().insertRow(),b=t.createTBody();
  heads.forEach(val=>{
    const [title,note]=Array.isArray(val)?val:[val],cell=el("th",title);
    if(note) cell.append(el("span",note)); h.append(cell);
  });
  rows.forEach(row=>{const tr=b.insertRow(); row.forEach(item=>{
    const td=tr.insertCell(); if(item instanceof Node) td.append(item);else td.textContent=String(item);
  });});
  view(id,t);
}
function num(x,p=4){
  if(!Number.isFinite(x))return "—";
  if(x===0)return "0";
  if(Math.abs(x)<0.0001 || Math.abs(x)>=1e4) return x.toExponential(p-1);
  return Number(x.toPrecision(p)).toString();
}
function signed(x){return (x>0?"+":"")+num(x,3);}
const big=x=>x.toLocaleString("en-US");
const badge=(a,s)=>{const e=el("span",s,a);e.dataset.arm=a;return e;};
let method="score", selected=0, focus=0, hover2=0;
const item=()=>all[selected], seed=()=>$("seed").value, code=a=>a==="D"?a:a+seed();
const choice=()=> $("compare").value, idx=()=>Number($("event").value);
const longName=t=>t.data.system+(t.outputCount>1?" · output "+(t.data.output+1):"");
const grab=(sys)=>all.findIndex(c=>c.data.system===sys);
const strata=(g)=>S.panels[g][method];
function jump(j){
  selected=(j+all.length)%all.length;
  $("systems").value=selected;
  refresh(true); $("scrolldetail").scrollIntoView({block:"start"});
}
function go(name){
  const btn=el("button",name,"link");btn.onclick=()=>jump(grab(name));return btn;
}
function compareResults(){
  const p=choice();
  table("pairs",["Systems",["Lower","first wins"],"Tied",["Higher","second wins"],"Mean difference","95% paired interval"],
   order.map(g=>{
    const z=strata(g)[p];return [groups[g],z.lower,z.tie,z.higher,signed(z.difference),
      z.interval?z.interval.map(signed).join(" to "):"Individual results below"];
   }));
  table("deviceTable",["Device",...A,["Δ NMSE",p.replace("-"," minus ")]],
    S.systems.filter(v=>v.group==="physical").map(v=>{
      const q=v[method],[a,b]=p.split("-");return[go(v.system),...A.map(k=>badge(k,num(q[k]))),signed(q[a]-q[b])];
    }));
  $("devices").hidden=!S.panels.physical;
}
function totals(){
  const p=method==="score";
  $("primary").setAttribute("aria-pressed",p);
  $("exact").setAttribute("aria-pressed",!p);
  const headlines=[];
  for(const g of ["physical","simulated"]){
    if(!S.panels[g])continue;
    const pair=strata(g)["LF-D"];
    headlines.push("Across "+strata(g).n+(g==="physical"?" devices":" simulated systems")+", LF had lower error on "+pair.lower+", tied on "+pair.tie+" and had higher error on "+pair.higher+" relative to D.");
  }
  say("headline",headlines.join(" "));
  table("summaryTable",["Systems","Count",...A.map(a=>[a,"mean NMSE"]),...A.map(a=>[a,"median NMSE"])],
   order.map(g=>{
     const q=strata(g);return [groups[g],q.n,...["mean","median"].flatMap(f=>A.map(a=>badge(a,num(q[f][a]))))];
   }));
  say("budgetInfo",p?"Primary comparison. Every method had 24 candidate slots and up to 24 parameter trials per slot. A fixed term can need just one solve.":
   "Sensitivity comparison. Each output gets the smallest number of actual parameter trials used across the three methods and both seeds. The same selection rule is applied to those trial prefixes.");
  compareResults();
}
function resources(){
 const data=S.audit.all,provider=S.provider;
 const controls=["included","outside"].filter(g=>S.audit[g]);
 const metrics=[["Exact driver","chosen_driver"],["Driver + memory","chosen_role"],["Also map side","chosen_placement"],["Also map shape¹","true_single_map"],["Both roles","both_roles"],["Only those roles","exact_roles"]];
 table("roleTable",["Law","Method","Runs",...metrics.map(x=>x[0])],
  controls.flatMap(g=>A.map(a=>{
    const row=S.audit[g][a];
    return [groups[g],badge(a,a),row.controlled,...metrics.map(([_,field])=>row.truth[field])];
  })));
 const statements=controls.map(g=>{
   const u=S.audit[g].LF;
   return groups[g]+" · Qwen named the main driver and response in "+u.truth.nominated_role+" of "+u.controlled+" draws. Both step predictions were correct on "+u.truth.correct_both+" of "+u.truth.specified_both+" occasions when it gave both for that exact path.";
 });
 if(S.audit.outside){
   statements.push("On the outside laws, Qwen made the true map available on the correct path "+S.audit.outside.LF.truth.specific_suggestion+" times out of "+S.audit.outside.LF.controlled+".");
 }
 statements.push("¹ Shape checks compare a single map numerically after alignment of input units, overall gain and offset. This test omits sums of terms and does not check exact rates or gain magnitudes. The same deterministic fit appears in both seed comparisons.");
 say("coverage",statements.join(" "));
 const metrics2=[
  ["Paired output runs",u=>u.n],
  ["Candidate slots",u=>u.charges.slots],
  ["Actual parameter trials",u=>u.charges.calls],
  ["Invalid parameter trials",u=>u.charges.invalid],
  ["Equal-count replay",u=>u.exact_budget],
  ["Ordinary columns screened per round",u=>u.charges.native_screen],
  ["Extra columns screened per round",u=>u.charges.extra_screen],
  ["Slots reserved for accepted nominations",u=>u.routes.invited],
  ["Runs retaining a sponsored term",u=>u.nominated_retained],
  ["Runs retaining a distinct new map",u=>u.form_changed],
  ["Runs with a plausible alternative graph",u=>u.has_rival],
  ["Alternative differs by > 0.05 training SD (RMS)",u=>u.different_prediction],
  ["Records with a forecast fallback",u=>u.issues],
  ["Mean number of hidden coordinates",u=>Number(u.avg_states.toFixed(2))]
 ];
 table("resourceTable",["Primary study, both seeds",...A],metrics2.map(([k,f])=>[k,...A.map(a=>big(f(data[a])))]));
 const calls=provider.forms.requests+provider.states.requests,tokens=provider.forms.tokens+provider.states.tokens;
 say("resourceNote","Qwen3.8-27B supplied "+provider.states.nominations+" eligible state nominations. The runtime accepted "+(provider.status.usable||0)+" extra suggestions on nominated paths and counted "+provider.families.length+" numerically distinct mathematical families. The study used "+big(calls)+" requests and "+big(tokens)+" tokens. D is charged once per seed. Matched fitting budgets exclude screening and model inference.");
}
function plot(id,read,series,lines,index){
  const canvas=$(id), rect=canvas.getBoundingClientRect(),w=rect.width,h=rect.height;
  if(w<=0||h<=0)return;
  const dpr=Math.min(window.devicePixelRatio||1,3);
  canvas.width=w*dpr;canvas.height=h*dpr;
  const c=canvas.getContext("2d");c.scale(dpr,dpr);
  const l=w>480?80:60,t=17,r=w-15,b=h-30;
  let lo=Infinity,hi=-Infinity;
  for(const [key,arr] of lines)for(const v of arr){lo=Math.min(v,lo);hi=Math.max(v,hi);}
  if(!lines.length){say(read,"Select a curve to inspect the forecast.");return;}
  const margin=(hi-lo||Math.abs(hi)*.05||1)*.075;hi+=margin;lo-=margin;
  const tx=x=>l+(r-l)*(x-series[0])/Math.max(1,series.at(-1)-series[0]);
  const ty=y=>b-(b-t)*(y-lo)/(hi-lo);
  c.font=(w>480?"12":"10")+"px system-ui";c.textAlign="right";c.textBaseline="middle";
  for(let j=0;j<=4;j++){
    const y=(hi-lo)*j/4+lo;
    c.strokeStyle="#dce4e5";c.lineWidth=1;c.beginPath();c.moveTo(l,ty(y));c.lineTo(r,ty(y));c.stroke();
    c.fillStyle="#355567";c.fillText(num(y,4),l-9,ty(y));
  }
  const jumps=w>500?7:4;
  for(let j=0;j<=jumps;j++){
    const v=series[Math.round((series.length-1)*j/jumps)];
    c.textAlign=j===jumps?"right":"center";c.fillText(v,tx(v),b+18);
  }
  for(const [key,arr] of lines){
    c.strokeStyle=colors[key];c.lineWidth=key==="observed"?2.6:key==="D"?2.8:2.1;
    c.setLineDash(key==="L"?[8,4]:key==="LF"||key==="rival"?[3,3]:[]);
    c.lineJoin="round";c.beginPath();
    for(let i=0;i<series.length;i++){
      if(i)c.lineTo(tx(series[i]),ty(arr[i]));else c.moveTo(tx(series[i]),ty(arr[i]));
    }
    c.stroke();
  }
  index=Math.min(series.length-1,Math.max(0,index||0));
  const x=tx(series[index]);
  c.strokeStyle="#456172";c.lineWidth=1;c.setLineDash([4,3]);c.beginPath();c.moveTo(x,t);c.lineTo(x,b);c.stroke();c.setLineDash([]);
  view(read,el("span","Sample "+series[index]));
  for(const [key,arr] of lines){
    c.fillStyle=colors[key];c.beginPath();c.arc(x,ty(arr[index]),4,0,2*Math.PI);c.fill();c.strokeStyle="white";c.stroke();
    const cap=el("b",label[key]+" "+num(arr[index],5));cap.style.color=colors[key];$(read).append(cap);
  }
  canvas.onpointermove=(e)=>{
    if(e.pointerType==="touch")return;
    const dx=e.clientX-canvas.getBoundingClientRect().left;
    let near=0;for(let j=1;j<series.length;j++)if(Math.abs(tx(series[j])-dx)<Math.abs(tx(series[near])-dx)) near=j;
    if(id==="forecast"){focus=near;$("position").value=focus;replot();}else{hover2=near;plotAlt();}
  };
}
function gap(){return item().data.paired[choice()+"-"+seed()];}
function examples(){
  const menu=[];
  for(let j=0;j<all.length;j++){
    for(const s of seeds){
      const results=all[j].data.answers,v=results["LF"+s],rival=v.alternative;
      menu.push({j,s,improve:results.D.score.mean-v.score.mean,
        gain:results["L"+s].score.mean-v.score.mean,
        novel:v.profile.extra_distinct>0,delta:rival?rival.rms:0});
    }
  }
  function add(text,choices,key,sign=1,alt=false){
     const v=choices.slice().sort((u,v)=>sign*(v[key]-u[key]))[0];
     if(!v||v[key]*sign<=1e-12)return;
     const btn=el("button",text+" · "+longName(all[v.j]));
     btn.onclick=()=>{
       $("seed").value=v.s;
       $("compare").value=key==="gain"?"LF-L":"LF-D";
       $("alternate").value="LF";
       method="score"; totals(); jump(v.j);
       if(alt)$("rivals").scrollIntoView({block:"start"});
       else if(!$("gap").disabled)$("gap").click();
     };
     $("exampleNav").append(btn);
  }
  add("Largest gain",menu,"improve");
  add("Largest loss",menu,"improve",-1);
  add("Added function helps versus L",menu.filter(v=>v.novel),"gain");
  add("Largest gap between plausible LF graphs",menu,"delta",1,true);
  $("examples").hidden=!$("exampleNav").childElementCount;
}
function replot(){
  const line=item().records[idx()];
  const visible=[];
  if($("observed").checked)visible.push(["observed",line.v.observed]);
  for(const a of A)if($("show"+a).checked)visible.push([a,line.v[code(a)+(method==="score"?"_refit":"_prefix")]]);
  plot("forecast","reading",line.i,visible,focus);
}
function graphPicker(){
  const selectedEvent=idx(),cur=item(),i=cur.records[selectedEvent].i;
  const field=method==="score"?"profiles":"exact";
  const targets=cur.data.answers;
  const active=A.map(a=>!$("show"+a)||$("show"+a).checked);
  view("outcomes",...A.map((a,j)=>{
    const o=targets[code(a)],s=o[method],entry=el("div",null,"card "+a);
    const text=el("label"),check=el("input");
    check.type="checkbox";check.id="show"+a;check.checked=active[j];check.onchange=replot;
    text.append(check,document.createTextNode(" "+a+" · record NMSE"));
    const m=cur[field][code(a)],warning=method==="score"?o.issues:o.prefix_issues;
    entry.append(text,el("div",num(s.events[selectedEvent]),"stat"),el("div","All records "+num(s.mean)+" · "+m.budget.calls+" trials","small"));
    if(warning.length)entry.append(el("p",warning.length+" fallback record(s)","small"));
    return entry;
  }));
  $("position").max=i.length-1;focus=Math.round(i.length*.54);$("position").value=focus;
  $("gap").hidden=method!=="score";
  const g=gap(),[a,b]=choice().split("-");
  say("axis","Horizontal axis in samples · Δt = "+num(cur.data.dt,6)+(cur.data.group==="physical"?" seconds":" time units"));
  say("comparePoint",method==="score"?"Largest predicted difference for "+a+" versus "+b+" occurs in record "+(g.event+1)+", sample "+(g.tick+cur.cut)+". "+a+" predicts "+num(g.left)+", "+b+" predicts "+num(g.right)+" and the recorded value is "+num(g.observed)+".":"The sensitivity run stops at the same number of paid parameter trials for every method on this output. The figure uses the selected equations at that cutoff.");
  $("gap").disabled=g.peak<1e-10;
  if(method==="score"&&$("gap").disabled)say("comparePoint",a+" and "+b+" give the same forecasts to numerical precision throughout this reserve. The supplied records cannot separate them by their predictions.");
  replot();
}
function explain(){
 const cur=item(),field=method==="score"?"profiles":"exact";
 const scaled=cur.scale.map((v,i)=>"x"+(i+1)+" = input "+(i+1)+" / "+num(v,6));
 say("notation","Each prime means a derivative with respect to sample time t / Δt. All hidden states start at zero. "+scaled.join(", ")+". Equations use rounded coefficients.");
 view("equations",...A.map(a=>{
    const m=cur[field][code(a)],d=el("div",null,"card "+a);
    d.append(el("strong",a+" · "+m.terms.length+" terms"),el("p",m.branch?"Selected slot "+m.branch+" of "+m.budget.slots:"Constant model","small"),el("pre",m.equation));
    m.terms.forEach((t,i)=>{
      const ext=m.effects[i].extended;
      const cause=m.sponsors[i]?"Qwen hypothesis "+m.sponsors[i]:"Numerical rank";
      d.append(el("div","h"+(i+1)+" · "+cause+" · "+t.mode+(ext?" · additional map":""),"small spacer"));
    });
    return d;
 }));
 const f=cur.data.answers[code("LF")].truth;
 $("simulator").hidden=!cur.data.law;
 if(f){
   const results=A.map(a=>{
     const m=cur[field][code(a)],match=m.terms.some(t=>t.driver===f.role[0]&&t.mode===f.role[1]);
     return a+(match?" retained":" missed")+" this route";
   });
   say("simulator","Scoring key · The simulated main path uses "+f.role[0]+" → "+f.role[1]+" with "+cur.data.law+" as its map. "+results.join(". ")+". A correct path alone leaves the functional form and parameters open.");
 }else if(cur.data.law){
   say("simulator","Scoring key · Independent simulator with "+cur.data.law+" dynamics. The parameters and inputs are fresh. The project had used this type of system before.");
 }
 const states=cur.proposals[seed()];
 view("proposals");
 if(!states.length)say("proposals","No usable proposal. Both hybrids used ordinary search.");
 states.forEach((s,i)=>{
   const note=el("div",null,"note hyp"),left=el("div"),right=el("div");
   left.append(el("h3",(i+1)+" · "+s.name),el("p",s.hypothesis));
   left.append(el("span",s.driver+" → "+s.mode,"tag"),el("span",s.sign+" · doubling "+s.doubling,"tag"));
   for(const a of A){
     const m=cur[field][code(a)],rows=[];
     m.terms.forEach((v,j)=>{
       if(v.driver!==s.driver||v.mode!==s.mode)return;
       const effect=m.effects[j],claim=effect.claims.find(r=>r.id===i+1);
       const tag=claim&&claim.specified?(claim.match?"agrees":"disagrees"):"no step claim";
       rows.push("h"+(j+1)+" · "+effect.pulse.sign+" · peak ratio "+num(effect.pulse.ratio,3)+(a==="D"?"":" · "+tag));
     });
     const p=el("p",null,"small");p.append(badge(a,a+"  "),document.createTextNode(rows.length?rows.join(" / "):"No matching path in the selected model.")); right.append(p);
   }
   const ops=cur.forms[code("LF")].filter(f=>f.route==="h"+(i+1));
   if(ops.length)right.append(el("pre",ops.map(o=>o.raw+"  ·  "+o.status+(o.match?" with "+o.match:"")).join("\n")));
   else right.append(el("p","No additional map offered.","small"));
   note.append(left,right);$("proposals").append(note);
 });
}
function plotAlt(){
 if($("rivalBox").hidden)return;
 const rec=item().alternatives[code($("alternate").value)];
 plot("second","secondReading",rec.i,["observed","preferred","rival"].map(k=>[k,rec.v[k]]),hover2);
}
function alternate(){
 const a=code($("alternate").value),answer=item().data.answers[a],r=answer.alternative;
 $("rivalBox").hidden=!r;
 if(!r){
    say("rivalText","No other usable graph survived the internal selection band for this output and seed. This does not imply a unique physical explanation.");
    return;
 }
 const c=item(),eq=c.profiles[a].other;
 hover2=c.alternatives[a].i.indexOf(r.tick+c.cut);
 say("rivalText","Record "+(r.event+1)+" contains the largest gap at sample "+(r.tick+c.cut)+". The preferred model predicts "+num(r.left)+" and its alternative "+num(r.right)+". The observation was "+num(r.observed)+". Across the reserve, their predictions differ by "+num(r.rms,3)+" training SD in RMS. Their NMSEs are "+num(r.preferred_loss)+" and "+num(r.alternative_loss)+", respectively.");
 view("rivalEquations",...["selected","alternative"].map((k,j)=>{
  const d=el("div");d.append(el("b",j?"Alternative":"Preferred before refitting"),el("pre",eq[k]));return d;
 }));
 plotAlt();
}
function refresh(newCase){
 const cur=item();
 if(newCase)options("event",cur.records.map((_,i)=>[i,(i+1)+" / "+cur.records.length]));
 say("task",cur.task);
 say("caseTitle",longName(cur)+" · "+groups[cur.data.group]);
 explain();graphPicker();alternate();
}
function budget(x){method=x;totals();refresh(false);}
$("primary").onclick=()=>budget("score");
$("exact").onclick=()=>budget("prefix");
$("compare").onchange=()=>{compareResults();graphPicker();};
$("systems").onchange=()=>{selected=Number($("systems").value); refresh(true);};
$("event").onchange=graphPicker;
$("seed").onchange=()=>refresh(false);
$("alternate").onchange=alternate;
$("observed").onchange=replot;
$("position").oninput=()=>{focus=Number($("position").value);replot();};
$("back").onclick=()=>jump(selected-1);
$("next").onclick=()=>jump(selected+1);
$("gap").onclick=()=>{
  const g=gap(); $("event").value=g.event; graphPicker();
  focus=item().records[g.event].i.indexOf(g.tick+item().cut);
  $("position").value=focus;replot();
};
options("systems",all.map((v,i)=>[i,longName(v)+" · "+groups[v.data.group]]));
options("seed",seeds.map(s=>[s,s]));
const initial=new URLSearchParams(location.hash.slice(1));
const found=all.findIndex(v=>v.key===initial.get("case"));
if(found>=0){selected=found;$("systems").value=found;}
if(seeds.map(String).includes(initial.get("seed")))$("seed").value=initial.get("seed");
if(["L","LF","D"].includes(initial.get("arm")))$("alternate").value=initial.get("arm");
totals();resources();examples();refresh(true);
if(found>=0&&initial.has("focus")){$("gap").click();$("scrolldetail").scrollIntoView({block:"start"});}
say("footer","Study record "+digest.slice(0,16)+" · Local inspection only. Source data remain with their original providers.");
window.onresize=()=>{replot();plotAlt();};
window.onbeforeprint=window.onresize;
