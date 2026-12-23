"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
const q = data.summary;
const names = {graph:"Constructed graphs", energy:"Magnitude only", broad:"Earlier broad bank",
  small:"Small fixed bank",linear:"Linear drives",single:"One graph per behavior",
  dense:"All available terms",hybrid:"Graph and broad mixture", graph_exchange:"Graphs, event permutations",
  broad_exchange:"Broad, event permutations",graph_posterior:"Graph 95% cutoff",broad_posterior:"Broad 95% cutoff"};
const strata = {return:"Strong return",mixed:"Mixed",weak:"Weak return",persistent:"Sustained",alphabet:"Paired · limited levels",gated:"Paired · inactive gate",tied:"Paired · tied inputs"};
const classes={N:"No influence",C:"Current only",H:"Lasting influence"};
const calls=["All three remain possible","An effect is required, its timing is unresolved","A lasting effect is required"];
const labels = {influence_required:"An effect is required",influence_forbidden:"An effect is forbidden",unspecified:"No statement about this input",current_only:"Only the current value matters",current_or_history:"Immediate or lasting influence"};
const examples=[
  ["c1f6a495","Clear memory","This simple example shows a response that survives the end of a pulse."],
  ["fc95e9ce","Added detection","Both comparison methods left this case unresolved. The graph comparison detected memory even though the overall fit was poor."],
  ["009f7926","Overconfident weights","This weak influence was genuine. The weights strongly favored absence, while the protected decision left the question open."],
  ["84303301","Identical observations","Another system has a different true mechanism and exactly the same noiseless measurements on these schedules."],
  ["289d04a0","Wrong exclusion","The independent noise happened to resemble a lasting response. This was one of the three mistaken exclusions."]];
const fixed=(x,d=3)=> x===null?"—":x.toFixed(d).replace("-", "−");
const signed=x=>(x>0?"+":"")+fixed(x);
const n=x=>x.toLocaleString("en-US");
const small=v=> v===null?"—":v===0?"0":Math.abs(v)<.001?v.toExponential(2):fixed(v);
function node(tag,txt,cls) {
  const t=document.createElement(tag);
  if(txt!==undefined)t.textContent=txt;
  if(cls)t.className=cls;
  return t;
}
function row(container,values,cls) {
  const t=node("tr",undefined,cls);
  for(const x of values)t.append(node("td",String(x)));
  $(container).append(t);
}
function option(id,v,label) {
  $(id).add(new Option(label,v));
}
for (const [i,h] of Object.keys(classes).entries())row("matrix",[classes[h],...q.methods.graph.matrix[i],96]);
row("matrix",["All systems",159,99,30,288],"primary");
for(const k of Object.keys(names)) {
  const a=q.methods[k],p=q.probabilities[k];
  row("methods",[names[k],a.ban_power.k, a.memory_power.k, a.false.k,a.silent.k,a.units,p?p.issued:"—",p?fixed(p.disclosed_ab.brier):"—"],k==="graph"?"primary":k.endsWith("posterior")?"alertrow":"");
  if(["graph","energy","broad","small"].includes(k)){
    const block=node("div",undefined,"barset"),line=node("div",undefined,"line");
    for(const [tag,v] of [["b",a.ban_power.k],["i",a.memory_power.k]]){
      const el=node(tag);el.style.width=(100*v/288)+"%";line.append(el);
    }
    block.append(node("span",names[k]),line,node("strong",a.units));$("scores").append(block);
  }
}
for(const k of ["energy","broad"]){
  const r=q.primary_contrasts[k];
  row("intervals",["Graphs vs "+names[k].toLowerCase(),[r.gain,288-r.gain-r.loss,r.loss].join(" / "),signed(r.reward_difference),"["+r.interval.map(signed).join(", ")+"]"]);
}
function design(label,u,gain,style){
  const a=u.power.all,b=u.history_power.all;
  row("designs",[label,a.hits+" / "+a.n,b.hits+" / "+b.n,fixed(b.known_direction_total,2),gain>0?"+"+gain:gain],style);
}
for(const k of Object.keys(strata)){
  const d=q.groups.stratum[k];
  design(strata[k],d.limits,d.units.graph-d.units.energy);
}
design("All systems",q.limits,26,"primary");
const ctx=$("figure");
const ink="#153344",blue="#2850a0",rust="#a44118",green="#006755",muted="#496773";
function svg(tag,props,text){
  const el=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [k,v] of Object.entries(props))el.setAttribute(k,String(v));
  if(text!==undefined)el.textContent=text;
  ctx.append(el);
  return el;
}
function line(x,y,X,Y,color,width=1,dash="") {
  svg("line",{x1:x,y1:y,x2:X,y2:Y,stroke:color,"stroke-width":width,"stroke-dasharray":dash});
}
function text(x,y,txt,anchor="start",sz=13,col=muted,weight=450) {
  svg("text",{x,y,"font-size":sz,fill:col,"font-weight":weight,"text-anchor":anchor},txt);
}
function draw(c,p,index){
  ctx.replaceChildren();
  const w=Math.max(280,ctx.clientWidth||900),narrow=w<545;
  const left=narrow?48:69,right=w-14,top=39,dh=72,dy=162,yh=narrow?184:204,base=dy+yh;
  ctx.setAttribute("viewBox","0 0 "+w+" "+(base+49));
  ctx.setAttribute("width",w);ctx.setAttribute("height",base+49);
  const T=c.clock,xf=i=>left+(right-left)*T[i];
  const curr=p.c[index],hist=p.h[index],sd=Math.SQRT2*c.sd;
  const d=Math.max(.1,...p.input.map(Math.abs))*1.15;
  const yr=Math.max(1.96*sd,...[...p.observed,...p.truth,...curr,...hist].map(Math.abs))*1.14;
  const yu=v=>top+dh*(1-v/d)/2,yy=v=>dy+yh*(1-v/yr)/2;
  const number=v=>Math.abs(v)<1?fixed(v,2):fixed(v,1);
  const axes=(y,h,f,range,label)=>{
    text(1,y-16,label,"start",14,ink,630);
    for(const v of [range,0,-range]){
      line(left,f(v),right,f(v),v===0?"#8da2aa":"#d9e1e5",v===0?1.2:1);
      text(left-7,f(v)+4,v===0?"0":number(v),"end",12);
    }
  };
  let since=false;
  for(let i=0;i<T.length-1;i++){
    if(since&&p.input[i]===0)svg("rect",{x:xf(i)-.1,y:top,width:xf(i+1)-xf(i)+.3,height:base-top,fill:"#e5f3ed"});
    if(p.input[i]!==0)since=true;
  }
  axes(top,dh,yu,d,"Input difference   ·   "+c.source);
  axes(dy,yh,yy,yr,"Output difference   ·   y");
  const ticks=narrow?4:8;
  for(let j=0;j<=ticks;j++){
    const x=left+(right-left)*j/ticks;
    line(x,base,x,base+5,muted);
    text(x,base+20,(j/ticks).toFixed(3).replace(/\.?0+$/,"")||"0",j===ticks?"end":"middle",12);
  }
  text((right+left)/2,base+42,"Time","middle",13,ink);
  function trace(a,f,color,dash,width,step=false){
    let path="M"+xf(0)+","+f(a[0]);
    a.slice(1).forEach((v,i)=>{path+=(step?" H"+xf(i+1)+" V"+f(v):" L"+xf(i+1)+","+f(v));});
    svg("path",{d:path,stroke:color,"stroke-width":width,"stroke-dasharray":dash,
       "stroke-linejoin":"round",fill:"none"});
  }
  trace(p.input,yu,ink,"",2.5,true);
  trace(curr,yy,rust,"",2.2,true);trace(hist,yy,blue,"",2.8);trace(p.truth,yy,green,"6 4",2.5);
  for(let j=0;j<T.length;j++){
    const pt=svg("circle",{cx:xf(j),cy:yy(p.observed[j]),r:narrow?3:3.7,fill:ink,stroke:"white","stroke-width":1});
    const tip=document.createElementNS(pt.namespaceURI,"title");
    tip.textContent="t = "+fixed(T[j])+"   observed "+fixed(p.observed[j])+"   current "+fixed(curr[j])+"   memory "+fixed(hist[j])+"   true "+fixed(p.truth[j]);
    pt.append(tip);
  }
  const ret=p.input.findIndex((v,i)=>i>0&&v===0&&p.input[i-1]!==0);
  let msg="Event "+(p.i+1)+" minus event "+(p.j+1)+". Other inputs are identical. A no-influence graph predicts zero throughout. ";
  if(ret>0){
    msg+="Green shading marks equal inputs after earlier differences. At t = "+fixed(T[ret])+", the observed difference was "+fixed(p.observed[ret])+", the memory forecast "+fixed(hist[ret])+" and the current-only forecast zero. ";
  } else msg+=since?"Here the inputs do not return to the same level. ":"The queried input was identical in these events. ";
  $("caption").textContent=msg+"The noise SD of each observed difference after the start is "+fixed(sd)+". Lines connect values at the sampled times. The dashed evaluator curve was unavailable during fitting and assessment.";
}
function recommendation(q,d){
  switch(q.action){
    case "propose_relaxation": return "Challenge the restriction. "+(d===2?"Allow a lasting response.":"Allow an effect, leaving its timing open.");
    case "propose_missing_response": return d===2?"Propose requiring an effect that can persist.":"Propose requiring influence. Its timing remains open.";
    case "resolve_ambiguity":return "Only a lasting response survives.";
    case "retain_alternatives":return "Both timing hypotheses remain possible.";
    default:return q.judgement==="required_effect_supported"?"The required effect is supported.":"Unresolved. Preserve the statement for review.";
  }
}
function equations(c,j){
  const k=Math.max(1,j)-1;
  $("eqintro").textContent=(j===0?"The plot averages three forecasts within each class. The equations below show its highest-ranked training example.":"The plot and equations show training rank "+j+" in each class.")+
  " Each input vᵢ equals xᵢ divided by its training scale. Every input starts at zero. Here y(0) = "+fixed(c.start,4)+" and "+
  Object.keys(c.scale).filter(key=>key!=="y").map(k=>k+" scale "+fixed(c.scale[k])).join(", ")+".";
  $("equations").replaceChildren();
  for(const h of ["N","C","H"]){
    const model=c.choices[h][k],card=node("div",undefined,"eq "+h);
    card.append(node("b",h+"  ·  "+classes[h]),node("div","Within-class weight on training data   "+small(model.weight)+"    ·    "+model.states+(model.states===1?" dynamic state":" dynamic states")+"    ·    "+model.terms.length+(model.terms.length===1?" term":" terms"),"small"));
    const terms={};
    for(let i=0;i<model.terms.length;i++){
      const [shape,source,rate]=model.terms[i],sel=source.map(v=>"v"+v.slice(1)),a=sel[0];
      const f={one:"",linear:a,difference:a,product:sel.join(" "),square:a+"²",tanh:"tanh(2 "+a+")",sine:"sin(π "+a+")",saturation:a+"/(1 + |"+a+"|)"}[shape];
      const gain=model.gains[i];
      if(!terms[rate])terms[rate]=[];
      terms[rate].push((gain>=0?"+ ":"− ")+Number(Math.abs(gain).toPrecision(5))+" "+f);
    }
    let display=[],out="y = y(0)";
    for(const [r,items] of Object.entries(terms)){
      const expr=items.join(" ");
      if(r==="-1"){out+=" "+expr;continue;}
      const z="z"+r,driver=expr.replace(/^\+ /,"");
      display.push("d"+z+"/dt = "+(r==="0"?driver:r+" ("+driver+" − "+z+")")+"     "+z+"(0) = 0");
      out+=" + "+z;
    }
    card.append(node("div",[...display,out].join("\n"),"code"));
    $("equations").append(card);
  }
}
function change(){
  const c=data.cases[+$("case").value],idx=+$("rank").value;
  const p=c.pairs[+$("pair").value];
  draw(c,p,idx);equations(c,idx);
}
function render(){
  const c=data.cases[+$("case").value],d=c.decisions.graph;
  const selected=examples.find(s=>c.id.startsWith(s[0]));
  $("caseid").textContent=c.id+"    ·    "+c.family+"    ·    "+strata[c.stratum]+"    ·    query "+c.source+" → y";
  for(const btn of $("samples").children)btn.setAttribute("aria-pressed",String(c.id.startsWith(btn.dataset.key)));
  const ok=d<="NCH".indexOf(c.label);
  $("resolution").replaceChildren(node("div",calls[d],ok?"stat":"weak"),node("div","True behavior  ·  "+classes[c.label]+(ok?"    ·    Retained":"    ·    Incorrectly excluded")));
  if(selected)$("resolution").append(node("div",selected[2],"small"));
  $("pair").replaceChildren();
  c.pairs.forEach((p,i)=>option("pair",i,"Events "+(p.i+1)+" and "+(p.j+1)));
  const r=c.ranks;
  let basis="The assessment used "+c.measured[0]+" contrasts at different current levels and "+c.measured[1]+" at equal levels after different histories. ";
  if(r.rank)basis+="Response rank "+n(r.rank)+" of 160,000. "+(r.history_rank?"Memory rank "+n(r.history_rank)+" of 400. ":"");
  if(!c.measured[1])basis+="These schedules cannot isolate memory. ";
  $("evidence").replaceChildren(node("p",basis+"At most 4,000 cells qualify for an effect and at most 10 in a row for memory. A boundary tie can prevent a decision.","small"),
  node("p","The first pair maximizes the predicted response after the inputs agree again, breaking ties by overall separation of the two forecasts. Measurements do not determine the order. All pairs enter the decision.","small"));
  $("words").replaceChildren();
  for(const [k,l] of Object.entries(labels))row("words",[l,recommendation(c.questions[k],d)]);
  $("prob").replaceChildren();
  if(c.warning.length){
    const what={family_or_noise_warning:"The observations conflict with the retained forecast space or the noise assumptions.",no_history_contrast:"No history comparison.",no_current_contrast:"No current comparison."};
    $("prob").append(node("p","Probabilities withheld. "+c.warning.map(s=>what[s]||s).join(" "),"warning"));
  } else {
    $("prob").append(node("p","Conditional weights in N / C / H order on training data  ·  "+c.fit.map(small).join(" / "),"code"),
      node("p","After the independent measurements  ·  "+c.prob.map(small).join(" / "),"code"));
  }
  $("prob").append(node("p","Compatibility p = "+small(c.span.p)+" on "+c.span.df+" residual degrees of freedom. Measurement SD = "+fixed(c.sd,5)+". A compatible model can still give unreliable probabilities.","small"));
  change();
}
data.cases.forEach((r,i)=>option("case",i,(i+1)+"   ·   "+r.id.slice(0,8)+"   ·   "+strata[r.stratum]+" / "+r.family+" / "+r.label));
function jump(prefix){
  const i=data.cases.findIndex(c=>c.id.startsWith(prefix));
  if(i>=0){$("case").value=String(i);$("rank").value="0";render();}
}
for(const [key,label] of examples){
  const b=node("button",label);b.dataset.key=key;b.addEventListener("click",()=>jump(key));$("samples").append(b);
}
$("case").addEventListener("change",render);$("pair").addEventListener("change",change);$("rank").addEventListener("change",change);
window.addEventListener("resize",change);
jump(examples[0][0]);
