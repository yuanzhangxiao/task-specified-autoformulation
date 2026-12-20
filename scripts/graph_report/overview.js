const keys=Object.keys(S.by);
const all=keys.flatMap(id=>Object.values(S.by[id]));
const groups=keys.flatMap(name=>Object.entries(S.by[name]).map(([id,e])=>[name,id,e]));
const summary=id=>S.summary[id].scores;
const obs=(name,kind="events")=>Object.values(S.by[name]).map(q=>q[kind]);
function focusRow(name){
  const m=summary(name);
  return [linked(name),S.summary[name].n,fmt(m.prior.mean),fmt(m.panel.mean),fmt(m.challenger.mean),
          num(m.selected.mean,m.prior.mean,"strong"),m.selected.better+" / "+m.selected.worse,
          fmt(m.selected.worst,3)];
}
function overview(){
  const m=S.overall.metrics, p=m.prior, q=m.selected;
  const gain=100*(1-q.mean/p.mean);
  const first=all.filter(v=>v.events.methods.prior==="response_reference");
  const moved=all.filter(r=>r.events.methods.selected!==r.events.methods.prior);
  const total=all.length;
  text("intro","We rebuilt the models from public instructions and training trajectories. Four groups of complete events per variant tested whether the resulting equations could predict unseen schedules. The scientific assessment remains separate.");
  const box=$("kpis");
  for(const [n,label] of [[q.valid+" / "+total,"Omitted events forecast"],[fmt(p.mean,5)+" → "+fmt(q.mean,5),"Mean NMSE"],[Math.abs(gain).toFixed(1)+"%",gain>=0?"Lower mean error":"Higher mean error"],[counts(all.map(r=>r.events.error.selected<r.events.error.prior-1e-10))+" / "+counts(all.map(r=>r.events.error.selected>r.events.error.prior+1e-10)),"Improved / worsened"]]){
    const item=element("div");item.append(element("span",n,"big"),element("span",label,"small"));box.append(item);
  }
  table("focus",["Public description","Events","Previous","First revision","Additional family","Automatic","Better / worse","Worst"],S.missing.map(focusRow));
  const fixed=first.filter(q=>q.events.methods.selected!=="response_reference").length;
  text("aliases",fixed+" of "+first.length+" formerly reference-only requests now use constructed graphs. "+(S.example?"The two device descriptions share the same numerical events, as do the two anonymous balance targets and inputs. These are checks of transfer across descriptions, not independent replications.":""));
  const slot=$("coverageText");
  slot.append(element("p","Across "+keys.length+" variants, the selected method changed on "+moved.length+" requests. The median error went from "+fmt(p.median,5)+" to "+fmt(q.median,5)+". The worst individual error went from "+fmt(p.worst,3)+" to "+fmt(q.worst,3)+". We kept these high-error forecasts in the comparison. Differences of 10⁻¹⁰ NMSE or less count as ties."));
  if(S.example)slot.append(element("p","For the device the first revision is a self-excited feedback loop. The additional family uses a lagged inhibitor. The balance tasks use the same proposed graph in both columns. For the two-output pulse problems the first revision retains the original graph where possible and the alternative constructs a compact loop from scratch.","muted"));
}
function peaks(model,y,side="predicted"){
  const p=model[y];
  if(!p)return "–";
  return p[side].map(z=>cut(z.time)).join(", ")||"none";
}
function pulse(){
  const {name,event,x,y,units}=S.example;
  const row=S.by[name][event];
  text("shapeTitle","Plasma glucose peaks later. Can insulin peak twice?");
  text("whichEvent",title(name)+" · "+event+". The 90 g meal is accompanied by the only nonzero insulin infusion in this training set. The two columns use different fitted models. Open circles mark prominent peaks.");
  for(const [part,id] of [["full","fitShape"],["events","omitShape"]]){
    const v=row[part], h=v.peaks;
    for(const k of [x,y]){
      const pk=h.selected[k];
      const tag=k===x?"Plasma glucose":"Insulin";
      const wrap=plot(id,{time:row.t,series:traces(row,k,part),dots:true,label:tag+" · "+units[k],
        caption:"NMSE "+fmt(v.per.prior[k])+" → "+fmt(v.per.selected[k]),unit:"Minutes",
        peaks:[["observed",pk.observed],["previous",h.prior[k].predicted],["revised",pk.predicted]]});
      wrap.append(element("div","Peak minutes · Observed "+peaks(h.selected,k,"observed")+"  /  Previous "+peaks(h.prior,k)+"  /  Chosen "+peaks(h.selected,k),"caption"));
    }
  }
  const h=row.full.peaks, p=row.events.peaks;
  text("shapeFinding","With all events, the glucose peak moved from "+peaks(h.prior,x)+" to "+peaks(h.selected,x)+" minutes. The two insulin peaks reached "+h.selected[y].predicted.map(t=>fmt(t.value,1)).join(" and ")+" "+units[y]+" against "+h.selected[y].observed.map(t=>fmt(t.value,1)).join(" and ")+". With the infusion group omitted, glucose peaked at "+peaks(p.selected,x)+" minutes and the only prominent insulin peak was at "+peaks(p.selected,y)+".");
  const rows=[];
  for(const [kind,title] of [["events","Omitted"],["full","Full fit"]]){
    const ds=obs(name,kind);
    for(const k of [x,y]){
      const items=ds.filter(e=>e.peaks.selected[k]?.informative);
      const stat=arm=>{
        const a=items.map(e=>e.peaks[arm][k]);
        return [counts(a.map(e=>!e.error))+" / "+a.length,fmt(avg(a.map(e=>Math.abs(e.dominant_error))),2)];
      };
      rows.push([title+" · "+k,...stat("prior"),...stat("selected")]);
    }
  }
  table("shapeTable",["Informative meals","Earlier passes","Earlier MAE (min)","Chosen passes","Chosen MAE (min)"],rows);
  text("shapeRule","A pass requires the same number of prominent peaks and both the ordered and dominant peak times within the larger of two sample intervals or 5% of the post-onset horizon. Prominence must reach 2% of the larger of the observed range and fitting standard deviation, with a lower bound of four median absolute deviations of second differences. Both curves use the same rule after prediction. MAE compares the dominant peak time, even if one peak is missing. Passing does not require the correct height.");
  const card=S.models[name+"/full"];
  if(card?.graph){
    const g=card.graph;
    text("shapeModel","This fit has "+(4+g.depth+g.slow)+" differential states, including both measured outputs and "+(g.depth+g.slow)+" transit states. It has "+Object.keys(card.coefficients).length+" fitted coefficients. The opposing path gives insulin a delayed effect on glucose. The transit states describe a hypothesis about delays and need not correspond to individual physical compartments.");
  }
  const study=S.sensitivity;
  if(!study){$("ambiguity").hidden=true;return;}
  text("ambIntro","When this intervention is absent, the input is constant at every training knot. With shared initialization, adding a gain times its departure from that constant changes no fitted trajectory. The data cannot distinguish the gains. These are illustrative alternative forecasts. Neither was used to choose the model.");
  const [a,b]=study.curves;
  legend("ambLegend",{observed:"Observed",previous:"Gain "+a.gain,revised:"Gain "+b.gain});
  plot("ambCurve",{label:"Insulin near the first rise · "+units[y],time:row.t,limit:125,unit:"Minutes",dots:true,height:275,
     series:[{s:"observed",y:row.out[y],name:"Observed"},{s:"previous",y:a.prediction[y],name:"Gain "+a.gain},{s:"revised",y:b.prediction[y],name:"Gain "+b.gain}]});
  text("ambText","Of "+study.proposed+" tested single-connection gains, "+study.eligible+" respected the sampled sign constraints for the new schedule. The two shown use the same "+a.path.join(" → ")+" connection. Gains are expressed in scaled model units. The count is a sensitivity analysis, not a probability.");
}
