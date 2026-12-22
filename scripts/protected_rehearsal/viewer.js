"use strict";
const el = id => document.getElementById(id);
const study = JSON.parse(el("data").textContent);
const cases = study.cases, totals = study.stats, more = totals.referrals.choices;
const names = {observed:"Observed", parent:"Initial", refit:"Refit", expanded:"Best error", simple:"Simpler", final:"Final", control:"Control",aligned:"Aligned"};
const primary = ["parent","refit","expanded","simple","final"];
const stages = [...primary, "control"];
if(totals.alignment)stages.push("aligned");
if(totals.continuation)stages.push("continued");
names.continued="Keep gains";
if(totals.joint)stages.push("joint");
names.joint="Both changes";
const colors = {observed:"#182b42",parent:"#d16b20",refit:"#456eb8",expanded:"#7659ae",simple:"#997313",final:"#008577",control:"#b33063",aligned:"#3859ce"};
const dashes = {observed:"",parent:"8 4",refit:"3 4",expanded:"7 3 2 3",simple:"10 3 3 3",final:"",control:"4 4",aligned:"10 3 2 3"};
colors.continued="#9d3d83";dashes.continued="6 3";
colors.joint="#804824";dashes.joint="8 3 2 3";
const value = (id,s) => {el(id).textContent=s;};
function node(tag, s, cls){
    const n=document.createElement(tag);
    if (s !== undefined) n.textContent=s;
    if (cls) n.className=cls;
    return n;
}
function button(s, action, cls){
    const b=node("button",s,cls);
    b.type="button"; b.onclick=action; return b;
}
function field(n,kind){
    const f=node("span",n,kind);return f;
}
const num = (x,d=5) => x===null || x===undefined ? "—" : x===0 ? "0" : !Number.isFinite(x) ? "—" :
    (Math.abs(x)<1e-4 || Math.abs(x)>=1e5 ? x.toExponential(Math.max(1,d-2)) : Number(x.toPrecision(d)).toString());
const fmt = n=>Number(n).toLocaleString("en-US");
const pct=(x,d=1)=> x===null || !Number.isFinite(x) ? "—" : (100*x).toFixed(d)+"%";
const count=(m,n)=>fmt(m)+" / "+fmt(n);
const plain = x=>String(x??"—").replaceAll("_"," ");
const status = x=>field(x?"Pass":"Miss",x?"up":"down");
function tab(dest,cols,rows,id="",tall=false){
    const div=node("div",undefined,"scroll"+(tall?" tall":""));
    const t=node("table");if(id)t.id=id;
    const head=t.createTHead().insertRow();
    cols.forEach(x=>head.append(node("th",x)));
    const body=t.createTBody();
    for (const a of rows){
        const line=body.insertRow();
        if(a.pick)line.className="pick";
        for(const v of a){
            const td=line.insertCell();
            if (v instanceof Node){
                if(v.classList.contains("wrap") || v.classList.contains("rowName")) td.className=v.className;
                td.append(v);
            } else td.textContent=v??"—";
        }
    }
    div.append(t);el(dest).replaceChildren(div);return t;
}
function options(id, list, initial){
    const a=el(id);
    a.replaceChildren(...list.map(([x,label])=>new Option(label,x)));
    if (Array.from(a.options).some(o=>o.value===String(initial))) a.value=String(initial);
}
function metric(title,n,desc){
    const m=node("div",undefined,"metric");
    m.append(node("span",title),node("strong",n),node("div",desc,"sub"));
    el("metrics").append(m);
}
function simplification(){
    const f=totals.simplification,k=totals.continuation;
    const levels=[["Simpler","simple"],["Keep responses","responses"],["Keep features","features"],["Best error","expanded"]];
    value("poolSize","We checked every one of the "+fmt(f.pool)+" admitted fits on "+count(f.assessed,f.total)+" variants. We measured the minimum complexity within the same error band under successively stricter protections. The final row is the lowest-error choice without simplification.");
    tab("gains",["Rule","Added terms","Mean NMSE","Adequate pairs","Retained reversals","Features passed"],
        levels.map(([n,l])=>{const p=f.scores[l];return [n,p.terms,num(p.mean,7),fmt(p.adequate),p.retained,fmt(p.captured)];}));
    if(!k)return;
    el("continuation").hidden=false;
    const different=cases.filter(c=>k.choices[c.name]);
    value("gainText","The Keep features rule changed "+different.length+" starting equations. We repeated the response search on each changed branch using its original fitting cap and reused the other decisions. Compared with the primary recommendation, the alternative gained "+k.gained+" feature passes and lost "+k.lost+". This follow-up uses the same training data.");
    tab("gainResult",["Policy","Added terms","Mean NMSE","Adequate pairs","Retained reversals","Features passed","Fits","Calls"],
        [["Final",totals.stages.final,totals.attempts],["Keep gains",k.scores,k.effort]].map(([n,r,u])=>
            [n,r.added_terms,num(r.mean,7),r.adequate,r.retained,r.features_ok,u.attempts,fmt(u.calls)]));
    if(!different.length)return;
    const choose=c=>{
        const pick=k.choices[c.name], point=(pick.gained.find(v=>v.includes("turn"))||pick.gained[0]||pick.lost[0]||"").split("/");
        let event=c.events[Number(point[1])||0], target=c.targets[0];
        const equation=at("continued",c.equations);
        if(equation&&point[2]!==undefined){
            const label=equation.outputs[Number(point[2])];
            target=c.targets.find(n=>label?.startsWith("y"+(Number(point[2])+1)+" ("+n+") = "))||target;
        }
        jump({tag:c.tag,event:event.id,target,continued:true});
        if(point[3])focusZoom(point[3]);
    };
    tab("branches",["Inspect changes","Final terms","Alternative terms","Final NMSE","Alternative NMSE","Gained","Lost","Response result"],
        different.map(c=>{const r=k.choices[c.name];return [button(c.tag,()=>choose(c),"quiet"),r.before_terms,
            r.after_terms,num(r.primary_nmse,6),num(r.nmse,6),r.gained.length,r.lost.length,plain(r.outcome)];}));
}

function jointCheck(){
    const h=totals.joint;
    if(!h)return;
    el("jointCheck").hidden=false;
    const labels=[["primary","Final"],["keep","Keep gains"],["aligned","Aligned"],["joint","Both changes"]];
    tab("jointTable",["Policy","Mean NMSE","Added terms","Features","Reversals","Repairs","Rare","All outputs¹","Fits","Calls"],
        labels.map(([key,label])=>{
            const a=h.arms[key],r=a.scores,s=r.rare_outputs;
            const row=[label,num(r.mean,7),r.added_terms,fmt(r.features_ok),r.retained,count(a.categories.repaired||0,a.nominated),
                count(r.rare_adequate,r.rare),count(s.complete,s.groups),a.effort.attempts||0,fmt(a.effort.calls||0)];
            row.pick=key==="joint";return row;
        }));
    const matched=h.paired.numerical,x=h.arms.joint.scores;
    const dif=matched.paired.joint_vs_primary.practical;
    const event=h.paired.event.paired.joint_vs_primary.practical;
    const outcomes=h.arms.joint;
    el("nextPanel").hidden=false;
    value("nextText","Mean NMSE "+num(x.mean,6)+" with "+x.added_terms+" added terms"+
        (outcomes.nominated?" and "+count(outcomes.categories.repaired||0,outcomes.nominated)+" responses repaired.":"."));
    const change=dif.tie===matched.n?
        "Every distinct numerical set was within the practical margin of the primary result.":
        "Across "+matched.n+" distinct numerical sets the combined rule improved "+(dif.lower||0)+", tied "+(dif.tie||0)+" and worsened "+(dif.higher||0)+" relative to Final.";
    value("jointText",change+" At the event level "+(event.lower||0)+" improved and "+(event.higher||0)+" worsened beyond that margin. The combined rule gained "+
        h.gained+" individual feature passes and lost "+h.lost+" relative to Final. "+
        (x.pairs?"It met "+count(x.adequate,x.pairs)+" intervention checks.":""));
    value("jointScope","¹ Rare interventions adequate on every evaluated output. Fit counts include the common revision work. The aligned solver alone used the original opportunities for comparison. The combined rule stopped after a successful refit. This follow-up leaves the original selections sealed.");
    const rare=[];
    for(const c of cases){
        const groups=c.responses.filter(p=>p.mandatory);
        c.responses.forEach((p,i)=>{
            if(!groups.some(q=>["driver","on","off"].every(k=>p[k]===q[k])))return;
            const a=p.forecasts.final,b=p.forecasts.joint;
            const row=[button(c.tag,()=>jump({tag:c.tag,pair:i,joint:true}),"quiet"),p.driver,p.target+(p.mandatory?" ★":""),
                num(p.peak_time),num(p.observed),num(a.predicted),num(b.predicted),status(a.adequate),status(b.adequate)];
            row.pick=a.adequate!==b.adequate;rare.push(row);
        });
    }
    el("jointRare").hidden=!rare.length;
    tab("jointOutputTable",["Inspect","Input","Output","Time","Observed","Final","Both changes","Final check","Joint check"],rare);
    const rows=[];
    for(const c of cases){
        const r=h.choices[c.name];
        if(!r.changed)continue;
        const p=r.diagnosis;
        const index=p?c.responses.findIndex(q=>["driver","target","off","on"].every(k=>q[k]===p[k])):-1;
        const go=()=>{
            if(index!==-1 && p.category==="repaired"){
                jump({tag:c.tag,pair:index,joint:true});return;
            }
            const e=c.events.reduce((a,b)=>{
                const distance=v=>Math.max(...c.targets.map(t=>Math.abs(c.stage.final.events[v.id][t]-c.stage.joint.events[v.id][t])));
                return distance(b)>distance(a)?b:a;
            });
            const delta=t=>Math.abs(c.stage.final.events[e.id][t]-c.stage.joint.events[e.id][t]);
            const t=c.targets.reduce((u,v)=>delta(v)>delta(u)?v:u);
            jump({tag:c.tag,event:e.id,target:t,joint:true});
        };
        rows.push([button(c.tag,go,"quiet"),num(r.primary,7),num(r.nmse,7),r.terms,r.gained.length,r.lost.length,plain(r.outcome)]);
    }
    el("jointDetail").hidden=!rows.length;
    tab("jointCases",["Inspect","Final NMSE","Both changes","Terms","Gained","Lost","Repair outcome"],rows);
}

function comparisonTables(){
    simplification();
    jointCheck();
    const h=totals.equivalent_inputs;
    if(h.pairs.length){
        el("sameInputs").hidden=false;
        value("inputDifferences",count(h.material,h.pairs.length)+" pairs had materially different final scores. Of these, "+h.already_different+
            " already differed before revision, and "+h.other_engine+" used different initial fitters. The comparison cannot attribute the differences to a single cause.");
        const id=v=>button(v.id,()=>jump({tag:v.id}),"quiet");
        tab("inputPairs",["First","Second","Initial fitting paths","Required clauses","Starting NMSE","Final NMSE","Final gap"],
            h.pairs.map(q=>{
                const a=q.left,b=q.right;
                const row=[id(a),id(b),a.engine+" / "+b.engine,a.required+" / "+b.required,
                    num(a.initial)+" / "+num(b.initial),num(a.final)+" / "+num(b.final),num(Math.abs(a.final-b.final))];
                row.pick=q.different_final;return row;
            }));
    }
    const shift=totals.response_changes;
    tab("pairedInputs",["Auxiliary signals","Pairs","Adequate initially","Adequate finally","Gained","Lost","Larger RMSE among retained"],
        [["Identical",shift.fixed],["Different",shift.changed]].map(([title,r])=>[
            title,fmt(r.total||0),fmt(r.initial||0),fmt(r.after||0),fmt(r.gained||0),fmt(r.lost||0),fmt(r.increased_rmse||0)
        ]));
    const n=(shift.fixed.increased_rmse||0)+(shift.changed.increased_rmse||0);
    value("pairCaution",fmt(n)+" responses stayed within tolerance even though their waveform error increased. Passing protects a threshold, so the exact error can still change.");
    const z=totals.alignment;
    if(!z)return;
    el("alignment").hidden=false;
    tab("solverTable",["Solver","Repairs","Rare adequate","All adequate","Mean NMSE","Fits","Solver calls","Checks passed"],
        [["Primary",z.primary],["Aligned",z.aligned]].map(([label,r])=>{
            const b=r.scores, u=r.effort;
            return [label,count(r.categories.repaired||0,z.nominated),count(b.rare_adequate,b.rare),
                count(b.adequate,b.pairs),num(b.mean,8),u.attempts||0,fmt(u.calls||0),count(r.passed,u.audits||0)];
        }));
    const wins=[],losses=[],rows=[];
    for(const c of cases){
        const r=z.choices[c.name];
        if(!r.nominated)continue;
        const a=r.primary_category==="repaired",b=r.aligned_category==="repaired";
        if(a!==b)(b?wins:losses).push(c.tag);
        const go=()=>jump({tag:c.tag,pair:c.referral,aligned:true});
        const row=[button(c.tag,go,"quiet"),r.target,num(r.time),num(r.observed),num(r.primary_response),
            num(r.aligned_response),status(a),status(b),num(r.aligned_nmse-r.primary_nmse)];
        row.pick=a!==b;rows.push(row);
    }
    tab("solverCases",["ID","Target","Time","Observed","Primary","Aligned","Primary repair","Aligned repair","NMSE change"],rows);
    value("solverSummary","The aligned fitter added "+wins.length+" successful repair"+(wins.length===1?"":"s")+(wins.length?" ("+wins.join(", ")+")":"")+
        " and lost "+losses.length+". Select an ID below to overlay both solutions. Fit counts cover only the nominated response step.");
}
function rollup(){
    const s=totals.stages, a=s.parent, b=s.final, p=totals.presentation.paired.final_vs_parent;
    const c=totals.controls,f=totals.referrals,w=totals.verification;
    const hit=f.categories.repaired||0;
    value("intro", "The algorithm made one recommendation per public task. "+fmt(totals.events)+" complete events were replayed. "+(b.mean<a.mean?"Mean error fell by "+pct(p.mean_fraction)+". ":"")+
        (f.count?hit+" of "+f.count+" nominated intervention responses cleared every repair check.":"No outstanding informative intervention was nominated."));
    metric("Mean training NMSE",num(b.mean,6),"Initial "+num(a.mean,6)+" · "+totals.variants+" variants");
    metric("Added terms",String(b.added_terms),"Lowest-error expansion used "+s.expanded.added_terms+" · final added "+b.added_states+" state"+(b.added_states===1?"":"s"));
    metric("Adequate responses",count(b.adequate,b.pairs),fmt(a.adequate)+" initially · "+count(b.rare_adequate,b.rare)+" rare");
    metric("Captured features",count(b.features_ok,b.features_total),fmt(c.protected.lost)+" earlier successes lost · "+fmt(c.protected.gained)+" gained");
    tab("stages",["Stage","Mean NMSE","Median","Event mean","New terms","Adequate pairs","Peak–dip–peak","Recurring errors"],
        primary.map(k=>{
            const r=s[k], row=[names[k],num(r.mean,6),num(r.median),num(r.event_average,6),r.added_terms,count(r.adequate,r.pairs),count(r.retained,r.reversals),r.repeated];
            row.pick=k==="final";return row;
        }));
    value("deltas",totals.simpler+" variants received a simpler choice before the response step, avoiding "+totals.saved_terms+" terms. The final selections were materially better than the initial model on "+(p.practical.lower||0)+" variants, tied on "+(p.practical.tie||0)+" and worse on "+(p.practical.higher||0)+".");
    tab("features",["Stage","Mean peak time error","Peak level error","End error","Small drops at measured times","At predicted times"],
        primary.map(k=>{const z=totals.features[k];return [names[k],pct(z.peak_time,2),num(z.peak_level),num(z.end),count(z.weak_fixed,z.retained),count(z.weak_own,z.retained)];}));
    const feat=totals.features.parent;
    value("timingText",feat.interior+" traces have a unique interior maximum. Time error is relative to duration. Peak and end errors are absolute values in units of training standard deviation. A small drop is less than half of the observed drop, among retained reversals.");
    tab("pairTable",["Unit","Count","Initial NMSE","Final NMSE","Lower","Tied","Higher"],
        [["Presentation",totals.presentation],["Numerical set",totals.unique],["Training event",totals.by_event]].map(([k,z])=>{
            const t=z.paired.final_vs_parent.practical;
            return [k,z.n,num(z.means.parent,6),num(z.means.final,6),t.lower||0,t.tie||0,t.higher||0];
        }));
    const categories=f.categories, o=totals.outcomes;
    tab("reasons",["Decision","Variants"],[
        ["No informative miss",o.no_failed_informative_response||0],["Repaired by refitting",o.refit_repaired||0],
        ["Repaired by a new route",o.graph_repaired||0],["Met response but broke another check",categories.other_checks||0],
        ["Still missed the response",categories.response_still_missed||0],["No verified trial",categories.no_verified_trial||0],
        ["Revision unavailable",o.revision_unavailable||0]
    ]);
    value("why", "Of "+fmt(f.checks)+" focused checkpoints, "+f.both_grids+" satisfied the nominated response on both integration grids. "+f.accepted+" passed all checks. A failed search leaves the possibility of a better fit open.");
    const rare=[];
    for (const v of cases) v.responses.forEach((p,i)=>{
        if(p.mandatory) rare.push([button(v.tag,()=>jump({tag:v.tag,pair:i}),"quiet"),p.target,num(p.observed),num(p.forecasts.parent.predicted),num(p.forecasts.final.predicted),status(p.forecasts.final.adequate)]);
    });
    const all=b.rare_outputs;
    value("rareCaption","A rare input varies on just one event. The table tracks its strongest informative target response. "+
        (all.groups?"All scored outputs passed together on "+count(all.complete,all.groups)+" such pairs. "+count(all.adequate,all.outputs)+" individual outputs passed. ":"")+"Select an ID to see both histories.");
    if(rare.length)tab("rare",["ID","Target","Observed","Initial","Final","Result"],rare);
    else value("rare","No rare input pair was available.");
    value("controlSummary","The extra checks changed "+count(c.changed,c.assessed)+" numerical choices. The control lost "+fmt(c.control.lost)+" features that the initial model had captured on "+c.control.variants_losing+" variants. The protected search lost "+fmt(c.protected.lost)+".");
    tab("control",["Policy","Mean NMSE","Features gained","Lost","Pairs adequate","Terms","Fits","Solver calls"],
        [["Control",c.control],["Protected",c.protected]].map(([k,r])=>[k,num(r.mean,7),r.gained,r.lost,r.adequate,r.added_terms,fmt(r.attempts),fmt(r.calls)]));
    value("controlNote",fmt(c.protected.only)+" features passed only with protection and "+fmt(c.control.only)+" passed only in the control. The paired mean difference in NMSE (protected minus control) was "+num(-c.paired.mean_reduction,5)+".");
    comparisonTables();
    value("group",totals.groups+" numerical training sets under "+totals.variants+" public presentations. IDs open the plots.");
    value("replay",count(totals.detached.events,totals.events)+" input-only forecasts replayed from the extracted model archive in reverse order. "+w.fallbacks+" required a fallback. "+w.models+" distinct selected model instances were independently checked across the five stages. The largest disagreement was "+num(w.max_gap_sd)+" training standard deviations.");
    const n=totals.renamed;
    const extra=totals.joint_names;
    const again=extra?" With both changes, "+count(extra.matches.chosen,extra.assessed)+" selected models and "+count(extra.matches.focus,extra.assessed)+" response nominations were unchanged under renaming.":"";
    value("nameTests","After channel renaming, "+count(n.matches.chosen,n.assessed)+" searches selected the same models and "+count(n.matches.slots,n.assessed)+" reproduced all tried slots."+again+" This checks decisions after compiling the mathematical model, with coordinate order fixed. Reading the public wording from scratch is a separate test.");
    value("claims",(totals.paths.represented||0)+" variants represented the projected paths. "+(totals.paths.no_projected_paths||0)+" had no projected path clauses. "+(totals.scientific.unresolved||0)+" scientific assessments remain unresolved. An input can reach an output in a graph while having little actual influence.");
    const cost=totals.attempts;
    tab("cost",["Stage","Variants attempted","Fits","Solver calls","Checkpoints","Passed","Rejected","Audit integrations"],
        [["Coefficient refit","refit"],["Equation search","expand"],["Focused refit","focused"],["Graph search","route"]].map(([n,k])=>{
            const r=cost.stages[k];return [n,r.variants_attempted,r.attempts||0,fmt(r.calls||0),r.audits||0,r.admitted,r.failed,r.integrations||0];
        }));
    value("work","A maximum of 20 fit attempts per variant and 36 solver evaluations per attempt. Actual revision cost was "+fmt(cost.attempts)+" attempts and "+fmt(cost.calls)+" solver evaluations. This excludes initial construction, grid checks, local screens, independent replays and "+fmt(totals.mixed_queries)+" auxiliary schedule queries. "+cost.unknown_screen_costs+" screen records lacked a complete cost.");
    value("digests",JSON.stringify(totals.sources,null,2));
}

function roster(){
    const list=cases.slice();
    const gain=v=>v.summary.variant_mean.parent-v.summary.variant_mean.final;
    const ranks={gain,terms:v=>v.summary.cost?.[2]||0,failure:v=>v.summary.variant_mean.final};
    const r=ranks[el("order").value];if(r)list.sort((a,b)=>r(b)-r(a));
    tab("rosterWrap",["ID","Public packet","Initial","Refit","Best error","Simpler","Final","Control","Terms","Decision"],
        list.map(c=>{
            const label=field(plain(c.name),"rowName");
            const cells=[button(c.tag,()=>jump({tag:c.tag}),"quiet"),label,...primary.map(s=>num(c.summary.variant_mean[s])),num(c.control.control),c.summary.cost?.[2]??"—",plain(c.summary.result)];
            cells.pick=c.tag===el("task").value;return cells;
        }),"roster",true);
}
const show={observed:true,parent:true,refit:false,expanded:false,simple:false,final:true,control:false,aligned:false,continued:false,joint:false};
let current, pairMode=false, windowed=null, series=null, dragX=null;
const eventFor=id=>current.events.find(e=>e.id===id);
const at=(k,field)=>typeof field[k]==="string"?field[field[k]]:field[k];
const currentPair=()=>pairMode?current.responses[Number(el("pair").value)]:null;
function jump(info,scroll=true){
    current=cases.find(v=>v.tag===info.tag) || cases[0];
    el("task").value=current.tag;
    options("target",current.targets.map(t=>[t,t]),info.target);
    options("event",current.events.map(e=>[e.id,e.id]),info.event);
    const sorted=current.responses.map((p,i)=>[String(i),p.driver+" → "+p.target+"  ·  "+p.on+" − "+p.off+"  ·  "+(p.forecasts.final.adequate?"adequate":"missed")+(p.mandatory?"  ·  rare":"")]);
    options("pair",sorted,info.pair??current.referral);
    el("focusBtn").hidden=current.referral===null;
    el("pairBtn").hidden=!sorted.length;
    const compare=info.aligned?"aligned":info.continued?"continued":info.joint?"joint":null;
    el("armSelect").value=compare||"final";
    if(compare)for(const k of ["observed",...stages]){
        show[k]=["observed","final",compare].includes(k);
        el("view-"+k).checked=show[k];
    }
    if(info.feature){show.control=true;el("view-control").checked=true;}
    value("instance",current.tag+"   ·   "+plain(current.name)+"   /   "+plain(current.method||current.summary.method));
    const p=info.pair;
    pairMode=p!==undefined && current.responses[p]!==undefined;
    roster();refresh();
    if(info.feature)focusZoom(info.feature);
    if(scroll)el("inspect").scrollIntoView();
}
function short(x){
    return String(x).replace(/-?\d+\.\d{5,}(?:e[-+]?\d+)?/gi,m=>num(Number(m),6));
}
function model(){
    const arm=el("armSelect").value;
    const m=current.models[arm];
    if(!m){
        value("structure","Retained original representation · "+plain(current.reason));
        value("equation",JSON.stringify(current.raw_equations,null,2));return;
    }
    const eq=at(arm,current.equations);
    const id=el("event").value, index=current.events.findIndex(r=>r.id===id);
    const indices=currentPair()?[index,current.events.findIndex(r=>r.id===currentPair().off)]:[index];
    const ls=(letter,xs)=>xs.map((v,j)=>letter+(j+1)+" = "+v).join("     ");
    const labels=[...eq.states].map((v,i)=>"q"+(i+1)+" = "+v);
    const a=eq.input_binding;
    const input=a?[a.coordinate+" = ("+a.name+" − ("+a.origin+")) / "+a.divisor]:[];
    const init=indices.map(i=>{
        const z=eq.initial[i];return [current.events[i].id+"   ds/dt = "+JSON.stringify(z.ds_dt),
            "q(0) = "+JSON.stringify(z.state),"u(0) = "+JSON.stringify(z.supplied)].join("\n");
    });
    const lines=[labels.join("     "),ls("u",eq.signals),...input,"",...eq.edits,...(eq.edits.length?[""]:[]),...eq.dynamics,"",...eq.outputs,"",...init,"","Fitted vector",JSON.stringify(m.model.point)];
    value("structure",names[arm]+" · "+m.choice+" · "+eq.states.length+" dynamic states · "+(m.route?plain(m.route.kind)+" input route from "+m.route.driver:"original input routes"));
    value("equation",el("fullPrecision").checked?lines.join("\n"):short(lines.join("\n")));
}
function attemptTable(){
    const c=current,z=more[c.name],g=c.graph;
    value("auditText",z?("Response selected for recovery: "+z.driver+" → "+z.target+" on "+z.on+" − "+z.off+". "+z.met+" of "+z.tested+" checkpoints met the response on both grids and "+z.qualified+" passed all checks. "+(z.other_checks.length?"Other failures included "+z.other_checks.map(plain).join(", ")+".":"")):plain(c.summary.result)+".");
    const blocked=[];
    const trialRows=c.attempts.map(a=>{
        const kind=a.offer?.route?.kind;
        const desc=kind?plain(kind)+" · "+a.offer.route.driver:(a.term?a.term.operation+"   "+a.term.template:"coefficients");
        const tests=a.audits;
        for(const t of tests){
            const issues=[...t.violations,...(t.added_checks||[])];
            const on=primary.filter(k=>c.models[k]?.choice===t.id);
            const line=[t.id,num(t.nmse),num(t.contrast?.predicted),field(issues.length?issues.join(", "):"Passed","wrap"),on.map(k=>names[k]).join(", ")||"—"];
            line.pick=on.includes("final");blocked.push(line);
        }
        return [a.tag,a.from||"—",desc,a.calls,tests.length,tests.filter(t=>!t.violations.length&&!t.added_checks?.length).length,plain(a.status)];
    });
    tab("attempts",["Attempt","From","Type or expression","Calls","Checks","Passed","Solver outcome"],trialRows,"",true);
    tab("checkpoints",["Checkpoint","NMSE","Response","Reasons","Selected"],blocked,"",true);
    value("reading",plain(g.reading)+" · "+plain(g.paths)+" · "+plain(g.necessary_conditions)+" · scientific assessment "+plain(g.scientific_conclusion));
    value("publicGraph",JSON.stringify({required:g.required,excluded:g.excluded,missing:g.missing,obstruction_count:g.obstructions?.length,
        first_obstruction:g.obstructions?.[0], available_routes:g.possible},null,2));
}
function eventView(e,y){
    const a=current.features[e.id][y];
    const tests=k=>a[k]?.tests||{};
    const rows=stages.map(k=>{
        const x=a[k],t=Object.values(tests(k));
        const row=[names[k],num(x.nmse),num(x.predicted_max_time),
            num(x.drop_at_observed_times),num(x.drop_at_predicted_times),num(x.abs_end_error_sd),
            t.length?count(t.filter(q=>q.ok).length,t.length):"—"];
        row.pick=k==="final";return row;
    });
    const q=a.parent;
    rows.unshift(["Observed","—",num(q.observed_max_time),num(q.observed_drop),num(q.observed_drop),"—","—"]);
    tab("localScores",["Model","Trace NMSE","Maximum time","Drop at data times","Drop at own times","End error / SD","Features"],rows);
    const marks=Object.keys(tests("parent"));
    el("tests").hidden=!marks.length;
    tab("featureRows",["Feature","Measured",...stages.map(k=>names[k]),"Tolerance"],
        marks.map(label=>{
            const t=tests("parent")[label];
            return [plain(label),num(t.observed),...stages.map(k=>{
                const f=tests(k)[label];return field(num(f.predicted)+" "+(f.ok?"✓":"×"),f.ok?"up":"down");
            }),t.tolerance==null?"½ to 2×":"±"+num(t.tolerance)];
        }));
    const m=a.final;
    const text=q.observed_drop!=null?
        "The observation fell by "+num(q.observed_drop)+" from time "+num(q.observed_first_time)+" to "+num(q.observed_trough_time)+". Over those same times the initial forecast fell by "+num(q.drop_at_observed_times)+", the final by "+num(m.drop_at_observed_times)+" and the control by "+num(a.control.drop_at_observed_times)+"."
        :"The initial trace NMSE was "+num(q.nmse,6)+" and the final was "+num(m.nmse,6)+". "+(m.abs_end_error_sd==null?"":("Final level error was "+num(m.abs_end_error_sd)+" training standard deviations."));
    value("insight",text);el("insight").className=m.nmse<=q.nmse?"ok":"";
    value("plotTitle",y+"  /  "+e.id);
    el("sensitivity").hidden=true;
}
function contrastView(p){
    el("tests").hidden=true;
    const display=stages.map(k=>{
        const f=p.forecasts[k];
        const row=[names[k],num(f.predicted),num(f.rmse),pct(f.rmse/p.rms),pct(Math.abs(f.predicted/p.observed-1)),status(f.adequate)];
        row.pick=k==="final";return row;
    });
    display.unshift(["Observed",num(p.observed),"—","—","—","—"]);
    tab("localScores",["Model","At observed extreme","Waveform RMSE","Relative RMSE","Extreme error","Adequacy"],display);
    value("plotTitle",p.driver+" → "+p.target+"   /   "+p.on+" − "+p.off);
    const fit=p.forecasts.final, z=more[current.name];
    const active=Number(el("pair").value)===current.referral;
    const cand=active && z && z.best_passing_response;
    const rejected=cand&&!fit.adequate?" Checkpoint "+cand.id+" gave "+num(cand.response.predicted)+" and met both response tests. It failed "+cand.violations.join(", ")+".":"";
    const alt=p.forecasts.aligned;
    const secondary=active&&alt&&alt.adequate!==fit.adequate?
        " The alternate solver gave "+num(alt.predicted,6)+" and "+(alt.adequate?"passed all checks.":"missed this response."):"";
    value("insight","At time "+num(p.peak_time)+" the observed difference was "+num(p.observed,6)+" and the selected model predicted "+num(fit.predicted,6)+". "+(fit.adequate?"The response passed.":"The response still failed.")+rejected+secondary);
    el("insight").className=fit.adequate?"ok":"";
    el("sensitivity").hidden=false;
    value("aux",p.changed_auxiliaries.length?"The following supplied auxiliary histories also changed between these events. "+p.changed_auxiliaries.join(", ")+".":"The supplied auxiliary histories were identical.");
    const parts=Object.keys(p.effects).map(k=>{
        const z=p.effects[k];
        return [names[k],num(z.total),num(z.driver_at_off),num(z.driver_at_on),num(z.interaction),
            field(z.unresolved?"Unresolved":(Array.isArray(z.path)&&z.path.length?z.path.join(" → "):"No route"),"wrap")];
    });
    tab("mixed",["Model","Both change","Input only · off","Input only · on","Interaction","Declared route"],parts);
}
function refresh(){
    const p=currentPair();
    el("traceBtn").classList.toggle("active",!p);
    el("pairBtn").classList.toggle("active",!!p);
    el("pairField").hidden=!p;
    el("event").disabled=el("target").disabled=!!p;
    if(p){el("event").value=p.on;el("target").value=p.target;}
    const e=eventFor(el("event").value), y=el("target").value;
    const off=p?eventFor(p.off):null;
    function read(ev,k){return (k==="observed"?ev.observed:at(k,ev.forecast))[y];}
    const lines={};
    for(const k of ["observed",...stages]){
        const x=read(e,k), b=off?read(off,k):null;
        lines[k]=off?x.map((v,j)=>v-b[j]):x;
    }
    const feat=current.features[e.id][y].parent;
    const markers=p?[e.time[p.start],p.peak_time]:[feat.observed_first_time,feat.observed_trough_time,feat.observed_max_time];
    series={lines,t:e.time,markers:markers.filter(Number.isFinite),measured:feat};
    if(p)contrastView(p);else eventView(e,y);
    attemptTable();model();windowed=null;draw();
}

function mark(parent, type, attrs, text){
    const n=document.createElementNS("http://www.w3.org/2000/svg",type);
    for (const [k,v] of Object.entries(attrs)) n.setAttribute(k,v);
    if(text!==undefined) n.textContent=text;
    parent.append(n);return n;
}
let cursor=null, coords=null;
function draw(){
    if(!series)return;
    const s=el("plot"), t=series.t, n=t.length, lines=series.lines;
    const w=Math.max(270,Math.round(s.clientWidth||860)),h=w<560?264:324;
    const left=w<500?49:69,right=w-19,bottom=h-32,top=18;
    const [lo,hi]=windowed||[0,n-1], first=t[lo],last=t[hi];
    const active=["observed",...stages.filter(k=>k!=="final"),"final"].filter(k=>show[k]);
    let mi=Infinity,ma=-Infinity;
    for(const k of active)for(let i=lo;i<=hi;i++){
        const y=lines[k][i];if(!Number.isFinite(y))throw Error("Nonfinite trajectory");mi=Math.min(mi,y);ma=Math.max(ma,y);
    }
    const pad=(ma-mi)*.086||Math.max(1e-5,Math.abs(ma)*.05);
    mi-=pad;ma+=pad;
    const x=a=>left+(a-first)*(right-left)/(last-first),y=a=>bottom-(a-mi)*(bottom-top)/(ma-mi);
    s.setAttribute("viewBox","0 0 "+w+" "+h);s.style.height=h+"px";s.replaceChildren();
    const pen={fill:"#526579","font-size":w<500?10:11};
    const steps=w<500?4:8;
    for(let i=0;i<=5;i++){
        const val=mi+(ma-mi)*i/5, py=y(val);
        mark(s,"line",{x1:left,y1:py,x2:right,y2:py,stroke:"#e1e8ec"});
        mark(s,"text",{x:left-7,y:py+3,...pen,"text-anchor":"end"},num(val,4));
    }
    for(let i=0;i<=steps;i++){
        const val=first+(last-first)*i/steps;
        mark(s,"text",{x:x(val),y:bottom+20,...pen,"text-anchor":i===steps?"end":"middle"},num(val,4));
    }
    if(mi<0 && ma>0) mark(s,"line",{x1:left,x2:right,y1:y(0),y2:y(0),stroke:"#9dafbc"});
    for(const m of series.markers){
        if(m>=first&&m<=last)mark(s,"line",{x1:x(m),x2:x(m),y1:top,y2:bottom,stroke:"#95aab3","stroke-dasharray":"3 4"});
    }
    for(const k of active){
        let path="";
        for(let i=lo;i<=hi;i++)path+=(i===lo?"M":"L")+x(t[i]).toFixed(2)+" "+y(lines[k][i]).toFixed(2);
        mark(s,"path",{d:path,fill:"none",stroke:colors[k],"stroke-width":k==="observed"?2.7:k==="final"?2.4:1.9,
            "stroke-linejoin":"round","stroke-linecap":"round","stroke-dasharray":dashes[k]||"none"});
    }
    if(show.observed){
        for(let i=lo;i<=hi;i++)if(series.markers.includes(t[i])){
            mark(s,"circle",{cx:x(t[i]),cy:y(lines.observed[i]),r:3.3,fill:"#fff",stroke:colors.observed,"stroke-width":1.8});
        }
    }
    const guide=mark(s,"line",{x1:left,x2:left,y1:top,y2:bottom,stroke:"#657f90",visibility:"hidden"});
    coords={lo,hi,left,right,x,y,guide,active,w};
    cursor=null;el("tip").hidden=true;el("reset").disabled=!windowed;
    value("plotLabel","Time "+num(first)+" to "+num(last)+" · "+fmt(hi-lo+1)+" observations · dashed guides mark measured features");
}
function index(e){
    const rect=el("plot").getBoundingClientRect(), atX=(e.clientX-rect.left)*coords.w/rect.width;
    const {lo,hi,x}=coords, t=series.t;
    let i=lo,j=hi;
    while(j-i>1){const k=(i+j)>>1;if(x(t[k])<atX)i=k;else j=k;}
    return Math.abs(atX-x(t[i]))<=Math.abs(atX-x(t[j]))?i:j;
}
function hover(i){
    cursor=i;
    const tip=el("tip");tip.replaceChildren(node("b","Time "+num(series.t[i],7)));
    for(const k of coords.active){
        const q=node("div");q.append(node("span",names[k]),node("b",num(series.lines[k][i],7)));
        q.style.color=colors[k];tip.append(q);
    }
    const pos=coords.x(series.t[i]);
    tip.hidden=false;const width=tip.offsetWidth;
    tip.style.left=Math.min(coords.w-width,Math.max(0,pos+width+12<coords.w?pos+10:pos-width-10))+"px";tip.style.top="14px";
    coords.guide.setAttribute("x1",pos);coords.guide.setAttribute("x2",pos);coords.guide.setAttribute("visibility","visible");
}
function focusZoom(key){
    let [a,b]=[0,series.t.length-1];
    const t=series.t, p=currentPair(), f=series.measured;
    const tests=current.features[el("event").value][el("target").value].parent.tests;
    const interval=key&&tests?.[key]?.interval;
    if(interval){
        const i=t.indexOf(interval[0]),j=t.indexOf(interval[1]), span=Math.max(6,Math.abs(i-j));
        a=Math.min(i,j)-span;b=Math.max(i,j)+span;
    } else if(p){
        const i=t.indexOf(p.peak_time),reach=Math.max(6,2*(i-p.start),Math.round((t.length-1)*.07));
        a=i-reach;b=i+reach;
    } else if(f.observed_trough_time!=null){
        const i=t.indexOf(f.observed_first_time),j=t.indexOf(f.observed_max_time),span=Math.max(5,Math.round(.35*(j-i)));
        a=i-span;b=j+span;
    } else {
        let i=t.indexOf(f.observed_max_time);
        if(i<=0 || i>=b) {
            const gap=series.lines.final.map((y,j)=>Math.abs(y-series.lines.observed[j]));
            i=gap.reduce((best,d,j)=>d>gap[best]?j:best,0);
        }
        const n=Math.max(4,Math.round(.15*(t.length-1)));
        a=i-n;b=i+n;
    }
    windowed=[Math.max(0,a),Math.min(t.length-1,b)];draw();
}
function wire(){
    options("task",cases.map(c=>[c.tag,c.tag+"  ·  "+plain(c.name)]),cases[0].tag);
    options("armSelect",stages.map(k=>[k,names[k]]),"final");
    value("key",study.key);
    for(const k of ["observed",...stages]){
        const label=node("label"), check=node("input"), swatch=node("i");
        check.type="checkbox";check.id="view-"+k;check.checked=show[k];check.style.accentColor=colors[k];
        check.onchange=()=>{
            show[k]=check.checked;
            if(!Object.values(show).some(Boolean))show[k]=check.checked=true;
            draw();
        };
        swatch.style.borderTop="3px "+(dashes[k]?"dashed":"solid")+" "+colors[k];
        label.append(check,swatch,node("span",names[k]));el("legend").append(label);
    }
    for(const item of study.examples){
        const b=button(item.title,()=>jump(item));
        b.append(node("small",item.tag));el("examples").append(b);
    }
    el("order").onchange=roster;
    el("task").onchange=()=>jump({tag:el("task").value},false);
    for(const k of ["event","target","pair"])el(k).onchange=refresh;
    el("traceBtn").onclick=()=>{pairMode=false;refresh();};
    el("pairBtn").onclick=()=>{pairMode=true;refresh();};
    el("focusBtn").onclick=()=>{el("pair").value=current.referral;pairMode=true;refresh();};
    el("armSelect").onchange=model;
    el("fullPrecision").onchange=model;
    el("zoom").onclick=()=>focusZoom();
    el("reset").onclick=()=>{windowed=null;draw();};
    const canvas=el("plot");
    canvas.onpointermove=e=>hover(index(e));
    canvas.onpointerleave=()=>{el("tip").hidden=true;coords.guide.setAttribute("visibility","hidden");};
    canvas.onpointerdown=e=>{dragX=index(e);canvas.setPointerCapture(e.pointerId);};
    canvas.onpointercancel=()=>{dragX=null;};
    canvas.onpointerup=e=>{
        const i=index(e);
        if(dragX!==null&&Math.abs(i-dragX)>2){windowed=[Math.min(i,dragX),Math.max(i,dragX)];draw();}
        else hover(i);
        dragX=null;
    };
    canvas.onkeydown=e=>{
        if(e.key==="Escape"){windowed=null;draw();return;}
        if(!["ArrowLeft","ArrowRight"].includes(e.key))return;
        e.preventDefault();hover(Math.min(coords.hi,Math.max(coords.lo,(cursor??coords.lo)+(e.key==="ArrowRight"?1:-1))));
    };
    window.addEventListener("resize",draw);
    function openHash(){
        const elements=location.hash.slice(1).split("/");
        if(!cases.some(v=>v.tag===elements[0]))return false;
        if(elements[1]==="pair")jump({tag:elements[0],pair:Number(elements[2]),aligned:!!totals.alignment&&elements[3]==="aligned",joint:!!totals.joint&&elements[3]==="joint"});
        else jump({tag:elements[0],event:elements[1],target:elements[2],feature:elements[3]});
        return true;
    }
    window.addEventListener("hashchange",openHash);
    if(!openHash())jump(study.examples[0],false);
}
rollup();wire();document.documentElement.dataset.ready="yes";
