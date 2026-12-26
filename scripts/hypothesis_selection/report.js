"use strict";
(() => {
const el = id => document.getElementById(id);
const value = id => el(id).value;
const data = JSON.parse(el("data").textContent);
const {systems,results} = data;
const names = Object.keys(systems);
const formats = {protected:"Protected", earlier:"Earlier reading", near:"Near ties", original:"Original"};
const armNames = {F:"Input-driven", D:"Coupled", H:"Hybrid"};
const words = {
    supported:"Checks passed", no_claims:"No claims", conflicting:"Conflict", unresolved:"Unresolved",
    bypass:"Forbidden bypass", no_model:"No model", conflict:"Conflict", consistent:"Supported"
};
const titles = {
    hidden_relay:"Internal relay", exclusive_relay:"Exclusive relay",
    positive_relay:"Positive mediated contribution", negative_relay:"Negative mediated contribution",
    shared_loss:"Shared removal", return_loop:"Hidden feedback", negative_loop:"Negative hidden feedback",
    positive_loop:"Positive hidden feedback", increases_rate:"Direct positive effect",
    decreases_rate:"Direct negative effect", limited_production:"Production limited by a depleting stock",
    adaptation:"Return after a sustained input change"
};
const num = x => {
    if(x === null || x === undefined) return "—";
    if(x === 0) return "0";
    if(Math.abs(x) < 0.0001 || Math.abs(x) >= 10000) return x.toExponential(2);
    return String(Number(x.toPrecision(5)));
};
const change = v => (v>0?"+":"")+num(v);
const ruleKey = () => value("rule")+"/"+value("arm");
const baseKey = () => "original/"+value("arm");
const current = () => systems[value("system")];
const subset = () => current()[value("fold")];
const choices = k => subset().selection[k][value("arm")];
const plotted = () => value("fold")==="full"?"full":"omitted";
const folds = phase => phase==="omitted"?["A","B"]:[phase];
const stage = fold => fold==="full"?"full fit":"fit "+fold;
function node(tag, text="", cls="") {
    const n = document.createElement(tag);
    if(cls) n.className=cls;
    if(text!=="") n.textContent=text;
    return n;
}
function fill(id, ...children) { el(id).replaceChildren(...children); }
function opt(id,k,text){el(id).add(new Option(text,k));}
function badge(k) {
    const style = ["consistent","supported"].includes(k)?"green":
        (["conflicting","conflict","bypass"].includes(k)?"red":"amber");
    return node("span",words[k]||k,"chip "+style);
}
function card(name,main,sub) {
    const n=node("div","","box");
    n.append(node("div",name,"note"),node("div",main,"big"),node("small",sub));
    return n;
}
function table(head, lines) {
    const wrap=node("div","","tbox"), t=node("table"), tr=t.createTHead().insertRow();
    for(const name of head) tr.append(node("th",name));
    const body=t.createTBody();
    for(const [items,cls] of lines){
        const row=body.insertRow();row.className=cls||"";
        for(const v of items) row.insertCell().append(v);
    }
    wrap.append(t);return wrap;
}
function chosenSystem(s,fold,rule=value("rule"),arm=value("arm")){
    return systems[s][fold].selection[rule][arm];
}
function primaryCase() {
    for(const test of [v=>v.common==="bypass",(_,d)=>d.changed,()=>true]) {
        for(const s of names) {
            if(test(chosenSystem(s,"full","original"),chosenSystem(s,"full"))) return s;
        }
    }
}
function focusCase(s, fold) {
    el("system").value=s; el("fold").value=fold;
    updateAll();
    el("case").scrollIntoView();
}
const interpretation={R:"Represented",U:"Unresolved",C:"Contradicted",A:"Unassessed"};
function grade(k){
    return node("span",interpretation[k],"chip "+({R:"green",U:"amber",C:"red",A:""}[k]));
}
function separate(s,f,rule) {
    const id=chosenSystem(s,f,rule).key;
    return {id,...data.independent.systems[s][f][id]};
}
function titleCase(key){
    return key.charAt(0).toUpperCase()+key.slice(1).replaceAll("_"," ");
}
function independent(){
    if(!data.independent)return;
    el("reviewLink").hidden=false;
    const rules=["original",value("rule")], assignments=folds(value("cohort"));
    const records=names.flatMap(s=>assignments.map(f=>({s,f,pair:rules.map(r=>separate(s,f,r))})));
    const tally=(field,g)=>records.map(({pair})=>pair.map(x=>field==="system"?Number(x.overall===g):
        Object.values(x.bullets).filter(v=>v===g).length))
        .reduce(([a,b],[c,d])=>[a+c,b+d],[0,0]);
    const counts=(type,g)=>tally(type,g).join(" → ");
    const total=records.reduce((sum,{pair})=>sum+Object.keys(pair[0].bullets).length,0);
    const jump=node("a","Inspect the independent review");
    jump.href="#review";
    fill("expert",node("strong","Independent assessment. "),
        "Fits representing all stated mechanisms   "+counts("system","R")+" out of "+records.length+
        ". Automatic checks can omit or add requirements. ",jump);
    const choices=records.flatMap(({s,f,pair:[a,b]})=>{
        return Object.keys(a.bullets).map(label=>{
            const link=node("button",s+" · "+systems[s].title+" · "+f,"link");
            link.onclick=()=>focusCase(s,f);
            return [[link,titleCase(label),grade(a.bullets[label]),grade(b.bullets[label]),
                a.id===b.id?a.id:a.id+" → "+b.id],s===value("system")&&f===value("fold")?"mark":""];
        });
    });
    const facts=node("div","","fact");
    for(const g of ["R","C","U"]){
        facts.append(card(interpretation[g]+" · fits",counts("system",g)+" of "+records.length,
            "Individual requirements   "+counts("obligation",g)+" of "+total));
    }
    const denom=assignments.length===2?"Each system contributes two separate fits, one for each training half. ":
       "Each system contributes one "+stage(assignments[0])+". ";
    fill("review",node("div","Independent reading  /  "+armNames[value("arm")],"k"),
        node("h2","Which mechanisms are represented?"),
        node("p",denom+"Orion, a separate AI agent, assessed the selected equations against the public wording independently of the automatic checklist. This review had no role in selection. Click a row to see the reason for its assessment."),
        facts,
        table(["System · fit","Public requirement","Original",formats[rules[1]],"Fitted slot"],choices),
        node("p","A fit counts as represented when all requirements are represented in that same equation system. A contradiction on any one takes precedence over unresolved evidence. A numerical fallback earns no mechanism credit. The actual physical origin can remain unknown.","note"));
}
function separateCase(){
    if(!data.independent)return;
    const s=value("system"), f=value("fold"), a=separate(s,f,"original"), b=separate(s,f,value("rule"));
    const box=node("div","","box");
    box.append(node("div","Independent review  ·  Orion  /  "+stage(f),"k"));
    for(const [key,v] of Object.entries(a.bullets)){
        const line=node("div","","sequence");
        line.append(node("span",titleCase(key)),grade(v)," → ",grade(b.bullets[key]));
        box.append(line);
    }
    for(const [i,rec] of (a.id===b.id?[a]:[a,b]).entries()){
        const line=node("p");
        line.append(node("strong",(a.id===b.id?"Both":i?formats[value("rule")]:"Original")+" · "+rec.id+"   "),rec.note);
        box.append(line);
    }
    fill("caseAssess",box);
}
function overview(){
    independent();
    const cohort=value("cohort"), prefix=value("arm"), active=ruleKey(), before=baseKey();
    const summary=results.summary[cohort], p=summary[active], old=summary[before];
    const d=results.comparisons[cohort][active+" - "+before], both=folds(cohort);
    const count = v => v.checks_complete+" / "+v.selections;
    fill("stats",
        card("Mean NMSE · "+prefix+" · "+cohort, num(old.mean)+" → "+num(p.mean), d.lower+" lower, "+d.tied+" tied, "+d.higher+" higher across systems"),
        card("Passed automatic checks",count(old)+" → "+count(p), "Equations passing all extracted requirements"),
        card("Selections changed",p.changed+" / "+p.selections,p.outside_band+" outside the original training error band"));
    const moved = names.filter(s=>both.some(f=>chosenSystem(s,f).changed));
    el("takeaway").textContent=(moved.length?"Selection changed for "+moved.map(s=>systems[s].title).join(", ")+". ":"The chosen equations were unchanged. ")+
        "The selected equations delivered "+p.primary+" of "+p.n+" curves."+
        (p.fallbacks?" The mean includes "+p.fallbacks+(p.fallbacks===1?" fallback.":" fallbacks."):"")+
        (p.all_vetoed?" Every option was vetoed in "+p.all_vetoed+(p.all_vetoed===1?" selection.":" selections."):"");
    const lines = names.map(s=>{
        const b=node("button",s+" · "+systems[s].title,"link");
        b.onclick=()=>focusCase(s,both.find(f=>chosenSystem(s,f).changed)||both[0]);
        const a=old.systems[s], v=p.systems[s], delta=v-a;
        const items=[b, num(a),num(v),node("span",change(delta),delta<0?"gain":delta>0?"loss":"")];
        for(const rule of ["original",value("rule")]) {
            const col=node("span");
            const common=both.map(f=>chosenSystem(s,f,rule));
            const collapse=both.length===2 && common[0].common===common[1].common &&
                common[0].common_checks_complete===common[1].common_checks_complete;
            for(const f of (collapse?[both[0]]:both)){
                const x=chosenSystem(s,f,rule);
                const chip=badge(x.common);
                if(both.length>1)chip.prepend((collapse?"A+B":f)+" · ");
                if(x.common==="supported"&&!x.common_checks_complete)chip.append(" *");
                col.append(chip);
            }
            items.push(col);
        }
        return [items,s===value("system")?"mark":""];
    });
    lines.push([["Mean / support",num(old.mean),num(p.mean),change(d.delta),count(old),count(p)],"total"]);
    fill("overall",table(["System","Original",formats[value("rule")],"Change","Original · automatic","Selected · automatic"],lines));
    const all=[];
    for(const k of Object.keys(armNames))for(const rule of ["original","earlier","protected","near"]){
        const label=rule+"/"+k, r=summary[label];
        all.push([[k+" · "+armNames[k],formats[rule],num(r.mean),num(r.median),num(r.mean_by_group),num(r.worst_event),
            r.primary+" / "+r.n, r.changed, count(r)],label===active?"mark":""]);
    }
    fill("all",table(["Roster","Selector","Mean","Median","Grouped mean","Worst event","Primary ODE","Changed","Checks supported"],all),
        node("p","The grouped mean weights "+p.groups+" groups equally. Pooled systems include "+Object.entries(results.plan.groups).map(([x,y])=>y+" with "+x).join(", ")+". * marks a gap in the reading even though the extracted checks passed.","note"));
}
function listing(claim){
    const s=claim.source,t=claim.target;
    return (titles[claim.kind]||claim.kind)+" · "+s+" → "+t;
}
function details(title,content) {
    const d=node("details");
    d.append(node("summary",title),content);return d;
}
function chain(title,path,model) {
    const seq=node("div","","sequence");
    const label=node("span",title,"pathLabel");
    seq.append(label);
    path.forEach((id,i)=>{
        if(i) {
            const edge=model?.active?.find(v=>v[0]===path[i-1]&&v[1]===id);
            const sign=edge?.[2]||"inactive";
            const tag=sign==="+"?"+":sign==="-"?"−":sign==="mixed"?"±":"?";
            const mark=node("span",tag+" →","mark "+(tag==="+"?"up":tag==="−"?"down":""));
            mark.title="Direct partial sign · "+sign;
            seq.append(mark);
        }
        const symbol=node("span",id,"symbol "+(id.startsWith("z")?"hidden":""));
        symbol.title=current().keys[id]||"Hidden coordinate";
        seq.append(symbol);
    });
    return seq;
}
function verdict(v,model) {
    const n=node("div");
    if(!v){n.append(badge("no_model"));return n;}
    n.append(badge(v.veto?"bypass":v.status));
    const facts=[];
    if(v.active_paths){
        for(const [label,key] of [["Relay","relay"],["Bypass","bypass"]]){
            const group=v.active_paths[key];
            if(!group.length)n.append(node("p",label+" · none active","note"));
            for(const p of group)n.append(chain(label,p,model));
        }
        if(!v.active_paths.bypass.length)for(const p of v.potential_paths.bypass)n.append(chain("Possible",p,model));
    }
    if(v.routes || v.loops){
        const records=v.routes||v.loops;
        if(!records.length)facts.push("No qualifying path");
        for(const r of records)n.append(chain("Sign "+(r.polarity||r.product),r.path,model));
    }
    if(v.observed)facts.push("Direct partial  "+v.observed);
    if(v.explicit_joint_loss!==undefined)facts.push(v.explicit_joint_loss?"Same fitted process removes both quantities.":"No explicit shared sink verified.");
    if(v.witnesses)facts.push(v.witnesses.length?v.witnesses.map(w=>"Stock "+w.depleted+" · "+w.route.join(" → ")).join("\n"):"No bound stock-to-product transfer verified.");
    if(v.episodes) {
        const a=v.episodes.filter(e=>e.informative);
        facts.push(a.length?a.filter(r=>r.returns).length+" of "+a.length+" measured excursions had the right direction and a partial return.":"No informative held changes in fitting.");
        if(a.length){
            const rows=a.map(e=>[[e.event,num(e.observed.height),num(e.predicted.height),num(e.observed.tail),num(e.predicted.tail)]]);
            n.append(details("Measured and predicted changes",table(["Fit row","Observed peak","Predicted","Observed end","Predicted"],rows)));
        }
    }
    if(v.reason) facts.push(v.reason);
    if(facts.length)n.append(node("pre",facts.join("\n")));
    return n;
}
function decisionCard(label, chosen) {
    const m=subset().list[chosen.key];
    const n=node("div","","box "+(label==="Original"?"before":"after"));
    n.append(node("div",label,"k"),node("h3",chosen.key+" · "+m.name),badge(chosen.common));
    n.append(node("p","Training NMSE "+num(chosen.loss)+" · "+m.origin,"note"));
    return n;
}
function reading(){
    const task=current(), s=value("system"), k=value("arm"), f=value("fold");
    const fit=subset(), left=choices("original"), right=choices(value("rule"));
    const old=fit.list[left.key].review, rec=fit.list[right.key].review;
    const claims=task.reading.claims, set=fit.sets[k];
    el("systemHeading").textContent=s+" · "+task.title;
    el("caseTop").textContent=armNames[k]+" · "+stage(f)+" · "+
        Object.entries(task.keys).map(([a,b])=>a+" = "+b).join("    ·    ");
    const context=node("div","","box");
    const quotes=[...new Set([...claims.map(v=>v.quote),...Object.values(task.reading.uncovered)])];
    const firstList=task.text.split(/\n\s*\n/).find(para=>/^\s*[-*]\s+/m.test(para));
    const bullets=firstList? firstList.split("\n").filter(q=>/^\s*[-*]\s+/.test(q)).map(q=>q.trim()):[];
    if(bullets.length)context.append(node("div","First list in the public text","k"));
    for(const q of bullets)context.append(node("blockquote",q));
    const extra=quotes.filter(s=>!bullets.includes(s));
    if(extra.length)context.append(node("div",bullets.length?"Other lines cited or flagged by Qwen":"Lines cited or flagged by Qwen","k"));
    for(const q of extra)context.append(node("blockquote",q));
    if(!quotes.length)context.append(node("p","No public statement reached agreement. See the detailed readings below."));
    context.append(node("small","Supplied formal checks   "+task.formal.map(([a,b,c])=>a+" → "+b+" ("+c+")").join(", ")));
    fill("readingText",context);
    fill("caseStats",decisionCard("Original",left),decisionCard(formats[value("rule")],right));
    let text=right.changed?"The choice changed "+(right.in_original_band?"within":"outside")+" the original error band. ":"The same equation won. ";
    if(right.all_vetoed)text+="Every candidate considered violated a prohibition. Only the original numerical reference is shown. ";
    if(right.common!=="supported"||!right.common_checks_complete)text+="Withhold a complete scientific interpretation. ";
    else text+="The equation supports all extracted checks. Its physical interpretation remains a hypothesis. ";
    if(claims.length && left.scope.length) text+=set.supported.length+" of "+left.scope.length+" eligible fits support all the new checks. ";
    text+=Object.keys(set.hypotheses).length+" distinct signed graph and evidence patterns were retained.";
    if(right.blocked.length) text+=" The selector blocked "+right.blocked.length+(right.blocked.length===1?" fit":" fits")+" with active bypasses.";
    if(value("rule")==="earlier")text+=" The earlier reading was used to select. Below, both are assessed on the new reading.";
    el("decision").textContent=text;
    separateCase();
    const sections=claims.map((v,i)=>{
        const box=node("div","","claimbox");
        box.append(node("h3",listing(v)),node("small",v.citation+" · "+v.seeds.length+" of 3 votes · "+v.quote));
        const cols=node("div","","grid");
        const a=verdict(old?.findings[i],fit.list[left.key]),b=verdict(rec?.findings[i],fit.list[right.key]);
        a.prepend(node("p","Original","note"));b.prepend(node("p",formats[value("rule")],"note"));cols.append(a,b);box.append(cols);
        const pool=left.scope.map(id=>fit.list[id].review.findings[i]);
        box.append(node("small",pool.filter(h=>h.status==="consistent").length+" supported · "+pool.filter(h=>h.status==="unresolved").length+" unresolved · "+pool.filter(h=>h.status==="conflict").length+" in conflict across eligible fits"));
        return box;
    });
    const checks=node("div","","box");
    checks.append(node("h3","What was achievable within this roster?"));
    const p=fit.opportunities[k];
    for(const mode of ["verified","compatible"]){
        const test=p[mode];
        const standard=mode==="verified"?"support all checks":"avoid all conflicts";
        if(test.status==="no_claims"||test.status==="no_fits")continue;
        if(test.count){
            checks.append(node("p",test.count+" of "+left.scope.length+" eligible fits can "+standard+"."));
        }else if(test.status==="single"){
            const title=listing(claims[test.blocking[0]]);
            const why=mode==="verified"?"No eligible fit verified this check":"Every eligible fit conflicted with this check";
            checks.append(node("p",why+" — "+title+"."));
        }else{
            const list=node("ul");
            for(const i of test.blocking)list.append(node("li",listing(claims[i])+" · Without this check, "+test.witnesses[i]+" meets the others in this group."));
            checks.append(node("p","No fit can "+standard+" in the following group together."),list);
        }
    }
    if(claims.length&&left.scope.length)sections.push(checks);
    fill("readings",...sections);
    if(Object.keys(task.reading.uncovered).length || task.reading.missing.length){
        el("readings").prepend(node("p","The reading has an uncovered statement or missing vote. See the detailed readings below.","call"));
    }
    const v = node("div");
    for(const [h,items] of [["Previous reading",task.previous],["New reading",claims]]){
        v.append(node("h3",h));
        if(!items.length)v.append(node("p","No agreed claims."));
        for(const c of items)v.append(node("p",listing(c)+" · "+c.seeds.length+"/3 · "+c.quote));
    }
    v.append(details("Minority, uncovered or unavailable readings",node("pre",JSON.stringify({
        minority:task.reading.minority,uncovered:task.reading.uncovered,missing:task.reading.missing},null,2))));
    v.append(node("pre",task.text));fill("public",v);
}

function graph(heading, time, series, colors, width) {
    const ns="http://www.w3.org/2000/svg";
    const svg=(tag,attrs,txt)=>{
        const v=document.createElementNS(ns,tag);
        for(const [k,x] of Object.entries(attrs))v.setAttribute(k,x);
        if(txt!==undefined)v.textContent=txt;
        return v;
    };
    const fig=node("figure","","box");
    fig.append(node("h3",heading));
    const w=Math.max(340,Math.round(width)), h=w<500?246:276;
    const left=w<500?76:88, right=w-20, top=12, bottom=h-43;
    const xmin=time[0], xmax=time[time.length-1];
    let low=Infinity,high=-Infinity;
    for(const vals of series) for(const v of vals){low=Math.min(low,v);high=Math.max(high,v);}
    const pad=high>low?(high-low)*.07:Math.max(.01,Math.abs(low)*.05);
    low-=pad;high+=pad;
    const sx=t=>left+(right-left)*(t-xmin)/(xmax-xmin);
    const sy=y=>bottom-(bottom-top)*(y-low)/(high-low);
    const root=svg("svg",{viewBox:"0 0 "+w+" "+h,role:"img",class:"plot","aria-label":heading+" over time"});
    const label={fill:"#516678","font-size":w<500?11:13};
    for(let j=0;j<=4;j++){
        const y=low+(high-low)*j/4;
        root.append(svg("line",{x1:left,x2:right,y1:sy(y),y2:sy(y),stroke:"#dee6e4"}));
        root.append(svg("text",{...label,x:left-9,y:sy(y)+4,"text-anchor":"end"},num(y)));
    }
    const ticks=w<500?3:6;
    for(let j=0;j<=ticks;j++){
        const t=xmin+(xmax-xmin)*j/ticks;
        root.append(svg("text",{...label,x:sx(t),y:bottom+19,"text-anchor":j===ticks?"end":"middle"},num(t)));
    }
    root.append(svg("text",{...label,x:(left+right)/2,y:h-3,"text-anchor":"middle"},"Time"));
    for(let i=0;i<series.length;i++){
        const p=series[i].map((v,j)=>sx(time[j]).toFixed(3)+","+sy(v).toFixed(3)).join(" ");
        root.append(svg("polyline",{points:p,stroke:colors[i],fill:"none","stroke-width":i===0?3:2.4,
            "stroke-dasharray":i===1?"8 5":i===2?"3 2":"none","stroke-linejoin":"round","stroke-linecap":"round"}));
    }
    const cursor=svg("line",{y1:top,y2:bottom,stroke:"#526578","stroke-dasharray":"2 3"});
    root.append(cursor);
    const caption=node("figcaption");
    function show(j){
        cursor.setAttribute("x1",sx(time[j]));cursor.setAttribute("x2",sx(time[j]));
        caption.textContent="Time "+num(time[j])+"   ·   "+series.map((v,i)=>
            (series.length===1?"Supplied":["Observed","Original",formats[value("rule")]][i])+" "+num(v[j])).join("    ·    ");
    }
    root.addEventListener("pointermove",evt=>{
        const rect=root.getBoundingClientRect(), x=(evt.clientX-rect.left)*w/rect.width;
        let closest=0;
        for(let j=1;j<time.length;j++)if(Math.abs(sx(time[j])-x)<Math.abs(sx(time[closest])-x))closest=j;
        show(closest);
    });
    let chosen=series[0].reduce((i,v,j)=> Math.abs(v-series[0][0])>Math.abs(series[0][i]-series[0][0])?j:i,0);
    show(chosen);
    fig.append(root,caption);return fig;
}
function plot(){
    const task=current(), event=task.events[Number(value("event"))], rec=event[plotted()];
    const a=baseKey(), b=ruleKey(), old=rec.curves[rec.selection[a]], chosen=rec.curves[rec.selection[b]];
    const x=rec.scores[a],y=rec.scores[b];
    function describe(q){
        return num(q.nmse)+(q.fallback?" (fallback via "+q.method+")":"");
    }
    el("outcome").textContent=task.title+" · "+stage(rec.fit)+" · "+event.id+" · Event NMSE "+describe(x)+" → "+describe(y)+
        (rec.selection[a]===rec.selection[b]?". Both choices use the same fit.":"");
    el("legendNew").textContent=formats[value("rule")];
    const w=el("graphs").clientWidth-36;
    const charts=task.targets.map(name=>graph(name,event.time,[event.observed[name],old[name],chosen[name]],["#1b3241","#b0521f","#007f92"],w));
    const u=node("div");
    for(const [k,v] of Object.entries(event.inputs))u.append(graph(k,event.time,[v],["#6345a1"],w-44));
    fill("graphs",...charts,details("Show supplied signals",u));
}
function drawPair(){
    if(!el("matched").open||el("pair").value==="")return;
    const sys=current(), choice=sys.pairs[Number(value("pair"))];
    const lo=sys.events[choice.base], hi=sys.events[choice.compare], phase=plotted();
    const initial=choice.kind==="initial value", t=lo.time, k=choice.name;
    const offset=initial?hi.observed[k][0]-lo.observed[k][0]:null;
    const delta=(a,b)=>a.map((v,i)=>v-b[i]);
    const keys=[baseKey(),ruleKey()];
    const fallback=[hi,lo].some(v=>keys.some(p=>v[phase].scores[p].fallback));
    const message=hi.id+" − "+lo.id+" · "+k+(initial?
        " starts at "+num(hi.observed[k][0])+" versus "+num(lo.observed[k][0])+".":" is the only supplied signal that changes.");
    fill("pairCaption",message);
    if(fallback)el("pairCaption").append(node("strong"," A numerical fallback contributed. These differences cannot be attributed to the two selected equations.","loss"));
    const w=el("pairPlots").clientWidth-36, plots=[];
    if(!initial)plots.push(graph("Change in "+k,t,[delta(hi.inputs[k],lo.inputs[k])],["#6345a1"],w));
    const order=initial?[...sys.targets.filter(y=>y!==k),k]:sys.targets;
    for(const target of order){
        const series=[delta(hi.observed[target],lo.observed[target])];
        for(const arm of keys){
            const ys=v=>v[phase].curves[v[phase].selection[arm]][target];
            series.push(delta(ys(hi),ys(lo)));
        }
        const fig=graph("Change in "+target,t,series,["#1b3241","#b0521f","#007f92"],w);
        if(initial&&target!==k){
            const effects=series.map(d=>num((d[1]-d[0])/((t[1]-t[0])*offset)));
            fig.append(node("p","First interval slope difference per unit change in the starting value of "+k+
                "   ·   Observed "+effects[0]+"   ·   Original "+effects[1]+"   ·   "+formats[value("rule")]+" "+effects[2]+".","note"));
        }
        plots.push(fig);
    }
    fill("pairPlots",...plots);
}
function matching(){
    const task=current(), keep=value("pair");
    el("pair").replaceChildren();
    for(const [i,c] of task.pairs.entries()){
        const a=task.events[c.base], b=task.events[c.compare];
        if([a,b].every(v=>v[plotted()].fit===value("fold"))){
            opt("pair",i,b.id+" − "+a.id+" · "+c.name+" · "+c.kind);
        }
    }
    if([...el("pair").options].some(v=>v.value===keep))el("pair").value=keep;
    el("matched").hidden=!el("pair").options.length;
    fill("pairPlots");
    drawPair();
}
function worst(){
    let best=-1,id=0;
    for(const option of el("event").options) {
        const o=current().events[option.value][plotted()].scores;
        const d=Math.abs(o[ruleKey()].nmse-o[baseKey()].nmse);
        if(d>best){id=option.value;best=d;}
    }
    el("event").value=id;plot();
}
function equation(id,title,style,extra=false){
    const m=subset().list[id], v=m.text, card=node("div","","box "+style);
    card.append(node("div",title,"k"),node("h3",id+" · "+m.origin+" · "+m.name));
    if(m.issues.length)card.append(node("p",m.issues.join(" · "),"loss"));
    card.append(node("p","Fitting NMSE "+num(m.loss),"note"));
    if(v) {
        if(v.hypothesis)card.append(node("p","Qwen hypothesis · "+v.hypothesis));
        if(v.roles.length)card.append(node("p",v.roles.join("\n"),"note"));
        card.append(node("pre",[...v.equations,"",...v.starts].join("\n")));
        card.append(node("p",v.axes.join("   ·   "),"note"));
        if(v.converted)card.append(details("Unscaled equations",node("pre",v.converted)));
    }
    if(m.active){
        const g=node("div","","graph");
        g.append(node("p","Active direct partial signs on fitting events"),node("pre",m.active.map(([s,t,o])=>s+" → "+t+"    "+o).join("\n")));
        card.append(details("Inspect fitted graph",g));
    }
    if(m.review&&extra)for(const v of m.review.findings)card.append(node("h3",listing(v)),verdict(v,m));
    return card;
}
function alternative(){
    fill("alternative",equation(value("slot"),"Inspection only","",true));
}
function updateCase(){
    reading();
    const unit=current(), fit=subset(), b=choices(value("rule")), a=choices("original");
    el("event").replaceChildren();
    unit.events.forEach((v,i)=>{if(v[plotted()].fit===value("fold"))opt("event",i,v.id);});
    plot();matching();
    fill("selectedModels",equation(a.key,"Original selection","before"),equation(b.key,formats[value("rule")]+" selection","after"));
    el("slot").replaceChildren();
    const records=fit.sets[value("arm")], choicesHere=[...fit.order[value("arm")]];
    if(fit.list.parent.review)choicesHere.push("parent");
    const stars=new Set(Object.values(records.hypotheses).map(o=>o.representative));
    for(const id of choicesHere){
        const m=fit.list[id], marks=(stars.has(id)?"★ ":"")+(records.frontier.includes(id)?"◆ ":"");
        opt("slot",id,marks+id+" · "+m.name+" · "+(m.issues.length?"failed":num(m.loss)));
    }
    el("slot").value=b.key==="numerical_only"?choicesHere[0]:b.key;
    alternative();
}
function updateAll(){overview();updateCase();}
el("slot").onchange=alternative;
el("event").onchange=plot;
el("matched").ontoggle=drawPair;
el("pair").onchange=drawPair;
el("next").onclick=()=>{const v=el("event");v.selectedIndex=(v.selectedIndex+1)%v.options.length;plot();};
el("worst").onclick=worst;
el("swap").onclick=()=>{
    for(const s of names)for(const f of ["full","A","B"])if(chosenSystem(s,f).changed){focusCase(s,f);return;}
};
el("arm").onchange=updateAll;
el("rule").onchange=updateAll;
el("cohort").onchange=()=>{
    el("fold").value=folds(value("cohort"))[0];updateAll();
};
el("fold").onchange=updateAll;
el("system").onchange=updateAll;
for(const s of names)opt("system",s,s+" · "+systems[s].title);
el("system").value=primaryCase();
el("work").textContent="The new reading used "+data.calls+" shared calls, "+data.tokens.toLocaleString("en-US")+" reported tokens and "+
    Math.round(data.seconds)+" provider seconds. "+data.behavior_replays+" additional fitting-data simulations checked the direction of recovery. No parameters were refitted.";
el("seals").textContent=["Training fits",data.fits,"Selections",results.plan.selection,"Forecasts",results.plan.issued,"Scores",data.score_digest].join("\n");
if(data.independent)el("seals").textContent+="\nIndependent review table\n"+data.independent.artifact_sha256;
updateAll();
let frame=0;
window.addEventListener("resize",()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(()=>{plot();drawPair();});});
})();
