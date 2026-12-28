(() => {
"use strict";
const $ = id => document.getElementById(id);
const write = (id, value) => { $(id).textContent = value; };
const data = JSON.parse($("payload").textContent);
const linked = data.cases.filter(d => d.status === "linked");
const control = data.controls;
const colors = {sensor:"var(--ink)",best:"var(--good)",pilot:"var(--warn)",rival:"var(--violet)"};
const fmt = (v, d=4) => Math.abs(v) > 0 && Math.abs(v) < 10**(-d) ? v.toExponential(1) : v.toFixed(d);
const pct = (v, d=1) => {
    const p = 100*v;
    if (v === 0 || v === 1) return p + "%";
    if (p < 10**(-d)) return "<" + (10**(-d)).toFixed(d) + "%";
    if (100-p < 10**(-d)) return ">" + (100-10**(-d)).toFixed(d) + "%";
    return p.toFixed(d) + "%";
};
const range = ([a,b],digits=1) => pct(a,digits) === pct(b,digits) ? pct(a,digits) : pct(a,digits) + "–" + pct(b,digits);
const interval = ([a,b]) => a == null ? "—" : (a===b ? String(a) : a+"–"+b);
const status = {within_and_separated:"Match", misses_tolerance:"Miss", insufficient_margin:"Rival fits"};
const rivalLabel = name => name === "proxy" ? "Joint linear proxy" : name.replace("alternative_", "Alternative ");
const panel = (d,k="2") => d.panels[k].refined;
const passed = row => row.status === "within_and_separated";
const minGrid = a => a.length ? a[0] : "None through 64";
const siteLabel = fractions => fractions.map(x => pct(x,0)).join(" · ");
const budget = $("choose-budget"), sensor = $("choose-sensor"), eventChoice = $("choose-event");
const active = () => linked[Number(sensor.value)];
const item = (parent, tag, value, cls) => {
    const node = document.createElement(tag);
    if (value != null) node.textContent = value;
    if (cls) node.className = cls;
    parent.appendChild(node);
    return node;
};
const option = (host, value, name) => { item(host,"option",name).value = String(value); };
function row(host, cells) {
    const tr = item($(host),"tr");
    cells.forEach((cell,j) => {
        const node = item(tr,j===0 ? "th" : "td", cell);
        if (!j) node.scope="row";
    });
    return tr;
}
function table() {
    linked.forEach((d,i) => {
        option(sensor,i,d.system + " · " + d.sensor);
        const p = panel(d), g = panel(d,"grid");
        const label = passed(p) ? (passed(g) ? "Both" : "Selected only") : (passed(g) ? "Full grid only" : "Neither");
        const r = d.costs.min;
        const tr = row("overview",[d.sensor, fmt(p.normalized_rms.proposed),
            fmt(p.normalized_rms[p.nearest_rival]),fmt(g.normalized_rms.proposed),label,
            r ?? "—",r ? d.pilot_n + p.positions*r : "—"]);
        const code = document.createElement("span");
        code.textContent = d.system+" ";
        code.className = "channel";
        tr.children[0].prepend(code);
        tr.children[4].className = label==="Both" ? "good" : (label==="Neither" ? "bad" : "partial");
    });
}
function listEquations(host,fit) {
    item(host,"pre",fit.equations.join("\n"));
    const defs = Object.entries(fit.aliases).map(([k,v]) => k+" = "+v.channel+(v.divisor===1 ? "" : " / "+fmt(v.divisor,6)));
    item(host,"p","s = elapsed time / "+fit.time+".   "+defs.join(",   ")+".","math");
}
function appendix() {
    for (const d of data.cases) {
        const host = item($("models"),"details");
        const fit = d.fit;
        const label = d.sensor || Object.values(fit.aliases).filter(v => v.channel).map(v=>v.channel).join(", ");
        item(host,"summary",d.system+" · "+label.replaceAll("_"," "));
        for(const text of fit.quotes) item(host,"p","“"+text+"”");
        listEquations(host,fit);
        item(host,"p",d.sensor ? "The linked participant is "+fit.actor+". The sensor is "+d.sensor+"." :
            (fit.actor ? "The mathematical participant is "+fit.actor+". No unique cited measurement link was recorded." :
              "No unique required internal participant was registered for this test."));
        fit.alt.forEach((alt,i)=>{
            item(host,"p","Alternative "+(i+1)+" uses "+alt.actor+".");
            listEquations(host,alt);
        });
    }
    for (const [name,pin] of Object.entries(data.pins)) {
        item($("pins"),"dt",name.toLowerCase());
        item($("pins"),"dd",pin);
    }
    const labels = {
        clear:"Clear match",weak_inside:"Just inside the tolerance",target_boundary:"On the state threshold",
        outside:"Just outside the tolerance",rival_boundary:"On the rival threshold",proxy:"True proxy",
        all_miss:"Every candidate misses",correlation_known:"Correlation included",correlation_ignored:"Correlation ignored",
        bias_allowed:"Bias allowance included",bias_ignored:"Bias ignored"
    };
    for(const [key,name] of Object.entries(labels)) {
        const v = control.fixed[key];
        row("fixed",[name,...["posterior","guard","combined"].map(k => pct(v[k]/v.n,2))]);
    }
    for(let i=0;i<3;i++) {
        const c = control["calibration_"+i];
        row("calibration",[pct(c.weights[0]+c.weights[1],0),pct(c.frequency,2),
            range([c.mean_lower,c.mean_upper],2),fmt(c.prior_midpoint_brier),fmt(c.midpoint_brier)]);
    }
}
function svgItem(host, type, attrs, value) {
    const s = document.createElementNS("http://www.w3.org/2000/svg",type);
    for (const [k,v] of Object.entries(attrs)) s.setAttribute(k, v);
    if(value != null) s.textContent=value;
    host.append(s);
    return s;
}
function labelAxis(v, scale) {
    if (Math.abs(v)<scale*1e-10) return "0";
    if (Math.abs(v)>9999 || scale<0.003) return v.toExponential(1);
    return String(+v.toFixed(Math.min(9,Math.max(0,2-Math.floor(Math.log10(scale))))));
}
function chart(id, opts) {
    const host=$(id);
    const width=Math.floor(host.getBoundingClientRect().width);
    if(width<140) return;
    host.replaceChildren();
    const small=width<480;
    const h=opts.h || (small ? 235 : 265);
    const axis=opts.prob, left=axis ? 46 : 65, right=small ? 18 : 24, top=16, bottom=opts.caption ? 50 : 12;
    const bot=h-bottom, plotW=width-left-right, plotH=bot-top;
    const svg=svgItem(host,"svg",{width, height:h, role:"img","aria-label":opts.title});
    const lines=opts.lines;
    const all=lines.flatMap(l=>l.y);
    const ceiling=Math.max(...all), floor=Math.min(...all);
    const delta=(ceiling-floor || 1)*.06;
    const ymax=axis?1:ceiling+delta, ymin=axis?0:floor-delta;
    const x=t=>left+plotW*(opts.log ? Math.log2(t)/6 : t/opts.end);
    const y=v=>top+plotH*(ymax-v)/(ymax-ymin);
    const line=(a,b,c,d,color,pattern="")=>svgItem(svg,"line",{x1:a,y1:b,x2:c,y2:d,stroke:color,"stroke-dasharray":pattern});
    const text=(a,b,v,anchor="middle")=>svgItem(svg,"text",{x:a,y:b,"text-anchor":anchor},v);
    const ticks=axis ? [0,.25,.5,.75,1] : Array.from({length:opts.h?3:5},(_,i)=>floor+(ceiling-floor)*i/(opts.h?2:4));
    if(!axis && opts.h && floor<=0 && ceiling>=0) ticks[1]=0;
    let last=Infinity;
    for (const v of ticks) {
        if (last-y(v)<15) continue;
        last=y(v);
        line(left,y(v),width-right,y(v),v===0&&!axis?"var(--secondary)":"var(--rule)");
        text(left-7,y(v)+4,axis?pct(v,0):labelAxis(v,ymax-ymin),"end");
    }
    if(axis) {
        line(left,y(.90),width-right,y(.90),"var(--secondary)","4 4");
        text(left-7,y(.90)+4,"90%","end");
    }
    if(opts.caption){
        for(const t of opts.ticks(small)) text(x(t),bot+19,opts.format(t));
        text(left+plotW/2,h-6,opts.caption);
    }
    for(const t of opts.guides || []) line(x(t),top,x(t),bot,"var(--secondary)","3 5");
    for(const l of lines) {
        const points=l.y.map((v,i)=>[x(l.t[i]),y(v)]);
        const d=points.map(([a,b],i)=>(i?"L":"M")+a.toFixed(2)+" "+b.toFixed(2)).join(" ");
        const color=colors[l.name];
        svgItem(svg,"path",{d,fill:"none",stroke:color,"stroke-width":l.weight || 2.3,
            "stroke-linecap":"round","stroke-linejoin":"round","stroke-dasharray":l.dash||""});
        for(const i of l.mark || []){
            const [cx,cy]=points[i];
            svgItem(svg,"circle",{cx,cy,r:l.radius || 3.8,fill:"var(--card)",stroke:color,"stroke-width":2});
        }
    }
}
function showTrace() {
    const d=active(), g=panel(d,"grid"), p=panel(d);
    const v=d.events[Number(eventChoice.value)];
    const pilot=$("show-pilot").checked,rival=$("show-rival").checked;
    $("pilot-key").hidden=!pilot;
    $("rival-key").hidden=!rival;
    write("rival-name",rivalLabel(g.nearest_rival));
    const marks=v.sampled.map(i=>v.time[i]);
    const t=v.time, lines=[];
    if(rival) lines.push({name:"rival",t,y:v.rival,dash:"10 5 2 5",weight:1.8});
    if(pilot) lines.push({name:"pilot",t,y:v.pilot,dash:"2 5",weight:2.8});
    lines.push({name:"sensor",t,y:v.sensor,mark:v.sampled,radius:5,weight:2.6});
    lines.push({name:"best",t,y:v.best,dash:"7 5",weight:2.4});
    const title=d.system+" · "+d.sensor+" in sensor units · "+v.name;
    write("trace-title",title);
    chart("trace",{title,end:1,guides:marks,lines});
    const residual=v.best.map((x,i)=>(x-v.sensor[i])/d.unit);
    chart("residual",{title:"Full-grid calibration residual for "+title,end:1,h:166,
        caption:"Elapsed fraction of this event",ticks:s=>s?[0,.25,.5,.75,1]:Array.from({length:11},(_,i)=>i/10),format:x=>pct(x,0),
        guides:marks,lines:[{name:"best",t,y:residual,mark:v.sampled}]});
    const max=Math.max(...residual.map(Math.abs)),k=residual.map(Math.abs).indexOf(max);
    const rms=Math.sqrt(residual.reduce((a,x)=>a+x*x,0)/residual.length);
    write("event-caption","Readings at "+siteLabel(marks)+". The largest absolute error for this event is "+fmt(max)+" S at "+
        pct(t[k],2)+". Event RMS error is "+fmt(rms)+" S. The criterion pools events, so an individual excursion can exceed 0.10 S.");
    write("observation-takeaway", d.sensor+" has an RMS error of "+fmt(p.normalized_rms.proposed)+" S at the selected times and "+
        fmt(g.normalized_rms.proposed)+" S on the complete grid. Using the earlier pilot calibration throughout gives "+
        fmt(g.transfer_rms[0])+" S on the complete grid.");
    const affine = a => fmt(a[0],6)+(a[1]<0?" − ":" + ")+fmt(Math.abs(a[1]),6)+" × "+d.fit.actor;
    write("maps","Sensor SD in the pilot = "+fmt(d.unit,6)+"\nPilot map = "+affine(g.pilot_maps[0])+
        "\nSelected times = "+affine(p.assessment_calibration)+"\nFull grid = "+affine(g.assessment_calibration));
    $("sensitivity").replaceChildren();
    for(const key of ["1","2","4","grid"]) {
        const f=d.panels[key],z=f.refined;
        row("sensitivity",[key==="grid"?"All recorded times":siteLabel(f.fractions),z.positions,
            fmt(z.normalized_rms.proposed),fmt(z.normalized_rms[z.nearest_rival]),...["0.03","0.1","0.3"].map(t=>status[z.sensitivity[t]])]);
    }
    const cap = d.costs.if_cap;
    const reject = d.costs.rejected_subset;
    write("coverage-note",(cap ? "If the audited curvature limit were known in advance, the first grid resolving this comparison would use "+
        cap.toLocaleString("en-US")+" positions." : "The tested interpolation grids could not resolve this comparison even using the audited curvature limit.")+
        (reject?" Independently, the minimum squared error on "+reject+" clean positions alone exceeds the entire grid’s error allowance.":""));
}
function budgetDetails(){
    const d=active(),c=d.costs;
    const r=Number(budget.value), vertex=Number($("choose-prior").value);
    const prior=c.conditional[vertex], pred=prior.budgets[String(r)].nominal;
    const trial=d.trials[String(r)], first=trial.illustrative_draw;
    const freq=p=>pct(p,2);
    write("prior-result","The assumed prior chance of the joint claim is "+range(prior.event,2)+". If the claim holds, expected detection is "+
        range(pred.given_claim,2)+". Across all possible means under this prior, the chance of endorsement is "+range(pred.unconditional,2)+".");
    write("trial-result","With "+r+" repeat"+(r===1?"":"s")+" per position, both checks pass in "+
        trial.combined.successes.toLocaleString("en-US")+" of 2,048 trials ("+freq(trial.combined.rate)+"). "+
        "Requiring robustness to 1% arbitrary prior mass gives "+freq(trial.robust.rate)+".");
    $("example").replaceChildren();
    first.prior_sensitivity.forEach((p,i)=>{
        const tr=row("example",[pct(p.weights[0]+p.weights[1],0),range(p.prior_event,2),range(p.posterior_event,2),
            pct(p.outside_mass_lower,2)]);
        if(i===vertex) tr.className="touched";
    });
    write("example-note","For this draw the joint p-value is "+fmt(first.joint_p,6)+". The primary decision is "+
        (first.supported_without_contamination?"endorse the measurement claim":"unresolved")+
        ". Requiring 1% robustness gives "+(first.status==="measurement_endorsed"?"the same endorsement":"no endorsement")+".");
    const levels=Object.keys(d.trials).map(Number);
    const points = (name, key, dash) => ({
        name, t:levels, y:levels.map(n => d.trials[n][key].rate), dash, mark:levels.map((_,i)=>i)
    });
    chart("power",{title:d.sensor+" simulated endorsements",prob:true,log:true,
        caption:"Independent readings at each position",ticks:()=>levels,format:String,guides:[r],
        lines:[points("rival","posterior","10 4 2 4"),points("pilot","robust","2 4"),points("best","combined","7 4")]});
}
function power(){
    const d=active(), c=d.costs;
    write("power-title", "How many readings for "+d.sensor+"?");
    const r=c.min, summary=panel(d);
    const phrase = r ? "For "+d.sensor+", the smallest sufficient budget for the specified decision at the archived mean is "+
        r+" repeats at each of "+summary.positions+" positions. Fresh simulations give "+
        pct(c.previous[r-1].rate,2)+" at "+(r-1)+" and "+pct(c.previous[r].rate,2)+" at "+r+"." :
        "The archived "+d.sensor+" response is outside tolerance. Under this law the probability of endorsement is at most "+
        pct(.05/data.cases.length,3)+" at any fixed count. Extra repetitions cannot correct the trajectory.";
    write("budget-summary",phrase);
    $("budgets-table").replaceChildren();
    const brackets = v => interval([v.first_possible,v.first_sufficient]);
    const basic = c.detail["2"];
    row("budgets-table",["Pilot calibration is exact",brackets(basic.anticipated),"Hypothetical fixed mean, integer search"]);
    row("budgets-table",["Average over valid means",minGrid(c.planned.nominal),"Pilot information only, powers of two"]);
    row("budgets-table",["Average plus 1% robustness",minGrid(c.planned.sensitivity),"Same base priors, stricter decision, powers of two"]);
    row("budgets-table",["Archived sensor mean",r??"Impossible","Two times, integer search"]);
    row("budgets-table",["Archived plus 1% robustness",interval(c.extra),"Two times, integer bounds and simulation"]);
    for (const n of ["1","4"]) {
        const item=c.detail[n].conditional;
        row("budgets-table",[n==="1"?"One time per event":"Four times per event",brackets(item),
            panel(d,n).positions+" positions, different claim, archived mean"]);
    }
    const [low,high]=c.extra;
    const msg=low==null ? "The clean mismatch prevents a 90% target." :
        (low===high ? "The 1% condition needs "+low+" repeats per position for the archived mean." :
        "At "+low+" repeats the simultaneous simulation interval is "+range([c.mc[low].lower,c.mc[low].upper],2)+
        ", straddling 90%. At "+high+" the lower bound clears 90%.");
    write("robust-note",msg+" The numerical intervals spend 1% total simulation error over cases, integer counts and repeated integration steps. They do not cover errors in the underlying scientific assumptions.");
    budget.replaceChildren();
    for(const k of Object.keys(d.trials)) option(budget,k,k+" × "+summary.positions);
    budget.value=String(d.study.combined || c.planned.nominal[0] || 1);
    budgetDetails();
}
function allocation(){
    const [before,at]=control.allocations;
    const k=Number($("choose-pairs").value);
    write("pair-count",k+" + "+(at.total-k)+" intervention");
    write("pair-summary","For "+k+" sensor pairs and "+(at.total-k)+" intervention pairs, the probability of reaching 95% posterior support for the true driver is "+
        pct(at.powers[k],2)+". The 90% goal is "+(at.powers[k]>=.9 ? "met.":"missed."));
    function line(name,z,dash) {
        return {name,y:z.powers,t:z.powers.map((_,i)=>i),dash,mark:k<=z.total?[k]:[]};
    }
    chart("allocation",{title:"Detection under competing causal hypotheses",prob:true,end:at.total,
        caption:"Number of sensor pairs",ticks:s=>s?[0,10,20,30,40,54]:[0,5,10,15,20,25,30,35,40,45,50,54],
        format:String,guides:[k],lines:[line("best",at,"7 4"),line("pilot",before,"2 5")]});
}
function changeSensor() {
    const d=active();
    eventChoice.replaceChildren();
    let chosen=0, largest=-1;
    d.events.forEach((event,i)=>{
        const maximum=Math.max(...event.sensor.map((x,k)=>Math.abs(x-event.best[k])));
        if(maximum>largest) { largest=maximum;chosen=i; }
    });
    d.events.forEach((event,i)=>option(eventChoice,i,event.name+(i===chosen?" · max error":"")));
    eventChoice.value=String(chosen);
    showTrace();
    power();
}
table();
appendix();
changeSensor();
allocation();
sensor.addEventListener("change",changeSensor);
for(const id of ["choose-event","show-pilot","show-rival"]) $(id).addEventListener("change",showTrace);
for(const id of ["choose-prior","choose-budget"]) $(id).addEventListener("change",budgetDetails);
$("choose-pairs").addEventListener("input",allocation);
let frame;
window.addEventListener("resize",()=>{
    cancelAnimationFrame(frame);
    frame=requestAnimationFrame(()=>{ showTrace();budgetDetails();allocation(); });
});
})();
