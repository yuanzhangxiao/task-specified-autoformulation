// Only present in the test copy. The published report runs no automated actions.
async function smoke(){
 await ready;
 const check=(value,label)=>{if(!value)throw Error("Smoke: "+label);};
 check($("roster").querySelectorAll("tbody tr").length===9,"roster");
 check($("grid").querySelectorAll("tbody tr").length===136,"coverage");
 check($("swap").querySelectorAll("tbody tr").length===9,"counterfactuals");
 check($("resolution").innerText.includes("20 / 36"),"noise");
 check($("clamp").textContent.includes("too far"),"disputed step");
 $("precision").selectedIndex=1;clampPlot();
 check($("clamp").innerText.includes("DOP853")&&$("clamp").innerText.includes("12 / 12"),"solver sensitivity");
 $("model").value=current.r.lead;setupCompare();
 check($("evidence").textContent.includes("12 of 12"),"alternate");
 for(const x of archive){
  await openPool(x.pool);
  check($("multiples").querySelectorAll("svg").length===16,"small multiples");
  check($("model").options.length===x.admitted,"admissions");
  const candidates=Object.values(current.d.candidates);
  check(candidates.every(m=>m.checks[0].kind==="formal_paths"&&m.checks[0].status==="consistent"),"formal paths");
  for(const [grade,n] of [["supported",x.passed],["unresolved",x.open],["conflicting",x.contradicted]]){
    const group=candidates.filter(c=>c.eligible&&c.grade===grade);
    check(group.length===n,"group counts");
    if(!n)continue;
    await openPool(x.pool,false,grade);
    const example=current.d.candidates[$("model").value];
    check(example.eligible&&example.grade===grade&&example.loss===Math.min(...group.map(c=>c.loss)),"grade filters");
  }
  $("event").value=15;$("channel").value=current.z.targets.length-1;trajectory();
  check($("trajectory").querySelectorAll("svg").length===1,"original graph");
 }
 for(const title of ["supported","all_conflict","provisional","interpretation_gap"]){
  $("statusFilter").value=title;grid();
  check($("grid").querySelectorAll("tbody tr").length===data.summary.comparison.conditions.lead[title],"selector filter "+title);
 }
 for(const id of ["x14","x20","x32"])showChallenge(id);
 check($("replacements").querySelectorAll("tbody tr").length===16,"presentation study");
 for (const r of dev.filter(v=>v.presentation==="replaced")){
   await openPool(r.pool);
   check($("compare").value===r.new_lead,"alternative comparison");
   $("model").value=r.new_lead;setupCompare();
   check($("equations").innerText.includes(r.new_lead),"alternative equation");
 }
 for(const r of [dev.find(r=>r.stride===4),dev.find(r=>r.percent===10&&r.system==="chemotaxis"),linked.at(-1)]){
  await openPool(r.pool);
  check(current.d.candidates[r.forecast].loss===r.forecast_nmse,"score");
  check($("equations").innerText.length>20,"text");
  if(r.percent===10)check($("step").options.length===12,"matched steps");
 }
 check(!document.body.dataset.problem,"DOM problem");
 check(!document.querySelector("svg path[d*='NaN']"),"plot");
 check(document.documentElement.scrollWidth<=innerWidth+1,"page overflows viewport");
 return "OK";
}
function mark(result){document.body.replaceChildren(document.createTextNode("flow-qa "+result));document.body.dataset.qa=result;}
smoke().then(mark,(e)=>mark("FAIL "+e.message+" "+e.stack.slice(0,340)));
