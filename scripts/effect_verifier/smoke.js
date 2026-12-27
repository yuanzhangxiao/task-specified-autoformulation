// For a temporary local test copy only. Throw away the data before dumping the DOM.
(() => {
  const errors=[];
  const assert=(truth,msg)=>{if(!truth)throw new Error(msg);};
  window.addEventListener("error", ev=>{errors.push(ev.message);});
  const checkView=()=>{
    assert(document.querySelectorAll("#plots svg").length>=2,"Missing panels");
    const invalid=/NaN|undefined|Infinity|\[object Object\]/;
    assert(!invalid.test(document.getElementById("plots").innerHTML),"Nonfinite plot");
    const body=document.getElementById("inspect").textContent;
    const wrong=body.search(invalid);
    if(wrong!==-1)throw new Error("Broken inspector "+body.slice(Math.max(0,wrong-48),wrong+80));
  };
  const move=(id,k)=>{
    const o=document.getElementById(id);o.value=String(k);
    assert(o.selectedIndex!==-1,"Missing option "+k);
    o.dispatchEvent(new Event("change"));
    assert(!errors.length,errors.join("\n"));
  };
  let state;
  try{
    assert(document.body.dataset.ready==="yes","Report failed to initialize");
    assert(document.documentElement.scrollWidth<=innerWidth+1,"Page width");
    for(const k of [0,.25,.5,.75,1,1.25,1.5,1.75,2]){
      el("stepGain").value=k;
      el("stepGain").dispatchEvent(new Event("input"));
      for(const d of [0,1]){
        el("stepDirect").checked=!!d;
        el("stepDirect").dispatchEvent(new Event("change"));
        const u=stepState(k,d,1), start=stepState(k,d,0);
        assert(start.y===0 && start.z===0,"Wrong initial preparation");
        assert(Math.abs(u.y-u.frozen+k*(1-2/Math.E))<1e-14,"Wrong internal contribution");
        assert(Math.abs(stepState(k,d,100).y-(d-k))<1e-14,"Wrong limit");
        assert(el("stepReading").textContent.includes(u.y.toFixed(3)),"Wrong level");
        assert(el("stepPlots").querySelectorAll("svg").length===2,"Step plots missing");
      }
    }
    el("stepReset").click();
    assert(el("stepVal").value==="1.00" && el("stepDirect").checked,"Step reset failed");
    assert(el("stepReading").textContent.includes("0.368"),"Wrong peak after the step");
    assert(el("stepReading").textContent.includes("−0.632") || el("stepReading").textContent.includes("-0.632"),"Wrong hidden contribution");
    assert(!/undefined|NaN|\[object Object\]/.test(document.body.innerText),"Bad headline data");
    let fits=0,ports=0,panels=0;
    for(const jump of document.querySelectorAll("[data-pick]")){
      jump.click();
      assert(String(el("case").value)===jump.dataset.pick,"Wrong anchor");
      if(jump.dataset.slot)assert(el("fit").value===jump.dataset.slot,"Wrong example fit");
      if(jump.dataset.pair)assert(el("pair").value===jump.dataset.pair,"Wrong example channel");
      checkView();
    }
    for(let i=0;i<systems.length;i++){
      move("case",i);
      assert(model().winner,"Wrong default selection");
      for(const slot of Object.keys(item().models)){
        move("fit",slot);
        fits++;
        const round=model();
        for(const r of round.pairs){
          move("pair",r.source+"/"+r.target);
          ports++;
          for(let j=0;j<item().events.length;j++){
            move("event",j);checkView();
            panels++;
          }
        }
      }
    }
    assert(fits===Object.values(primary.classes).reduce((a,x)=>a+x.n,0),"Missing reviewer equation");
    assert(ports>0&&panels>=ports,"Missing controls");
    state=["OK",innerWidth,systems.length,fits,ports,panels,secondary?"both":"primary"].join(" ");
  }catch(err){state="FAILED "+err.message+"\n"+err.stack;}
  document.body.innerHTML="";
  document.head.innerHTML="";
  document.body.textContent=state;
})();
