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
