// Included only by --check-page, in a temporary offline copy.
(() => {
  const el=id=>document.getElementById(id);
  const errors=[];
  const ensure=(v,m)=>{if(!v)throw Error(m);};
  window.addEventListener("error",e=>errors.push(e.message));
  const spin=async fn=>{
    for(let i=0;i<500;i++){
      if(errors.length||document.body.dataset.error)throw Error(errors.join(" ")+document.body.dataset.error);
      if(fn())return;
      await new Promise(resolve=>setTimeout(resolve,20));
    }
    throw Error("Report failed to respond");
  };
  function select(id,value){
    const node=el(id);
    node.value=String(value);
    ensure(node.selectedIndex!==-1,id+" missing option "+value);
    node.dispatchEvent(new Event("change"));
  }
  function inspect(id){
    ensure(el(id+"Plot").querySelectorAll("polyline").length>=1,"Empty plot "+id);
    ensure(el(id+"Plot").querySelectorAll("circle").length>=1,"Empty measurements "+id);
    ensure(!/undefined|NaN|Infinity|\[object Object\]/.test(el(id).innerHTML),"Plot or equation text "+id);
    ensure(el(id+"Cards").querySelector("pre")?.textContent.length>5,"No equation");
    ensure(!errors.length,errors.join(" "));
    ensure(document.documentElement.scrollWidth<=innerWidth+1,"Page overflow "+id);
  }
  async function test(){
    await spin(()=>document.body.dataset.ready==="yes");
    const mode=location.hash.slice(1);
    if(mode){
      const target=el(mode);
      ensure(target,"Unknown test anchor");
      const page=document.createElement("main");
      page.className="wrap";
      page.appendChild(target);
      document.body.replaceChildren(page);
      window.scrollTo(0,0);
      return;
    }
    for(const area of ["archive","probes","participant"])inspect(area);
    ensure(el("primaryTable").querySelectorAll("tbody tr").length===9,"Primary count");
    ensure(el("gaps").querySelectorAll("tbody tr").length===7,"Coverage gaps");
    ensure([...el("gaps").querySelectorAll("tbody tr")].every(r=>r.cells[2].textContent.length>20),"Unexplained gap");
    ensure(el("poolTable").querySelectorAll("tbody tr").length===136,"Training count");
    ensure(el("controlList").querySelectorAll("details").length===12,"Control count");
    ensure(el("links").querySelectorAll("tbody tr").length===9,"Supplement count");
    const examples=[["mesh","archive","j03"],["provisional","probes","r15"],["orientation","probes","r18"],["junction","participant","r14"]];
    for(const [k,a,v] of examples){
      document.querySelector('[data-case="'+k+'"]').click();
      await spin(()=>el(a+"Second").value===v);
      inspect(a);
    }
    select("archiveTarget",0);
    select("archiveTime",15);
    select("archiveSecond","");
    inspect("archive");
    for(const area of ["archive","probes","participant"]){
      const keys=[...el(area+"Case").options].map(o=>o.value);
      for(const key of keys){
        const original=el(area+"Case");
        select(area+"Case",key);
        await spin(()=>el(area+"Case")!==original);
        inspect(area);
        select(area+"Second","");
        const list=el(area+"First");
        select(area+"First",list.options[list.options.length-1].value);
        select(area+"Time",8);
        const count=()=>el(area+"Plot").querySelector("polyline").points.length;
        const n=count();
        select(area+"Window",5);
        ensure(count()>1&&count()<n,"Time window did not zoom");
        inspect(area);
        select(area+"Window",0);
        ensure(count()===n,"Whole event did not restore the full clock");
        inspect(area);
      }
    }
    let steps=0,clear=0;
    for(const choice of el("samplingCase").options){
      const old=el("samplingPair").firstChild;
      select("samplingCase",choice.value);
      await spin(()=>el("samplingPair").firstChild!==old);
      for(const pair of el("samplingPair").options){
        select("samplingPair",pair.value);
        steps++;
        for(const view of ["absolute","controlled"]){
          select("samplingMode",view);
          ensure(!/NaN|undefined|Infinity/.test(el("samplingPlot").innerHTML+el("samplingCaption").textContent),"Broken contrast");
          ensure(el("sampleExtent").textContent.includes("Model return")&&!/NaN/.test(el("sampleExtent").textContent),"Missing return size");
          ensure(el("samplingPlot").querySelectorAll("circle").length>1,"Missing observations");
          ensure(el("samplingPlot").querySelector("polyline").points.length>1,"Missing simulation");
        }
        if(!el("samplingCaption").textContent.includes("Data inconclusive"))clear++;
      }
    }
    ensure(steps===192&&clear===170,"Wrong recovery sample");
    select("byResult","supported");
    await spin(()=>el("poolTable").querySelectorAll("tbody tr").length===24);
    el("changed").click();
    await spin(()=>el("poolTable").querySelectorAll("tbody tr").length===10);
    document.documentElement.innerHTML="<body>PASS offline inspection "+innerWidth+"</body>";
  }
  test().catch(e=>{document.documentElement.innerHTML="<body>Failure</body>";document.body.textContent="Failed "+e.stack;});
})();
