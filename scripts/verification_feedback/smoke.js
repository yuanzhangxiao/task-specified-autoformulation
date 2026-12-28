(function smoke(){
 const out=document.createElement('pre');
 let checks=0;
 function check(ok,where){if(!ok)throw Error(where);checks++}
 const choice=(id, v)=>{$(id).value=v;$(id).dispatchEvent(new Event("change"));};
 try{
   check(tasks.length===9&&data.summary.length===12,"enrollment");
   check($("replication").hidden===!data.prior,"earlier results visibility");
   check($("alone").hidden===!data.isolated,"single-parent replay visibility");
   if(data.isolated)check($("singleGrade").querySelectorAll("tbody tr").length===2,"individual choices by grade");
   if(data.prior){
     check($("previous").querySelectorAll("tbody tr").length===6,"paired table");
     check($("contrast").textContent.includes(String(data.prior.audit.menus.counts.changed)),"correction");
   }
   check($("returnLosses").textContent.includes(String(data.lost.count)),"matched responses");
   const rows=[...$("byGrade").querySelectorAll("tbody tr")];
   check(rows.length===2&&rows.reduce((n,r)=>n+Number(r.children[1].textContent),0)===Object.keys(data.cases).length,"disjoint starting grades");
   check(rows.reduce((n,r)=>n+Number(r.children[3].textContent),0)===data.counts.filter(r=>r.method==="feedback"&&r.group==="operational").reduce((n,r)=>n+r.parents,0),"operational totals");
   check(!document.querySelector("script[src],link[rel=stylesheet],img[src]"),"network asset");
   for(const panel of Object.keys(panels)){
     choice("pool",panel);
     check($("systems").querySelectorAll("[data-system]").length===tasks.length,"system roster");
     check($("outcomes").querySelectorAll("tbody tr").length===methods(panel).length,"policies");
     check($("eventsCompared").textContent.includes("36 validation trajectories"),"all validation schedules");
     for(const link of $("eventsCompared").querySelectorAll("button")){
       choice("split","train");
       link.click();
       const selected=selection();
       check(selected.split==="validation"&&selected.s===link.dataset.task&&selected.index===+link.dataset.event,"event link");
       check(selected.chosen===mk(panel,"feedback"),"event comparison");
       const delta=avg(Object.values(selected.error(selected.chosen)))-avg(Object.values(selected.error(selected.base)));
       check(link.textContent.includes("increase")?delta>0:delta<0,"correct direction");
     }
     for(const task of tasks){
       $("systems").querySelector('[data-system="'+task+'"]').click();
       check($("task").value===task && $("pool").value===panel,"table link");
       for(const method of Array.from($("method").options,x=>x.value)){
         choice("method",method);
         const item=data.tasks[task];
         check($("pair").textContent.includes(item.policies[method].fit),"fit choice");
         check($("pair").querySelectorAll("pre").length===2,"equation display");
         check($("interpret").textContent.includes(Object.values(item.requirements)[0].quote),"public text");
         for(const split of ["train","validation"]){
           choice("split",split);
           const n=split==="validation"?4:16;
           check($("event").options.length===n&&$("chips").children.length===n,"events");
           $("chips").children[n-1].click();
           check(+$("event").value===n-1,"last event");
           choice("display","error");
           const svg=$("plots").querySelector("svg");
           const prev=$("plots").querySelector("output").textContent;
           svg.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowLeft",bubbles:true}));
           check(prev!==$("plots").querySelector("output").textContent,"interactive inspection");
           const event=item[split].observed[n-1];
           check($("plots").children.length===Object.keys(event.inputs).length+Object.keys(event.targets).length,"all channels");
           check(!/NaN|Infinity|undefined/.test($("plots").innerHTML),"nonfinite chart");
           choice("display","level");
         }
       }
     }
   }
   let total=0;
   for(const panel of ["joint","small"]){
     choice("sample",panel);
     for(const group of Array.from($("cohort").options,o=>o.value)){
       choice("cohort",group);
       const ref=data.counts.find(r=>r.panel===panel&&r.group===group);
       check($("case").options.length===ref.parents,"number of parents");
       for (const k of ["competitive","pass","updated_band"]){
         choice("threshold",k);
         check($("budgetCurve").querySelectorAll(".countBar").length===40,"pair counts");
       }
       if(group!=="all")continue;
       for(const code of Array.from($("case").options,o=>o.value)){
         choice("case",code);
         for(const arm of methods(panel).slice(1)){
           choice("arm",arm);
           const r=data.cases[code].after[arm];
           if(data.isolated){
             const item=data.isolated[code][arm], single=$("trace").querySelector(".single");
             check(single.textContent.includes(grade[item.grade])&&single.textContent.includes(fmt(item.loss)),"single-parent decision");
           }
           check($("trace").querySelectorAll("pre").length===1+Number(!!r.prior)+Number(!!r.slot),"equation ancestry");
           total++;
         }
       }
     }
   }
   check(total===136,"illustration coverage");
   check(document.body.scrollWidth<=window.innerWidth+2,"overflow "+document.body.scrollWidth+" / "+window.innerWidth);
   check(!$("budget").textContent.includes("undefined"),"work totals");
   out.textContent="ALL TESTS PASSED · "+checks+" assertions · "+window.innerWidth+" px · "+total+" interventions";
 } catch(error){out.textContent="FAILED "+error.stack;}
 document.body.replaceChildren(out);
})();
