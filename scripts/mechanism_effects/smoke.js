// Append to a disposable copy of the report, after the application script.
(function(){
 const check=(v,msg)=>{if(!v)throw new Error(msg);};
 const change=(id,v)=>{
   const node=$(id);node.value=String(v);
   check(node.selectedIndex>=0,"Missing "+id+" "+v);
   node.onchange();
 };
 let result;
 try {
   check(document.documentElement.dataset.ready==="true","Setup "+$("error").textContent);
   let fits=0,pairs=0,schedules=0,controls=0;
   const totals=summary.totals;
   check(keys.length===totals.systems,"Systems");
   const valid=()=>{
     check(plots.length===4 && $("plots").querySelectorAll("svg").length===4,"Plot count");
     const bad=/NaN|undefined|Infinity|\[object Object\]/;
     for(const id of ["explore","exampleInfo","checks","systemTable"]){
        check(!bad.test($(id).textContent),"Invalid text "+id+" "+pick()+" "+item().slot);
     }
     check(!bad.test($("plots").innerHTML),"Plot data");
     check(plots.every(p=>p.x.length>1&&p.lines.every(line=>line[1].length===p.x.length)),"Array lengths");
   };
   const width=()=>{
       check(document.body.scrollWidth<=innerWidth+1,"Overflow "+document.body.scrollWidth+" / "+innerWidth);
   };
   width();
   examples.forEach((x,i)=>{
     $("story"+i).click();
     check(pick()===x.k && +$("time").value===x.focus,"Story");valid();
   });
   $("visual").click();check(pick()===labels.pairs.self[0],"Self feedback");
   keys.forEach((k,i)=>{
     $("go"+i).click();check(pick()===k&&item().selected,"Selection");
     change("system",k);
     for(const f of Object.values(cases[k].models)){
       change("model",f.slot);fits++;
       check(item().slot===f.slot,"Model");
       for(let j=0;j<f.pairs.length;j++){
         change("pair",j);pairs++;
         for(let e=0;e<cases[k].events.length;e++){
           change("event",e);schedules++;
           $("time").value=$("time").max;$("time").oninput();
           if(e===0||e===cases[k].events.length-1)valid();
         }
       }
       width();
     }
   });
   for(let i=0;i<studies.length;i++){
     change("example",i);controls++;
     check($("exampleInfo").textContent.includes(studies[i].answer.reason),"Answer "+i);
   }
   check(fits===totals.review && controls===scores.methods.initial.right+scores.methods.initial.abstain+scores.methods.initial.wrong,"Panel");
   document.querySelectorAll("details").forEach(el=>el.open=true);width();
   result=JSON.stringify({ok:true,width:innerWidth,systems:keys.length,fits,pairs,schedules,controls});
 }catch(e){
   result=JSON.stringify({ok:false,error:e.message,stack:String(e.stack).slice(0,660)});
 }
 const node=document.createElement("pre");node.id="smokeResult";node.textContent=result;
 document.body.replaceChildren(node);
})();
