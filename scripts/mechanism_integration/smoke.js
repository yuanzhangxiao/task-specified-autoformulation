(function(){
 const check=(ok,where)=>{if(!ok)throw Error(where)};
 let seen=0,sensors=0;
 if(study.units){
   const q={attained:false,error:{exact:'1/10'}};
   check(!withinBudget(errorBudget('.1'),q),'open floor');
   check(withinBudget(errorBudget('0.1000000000000000000001'),q),'high precision');
   q.attained=true;
   check(withinBudget(errorBudget('1e-1'),q),'closed floor');
   check(!withinBudget(errorBudget('0.0999999999999999999999'),q),'low precision');
 }
 for(const [method] of methods) {
   by('filters').querySelector('button[value='+method+']').click();
   if(study.allocation)check(by('allocation').querySelectorAll('tbody tr').length===6,'allocation roster');
   if(study.specificity){
     check(by('specificity').querySelectorAll('tbody tr').length===2+study.specificity.summary[method].triggered,'matched edit comparison');
     check(!/undefined|NaN|Infinity/.test(by('specificity').textContent),'edit comparison values');
   }
   for(const s of names) {
      by('tabs').querySelector('button[value='+s+']').click();
      by('mode').querySelector('button[value='+method+']').click();
      check(view.system===s && view.mode===method,'unresponsive selector');
      check(by('equations').querySelectorAll('pre').length===2,'model count');
      for(const event of Array.from(by('event').options)){
        by('event').value=event.value;
        by('event').dispatchEvent(new Event('change'));
        check(by('trajectory').querySelectorAll('svg').length>=2,'forecast plots');seen++;
      }
      for(const v of Array.from(by('sensor').options)){
        by('sensor').value=v.value;by('sensor').dispatchEvent(new Event('change'));
        by('trainEvent').value="0";by('trainEvent').dispatchEvent(new Event('change'));
        if(study.units){
          const field=by('unitBudget');
          check(Boolean(field)===cases[s].sensors[v.value].methods[method].linked,'unit link');
          if(field){
            check(by('unitResult').dataset.verdict==='open','no default tolerance');
            check(by('units').querySelectorAll('tbody tr').length>0,'witness');
          }
          if(s==='A4'&&method==='hybrid'){
            for(const [value,result] of [['20','incompatible'],['2.5e1','compatible'],['-1','invalid'],['24.87144996','sensitive'],['n/a','invalid'],['','open']]){
              field.value=value;field.dispatchEvent(new Event('input'));
              check(by('unitResult').dataset.verdict===result,'oxygen tolerance '+value);
            }
          }
        }
        check(by('sensorVisual').querySelectorAll('svg').length===2,'sensor plots');sensors++;
      }
      check(!/undefined|NaN|Infinity/.test(by("inspect").textContent),'nonfinite '+s);
      const width=document.documentElement.clientWidth;
      if(document.documentElement.scrollWidth>width+2) {
        const bad=Array.from(document.querySelectorAll("body *"))
          .filter(el=>el.getBoundingClientRect().right>width+2&&!el.closest('.tablebox,#bound,details'))
          .slice(0,12).map(el=>el.tagName+"."+el.id+"."+el.className);
        throw Error("overflow "+s+" "+width+" "+innerWidth+" "+document.documentElement.scrollWidth+" "+bad.join(','));
      }
   }
 }
 check(by('tests').querySelectorAll('article').length===3,'planned comparisons');
 check(by('roleScores').querySelectorAll('tbody tr').length===6,'roles');
 check(by('otherScores').querySelectorAll('tbody tr').length===4,'unlinked');
 for(const b of document.querySelectorAll('#roleScores [data-sensor], #otherScores [data-sensor]')){
   b.click();
   check(view.system===b.dataset.go && by('sensor').value===b.dataset.sensor,'incorrect sensor link');
 }
 check(by('twinGraphics').querySelectorAll('svg').length===2,'control');
 const original=by('twinGraphics').innerHTML;
 for(const [start,expected] of [['1','above'],['-1','below'],['0','coincide']]){
   by('relayStart').value=start;by('relayStart').dispatchEvent(new Event('change'));
   check(by('resetResult').textContent.includes(expected),'control sign');
   check((by('twinGraphics').innerHTML===original)===(start==='0'),'control reset');
 }
 by('laserNote').dataset.verified=seen+'-rollouts-'+sensors+'-sensors';
 document.documentElement.dataset.smoke=by('laserNote').dataset.verified;
 by('filters').querySelector('button[value=hybrid]').click();
 by('tabs').querySelector('button[value=A4]').click();
 const section=location.hash.slice(1);
 if(section==='relay'){
   while(by('top').firstElementChild!==by('design'))by('top').firstElementChild.remove();
   while(by('design').firstElementChild!==by('twins'))by('design').firstElementChild.remove();
   by('relayStart').value='1';by('relayStart').dispatchEvent(new Event('change'));
 }
 if(section==="laser")go("A6");
 if(section==="oxygen"){by("bound").querySelector('details').open=true;by("sensorVisual").scrollIntoView();}
 // Put the requested panel in the first viewport for headless screenshots.
 if(section==='allocation'||section==='specificity'){
   while(by('top').firstElementChild!==by('results'))by('top').firstElementChild.remove();
   while(by('results').firstElementChild!==by(section))by('results').firstElementChild.remove();
 }
 if(['laser','oxygen','oxygenFit','units'].includes(section)){
   while(by('top').firstElementChild!==by('inspect'))by('top').firstElementChild.remove();
   if(section==='units'){
     const card=by('units').parentElement;
     while(card.firstElementChild!==by('units'))card.firstElementChild.remove();
     by('unitBudget').value='20';by('unitBudget').dispatchEvent(new Event('input'));
   }
   if(section==='oxygen'){
     const card=by('sensorVisual').parentElement;
     while(card.firstElementChild!==by('sensorVisual'))card.firstElementChild.remove();
   }
 }
 window.scrollTo(0,0);
})()
