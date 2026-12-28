(function(){
 const check=(ok,where)=>{if(!ok)throw Error(where)};
 let seen=0,sensors=0;
 for(const [method] of methods) {
   by('filters').querySelector('button[value='+method+']').click();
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
 by('laserNote').dataset.verified=seen+'-rollouts-'+sensors+'-sensors';
 document.documentElement.dataset.smoke=by('laserNote').dataset.verified;
 by('filters').querySelector('button[value=hybrid]').click();
 by('tabs').querySelector('button[value=A4]').click();
 const section=location.hash.slice(1);
 if(section==="laser")go("A6");
 if(section==="oxygen"){by("bound").querySelector('details').open=true;by("sensorVisual").scrollIntoView();}
 // Put the requested panel in the first viewport for headless screenshots.
 if(['laser','oxygen','oxygenFit'].includes(section)){
   while(by('top').firstElementChild!==by('inspect'))by('top').firstElementChild.remove();
   if(section==='oxygen'){
     const card=by('sensorVisual').parentElement;
     while(card.firstElementChild!==by('sensorVisual'))card.firstElementChild.remove();
   }
 }
 window.scrollTo(0,0);
})()
