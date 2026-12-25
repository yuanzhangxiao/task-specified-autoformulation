// Offline smoke check of a generated exhibit. Requires Node, Playwright and Chrome.
const {chromium} = require("playwright-core");
const {pathToFileURL} = require("url");
const path = require("path");
const assert = require("node:assert/strict");
const fs = require("fs");
(async()=>{
  const file=pathToFileURL(path.resolve(process.argv[2],"REPORT.html")).href;
  const shots=process.argv[3];
  if(shots)fs.mkdirSync(shots,{recursive:true});
  const screenshot=async (name)=>{if(shots)await page.screenshot({path:path.join(shots,name+".png")});};
  const browser=await chromium.launch({executablePath:process.env.AF_CHROME||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",headless:true,
     args:["--disable-background-networking","--disable-component-update","--disable-sync","--no-first-run"]});
  const page=await browser.newPage({viewport:{width:1270,height:966},offline:true});
  try{
    const errors=[];
    page.on("pageerror", e=>{errors.push(e.message);if(errors.length<4)console.error(e.message);});
    page.on("request", r=>{if(r.url()!==file)errors.push("external request");});
    await page.goto(file,{waitUntil:"load"});
    assert.deepStrictEqual(errors,[]);
    await screenshot("intro");
    const audit=await page.evaluate(()=>{
      const $=id=>document.getElementById(id);
      const sel=(id,value)=>{const target=$(id);target.value=value;target.onchange();};
      const vals=id=>Array.from($(id).options,x=>x.value);
      const check=no=>{if(!no)throw Error("Failed to render selected system");};
      let systems=0,traces=0,outputs=0;
      const groups=vals("population");
      for(const g of groups){
        sel("population",g);
        sel("budget","equal_trials");
        check($("comparison").tBodies[0].rows.length===8);
        const depth=$("depth").tBodies[0].rows;
        check(depth.length>=4 && !/NaN|undefined/.test($("depth").textContent));
        check([2,3].every(i=>Number(depth[i].cells[2].textContent)===6));
        check(depth[3].cells[4].textContent.split(" / ").every(
          (value,_,both)=>Number(value)>0&&value===both[0]));
        const available=$("kept").tBodies[0].rows;
        check(available.length===5 && available[4].cells[1].textContent===available[4].cells[2].textContent);
        check($("recovery").hidden===!["simulated","included","outside"].includes(g));
        if(!$("recovery").hidden){
          check(!/undefined|NaN/.test($("recovery").textContent));
          for(const r of $("roleTable").tBodies[0].rows){
            const counts=Array.from(r.cells).slice(1).map(cell=>Number(cell.textContent));
            check(counts[0]>=counts[1] && counts[1]>=counts[2] && counts[0]>=counts[3]);
          }
        }
        sel("budget","primary");
        if(g==="simulated")continue;
        for(const system of vals("system")){
          systems++;
          sel("system",system);
          for(const output of vals("channel")){
            outputs++;
            sel("channel",output);
            for(const seed of vals("seed")){
              sel("seed",seed);
              check($("equations").children.length===3);
              check($("tapes").querySelectorAll("button").length===72);
              check(!$("hypotheses").textContent.includes("undefined"));
              traces++;
            }
          }
        }
      }
      for(const arm of vals("arm")){
        sel("arm",arm);
        for(const method of vals("versus")){
          sel("versus",method);
          for(const evt of vals("event")){
            sel("event",evt);
            check($("curves").firstElementChild.tagName.toLowerCase()==="svg");
          }
        }
      }
      for(const col of vals("splitAxis"))sel("splitAxis",col);
      check(!document.body.innerText.includes("undefined"));
      return {groups,systems,traces,outputs};
    });
    console.log(JSON.stringify(audit));
    assert.deepStrictEqual(errors,[]);
    await page.selectOption("#population","simulated");
    await page.selectOption("#arm","LF");
    await page.selectOption("#versus","s18");
    await page.selectOption("#splitAxis","error");
    await page.selectOption("#sort","better");
    const scroll=async selector=>page.locator(selector).evaluate(e=>e.scrollIntoView({block:"start"}));
    await scroll("#search");await screenshot("search");
    await scroll("#singleSwitch");await screenshot("depth");
    await scroll("#caseName");await screenshot("case");
    await scroll("#recovery");await screenshot("recovery");
    await page.locator("#tapes button").nth(8).click();
    assert.match(await page.locator("#paid").innerText(),/after 9 fits/);
    await scroll("#tapes");await screenshot("equations");
    await page.locator("#zoom").check();
    const heading=await page.locator("#caseName").textContent();
    const query=await page.locator("#permalink").getAttribute("href");
    await page.selectOption("#versus","race");
    await page.evaluate(q=>{location.hash=q;},query);
    await page.waitForFunction(name=>document.getElementById("caseName").textContent===name && document.getElementById("versus").value==="s18",heading);
    assert.equal(await page.locator("#reason tbody tr").count(),4);
    await page.locator("#legend input").first().uncheck();
    await page.setViewportSize({width:390,height:844});
    await page.waitForTimeout(270);
    await scroll("header");await screenshot("mobile");
    await scroll("#caseName");await screenshot("phone-case");
    const overflow=await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
    assert.equal(overflow,0);
    assert.deepStrictEqual(errors,[]);
  }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
