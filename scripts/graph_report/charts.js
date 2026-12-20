"use strict";
const S=JSON.parse(document.getElementById("study").textContent);
const $=id=>document.getElementById(id);
const element=(tag,text,cls)=>{
  const node=document.createElement(tag);
  if(text!=null) node.textContent=text;
  if(cls)node.className=cls;
  return node;
};
const title=name=>S.titles[name]||name.replace(/^phase_c_/,"").replace(/_v1$/,"").replaceAll("_"," ");
const avg=arr=>arr.reduce((a,b)=>a+b,0)/arr.length;
const counts=arr=>arr.filter(Boolean).length;
const fmt=(v,d=4)=>v==null?"–":Math.abs(v)<Math.pow(10,-d) && v!==0?Number(v.toPrecision(3)).toString():v.toFixed(d);
const cut=n=>Number(n.toPrecision(5)).toString();
const tint=(n,p)=>n<p-1e-10?"good":n>p+1e-10?"bad":"";
const color={observed:"#152e3a",previous:"#b85729",revised:"#008375",extra:"#73589a",forcing:"#436f96"};
const dash={previous:"7 4",extra:"2 4"};
const pathLabels={
 "original":"Original graph","additional_fit":"Additional fit","refined_checkpoint":"Refined fit","saved_fit":"Recovered fit",
 "response_reference":"Linear reference","balance":"Balance","oscillator":"Self-excited loop","cycle":"Lagged inhibitor","compact":"Compact loop",
 "protected_response":"Protected response","persistence":"Initial value"
};
const display=m=>pathLabels[m]||String(m).replaceAll("_"," ");
const values=(obj,fn)=>Object.values(obj).map(fn);
function text(id,copy){$(id).textContent=copy;}
function legend(id,names){
  const box=$(id);box.replaceChildren();
  for(const [s,label] of Object.entries(names)){
    box.append(element("i",null,s),document.createTextNode(label));
  }
}
function table(id,columns,rows){
  const out=$(id);
  out.replaceChildren();
  const head=out.createTHead().insertRow();
  for(const col of columns)head.append(element("th",col));
  const body=out.createTBody();
  for(const line of rows){
    const tr=body.insertRow();
    for(const content of line){
      const cell=tr.insertCell();
      if(content instanceof Node)cell.append(content);
      else cell.textContent=content;
    }
  }
}
function selectList(id,items){
  const node=$(id);node.replaceChildren();
  for(const [key,name] of items)node.add(new Option(name,key));
}
function plot(container,{label,time,series,caption="",height=239,peaks=[],dots=false,limit=null,unit="Time"}){
  const parent=typeof container==="string"?$(container):container;
  const wrap=element("div",null,"plot");
  const top=element("div",label,"plot-title");top.append(element("span",caption));
  parent.append(wrap);wrap.append(top);
  const NS="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(NS,"svg");wrap.append(svg);
  const W=Math.max(310,Math.round(wrap.getBoundingClientRect().width-26)||498);
  const left=49,right=W-15,high=18,bottom=height-35;
  const start=time[0],stop=limit||time.at(-1);
  const shown=time.map((t,i)=>i).filter(i=>time[i]<=stop);
  let lo=Infinity, hi=-Infinity;
  for(const line of series)for(const i of shown){lo=Math.min(lo,line.y[i]);hi=Math.max(hi,line.y[i]);}
  const span=hi-lo || Math.max(1,Math.abs(hi))*.15;
  lo-=span*.065;hi+=span*.065;
  function sx(t){return left+(right-left)*(t-start)/(stop-start);}
  function sy(v){return bottom-(bottom-high)*(v-lo)/(hi-lo);}
  function mark(type,attrs,copy){
    const item=document.createElementNS(NS,type);
    for(const [k,v] of Object.entries(attrs))item.setAttribute(k,v);
    if(copy!=null)item.textContent=copy;
    svg.append(item);return item;
  }
  svg.setAttribute("viewBox","0 0 "+W+" "+height);
  svg.setAttribute("role","img");svg.setAttribute("aria-label",label+" · "+caption);
  for(let j=0;j<=4;j++){
    const y=lo+(hi-lo)*j/4;
    mark("line",{x1:left,x2:right,y1:sy(y),y2:sy(y),stroke:"#e3eae8"});
    mark("text",{x:left-7,y:sy(y)+4,"text-anchor":"end","font-size":11,fill:"#536a73"},Number(y.toPrecision(3)));
    const t=start+(stop-start)*j/4;
    mark("text",{x:sx(t),y:bottom+15,"text-anchor":"middle","font-size":11,fill:"#536a73"},Number(t.toPrecision(4)));
  }
  mark("text",{x:(left+right)/2,y:height-3,"text-anchor":"middle","font-size":11,fill:"#536a73"},unit);
  for(const line of series){
    const d=shown.map((i,j)=>(j?"L":"M")+sx(time[i]).toFixed(2)+" "+sy(line.y[i]).toFixed(2)).join(" ");
    mark("path",{d,stroke:color[line.s],fill:"none","stroke-width":line.s==="observed"?1.85:2.25,"stroke-dasharray":dash[line.s]||"none","stroke-linecap":"round","stroke-linejoin":"round"});
    if(dots&&line.s==="observed"){
      const stride=Math.ceil(shown.length/42);
      for(let j=0;j<shown.length;j+=stride){
        const i=shown[j];
        mark("circle",{cx:sx(time[i]),cy:sy(line.y[i]),r:1.9,fill:color.observed});
      }
    }
  }
  for(const [s,points] of peaks){
    for(const p of points){
      if(p.time<start||p.time>stop) continue;
      mark("circle",{cx:sx(p.time),cy:sy(p.value),r:3.8,fill:"white",stroke:color[s],"stroke-width":2});
    }
  }
  const marker=mark("line",{x1:0,x2:0,y1:high,y2:bottom,stroke:"#5e7b82",visibility:"hidden"});
  const tip=element("div","","hover");tip.hidden=true;wrap.append(tip);
  svg.addEventListener("pointermove",event=>{
    const box=svg.getBoundingClientRect();
    const pos=(event.clientX-box.left)/box.width*W;
    const t=start+(pos-left)/(right-left)*(stop-start);
    let l=0,r=shown.length-1;
    while(l<r){const i=(l+r)>>1;if(time[i]<t)l=i+1;else r=i;}
    const idx=l && (t-time[l-1]<time[l]-t)?l-1:l;
    marker.setAttribute("x1",sx(time[idx]));marker.setAttribute("x2",sx(time[idx]));marker.setAttribute("visibility","visible");
    tip.textContent=unit+" "+cut(time[idx])+"\n"+series.map(q=>q.name+"  "+cut(q.y[idx])).join("\n");
    tip.hidden=false;
    tip.style.left=(pos>W*.53?18:Math.max(8,wrap.clientWidth-tip.offsetWidth-16))+"px";
    tip.style.top="39px";
  });
  svg.addEventListener("pointerleave",()=>{marker.setAttribute("visibility","hidden");tip.hidden=true;});
  return wrap;
}
function curve(row,mode,arm,target){
  return row[mode].curves[row[mode].methods[arm]][target];
}
function traces(row,target,mode="events",extra="",residual=false,prior=true){
  let seq=[];
  const obs=row.out[target];
  if(!residual)seq.push({s:"observed",name:"Observed",y:obs});
  for(const [arm,s,name] of [["prior","previous","Previous"],[extra,"extra","Comparison"],["selected","revised","Chosen"]]){
    if(!arm||(!prior&&arm==="prior"))continue;
    const v=curve(row,mode,arm,target);
    seq.push({s,name,y:residual?v.map((x,i)=>x-obs[i]):v});
  }
  return seq;
}
function linked(name,label=title(name),key=null){
  const node=element("button",label);
  node.addEventListener("click",()=>{
    $("task").value=name;loadEvents(key);$("role").value="events";inspect();
    $("inspect").scrollIntoView();
  });return node;
}
function num(a,b,tag="span"){return element(tag,fmt(a),tint(a,b));}
