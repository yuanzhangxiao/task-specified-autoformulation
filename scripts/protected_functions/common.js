'use strict';
const $=id=>document.getElementById(id), D=JSON.parse($("data").textContent);
const keys=o=>Object.keys(o), labels=D.labels, label=k=>labels[k]||k;
const fmt=(x,n=6)=>x==null?'—':(x!==0&&Math.abs(x)<Math.pow(10,-n+1)?x.toExponential(2):x.toFixed(n));
const signed=(x,n=6)=>x==null?'—':(x>0?'+':'')+fmt(x,n);
const pct=x=>x==null?'—':signed(100*x,2)+'%';
const range=(x,f)=>x?'['+x.map(w=>f(w)).join(', ')+']':'—';
function node(tag,text,cls){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e}
function select(id,pairs,which){
 const w=$(id);w.replaceChildren();
 for(const [value,title] of pairs){const el=node('option',title);el.value=value;w.append(el)}
 if(pairs.some(a=>a[0]===which))w.value=which
}
function table(id,header,rows,highlight=()=>false){
 const t=node('table'), h=t.createTHead().insertRow(), body=t.createTBody();
 for(const a of header){const m=node('th',a);m.scope='col';h.append(m)}
 rows.forEach((values,i)=>{
 const row=body.insertRow(); if(highlight(i))row.className='mark';
 for (const value of values){const cell=row.insertCell();if(value instanceof Node)cell.append(value);else cell.textContent=value??'—'}
 });
 $(id).replaceChildren(t)
}
const impact=(x,text)=>node('span',text,x==null||Math.abs(x)<1e-10?'':x>0?'bad':'good');
const count=(x,fields=['win','tie','loss'])=>fields.map(k=>x[k]||0).join(' / ');
$("title").textContent=D.retrospective?'Earlier systems · retrospective':'Fresh systems · prospective';
$("seal").textContent='Scored comparison · '+D.score;
