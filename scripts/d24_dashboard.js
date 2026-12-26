"use strict";
const $=id=>document.getElementById(id);
const esc=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const finite=Number.isFinite, abs=Math.abs;
const nf=[0,1,2,3,4,5,6].map(k=>new Intl.NumberFormat("pl-PL",{minimumFractionDigits:k,maximumFractionDigits:k,useGrouping:true}));
const num=(v,k=2)=>finite(v)?nf[k].format(v):"N/A";
const pct=(v,k=2)=>finite(v)?num(v,k)+"%":"N/A";
const pp=v=>finite(v)?(v>0?"+":"")+num(v)+" pp":"N/A";
const frac=(a,b)=>b?100*a/b:NaN;
const arr=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
const last=a=>a[a.length-1];
const dt=x=>x.slice(8,10)+"."+x.slice(5,7)+"."+x.slice(0,4);
const months=["Sty","Lut","Mar","Kwi","Maj","Cze","Lip","Sie","Wrz","Paź","Lis","Gru"];
const names={daily:"Codziennie do chwili prognozy",fixed25:"Stały trening 2020–2025",fixed24:"Stały trening 2020–2024",monthly:"Okresowo w 2026 r.",fit26:"Na całym zbiorze 2020–2026"};
const abbrev={fixed24:"Do 2024",fixed25:"Do 2025",monthly:"Okresowo",daily:"Codziennie",fit26:"Z odpowiedziami 2026"};
const clockLabels={close:"Oba poziomy 24 h przed Close",dual:"Pełne 24 h osobno do Open i Close",open:"Oba poziomy 24 h przed Open",pre:"Poprzedni test przed Open"};
const stages=["fixed24","fixed25","monthly","daily","fit26"];
const marketLabels={cfd:"US500 CFD",joint:"CFD na dniach SPX",spx:"SPX z M1",clean:"SPX po kontroli jakości",jointClean:"CFD na dniach po kontroli SPX"};
const criteria={"5":"Oba poziomy ±5%","2":"Oba poziomy ±2%","1":"Oba poziomy ±1%","0.5":"Oba poziomy ±0,5%","0.25":"Oba poziomy ±0,25%","0.1":"Oba poziomy ±0,1%",c:"Tylko Close ±5%",m:"Ruch Open → Close ±5%",r:"Stopa sesji ±5%",p:"Oba poziomy ±5 pkt",d:"Sam kierunek"};
const clocks={close:"Wspólna decyzja 24 h przed końcem sesji. Do Open pozostaje 17,5 h lub 20,5 h w krótkiej sesji.",dual:"Każda cena powstaje dokładnie dobę przed swoim terminem. Kierunek wynika z porównania dwóch prognoz wydanych o różnych godzinach.",open:"Wspólna decyzja dobę przed otwarciem. Do Close pozostaje 30,5 h lub 27,5 h w krótkiej sesji.",pre:"Kontrola poprzedniego badania. Decyzja tuż przed 09:30 w Nowym Jorku, parametry zamrożone po 2024 r."};
const refs=["M09","GPX_3_0955","A5","UP","HIST","A1","A2","A3","A4","A6","A7","F501","F502"];
const rvLabels={I60:"Druga godzina sesji",D1:"Jedna sesja",D5:"Pięć sesji",D20:"Dwadzieścia sesji"};
const ui={tab:"price",stage:"fit26",clock:"dual",market:"cfd",model:"",tol:"m",fresh:"all",plot:"calendar",day:-1,rankPage:0,logPage:0,sort:2,reverse:true,signed:false,rvStage:"fit26",rvKey:"I60",rvModel:"XGB",rvSort:3,rvRev:true,rvPage:0,rvDay:-1,sigStage:"fit26",sigMask:"observed",sigModel:"XGB",sigPage:0,sigRev:true,sigSort:1,sigDay:-1};
let P,N,K,view,ranked,current,logs,active,ordered,rvRanking,byDay;
const cache=new Map(),verified=new Set();
function list(id,rows,sel){
 const e=$(id);e.replaceChildren();
 const frag=document.createDocumentFragment();
 for(const [v,t] of rows){let x=document.createElement("option");x.value=v;x.textContent=t;frag.appendChild(x)}
 e.appendChild(frag);if(sel!=null)e.value=sel;
}
function raw(s){let x=atob(s),a=new Uint8Array(x.length);for(let i=0;i<x.length;i++)a[i]=x.charCodeAt(i);return a}
function floats(s){return new Float64Array(raw(s).buffer)}
function ensure(value,message){if(!value)throw Error(message)}
function machine(src){
 const t=P.tables[src],m=K,n=N;
 const marks=raw(t.raw),z=floats(t.seed),anchor=floats(t.anchor),g=floats(t.offset),mag=floats(t.mag);
 const correct=raw(t.previous),err=floats(t.adjust);
 const a=new Float64Array(n*m),b=new Float64Array(n*m);
 let h=0;
 for(let i=0;i<n;i++){
  while(h<t.changes[i]){
   for(let j=0;j<m;j++){
    const cat=correct[h*m+j];if(!cat)continue;
    let u=(cat-1)*3*m+j;z[u]++;z[u+m]+=err[2*h];z[u+2*m]+=err[2*h+1];
   }h++;
  }
  for(let j=0;j<m;j++){
   const ix=i*m+j,cat=marks[ix];
   if(!cat){a[ix]=b[ix]=NaN;continue}
   const total=Math.max(1,z[j]+z[j+3*m]),u=(cat-1)*3*m+j,c=z[u];
   const offset=(z[u+m]-c*((z[j+m]+z[j+4*m])/total))/(c+128);
   const shift=(z[u+2*m]-c*((z[j+2*m]+z[j+5*m])/total))/(c+128);
   const r=Math.max(.01,Math.expm1(Math.log1p(mag[i])+shift));
   a[ix]=anchor[i]*Math.exp((g[i]+offset)/1e4);
   b[ix]=a[ix]*Math.exp((cat===2?r:-r)/1e4);
  }
 }
 ensure(h*2===err.length,"Niepełna sekwencja aktualizacji");
 return {a,b,m,meta:t,meta2:t};
}
const crcTable=arr(256,n=>{let v=n;for(let i=0;i<8;i++)v=(v&1)?((v>>>1)^0xedb88320):v>>>1;return v>>>0});
function inside(real,p,t=.05){const w=t*abs(p);return real>=p-w&&real<=p+w}
function checksum(v){
 let k=-1;
 for(let i=0;i<N;i++){
  const o=P.dates[i][3],c=P.dates[i][4],d=c-o;
  for(let j=0;j<v.m;j++){
   const ix=i*v.m+j,a=v.a[ix],b=v.b[ix],delta=b-a;
   const good=finite(a)&&finite(b),dir=good&&Math.sign(delta)===Math.sign(d),op=inside(o,a),cl=inside(c,b);
   const word=(good?1:0)|(dir?2:0)|(op?4:0)|(cl?8:0)|(dir&&op&&cl?16:0)|(dir&&cl?32:0)|
        (dir&&inside(d,delta)?64:0)|(dir&&inside(100*d/o,100*delta/a)?128:0);
   k=(k>>>8)^crcTable[(k^word)&255];
  }
 }
 return (k^-1)>>>0;
}
function panel(mode,stage){
 const key=mode+"_"+stage;
 if(cache.has(key))return cache.get(key);
 let v;
 if(mode==="dual"){
  const l=panel("open",stage),r=panel("close",stage);
  v={a:l.a,b:r.b,m:l.m,meta:l.meta,meta2:r.meta};
 }else if(mode==="bridge"){
  const z=P.bridge[key];v={a:floats(z.opening),b:floats(z.closing),m:z.ids.length,meta:z,meta2:z.lastClose?{last:z.lastClose}:z};
 }else v=machine(key);
 v.mode=mode;v.stage=stage;v.key=key;
 if(!verified.has(key)){
  ensure(checksum(v)===(mode==="bridge"?v.meta.crc:P.hashes[key]),"Nie udało się potwierdzić statusów "+key);
  verified.add(key);$("integrity").textContent="Zgodność z zapisem badania potwierdzona";
 }
 cache.set(key,v);return v;
}
function market(){
 return ui.market==="spx"||ui.market==="clean";
}
function timing(i,side){
 const v=ui.tab==="bridge"&&!P.sigma?"close":ui.clock==="dual"?(side==="o"?"open":"close"):ui.clock;
 return P.clocks[v][i];
}
function sample(){
 const cash=market(),both=ui.market!=="cfd",strict=ui.market==="clean"||ui.market==="jointClean";
 const a=[];
 for(let i=0;i<N;i++){
  const [stamp,,,o,c,s,t,clean]=P.dates[i];
  if(both&&(!finite(s)||!finite(t)))continue;
  if(strict&&!clean)continue;
  if(ui.fresh==="paired"&&!sigAvailable(i,false)||ui.fresh==="complete"&&!sigAvailable(i,true))continue;
  const fresh=timing(i,"o")[2]===0&&timing(i,"c")[2]===0;
  if((ui.fresh==="fresh"&&!fresh)||(ui.fresh==="old"&&fresh))continue;
  a.push({i,stamp,o:cash?s:o,c:cash?t:c,fresh});
 }
 return a;
}
function testSize(o,c,a,b,rule){
 if(rule==="d")return true;
 if(rule==="c")return inside(c,b);
 if(rule==="m")return inside(c-o,b-a);
 if(rule==="r")return inside(100*(c-o)/o,100*(b-a)/a);
 if(rule==="p")return abs(o-a)<=5&&abs(c-b)<=5;
 return inside(o,a,Number(rule)*.01)&&inside(c,b,Number(rule)*.01);
}
function row(v,j,d){
 const {o,c,i}=d,l=i*v.m+j,a=v.a[l],b=v.b[l],valid=finite(a)&&finite(b);
 const direction=valid&&Math.sign(b-a)===Math.sign(c-o);
 const band=valid&&testSize(o,c,a,b,ui.tol),ok=direction&&band;
 return {...d,a,b,valid,direction,band,ok,op:100*abs(a-o)/a,cl:100*abs(b-c)/b,
   e1:a-o,e2:b-c,delta:b-a,move:c-o,mae:abs((b-a)-(c-o)),rel:b!==a?100*abs((b-a)-(c-o))/abs(b-a):NaN,ret:100*(b-a)/a,actual:100*(c-o)/o,
   status:!valid?"Brak":ok?"OK":direction?"Tylko kierunek":ui.tol==="d"?"Zły kierunek":band?"Zły kierunek":"Oba błędne"};
}
function total(v,j,days,rule=ui.tol){
 let n=days.length,issued=0,hit=0,ok=0,band=0,move=0,ups=0,upHit=0,dnHit=0,oa=0,ca=0,no=0,nc=0,firstErr=0,allErr=0,ae=0,amp=0;
 for(const d of days){
  const k=d.i*v.m+j,a=v.a[k],b=v.b[k],o=d.o,c=d.c;
  if(c>o)ups++;
  if(finite(a)){oa+=abs(a-o);no++}
  if(finite(b)){ca+=abs(b-c);nc++}
  if(!finite(a)||!finite(b))continue;
  issued++;
  const right=Math.sign(b-a)===Math.sign(c-o),fits=testSize(o,c,a,b,rule);
  if(right){hit++;if(c>o)upHit++;if(c<o)dnHit++;if(inside(c-o,b-a))move++;if(fits)ok++}
  if(fits)band++;
  ae+=abs((b-a)-(c-o));if(inside(abs(c-o),abs(b-a)))amp++;
  firstErr+=100*abs(b-c)/b;allErr+=Math.max(100*abs(a-o)/a,100*abs(b-c)/b);
 }
 return {j,n,issued,ok,hit,band,upHit,dnHit,ups,move,pct:frac(ok,n),dir:frac(hit,n),cov:frac(issued,n),
         mae:issued?ae/issued:NaN,amp,no,nc,op:no?oa/no:NaN,cl:nc?ca/nc:NaN,closePct:issued?firstErr/issued:NaN,
         mean:issued?allErr/issued:NaN,balanced:ups&&ups<n?50*(upHit/ups+dnHit/(n-ups)):NaN};
}
function stats(v){
 let x=v.filter(finite).sort((a,b)=>a-b),n=x.length;
 if(!n)return [NaN,NaN,NaN,NaN,NaN];
 let mean=x.reduce((s,z)=>s+z,0)/n;
 return [x[0],x[n-1],mean,(x[n>>1]+x[(n-1)>>1])/2,Math.sqrt(x.reduce((s,z)=>s+(z-mean)**2,0)/n)];
}
function download(name,rows){
 const cell=x=>{
  if(x==null||typeof x==="number"&&!finite(x))return "";
  if(typeof x==="number")return String(x).replace(".",",");
  let s=String(x);if(/^[=+@-]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"';
 };
 const content=rows.map(r=>r.map(cell).join(";")).join("\r\n");
 const link=document.createElement("a");
 link.href=URL.createObjectURL(new Blob(["\ufeff",content],{type:"text/csv;charset=utf-8"}));
 link.download=name.replace(/[^a-zA-Z0-9._-]/g,"_")+".csv";
 document.body.appendChild(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(link.href),3000);
}
function table(headers,body,cls="",foot=""){return `<table class="${cls}"><thead><tr>${headers.map(x=>`<th>${x}</th>`).join("")}</tr></thead><tbody>${body}</tbody>${foot}</table>`}
function tr(cells,hi=false){return `<tr class="${hi?"selected":""}">${cells.map(c=>`<td>${c}</td>`).join("")}</tr>`}
function card(label,value,context,main=false,progress=null){
 return `<div class="card ${main?"primary":""}"><div class="cap">${label}</div><div class="num">${value}</div><div class="sm">${context}</div>${finite(progress)?`<div class="meter" aria-label="Cel 75%"><span style="width:${progress}%"></span></div>`:""}</div>`;
}
function badge(r){
 return `<span class="${r.ok?"good":!r.valid?"dim":r.direction?"warnstate":"bad"}">${esc(r.status)}</span>`;
}
function button(j,name){return `<button data-index="${j}" title="${esc(name)}">${esc(name)}</button>`}
function getModel(j){return active[j][0]}
function sortFn(field,reverse){
 return (a,b)=>{
  const l=a[field],r=b[field];if(l==null||typeof l==="number"&&!finite(l))return r==null?0:1;
  if(r==null||typeof r==="number"&&!finite(r))return -1;
  const c=typeof l==="string"?l.localeCompare(r,"pl"):l-r;
  return (reverse?-1:1)*c||String(a[0]).localeCompare(String(b[0]),"pl");
 };
}
function paginate(id,rows,key,size=12){
 const pages=Math.max(1,Math.ceil(rows.length/size));
 ui[key]=Math.max(0,Math.min(pages-1,ui[key]));
 const p=ui[key],start=p*size;
 $(id).innerHTML=`<span>${rows.length?`Pozycje ${start+1}–${Math.min(start+size,rows.length)} z ${num(rows.length,0)}`:"Brak pozycji dla tego filtra"}</span>`+
    [[0,"Pierwsza"],[p-1,"Wstecz"],[p+1,"Dalej"],[pages-1,"Ostatnia"]].map(([z,s])=>`<button data-page="${z}" data-list="${key}" ${z===p||z<0||z>=pages?"disabled":""}>${s}</button>`).join("");
 return rows.slice(start,start+size);
}
function headers(labels,sort,reverse,owner){
 return labels.map((x,j)=>`<button data-order="${j}" data-owner="${owner}">${x}${sort===j?reverse?" ↓":" ↑":""}</button>`);
}
function selectedMode(){return ui.tab==="bridge"?"bridge":ui.clock}
function options(){
 const bridge=ui.tab==="bridge";
 const available=bridge?[P.sigma?"dual":"close"]:Object.keys(clockLabels).filter(k=>k==="dual"?Object.keys(P.hashes).some(t=>t.startsWith("dual_")):Object.keys(P.tables).some(t=>t.startsWith(k+"_")));
 if(!available.includes(ui.clock))ui.clock=available[0];
 list("clock",available.map(k=>[k,clockLabels[k]]),ui.clock);
 $("clock").disabled=bridge;
 const mode=selectedMode();
 const settings=Object.keys(names).filter(k=>bridge?P.bridge["bridge_"+k]:P.hashes[mode+"_"+k]!=null);
 if(!settings.includes(ui.stage))ui.stage=settings[0];
 list("stage",settings.map(k=>[k,names[k]]),ui.stage);
 $("stage").disabled=settings.length===1;
 $("fresh").disabled=ui.clock==="pre";
 if(ui.clock==="pre")ui.fresh="all";
 $("fresh").value=ui.fresh;
 if(bridge){
  active=P.bridge["bridge_"+ui.stage].ids.map(id=>[id,"Model kierunku ceny na podstawie dwóch wcześniejszych prognoz zmienności","Ceny z RV","Logit"]);
 }else active=P.models;
 if(!active.some(r=>r[0]===ui.model))ui.model=bridge?"RV→XGB":(P.analysis?.price_fit26?.ties?.[0]||"M09");
 const order=bridge?active:active.slice().sort((a,b)=>a[0].localeCompare(b[0],"pl",{numeric:true}));
 if($("model").options.length!==active.length){
  list("model",order.map(r=>[r[0],r[0]+"  /  "+r[1]]),ui.model);
  const family=[...new Set(active.map(r=>r[2]))].sort((a,b)=>a.localeCompare(b,"pl"));
  list("family",[["","Wszystkie rodziny"],...family.map(k=>[k,k])],"");
 }
 $("model").value=ui.model;
 $("filter").querySelector('[value="refs"]').disabled=bridge;
 $("filter").querySelector('[value="a5"]').disabled=bridge;
 if(bridge&&["refs","a5"].includes($("filter").value))$("filter").value="all";
 $("warning").hidden=ui.stage!=="fit26";
 $("warning").textContent="Trening obejmuje także oceniane dni 2026 r. Wynik mierzy dopasowanie. Aby zobaczyć prognozy tworzone wyłącznie na podstawie wcześniejszych danych, wybierz stały trening 2020–2025.";
 $("pageTitle").textContent=bridge?"Czy zmienność pomaga przewidzieć cenę?":ui.clock==="dual"?"Ruch US500 od otwarcia do zamknięcia":"Kierunek i poziom ceny";
 $("subtitle").textContent=bridge?"213 osobnych modeli kierunku ceny. Używają wcześniejszych prognoz D1 i I60.":"2 stycznia – 24 grudnia 2026  /  "+(ui.stage==="fit26"?"Wyłącznie dopasowanie historyczne":"Ocena chronologiczna na wcześniej badanym okresie");
 $("clockNote").textContent=(bridge?(P.sigma?"Dwie regresje ceny wykorzystują ostatnie zaplanowane prognozy D1 i I60 dostępne w każdym terminie. ":"Trening zmienia warstwy kierunku i wyceny. Pierwszą warstwę zmienności zamrożono po 2024 r. "):"")+clocks[ui.clock]+(ui.market!=="cfd"?" Porównanie z wcześniejszym plikiem SPX M1 obejmuje okres do 21 grudnia.":"");
}
function envelope(element,v,days,key,check){
 const cover=(d,a,b)=>d>=a-.05*abs(a)&&d<=b+.05*abs(b);
 const detail=days.map(({i,o,c})=>{
  const d=c-o;
  let lo=Infinity,hi=-Infinity,minO=Infinity,minC=Infinity,maxO=-Infinity,maxC=-Infinity;
  let count=0,dir=0,size=0,success=0,best=Infinity;
  for(let j=0;j<v.m;j++){
   const k=i*v.m+j,a=v.a[k],b=v.b[k],f=b-a;
   if(finite(a)){minO=Math.min(minO,a);maxO=Math.max(maxO,a)}
   if(finite(b)){minC=Math.min(minC,b);maxC=Math.max(maxC,b)}
   if(!finite(f))continue;
   count++;lo=Math.min(lo,f);hi=Math.max(hi,f);best=Math.min(best,abs(f-d));
   if(Math.sign(d)===Math.sign(f)){dir++;if(inside(d,f))success++}
   if(inside(abs(d),abs(f)))size++;
  }
  const both=count&&cover(d,lo,hi),from=minC-maxO,to=maxC-minO;
  const independent=finite(from)&&finite(to)&&cover(d,from,to);
  return [P.dates[i][0],d,count,success,dir,size,+both,+independent,lo,hi,from,to,best];
 });
 const n=days.length;
 const [matched,sign,scale,comb,split]=[3,4,5,6,7].map(j=>detail.filter(r=>r[j]>0).length);
 if(check&&P.bounds){
  ensure([n,matched,sign,scale,comb,split].every((v,i)=>v===P.bounds[key][i]),"Kontrola granic "+key);
 }
 const box=$(element);
 const line=(name,value,fill)=>`<div><div class="limitLabel"><span>${name}</span><b>${value}/${n} · ${pct(frac(value,n))}</b></div><div class="limitTrack"><div style="width:${frac(value,n)}%;background:${fill}"></div></div></div>`;
 box.dataset.totals=JSON.stringify([n,matched,sign,scale,comb,split]);
 const verb=matched>=Math.ceil(.75*n)?"Tak, gdyby znać wyniki.":"Sam wybór modelu nie wystarczy.";
 box.innerHTML=`<div><h2>Czy wybór modelu wystarczyłby do 75%?</h2>
  <p class="edesc"><b>${verb}</b> W ${n-matched} z ${n} dni żaden z ${num(v.m,0)} wariantów nie spełnił obu kryteriów. Liczymy każdy dzień tylko raz, nawet jeśli trafiło wiele modeli.</p>
  <p class="sm">To granice dla zapisanych wycen przy znajomości wyniku po sesji. Średnie używają nieujemnych wag o sumie 1, dobranych osobno każdego dnia. Złoty znacznik oznacza 75%.</p>
  <button type="button" class="boundCsv">Pobierz wyniki dla każdej sesji ↓</button></div><div class="limitList">${
  line("Co najmniej jedna prognoza OK",matched,"#087d69")+
  line("Trafna wielkość po poprawieniu znaku",scale,"#51778c")+
  line("Dowolna średnia ważona ruchów",comb,"#51778c")+
  line("Osobne średnie dla Open i Close",split,"#51778c")+
  line("Sam kierunek w co najmniej jednej prognozie",sign,"#698797")
 }</div>`;
 const title=element==="boundsSigma"?"sigma_"+ui.sigMask:ui.market+"_"+ui.fresh;
 box.querySelector("button").onclick=()=>download("Granice_"+key+"_"+title,[
   ["Sesja","Ruch faktyczny","Prognozy","Ile OK","Ile trafionych znaków","Ile trafionych modułów","Czy średnia ruchów możliwa","Czy osobne wagi możliwe","Min ruch","Max ruch","Min z osobnych wycen","Max z osobnych wycen","Min błąd bezwzględny"],...detail]);
}
function refresh(){
 options();
 view=panel(selectedMode(),ui.stage);
 byDay=sample();
 ensure(byDay.length>0,"Brak wspólnych dni");
 if(!byDay.some(d=>d.i===ui.day))ui.day=last(byDay).i;
 list("day",byDay.map(r=>[r.i,dt(r.stamp)]),ui.day);
 current=active.map((item,j)=>total(view,j,byDay));
 ranked=current.map((r,j)=>[...rankRow(r),j]);
 const best=Math.max(...current.map(r=>r.ok));
 ui.best=current.find(r=>r.ok===best).j;
 ui.ties=current.filter(r=>r.ok===best).length;
 ui.rankPage=ui.logPage=0;
 if(P.movement&&ui.tab==="price"&&ui.clock==="dual"&&ui.market==="cfd"&&ui.tol==="m"&&ui.fresh==="all"){
  const counts=new Uint16Array(raw(P.movement[ui.stage]).buffer);
  ensure(current.every(r=>counts[r.j]===r.ok),"Niezgodne wyniki oceny ruchu");
 }
 $("boundsPanel").hidden=ui.tol!=="m"||ui.clock!=="dual";
 if(!$("boundsPanel").hidden)envelope("boundsPanel",view,byDay,(ui.tab==="bridge"?"link_":"price_")+ui.stage,ui.market==="cfd"&&ui.fresh==="all");
 updateName();
}
function updateName(){
 ui.index=active.findIndex(r=>r[0]===ui.model);
 $("model").value=ui.model;
 const j=ui.index,t=current[j],top=current[ui.best];
 const target=Math.ceil(t.n*.75);
 const cls=ui.stage==="fit26"?"Dni OK na treningu":"Dni OK";
 $("metrics").innerHTML=card(cls,pct(t.pct),`${t.ok} z ${t.n} dni. Cel 75% wymaga ${target}.`,true,t.pct)+
    card("Sam kierunek",pct(t.dir),`${t.hit} trafień. Pokrycie ${pct(t.cov,1)}.`)+
    card("Średni błąd ruchu",num(t.mae)+" pkt",`Średni błąd Open ${num(t.op)} i Close ${num(t.cl)} pkt.`)+
    card(ui.stage==="fit26"?"Maksimum na treningu":"Najwyższy wynik po teście",pct(top.pct),
      button(top.j,getModel(top.j))+` &nbsp;${top.ok}/${top.n}${ui.ties>1?" · remis "+ui.ties:""}`);
 $("summaryModel").textContent=ui.model+"  /  "+active[j][2];
 $("summaryLabel").textContent=active[j][1]+(ui.tol==="d"?"":"   •   Kierunek i "+criteria[ui.tol].toLowerCase());
 logs=byDay.map(d=>row(view,j,d));
 headline(t);
 ui.logPage=0;
 renderChart();detail();errors();compare();benchmarks();exactDay();ranking();daily();
}

function headline(t){
 const main=ui.clock==="dual"&&ui.tab==="price"&&ui.tol==="m"&&ui.market==="cfd";
 $("chronoBox").hidden=!main;
 if(!main)return;
 const alternate=ui.stage==="fit26"?"daily":"fit26";
 const label=alternate==="daily"?"W teście chronologicznym z codziennym uczeniem":"W dopasowaniu do całego zestawu";
 const expected=logs.reduce((v,r)=>v+abs(r.move),0)/t.n;
 const range=ui.fresh==="all"&&P.analysis?P.analysis["price_"+ui.stage]:null;
 const unique=range?` Katalog zawiera ${num(range.unique_point_paths,0)} różnych serii ruchu.`:"";
 const base=`Model ${esc(ui.model)} trafił kierunek ${t.hit} razy. W ${t.ok} z tych sesji różnica zmieściła się w ±5% prognozowanego ruchu.`;
 let next="";
 if(P.hashes["dual_"+alternate]!=null){
  const u=total(panel("dual",alternate),ui.index,byDay);
  next=` ${label} ten sam model ma <button data-period="${alternate}">${u.ok}/${u.n} · ${pct(u.pct)}</button>.`;
 }
 $("chronoBox").innerHTML=base+next+` Przy prognozie zerowego ruchu średni błąd wynosi ${num(expected)} pkt.`+unique;
}

const exactLabels=["CFD • Open","CFD • Close","CFD • Close wspólne","SPX • Close wspólne"];
function exactDay(){
 const all=P.cash?.results?.[ui.stage];
 const enabled=ui.tab==="price"&&ui.clock!=="pre"&&(ui.tol==="5"||ui.tol==="m"&&ui.clock==="dual")&&ui.market==="cfd"&&ui.fresh==="all"&&all;
 $("exact24").hidden=!enabled;
 if(!enabled)return;
 exactDetail();
 const a=all[ui.index];
 const rows=exactLabels.map((label,j)=>{
  const [n,h,avg,n24,rise,dir,hit,mae]=a.slice(j*8,j*8+8);
  return tr([label,h+"/"+n,num(avg),n24,rise,dir,hit+"/"+n24,pct(frac(hit,n24)),num(mae)],j>=2);
 });
 $("exactView").innerHTML=table(["Poziom","±5% z całości","MAE ogółem","Pary 24 h","Wzrosty","Kierunek","OK","Odsetek OK","MAE 24 h"],rows.join(""),"pin");
 $("exactNote").textContent=`Dodatkowy test ${ui.model} • ${abbrev[ui.stage]}. Każdy poziom prognozujemy osobno z wyprzedzeniem 24 h. Kierunek mierzymy od ceny znanej w chwili prognozy. Sprawdzamy go tylko wtedy, gdy jest odczyt dokładnie w tej chwili.`;
 $("bothNote").textContent=`W ${a[33]} z ${a[32]} sesji (${pct(frac(a[33],a[32]))}) model trafił jednocześnie oba kierunki i oba przedziały ±5% dla CFD. To inny test niż kierunek Open–Close.${ui.stage==="fit26"?" Model w tej próbie znał oceniane odpowiedzi.":""}`;
 $("cashNote").textContent=`Dwa ostatnie wiersze pokazują tę samą prognozę na tle CFD i kasowego S&P 500. Dla ${a[27]} wspólnych par zamknięć mierzymy zmianę od poprzedniego poziomu danego instrumentu. Pierwsze dwie kolumny liczbowe dotyczą wszystkich sesji. MAE w punktach. Źródłem zamknięć SPX jest Cboe.`;
}
function exactPoints(i){
 const v=panel("dual",ui.stage),row=i*v.m+ui.index;
 return ["open","close"].map((kind,j)=>{
  const [stamp,used,age,anchor]=P.clocks[kind][i],actual=P.dates[i][3+j];
  const pred=(j?v.b:v.a)[row],ref=age===0?anchor:NaN;
  const ok=finite(pred)&&Math.sign(pred-ref)===Math.sign(actual-ref)&&inside(actual,pred);
  return [stamp,ref,pred,actual,age>0?"UNAVAILABLE":!finite(pred)?"Brak":ok?"OK":"BŁĄD"];
 });
}
function exactDetail(){
 if($("exact24").hidden)return;
 const r=exactPoints(ui.day);
 $("exactDate").textContent=dt(P.dates[ui.day][0])+" • kierunki dobowe dla CFD";
 $("exactDaily").innerHTML=table(["Poziom","Wydanie","Cena sprzed doby","Prognoza","Faktycznie","Wynik"],
  r.map(([stamp,ref,forecast,result,mark],i)=>tr([i?"Close":"Open",stamp,num(ref),num(forecast),num(result),mark])).join(""));
}
function saveExactDay(){
 const labels=["Wydanie","Cena t − 24 h","Prognoza","Rzeczywista","Ocena"];
 const head=["Data","ID","Trening",...["Open","Close"].flatMap(k=>labels.map(f=>k+" "+f)),"Razem"];
 download("US500_zmiana24h_"+ui.stage+"_"+ui.model,[head,...P.dates.map(([d],i)=>{
  const [a,b]=exactPoints(i);
  const mark=[a[4],b[4]];
  return [d,ui.model,ui.stage,...a,...b,mark.includes("UNAVAILABLE")?"UNAVAILABLE":mark.every(z=>z==="OK")?"OK":"BŁĄD"];
 })]);
}
function saveExact(){
 const groups=["open","close","paired","spx"],fields=["n","level5","pts_avg","n24","up24","dir24","green24","mae24"];
 const head=["ID","Trening",...groups.flatMap(k=>fields.map(f=>k+"_"+f)),"both_n24","both_green24"];
 download("US500_zmiana24h_"+ui.stage,[head,...P.cash.results[ui.stage].map((r,j)=>[P.models[j][0],ui.stage,...r])]);
}

function benchmarks(){
 const candidate=current[ui.index],bridge=ui.tab==="bridge";
 const names=bridge?["RV→XGB","RV→R2_BASE","RV→HEAVY"]:["A5","M09","GPX_3_0955","UP","HIST"];
 if(ui.ties<=6)names.unshift(...current.filter(x=>x.ok===current[ui.best].ok).map(x=>getModel(x.j)));
 const choices=[...new Set([ui.model,getModel(ui.best),...names])];
 let data="";
 for(const name of choices){
  const j=active.findIndex(x=>x[0]===name);
  if(j<0)continue;
  const t=current[j],r=active[j];
  const role=(j===ui.best?"Najwyższy wynik po ocenie":r[2]);
  data+=tr([button(j,name),esc(role),t.ok+"/"+t.n,pct(t.pct),pp(t.pct-candidate.pct),
   pct(t.dir),num(t.mae),t.upHit+"/"+t.ups,t.dnHit+"/"+(t.n-t.ups),num(t.op),num(t.cl)],j===ui.index);
 }
 $("against").innerHTML=table(["Model","Grupa","OK","Odsetek","Względem wyboru","Kierunek","MAE ruchu","Wzrosty","Spadki","MAE Open","MAE Close"],data,"pin");
 $("benchNote").textContent=`Wybrano ${ui.model}. Wzrosty i spadki pokazują trafiony kierunek w danej klasie. MAE w punktach.${ui.stage==="fit26"?" To porównanie na zbiorze treningowym.":""}`;
 const t5=logs.filter(r=>r.direction&&testSize(r.o,r.c,r.a,r.b,"5")).length;
 const t1=logs.filter(r=>r.direction&&testSize(r.o,r.c,r.a,r.b,"1")).length;
 $("sensitivity").textContent=`Przy zachowaniu warunku kierunku ${ui.model} ma ${t5} trafień dla obu cen ±5%, ${t1} dla obu cen ±1% i ${candidate.move} dla wielkości ruchu w punktach ±5%. Sam rozmiar ruchu bez znaku mieści się w ±5% w ${candidate.amp} z ${candidate.n} sesji. Przy dwóch terminach także wariant UP może wskazać spadek po odjęciu dwóch wycen.`;
}

function legend(colors){
 $("legend").innerHTML=colors.map(([c,s])=>`<span><i class="dot" style="background:${c}"></i>${esc(s)}</span>`).join("");
}
function renderChart(){
 document.querySelectorAll("[data-plot]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.plot===ui.plot));
 const cal=ui.plot==="calendar";
 $("calScroll").hidden=!cal;$("plot").hidden=cal;
 if(cal){
  $("calendar").innerHTML=months.map((label,j)=>{
   const rows=logs.filter(r=>Number(r.stamp.slice(5,7))===j+1);
   const fields=rows.map(r=>`<button aria-label="${dt(r.stamp)} ${r.status}" title="${dt(r.stamp)}   ${r.status}" class="day ${r.ok?"y":!r.valid?"empty":r.direction?"nu":"n"}${ui.day===r.i?" sel":""}" data-day="${r.i}">${Number(r.stamp.slice(-2))}</button>`).join("");
   return `<span class="month">${label}</span>${fields}${"<span></span>".repeat(23-rows.length)}<span class="monthCount">${rows.length?rows.filter(r=>r.ok).length+"/"+rows.length:"—"}</span>`;
  }).join("");
  legend([["#0b7964","OK"],["#f9d9d4","Błędny kierunek"],["#ffe5af","Tylko kierunek"],["#e4e9e9","Brak prognozy"]]);
 }else lineChart();
 const t=current[ui.index];
 $("calendarNote").textContent=ui.plot==="calendar"?
  `Wiersz przedstawia kolejne sesje miesiąca. Wybierz dzień, aby zobaczyć obie ceny. ${t.hit-t.ok} dni z poprawnym kierunkiem poza widełkami, ${t.n-t.issued} bez prognozy.`:
  "Wybierz punkt na wykresie. Odległość pozioma odpowiada liczbie sesji w bieżącym filtrze. Wszystkie wartości w punktach.";
}
function lineChart(){
 const box=$("plot"),W=Math.max(280,Math.round(box.clientWidth)),H=W<470?238:340;
 const viewKey=ui.plot;
 const series=logs.map(r=>viewKey==="open"?[r.o,r.a]:viewKey==="close"?[r.c,r.b]:[r.move,r.delta]);
 const vals=series.flat().filter(finite);
 let lo=Math.min(...vals),hi=Math.max(...vals),padding=Math.max(.4,(hi-lo)*.085);
 lo-=padding;hi+=padding;
 const left=53,bot=H-24,top=12,right=W-15;
 const x=i=>left+(right-left)*(series.length===1?.5:i/(series.length-1)),y=v=>bot-(v-lo)/(hi-lo)*(bot-top);
 let children=[];
 for(let i=0;i<5;i++){
  const v=lo+(hi-lo)*i/4;
  children.push(`<path d="M${left} ${y(v)} H${right}" stroke="#dbe4e2"/><text x="${left-7}" y="${y(v)+4}" text-anchor="end">${num(v,0)}</text>`);
 }
 if(lo<0&&hi>0)children.push(`<path d="M${left} ${y(0)} H${right}" stroke="#859a9f"/>`);
 const used=new Set();
 logs.forEach((v,i)=>{
  const m=+v.stamp.slice(5,7)-1;
  if(used.has(m))return;
  used.add(m);
  if(W<590&&m%2===1&&logs.length>20)return;
  children.push(`<text x="${x(i)}" y="${H-3}" text-anchor="middle">${months[m]}</text>`);
 });
 const selection=logs.findIndex(r=>r.i===ui.day);
 children.push(`<path d="M${x(selection)} ${top} V${bot}" stroke="#74868b" stroke-dasharray="3,3"/>`);
 ["#194761","#d45629"].forEach((col,k)=>{
  let path="",pen=false;
  series.forEach((pair,i)=>{
   const v=pair[k];
   if(!finite(v)){pen=false;return}
   path+=(pen?" L":" M")+x(i).toFixed(2)+" "+y(v).toFixed(2);pen=true;
  });
  children.push(`<path fill="none" stroke="${col}" stroke-width="${k?1.65:2.05}" stroke-linejoin="round" d="${path.trim()}"/>`);
  if(finite(series[selection][k]))children.push(`<circle cx="${x(selection)}" cy="${y(series[selection][k])}" r="4.3" fill="${col}" stroke="white" stroke-width="1.5"/>`);
 });
 box.innerHTML=`<svg role="img" aria-label="Porównanie prognozy i realizacji" viewBox="0 0 ${W} ${H}" fill="#526970" style="font-size:11px">${children.join("")}<rect class="hit" x="${left}" y="${top}" width="${right-left}" height="${bot-top}" fill="transparent"/></svg>`;
 box.querySelector(".hit").onclick=e=>{
  let r=e.currentTarget.getBoundingClientRect();
  const i=Math.max(0,Math.min(logs.length-1,Math.round((e.clientX-r.left)/r.width*(logs.length-1))));
  changeDay(logs[i].i);
 };
 legend([["#194761","Realizacja"],["#d45629","Prognoza"]]);
}
function statline(k,x){return `<div class="statline"><span>${esc(k)}</span><strong>${esc(x)}</strong></div>`}
function bounds(v,k="5"){
 const e=k==="p"?5:v*(Number(k)/100);
 return finite(v)?num(v-e)+" – "+num(v+e):"Brak prognozy";
}
const originalVotes=["A1","A2","A3","A4","A5","A6","A6_GB","A7","F501","F502","F502P","PD19","E11","S17"];
function voteCounts(r){
 const sign=Math.sign(r.delta),real=Math.sign(r.move);
 let up=0,down=0,tie=0,hit=0,ok=0,basicUp=0,basicDown=0;
 for(let j=0;j<view.m;j++){
  const q=r.i*view.m+j,a=view.a[q],b=view.b[q];
  if(!finite(a)||!finite(b))continue;
  const s=Math.sign(b-a);
  if(s>0)up++;else if(s<0)down++;else tie++;
  if(s===real){hit++;if(testSize(r.o,r.c,a,b,ui.tol))ok++}
  if(originalVotes.includes(getModel(j))){if(s>0)basicUp++;else if(s<0)basicDown++}
 }
 const issued=up+down+tie,same=!r.valid?NaN:sign>0?up:sign<0?down:tie;
 const full=basicUp+basicDown===originalVotes.length;
 const diss=full?frac(2*Math.min(basicUp,basicDown),originalVotes.length):NaN;
 return {up,down,tie,hit,ok,issued,same,full,basicUp,basicDown,diss};
}
function showVotes(r,pos){
 const t=voteCounts(r),x=logs.slice(0,pos+1).filter(d=>d.ok).length;
 const tile=(title,value,desc)=>`<div><span class="cap">${esc(title)}</span><strong>${esc(value)}</strong><small>${esc(desc)}</small></div>`;
 const dir=t.up+" ↑   "+t.down+" ↓"+(t.tie?"   "+t.tie+" bez zmian":"");
 const same=r.valid?t.same+" z "+t.issued+" wydanych prognoz":"Brak wskazania modelu";
 const line=ui.stage==="fit26"?"Dopasowanie z dostępem do odpowiedzi. ":"";
 $("votesTitle").textContent="Zgodność w dniu "+dt(r.stamp);
 $("votesSub").textContent=line+ui.model+" • "+marketLabels[ui.market]+" • "+criteria[ui.tol];
 $("votesData").innerHTML=tile("Ten sam znak co model",pct(frac(t.same,t.issued)),same)+
   tile("Trafiony kierunek",pct(frac(t.hit,view.m)),dir+" • "+t.hit+" trafień")+
   tile("Modele z OK",pct(frac(t.ok,view.m)),t.ok+" z "+view.m+" w wybranym dniu")+
   tile("Dni OK modelu do tej daty",pct(frac(x,pos+1)),x+" z "+(pos+1)+" od "+dt(logs[0].stamp));
 const label=t.full?"Dawny panel 14 głosów w tych ustawieniach ma "+t.basicUp+" wskazań wzrostu i "+t.basicDown+" spadku. Rozbieżność wynosi "+pct(t.diss)+". ":"";
 $("votesFoot").textContent=label+"Modele mogą wydawać identyczne prognozy. Zgodność ich wskazań nie określa prawdopodobieństwa sukcesu.";
}
function saveVotes(){
 const a=[["Dzień","Trening","Ceny","Kryterium","Model","Wynik modelu","Dni OK do daty","Sesje do daty","Dni OK do daty %",
  "Modele","Prognozy","Wzrost","Spadek","Remis","Zgodne z modelem","Zgodne z modelem %","Zgodne z faktem","Zgodne z faktem %",
  "Modele z OK","Modele z OK %","Panel 14 wzrost","Panel 14 spadek","Rozbieżność panelu %"]];
 let cum=0;
 logs.forEach((r,i)=>{
  const t=voteCounts(r);if(r.ok)cum++;
  a.push([r.stamp,names[ui.stage],marketLabels[ui.market],criteria[ui.tol],ui.model,r.status,cum,i+1,frac(cum,i+1),
   view.m,t.issued,t.up,t.down,t.tie,t.same,frac(t.same,t.issued),t.hit,frac(t.hit,view.m),t.ok,frac(t.ok,view.m),
   t.full?t.basicUp:null,t.full?t.basicDown:null,t.diss]);
 });
 download("US500_zgodnosc_"+ui.model+"_"+view.key+"_"+ui.market+"_"+ui.tol+"_"+ui.fresh,a);
}
function detail(){
 const i=logs.findIndex(x=>x.i===ui.day),r=logs[i];
 showVotes(r,i);
 $("day").value=r.i;
 $("prev").disabled=i===0;$("next").disabled=i===logs.length-1;
 $("dayBadge").innerHTML=badge(r);
 const t=timing(r.i,"o"),u=timing(r.i,"c"),issued=ui.clock==="dual"?`Open ${t[0]}<br>Close ${u[0]}`:"Wydanie "+t[0];
 $("dailyTime").innerHTML=issued;
 const side=v=>!finite(v)?"N/A":v>0?"wzrost":v<0?"spadek":"bez zmian";
 const color=v=>v>=0?"positive":"negative";
 const del=v=>`<span class="${color(v)}">${v>0?"+":""}${num(v,2)}</span>`;
 const b=table(["Poziom","Prognoza","Faktycznie","Błąd bezwzgl."],
   tr(["Open",num(r.a),num(r.o),pct(r.op,3)])+tr(["Close",num(r.b),num(r.c),pct(r.cl,3)])+
   tr(["Ruch",del(r.delta),del(r.move),num(abs(r.delta-r.move))+" pkt"]),"compact");
 const ages=t[2]===u[2]?num(t[2],0):num(t[2],0)+" / "+num(u[2],0);
 let desc="";
 if(ui.tol==="c")desc=statline("Close ±5%",bounds(r.b));
 if(ui.tol==="p"||finite(Number(ui.tol))){
  const suffix=ui.tol==="p"?" ±5 pkt":" ±"+ui.tol.replace(".",",")+"%";
  desc=statline("Open"+suffix,bounds(r.a,ui.tol))+statline("Close"+suffix,bounds(r.b,ui.tol));
 }
 if(ui.tol==="m")desc=statline("Ruch ±5% [pkt]",boundsSigned(r.delta))+statline("Błąd ruchu / limit",num(r.mae,3)+" / "+num(.05*abs(r.delta),3)+" pkt")+statline("Błąd względem ruchu",pct(r.rel));
 if(ui.tol==="r")desc=statline("Stopa ±5% [%]",boundsSigned(r.ret));
 const other=ui.market==="cfd"?"":statline("CFD, Open / Close",num(P.dates[r.i][3])+" / "+num(P.dates[r.i][4]));
 const refText=ui.tab==="bridge"?"D1 i I60 dla Open od "+view.meta.first[r.i]+" i "+view.meta.second[r.i]+"."+(view.meta.firstClose?" Dla Close od "+view.meta.firstClose[r.i]+" i "+view.meta.secondClose[r.i]+".":""):t[2]>0||u[2]>0?"Rzeczywista ostatnia wycena pochodzi sprzed terminu prognozy.":"";
 const yesterday=view.meta.last[r.i]===view.meta2.last[r.i]?dt(view.meta.last[r.i]):dt(view.meta.last[r.i])+" / "+dt(view.meta2.last[r.i]);
 $("detailData").innerHTML=b+`<div class="info"><div class="detailtop"><span>Kierunek</span><strong class="side ${r.direction?"positive":"negative"}">${side(r.delta)} / ${side(r.move)}</strong></div>${desc}${other}<div class="line"></div>${statline("Wiek notowania [min]",ages)}${statline("Koniec etykiet wyceny",yesterday)}<p class="sm">${(ui.stage==="fit26"?"Dopasowanie na zbiorze z 2026 r. ":"")+esc(refText)}</p></div>`;
}
function boundsSigned(v){return finite(v)?num(v-.05*abs(v),4)+" – "+num(v+.05*abs(v),4):"Brak prognozy"}
function changeDay(i){
 if(!logs.some(r=>r.i===i))return;
 ui.day=i;
 if(ui.plot==="calendar"){
  document.querySelectorAll("#calendar .day").forEach(b=>b.classList.toggle("sel",+b.dataset.day===i));
 }else lineChart();
 detail();exactDetail();daily();
}
function errors(){
 const z=logs.filter(r=>r.valid);
 const signed=ui.signed;
 const defs=signed?[["Ruch, pkt",r=>r.delta-r.move],["Ruch, %",r=>r.delta?100*(r.delta-r.move)/abs(r.delta):NaN],
    ["Open, pkt",r=>r.e1],["Close, pkt",r=>r.e2],["Stopa, pp",r=>r.ret-r.actual]]:[
   ["Ruch, pkt",r=>r.mae],["Ruch, %",r=>r.rel],["Open, pkt",r=>abs(r.e1)],["Close, pkt",r=>abs(r.e2)],["Open, %",r=>r.op],["Close, %",r=>r.cl],
   ["Para, %",r=>Math.max(r.op,r.cl)],["Stopa, pp",r=>abs(r.ret-r.actual)]];
 $("errorsLabel").textContent=(signed?"Prognoza minus realizacja. ":"Wartości bezwzględne. ")+z.length+" dni z pełną parą prognoz. "+(z.length===logs.length?"":"Liczba dostępnych wycen Open "+current[ui.index].no+" i Close "+current[ui.index].nc+".");
 $("moreErrors").textContent=signed?"Pokaż błędy bezwzględne":"Pokaż błędy ze znakiem";
 $("errTable").innerHTML=table(["Miara","Min","Max","Średnia","Mediana","Odch. std"],defs.map(([k,f])=>tr([k,...stats(logs.map(f)).map(v=>num(v,3))])).join(""),"compact");
 $("errFoot").textContent=signed?"Dodatni błąd oznacza zawyżoną prognozę. Odchylenie populacyjne.":`Błąd ruchu w procentach dzielimy przez moduł prognozy. Zera pomijamy tylko dla tego ilorazu. Liczba wyliczonych procentów wynosi ${z.filter(r=>finite(r.rel)).length}. Para to większy z błędów procentowych Open i Close. Odchylenie populacyjne.`;
}
function compare(){
 const mode=selectedMode();
 let labels=stages.filter(s=>mode==="bridge"?P.bridge["bridge_"+s]:P.tables[mode+"_"+s]||mode==="dual"&&P.hashes["dual_"+s]!=null);
 const normal=ui.tol==="5"&&ui.market==="cfd"&&ui.fresh==="all";
 const j=ui.index,t=current[j],up=current.find(r=>getModel(r.j)==="UP"),a5=current.find(r=>getModel(r.j)==="A5");
 let rows="";
 for(const s of labels){
  const key=mode+"_"+s;
  let yes;
  if(normal&&mode!=="bridge"&&P.overview[key]){
   const counts=new Uint16Array(raw(P.overview[key]).buffer);
   yes=counts[j];
  }else yes=total(panel(mode,s),j,byDay).ok;
  rows+=tr([`<button data-period="${s}">${abbrev[s]}</button>`,yes+"/"+t.n,pct(frac(yes,t.n)),
     s==="fit26"?'<span class="warnstate">Dopasowanie</span>':"Chronologicznie"],s===ui.stage);
 }
 $("compLabel").textContent=ui.model+" dla tych samych "+t.n+" sesji i tego samego kryterium.";
 $("matrix").innerHTML=table(["Trening","OK","Odsetek","Rodzaj"],rows,"compact");
 let note="";
 if(ui.stage==="fit26")note="Model mógł zobaczyć odpowiedzi. Wynik należy porównać z treningiem zakończonym przed ocenianymi sesjami.";
 else if(mode==="bridge"){
  const valid=logs.filter(r=>r.valid);
  note=`Na ${valid.length} wspólnych sesjach model trafił kierunek ${valid.filter(r=>r.direction).length} razy, a stały wzrost ${valid.filter(r=>r.c>r.o).length} razy. Brak wejść nie usuwa dnia z wyniku głównego.`;
 }else if(P.movementCI&&ui.tol==="m"&&ui.stage==="daily"&&ui.clock==="dual"&&ui.market==="cfd"&&ui.fresh==="all"){
  const [lo,hi,allLo,allHi,d,u,w,adj,p,du,pu]=P.movementCI[j];
  note=`Przedział 95% dla tego wariantu od ${pct(lo)} do ${pct(hi)}. Po uwzględnieniu wyboru spośród całego katalogu od ${pct(allLo)} do ${pct(allHi)}. Zmiana wobec A5 wynosi ${pp(d)}. Dolna granica po korekcie wynosi ${pp(adj)}, a skorygowane p = ${num(p,4)}. Wobec UP ${pp(du)} i p = ${num(pu,4)}.`;
 }else if(normal&&P.ci&&ui.stage==="daily"&&ui.clock==="close"){
  const [lo,hi,d,u,w,p,adj,s,pa]=P.ci[j];
  note=`Przedział 95% dla tego wariantu wynosi ${num(lo)}–${pct(hi)}. Różnica wobec UP to ${pp(d)}. Przedział dla różnicy od ${pp(u)} do ${pp(w)}. Po korekcie wielu porównań p = ${num(p,4)}. Wobec A5 ${pp(s)}.`;
 }else if(up&&a5){
  note=`Na wybranych datach UP uzyskał ${pct(up.pct)} dni OK, a A5 ${pct(a5.pct)}. Wybrany model uzyskał ${pp(t.pct-up.pct)} względem UP. Wynik po filtrowaniu jest opisowy.`;
 }
 $("ciText").textContent=note;
}
function rankRow(r){return [getModel(r.j),active[r.j][2],r.pct,r.ok,r.hit,r.band,r.move,r.balanced,r.op,r.cl,r.mean,r.cov,r.mae,r.amp]}
const cols=["ID","Rodzina","Dni OK","OK","Kierunek","W zakresie","Ruch ±5%","Zbalans.","Open MAE","Close MAE","Para, śr.","Pokrycie","MAE ruchu","Moduł ±5%"];
function matching(){
 const search=$("find").value.toLocaleLowerCase("pl").trim(),f=$("family").value,mask=$("filter").value;
 const a5=ranked.find(r=>r[0]==="A5");
 return ranked.filter(r=>{
  if(f&&r[1]!==f||search&&!active[last(r)].join(" ").toLocaleLowerCase("pl").includes(search))return false;
  return mask==="all"||mask==="refs"&&refs.includes(r[0])||mask==="a5"&&a5&&r[3]>a5[3]||mask==="75"&&r[2]>=75;
 }).sort(sortFn(ui.sort,ui.reverse));
}
function ranking(){
 ordered=matching();
 const rows=paginate("rankPage",ordered,"rankPage").map(r=>tr([button(last(r),r[0]),esc(r[1]),`<strong>${pct(r[2])}</strong>`,r[3],r[4],r[5],r[6],pct(r[7]),num(r[8]),num(r[9]),pct(r[10],3),pct(r[11],1),num(r[12]),r[13]],r[0]===ui.model)).join("");
 $("ranking").innerHTML=table(headers(cols,ui.sort,ui.reverse,"ranking"),rows,"pin");
 $("rankNote").textContent=`${byDay.length} sesji. Wybierz nagłówek, aby posortować, lub ID, aby otworzyć model. MAE to średni błąd bezwzględny w punktach.`;
 $("infoTail").textContent=`Kolumny OK, kierunek, zakres i ruch zawierają liczby dni. Ruch ±5% zawsze wymaga też kierunku. Trafność zbalansowana dotyczy kierunku. ${current.filter(r=>r.pct>=75).length} z ${current.length} wariantów osiągnęło 75% w aktywnym widoku.`;
}
function filteredDays(){
 const k=$("dayFilter").value;
 return logs.filter(r=>k==="all"||k==="ok"&&r.ok||k==="miss"&&!r.ok||k==="size"&&r.direction&&!r.band||
   k==="wrong"&&r.valid&&!r.direction||k==="skip"&&!r.valid);
}
function daily(){
 const rows=paginate("dayPage",filteredDays(),"logPage",15).map(r=>tr([
   `<button data-focusday="${r.i}">${dt(r.stamp)}</button>`,badge(r),num(r.a),num(r.o),num(r.b),num(r.c),
   num(r.delta),num(r.move),num(r.mae,3),pct(r.rel),pct(r.op,3),pct(r.cl,3),pct(Math.max(r.op,r.cl),3)],ui.day===r.i)).join("");
 $("daysView").innerHTML=table(["Sesja","Wynik","Open prog.","Open rzecz.","Close prog.","Close rzecz.","Ruch prog.","Ruch rzecz.","Błąd ruchu","Błąd ruchu %","Błąd O","Błąd C","Błąd pary"],rows,"pin");
 $("listTitle").textContent=ui.model+" / "+marketLabels[ui.market]+". Ceny i ruch w punktach. Kliknij datę, aby otworzyć szczegóły.";
 $("downloadDay").textContent="Pobierz dni modelu ("+filteredDays().length+") ↓";
 $("downloadDay").disabled=filteredDays().length===0;
}
function saveDays(){
 const name="US500_"+ui.model+"_"+view.key+"_"+ui.market+"_"+ui.tol+"_"+ui.fresh+"_"+$("dayFilter").value;
 const a=[["Dzień","Model","Trening","Ceny","Kryterium","Termin prognozy Open","Termin prognozy Close",
  "Odczyt do Open","Odczyt do Close","Open prognoza","Open realizacja","Close prognoza","Close realizacja",
  "Ruch prognoza","Ruch realizacja","Stopa prognoza %","Stopa realizacja %","Zgodny kierunek","Spełniony warunek wartości",
  "Dzień OK","Ocena","Błąd Open pkt ze znakiem","Błąd Close pkt ze znakiem","Błąd Open %","Błąd Close %","Błąd pary %",
  "Błąd Open pkt","Błąd Close pkt","Błąd ruchu pkt","Znak i ruch ±5%","Znak i stopa ±5%","Ostatnia etykieta wyceny Open","Ostatnia etykieta wyceny Close","Błąd ruchu % prognozy","Limit ruchu pkt","Dolna granica ruchu","Górna granica ruchu","Błąd ruchu ze znakiem","Moduł ±5%"]];
 for(const r of filteredDays()){
  let t=timing(r.i,"o"),u=timing(r.i,"c");
  a.push([r.stamp,ui.model,names[ui.stage],marketLabels[ui.market],criteria[ui.tol],t[0],u[0],t[1],u[1],r.a,r.o,r.b,r.c,
   r.delta,r.move,r.ret,r.actual,+r.direction,+r.band,+r.ok,r.status,r.e1,r.e2,r.op,r.cl,Math.max(r.op,r.cl),
   abs(r.e1),abs(r.e2),abs(r.delta-r.move),+(r.direction&&inside(r.move,r.delta)),+(r.direction&&inside(r.actual,r.ret)),
   view.meta.last[r.i],view.meta2.last[r.i],r.rel,.05*abs(r.delta),r.delta-.05*abs(r.delta),r.delta+.05*abs(r.delta),r.delta-r.move,+inside(abs(r.move),abs(r.delta))]);
 }
 download(name,a);
}
function saveRank(){
 const h=["Wariant","Ceny","Kryterium","Sesje","ID","Rodzina","Dni OK %","Liczba OK","Kierunek","W zakresie","Kierunek i ruch ±5%","Zbalansowana %","MAE Open pkt","MAE Close pkt","Średni błąd pary %","Pokrycie %","MAE ruchu pkt","Moduł ±5%","Wyceny Open","Wyceny Close"];
 download("US500_tabela_"+view.key+"_"+ui.market+"_"+ui.tol+"_"+ui.fresh,[h,...ordered.map(r=>[view.key,marketLabels[ui.market],criteria[ui.tol],byDay.length,...r.slice(0,-1),current[last(r)].no,current[last(r)].nc])]);
}

const riskPlus=["OK Δσ","OK Δσ %","Znak Δσ","Min błąd Δσ","Max błąd Δσ","MAE Δσ","Mediana Δσ","Odch. std Δσ","N błędu % Δσ","Min % Δσ","Max % Δσ","Średnia % Δσ","Mediana % Δσ","Odch. std % Δσ","OK ΔRV","MCC","F1","AUC","ECE","RMSE log σ","R² wobec PERSIST","Rozłączne n","Rozłączne trafienia kierunku","Rozłączne OK Δσ"];
const rvCols=["Model","Trafienia","n","Trafność","Zbalans.","Pokrycie","Wzrost RV","Brier","QLIKE","MAE log σ","Znak i RV ±5%"];
function rvOptions(){
 list("rvStage",Object.keys(P.rv).map(k=>[k,k==="monthly"?"Co miesiąc w 2026 r.":names[k]]),ui.rvStage);
 const keys=Object.keys(P.rv[ui.rvStage]);
 if(!keys.includes(ui.rvKey))ui.rvKey=keys[0];
 list("rvHorizon",keys.map(k=>[k,rvLabels[k]]),ui.rvKey);
 const c=P.rv[ui.rvStage][ui.rvKey];
 list("rvModel",c.table.map(a=>[a[0],a[0]]),ui.rvModel);
}
function risk(){
 rvOptions();
 const z=P.rv[ui.rvStage][ui.rvKey],m=z.table.find(r=>r[0]===ui.rvModel);
 $("rvWarning").hidden=ui.rvStage!=="fit26";
 $("rvWarning").textContent="Dopasowanie historyczne obejmuje dostępne wyniki z 2026 r. Wybierz inny trening, aby sprawdzić ocenę chronologiczną.";
 $("rvExtra").hidden=!P.sigma;
 if(P.sigma)rvDetail(z,m);
 $("rvCards").innerHTML=card("Kierunek zmienności",pct(100*m[3]),ui.rvModel+"  /  "+m[1]+" z "+m[2]+" okien",true,m[3]*100)+
   card("Trafność zbalansowana",pct(100*m[4]),"Wzrost i spadek mają równą wagę.")+
   card("Częstość wzrostu",pct(m[6]*100),`Oceniono ${m[2]} z ${N} początków okien.`)+
   (P.sigma?card("Znak i ruch σ ±5%",pct(m[12]),m[11]==null?"Model podaje tylko klasę kierunku.":`${m[11]} z ${m[2]} okien. QLIKE ${num(m[8],4)}.`):card("QLIKE",num(m[8],4),"Strata dla poziomu wariancji. Im mniej, tym lepiej."));
 const native=ui.rvKey==="I60";$("common").hidden=!native;
 if(native){
  let totals=[];
  for(const [label,filter] of [["Wspólne prognozy",r=>r[5]],["Wspólne z pełnym M1",r=>r[8]]]){
   const rows=z.daily.filter(filter),n=rows.length;
   totals.push(tr([label,n,...[2,3,4].map(i=>{let h=rows.filter(r=>r[i]===1).length;return `${h} (${pct(frac(h,n))})`})]));
  }
  if(z.trio)totals.push(tr(["Znak i ruch σ ±5%",z.trio[0][1],...z.trio.map(([id,n,h,s])=>`${s} (${pct(frac(s,n))})`)]));
  const test=P.matched?.[ui.rvStage];
  $("testBand").hidden=!test;
  $("rvIntervals").replaceChildren();
  if(test){
   totals.push(tr(["Bez wspólnych okien",test.disjoint[0][0],...test.disjoint.map(([n,h,p])=>`${h} (${pct(p)})`)]));
   const titles=["Trafność XGB","Trafność zbalansowana XGB","Przewaga nad R2_BASE","Przewaga nad OPEN_RATIO"];
   const results=test.intervals.map(([v,l,h,low,min],j)=>{
    const fmt=j<2?p=>pct(p):pp;
    return tr([titles[j],fmt(v),fmt(l)+" do "+fmt(h),fmt(low),fmt(min),
       low>min?'<span class="good">Tak</span>':'<span class="warnstate">Nie</span>']);
   });
   $("rvIntervals").innerHTML=table(["Miara","Wynik","Przedział 95%","Granica dolna","Próg","Spełniono"],results.join(""),"pin");
  }
  $("rvCommon").innerHTML=table(["Próba","Sesje","XGB","R2_BASE","OPEN_RATIO"],totals.join(""),"pin");
  const rows=z.daily.filter(r=>r[5]),delta=rows.filter(r=>r[2]>r[3]).length,back=rows.filter(r=>r[3]>r[2]).length;
  $("rvCommonHint").textContent=`W ${delta} sesjach XGB trafił, a R2_BASE się pomylił. W ${back} sesjach było odwrotnie. OPEN_RATIO opiera się na zmienności z pierwszej godziny. Jest sygnałem binarnym bez skalibrowanego prawdopodobieństwa.`;
 }
 $("rvNote").textContent=(native?"Okno 10:30–11:30 względem tej samej godziny poprzedniej sesji. ":"Prognoza sprzed otwarcia. Porównujemy następne okno z poprzednim o tej samej długości. ")+
    (["D5","D20"].includes(ui.rvKey)?"Sąsiednie okna współdzielą sesje. ":"")+"Znak i RV ±5% oznacza zgodną klasę oraz poziom wariancji w widełkach. OK Δσ oznacza trafienie kierunku i wartości zmiany jej pierwiastka w granicach ±5% prognozowanego ruchu.";
 rvRanking=z.table.slice().sort(sortFn(ui.rvSort,ui.rvRev));
 const rendered=paginate("rvPages",rvRanking,"rvPage",15).map(r=>tr([
  `<button data-vol="${esc(r[0])}">${esc(r[0])}</button>`,r[1],r[2],`<strong>${pct(100*r[3])}</strong>`,pct(r[4]*100),pct(r[5]*100),pct(r[6]*100),
  num(r[7],4),num(r[8],4),num(r[9],4),num(r[10],0),...(P.sigma?[num(r[11],0),pct(r[12]),num(r[13],0)]:[])],r[0]===ui.rvModel)).join("");
 $("rvAll").innerHTML=table(headers(P.sigma?[...rvCols,...riskPlus.slice(0,3)]:rvCols,ui.rvSort,ui.rvRev,"rv"),rendered,"pin");
}
function rvDetail(z,m){
 const j=z.table.indexOf(m),prior=floats(z.prior),outcome=floats(z.outcomes),estimate=floats(z.estimates);
 const codes=raw(z.signals),hasLevel=m[11]!=null;
 if(ui.rvDay<0)ui.rvDay=z.actual.findLastIndex(r=>r[1]);
 list("rvDayPicker",P.dates.map((r,i)=>[i,dt(r[0])+(z.actual[i][1]?"":" · N/A")]),ui.rvDay);
 const i=ui.rvDay,k=i*z.table.length+j,ready=z.actual[i][1];
 const base=Math.sqrt(prior[i]),real=Math.sqrt(outcome[i]),fore=Math.sqrt(estimate[k]);
 const move=real-base,f=fore-base,error=abs(move-f),ok=ready&&finite(f)&&inside(move,f)&&Math.sign(move)===Math.sign(f);
 const classOK=ready&&codes[k]&&codes[k]-1===z.actual[i][0];
 $("rvExtraTitle").textContent=ui.rvModel+"  /  "+rvLabels[ui.rvKey];
 $("rvExtraLabel").textContent="Klasyfikator wskazuje, czy wariancja wzrośnie. Osobno sprawdzamy zmianę σ wyliczoną z prognozy poziomu. Te wskazania mogą się różnić. σ to pierwiastek z wariancji zrealizowanej.";
 const sign=!ready?"N/A":!codes[k]?"Brak":(codes[k]===2?"Wzrost":"Brak wzrostu")+" · "+(classOK?"trafiony":"błędny");
 const word=!ready?"Brak obserwacji":!hasLevel?"Tylko klasa":ok?"OK":Math.sign(move)===Math.sign(f)?"Tylko znak":"Błędny znak";
 const formatted=ok?`<span class="good">OK</span>`:`<span class="${!hasLevel||!ready?"dim":"bad"}">${word}</span>`;
 $("rvDayTable").innerHTML=table(["Początek","Kierunek klasy","Poprzednia σ","Prognoza σ","Realizacja σ","Prog. Δσ","Fakt Δσ","Błąd Δσ","Ocena zmiany"],
   tr([dt(P.dates[i][0]),sign,pct(base,4),pct(fore,4),pct(real,4),num(f,5),num(move,5),ready&&hasLevel?num(error,5):"N/A",formatted]),"pin");
 $("rvDayHint").textContent=`Start prognozy ${z.issue[i]} • koniec pomiaru ${z.end[i]||"poza danymi"}. Ruch i błąd w pp. `+
 (ready&&hasLevel?`Dopuszczalny ruch od ${num(f-.05*abs(f),5)} do ${num(f+.05*abs(f),5)} pp.`:"");
 $("rvStats").innerHTML=hasLevel?table(["Błąd","Min","Max","Średnia","Mediana","Odch. std"],
    tr(["Δσ w pp",...m.slice(14,19).map(v=>num(v,5))])+tr(["Δσ w % prognozy",...m.slice(20,25).map(v=>num(v,2))])):"";
 $("rvSummary").textContent=(hasLevel?`Błąd procentowy obliczalny w ${m[19]} z ${m[2]} przypadków. R² log σ względem persistence wynosi ${num(m[31],4)}. `:"Model klasyfikacyjny bez prognozy poziomu. ")+
 `W ${m[32]} oknach bez wspólnych sesji klasyfikator trafił ${m[33]} razy. MCC ${num(m[26],3)}. AUC ${num(m[28],3)}.`;
}
function saveRv(){
 const x=P.rv[ui.rvStage][ui.rvKey],codes=raw(x.signals),j=x.table.findIndex(r=>r[0]===ui.rvModel);
 const prior=floats(x.prior),outcome=floats(x.outcomes),estimate=floats(x.estimates),signal=floats(x.probs);
 download("RV_sesje_"+ui.rvStage+"_"+ui.rvKey+"_"+ui.rvModel,[["Dzień","Horyzont","Model","Trening","Wzrost rzeczywisty","Wzrost prognoza","Ocena znaku","Wynik modelu 0–1","Poprzednia RV","Faktyczna RV","Prognoza RV","Błąd RV % prognozy","Znak i RV ±5%","Start","Koniec","Prognoza Δσ pp","Realizacja Δσ pp","Błąd pp","Błąd % prognozy","Znak i Δσ ±5%"],...x.actual.map(([y,ok],i)=>{
  const k=i*x.table.length+j,v=codes[k],z=estimate[k],a=outcome[i];
  const valid=ok&&finite(z)&&finite(a)&&z>0,d=Math.sqrt(a)-Math.sqrt(prior[i]),f=Math.sqrt(z)-Math.sqrt(prior[i]);
  return [P.dates[i][0],ui.rvKey,ui.rvModel,ui.rvStage,y,v?v-1:null,!ok?"UNAVAILABLE":!v?"ABSTAIN":v-1===y?"OK":"MISS",
    signal[k],prior[i],ok?a:null,z,valid?100*abs(a-z)/z:null,valid?+(v-1===y&&inside(a,z)):null,x.issue?.[i],x.end?.[i],f,d,valid?abs(d-f):null,valid&&f?100*abs(d-f)/abs(f):null,valid?+(Math.sign(d)===Math.sign(f)&&inside(d,f)):null];
 })]);
}
let sigBase,sigActive,sigRows=[],sigOrdered=[],sigRecords=[];
const sigCols=["Model","OK %","OK","Sesje","Trafiony znak","Znak %","MAE, pp","Mediana, pp","Odch. std, pp","Min, pp","Max, pp","Pokrycie"];
function sigAvailable(i,strict=false){
 const r=sigBase[i];
 return r.ready&&r.canO&&r.canC&&(!strict||r.complete);
}
function sigInit(){
 const x=P.sigma.fit26,truth=floats(x.real);
 sigBase=P.dates.map(([stamp],i)=>{
  const o=truth[4*i],c=truth[4*i+1],po=truth[4*i+2],pc=truth[4*i+3];
  const [canO,canC,complete]=x.masks[i];
  return {i,stamp,o,c,po,pc,canO,canC,complete,ready:finite(o)&&finite(c)};
 });
 ensure(Object.values(P.sigma).every(v=>v.real===x.real&&JSON.stringify(v.masks)===JSON.stringify(x.masks)),"Różne daty oceny zmienności");
 list("sigStage",Object.keys(P.sigma).map(k=>[k,k==="monthly"?"Co miesiąc w 2026 r.":names[k]]),ui.sigStage);
 list("sigModel",x.table.map(r=>[r[0],r[0]]),ui.sigModel);
 list("sigDay",sigBase.map(r=>[r.i,dt(r.stamp)]),ui.sigDay=last(sigBase.filter(r=>sigAvailable(r.i))).i);
 $("sigStage").onchange=e=>{ui.sigStage=e.target.value;sigRefresh()};
 $("sigModel").onchange=e=>{ui.sigModel=e.target.value;sigUpdate()};
 $("sigMask").onchange=e=>{ui.sigMask=e.target.value;sigRefresh()};
 $("sigDay").onchange=e=>{ui.sigDay=+e.target.value;sigDay()};
 $("sigPrev").onclick=()=>{ui.sigDay--;sigDay()};
 $("sigNext").onclick=()=>{ui.sigDay++;sigDay()};
 $("sigPrice").onclick=()=>{
  const id=ui.model.startsWith("RV→")?ui.previous?.model:ui.model;
  ui.previous=null;ui.model=id||"A5";ui.clock="dual";ui.market="cfd";ui.stage=ui.sigStage;ui.tol="m";
  ui.fresh=ui.sigMask==="complete"?"complete":"paired";
  $("tol").value=ui.tol;$("instrument").value=ui.market;
  tab("price");target("pricesCard");
 };
 $("sigSaveRank").onclick=()=>{
  download("Sigma_porownanie_"+ui.sigStage+"_"+ui.sigMask,[[...sigCols,"Błąd % min","Błąd % max","Błąd % śr.","Błąd % mediana","Błąd % odch. std","N błędu %"],
    ...sigOrdered.map(a=>[...a.slice(0,-1),...sigRows[last(a)].relative,sigRows[last(a)].denom])]);
 };
 $("sigSaveDay").onclick=()=>{
  download("Sigma_dni_"+ui.sigStage+"_"+ui.sigModel+"_"+ui.sigMask,[["Sesja","Wydanie dla otwarcia","Wydanie dla zamknięcia","Model","Trening","W próbie","Pełne M1",
    "Prognoza σ Open %","Pomiar σ Open %","Prognoza σ Close %","Pomiar σ Close %","Prognoza zmiany pp","Zmiana pp","Błąd pp","Limit pp","Błąd %","Znak","OK","Wynik"],
    ...sigRecords.map(r=>[r.stamp,P.clocks.open[r.i][0],P.clocks.close[r.i][0],ui.sigModel,ui.sigStage,+r.take,+r.complete,r.a,r.o,r.b,r.c,
    r.f,r.d,r.error,.05*abs(r.f),r.pct,r.valid?+r.direction:null,r.ready?+r.ok:null,r.label])]);
 };
}
function sigObservation(v,j,day){
 const {o,c,i,ready}=day,k=i*v.m+j,a=v.a[k],b=v.b[k],d=c-o,f=b-a;
 const issued=finite(a)&&finite(b),valid=ready&&issued,direction=valid&&Math.sign(d)===Math.sign(f),ok=direction&&inside(d,f);
 const take=ui.sigMask==="observed"?ready:sigAvailable(i,ui.sigMask==="complete");
 const label=!ready?"UNAVAILABLE":!issued?"ABSTAIN":ok?"OK":direction?"DIRECTION_ONLY":"MISS";
 const status=!ready?"Brak pomiaru":!issued?"Brak prognozy":ok?"OK":direction?"Tylko kierunek":"Błędny znak";
 return {...day,a,b,d,f,valid,issued,direction,ok,take,label,status,error:abs(d-f),pct:valid&&f!==0?100*abs(d-f)/abs(f):NaN};
}
function sigRefresh(){
 const source=P.sigma[ui.sigStage];
 sigActive={a:floats(source.opening),b:floats(source.closing),m:source.table.length};
 sigRows=source.table.map((row,j)=>{
  const all=sigBase.map(day=>sigObservation(sigActive,j,day));
  const rows=all.filter(x=>x.take),n=rows.length,valid=rows.filter(x=>x.valid);
  const hits=rows.filter(x=>x.ok).length,side=rows.filter(x=>x.direction).length;
  const err=stats(valid.map(x=>x.error)),relative=stats(valid.map(x=>x.pct));
  const values=[row[0],frac(hits,n),hits,n,side,frac(side,n),err[2],err[3],err[4],err[0],err[1],frac(valid.length,n),j];
  ensure(all.filter(x=>x.ok).length===row[1]&&all.filter(x=>x.valid).length===row[4]&&all.filter(x=>x.direction).length===row[5],"Kontrola Δσ dla "+row[0]);
  return {id:row[0],j,n,valid:valid.length,hits,side,err,relative,values,denom:valid.filter(x=>finite(x.pct)).length};
 });
 $("sigWarning").hidden=ui.sigStage!=="fit26";
 $("sigWarning").textContent="Dopasowanie historyczne. Do uczenia weszły także dostępne pomiary z ocenianego roku.";
 $("sigAux").innerHTML=table(["Model","Open","Znak przy Open","Close","Znak przy Close"],source.aux.map(([id,n,h,m,k])=>tr([esc(id),h+"/"+n,pct(frac(h,n)),k+"/"+m,pct(frac(k,m))])).join(""),"pin");
 const use=sigBase.filter(r=>ui.sigMask==="observed"?r.ready:sigAvailable(r.i,ui.sigMask==="complete"));
 envelope("boundsSigma",sigActive,use,"sigma_"+ui.sigStage,ui.sigMask==="observed");
 ui.sigPage=0;sigUpdate();
}
function sigUpdate(){
 const cur=sigRows.find(r=>r.id===ui.sigModel),j=cur.j;
 const best=sigRows.reduce((a,b)=>a.hits>=b.hits?a:b);
 $("sigModel").value=ui.sigModel;
 $("sigCards").innerHTML=card("Znak i ruch σ ±5%",pct(cur.values[1]),`${cur.hits} z ${cur.n} dni. Cel 75% wymaga ${Math.ceil(.75*cur.n)}.`,true,cur.values[1])+
    card("Sam kierunek",pct(cur.values[5]),`${cur.side} trafień. Pokrycie ${pct(cur.values[11])}.`)+
    card("Średni błąd ruchu",num(cur.err[2],5)+" pp",`Mediana ${num(cur.err[3],5)} pp.`)+
    card(ui.sigStage==="fit26"?"Maksimum na treningu":"Najwyższy wynik po teście",pct(best.values[1]),
      `<button data-sig-index="${best.j}">${esc(best.id)}</button> · ${best.hits}/${best.n}`);
 sigRecords=sigBase.map(d=>sigObservation(sigActive,j,d));
 $("sigName").textContent=ui.sigModel+"  /  Ruch zmienności";
 $("sigLabel").textContent="Poranna godzina kwotowań CFD obejmuje 08:30–09:30 w Nowym Jorku. Końcowa godzina uwzględnia skrócone sesje.";
 $("sigCalendar").innerHTML=months.map((label,j)=>{
  const days=sigRecords.filter(d=>+d.stamp.slice(5,7)===j+1);
  const cells=days.map(r=>{
   const note=dt(r.stamp)+" "+r.status+(r.take?"":" • poza próbą");
   const cls=!r.take||!r.valid?"empty":r.ok?"y":r.direction?"nu":"n";
   return `<button class="day ${cls}" data-sig-day="${r.i}" aria-label="${note}" title="${note}">${Number(r.stamp.slice(-2))}</button>`;
  }).join("");
  return `<span class="month">${label}</span>${cells}${"<span></span>".repeat(23-days.length)}<span class="monthCount">${days.filter(r=>r.take&&r.ok).length}/${days.filter(r=>r.take).length}</span>`;
 }).join("");
 const n=sigRecords.filter(d=>d.ready).length,k=sigRecords.filter(d=>d.valid).length;
 $("sigNote").textContent=`Z ${N} sesji obie zmienności zmierzono w ${n}. W ${k} dostępne były też dwie prognozy. Szare dni możesz otworzyć i sprawdzić przyczynę wyłączenia.`;
 $("sigError").innerHTML=table(["Miara","Min","Max","Średnia","Mediana","Odch. std"],
   tr(["Ruch σ, pp",...cur.err.map(v=>num(v,5))])+tr(["Ruch σ, %",...cur.relative.map(v=>num(v))]),"compact");
 $("sigErrorText").textContent=`Błąd w pp obejmuje ${cur.valid} dni, procentowy ${cur.denom}. Prognoza zerowego ruchu daje nieokreślony iloraz.`;
 const pairs=sigRecords.filter(r=>sigAvailable(r.i,ui.sigMask==="complete"));
 const m=ui.model.startsWith("RV→")?ui.previous?.model:ui.model;
 const id=P.models.findIndex(f=>f[0]===m),base=P.models.findIndex(f=>f[0]==="A5");
 const priceDays=pairs.map(r=>({i:r.i,o:P.dates[r.i][3],c:P.dates[r.i][4]}));
 const q=total(panel("dual",ui.sigStage),id<0?base:id,priceDays,"m");
 const st=pairs.filter(r=>r.direction).length,h=pairs.filter(r=>r.ok).length;
 const naive=pairs.filter(r=>inside(r.d,r.pc-r.po)&&Math.sign(r.d)===Math.sign(r.pc-r.po)).length;
 const tableRow=(measure,k,s,ok,e)=>tr([esc(measure),esc(k),s+"/"+q.n,ok+"/"+q.n,pct(frac(ok,q.n)),e]);
 $("sigPair").innerHTML=table(["Miara","Model","Kierunek","OK","Odsetek","MAE"],
  tableRow("Cena",P.models[q.j][0],q.hit,q.ok,num(q.mae)+" pkt")+
  tableRow("σ",ui.sigModel,st,h,num(stats(pairs.map(r=>r.error))[2],5)+" pp")+
  tableRow("σ","Poprzednie okna",pairs.filter(r=>Math.sign(r.pc-r.po)===Math.sign(r.d)).length,naive,num(stats(pairs.map(r=>abs(r.d-(r.pc-r.po))))[2],5)+" pp"),"compact");
 $("sigMatch").textContent=`Wszystkie trzy wiersze mają ${q.n} tych samych dni, dwie prognozy 24 h i próg 5% ruchu. Wiersz ceny zależy od modelu wybranego w zakładce Ceny. Jednostki i zdarzenia są różne.`;
 $("sigLegend").textContent="Dni OK wymagają poprawnego znaku i błędu do 5% prognozowanej zmiany σ. Rozkład błędu dotyczy zmian w pp.";
 sigDay();sigRanking();
}
function sigDay(){
 const r=sigRecords[ui.sigDay];
 $("sigDay").value=ui.sigDay;
 $("sigPrev").disabled=!ui.sigDay;$("sigNext").disabled=ui.sigDay===N-1;
 document.querySelectorAll("[data-sig-day]").forEach(b=>b.classList.toggle("sel",+b.dataset.sigDay===ui.sigDay));
 $("sigBadge").innerHTML=badge(r);
 $("sigTime").innerHTML="Open "+P.clocks.open[r.i][0]+"<br>Close "+P.clocks.close[r.i][0];
 const cells=table(["Pomiar","Prognoza","Faktycznie"],tr(["σ Open",pct(r.a,5),pct(r.o,5)])+tr(["σ Close",pct(r.b,5),pct(r.c,5)])+
    tr(["Zmiana, pp",num(r.f,6),num(r.d,6)]),"compact");
 const issue=!r.ready?"Brakuje co najmniej jednego odczytu M5 dla zmienności.":
    !r.canO?"Przy wydaniu dla Open zabrakło poprzedniego pomiaru tej godziny.":!r.canC?"Przy wydaniu dla Close poprzedni pomiar końcowej godziny był niedostępny. Przy krótszej sesji termin może wypaść przed poprzednim zamknięciem.":!r.take?"Dzień poza wybraną próbą. Sprawdź filtr kompletności M1.":"Każda godzina obejmuje 12 zwrotów M5. Zmienność bez przeliczenia na rok.";
 $("sigDetailBody").innerHTML=cells+'<div class="info">'+statline("Błąd / limit w pp",num(r.error,6)+" / "+num(.05*abs(r.f),6))+
    statline("Błąd ruchu",pct(r.pct))+statline("W próbie",r.take?"Tak":"Nie")+
    statline("Pełne M1",r.complete?"Tak":"Nie")+'<p class="sm">'+issue+'</p></div>';
}
function sigRanking(){
 sigOrdered=sigRows.map(x=>x.values).sort(sortFn(ui.sigSort,ui.sigRev));
 const rows=paginate("sigPages",sigOrdered,"sigPage").map(r=>tr([`<button data-sig-index="${last(r)}">${esc(r[0])}</button>`,
  pct(r[1]),r[2],r[3],r[4],pct(r[5]),...r.slice(6,11).map(v=>num(v,5)),pct(r[11])],r[0]===ui.sigModel));
 $("sigRank").innerHTML=table(headers(sigCols,ui.sigSort,ui.sigRev,"sigma"),rows.join(""),"pin");
}

function tab(name){
 const old=ui.tab;
 ui.tab=name;
 document.querySelectorAll("[data-tab]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.tab===name));
 $("pricesCard").hidden=!["bridge","price"].includes(name);
 $("rv").hidden=name!=="rv";$("readme").hidden=name!=="method";$("sigma").hidden=name!=="sigma";
 if(name==="sigma")sigRefresh();
 if(name==="rv")risk();
 if(!$("pricesCard").hidden){
  if(name==="bridge"&&old!=="bridge"){
   if(!ui.model.startsWith("RV→"))ui.previous={model:ui.model,clock:ui.clock,stage:ui.stage};
   ui.clock=P.sigma?"dual":"close";ui.model=ui.bridgeModel||"RV→XGB";
  }
  if(name==="price"&&ui.model.startsWith("RV→")){
   ui.bridgeModel=ui.model;Object.assign(ui,ui.previous||{model:"M09",clock:"close",stage:"daily"});
  }
  if(!["price","bridge"].includes(old)||old!==name){$("find").value="";$("filter").value="all"}
  refresh();
 }
}
function setMode(s){ui.stage=s;refresh()}
function target(id){$(id).scrollIntoView({block:"start",behavior:"auto"})}
function fail(err){
 $("loading").hidden=false;
 $("loading").textContent="Nie udało się potwierdzić danych. "+err.message+" Otwórz pobrany plik w aktualnej wersji Edge, Chrome lub Firefox.";
 $("ready").hidden=true;
 console.error(err);
}
function start(){
 N=P.dates.length;K=P.models.length;
 ensure(N&&K&&new Uint8Array(new Uint16Array([1]).buffer)[0]===1,"Niewłaściwy format danych.");
 const easy=P.dates.filter((r,i)=>inside(r[3],P.clocks.open[i][3])&&inside(r[4],P.clocks.open[i][3])).length;
 if(!P.rv.fit26)ui.rvStage="fixed24";
 if(P.sigma){
  $("sigNav").hidden=false;
  if(P.hashes.dual_daily==null){
   const msg=document.createElement("p");
   msg.className="page note warn";
   msg.textContent="Podgląd obejmuje pełny trening oraz dostępne kontrole. Codzienne uczenie dla dwóch terminów ceny trwa. Wyniki wstępne.";
   $("pricesCard").parentElement.prepend(msg);
   document.querySelector("header .pill").textContent="Podgląd offline";
  }
  $("rvSource").textContent="Dla wariantu pełnego pierwsza warstwa obejmuje w 2026 dopasowanie historyczne. Przy codziennej aktualizacji ceny sama zmienność aktualizuje się co miesiąc.";
  sigInit();
 }
 $("flatControl").textContent=`Osiągnięcie 75% wymaga ${Math.ceil(.75*N)} trafień na ${N} sesji. Użycie tej samej ostatniej znanej ceny dla Open i Close dało oba poziomy w granicach ±5% w ${easy} z ${N} sesji. Taka reguła zawsze prognozuje zerowy ruch.`;
 list("instrument",Object.entries(marketLabels),ui.market);
 list("tol",["m","d","r","5","2","1","0.5","0.25","0.1","c","p"].map(k=>[k,criteria[k]]),ui.tol);
 list("fresh",[["all","Wszystkie sesje"],["fresh","Odczyt w chwili decyzji"],["old","Wcześniejszy odczyt"],...(P.sigma?[["paired","Wspólne ze zmiennością"],["complete","Wspólne z pełnym M1 zmienności"]]:[])],ui.fresh);
 $("instrument").onchange=e=>{ui.market=e.target.value;refresh()};
 for(const id of ["stage","clock","tol","fresh"])$(id).onchange=e=>{ui[id]=e.target.value;refresh()};
 $("model").onchange=e=>{ui.model=e.target.value;updateName()};
 $("day").onchange=e=>changeDay(+e.target.value);
 $("prev").onclick=()=>changeDay(logs[logs.findIndex(r=>r.i===ui.day)-1].i);
 $("next").onclick=()=>changeDay(logs[logs.findIndex(r=>r.i===ui.day)+1].i);
 $("moreErrors").onclick=()=>{ui.signed=!ui.signed;errors()};
 $("saveExact").onclick=saveExact;
 $("saveExactDay").onclick=saveExactDay;
 if(P.cash?.verified){
  $("cashSource").hidden=false;
  $("cashSource").textContent=`Dodatkowo dla wszystkich ${N} sesji porównujemy prognozy Close z zamknięciami SPX z Cboe. W ${P.cash.verified} wspólnych sesjach zgodność z FRED jest pełna. Odrzuciliśmy daty spoza kalendarza sesji (${P.cash.excluded.join(", ")||"brak"}). Te ceny nie wchodzą do treningu. W widoku CFD przy obu poziomach ±5% i wszystkich sesjach dostępny jest osobny test zmiany od ceny sprzed 24 godzin.`;
 }
 $("find").oninput=$("family").onchange=$("filter").onchange=()=>{ui.rankPage=0;ranking()};
 $("dayFilter").onchange=()=>{ui.logPage=0;daily()};
 $("downloadModels").onclick=saveRank;
 $("downloadDay").onclick=saveDays;
 $("saveVotes").onclick=saveVotes;
 $("downloadRvDay").onclick=saveRv;
 $("rvCSV").onclick=()=>download("RV_"+ui.rvKey+"_"+ui.rvStage,[[...rvCols.map((k,i)=>i>=3&&i<=6?k+" (ułamek)":k),...(P.sigma?riskPlus:[])],...rvRanking]);
 $("controlCSV").onclick=()=>{
  const z=P.rv[ui.rvStage].I60;
  download("RV_wspolne_"+ui.rvStage,[["Data","Zmiana zmienności (1 = wzrost)","XGB trafienie","R2_BASE trafienie","OPEN_RATIO trafienie","Poprzednia wariancja","Rzeczywista wariancja","Pełne M1",...(z.trio?["XGB RV","XGB OK Δσ","R2_BASE RV","R2_BASE OK Δσ","OPEN_RATIO RV","OPEN_RATIO OK Δσ"]:[])],...z.daily.flatMap((r,i)=>r[5]?[[P.dates[i][0],r[0],r[2],r[3],r[4],r[6],r[7],+r[8],...(z.trioDaily?.[i]||[])]]:[])]);
 };
 $("rvDayPicker").onchange=e=>{ui.rvDay=+e.target.value;risk()};
 $("rvStage").onchange=e=>{ui.rvStage=e.target.value;ui.rvPage=0;risk()};
 $("rvHorizon").onchange=e=>{ui.rvKey=e.target.value;ui.rvDay=-1;ui.rvPage=0;risk()};
 $("rvModel").onchange=e=>{ui.rvModel=e.target.value;risk()};
 document.addEventListener("click",e=>{
  const b=e.target.closest("button");if(!b||b.disabled)return;
  const d=b.dataset;
  if(d.tab)tab(d.tab);
  else if(d.plot){ui.plot=d.plot;renderChart()}
  else if(d.period)setMode(d.period);
  else if(d.vol){ui.rvModel=d.vol;risk();target("rv")}
  else if(d.sigIndex!=null){ui.sigModel=sigRows[+d.sigIndex].id;sigUpdate();target("sigma")}
  else if(d.sigDay!=null){ui.sigDay=+d.sigDay;sigDay()}
  else if(d.day!=null)changeDay(+d.day);
  else if(d.focusday!=null){changeDay(+d.focusday);target("detail")}
  else if(d.index!=null){ui.model=getModel(+d.index);updateName();target("selector")}
  else if(d.order!=null){
   const f=+d.order;
   if(d.owner==="sigma"){ui.sigRev=ui.sigSort===f?!ui.sigRev:f>0&&f<6;ui.sigSort=f;ui.sigPage=0;sigRanking()}
   else if(d.owner==="rv"){ui.rvRev=ui.rvSort===f?!ui.rvRev:f>0&&![7,8,9].includes(f);ui.rvSort=f;ui.rvPage=0;risk()}
   else{ui.reverse=ui.sort===f?!ui.reverse:f>=2&&![8,9,10,12].includes(f);ui.sort=f;ui.rankPage=0;ranking()}
  }else if(d.page!=null){
   ui[d.list]=+d.page;
   if(d.list==="rankPage")ranking();else if(d.list==="rvPage")risk();else if(d.list==="sigPage")sigRanking();else daily();
  }
 });
 let timer;
 window.addEventListener("resize",()=>{clearTimeout(timer);timer=setTimeout(()=>{if(ui.plot!=="calendar"&&!$("pricesCard").hidden)renderChart()},100)});
 $("loading").hidden=true;$("ready").hidden=false;refresh();
}
window.addEventListener("error",event=>{if(event.error)fail(event.error)});
(async()=>{
 try{
  ensure("DecompressionStream" in globalThis,"Przeglądarka nie obsługuje lokalnego odczytu gzip.");
  const chunks=raw($("payload").textContent.trim());$("payload").remove();
  const stream=new Blob([chunks]).stream().pipeThrough(new DecompressionStream("gzip"));
  P=await new Response(stream).json();start();
 }catch(err){fail(err)}
})();
