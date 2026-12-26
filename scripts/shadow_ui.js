"use strict";
(() => {
const $ = id => document.getElementById(id);
const raw = JSON.parse($("shadow").textContent);
const unpack = t => t ? t.values.map(row=>Object.fromEntries(t.columns.map((key,i)=>[key,row[i]]))) : [];
const {days,prices,risks,daily,paired,quarterly,risk_pairs,archive,uncertainty} =
 Object.fromEntries(["days","prices","risks","daily","paired","quarterly","risk_pairs","archive","uncertainty"].map(k=>[k,unpack(raw[k])]));
const {journal,status:S,proof:P} = raw;
const entries = journal.slice(1), jobs = entries.map(e=>e.data);
const shortDates = ["sty","lut","mar","kwi","maj","cze","lip","sie","wrz","paź","lis","gru"];
const priceNames = ["F6","ST19_1_0","ST13_2_1","A5"];
const controls = ["WITHOUT_XGB","UP_MEDIAN63","LAST_PER_ISSUE"];
const lateNames = ["F6_UPDATE","WITHOUT_XGB_UPDATE","MARK_1030"];
const rnames = ["XGB","R2_BASE","OPEN_RATIO"];
const names = {WITHOUT_XGB:"F6 bez XGB",UP_MEDIAN63:"Wzrost · mediana 63",LAST_PER_ISSUE:"Ostatnia cena",F6_UPDATE:"F6 · 10:30",WITHOUT_XGB_UPDATE:"F6 · 10:30 bez XGB",MARK_1030:"Kurs o 10:30",FROZEN_F6:"F6 · 24 h",FROZEN_ST19:"ST19 · 24 h"};
const titles = {F6:"Model łączony",ST19_1_0:"Kierunek ceny",ST13_2_1:"Poziomy ceny",A5:"Punkt odniesienia",XGB:"XGBoost",R2_BASE:"Regresja RV",OPEN_RATIO:"Reguła otwarcia"};
const tabs = {shadow:"SHADOW",price:"F6 i ceny",rv:"Zmienność",day:"Dzień po dniu",archive:"Ranking "+archive.length.toLocaleString("pl-PL",{useGrouping:true}),method:"Metoda i audyt"};
const clockNames = {OPEN24:"Otwarcie −24 h",CLOSE24:"Zamknięcie −24 h",I60:"Po pierwszej godzinie",HOUR_RESULT:"Odczyt zmienności",DAY_RESULT:"Zamknięcie sesji"};
const reason = {MISSING_I60_INPUT:"Brak kompletu danych I60",MISSING_EOD:"Brak danych końca dnia",MISSING_ST19_PAIR:"Brak pary ST19",INSUFFICIENT_RV_INPUTS:"Brak danych RV",INCOMPLETE_FIRST_HOUR:"Niepełna pierwsza godzina",STALE_QUOTE:"Brak aktualnej świecy",CLOSED_LAST_ONLY:"Ostatnia obserwacja przed przerwą",OBSERVED:"Świeca z terminu prognozy",MISSED_DEADLINE:"Upłynął termin zapisu",SPREAD_VETO:"Przekroczony spread",UNISSUED_I60_INPUT:"Brak wcześniejszej prognozy I60",XGB_HISTORY_MISMATCH:"Rozbieżność XGB",UNAVAILABLE:"Brak danych",NO_DIRECTION_OR_OPEN:"Brak kierunku lub otwarcia"};
const ui = {tab:"shadow", zone:"Europe/Warsaw",priceScope:"matched",focus:"F6",stat:"mae",rvScope:"common",day:days.length-1,filter:"all",model:"F6", sort:"mae",order:1,search:"",page:0,logPage:0,show:"chronology", pageSize:20};
const finite = Number.isFinite;
const nf = Array.from({length:7},(_,i)=>new Intl.NumberFormat("pl-PL",{minimumFractionDigits:i,maximumFractionDigits:i,useGrouping:true}));
const num = (x,k=2)=> finite(x)?nf[k].format(x):"N/A";
const pct = (v,k=2)=>finite(v)?num(v,k)+"%":"N/A";
const frac = (a,b)=> (finite(a)&&b>0)?100*a/b:null;
const sgn = (x,k=2)=>finite(x)?(x>0?"+":"")+num(x,k):"N/A";
const tone = x=>!finite(x)||x===0?"muted":x>0?"up":"down";
const dir = x=>!finite(x)?"N/A":x===0?"Bez zmian":x>0?"Wzrost":"Spadek";
const esc = v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const txt = k=>esc(names[k]||k);
const dayOf = d=>d?d.slice(8,10)+"."+d.slice(5,7)+"."+d.slice(0,4):"N/A";
const time = (d,seconds=false)=>d?new Intl.DateTimeFormat("pl-PL",{timeZone:ui.zone,day:"2-digit",month:"2-digit",year:"numeric",hour:"2-digit",minute:"2-digit",...(seconds?{second:"2-digit"}:{})}).format(new Date(d)).replace(","," ·"):"N/A";
const zone = ()=>({"Europe/Warsaw":"Warszawa","America/New_York":"Nowy Jork",UTC:"UTC"}[ui.zone]);
const age = mins=>finite(mins)?(mins<60?mins+" min":Math.floor(mins/60)+" h "+(mins%60)+" min"):"N/A";
const badge = (t,cls="")=>`<span class="pill ${cls}">${t}</span>`;
const kpi = (k,v,s,cls="")=>`<div class="kpi ${cls}"><span class="cap">${k}</span><b class="big">${v}</b><span class="sub">${s}</span></div>`;
const key = (label,color)=>`<span><i class="key" style="--sw:${color}"></i>${label}</span>`;
const kv = (k,v)=>`<div class="kv"><span>${k}</span><b>${v}</b></div>`;
const alertBox = (s,warn=false)=>`<aside class="alert ${warn?"warn":""}"><span class="symbol" aria-hidden="true">${warn?"!":"i"}</span><p>${s}</p></aside>`;
const intro = (top,title,sub,buttons="")=>`<div class="intro line between"><div><div class="eyebrow">${top}</div><h1>${title}</h1><p>${sub}</p></div>${buttons}</div>`;
const head = (title,sub="",extra="")=>`<div class="cardhead"><div><h2>${title}</h2>${sub?`<p>${sub}</p>`:""}</div>${extra}</div>`;
const btn = (label,action,cls="")=>`<button class="${cls}" data-action="${esc(action)}">${label}</button>`;
const select = (id,name,values,value)=>`<label><span class="cap">${name}</span><select id="${id}">${values.map(([k,t])=>`<option value="${esc(k)}" ${value===k?"selected":""}>${esc(t)}</option>`).join("")}</select></label>`;
const seg = (id,values,current)=>`<div class="seg">${values.map(([k,t])=>btn(t,id+"="+k,current===k?"sel":"")).join("")}</div>`;
const table = (heads,lines,cls="")=>`<div class="scroller"><table class="${cls}"><thead><tr>${heads.map(h=>`<th>${h}</th>`).join("")}</tr></thead><tbody>${lines.join("")}</tbody></table></div>`;
const tr = (values,cls="")=>`<tr class="${cls}">${values.map(v=>`<td>${v}</td>`).join("")}</tr>`;
const deltaText = x=>`<b class="${tone(x)}">${sgn(x)}</b>`;
const meter = v=>finite(v)?`<span class="bar" aria-hidden="true"><i style="width:${Math.min(100,Math.max(0,v))}%"></i></span>${pct(v)}`:"N/A";
const csv = (id,label="Pobierz CSV")=>btn(label,"csv="+id,"mini");
const role = name=>`${txt(name)}<span class="sm">${titles[name]||""}</span>`;
const eventFor = (day,kind)=>entries.find(e=>e.data.date===day && e.data.kind===kind);
const pending = (day,kind)=>S.next.find(z=>z.day===day && z.kind===kind);
const availableDays = [...new Set([...jobs.map(e=>e.date),...S.next.map(r=>r.day)])].sort();
const activeDay = ()=>ui.liveDay||availableDays.find(d=>!eventFor(d,"DAY_RESULT")&&S.next.some(p=>p.day===d))||availableDays.at(-1);
const mainRow = (model="F6",scope="matched")=>prices.find(r=>r.model===model&&r.scope===scope);
const dailyByModel = Object.fromEntries([...new Set(daily.map(r=>r.model))].map(k=>[k,daily.filter(z=>z.model===k)]));
const dayIndex = new Map(days.map((d,i)=>[d.date,i]));
const catalogRow = archive.find(r=>r.model==="F6");
const countBetter = k=>archive.filter(r=>r.complete&&(r[k]-catalogRow[k])*(["sign","green"].includes(k)?1:-1)>1e-8).length;
const csvTables = {};
function csvFile(file,rows){
 if(!rows?.length){notice("Brak obserwacji do eksportu");return;}
 const keys=Object.keys(rows[0]);
 const cell = item=>{
  if(item==null)return "";
  let s=typeof item==="number"?String(item).replace(".",","):String(item);
  if(typeof item==="string"&&/^[=+@\-\t\r]/.test(s))s="'"+s;
  return '"'+s.replaceAll('"','""')+'"';
 };
 const content=[keys.map(cell).join(";"),...rows.map(r=>keys.map(k=>cell(r[k])).join(";"))].join("\r\n");
 const link=document.createElement("a"),uri=URL.createObjectURL(new Blob(["\ufeff"+content+"\r\n"],{type:"text/csv;charset=utf-8"}));
 link.href=uri; link.download="AF_"+file+".csv"; document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(uri),1500);
}
function notice(msg){$("notice").textContent=msg;$("notice").hidden=false;setTimeout(()=>$("notice").hidden=true,2500);}
function hit(r){
 if(!r?.valid)return badge("Brak prognozy");
 return r.green?badge("OK","up"):r.correct?badge("Tylko kierunek","blue"):badge("Błędny znak","down");
}
function describe(pred){
 if(!pred)return badge("Oczekuje");
 if(pred.status!=="FORECAST")return badge(esc(reason[pred.reason]||pred.reason),"warn");
 return num(pred.value);
}
function ledgerTable(){
 const rows=[];
 for(const item of entries){
  const e=item.data;
  const lag=(Date.parse(item.posted)-Date.parse(e.due))/1000;
  rows.push({date:e.date,kind:e.kind,scheduled_utc:e.due,posted_utc:item.posted,lag_seconds:lag,last_bar_end_utc:e.last_input,quality:e.quality,Record:e.state,hash:item.hash,prepared_at_utc:e.prepared_at,commitment:e.commitment,source:e.source,target_utc:e.target,calculated_at_utc:e.calculated_at,input_age_minutes:e.age_minutes,available_utc:e.available});
 }
 csvTables.events=rows;
 return `<section class="card">${head("Dziennik SHADOW", "Terminy i czas faktycznego zapisu · "+zone()+". Wiersze historyczne są wyłączone.",csv("events"))}
 ${rows.length?table(["Sesja","Etap","Termin","Zapis","Opóźnienie","Ostatnia świeca","Stan"],rows.slice().reverse().map(r=>tr([dayOf(r.date),clockNames[r.kind],time(r.scheduled_utc),time(r.posted_utc,true),num(r.lag_seconds,3)+" s",time(r.last_bar_end_utc),r.Record==="ISSUED"?badge("Zapisano","up"):badge(esc(r.Record),r.Record==="BLOCKED"?"warn":"")]))):'<div class="empty">Dziennik uruchomiony. Brak wystawionych prognoz do rozliczenia.</div>'}
 <p class="footnote">Uruchomienie dziennika ${time(S.start,true)}. Zapis po terminie ujawniamy w sekundach. Prognoza wyliczona wcześniej pozostaje zamrożona tylko przy zgodnej wersji danych. Przekroczenie 90 sekund blokuje wydanie.</p></section>`;
}
function timeline(day){
 let selected=false;
 return ["OPEN24","CLOSE24","I60","HOUR_RESULT","DAY_RESULT"].map((k,i)=>{
  const post=eventFor(day,k), wait=pending(day,k);
  let title=clockNames[k], state="Poza bieżącym oknem",cls="",at=post?.data.due||wait?.due;
  if(post){cls=post.data.state==="BLOCKED"?"":"done";state=post.data.state==="ISSUED"?"Zapisano":post.data.state==="OBSERVED"?"Rozliczono":"Niedostępne";}
  else if(wait){state=wait.state==="PREPARED"?"Przygotowano":wait.state==="WAITING_FOR_DATA"?"Czeka na dane":"Oczekuje";if(!selected){cls="current";selected=true;}}
  return `<div class="step ${cls}"><span class="badge">${cls==="done"?"✓":i+1}</span><div><h3>${title}</h3><p>${time(at)}<br>${state}</p></div></div>`;
 }).join("");
}
function forwardTable(day){
 const results=jobs.filter(e=>e.kind==="DAY_RESULT"||e.kind==="HOUR_RESULT");
 const current=results.filter(k=>k.date===day);
 const scored=[];
 for(const mark of results){
  for(const [name,r] of Object.entries(mark.results||{})){
   const k=rnames.includes(name)?"I60":name==="F6_UPDATE"?"I60":"CLOSE24";
   const id=name==="F6_UPDATE"?"F6":name;
   const start=eventFor(mark.date,k),pred=start?.data.predictions?.[id];
   scored.push({date:mark.date,model:name,type:rnames.includes(id)?"RV":name==="F6_UPDATE"?"UPDATE":"PRICE",
    scheduled_utc:start?.data.due,posted_utc:start?.posted,actual:mark.actual,forecast:rnames.includes(id)?pred?.value:pred?.delta,
    correct:r.correct?1:0,green:r.green,error:r.error,complete:mark.complete});
  }
 }
 csvTables.rozliczenia=scored;
 const all=[...priceNames,"F6_UPDATE",...rnames].map(name=>{
  const rows=scored.filter(x=>x.model===name),n=rows.length;
  const ok=rows.filter(x=>x.correct).length,price=!rnames.includes(name);
  return tr([txt(name),price?(name==="F6_UPDATE"?"Cena · 10:30 ET":"Cena · 24 h"):"Zmiana RV",n,n?ok+" / "+n+" · "+pct(frac(ok,n)):"N/A",
    n&&price?pct(frac(rows.filter(x=>x.green===1).length,n)):"N/A",n&&price?num(rows.reduce((a,x)=>a+x.error,0)/n):"N/A"]);
 });
 const frames=current.map(k=>k.kind==="DAY_RESULT"&&finite(k.actual)?
   kv("Ruch w sesji "+dayOf(day),sgn(k.actual)+" pkt"):k.kind==="HOUR_RESULT"&&finite(k.actual)?
     kv("RV drugiej godziny "+dayOf(day),num(k.actual,5)+" %²"):"").join("");
 const same=scored.filter(r=>r.date===day);
 return `<section class="card">${head("Wyniki SHADOW","Tylko prognozy zapisane przed zdarzeniem i później rozliczone z par BID/ASK.",scored.length?csv("rozliczenia"):badge("Brak rozliczeń"))}
 ${frames}
 ${same.length?table(["Model · "+dayOf(day),"Prognoza","Pomiar","Kierunek","Oba warunki"],same.map(x=>tr([txt(x.model),num(x.forecast,x.type==="RV"?5:3),num(x.actual,x.type==="RV"?5:3),x.correct?"Trafiony":"Błędny",x.type==="RV"?"N/A":x.green?"OK":"Nie"]))):""}
 ${scored.length?`<h3 class="mt mb">Cały okres SHADOW</h3>${table(["Model","Cel","Dni","Kierunek","OK","MAE zmiany"],all)}`:'<div class="empty">Trafność pozostaje niedostępna do czasu zaobserwowania celu. Brak wyniku nie jest błędem prognozy.</div>'}</section>`;
}
function overview(){
 const day=activeDay(), op=eventFor(day,"OPEN24")?.data, cl=eventFor(day,"CLOSE24")?.data, rv=eventFor(day,"I60")?.data;
 const q=cl||op, older=[op,cl].some(x=>x?.quality==="CLOSED_LAST_ONLY")||(!q&&S.market==="CLOSED");
 const f=cl?.predictions.F6, score=mainRow(), st=mainRow("ST19_1_0"), x=risks.find(t=>t.id==="XGB"&&t.scope==="common");
 const historical=S.source==="VERIFIED_ARCHIVE";
 const late=rv?.predictions.F6;
 const output=priceNames.map(k=>{
  const a=op?.predictions[k],b=cl?.predictions[k],d=b?.delta;
  return tr([role(k),describe(a),describe(b),deltaText(d),finite(d)?badge(dir(d),tone(d)):"N/A"],k==="F6"?"highlight":"");
 });
 const volRows=rnames.map(k=>{
  const p=rv?.predictions[k],has=p?.status==="FORECAST";
  return tr([role(k),has?num(p.value,5):describe(p),has?badge(dir(p.direction),tone(p.direction)):"N/A",has&&finite(p.prob_up)?pct(100*p.prob_up):"N/A"]);
 });
 const frozen=cl?.prepared_at&&op?.prepared_at;
 const targets = priceNames.map(k=>({day,model:k,issue_open:op?.due,issue_close:cl?.due,open:op?.predictions[k].value,close:cl?.predictions[k].value,
  delta:cl?.predictions[k].delta,open_posted:eventFor(day,"OPEN24")?.posted,close_posted:eventFor(day,"CLOSE24")?.posted,
  source_open:op?.last_input,source_close:cl?.last_input,open_status:op?.predictions[k].reason||op?.predictions[k].status,close_status:cl?.predictions[k].reason||cl?.predictions[k].status,
  target_open:op?.target,target_close:cl?.target,open_quality:op?.quality,close_quality:cl?.quality,
  lower_delta:finite(cl?.predictions[k].delta)?cl.predictions[k].delta-.05*Math.abs(cl.predictions[k].delta):null,
  upper_delta:finite(cl?.predictions[k].delta)?cl.predictions[k].delta+.05*Math.abs(cl.predictions[k].delta):null}));
 csvTables.prognozy=targets;
 if(rv)csvTables.prognozy_rv=[...rnames,"F6"].map(k=>{
  const p=rv.predictions[k];
  return {day,model:k==="F6"?"F6_UPDATE":k,issue:rv.due,posted:eventFor(day,"I60").posted,source:rv.last_input,status:p.status,reason:p.reason,
   quantity:k==="F6"?"CLOSE":"RV",value:p.value,direction:p.direction,p_rv_up:p.prob_up,first_rv:rv.first_rv,previous_rv:rv.previous,first_mark:rv.first_mark};
 });
 const split=older?"closure":"fresh",slice=mainRow("F6",split);
 const splitLabel=older?"Co najmniej jeden termin przypadał w czasie przerwy w notowaniach.":"W obu terminach znaliśmy cenę z zamkniętej minuty.";
 const comparable=op?.state==="ISSUED"&&cl?.state==="ISSUED"&&slice;
 const phase=S.run==="SNAPSHOT"?"Migawka SHADOW":S.run==="STOPPED"?"Proces zatrzymany":"Stan procesu przy zapisie";
 const barsInfo=historical?"Archiwum · brak strumienia":S.quality==="STALE_QUOTE"?"Stare dane M1":"Plik JForex";
 const received=Object.values(S.history.models).filter(v=>v.issued>0).length;
 return `<div class="stack">
 <section class="mast"><div><div class="eyebrow"><span class="dot"></span> SHADOW &nbsp; / &nbsp; Sesja ${dayOf(day)}</div>
 <h1>US500 · prognozy sesji</h1>
 <p>${S.market==="CLOSED"?"W chwili zapisu sesja USA była zamknięta.":"W chwili zapisu trwała sesja USA."} ${historical?"Ostatni odczyt pochodzi z archiwum Dukascopy. Brak potwierdzonego strumienia M1.":"Odczyt z lokalnego pliku JForex. Stan świecy " +esc(S.quality)+"."}</p>
 <div class="line mt">${badge("6 modeli + F6")}${badge("NO_TRADE")}${badge("0 zleceń")}${badge("Stan na "+time(S.asof),"warn")}</div></div>
 <div class="mastStat"><div><small>Ostatni MID CFD · pkt</small><b>${num(S.last_mid,3)}</b><small>${time(S.last_input)}<br>Koniec świecy M1 · ${zone()}</small></div>
 <div><small>VIX · zamknięcie</small><b>${num(S.eod_vix)}</b><small>${dayOf(S.cboe_asof)}<br>Cboe · dane dzienne</small></div></div></section>
 <div class="split">
 <div class="stack">
 <section class="card">${head("Kierunek i poziom ceny","Dwie prognozy wystawiane osobno, 24 h przed każdym punktem.",op||cl?csv("prognozy"):badge("Czeka na termin","blue"))}
 ${table(["Model","Otwarcie","Zamknięcie","Zmiana · pkt","Kierunek"],output)}
 ${finite(f?.delta)?`<div class="mt">${alertBox(`<b>F6 · warunek OK</b> &nbsp; Od otwarcia do zamknięcia zmiana musi wynieść od <b>${sgn(f.delta-.05*Math.abs(f.delta))}</b> do <b>${sgn(f.delta+.05*Math.abs(f.delta))} pkt</b>. Tolerancja ±5% dotyczy prognozowanej zmiany. Granice służą wyłącznie do oceny trafności.`)}</div>`:""}
 <p class="footnote">${older?"Podczas przerwy używamy ostatniego zaobserwowanego stanu. Brak bieżącej ceny transakcyjnej. ":""}${q?`Wiek danych w chwili prognozy otwarcia <b>${age(op?.age_minutes)}</b> i zamknięcia <b>${age(cl?.age_minutes)}</b>. `:""}${frozen?"Oba obliczenia zostały zamrożone przed terminem.":""} ${f?.i60_at?"F6 użył XGB z "+time(f.i60_at)+" ("+(f.i60_source==="ARCHIVE"?"odtworzenie historyczne":"SHADOW")+").":""} Wyłącznie obserwacja.</p>
 </section>
 <section class="card">${head("Zmienność w drugiej godzinie","Realizowana wariancja 10:30–11:30 w Nowym Jorku względem poprzedniej sesji.",rv?csv("prognozy_rv"):badge("Czeka na 60 minut","blue"))}
 ${table(["Model","Prognoza RV","Zmiana RV","P(wzrostu RV)"],volRows)}
 <p class="footnote">${finite(late?.value)?"Aktualizacja F6 o 10:30 ET · prognoza zamknięcia "+num(late.value)+" pkt.":rv?"Aktualizacja F6 niedostępna.":"Nowa prognoza wymaga pierwszych 60 zamkniętych minut BID/ASK."} Kierunek RV nie określa kierunku ceny.</p></section>
 </div>
 <section class="card">${head("Harmonogram",zone()+" · terminy dla sesji",select("liveDay","Sesja SHADOW",availableDays.map(d=>[d,dayOf(d)]),day))}
 <div class="steps">${timeline(day)}</div>
 <div class="rule"></div>${kv("Źródło M1",barsInfo)+kv("Modele z prognozą SHADOW",received+" / "+Object.keys(S.history.models).length)+kv("Zlecenia", "0") + kv("Ryzyko pozycji","0 PLN")+kv("Rozliczone etapy",num(S.history.scored,0))}
 <p class="footnote">${phase} · ${time(S.asof,true)}. Aby zobaczyć nowe wpisy na Windows, odśwież lokalny plik stan/SHADOW.html po każdym terminie prognozy.</p>
 </section></div>
 <section class="card">${head("Jak wypadł F6 w historii?", "Badanie retrospektywne 2026 · osobno od dziennika SHADOW.",`<div class="line">${btn("Ostatnia sesja","pick="+(days.length-1))}${btn("Porównaj modele →","tab=price","btn")}</div>`)}
 <div class="tiles">${kpi("F6 · trafiony kierunek",pct(score.sign_pct),score.sign+" / "+score.n+" wspólnych dni","dark")}
 ${kpi("F6 · kierunek i ±5%",pct(score.green_pct),score.green+" / "+score.n+" · "+pct(score.green_all_pct)+" wszystkich sesji")}
 ${kpi("F6 · błąd wielkości",num(score.size_mae)+" pkt","ST19 · "+num(st.size_mae)+" pkt")}
 ${kpi("XGB · kierunek RV",pct(x.pct),x.hits+" / "+x.n+" · zmienność")}</div>
 ${comparable?`<div class="mt">${alertBox(`<b>Podobna dostępność danych w historii</b> &nbsp; ${splitLabel} W grupie ${slice.n} sesji F6 trafił kierunek ${slice.sign} razy, a oba warunki spełnił ${slice.green} razy. To opis grupy, bez przypisywania prawdopodobieństwa nowej sesji. ${btn("Zobacz te dni →","split="+split,"plain tablelink")}`)}</div>`:""}
 <p class="footnote"><b>Wniosek</b> &nbsp; Względem ST19 błąd wielkości F6 zmienił się o <b>${sgn(score.size_mae-st.size_mae)} pkt</b>, a liczba dni OK o <b>${sgn(score.green-st.green,0)}</b>. ${paired[2].passed?"Test wykazał niższy błąd po dodaniu XGB.":"Test nie wykazał przewagi po dodaniu XGB."} Model pozostaje w SHADOW.</p>
 </section>
 ${forwardTable(day)}
 ${ledgerTable()}</div>`;
}

let chart=null;
const chartShell = (series,unit,precision=2)=>{
 chart={series,unit,precision};
 return `<div class="legend mb">${series.map(s=>key(esc(s.name),s.color)).join("")}</div><div class="spark" id="chart"><div id="canvas"></div><div class="info" id="tip"></div></div>`;
};
function plot(){
 if(!chart||!$("canvas"))return;
 const {series,unit,precision}=chart;
 const w=Math.max(254,Math.floor($("canvas").clientWidth)),h=w<560?195:245;
 const l=precision>3?62:46,r=11,t=13,b=29;
 const vals=series.flatMap(s=>s.values.filter(finite));
 if(!vals.length){$("canvas").textContent="Brak wspólnych punktów";return;}
 const min=Math.min(...vals,0),max=Math.max(...vals,0),range=max-min||1;
 const step=10**Math.floor(Math.log10(range/4));
 const gap=[1,2,2.5,5,10].find(f=>range/(step*f)<=5)*step;
 const low=Math.floor(min/gap)*gap, high=Math.ceil(max/gap)*gap||((low===0)?gap:0);
 const x=i=>l+(w-l-r)*i/(days.length-1),y=v=>t+(h-b-t)*(high-v)/(high-low);
 let svg=`<svg id="trend" viewBox="0 0 ${w} ${h}" role="img" aria-label="Historia dzienna. ${esc(unit)}" tabindex="0" style="cursor:crosshair">`;
 for(let p=low;p<=high+gap*.1;p+=gap){
  svg+=`<path d="M${l} ${y(p)}H${w-r}" stroke="${Math.abs(p)<1e-8?"#8ca9a6":"#e0e9e6"}" stroke-width="1"/><text x="${l-9}" y="${y(p)+4}" fill="#536b71" text-anchor="end" font-size="11">${num(p,gap>=1?0:gap>=.1?1:3)}</text>`;
 }
 const mark=new Set();
 days.forEach((d,i)=>{const month=+d.date.slice(5,7)-1;if(mark.has(month))return;mark.add(month);
 if(w<540&&month%3!==0)return;
 svg+=`<text x="${x(i)}" y="${h-6}" text-anchor="middle" fill="#536b71" font-size="11">${shortDates[month]}</text>`;
 });
 for(const s of series){
  let path="",start=true,points="";
  s.values.forEach((v,i)=>{
   if(!finite(v)){start=true;return;}
   const a=x(i).toFixed(2),c=y(v).toFixed(2);
   path+=(start?"M":"L")+a+" "+c;
   start=false;
   points+=`<circle cx="${a}" cy="${c}" r="1.5" fill="${s.color}"/>`;
  });
  svg+=`<path fill="none" stroke="${s.color}" stroke-width="${s.width||1.7}" stroke-linejoin="round" stroke-linecap="round" d="${path}"/>${points}`;
 }
 svg+=' <g id="cursor"></g></svg>';
 $("canvas").innerHTML=svg;
 let current=days.length-1;
 function show(i){
  current=Math.max(0,Math.min(i,days.length-1));
  const gx=x(current);
  $("cursor").innerHTML=`<path d="M${gx} ${t}V${h-b}" stroke="#3b5f62" stroke-dasharray="3 4"/>`+series.map(s=>finite(s.values[current])?`<circle cx="${gx}" cy="${y(s.values[current])}" r="4" fill="${s.color}" stroke="white" stroke-width="1.7"/>`:"").join("");
  $("tip").innerHTML=`<b>${dayOf(days[current].date)}</b>`+series.map(s=>key(esc(s.name)+" &nbsp; <b>"+num(s.values[current],precision)+(finite(s.values[current])?" "+unit:"")+"</b>",s.color)).join("")+btn("Wybierz dzień →","pick="+current,"ghost right");
 }
 function near(el){const rect=$("trend").getBoundingClientRect();return Math.round(((el.clientX-rect.left)*w/rect.width-l)/(w-l-r)*(days.length-1));}
 $("trend").onpointermove=e=>show(near(e));
 $("trend").onclick=e=>{show(near(e));};
 $("trend").onkeydown=e=>{if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();show(current+(e.key==="ArrowRight"?1:-1));}if(e.key==="Enter")chooseDay(current);};
 while(current>0&&!series[0].values.slice(current,current+1).some(finite))current--;
 show(current);
}
const scopes=[["matched","Wspólne dni F6"],["available","Dni każdego modelu"],["fresh","Obie świece z terminu"],["closure","Przerwa przy co najmniej jednej cenie"],["SPX","S&P 500 · SPX"],["SPX_clean","S&P 500 · SPX po kontroli"],["at_1030","Aktualizacja o 10:30 ET"],["same_late","Oba terminy na wspólnych dniach"]];
function priceDetails(model,scope){
 const arr=dailyByModel[model];
 if(!arr)return [];
 return arr.map((r,i)=>{
  const d=days[i],f=dailyByModel.F6[i],late=dailyByModel.F6_UPDATE[i];
  let use=r.valid;
  if(["matched","fresh","closure","SPX","SPX_clean","same_late"].includes(scope))use=use&&f.valid;
  if(["at_1030","same_late"].includes(scope))use=use&&late.valid;
  if(scope==="fresh")use=use&&r.fresh;
  if(scope==="closure")use=use&&!r.fresh;
  if(scope.startsWith("SPX"))use=use&&(scope==="SPX_clean"?d.clean:d.spx_available);
  const target=scope.startsWith("SPX")?d.spx_c-d.spx_o:r.actual;
  return {date:r.date,valid:use,actual:use?target:null,forecast:use?r.forecast:null,closing:use?r.closing:null,
     error:use?Math.abs(r.forecast-target):null,size:use?Math.abs(Math.abs(r.forecast)-Math.abs(target)):null};
 });
}
function pricesView(){
 const scope=ui.priceScope, update=["at_1030","same_late"].includes(scope),cash=scope.startsWith("SPX");
 const group=prices.filter(z=>z.clock===(update?"UPDATE":"D24")&&z.scope===(scope==="same_late"?"matched":scope));
 if(!group.some(z=>z.model===ui.focus))ui.focus=group[0].model;
 const f=group.find(z=>z.model===ui.focus);
 csvTables.ceny=group;
 const details=priceDetails(ui.focus,scope);
 const note=update?"Znamy cenę otwarcia i pierwszą godzinę. Aktualizacja F6 zachowuje wcześniejszy kierunek. Reguła kursu o 10:30 zakłada zamknięcie na tym poziomie.":cash?"Ruch indeksu kasowego z przesłanych danych SPX porównuję z prognozą CFD. Ceny SPX nie wchodzą do treningu. To odrębna kontrola instrumentu.":"Kierunek wynika ze znaku prognozowanego zamknięcia minus prognozowane otwarcie. Każdy punkt ma osobny termin wystawienia.";
 const tableRows=group.map(r=>tr([btn(txt(r.model),"focus="+r.model,"plain tablelink"),num(r.n,0),pct(r.coverage,1),num(r.sign,0)+" · "+pct(r.sign_pct),pct(r.balanced_pct),num(r.mcc,3),num(r.green,0)+" · "+pct(r.green_pct),num(r.mae),num(r.size_mae),num(r.close_mae)],r.model===f.model?"highlight":""));
 const items=details.map(r=>r.valid?r.forecast:null);
 const series=[{name:cash?"SPX":"Ruch CFD",color:"#92a5ad",values:details.map(r=>r.actual),width:1.55},{name:names[ui.focus]||ui.focus,color:"#00705e",values:items,width:1.9}];
 const card=ui.show==="chronology"?chartShell(series,"pkt"):chartShell([{name:"Błąd zmiany",color:"#ad6330",values:details.map(r=>r.error)},{name:"Błąd wielkości",color:"#00705e",values:details.map(r=>r.size)}],"pkt");
 const extra=scope==="available"?"Różna liczba dni. Ranking wymaga wspólnych dat.":scope==="same_late"?"Prognozy wystawione w różnych godzinach, ocenione na tym samym zbiorze.":scope==="at_1030"?"Pełny ruch od otwarcia do zamknięcia prognozowany po pierwszych 60 minutach.":"Dni bez prognozy F6 są wykluczone z porównania parami.";
 let result="";
 if(!update&&!cash){
  const a=group.find(r=>r.model==="F6"),b=group.find(r=>r.model==="ST19_1_0"),c=group.find(r=>r.model==="WITHOUT_XGB");
  result=`<section class="card">${head("Co zmienia F6?", "Wielkość ruchu pomija znak. Błąd zmiany uwzględnia również pomyłki kierunku.",btn("Testy niepewności →","tab=method","ghost"))}
  <div class="two"><div>${[a,b,c].map(r=>kv(txt(r.model)+" · błąd wielkości",num(r.size_mae)+" pkt")).join("")}</div>
  <div>${[a,b,c].map(r=>kv(txt(r.model)+" · kierunek i ±5%",r.green+" / "+r.n+" · "+pct(r.green_pct))).join("")}</div></div>
  <p class="footnote">F6 dziedziczy kierunek ST19. Wynik XGB jest jedną ze zmiennych w regresji wielkości ruchu. Test wkładu XGB obejmuje tylko wspólne daty CFD.</p></section>`;
 }
 if(scope==="at_1030"){
  const l=group.find(g=>g.model==="F6_UPDATE"),m=group.find(g=>g.model==="MARK_1030");
  result=alertBox(`Prosta kontrola utrzymująca kurs z 10:30 ET trafiła kierunek <b>${m.sign}/${m.n}</b> razy i osiągnęła błąd zamknięcia <b>${num(m.close_mae)} pkt</b>. Dla aktualizacji F6 było to <b>${l.sign}/${l.n}</b> i <b>${num(l.close_mae)} pkt</b>.`,true);
 }
 return intro("Historia · 2026 · USA500IDXUSD CFD","F6 na tle modeli ceny",note)+`<div class="stack">
 <section class="card tight filters">${select("scope","Próba i punkt odniesienia",scopes,scope)}
 ${select("focus","Model na wykresie",group.map(r=>[r.model,names[r.model]||r.model]),ui.focus)}
 <div class="push line">${csv("ceny","Pobierz porównanie") + btn("Otwórz dziennik","logModel="+ui.focus,"btn")}</div></section>
 <div class="tiles">${kpi("Trafiony kierunek",pct(f.sign_pct),f.sign+" z "+f.n+" dni","dark")}
 ${kpi("Kierunek i ±5%",pct(f.green_pct),f.green+" z "+f.n+" dni · "+pct(f.green_all_pct)+" z "+f.total)}
 ${kpi("Błąd zmiany",num(f.mae)+" pkt","Średni błąd bezwzględny")}
 ${kpi("Błąd wielkości",num(f.size_mae)+" pkt","Bez uwzględnienia znaku")}</div>
 <section class="card">${head("Porównanie modeli",extra,cash?badge("SPX · punkty","blue"):badge(update?"10:30 ET":"Dwa terminy · 24 h","blue"))}
 ${table(["Model","Dni","Pokrycie","Kierunek","Zbalans.","MCC","Dni OK","Błąd zmiany","Błąd wielkości","Błąd Close"],tableRows)}
 <p class="footnote">Wybierz nazwę modelu, aby obejrzeć jego przebieg. Błędy w punktach to średnie wartości bezwzględne. Pokrycie oznacza udział sesji z oceną w danej grupie. Zbalansowana trafność traktuje wzrosty i spadki równo.</p></section>
 ${result}
 <section class="card">${head("Ruch w sesji · "+txt(f.model),"Najedź na wykres lub użyj klawiszy strzałek. Przerwa oznacza dzień poza próbą.",seg("chart",[["chronology","Zmiana"],["errors","Błędy"]],ui.show))}
 ${card}</section>
 <section class="card">${head("Rozkład dziennego błędu · "+txt(f.model),"Wartość bezwzględna różnicy między prognozowaną a rzeczywistą zmianą. Jednostką jest punkt indeksowy.")}
 ${table(["Miara","Min","Mediana","Średnia","Maks.","Odch. std.","Błąd ze znakiem","MAE Open","MAE Close"],[tr([txt(f.model),...[f.min,f.median,f.mae,f.max,f.std].map(v=>num(v,3)),sgn(f.bias,3),num(f.open_mae),num(f.close_mae)])])}
 <p class="footnote">Odchylenie standardowe populacyjne. Błąd ze znakiem to średnia różnica prognoza minus wykonany ruch. Przy aktualizacji o 10:30 ET otwarcie jest znane.</p></section>
 ${scope==="matched"?quarterView():""}
 </div>`;
}
function quarterView(){
 const q=quarterly.filter(r=>priceNames.includes(r.model));csvTables.kwartaly=q;
 return `<section class="card">${head("Stabilność w kwartałach","Wspólne dni z prognozą F6. Ostatni kwartał obejmuje dostępne sesje.",csv("kwartaly"))}
 ${table(["Model","I kw.","II kw.","III kw.","IV kw."],priceNames.map(k=>tr([txt(k),...q.filter(r=>r.model===k).map(r=>pct(r.sign_pct,1)+`<span class="sm">${num(r.green,0)}/${r.n} OK</span>`)],k==="F6"?"highlight":"")))}</section>`;
}

function rvView(){
 const scope=ui.rvScope;
 const maskKey={common:"rv_common",shadow:"rv_shadow",complete:"rv_strict",disjoint:"rv_disjoint"}[scope];
 const list=risks.filter(r=>r.scope===scope), x=list[0];
 const pair=risk_pairs.filter(r=>r.scope===scope);
 const take=days.filter(d=>d[maskKey]);
 const admissible=days.filter(d=>d.rv_live_input).length;
 const px=days.map(d=>d[maskKey]?d.rv_XGB:null), actual=days.map(d=>d[maskKey]?d.rv_actual:null);
 const intervals=uncertainty[0];
 csvTables.zmiennosc=list;
 csvTables.zmiennosc_dzienna=take.map(d=>({dzien:d.date,prognoza_utc:d.rv_issue,koniec_utc:d.rv_end,poprzednia_RV:d.rv_previous,RV:d.rv_target,wzrost:d.rv_actual,p_XGB:d.rv_XGB,p_R2_BASE:d.rv_R2_BASE,regula_wzrost:d.rv_OPEN_RATIO,poziom_XGB:d.rv_XGB_variance,poziom_R2_BASE:d.rv_R2_BASE_variance,poziom_regula:d.rv_ratio_variance}));
 const buckets=[];
 for(let i=0;i<5;i++){
  const h=px.map((p,j)=>[p,actual[j]]).filter(([p])=>finite(p)&&Math.min(4,Math.floor(p*5))===i);
  const mean=k=>h.length?100*h.reduce((acc,r)=>acc+r[k],0)/h.length:null;
  buckets.push(tr([i*20+"–"+(i+1)*20+"%",h.length,meter(mean(0)),meter(mean(1))]));
 }
 return intro("Historia · 2026 · I60","Czy zmienność wzrośnie?","Prognoza po pierwszych 60 minutach sesji. Sprawdzamy, czy wariancja w drugiej godzinie przekroczy wynik z tej samej godziny poprzedniej sesji.")+`<div class="stack">
 <div class="line between">${seg("rvscope",[["common","Wspólne dni"],...(risks.some(t=>t.scope==="shadow")?[["shadow","Filtr SHADOW"]]:[]),["complete","Pełne M1"],["disjoint","Rozłączne pary"]],scope)}<div class="line">${csv("zmiennosc")+csv("zmiennosc_dzienna","Dni CSV")}</div></div>
 <div class="tiles">${kpi("XGB · kierunek RV",pct(x.pct),x.hits+" z "+x.n+" pomiarów","dark")}
 ${kpi("Zbalansowana trafność",pct(x.balanced_pct),"Wzrost RV w "+pct(x.up_pct)+" próby")}
 ${kpi("Pokrycie",pct(x.coverage),x.n+" z "+days.length+" sesji")}
 ${kpi("Brier · XGB",num(x.brier,4),"Niższa wartość jest lepsza")}</div>
 ${alertBox(scope==="common"?`<b>${intervals.passes?"Próg 75% przekroczony w teście historycznym.":"Próg 75% pozostaje niepotwierdzony."}</b> Dla trafności XGB przedział 95% obejmuje ${pct(intervals.lo95)}–${pct(intervals.hi95)}. Dolna granica po korekcie czterech testów to ${pct(intervals.family_lower)}. Mierzymy zmiany RV, bez oceny kierunku ceny.`:scope==="shadow"?`<b>Symulacja historyczna filtra SHADOW.</b> Dane wejściowe spełniały warunki w ${admissible} sesjach. W ${admissible-take.length} z nich zabrakło mierzalnego wyniku. Nie znamy rzeczywistych opóźnień dostaw. Ten dodatkowy przekrój pozostaje poza zarejestrowanym testem.`:scope==="complete"?"Wymagamy pełnej pierwszej godziny, obu porównywanych godzin i poprawnych danych na wejściu. Ostatecznej kompletności sesji nie znamy jeszcze w chwili prognozy.":"Wybieramy chronologicznie pierwszą dostępną parę i pomijamy następną sesję. Żadna godzina nie jest dwukrotnie użyta w ocenianych parach.")}
 <section class="card">${head("Trzy modele, ten sam cel","Poziom RV obliczamy z kwadratów dwunastu pięciominutowych zwrotów logarytmicznych w procentach.")}
 ${table(["Model","Próbki","Trafienia","Trafność","Zbalans.","MCC","F1","AUC","Brier","QLIKE"],list.map(r=>tr([role(r.id),r.n,r.hits,meter(r.pct),pct(r.balanced_pct),num(r.mcc,3),num(r.f1,3),num(r.auc,3),num(r.brier,4),num(r.qlike,4)],r.id==="XGB"?"highlight":"")))}
 <p class="footnote">${scope==="common"?"Wspólne dni oznaczają zgodność z poprzednim badaniem. Aby odtworzyć wymóg pełnych danych przy wystawieniu prognozy, wybierz „Filtr SHADOW”. ":""}OPEN_RATIO to reguła binarna. Nie przypisujemy jej skalibrowanego prawdopodobieństwa. XGB i R2_BASE uczą się co miesiąc z karencją jednej sesji. Prawdopodobieństwa pochodzą z wcześniejszych błędów prognoz.</p></section>
 <div class="two"><section class="card">${head("Porównania parami","Dokładny dwustronny test McNemara. Zależność dni ogranicza interpretację.")}
 ${table(["Kontrola","Tylko XGB","Tylko kontrola","Różnica","p"],pair.map(r=>tr([r.control,r.xgb_only,r.control_only,sgn(r.delta_pp)+" pp",num(r.mcnemar_exact_two_sided,4)])))}
 <p class="footnote">Wspólne trafienia obu metod i wspólne pomyłki nie określają kierunku różnicy. Formalny test blokowy dla pełnej wspólnej próby znajduje się w zakładce „Metoda i audyt”.</p></section>
 <section class="card">${head("Kalibracja XGB","Średnia prognoza wzrostu RV i odsetek faktycznych wzrostów.")}
 ${table(["Zakres","Dni","Prognoza","Faktycznie"],buckets)}</section></div>
 <section class="card">${head("Poziom wariancji w drugiej godzinie","Wartości RV w %². Nieobecne pomiary przerywają linię.",btn("Pokaż dzień →","tab=day","ghost"))}
 ${chartShell([{name:"Pomiar",color:"#829da7",values:days.map(d=>d[maskKey]?d.rv_target:null)},{name:"XGB",color:"#027762",values:days.map(d=>d[maskKey]?d.rv_XGB_variance:null)}],"%²",5)}</section>
 </div>`;
}
function chooseDay(i){ui.day=Math.min(days.length-1,Math.max(0,i));ui.tab="day";ui.logPage=0;draw();window.scrollTo(0,0);}
function priceRows(i){
 return [...priceNames,...controls,...lateNames].map(k=>dailyByModel[k][i]);
}
function sessionCalendar(){
 const list=dailyByModel[ui.model];
 const lines=shortDates.map((label,j)=>{
  let cells="",hits=0,valid=0;
  list.forEach((v,i)=>{
   if(+v.date.slice(5,7)!==j+1)return;
   const name=!v.valid?"Brak":v.green?"OK":v.correct?"Kierunek":"Błąd";
   const c=!v.valid?"zero":v.green?"hit":v.correct?"sign":"miss";
   hits+=v.green?1:0; valid+=v.valid?1:0;
   cells+=`<button data-action="pick=${i}" class="cell ${c}${ui.day===i?" marked":""}" title="${dayOf(v.date)} · ${name} · ${sgn(v.forecast)} pkt" aria-label="${dayOf(v.date)} · ${name}">${+v.date.slice(8,10)}</button>`;
  });
  return `<div class="month"><b class="sm">${label}</b>${cells}<span class="sm" style="grid-column:25;text-align:right">${hits}/${valid}</span></div>`;
 });
 return `<div class="scroller"><div class="months">${lines.join("")}</div></div>
 <div class="legend mt">${key("OK","#08775f")+key("Tylko kierunek","#a1cde7")+key("Pomyłka","#f2bcb6")+key("Brak prognozy","#e2e8e7")}</div>`;
}
function dayView(){
 const i=ui.day,d=days[i],rows=priceRows(i),m=dailyByModel[ui.model][i],cash=d.spx_available;
 const range=m.valid?sgn(m.forecast-m.limit)+" do "+sgn(m.forecast+m.limit)+" pkt":"N/A";
 const rvRows=rnames.map(k=>{
  const z=d["rv_"+k], value=k==="OPEN_RATIO"?d.rv_ratio_variance:d["rv_"+k+"_variance"], pass=d["rv_"+k+"_ok"];
  return tr([k,finite(z)?num(value,5):"N/A",k==="OPEN_RATIO"?"N/A":pct(finite(z)?100*z:null),finite(z)?(z>=.5?"Wzrost":"Spadek"):"N/A",!finite(pass)?badge("N/A"):pass?badge("Trafienie","up"):badge("Błąd","down")]);
 });
 csvTables.sesja=rows;csvTables.sesje=days;
 const nextBtn=(v,desc,block)=>`<button data-action="pick=${v}" ${block?"disabled":""}>${desc}</button>`;
 return intro("Historia · USA500IDXUSD CFD","Jedna sesja, wszystkie prognozy","Prognoza zmiany to różnica dwóch przewidywanych cen. Aktualizacja o 10:30 ET korzysta już z rzeczywistej ceny otwarcia.")+`<div class="stack">
 <section class="card tight filters">${select("session","Sesja",days.map((v,j)=>[j,dayOf(v.date)]),i)}
 <div class="line">${nextBtn(i-1,"← Poprzednia",i===0)}${nextBtn(i+1,"Następna →",i===days.length-1)}</div>
 ${select("dayModel","Model w kalendarzu",[...priceNames,...controls,...lateNames].map(k=>[k,names[k]||k]),ui.model)}
 <div class="push line">${csv("sesja","Ten dzień CSV")}${csv("sesje",days.length+" sesji CSV")}</div></section>
 <div class="tiles">${kpi("Ruch US500",sgn(d.c-d.o),"Open "+num(d.o)+" · Close "+num(d.c),"dark")}
 ${kpi("Prognoza · "+txt(ui.model),sgn(m.forecast),hit(m))}
 ${kpi("Błąd ruchu",num(m.error)+" pkt","Widełki "+range)}
 ${kpi("S&P 500 · SPX",cash?sgn(d.spx_c-d.spx_o):"N/A",cash?(d.clean?"Kontrola jakości OK":"Sprawdź jakość M1"):"Brak obu cen referencyjnych")}</div>
 <section class="card">${head("Cena · "+dayOf(d.date),"Najpierw prognozy 24 h i kontrole, poniżej trzy aktualizacje po pierwszej godzinie.",badge(zone(),"blue"))}
 ${table(["Model","Otwarcie","Zamknięcie","Prognoza Δ","Ruch Δ","Tolerancja","Błąd · pkt","Wynik"],rows.map(r=>tr([txt(r.model),num(r.opened),num(r.closing),deltaText(r.forecast),sgn(r.actual),finite(r.limit)?"±"+num(r.limit):"N/A",num(r.error),hit(r)],r.model===ui.model?"highlight":"")))}
 <p class="footnote">${m.valid?`Wynik <b>${txt(m.model)}</b> · zmiana ${sgn(m.actual)} pkt, przewidywano ${sgn(m.forecast)} pkt. Za OK uznajemy zgodność kierunku i przedział od ${range}.`:"Powód braku prognozy · "+esc(reason[m.status]||m.status)} Wszystkie obliczenia wykorzystują pełną precyzję.</p>
 </section>
 <div class="two"><section class="card">${head("Dwie prognozy 24 h","Zegar · "+zone()+". Wiek jest liczony od końca świecy.")}
 ${table(["Punkt","Termin prognozy","Ostatnia M1","Wiek"],["open","close"].map(k=>tr([k==="open"?"Open":"Close",time(d["origin_"+k]),time(d["anchor_"+k]),age(d["age_"+k])])))}
 ${kv("F6 · użyta prognoza I60",time(d.main_xgb_at))+kv("F6 · Ostatni wynik w treningu",time(d.main_last_label))+kv("F6 · liczba sesji uczących",num(d.main_n,0))+kv("Aktualizacja F6 · I60",time(d.late_xgb_at))}
 <p class="footnote">${d.main_status==="OK"?"F6 wykorzystał dostępny wcześniej wynik XGB.":esc(reason[d.main_status]||d.main_status)+". Aktualizacja ma osobny termin."}</p></section>
 <section class="card">${head("Zmienność drugiej godziny",time(d.rv_issue)+" – "+time(d.rv_end))}
 ${table(["Model","Prognoza RV","P(wzrostu)","Kierunek","Wynik"],rvRows)}
 ${kv("RV poprzednia / bieżąca",num(d.rv_previous,5)+" / "+num(d.rv_target,5))+kv("VIX EOD · "+dayOf(d.rv_asof_cboe),num(d.rv_vix_eod))}
 <p class="footnote">${d.rv_live_input?"Wejścia przeszły kontrolę M1.":"Braki minutowe zablokowałyby prognozę SHADOW. Pokazane wartości pochodzą z wcześniejszego badania historycznego."} ${d.rv_common?"Wspólny dzień modeli I60.":"Poza wspólną próbą I60."}</p>
 </section></div>
 <section class="card">${head("Kalendarz · "+txt(ui.model),"Każde pole to sesja XNYS. Wybierz dzień, aby zobaczyć jego obliczenia. Po prawej liczba OK i liczba ocen.")}
 ${sessionCalendar()}</section>
 ${logTable()}</div>`;
}

function pager(page,total,name){
 const end=Math.max(0,Math.ceil(total/ui.pageSize)-1);
 return `<div class="line"><button class="mini" data-action="${name}=${page-1}" ${page<=0?"disabled":""}>←</button><span class="sm">Strona ${page+1} z ${end+1}</span><button class="mini" data-action="${name}=${page+1}" ${page>=end?"disabled":""}>→</button></div>`;
}
function logTable(){
 const rows=dailyByModel[ui.model].filter(v=>({all:true,hit:v.green===1,sign:v.green===0&&v.correct===1,miss:v.correct===0,missing:!v.valid}[ui.filter]));
 csvTables.dziennik=rows;
 const start=ui.logPage*ui.pageSize;
 return `<section class="card">${head("Dziennik dzienny · "+txt(ui.model),num(rows.length,0)+" sesji",csv("dziennik","Pobierz wybrane dni"))}
 <div class="line between mb">${seg("filter",[["all","Wszystkie"],["hit","OK"],["sign","Tylko kierunek"],["miss","Błędny znak"],["missing","Brak prognozy"]],ui.filter)}${pager(ui.logPage,rows.length,"logpage")}</div>
 ${rows.length?table(["Sesja","Prognoza Δ","Ruch Δ","Tolerancja","Błąd","Błąd wielkości","Status"],rows.slice(start,start+ui.pageSize).map(r=>tr([btn(dayOf(r.date),"pick="+dayIndex.get(r.date),"plain tablelink"),deltaText(r.forecast),sgn(r.actual),finite(r.limit)?"±"+num(r.limit):"N/A",num(r.error),num(r.size_error),hit(r)],dayIndex.get(r.date)===ui.day?"highlight":""))):'<div class="empty">Brak dni w wybranym filtrze.</div>'}</section>`;
}
const sorting=[["mae","Błąd zmiany"],["size_mae","Błąd wielkości"],["sign","Trafiony kierunek"],["green","Dni OK"],["close_mae","Błąd Close"],["open_mae","Błąd Open"],["median","Mediana"],["std","Odchylenie std."]];
function rankData(){
 const term=ui.search.trim().toLocaleLowerCase("pl");
 return archive.filter(r=>!term||[r.model,r.family].join(" ").toLocaleLowerCase("pl").includes(term)).sort((a,b)=>ui.order*(a[ui.sort]-b[ui.sort])||a.model.localeCompare(b.model,"pl"));
}
function ranking(){
 if(!catalogRow)return '<div class="empty">Brakuje sprawdzonego archiwum. Podstawowe porównanie jest dostępne w sekcji „F6 i ceny”.</div>';
 const r=countBetter(ui.sort)+1, ties=archive.filter(a=>Math.abs(a[ui.sort]-catalogRow[ui.sort])<=1.e-8).length;
 return intro("Historia · wspólne daty F6","F6 i wcześniejsze modele · "+num(archive.length-1,0),"Każdy wynik pochodzi z tych samych "+catalogRow.n+" sesji CFD i dwóch prognoz 24 h. Dla wcześniejszych modeli wykorzystano zapisane prognozy z codziennym uczeniem.")+`<div class="stack">
 <div class="tiles">
 ${kpi("F6 · miejsce w kryterium",num(r,0)+" / "+num(archive.length,0),sorting.find(t=>t[0]===ui.sort)[1]+(ties>1?" · remis "+num(ties,0):""),"dark")}
 ${kpi("Błąd zmiany F6",num(catalogRow.mae)+" pkt",num(countBetter("mae"),0)+" modeli z niższym błędem")}
 ${kpi("Kierunek F6",pct(catalogRow.sign_pct),num(countBetter("sign"),0)+" modeli z większą trafnością")}
 ${kpi("Kierunek i ±5% dla F6",pct(catalogRow.green_pct),num(countBetter("green"),0)+" modeli z większą liczbą OK")}</div>
 ${alertBox("To porównanie historyczne. Ten sam rok służył już do wyboru modeli, a część prognoz jest identyczna. Wariant bez XGB i proste kontrole są pokazane oddzielnie w zakładce „F6 i ceny”. Ranking nie upoważnia do handlu.",true)}
 <section class="card"><div class="filters mb"><label class="grow"><span class="cap">Model lub rodzina</span><input id="query" type="search" placeholder="Wpisz np. ST19, A5 lub F6" value="${esc(ui.search)}" autocomplete="off"></label>
 ${select("sort","Kryterium",sorting,ui.sort)}${btn(ui.order===1?"↑ Rosnąco":"↓ Malejąco","reverse=1")}
 ${csv("archiwum","Pobierz wyniki")}</div>
 <div id="ranking"></div>
 <p class="footnote">Miejsce F6 to liczba modeli o ściśle lepszej wartości wybranego kryterium powiększona o jeden. Wyszukiwanie i kierunek sortowania zmieniają widok tabeli. Błędy są w punktach. Tolerancja ±5% dotyczy prognozowanej zmiany.</p></section></div>`;
}
function paintRank(){
 const rows=rankData();
 csvTables.archiwum=rows;
 const start=ui.page*ui.pageSize;
 const labels=[["model","Model"],["family","Rodzina"],["sign","Kierunek"],["green","OK"],["mae","Błąd zmiany"],["size_mae","Błąd wielkości"],["open_mae","MAE Open"],["close_mae","MAE Close"],["median","Mediana"],["std","Odch. std."]];
 const line=r=>tr([esc(r.model),esc(r.family),r.sign+" · "+pct(r.sign_pct),r.green+" · "+pct(r.green_pct),...[r.mae,r.size_mae,r.open_mae,r.close_mae,r.median,r.std].map(v=>num(v,3))],r.model==="F6"?"highlight":"");
 const shown=rows.slice(start,start+ui.pageSize);
 const pinned=shown.length>0&&!shown.includes(catalogRow);
 $("ranking").innerHTML=`<div class="line between mb"><p>${num(rows.length,0)} wyników${pinned?" · F6 przypięty dla porównania":""}</p>${pager(ui.page,rows.length,"page")}</div>`+
 (shown.length?table(labels.map(([k,t],i)=>i<2?t:btn(t+(ui.sort===k?(ui.order===1?" ↑":" ↓"):""),"sort="+k,"plain")),[...(pinned?[line(catalogRow)]:[]),...shown.map(line)]):'<div class="empty">Brak modelu o tej nazwie.</div>');
}
function method(){
 const pairedNames={green_vs_ST19_pp:"OK względem ST19 · pp",size_vs_ST19_pts:"Błąd wielkości względem ST19 · pkt",size_vs_ablation_pts:"Błąd wielkości względem F6 bez XGB · pkt"};
 const riskNames={accuracy:"XGB · trafność",balanced:"XGB · zbalansowana",vs_R2_BASE:"XGB vs R2_BASE · pp",vs_OPEN_RATIO:"XGB vs OPEN_RATIO · pp"};
 csvTables.przedzialy=paired;csvTables.I60_przedzialy=uncertainty;
 const detail=(a,b)=>`<article><h3>${a}</h3><p>${b}</p></article>`;
 const a=P.replay,b=P.sql;
 return intro("Protokół "+esc(P.version)+" · 2026","Jak czytać wyniki","Trening rozszerzany od 2020 r. Ocena historyczna od "+dayOf(days[0].date)+" do "+dayOf(days.at(-1).date)+". Rok 2026 był już wielokrotnie oglądany.",badge("Bez awansu","warn"))+`<div class="stack">
 <section class="card">${head("Czy F6 wnosi poprawę?", "Wartość dodatnia przemawia za F6. Blokowy bootstrap, 20 000 losowań, bloki po 10 kolejnych sesji.",csv("przedzialy"))}
 ${table(["Porównanie","Dni","Efekt","Dolna granica","Górna granica","Test"],paired.map(r=>tr([pairedNames[r.test],r.n,sgn(r.estimate,3),sgn(r.lower,3),sgn(r.upper,3),r.passed?badge("Spełniony","up"):badge("Brak dowodu","warn")])))}
 <p class="footnote">Trzy porównania z korektą Bonferroniego. Każdy przedział ma nominalny poziom 98,33%, cała grupa co najmniej 95% w przybliżeniu bootstrapowym. Plan wymagał dodatniej dolnej granicy we wszystkich trzech testach. Uwzględniono luki w kalendarzu. Korekta nie usuwa wcześniejszej selekcji modeli.</p>
 <div class="mt">${alertBox("<b>"+esc(P.decision)+"</b> · Liczba spełnionych warunków wynosi "+paired.filter(x=>x.passed).length+" z "+paired.length+". F6 pozostaje w SHADOW, bez awansu do użycia kapitału.",true)}</div></section>
 <section class="card">${head("XGB · niepewność wyniku I60","Wspólna próba trzech prognoz zmienności. Dla trafności próg wynosi 75%, a dla różnicy 0 pp.",csv("I60_przedzialy"))}
 ${table(["Test","Wynik","Przedział 95%","Skorygowana dolna granica","Próg"],uncertainty.map(r=>tr([riskNames[r.test],num(r.score),num(r.lo95)+" – "+num(r.hi95),num(r.family_lower),num(r.required)])))}
 <p class="footnote">20 000 losowań bloków po 10 sesji. Dolna granica po korekcie czterech testów sprawdza, czy wynik przekracza próg. Wyższa trafność historyczna w próbie nie rozstrzyga tej kwestii.</p>
 </section>
 <section class="card"><div class="auditgrid">
 <div class="audit"><h2>Cena i wielkość ruchu</h2>
 ${detail("Dwa odrębne terminy","Otwarcie i zamknięcie wyznacza kalendarz XNYS z uwzględnieniem świąt, krótszych sesji i czasu letniego. Każdy termin prognozy przypada dokładnie 24 godziny wcześniej w UTC. Pierwszą prognozę zachowujemy bez zmian.")}
 ${detail("Jak liczymy dzień OK","Ruch rzeczywisty d = Close − Open. Prognoza f = przewidywane Close − przewidywane Open. Dzień jest OK, gdy znaki są zgodne i |d − f| ≤ 0,05 × |f|. Dla prognozy −40 pkt poprawny jest ruch od −42 do −38 pkt. Dla zera wymagane jest dokładnie zero.")}
 ${detail("Dwa znaczenia błędu","Błąd zmiany |d − f| uwzględnia mylny kierunek. Błąd wielkości ||d| − |f|| mierzy samą amplitudę. MAE to średnia z błędów bezwzględnych. Osobno pokazujemy błąd poziomu otwarcia i zamknięcia.")}
 ${detail("Próba i pokrycie","Porównanie parami obejmuje wyłącznie wspólne daty. Przy obliczaniu odsetka dla wszystkich "+days.length+" sesji zachowujemy w mianowniku dni bez prognozy F6 ("+(days.length-mainRow().n)+") bez przyznawania trafień. Na osi historycznej przerwy pozostają widoczne.")}
 </div>
 <div class="audit"><h2>Modele i źródła</h2>
 ${detail("F6 · 24 h","ST19_1_0 wyznacza otwarcie i kierunek pary. Wielkość ruchu szacuje odporna regresja Hubera z regularyzacją. Wejścia obejmują poprzednie sesje, pierwszą godzinę i ostatnią planową prognozę XGB dostępną przed terminem Close. Brak wejść wyłącza prognozę.")}
 ${detail("F6 · 10:30 ET","Aktualizacja zna otwarcie i pierwsze 60 minut. Zachowuje kierunek pary ST19. Gdy dostępna jest bieżąca prognoza XGB, ponownie szacuje wielkość ruchu całej sesji. Oceniamy ją osobno, również względem utrzymania ceny z 10:30.")}
 ${detail("I60 · zmienność","Druga godzina od 10:30 do 11:30 w Nowym Jorku. RV to suma kwadratów logarytmicznych zwrotów z kolejnych pięciu minut w procentach. Klasa wzrostu wymaga ścisłego przekroczenia RV z poprzedniej sesji. VIX jest dzienną obserwacją z Cboe.")}
 ${detail("Dane wejściowe","CFD USA500IDXUSD od Dukascopy. MID jest średnią BID i ASK. Ceny z archiwum SPX służą wyłącznie do odrębnej kontroli. Zewnętrzne obserwacje końca dnia pochodzą z Cboe, Treasury, BLS i Fed. Pełnej historii czasu publikacji oraz rewizji nie potwierdzono.")}
 </div></div></section>
 <section class="card">${head("Ślad audytowy","Weryfikacja poprawności obliczeń i czasu, bez wniosków o rentowności.")}
 <div class="two"><div>${kv("Zamrożenie planu",time(P.created,true))+kv("Koniec symulacji",time(P.completed,true))+kv("Maks. różnica względem poprzednich modeli",num(P.numerical,6))+kv("Kontrola DuckDB",b?b.endpoints+" cen i "+b.measured_i60+" pomiarów RV":"N/A")+kv("Odtworzenie po odcięciu danych",a?a.days+" sesji, "+num(a.comparisons,0)+" kontroli":"Brak pełnego protokołu")}</div>
 <div><p class="sub">SHA-256 · manifest badania</p><p class="mono">${esc(P.plan)}</p><p class="sub mt">SHA-256 · opis danych</p><p class="mono">${esc(P.seed)}</p><p class="sub mt">Ostatni wpis dziennika</p><p class="mono">${esc(journal.at(-1).hash)}</p></div></div>
 <p class="footnote">Tryb SHADOW dopuszcza wyłącznie rejestrowanie prognoz. Brak rzeczywistych pozycji, realizacji zleceń i P&amp;L. Wyniki nie są stopami zwrotu ani porównaniem ze S&amp;P 500 Total Return. Weryfikacja wymaga nowych, wcześniej nieobserwowanych danych.</p></section>
 </div>`;
}

function draw(){
 chart=null;
 $("nav").innerHTML=Object.entries(tabs).filter(([id])=>id!=="archive"||archive.length).map(([id,t])=>
  `<button data-action="tab=${id}" class="${id===ui.tab?"active":""}" ${id===ui.tab?'aria-current="page"':""}>${t}</button>`).join("");
 $("main").innerHTML=({shadow:overview,price:pricesView,rv:rvView,archive:ranking,day:dayView,method})[ui.tab]();
 $("asof").textContent="Stan zapisu · "+time(S.asof,true)+" · "+zone();
 if(ui.tab==="archive"&&catalogRow)paintRank();
 if(chart)plot();
}
function sortBy(k){
 ui.order=k===ui.sort?-ui.order:(["sign","green"].includes(k)?-1:1);
 ui.sort=k;ui.page=0;
}
document.addEventListener("click",event=>{
 const node=event.target.closest("[data-action]");
 if(!node||node.disabled)return;
 const [act,v]=node.dataset.action.split("=");
 let top=false,anchor="";
 if(act==="tab"){ui.tab=v;top=true;}
 if(act==="split"){ui.tab="price";ui.focus="F6";ui.priceScope=v;ui.show="chronology";top=true;}
 if(act==="csv"){csvFile(v,csvTables[v]);return;}
 if(act==="pick"){chooseDay(+v);return;}
 if(act==="focus"){ui.focus=v;ui.model=dailyByModel[v]&&!v.startsWith("FROZEN")?v:"F6";}
 if(act==="logModel"){ui.tab="day";ui.model=v.startsWith("FROZEN")?(v==="FROZEN_F6"?"F6":"ST19_1_0"):v;ui.logPage=0;ui.filter="all";top=true;}
 if(act==="chart"){ui.show=v;anchor="chart";}
 if(act==="rvscope")ui.rvScope=v;
 if(act==="filter"){ui.filter=v;ui.logPage=0;}
 if(act==="sort")sortBy(v);
 if(act==="reverse"){ui.order*=-1;ui.page=0;}
 if(act==="page"){ui.page=+v;paintRank();return;}
 if(act==="logpage")ui.logPage=+v;
 draw();
 if(top){window.scrollTo(0,0);$("nav").querySelector(".active").scrollIntoView({block:"nearest",inline:"nearest"});}
 if(anchor==="chart")$("chart").scrollIntoView({block:"nearest"});
});
document.addEventListener("change",e=>{
 const val=e.target.value;
 switch(e.target.id){
  case "zone":ui.zone=val;break;
  case "liveDay":ui.liveDay=val;break;
  case "scope":ui.priceScope=val;break;
  case "focus":ui.focus=val;ui.model=val==="FROZEN_F6"?"F6":val==="FROZEN_ST19"?"ST19_1_0":val;break;
  case "session":ui.day=+val;break;
  case "dayModel":ui.model=val;ui.logPage=0;ui.filter="all";break;
  case "sort":sortBy(val);break;
  default:return;
 }
 draw();
});
document.addEventListener("input",e=>{
 if(e.target.id==="query"){
  ui.search=e.target.value;ui.page=0;paintRank();
 }
});
let timer;
window.addEventListener("resize",()=>{clearTimeout(timer);timer=setTimeout(plot,90);});
try{
 if(!days.length||days.length!==dailyByModel.F6.length||S.orders!==0||S.mode!=="SHADOW"||
    journal.some(e=>e.data.scope!=="SHADOW"))throw new Error("BAD_STATE");
 if(location.hash&&Object.hasOwn(tabs,location.hash.slice(1)))ui.tab=location.hash.slice(1);
 draw();
}catch(e){
 $("main").innerHTML='<div class="empty">Nie można potwierdzić integralności widoku. Użyj zweryfikowanego pliku HTML z paczki.</div>';
 throw e;
}
})();
