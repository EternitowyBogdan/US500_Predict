'use strict';
const by=id=>document.getElementById(id);
const esc=v=>String(v??'').replace(/[<>"'&]/g,k=>({'<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;','&':'&amp;'}[k]));
const numeric=x=>typeof x==='number'&&Number.isFinite(x);
const nf=Array.from({length:10},(_,i)=>new Intl.NumberFormat('pl-PL',{minimumFractionDigits:i,maximumFractionDigits:i}));
const f=(x,n=2)=>numeric(x)?nf[n].format(x):'N/A';
const pct=(x,n=2)=>numeric(x)?f(100*x,n)+'%':'N/A';
const plus=(x,n=2)=>numeric(x)?(x>0?'+':'')+f(x,n):'N/A';
const pp=(x,n=2)=>numeric(x)?plus(100*x,n)+' pp':'N/A';
const color=x=>numeric(x)?x>0?'good':x<0?'bad':'':'';
const value=(x,n=3)=>numeric(x)?(x>0&&x<10**(-n)?'<'+f(10**(-n),n):f(x,n)):'N/A';
const showDate=x=>x?x.slice(0,10).split('-').reverse().join('.'):'N/A';
const labels={I60:'60 minut',D1:'1 sesja',D5:'5 sesji',D20:'20 sesji'};
const subtitle={I60:'10.30–11.30 ET',D1:'Badanie główne',D5:'Średnia RV z 5 sesji',D20:'Średnia RV z 20 sesji'};
const years={both:'2025–2026','2025':'2025','2026':'2026'};
const panels={home:'Wyniki',rank:'Ranking modeli',days:'Prognozy dzienne',tests:'Testy i stabilność',catalog:'Katalog 250',data:'Dane i metoda'};
const kinds={direction:'Kierunek',level:'Poziom'};
const periods={both:'Cały okres',2025:'2025',2026:'2026',complete:'Pełne M1',forward_disjoint:'Rozłączne cele',both_disjoint:'Rozłączne pary',low:'Niska RV przed',normal:'Średnia RV przed',high:'Wysoka RV przed',tail_actual:'Skrajna RV po', '2025_within':'W granicach 2025', '2026_within':'W granicach 2026'};
const missing={OK:'Oceniono',PREVIOUS_GAP:'Brak poprzedniego bloku',FUTURE_GAP:'Luka w celu',HORIZON_END:'Koniec danych'};
const variants={OPEN_RATIO:'Stała proporcja × RV otwarcia',OPEN_LOGIT:'Logit z dwóch zmiennych',XGB_NO_EOD:'XGBoost bez danych zewnętrznych',XGB_NO_OPEN:'XGBoost bez bieżącej godziny',XGB_LOCAL_MATCH:'XGBoost bez źródeł zewnętrznych · wspólne otwarcia',PAST_MEDIAN:'Powrót do mediany z treningu',LOGIT:'Logit historyczny',B_CFD:'Ridge tylko CFD',HAR:'HAR-RV',VIX_FIT:'VIX dopasowany'};
let T,S,I,C,resizeTimer,lookup;
const st={h:'I60',period:'both',tab:'home',direction:null,level:null,kind:'direction',sort:'accuracy',asc:false,group:'',text:'',local:false,pass:false,page:0,log:true,band:true,point:null,dayPage:0,dayFilter:'',daySearch:'',catPage:0,catSearch:'',catStatus:'',catFamily:''};
const dataFile=key=>key==='direction'?'directions':'levels';
const group=(key,h=st.h,p=st.period)=>lookup[key][h+'|'+p]||[];
const summary=(key,id=st[key],p=st.period,h=st.h)=>group(dataFile(key),h,p).find(a=>a.id===id);
const selected=(key,h=st.h)=>I.choices[h][key];
const hyp=(key,id=st[key])=>T.hypotheses.find(a=>a.horizon===st.h&&a.metric===(key==='direction'?'error':'qlike')&&a.id===id);
const ci=(test,sign=false)=>!test?.infer?'N/A':sign?`${pct(1-test.hi)} – ${pct(1-test.lo)}`:`${f(test.lo,4)} – ${f(test.hi,4)}`;
const tag=(s,cl='')=>`<span class="flag ${cl}">${s}</span>`;
const kv=(name,val)=>`<div class="kv"><span>${name}</span><b>${val}</b></div>`;
const btn=(a,t,v='',cl='',attrs='')=>`<button type="button" class="${cl}" data-a="${a}" data-v="${esc(v)}" ${attrs}>${t}</button>`;
const pick=(action,items,current)=>Object.entries(items).map(([v,n])=>btn(action,n,v,'',`aria-pressed="${current===v}"`)).join('');
const opt=(v,title,curr)=>`<option value="${esc(v)}" ${curr===v?'selected':''}>${esc(title)}</option>`;
const control=(key,curr,list,empty)=>`<select id="${key}" data-change="${key}">${empty?opt('',empty,curr):''}${list.map(v=>Array.isArray(v)?opt(v[0],v[1],curr):opt(v,v,curr)).join('')}</select>`;
const field=(label,inside,cl='')=>`<label class="${cl}"><span class="filter-label">${label}</span>${inside}</label>`;
const box=(key,on,label)=>`<label class="check"><input data-change="${key}" id="${key}" type="checkbox" ${on?'checked':''}>${label}</label>`;
const search=(id,text,hint)=>`<input type="search" data-input="${id}" id="${id}" placeholder="${esc(hint)}" value="${esc(text)}" autocomplete="off">`;
const table=(heads,rows)=>`<div class="table" tabindex="0"><table><thead><tr>${heads.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table>${rows.length===0?'<p class="empty">Brak wierszy przy tych filtrach.</p>':''}</div>`;
const tr=(a,cl='')=>`<tr class="${cl}">${a.map(v=>Array.isArray(v)?`<td class="${v[1]}">${v[0]}</td>`:`<td>${v}</td>`).join('')}</tr>`;
function pager(key,n,page,size){
 const max=Math.max(1,Math.ceil(n/size));
 return `<div class="pager"><span class="sub">${n?f(page*size+1,0)+'–'+f(Math.min(n,(page+1)*size),0):'0'} z ${f(n,0)}</span>
 <div class="row">${btn(key,'‹ Wstecz',page-1,'',page<=0?'disabled':'')}<span class="small">${page+1} / ${max}</span>${btn(key,'Dalej ›',page+1,'',page+1>=max?'disabled':'')}</div></div>`;
}
function download(name,rows){
 if(!rows.length)return;
 const cell=x=>{
  let t=x==null?'N/A':typeof x==='number'?String(x).replace('.',','):String(x);
  if(typeof x==='string'&&/^[=+@\-]/.test(t))t="'"+t;
  return '"'+t.replaceAll('"','""')+'"';
 };
 const keys=Object.keys(rows[0]), text=[keys,...rows.map(r=>keys.map(k=>r[k]))].map(a=>a.map(cell).join(';')).join('\r\n');
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob(['\ufeff',text],{type:'text/csv;charset=utf-8'}));
 a.download='AF_'+name+'.csv';document.body.appendChild(a);a.click();a.remove();
 setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
function chooseModels(){st.direction=selected('direction');st.level=selected('level');st.point=null;}
const trainingPair=()=>st.direction===selected('direction')&&st.level===selected('level');
function chooser(){
 const fields=Object.entries(kinds).map(([k,label])=>{
  const items=group(dataFile(k)).map(a=>[a.id,`${a.id} · ${C[a.id].title}${a.selected?' ★':''}`]).sort((a,b)=>a[0].localeCompare(b[0]));
  return field(label+' zmienności',control(k,st[k],items),'grow');
 }).join('');
 return `<div class="card"><div class="filters">${fields}${btn('reset','Przywróć wybór z treningu')}</div>
 <div class="line topgap">${trainingPair()?tag('★ Oba modele wybrane przed oceną','g'):tag('Porównanie po obejrzeniu wyników','y')}<span class="fine">Zmiana modeli nie zmienia pierwotnego wyboru ani wyników eksperymentu.</span></div></div>`;
}
function head(){
 by('years').innerHTML=pick('period',{'both':'2025–2026'},st.period)+pick('period',{'2025':'2025','2026':'2026'},st.period);
 by('horizons').innerHTML=Object.entries(labels).map(([h,name])=>{
  const row=summary('direction',selected('direction',h),st.period,h);
  return btn('h',`<b>${name}</b><span class="rate">${pct(row.accuracy)}</span><small>${subtitle[h]}</small>`,h,'',`aria-pressed="${st.h===h}" title="${row.id} · ${row.hits}/${row.n} · wybór z treningu"`);
 }).join('');
 by('context').textContent='Na kaflach widzisz trafność kierunku zmienności modeli wybranych przed oceną. Cel badawczy wynosi 75%.';
 by('tabs').innerHTML=pick('tab',panels,st.tab);
}
function metric(title,main,note,foot,cl=''){
 return `<article class="metric"><div class="label">${title}</div><div class="big ${cl}">${main}</div><div class="sub">${note}</div><div class="fine">${foot}</div></article>`;
}
function bar(label,v,cl='',threshold=.75,display=pct(v)){
 const width=numeric(v)?Math.max(0,Math.min(v,1))*100:0;
 return `<div><div class="line sub"><span>${label}</span><strong>${display}</strong></div><div class="bar ${cl}"><i style="width:${width}%"></i>${threshold===null?'':`<span style="left:${threshold*100}%"></span>`}</div></div>`;
}
function metrics(){
 const a=summary('direction'),b=summary('level'),p=st.period==='both',test=hyp('direction');
 return `<div class="kpis">${metric('Trafność · '+a.id,pct(a.accuracy),`${a.hits} z ${a.n} trafień · ${pp(a.accuracy-.75)} względem celu`,
 p&&test.infer?'95% CI &nbsp;'+ci(test,true):'Czułość wzrostów '+pct(a.sensitivity),a.accuracy>=.75?'good':'')}
 ${metric('Trafność zbalansowana',pct(a.balanced),'MCC '+f(a.mcc,3)+' &nbsp;·&nbsp; AUC '+f(a.auc,3),'Wzrost RV w '+pct(a.prevalence)+' próby')}
 ${metric('Błąd QLIKE · '+b.id,f(b.qlike,4),`<span class="${color(b.gain_har)}">${pct(Math.abs(b.gain_har),1)} ${b.gain_har>=0?'mniej':'więcej'}</span> niż HAR-RV`,'Mniejszy błąd oznacza lepszą prognozę')}
 ${metric('Ocenione terminy',`${a.n}<em> / ${a.scheduled}</em>`,pct(a.calendar_coverage)+' kalendarza','Pełne pokrycie wspólnej próby')}</div>`;
}
function rowsDays(){
 const v=S[st.h];
 return T.dates.filter(x=>x.horizon===st.h).map((x,i)=>{
  const p=v.prob[st.direction][i],s=v.level[st.level][i];
  return {data:x.session_date.slice(0,10),wydanie_utc:x.issue,koniec_utc:x.end,horyzont:st.h,model_kierunku:st.direction,
   model_poziomu:st.level,sigma_przed:numeric(x.previous)?Math.sqrt(x.previous):null,
   sigma_po:numeric(x.target)?Math.sqrt(x.target):null,sigma_prognoza:s,q05:v.q05[st.level][i],q50:v.q50[st.level][i],
   q95:v.q95[st.level][i],p_wzrostu:p,
   prognoza:p===null?null:p>=.5?'UP':'NOT_UP',wynik:x.eligible?(x.actual?'UP':'NOT_UP'):null,
   trafienie:x.eligible?(p>=.5)===Boolean(x.actual):null,pelne_m1:x.complete,status:x.reason};
 }).filter(x=>st.period==='both'||x.data.startsWith(st.period));
}
function daysChart(){
 return `<article class="card"><div class="line"><div><h2>Poziom zmienności</h2><p class="sub">${labels[st.h]} · ${st.level} · σ w procentach</p></div>
 <div class="tools">${box('log',st.log,'Skala log')+box('band',st.band,'Pasmo 90%')}</div></div>
 <div class="legend"><span><i class="sample"></i>Realizacja</span><span><i class="sample pred"></i>Prognoza</span>${st.band?'<span><i class="sample band"></i>Kwantyle 5–95%</span>':''}</div>
 <div class="chart" id="chart"></div>
 <div class="daycard" id="detail"></div>
 <input type="range" min="0" max="1" value="0" step="1" aria-label="Sesja na wykresie" id="cursor">
 <p class="fine">Przesuń wskaźnik po wykresie lub użyj strzałek. Przerwa oznacza brak pełnego porównania. Dane dla pojedynczych terminów są w zakładce Prognozy dzienne.</p></article>`;
}
const xy=(x,y)=>x.toFixed(2)+','+y.toFixed(2);
const svgText=(x,y,t,align='start')=>`<text x="${x}" y="${y}" text-anchor="${align}">${t}</text>`;
const lineSvg=(x,y,xx,yy,c='#dae3e7',extra='')=>`<line x1="${x}" x2="${xx}" y1="${y}" y2="${yy}" stroke="${c}" ${extra}/>`;
function drawPath(){
 if(!by('chart'))return;
 const rec=rowsDays(),width=by('chart').clientWidth;
 const w=Math.max(width,205),h=w>450?255:225,L=w>400?54:45,R=w-10,T=10,B=h-30;
 const x=i=>L+(R-L)*i/(rec.length-1);
 const fields=st.band?['sigma_po','sigma_prognoza','q05','q95']:['sigma_po','sigma_prognoza'];
 const logVal=v=>st.log?Math.log(v):v;
 const all=rec.filter(r=>r.status==='OK').flatMap(r=>fields.map(k=>logVal(r[k])));
 const mn=st.log?Math.min(...all)-.08:0,mx=Math.max(...all)+(st.log?.08:.04);
 const y=v=>B-(B-T)*(logVal(v)-mn)/(mx-mn);
 let art='';
 for(let j=0;j<=4;j++){
  const t=mn+(mx-mn)*j/4,v=st.log?Math.exp(t):t,b=y(v);
  art+=lineSvg(L,b,R,b)+svgText(L-6,b+4,f(v,v>=10?1:2)+'%','end');
 }
 const tickCount=Math.max(2,Math.min(7,Math.floor(w/86)));
 for(let j=0;j<tickCount;j++){
  const i=Math.round((rec.length-1)*j/(tickCount-1)),dt=rec[i].data;
  art+=svgText(x(i),h-7,dt.slice(5,7)+'.'+dt.slice(0,4),j===0?'start':j===tickCount-1?'end':'middle');
 }
 const runs=[];let run=[];
 rec.forEach((v,i)=>{if(v.status==='OK')run.push(i);else if(run.length){runs.push(run);run=[];}});
 if(run.length)runs.push(run);
 if(st.band)for(const r of runs){
  const area=[...r.map(i=>xy(x(i),y(rec[i].q95))), ...[...r].reverse().map(i=>xy(x(i),y(rec[i].q05)))];
  art+=`<polygon points="${area.join(' ')}" fill="#b3dfcf" fill-opacity=".72"/>`;
 }
 for(const [key,c,sw] of [['sigma_po','#20394d',1.22],['sigma_prognoza','#007965',1.92]]){
  for(const r of runs)art+=r.length===1?`<circle cx="${x(r[0])}" cy="${y(rec[r[0]][key])}" fill="${c}" r="2"/>`:
   `<polyline fill="none" stroke="${c}" stroke-width="${sw}" stroke-linejoin="round" stroke-linecap="round" points="${r.map(i=>xy(x(i),y(rec[i][key]))).join(' ')}"/>`;
 }
 by('chart').innerHTML=`<svg id="trend" role="img" aria-label="Realizacja, prognoza i opcjonalne pasmo kwantylowe zmienności" viewBox="0 0 ${w} ${h}">${art}<g id="marker"></g></svg>`;
 const slide=by('cursor');slide.max=rec.length-1;
 function mark(i){
  st.point=i;slide.value=i;
  const r=rec[i],ok=r.status==='OK',pos=x(i);
  by('marker').innerHTML=lineSvg(pos,T,pos,B,'#657584','stroke-dasharray="4 3"')+(ok?['sigma_po','sigma_prognoza'].map((k,j)=>`<circle cx="${pos}" cy="${y(r[k])}" r="4" stroke="white" fill="${j===0?'#20394d':'#007965'}" stroke-width="1.5"/>`).join(''):'');
  const box=(label,v)=>`<div><small>${label}</small><b>${v}</b></div>`;
  by('detail').innerHTML=box('Sesja',showDate(r.data))+(ok?(box('Realizacja',f(r.sigma_po,3)+'%')+box('Prognoza',f(r.sigma_prognoza,3)+'%')+box('P(wzrostu RV)',pct(r.p_wzrostu,1))+tag(r.trafienie?'Trafienie':'Błąd',r.trafienie?'g':'y')):tag(missing[r.status],'y'));
  slide.setAttribute('aria-valuetext',by('detail').innerText);
 }
 mark(st.point!==null&&st.point<rec.length?st.point:rec.findLastIndex(r=>r.status==='OK'));
 function hover(e){
  const b=by('trend').getBoundingClientRect();
  const i=Math.round(((e.clientX-b.left)*w/b.width-L)/(R-L)*(rec.length-1));
  mark(Math.min(rec.length-1,Math.max(i,0)));
 }
 by('trend').onpointermove=hover;by('trend').onpointerdown=hover;
 slide.oninput=()=>mark(+slide.value);
}
function home(){
 const a=summary('direction'),b=summary('level'),control=summary('direction','LOGIT');
 const best=group('directions').filter(x=>x.rank===1), threshold=group('directions').filter(x=>x.accuracy>=.75&&x.balanced>=.75).length;
 const pass=a.accuracy>=.75&&a.balanced>=.75;
 const pair=trainingPair(), note=st.h==='I60'?'Prognoza o 10.30 po pierwszej godzinie sesji. Zmienność od 10.30 do 11.30 porównujemy z tą samą godziną poprzedniej sesji.':st.h==='D1'?'Prognoza przed otwarciem. Zmienność podczas regularnej sesji porównujemy z poprzednią sesją.':'Prognoza przed otwarciem. Średnią wariancję z kolejnych '+st.h.slice(1)+' sesji porównujemy z poprzednim blokiem o tej samej długości.';
 const comp=[bar(st.direction+' · kierunek RV',a.accuracy,'mine'),bar('Trafność zbalansowana',a.balanced,'alt'),bar('Prosty logit',control.accuracy),bar('Stała klasa większościowa¹',Math.max(a.prevalence,1-a.prevalence))].join('');
 const compare=st.h==='I60'?T.checks.find(x=>x.period===st.period&&x.horizon===st.h&&x.variant==='OPEN_RATIO'):null;
 const extra=compare?`Na ${compare.n} wspólnych terminach prosta proporcja z pierwszej godziny daje ${pct(compare.accuracy)}, a ${compare.selected} ${pct(compare.base_accuracy)}. ${st.period==='both'?`Różnica ${pp(compare.delta)} ma przedział 95% od ${pp(compare.lower)} do ${pp(compare.upper)}. `:''}To dodatkowa kontrola po ocenie.`:'';
 const note2=st.h==='D20'?'Tylko '+summary('direction',st.direction,'forward_disjoint').n+' rozłącznych przyszłych bloków w obu latach. Za mało do wnioskowania.':st.h==='D5'?'Kolejne etykiety wykorzystują wspólne sesje. Oceniono '+summary('direction',st.direction,'forward_disjoint').n+' rozłącznych przyszłych bloków w obu latach.':st.h==='D1'?'Pełna sesja jest głównym horyzontem badania.':'Wynik godzinowy dotyczy jednej wybranej z góry godziny każdego dnia.';
 return `<div class="grid">${!pair?`<div class="callout line">Oglądasz własne porównanie po teście. ${btn('reset','Wróć do wyboru z treningu')}</div>`:''}
 ${metrics()}
 <div class="focus">${daysChart()}<article class="card">
 <div class="line"><h2>Kierunek zmiany</h2>${tag(pass?'Próg w próbie':'Poniżej progu',pass?'g':'y')}</div>
 <p class="sub">${esc(C[a.id].title)} · ${years[st.period]}</p>
 <div class="bars">${comp}</div>
 <p class="fine">Pionowa kreska oznacza 75%. ¹ Częstsza klasa w ocenianej próbie jest znana po fakcie.</p>
 <div class="topgap">${kv('Trafione wzrosty RV',a.tp+' / '+a.growth)}${kv('Poprawna prognoza braku wzrostu',a.tn+' / '+a.falling)}${kv('Oba progi ≥ 75%',threshold+' / '+group('directions').length+' modeli')}</div>
 <div class="topgap">${btn('tab','Otwórz ranking →','rank','solid')}</div></article></div>
 <div class="callout ${st.h==='I60'?'info':''}"><b>${note}</b> ${note2} ${extra} To odrębne zadanie od prognozy ceny i stopy zwrotu.</div>
 <div class="cols"><article class="card">
 <div class="line"><h2>Kontrola wyniku</h2>${tag('Oba lata')}</div>
 <p class="sub">${a.id} · rozdzielenie wyników rocznych i próby z rozłącznymi parami</p>
 ${table(['Próba','Trafienia','Trafność','Zbalansowana'],['2025','2026','both','complete','both_disjoint'].map(k=>{const r=summary('direction',a.id,k);return tr([periods[k],r.hits+' / '+r.n,pct(r.accuracy),pct(r.balanced)],k==='both'?'sel':'');}))}
 <p class="fine smallgap">W rozłącznych parach blok będący celem jednej prognozy nie może stać się odniesieniem następnej. Pobieramy pierwszy możliwy termin, a potem pomijamy wspólne sesje.</p>
 <div class="topgap">${btn('tab','Sprawdź stabilność →','tests','link')}</div></article>
 <article class="card"><div class="line"><h2>Dokładność poziomu</h2>${tag(years[st.period])}</div>
 <p class="sub">${b.id} · ${esc(C[b.id].title)}</p>
 ${kv('MAE log σ',f(b.mae_log,4))}${kv('RMSE log σ',f(b.rmse_log,4))}${kv('R² poza próbą względem średniej',pct(b.r2_train))}${kv('Strata kwantylowa',f(b.pinball,4))}${kv('Realizacje w paśmie 90%',pct(b.interval_hit))}
 <p class="fine topgap">Poziom i kierunek wybierano oddzielnie. Błędy poziomu nie są procentem trafień.</p></article></div>
 ${chooser()}
 <div class="callout ink"><b>Najwyższa trafność po ocenie · ${pct(best[0].accuracy)}</b> &nbsp;${best.slice(0,5).map(a=>a.id).join(', ')}${best.length>5?' i inne':''}. Tego maksimum nie używamy jako dowodu po wyborze spośród wielu prób. Do weryfikacji potrzebna jest nowa, niewidziana seria.</div>
 </div>`;
}
const dcols=[['rank','Miejsce',0],['accuracy','Trafność',pct],['balanced','Zbalans.',pct],['hits','Trafienia',0],['n','N',0],['mcc','MCC',3],['f1','F1',3],['auc','AUC',3],['brier','Brier ↓',4],['ece','ECE ↓',4],['precision','Precyzja',pct],['sensitivity','Czułość',pct],['specificity','Swoistość',pct],['predicted_up','Prognozy ↑',pct],['gain_logit','Δ logit',pp]];
const lcols=[['rank','Miejsce',0],['qlike','QLIKE ↓',4],['gain_har','Poprawa vs HAR',pct],['mae_log','MAE log σ ↓',4],['rmse_log','RMSE log σ ↓',4],['r2_train','R² OOS',pct],['r2_har','R² HAR',pct],['pinball','Pinball ↓',4],['interval_hit','Pasmo 90%',pct],['mae_sigma','MAE σ ↓',4],['n','N',0]];
const smallBetter=['rank','qlike','mae_log','mae_sigma','rmse_log','pinball','brier','ece','holm','id'];
const normalize=t=>String(t).toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'').replaceAll('ł','l');
function rankRows(){
 const k=st.kind, txt=normalize(st.text.trim());
 return group(dataFile(k)).filter(x=>{
  const c=C[x.id];
  return (!txt||normalize(x.id+' '+c.title+' '+c.group).includes(txt))&&(!st.group||st.group===c.group)&&(!st.local||!c.external)&&
   (!st.pass||(k==='direction'?x.accuracy>=.75&&x.balanced>=.75:x.gain_har>0));
 }).map(x=>({...x,title:C[x.id].title,family:C[x.id].group,external:C[x.id].external})).sort((a,b)=>{
  const l=a[st.sort],r=b[st.sort];
  const cmp=l===r?0:l==null?1:r==null?-1:(l>r?1:-1)*(st.asc?1:-1);
  return cmp||a.id.localeCompare(b.id);
 });
}
function rankTable(){
 const d=st.kind==='direction',rows=rankRows(),size=15,cols=d?dcols:lcols;
 const hdr=(k,t)=>btn('sort',t+(k===st.sort?st.asc?' ↑':' ↓':''),k);
 const heads=[hdr('id','Kod modelu'),'Nazwa',...cols.map(([k,t])=>hdr(k,t))];
 const entries=rows.slice(st.page*size,(st.page+1)*size).map(x=>{
  const current=x.id===st[st.kind],label=btn('model',(x.selected?'★ ':'')+esc(x.id),x.id,'id');
  const val=cols.map(([k,t,fmt])=>typeof fmt==='function'?fmt(x[k]):f(x[k],fmt));
  return tr([label,[esc(x.title),'wraptext wide'],...val],current?'sel':'');
 });
 return `<div class="line topgap"><p class="fine">${rows.length} modeli · ★ wybór przed oceną · kliknij kod, by porównać prognozy. Zieleń wyróżnia aktywny wiersz. Przewiń tabelę w bok, by zobaczyć wszystkie miary.</p>
 ${btn('csv','Pobierz ranking CSV','rank','',rows.length?'':'disabled')}</div>
 ${table(heads,entries)+pager('page',rows.length,st.page,size)}`;
}
function ranking(){
 const d=st.kind==='direction', all=group(dataFile(st.kind)),fixed=summary(st.kind,selected(st.kind)),leaders=all.filter(x=>x.rank===1);
 const choices=[...new Set(all.map(x=>C[x.id].group))].sort();
 const readout=x=>d?pct(x.accuracy):f(x.qlike,4);
 return `<div class="grid"><div class="card">
 <div class="line"><h2>${all.length} wariantów · ${labels[st.h]}</h2><div class="switch">${pick('kind',kinds,st.kind)}</div></div>
 <p class="sub">${years[st.period]} · ${fixed.n} wspólnych terminów. ${d?'Wzrost RV wystąpił w '+pct(fixed.prevalence)+' przypadków. Mierzony jest kierunek zmienności.':'Mniejsza strata QLIKE jest lepsza. Poprawa oznacza względne zmniejszenie straty, bez interpretacji finansowej.'}</p>
 <div class="callout ink topgap">Przed testem wybrano <b>${fixed.id} · ${readout(fixed)}</b>. Najlepszy wynik po teście wynosi <b>${readout(leaders[0])}</b> dla ${leaders.slice(0,5).map(a=>a.id).join(', ')}${leaders.length>5?' i innych':''}. Miejsce uwzględnia remisy w pełnej tabeli.</div>
 <div class="filters topgap">
 ${field('Wyszukaj model',search('text',st.text,'Kod lub nazwa modelu'),'grow')}
 ${field('Rodzina',control('group',st.group,choices,'Wszystkie rodziny'))}
 ${box('local',st.local,'Bez źródeł zewnętrznych')+box('pass',st.pass,d?'Oba progi ≥ 75%':'Lepszy od HAR-RV')}
 ${btn('clear','Wyczyść')}</div>
 <div id="ranking">${rankTable()}</div></div>
 ${chooser()}
 <div class="callout">Porównanie po obejrzeniu wyników służy analizie błędów. Ocena gotowości do wdrożenia wymaga nowych danych. ${btn('tab','Zobacz testy','tests','link')}</div></div>`;
}
function filteredDates(){
 return rowsDays().filter(x=>(!st.daySearch||x.data.includes(st.daySearch)||showDate(x.data).includes(st.daySearch))&&
  (!st.dayFilter||(st.dayFilter==='win'?x.trafienie===true:st.dayFilter==='miss'?x.trafienie===false:st.dayFilter==='unavailable'?x.status!=='OK':x.status===st.dayFilter)));
}
function dayTable(){
 const rows=filteredDates(),n=18;
 const sign=x=>x===null?'N/A':x==='UP'?'Wzrost':'Brak wzrostu';
 const fmt=v=>numeric(v)?f(v,3)+'%':'N/A';
 const data=rows.slice(st.dayPage*n,(st.dayPage+1)*n).map(x=>tr([showDate(x.data),x.trafienie===null?tag(missing[x.status],'y'):tag(x.trafienie?'Trafienie':'Błąd',x.trafienie?'g':'y'),
 pct(x.p_wzrostu),sign(x.prognoza),sign(x.wynik),fmt(x.sigma_przed),fmt(x.sigma_prognoza),fmt(x.sigma_po),fmt(x.q05),fmt(x.q95),showDate(x.koniec_utc)]));
 return `<div class="line topgap"><span class="sub">${rows.filter(x=>x.trafienie===true).length} trafień · ${rows.filter(x=>x.trafienie===false).length} błędów · ${rows.filter(x=>x.trafienie===null).length} bez oceny</span>${btn('csv','Pobierz prognozy CSV','days','',rows.length?'':'disabled')}</div>
 ${table(['Data','Ocena','P(wzrostu RV)','Prognoza','Wynik','σ przed','σ prognoza','σ po','Kwantyl 5%','Kwantyl 95%','Koniec'],data)+pager('dayPage',rows.length,st.dayPage,n)}`;
}
function days(){
 return `<div class="grid">${chooser()}
 <article class="card"><div class="line"><h2>Prognozy według daty</h2>${tag(labels[st.h]+' · '+years[st.period])}</div>
 <p class="sub">${st.h==='I60'?'Prognoza o 10.30 dla przedziału 10.30–11.30 ET.':'Prognoza tuż przed 09.30 ET.'} Próg oznaczenia wzrostu wynosi 50%. Poziomy σ podano w procentach, bez annualizacji. Późniejszy brak pomiaru pozostawia prognozę bez oceny.</p>
 <div class="filters topgap">${field('Filtr daty',search('daySearch',st.daySearch,'RRRR-MM lub DD.MM.RRRR'),'grow')}
 ${field('Status',control('dayFilter',st.dayFilter,[['OK','Ocenione'],['win','Trafienia'],['miss','Błędy'],['unavailable','Bez oceny'],...Object.entries(missing).slice(1)],'Wszystkie terminy'))}</div>
 <div id="daylist">${dayTable()}</div>
 <p class="fine topgap">Każdy termin występuje raz. Przy kilku brakach kolejność przyczyn jest stała. Najpierw brak odniesienia, potem koniec danych, następnie luka w przyszłym bloku. Plik CSV zawiera znaczniki czasu UTC.</p></article></div>`;
}
function calibration(){
 const rows=group('calibration').filter(x=>x.id===st.direction&&x.n>0);
 const w=350,h=220,L=40,R=325,T=13,B=192,x=a=>L+a*(R-L),y=b=>B-b*(B-T);
 let art='';
 for(const a of [0,.25,.5,.75,1]){
  art+=lineSvg(x(a),B,x(a),T)+lineSvg(L,y(a),R,y(a))+svgText(x(a),B+19,pct(a,0),'middle')+svgText(L-6,y(a)+4,pct(a,0),'end');
 }
 art+=lineSvg(L,B,R,T,'#7892a7','stroke-dasharray="4 4" stroke-width="1.5"');
 art+=rows.map(a=>`<circle cx="${x(a.average)}" cy="${y(a.observed)}" r="${2.8+Math.sqrt(a.n)*.55}" fill="#087662" stroke="#fff" fill-opacity=".85"><title>Prognoza ${pct(a.average)} · realizacja ${pct(a.observed)} · n = ${a.n}</title></circle>`).join('');
 const a=summary('direction');
 return `<article class="card"><div class="line"><h2>Kalibracja · ${st.direction}</h2>${tag(years[st.period])}</div>
 <p class="fine">X — prognozowane prawdopodobieństwo wzrostu RV. Y — faktyczna częstość. Rozmiar punktu zależy od liczby przypadków.</p>
 <div class="plot" style="max-width:395px;margin:9px auto"><svg role="img" aria-label="Wykres kalibracji w dziesięciu przedziałach" viewBox="0 0 ${w} ${h}">${art}</svg></div>
 <div class="line"><span>Brier <b>${f(a.brier,4)}</b></span><span>ECE <b>${f(a.ece,4)}</b></span><span>Log loss <b>${f(a.log_loss,4)}</b></span></div>
 <details class="topgap"><summary>Przedziały prawdopodobieństwa</summary>${table(['Przedział','N','P średnie','Częstość'],rows.map(b=>tr([pct(b.lower,0)+'–'+pct(b.upper,0),b.n,pct(b.average),pct(b.observed)])))}</details></article>`;
}
function confusion(){
 const a=summary('direction'),cell=(n,t,good=false)=>`<div class="cell ${good?'ok':''}"><b>${n}</b>${t}</div>`;
 return `<article class="card"><div class="line"><h2>Trafienia i błędy · ${a.id}</h2>${tag(years[st.period])}</div>
 <p class="fine">Wiersze oznaczają prognozę, kolumny oznaczają realizację.</p>
 <div class="matrix"><span></span><small>Wzrost</small><small>Brak wzrostu</small>
 <small>Wzrost</small>${cell(a.tp,'Trafienie',true)+cell(a.fp,'Fałszywy alarm')}
 <small>Brak wzrostu</small>${cell(a.fn,'Przeoczenie')+cell(a.tn,'Trafienie',true)}</div>
 ${kv('Udział wzrostów rzeczywistych',pct(a.prevalence))+kv('Udział prognoz wzrostu',pct(a.predicted_up))+kv('Czułość / swoistość',pct(a.sensitivity)+' / '+pct(a.specificity))+kv('F1 / MCC / AUC',f(a.f1,3)+' / '+f(a.mcc,3)+' / '+f(a.auc,3))}
 </article>`;
}
function testsTable(kind){
 const d=kind==='direction',a=hyp(kind),key=d?'error':'qlike',t=st[kind];
 const items=T.comparisons.filter(r=>r.id===t&&r.horizon===st.h&&r.metric===key);
 const glob=T.spa.filter(r=>r.horizon===st.h&&r.metric===key);
 const display=v=>d?pp(v):plus(v,4);
 const marks=items.map(x=>{
  const g=glob.find(z=>z.reference===x.reference),b=summary(kind,x.reference,'both');
  return tr([x.reference,d?pct(b.accuracy):f(b.qlike,4),[display(x.gain),color(x.gain)],
   a.infer?display(x.gain_lo)+' … '+display(x.gain_hi):'N/A',value(x.p_dm,4),value(x.p_gw,4),value(g.spa_p,4),value(g.rc_p,4)]);
 });
 return `<article class="card"><div class="line"><h2>${kinds[kind]} · ${t}</h2>${a.infer?tag(a.advantage?'Przewaga po korekcie':'Brak potwierdzenia po korekcie',a.advantage?'g':''):tag('INSUFFICIENT_DATA','y')}</div>
 <p class="sub">${d?'Trafność':'QLIKE'} · 95% CI &nbsp;<b>${ci(a,d)}</b> &nbsp;·&nbsp; p po korekcie Holma <b>${value(a.holm,4)}</b> &nbsp;·&nbsp; FDR-BY <b>${value(a.fdr_by,4)}</b> &nbsp;·&nbsp; w MCS <b>${a.infer?a.mcs?'tak':'nie':'N/A'}</b></p>
 ${table(['Odniesienie',d?'Trafność':'QLIKE','Różnica na korzyść modelu','95% CI różnicy','p DM','p GW','p SPA ¹','p RC ¹'],marks)}
 <p class="fine topgap">${d?'Różnica trafności w punktach procentowych.':'Różnica to QLIKE odniesienia pomniejszone o QLIKE modelu.'} ¹ SPA i White Reality Check odnoszą się do całego zbioru kandydatów względem danej kontroli. ${a.infer?'W zbiorze MCS pozostało '+glob[0].mcs_size+' z '+glob[0].members+' modeli.':'Za mało rozłącznych bloków do testów.'}</p></article>`;
}
function stability(){
 const order=['both','2025','2026','2025_within','2026_within','complete','forward_disjoint','both_disjoint','low','normal','high','tail_actual'];
 const rows=order.map(k=>{
  const a=summary('direction',st.direction,k),b=summary('level',st.level,k);
  return a?tr([periods[k],a.n,pct(a.prevalence),pct(a.accuracy),pct(a.balanced),f(a.mcc,3),f(b.qlike,4),pct(b.interval_hit)],k==='both'?'sel':''):tr([periods[k],0,'N/A','N/A','N/A','N/A','N/A','N/A']);
 });
 return `<article class="card"><div class="line"><h2>Stabilność w podpróbach</h2>${tag('Kierunek '+st.direction+' · poziom '+st.level,'b')}</div>
 ${table(['Próba','N','Wzrost RV','Trafność','Zbalansowana','MCC','QLIKE','Pasmo 90%'],rows)}
 <p class="sub topgap">Reżim przed prognozą wynika z tercyli poprzedniej RV w treningu. Skrajne realizacje wybieramy po fakcie powyżej 90. percentyla treningowego. Ten przekrój służy wyłącznie badaniu błędów. W wierszach „w granicach” wymagamy zakończenia prognozy w roku jej wydania.</p>
 <p class="fine">Rozłączne cele nie współdzielą przyszłych obserwacji. Rozłączne pary nie współdzielą również okresu odniesienia. Oba warianty zaczynają się od pierwszego dostępnego terminu.</p></article>`;
}
function sensitivity(){
 const checks=T.checks.filter(r=>r.horizon===st.h&&r.period==='both'&&r.variant!=='XGB_LOCAL_MATCH');
 const base=selected('direction'),phan=T.phase.filter(r=>r.horizon===st.h);
 const rows=checks.map(x=>tr([[variants[x.variant]||x.variant,'wraptext wide'],x.n,pct(x.base_accuracy),pct(x.accuracy),[pp(x.delta),color(x.delta)],
 numeric(x.lower)?pp(x.lower)+' … '+pp(x.upper):'N/A',x.won+' / '+x.lost]));
 const detail=st.h==='I60'?`<p>Reguła proporcji mnoży RV od 09.30 do 10.30 przez ${f(I.phases.I60.open.multiplier,4)}. To mediana stosunku RV drugiej godziny do pierwszej w treningu. Logit porównuje logarytmy dzisiejszego otwarcia i drugiej godziny poprzedniej sesji. Wymagamy pełnego otwarcia dla obu prostych reguł.</p>`:'';
 return `<article class="card"><div class="line"><h2>Dodatkowe kontrole · ${base}</h2>${tag('Po teście · bez selekcji','y')}</div>
 <p class="sub">W tej sekcji punktem odniesienia jest zawsze pierwotny wybór z treningu. Dodatkowe reguły dopasowano wyłącznie do danych sprzed 2025 roku. Porównujemy te same daty w każdej parze.</p>
 ${table(['Porównanie','N',base,'Kontrola','Różnica','95% CI','Wygrane / porażki'],rows)}
 <div class="sub topgap">${detail}<p>Wygrane i porażki liczymy tylko przy rozbieżnych prognozach. Przedziały pochodzą z bootstrapu blokowego i nie mają korekty za dodatkowe próby. Nie modyfikują wyników głównego eksperymentu.</p></div>
 <details class="topgap"><summary>Alternatywne początki rozłącznych par · ${base}</summary>
 <p class="sub">Tu utrzymujemy stały krok przez cały kalendarz, także w przypadku luk. W wyniku głównym wybieramy pierwszy możliwy termin po każdym bloku. Nie wybieramy najkorzystniejszego przesunięcia.</p>
 ${table(['Przesunięcie','Co ile sesji','N','Trafienia','Trafność'],phan.map(x=>tr([x.phase,x.step,x.n,x.hits,pct(x.accuracy)])))}</details></article>`;
}
function ablation(){
 const rows=T.ablation.filter(x=>x.horizon===st.h).sort((a,b)=>b.gain_retained-a.gain_retained);
 const b=hyp('level').infer;
 return `<article class="card"><div class="line"><h2>Wkład grup cech</h2>${tag('Stała regresja Ridge')}</div>
 <p class="sub">Dodatnia różnica oznacza mniejszy błąd QLIKE. Dodanie porównuje rozszerzenie z podstawowymi opóźnieniami. Zachowanie porównuje pełny model z wariantem bez danej grupy. To osobny eksperyment i nie mierzy wagi cech w dowolnie wybranym modelu.</p>
 ${table(['Grupa','Po dodaniu','Po zachowaniu','95% CI zachowania','2025','2026'],rows.map(x=>tr([[esc(x.title),'wraptext wide'],plus(x.gain_added,4),[plus(x.gain_retained,4),color(x.gain_retained)],b?plus(x.retained_lower,4)+' … '+plus(x.retained_upper,4):'N/A',plus(x.retain_2025,4),plus(x.retain_2026,4)])))}
 <p class="fine smallgap">Przedziały punktowe bez korekty za sprawdzanie grup. Podstawa i pełny model mają odpowiednio QLIKE ${f(rows[0].base,4)} i ${f(rows[0].expanded,4)}.</p></article>`;
}
function tests(){
 const sets=T.intervals.filter(x=>x.horizon===st.h&&x.period===st.period);
 return `<div class="grid">${chooser()}${metrics()}<div class="cols">${confusion()+calibration()}</div>
 <section class="card"><h3>Osobna kontrola przedziałów 90% · HAR-RV</h3><p class="sub">${years[st.period]} · udział realizacji w przedziale z kalibracji konforemnej, oddzielnej od wykresu kwantylowego. Dopasowanie do 2023 roku, kalibracja w 2024 roku.</p>
 ${kv('Kalibracja stała',pct(sets.find(x=>x.calibration==='fixed').coverage))+kv('Adaptacja zakończona przed testem',pct(sets.find(x=>x.calibration==='adaptive_training').coverage))}</section>
 <div class="callout"><b>Dalsze testy dotyczą łącznie lat 2025–2026.</b> Wyniki roczne są opisowe. Stacjonarny bootstrap wykorzystuje 5 000 powtórzeń i bloki o średniej długości ${hyp('level').block} sesji. Dla każdej próby do korekty Holma wchodzi największe jednostronne p z porównań DM z kontrolami. Rodzina obejmuje ${f(T.hypotheses.length,0)} prób. Nawet przewaga względem kontroli nie potwierdza jeszcze przekroczenia 75%.</div>
 ${stability()+testsTable('direction')+testsTable('level')+sensitivity()+ablation()}</div>`;
}
const states={MODEL:'Estymacja lub prognoza',FEATURE:'Cecha lub miara',ADAPTED:'Wariant ograniczony',PROCEDURE:'Procedura',TRAIN_ONLY:'Aktualizacje w treningu',DATA_BLOCKED:'Brak danych',HOLD:'Do osobnego testu',GATED:'Sieci po walidacji'};
function ideas(){
 const txt=normalize(st.catSearch.trim());
 return T.catalog.filter(x=>(!st.catStatus||x.status===st.catStatus)&&(!st.catFamily||x.family===st.catFamily)&&
 (!txt||normalize(Object.values(x).join(' ')).includes(txt)));
}
function ideaList(){
 const rows=ideas(),n=14;
 const items=rows.slice(st.catPage*n,(st.catPage+1)*n).map(x=>{
  const ids=x.ids.split(' ').filter(Boolean);
  return tr([x.no,[`<b>${esc(x.name)}</b><br><span class="fine">${esc(x.family)}</span>`,'wraptext wide'],
   tag(x.status,['DATA_BLOCKED','GATED','HOLD'].includes(x.status)?'y':x.status==='MODEL'?'g':'b'),
   [esc(x.note),'wraptext wide'],[ids.length?ids.map(id=>btn('idea',esc(id),id,'id')).join(' '):'—','wraptext'],
   [esc(x.data),'wraptext']]);
 });
 return `<div class="line topgap"><span class="sub">Odnośniki do kodów otwierają wariant w zakładce z testami.</span>${btn('csv','Pobierz katalog CSV','catalog','',rows.length?'':'disabled')}</div>
 ${table(['Nr','Metoda','Status','Uwagi','Powiązane modele','Potrzebne dane'],items)+pager('catPage',rows.length,st.catPage,n)}`;
}
function catalog(){
 const counts=Object.entries(states).map(([v,name])=>[v,name,T.catalog.filter(x=>x.status===v).length]);
 return `<div class="grid"><article class="card">
 <div class="line"><h2>Katalog 250 metod i procedur</h2>${tag('Numeracja lokalna','b')}</div>
 <p class="sub">Katalog opracowano na podstawie przesłanego opisu. Zachowano zakresy rodzin. Dokładna kolejność w obrębie grup może różnić się od pierwotnego arkusza, którego nie było w zestawie danych.</p>
 <div class="tiles topgap">${counts.map(([v,n,c])=>btn('state',`<div class="line">${tag(v,v==='MODEL'?'g':'')}<b>${c}</b></div><div class="fine smallgap">${n}</div>`,v,st.catStatus===v?'solid':'')).join('')}</div>
 <p class="sub topgap">Pozycja może opisywać miarę, rodzinę modeli, źródło danych lub procedurę oceny. Nie należy sumować tych kategorii jako liczby wytrenowanych modeli. Jedna metoda może wystąpić w kilku wariantach.</p>
 <div class="filters topgap">${field('Wyszukaj w katalogu',search('catSearch',st.catSearch,'Np. HARQ, wavelet, 031'),'grow')}
 ${field('Rodzina',control('catFamily',st.catFamily,[...new Set(T.catalog.map(x=>x.family))],'Wszystkie rodziny'))}
 ${field('Stan',control('catStatus',st.catStatus,Object.keys(states),'Wszystkie stany'))}
 ${btn('catClear','Wyczyść')}</div><div id="cataloglist">${ideaList()}</div>
 </article></div>`;
}
function data(){
 const data=T.dates.filter(x=>st.period==='both'||x.session_date.startsWith(st.period));
 const rows=Object.keys(labels).map(h=>{
  const ds=data.filter(x=>x.horizon===h),n=key=>ds.filter(x=>x.reason===key).length;
  return tr([labels[h],ds.length,ds.filter(x=>x.issued).length,n('OK'),n('PREVIOUS_GAP'),n('FUTURE_GAP'),n('HORIZON_END'),ds.filter(x=>x.complete).length],st.h===h?'sel':'');
 });
 const fold=T.folds.filter(x=>x.horizon===st.h);
 return `<div class="grid details"><article class="card"><div class="line"><h2>Kontrola danych</h2>${tag(years[st.period])}</div>
 <p>Jedna prognoza na planowany termin, oddzielnie dla każdego horyzontu. Wszystkie warianty oceniamy na tych samych datach. Brak wyniku pozostaje niedostępny.</p>
 ${table(['Horyzont','Plan','Wydano','Oceniono','Brak odniesienia','Luka w celu','Koniec danych','Pełne M1'],rows)}
 <p class="fine topgap">Wydanie zależy od poprzedniego bloku. Ocena wymaga także przyszłego pomiaru. Braki klasyfikujemy w kolejności trzech kolumn. Pełne M1 są dodatkową kontrolą jakości obu bloków.</p>
 </article>
 <div class="cols"><article class="card"><h2>Co mierzymy</h2>
 <p>USA500IDXUSD to CFD ze źródła użytkownika. Indeks kasowy SPX, kontrakt ES, fundusz SPY oraz VIX są osobnymi seriami. Zmiany RV nie mówią, czy cena wzrośnie.</p>
 <p>Tworzymy środek BID i ASK w tej samej minucie. W czasie sesji XNYS sumujemy kwadraty procentowych logarytmicznych zmian ceny co pięć minut. Pierwszą ceną jest otwarcie sesji. Zmienność σ to pierwiastek z RV. Przy 5 i 20 sesjach bierzemy pierwiastek ze średniej RV w bloku.</p>
 <p>Wzrost oznacza RV ściśle większą niż w poprzednim bloku. Horyzont godzinowy dotyczy zawsze 10.30–11.30 w Nowym Jorku względem tej samej godziny poprzedniego dnia sesyjnego. Pozostałe prognozy powstają tuż przed 09.30 i wykorzystują ostatnią zamkniętą świecę M5 do 09.25.</p>
 <p>Nie dodajemy nocy. Uwzględniamy zmianę czasu, święta i sesje skrócone. Braków końcowych cen M5 nie uzupełniamy. Część modeli korzysta z dodatkowych cech M1.</p></article>
 <article class="card"><h2>Źródła i ograniczenia</h2>
 <p>Kwotowania minutowe BID i ASK z dwóch prywatnych archiwów. Godziny dotyczą Nowego Jorku, dane źródłowe są w UTC. Kalendarz służy wyznaczeniu okien analizy tego CFD.</p>
 <p>Dodatkowe dane obejmują poprzednie zamknięcia 15 indeksów Cboe, w tym VIX, VIX9D, VIX3M, VIX6M i VIX1Y, a po inauguracji również VIX1D. Używamy poprzednich rentowności obligacji skarbowych USA z opóźnieniem do pięciu dni oraz minionych dat publikacji CPI, raportów o zatrudnieniu i decyzji Fed.</p>
 <p>Rzeczywiste godziny publikacji i pierwotne wersje serii dziennych są nieznane. Dane z tej samej daty są wyłączone. VIX jest dzienny. Brakuje pełnej powierzchni opcji SPX, zdarzeń w arkuszu zleceń i konsensusu makro.</p>
 <p>Ocena dotyczy jakości prognoz. Ten moduł nie oblicza zysku, kosztów transakcji ani przewagi nad S&amp;P 500 Total Return.</p></article></div>
 <article class="card"><h2>Trening i ocena</h2>
 <p>Trening obejmuje lata 2020–2024. W treningu zastosowano sześć półrocznych podziałów w dwóch wersjach, z rosnącą historią oraz z ruchomym oknem do 756 sesji. Wybór odbył się na podstawie prognoz spoza treningu danego okna w latach 2023–2024. Etykiety zachodzące na ocenę są wyłączone, a dodatkowy odstęp wynosi jedną sesję. Parametry i kalibracja pozostają zamrożone do końca oceny. Stan filtrów może reagować na nowe, już znane obserwacje.</p>
 <p>Modele poziomu generują też prawdopodobieństwa kierunku na podstawie rozkładu błędów historycznych z okien treningowych. Dodatkowe klasyfikatory prognozują bezpośrednio kierunek zmiany RV. Główny horyzont to pełna sesja. Cele kierunkowe wymagają jednocześnie co najmniej 75% trafności i trafności zbalansowanej przy pełnym pokryciu wspólnych dat.</p>
 <p>Rok wyznacza data prognozy. Dane kończą się 1 grudnia 2026 roku. Okres historyczny był wcześniej badany w osobnym zadaniu ceny. Do niezależnej walidacji potrzebny jest jeszcze nieoglądany okres.</p>
 <details class="topgap"><summary>Podziały treningu dla horyzontu ${labels[st.h]}</summary>
 ${table(['Okno','Próba','Ostatnia etykieta','Odstęp','Pierwsza prognoza'],fold.map(x=>tr([x.fold,x.train_n,showDate(x.last_training_label),showDate(x.embargo),showDate(x.decision)])))}</details></article>
 <div class="cols"><article class="card"><h2>Jak czytać liczby</h2>
 <p><b>QLIKE</b> to średnia z r − ln(r) − 1, gdzie r oznacza iloraz rzeczywistej i prognozowanej wariancji. MAE i RMSE dotyczą logarytmu σ. R² OOS porównuje błąd kwadratowy z błędem wobec średniej treningowej. Może być ujemny.</p>
 <p><b>Zbalansowana trafność</b> jest średnią skuteczności dla każdej z dwóch klas. MCC mierzy korelację klasyfikacji z wynikiem. AUC ocenia rozdzielenie klas. Brier i ECE są lepsze przy niższych wartościach. Próg decyzji wynosi 0,5.</p>
 <p><b>Pasmo 90%</b> wykorzystuje kwantyle 5% i 95% reszt. Nie jest przedziałem ufności średniego błędu. Strata kwantylowa agreguje kwantyle 5%, 50% oraz 95% log σ.</p>
 </article><article class="card"><h2>Audyt obliczeń</h2>
 ${kv('Zaplanowane wiersze',f(I.sql.rows,0))+kv('Ocenione prognozy kierunku',f(I.sql.scored,0))+kv('Agregaty SQL',f(I.sql.level_groups+I.sql.sign_groups,0))+kv('Rozbieżności SQL',I.sql.differences)+kv('Rozbieżności etykiet',Object.values(I.label_checks).reduce((s,x)=>s+x.disagreements,0))}
 <p class="fine topgap">SHA-256 zamrożonego manifestu</p><p class="mono fine">${esc(I.seal)}</p>
 <p class="fine">Modele wybrano przed wyliczeniem wyników tego eksperymentu. Dodatkowe kontrole nie weszły do selekcji. Raport działa lokalnie i nie przesyła danych.</p>
 </article></div></div>`;
}
function render(){
 head();
 by('view').innerHTML=({home,rank:ranking,days,tests,catalog,data}[st.tab])();
 const tab=by('tabs').querySelector('[aria-pressed=true]');
 const p=by('tabs'), r=tab.getBoundingClientRect(),b=p.getBoundingClientRect();
 if(r.left<b.left||r.right>b.right)p.scrollLeft+=r.left-b.left-8;
 if(st.tab==='home')drawPath();
}
function resetPages(){st.page=st.dayPage=st.catPage=0;}
function selectNewPeriod(){st.point=null;resetPages();}
function refreshList(k){
 if(k==='text'||k==='page'||k==='sort'){by('ranking').innerHTML=rankTable();return;}
 if(k==='catSearch'||k==='catPage'){by('cataloglist').innerHTML=ideaList();return;}
 if(k==='daySearch'||k==='dayPage'){by('daylist').innerHTML=dayTable();return;}
 render();
}
function handle(e){
 const b=e.target.closest('button[data-a]');
 if(!b||b.disabled)return;
 const k=b.dataset.a,v=b.dataset.v;
 if(k==='csv'){
  const task=v==='rank'?rankRows():v==='catalog'?ideas():filteredDates();
  download(v==='catalog'?'katalog':v+'_'+st.h+'_'+st.period+'_'+(v==='rank'?st.kind:st.direction+'_'+st.level),task);
  return;
 }
 if(k==='sort'){st.asc=st.sort===v?!st.asc:smallBetter.includes(v);st.sort=v;st.page=0;refreshList(k);return;}
 if(['catPage','dayPage','page'].includes(k)){
  st[k]=+v;refreshList(k);
  const el=by(k==='page'?'ranking':k==='catPage'?'cataloglist':'daylist');
  if(el.getBoundingClientRect().top<0)el.scrollIntoView({block:'start'});return;
 }
 if(k==='clear')Object.assign(st,{page:0,group:'',text:'',local:false,pass:false});
 if(k==='catClear')Object.assign(st,{catPage:0,catSearch:'',catFamily:'',catStatus:''});
 if(k==='state'){st.catStatus=st.catStatus===v?'':v;st.catPage=0;}
 if(k==='reset')chooseModels();
 if(k==='period'){st.period=v;selectNewPeriod();}
 if(k==='h'){st.h=v;chooseModels();selectNewPeriod();if(st.tab==='catalog')st.tab='home';}
 if(k==='kind'){st.kind=v;st.group='';st.pass=false;st.page=0;st.sort=v==='direction'?'accuracy':'qlike';st.asc=v==='level';}
 if(k==='model'||k==='idea'){
  if(k==='model')st[st.kind]=v;
  else{st.direction=v;if(C[v].use==='both')st.level=v;}
  st.tab=k==='model'?'home':'tests';st.point=null;
 }
 if(k==='tab')st.tab=v;
 render();
 if(k==='tab'||k==='model'||k==='idea')window.scrollTo(0,0);
}
function change(e){
 const el=e.target,k=el.dataset.change;if(!k)return;
 st[k]=el.type==='checkbox'?el.checked:el.value;
 if(['group','pass','local'].includes(k))st.page=0;
 if(k==='catStatus'||k==='catFamily')st.catPage=0;
 if(k==='dayFilter')st.dayPage=0;
 render();
}
function type(e){
 const el=e.target,k=el.dataset.input;if(!k)return;
 st[k]=el.value;resetPages();refreshList(k);
}
async function start(){
 try{
  if(typeof DecompressionStream==='undefined')throw Error('Zaktualizuj przeglądarkę do bieżącej wersji.');
  const raw=atob(by('payload').textContent.trim());
  const bytes=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
  by('payload').remove();
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const pack=await new Response(stream).json();
  T={};S=pack.series;I=pack.info;lookup={};
  for(const [k,v] of Object.entries(pack.tables)){
   T[k]=v.data.map(vals=>Object.fromEntries(v.columns.map((c,i)=>[c,vals[i]])));
   if(['directions','levels','calibration'].includes(k)){
    lookup[k]={};for(const row of T[k])(lookup[k][row.horizon+'|'+row.period]??=[]).push(row);
   }
  }
  C=Object.fromEntries(T.cards.map(x=>[x.id,x]));
  if(T.catalog.length!==250||T.hypotheses.length!==Object.keys(labels).length*(T.cards.length+T.cards.filter(a=>a.use==='both').length))throw Error('Niekompletny zbiór tabel.');
  chooseModels();by('app').hidden=false;by('loading').hidden=true;
  render();
  by('app').addEventListener('click',handle);by('app').addEventListener('change',change);by('app').addEventListener('input',type);
  window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(drawPath,100);});
  document.documentElement.dataset.ready='true';
 }catch(e){
  by('app').hidden=true;by('loading').hidden=false;
  by('loading').textContent='Nie udało się odczytać raportu. Pobierz pełny HTML i otwórz go w aktualnym Edge, Chrome lub Firefox. '+e.message;
  console.error(e);
 }
}
start();
