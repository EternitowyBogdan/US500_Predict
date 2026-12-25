'use strict';
const by=id=>document.getElementById(id);
const esc=v=>String(v??'').replace(/[<>"'&]/g,k=>({'<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;','&':'&amp;'}[k]));
const numeric=Number.isFinite;
const nf=Array.from({length:10},(_,i)=>new Intl.NumberFormat('pl-PL',{minimumFractionDigits:i,maximumFractionDigits:i}));
const f=(x,n=2)=>numeric(x)?nf[n].format(x):'N/A';
const pct=(x,n=2)=>numeric(x)?f(100*x,n)+'%':'N/A';
const signed=(x,n)=>numeric(x)?(x>0?'+':'')+f(x,n):'N/A';
const pp=x=>numeric(x)?signed(100*x,2)+' pp':'N/A';
const date=t=>t?t.slice(0,10).split('-').reverse().join('.'):'N/A';
const pval=x=>numeric(x)?x<.0001?'<0,0001':f(x,4):'N/A';
const blank='N/A';
const labels={I60:'60 minut',D1:'1 sesja',D5:'5 sesji',D20:'20 sesji'};
const subtitles={I60:'10.30–11.30 ET',D1:'Pełna sesja',D5:'Średnia RV z 5 sesji',D20:'Średnia RV z 20 sesji'};
const years={both:'2025–2026','2025':'2025','2026':'2026'};
const tasks={direction:'Kierunek',level:'Poziom'};
const blocks={home:'Porównanie',rank:'Ranking',days:'Sesje',tests:'Wiarygodność',catalog:'Katalog 250',rules:'Protokół'};
const periods={both:'Cały okres',2025:'2025',2026:'2026',complete:'Pełne minuty',forward_disjoint:'Rozłączne cele',both_disjoint:'Rozłączne pary',low:'Niska RV przed',normal:'Średnia RV przed',high:'Wysoka RV przed',tail_actual:'Skrajna RV po'};
const reasons={OK:'Oceniono',PREVIOUS_GAP:'Brak poprzedniego bloku',FUTURE_GAP:'Luka w celu',HORIZON_END:'Koniec danych'};
const cols={direction:'directions',level:'levels'};
const metrics={direction:'error',level:'qlike'};
const S={h:'I60',year:'both',kind:'direction',tab:'home',left:'',right:'',point:null,search:'',filter:'',phase:'',sort:'rank',desc:false,page:0,day:'',status:'',cat:'',cs:''};
let T,C,I,F,data,downloads=[],timer;
const isDir=()=>S.kind==='direction';
const same=(r,year=S.year,h=S.h)=>r.horizon===h&&r.period===year;
const getRows=(year=S.year,h=S.h)=>T[cols[S.kind]].filter(r=>same(r,year,h));
const picked=(k,year=S.year,h=S.h)=>getRows(year,h).find(r=>r.id===k);
const stat=k=>T.hypotheses.find(r=>r.horizon===S.h&&r.id===k&&r.metric===metrics[S.kind]);
const num=r=>r?(isDir()?r.accuracy:r.qlike):null;
const value=r=>isDir()?pct(num(r)):f(num(r),4);
const core=(h=S.h)=>I.primary[h][S.kind];
const extra=(h=S.h)=>I.extra[h][S.kind];
const setChoices=()=>{S.left=core();S.right=extra();S.point=null};
const yes=(a,b)=>a===b?'true':'false';
const flag=(s,cl='')=>`<span class="flag ${cl}">${esc(s)}</span>`;
const btn=(a,t,v='',cl='')=>`<button data-a="${a}" data-v="${esc(v)}" class="${cl}">${esc(t)}</button>`;
const tabs=(a,vs,key)=>Object.entries(vs).map(([v,t])=>`<button data-a="${a}" data-v="${v}" aria-pressed="${yes(v,key)}">${esc(t)}</button>`).join('');
const options=(dict,init)=>Object.entries(dict).map(([k,v])=>`<option value="${esc(k)}" ${init===k?'selected':''}>${esc(v)}</option>`).join('');
const select=(key,label,dict,init,cls='')=>`<label class="${cls}"><span class="filter-label">${esc(label)}</span><select data-k="${key}">${options(dict,init)}</select></label>`;
const search=(id,s,label)=>`<label class="grow"><span class="filter-label">${esc(label)}</span><input type="search" data-q="${id}" autocomplete="off" value="${esc(s)}"></label>`;
const table=(heads,rows)=>`<div class="table" tabindex="0"><table><thead><tr>${heads.map(s=>' <th>'+s+'</th>').join('')}</tr></thead><tbody>${rows.join('')||'<tr><td class="left" colspan="'+heads.length+'">Brak wierszy dla wybranego filtra.</td></tr>'}</tbody></table></div>`;
const tr=(fields,active=false)=>`<tr class="${active?'sel':''}">${fields.map(x=>typeof x==='object'&&x!==null?' <td class="wraptext wide">'+x.text+'</td>':' <td>'+x+'</td>').join('')}</tr>`;
const metric=(name,big,detail,sub='',color='')=>`<div class="metric"><div class="label">${esc(name)}</div><div class="big ${color}">${esc(big)}</div><div class="sub">${esc(detail)}</div><div class="fine">${esc(sub)}</div></div>`;
const kv=(name,val)=>`<div class="kv"><span>${esc(name)}</span><b>${esc(val)}</b></div>`;
const span=x=>x===null?'N/A':esc(x);
const hitTxt=r=>isDir()?r.hits+' / '+r.n+' trafień':'Błąd log σ · MAE '+f(r.mae_log,3);
const activeIds=()=>getRows().map(r=>r.id);
const timeRows=()=>T.dates.filter(r=>r.horizon===S.h&&(S.year==='both'||r.session_date.startsWith(S.year)));
function roster(){
 const ids=activeIds();
 return Object.fromEntries([...new Set([core(),extra(),'R2_BASE','HAR','VIX_FIT',...ids.sort()])].filter(k=>C[k]&&ids.includes(k)).map(k=>[k,k+' · '+C[k].title]));
}
function compareTools(){
 const ids=roster();
 return `<div class="card filters" style="padding:13px 15px">
 <div class="switch" aria-label="Cel prognozy">${tabs('kind',tasks,S.kind)}</div>
 ${select('left','A · pierwszy model',ids,S.left,'grow')}${select('right','B · drugi model',ids,S.right,'grow')}
 ${btn('reset','Wybory treningowe')}</div>`
}
function frame(){
 by('years').innerHTML=tabs('year',years,S.year);
 by('horizons').innerHTML=Object.entries(labels).map(([h,v])=>{
  const r=picked(core(h),S.year,h);
  return `<button data-a="h" data-v="${h}" aria-pressed="${yes(h,S.h)}"><b>${v}</b><span class="rate">${value(r)}</span><small>${subtitles[h]}</small></button>`
 }).join('');
 by('context').textContent=(isDir()?'Trafność kierunku zmienności':'QLIKE · mniej znaczy lepiej')+' · wybór I serii · '+years[S.year]+' · '+(S.h==='I60'?'decyzja o 10.30':'decyzja przed 09.30')+' ET';
 by('tabs').innerHTML=tabs('tab',blocks,S.tab);
}
function getPath(key,id){
 const series=F[S.h],j=series[key+'_ids'].indexOf(id);
 return series[key].map(row=>row[j]??null);
}
function makeDays(){
 const p=['probability','level'].map(k=>[getPath(k,S.left),getPath(k,S.right)]);
 const days=T.dates.filter(r=>r.horizon===S.h);
 return days.map((d,i)=>{
   const a=p[0][0][i],b=p[0][1][i],sa=p[1][0][i],sb=p[1][1][i];
   const loss=x=>{if(!d.eligible||!numeric(x))return null;const ratio=d.target/(x*x);return ratio-Math.log(ratio)-1};
   const hit=q=>d.eligible&&numeric(q)?Number((q>=.5)===(d.actual===1)):null;
   return {date:d.session_date.slice(0,10),eligible:d.eligible,reason:d.reason,actual:d.actual,
           previous:numeric(d.previous)?Math.sqrt(d.previous):null,real:numeric(d.target)?Math.sqrt(d.target):null,
           a,b,sa,sb,hitA:hit(a),hitB:hit(b),lossA:loss(sa),lossB:loss(sb)};
 }).filter(d=>S.year==='both'||d.date.startsWith(S.year));
}
function comparison(){
 const a=picked(S.left),b=picked(S.right),main=S.left===core()&&S.right===extra();
 const diff=isDir()?a.accuracy-b.accuracy:b.qlike-a.qlike;
 const advantage=isDir()?pp(diff):signed(diff,4);
 const count=T.counts.find(r=>same(r));
 const kpis=metric('A  ·  '+S.left,value(a),hitTxt(a),isDir()?'Zrównoważona '+pct(a.balanced):'Pokrycie 90% · '+pct(a.interval_hit),'good')
 +metric('B  ·  '+S.right,value(b),hitTxt(b),isDir()?'Zrównoważona '+pct(b.balanced):'Pokrycie 90% · '+pct(b.interval_hit),'blue')
 +metric('Przewaga A nad B',advantage,isDir()?signed(a.hits-b.hits,0)+' poprawnych wskazań':'Spadek średniej straty QLIKE','Na tych samych datach')
 +metric('Pokrycie kalendarza',pct(a.calendar_coverage,1),a.n+' z '+a.scheduled+' terminów','Każdy model · 100% ocenialnych');
 const fav=compareContext();
 const reg=stat(S.left);
 const all=getRows(),rank=all.filter(r=>r.rank===1),ind=picked(S.left,'both_disjoint');
 const low=isDir()?1-reg.hi:reg.lo,hi=isDir()?1-reg.lo:reg.hi;
 const ci=reg.infer?(isDir()?pct(low)+' – '+pct(hi):f(low,4)+' – '+f(hi,4)):'Za mało bloków';
 const test=T.hypotheses.filter(x=>x.horizon===S.h&&x.metric===metrics[S.kind]&&x.advantage).length;
 return `<div class="grid">${compareTools()}<div class="kpis">${kpis}</div>
 <div class="focus"><div class="card"><div class="line"><h2>${isDir()?'Trafność od początku okresu':'Średnia strata QLIKE od początku okresu'}</h2>${flag(main?'Wybory z treningu':'Porównanie własne',main?'g':'b')}</div>
 <div class="legend"><span><i class="sample pred"></i>A · ${esc(S.left)}</span><span><i class="sample" style="background:#355bd2"></i>B · ${esc(S.right)}</span><span>${isDir()?'Linia przerywana · próg 75%':'Niższa wartość jest lepsza'}</span></div>
 <div id="chart" class="chart"></div><input id="cursor" type="range" min="0" max="${data.length-1}" aria-label="Dzień prognozy">
 <div class="daycard" id="day" aria-live="polite"></div><p class="fine smallgap">Przesuń suwak lub wskaż dzień. Wykres zaczyna się po 10 ocenach. Luki w danych pozostają bez wyniku.</p></div>
 <aside class="card"><div class="line"><h2>Ocena dowodów</h2>${flag('HOLD','y')}</div><p class="sub">Dla A · oba lata łącznie</p>
 ${kv('Przedział 95%',ci)}${kv('Rozłączne cele',reg.disjoint)}${kv('Rozłączne pary',ind?value(ind)+' · n = '+ind.n:blank)}
 ${kv('p po korekcie Holma',reg.infer?pval(reg.holm):blank)}${kv('Przewaga po korekcie',reg.infer?test+' z '+all.length:'Brak testu')}
 <p class="callout topgap">${fav}</p>${btn('tab','Porównaj z kontrolami →','tests','link topgap')}</aside></div>
 <div class="cols"><article class="card"><h2>Wybrane w treningu</h2><p class="sub">Na których danych opiera się wybór?</p>
 ${['primary','extra'].map((key,i)=>{const k=I[key][S.h][S.kind],t=C[k];return `<div class="topgap line">${flag(i?'Seria II':'Seria I',i?'b':'g')}<b>${esc(k)} · ${value(picked(k))}</b></div><p>${esc(t.note)}</p>`}).join('')}
 <p class="fine topgap">Seria II powstała po poznaniu wyników serii I. Obie dotyczą danych historycznych. Użycie tego samego rynku nie daje niezależnego potwierdzenia.</p></article>
 <article class="card"><div class="line"><h2>Po obejrzeniu wyników</h2>${flag('Opisowe','y')}</div>
 ${kv(isDir()?'Maksimum trafności':'Minimum QLIKE',value(rank[0]))}${kv('Identyfikatory',rank.map(r=>r.id).join(' · '))}
 ${isDir()?kv('Oba progi 75%*',count.both_75+' / '+count.models)+kv('Różne serie wskazań',count.unique_paths):kv('Modele poziomu',all.length)}
 <p class="fine smallgap">${isDir()?'* Trafność zwykła i zrównoważona. ':''}Maksimum lub minimum za wybrany okres obciążone jest selekcją. Wybór sprzed testu pozostaje ten sam.</p>${btn('tab','Zobacz pełny ranking →','rank','link topgap')}</article></div>
 </div>`;
}
function compareContext(){
 if(S.h==='D20')return 'Jedynie 11 rozłącznych przyszłych bloków w obu latach. W 2026 r. aż 42 z 44 obserwacji to wzrosty. Próg 75% nie wystarcza do wnioskowania.';
 if(S.h==='I60'&&isDir())return 'Prosta proporcja z pierwszej godziny również przekracza 75%. Na wspólnych datach przedział przewagi XGB nad tą regułą obejmuje zero.';
 if(S.h==='D1'&&isDir())return 'W całym badaniu żadna prognoza zmienności na pełną sesję nie osiągnęła 75% trafności. Wynik godzinowy ma inną definicję i późniejszą godzinę decyzji.';
 if(S.h==='D1')return 'Po korekcie przewagę nad kontrolami zachowało kilka zespołów modeli. Wynik dotyczy błędu prognozy wariancji. Nie potwierdza rentowności.';
 if(S.h==='D5')return 'Nakładające się bloki współdzielą sesje. Wysoka zmienność na początku okresu wyraźnie pogarszała trafność kierunku wyboru z I serii.';
 return 'Błędy poziomu i trafność kierunku mierzą różne właściwości. Przedziały 90% są empiryczne. Sprawdź ich rzeczywiste pokrycie.';
}

function plot(){
 const node=by('chart');
 if(!node||!data?.length)return;
 const W=Math.max(230,node.clientWidth),H=W<470?213:230;
 const L=47,R=W-9,top=13,B=H-24;
 const mul=isDir()?100:1;
 const x=i=>L+i*(R-L)/(data.length-1);
 let n=0,sa=0,sb=0;
 const pts=data.map(d=>{
  if(!d.eligible)return null;
  sa+=isDir()?d.hitA:d.lossA;sb+=isDir()?d.hitB:d.lossB;n++;
  return n>=10?[sa/n*mul,sb/n*mul]:null
 });
 const vals=pts.filter(Boolean).flat();
 if(isDir())vals.push(75);
 const bottom=Math.min(...vals),high=Math.max(...vals),pad=Math.max(isDir()?2:.01,.10*(high-bottom));
 const upper=Math.min(isDir()?100:Infinity,high+pad),lower=Math.max(0,bottom-pad);
 const y=u=>B-(B-top)*(u-lower)/Math.max(1.e-7,upper-lower);
 const bits=[`<svg role="img" aria-label="Wynik narastająco" viewBox="0 0 ${W} ${H}">`];
 for(let i=0;i<5;i++){
  const u=lower+i*(upper-lower)/4;
  bits.push(`<path d="M${L} ${y(u)}H${R}" stroke="#e2eaed"/><text x="${L-7}" y="${y(u)+4}" text-anchor="end">${f(u,isDir()?1:2)}${isDir()?'%':''}</text>`)
 }
 if(isDir())bits.push(`<path d="M${L} ${y(75)}H${R}" stroke="#b37c24" stroke-dasharray="4 4"/>`);
 const t=W<400?2:W<700?4:6;
 for(let j=0;j<t;j++){
  const i=Math.round((data.length-1)*j/(t-1));
  bits.push(`<text x="${x(i)}" y="${H-3}" text-anchor="${j===0?'start':j===t-1?'end':'middle'}">${date(data[i].date).slice(3)}</text>`)
 }
 for(const k of [1,0]){
   let d='',breakLine=true;
   pts.forEach((v,i)=>{if(!v){breakLine=true;return}d+=(breakLine?'M':'L')+x(i).toFixed(2)+' '+y(v[k]).toFixed(2)+' ';breakLine=false});
   if(d)bits.push(`<path d="${d}" fill="none" stroke="${k?'#355bd2':'#007666'}" stroke-width="2.15" stroke-linecap="round" stroke-linejoin="round"/>`)
 }
 bits.push(`<path id="marker" d="M0 ${top}V${B}" stroke="#668091" stroke-dasharray="3 3"/><g id="dots"></g></svg>`);
 node.innerHTML=bits.join('');
 const ruler=by('cursor');
 const show=i=>{
  S.point=i;ruler.value=i;
  by('marker').setAttribute('transform','translate('+x(i)+' 0)');
  const obs=data[i],pair=pts[i];
  by('dots').innerHTML=pair?pair.map((v,k)=>`<circle cx="${x(i)}" cy="${y(v)}" r="4" stroke="white" fill="${k?'#355bd2':'#007666'}"/>`).join(''):'';
  const unit=(name,val)=>`<div><small>${esc(name)}</small><b>${esc(val)}</b></div>`;
  const direction=obs.eligible?(obs.actual?'Wzrost':'Bez wzrostu'):reasons[obs.reason];
  const format=(pr,sig)=>isDir()?pct(pr,1):pct(sigmaRate(sig),3);
  by('day').innerHTML=unit('Sesja',date(obs.date))+unit(isDir()?'Kierunek RV':'Realizacja σ',isDir()?direction:pct(sigmaRate(obs.real),3))+
   unit((isDir()?'P(wzrost) ':'σ ')+S.left,format(obs.a,obs.sa))+unit((isDir()?'P(wzrost) ':'σ ')+S.right,format(obs.b,obs.sb))+
   unit('Wynik A / B do tej daty',pair?pair.map(v=>isDir()?f(v,1)+'%':f(v,3)).join(' / '):blank)
 };
 ruler.oninput=()=>show(Number(ruler.value));
 const go=e=>{const r=node.getBoundingClientRect();const i=Math.round(((e.clientX-r.left)*W/r.width-L)/(R-L)*(data.length-1));show(Math.min(data.length-1,Math.max(0,i)))};
 node.querySelector('svg').onpointermove=e=>{if(e.pointerType==='mouse')go(e)};
 node.querySelector('svg').onclick=go;
 show(S.point??data.findLastIndex(d=>d.eligible));
}
function sigmaRate(v){return numeric(v)?v/100:null}
function changes(){
 S.page=0;S.sort='rank';S.desc=false;S.search='';S.phase='';S.filter='';S.status='';S.day='';
}
function pager(n,size){
 const hi=Math.max(0,Math.ceil(n/size)-1);S.page=Math.max(0,Math.min(hi,S.page));
 return `<div class="pager"><span class="sub">${n?S.page*size+1:0}–${Math.min(n,(S.page+1)*size)} z ${n}</span><div class="row"><button data-a="page" data-v="${S.page-1}" ${S.page===0?'disabled':''}>← Poprzednia</button><button data-a="page" data-v="${S.page+1}" ${S.page>=hi?'disabled':''}>Następna →</button></div></div>`
}
const ord=(title,key)=>btn('sort',title+(S.sort===key?(S.desc?' ↓':' ↑'):''),key);
function sorted(rows){
 return [...rows].sort((a,b)=>{
 const x=a[S.sort],y=b[S.sort];
 if(x==null||y==null)return x==null?(y==null?0:1):-1;
 return (S.desc?-1:1)*(typeof x==='string'?x.localeCompare(y,'pl'):x-y)||a.id.localeCompare(b.id)
 })
}
function rankView(){
 const families=Object.fromEntries([...new Set(T.cards.map(x=>x.family))].sort().map(g=>[g,g]));
 return `<div class="grid">${compareTools()}<div class="card">
 <div class="line"><h2>${isDir()?'Trafność wzrostu lub braku wzrostu':'Jakość prognozy wariancji'}</h2>${btn('csv','Pobierz widoczne wyniki · CSV')}</div>
 <p class="sub">Kliknij nagłówek, aby posortować. Wybierz A lub B, aby porównać dwie metody. Filtr uwzględnia wszystkie strony.</p>
 <div class="filters topgap">${search('search',S.search,'Wyszukaj model lub ID')+select('phase','Zakres',{'':'Obie serie',1:'Seria I',2:'Seria II','lead':'Wybory treningowe',proof:'Po korekcie · oba lata'},S.phase)+select('filter','Rodzina',{'':'Wszystkie',...families},S.filter)}</div><div id="rows"></div>
 <p class="fine topgap">Wybór treningowy obowiązuje dla danego zadania i horyzontu. Ranga dotyczy całej listy. Obniżenie QLIKE jest poprawą. Korekta Holma i przedziały 95% obejmują cały test, bez osobnego wnioskowania dla pojedynczych lat.</p>
 </div></div>`
}
function rankRows(){
 const rows=getRows().map(r=>({...r,title:C[r.id].title,family:C[r.id].family,adjusted:stat(r.id).holm,proof:stat(r.id).advantage}));
 const keep=sorted(rows.filter(r=>(!S.filter||S.filter===r.family)&&(!S.phase||S.phase===String(r.cycle)||(S.phase==='lead'&&(r.selected||r.earlier))||(S.phase==='proof'&&r.proof))&&
     [r.title,r.family,r.id].join(' ').toLowerCase().includes(S.search.toLowerCase())));
 const heads=[ord('Model','id'),ord('Ranga','rank'),ord('Seria','cycle'),ord('Nazwa','title'),'Do pary',ord('N','n')];
 const fields=isDir()?[['Trafność','accuracy',pct],['Trafienia','hits',v=>f(v,0)],['Zrównow.','balanced',pct],['MCC','mcc'],['F1','f1'],['AUC','auc'],['Brier ↓','brier'],['ECE ↓','ece']]:
   [['QLIKE ↓','qlike'],['Δ vs HAR','gain_har',pct],['MAE log σ','mae_log'],['RMSE log σ','rmse_log'],['R² vs HAR','r2_har'],['Pinball ↓','pinball'],['Pokrycie 90%','interval_hit',pct]];
 if(S.year==='both')fields.push(['Holm p','adjusted',pval]);
 const nav=pager(keep.length,14);
 downloads=keep.map(r=>({...r,horyzont:S.h,okres:S.year,korekta:'Oba lata · 1640 prób'}));
 by('rows').innerHTML=table([...heads,...fields.map(([title,k])=>ord(title,k))],keep.slice(S.page*14,S.page*14+14).map(r=>
   tr([`<span class="id">${esc(r.id)}</span>`,r.rank,r.cycle===1?'I':'II',{text:esc(r.title)+' '+(r.earlier||r.selected?flag('wybór','g'):'')},
     btn('asA','A',r.id)+' &nbsp; '+btn('asB','B',r.id),r.n,...fields.map(([,k,fmt])=>fmt?fmt(r[k]):f(r[k],4))],r.id===S.left||r.id===S.right)))+nav
}
function dayView(){
 return `<div class="grid">${compareTools()}<div class="card">
 <div class="line"><h2>Dziennik prognoz</h2>${btn('csv','Pobierz sesje · CSV')}</div>
 <p class="sub">Wartości σ są w procentach. Każdy wiersz odpowiada jednej dacie wydania prognozy. Zaokrąglenia służą tylko prezentacji.</p>
 <div class="filters topgap">${search('day',S.day,'Data, np. 2025-07 lub 03.07')+select('status','Warunek',{'':'Wszystkie',valid:'Ocenione',skip:'Brak etykiety',onlyA:'Trafił tylko A',onlyB:'Trafił tylko B',both:'Oba trafienia',miss:'Oba błędy'},S.status)}</div>
 <div id="rows"></div><p class="fine topgap">Kolumny z prawdopodobieństwem i oceną znaku są dostępne również dla prognoz poziomu. W tabeli uwzględniono wszystkie terminy kalendarzowe wybranego okresu.</p></div></div>`
}
function dayRows(){
 const rows=data.filter(d=>(d.date+' '+date(d.date)).includes(S.day)&&(!S.status||({valid:d.eligible,skip:!d.eligible,onlyA:d.hitA===1&&d.hitB===0,onlyB:d.hitB===1&&d.hitA===0,both:d.hitA===1&&d.hitB===1,miss:d.hitA===0&&d.hitB===0})[S.status]));
 const nav=pager(rows.length,16);
 downloads=rows.map(d=>({...d,horyzont:S.h,model_a:S.left,model_b:S.right}));
 const mark=t=>!numeric(t)?blank:t?flag('Trafienie','g'):flag('Błąd','y');
 by('rows').innerHTML=table(['Sesja','Wynik','σ przed','σ po','P ↑ A','P ↑ B','Ocena A','Ocena B','σ A','σ B','QLIKE A','QLIKE B'],rows.slice(S.page*16,S.page*16+16).map(d=>tr([
 date(d.date),d.eligible?(d.actual?'Wzrost':'Bez wzrostu'):reasons[d.reason],pct(sigmaRate(d.previous),3),pct(sigmaRate(d.real),3),pct(d.a,1),pct(d.b,1),
 mark(d.hitA),mark(d.hitB),pct(sigmaRate(d.sa),3),pct(sigmaRate(d.sb),3),f(d.lossA,4),f(d.lossB,4)
 ])))+nav
}

function testView(){
 const pair=[S.left,S.right],r=stat(S.left);
 const feature=r=>isDir()?pct(r.balanced,1):f(r.rmse_log,3);
 const groups=Object.entries(periods).map(([v,name])=>{
    const a=picked(S.left,v),b=picked(S.right,v);
    return tr([name,a?.n??0,value(a),a?feature(a):blank,value(b),b?feature(b):blank],v==='both')
 });
 const control=T.comparisons.filter(x=>x.horizon===S.h&&x.id===S.left&&metrics[S.kind]===x.metric);
 const gain=x=>isDir()?pp(x):signed(x,4);
 const other=T.comparisons.filter(x=>x.horizon===S.h&&x.id===S.right&&metrics[S.kind]===x.metric);
 downloads=[...control,...other];
 const comparisons=table(['Odniesienie','Poprawa A','95% od','95% do','DM p','GW p','Poprawa B'],control.map((m,i)=>tr([esc(m.reference),gain(m.gain),m.infer?gain(m.gain_lo):blank,m.infer?gain(m.gain_hi):blank,pval(m.p_dm),pval(m.p_gw),gain(other[i].gain)],m.reference==='R2_BASE')));
 const mcs=T.spa.filter(x=>x.horizon===S.h&&metrics[S.kind]===x.metric);
 const checks=T.checks.filter(r=>r.horizon==='I60'&&r.period==='both'&&['OPEN_RATIO','OPEN_LOGIT','XGB_NO_EOD','XGB_NO_OPEN'].includes(r.variant));
 const current=T.calibration.filter(x=>same(x)&&x.id===S.left);
 const cTable=isDir()?`<div class="card"><h2>Kalibracja A · ${years[S.year]}</h2><p class="sub">Średnie prawdopodobieństwo i zaobserwowany udział wzrostów w danym koszyku.</p>${table(['Zakres','Liczba','Prognoza','Faktycznie'],current.map(m=>tr([m.bin*10+'–'+(m.bin+1)*10+'%',m.n,pct(m.predicted),pct(m.observed)])))}</div>`:
 `<div class="card"><h2>Zakres niepewności · ${years[S.year]}</h2><p class="sub">Pokrycie empirycznego przedziału 5–95% oraz błędy kwantylowe. Niższa strata jest lepsza.</p>${table(['Model','Pokrycie','P05','P50','P95'],pair.map(k=>{const x=picked(k);return tr([k,pct(x.interval_hit),f(x.q05_loss,4),f(x.median_loss,4),f(x.q95_loss,4)])}))}</div>`;
 return `<div class="grid">${compareTools()}
 <div class="card"><div class="line"><h2>Przewaga nad odniesieniami · oba lata</h2>${btn('csv','Pobierz porównania · CSV')}</div>
 <p class="sub">Dodatnia różnica oznacza ${isDir()?'wyższą trafność w punktach procentowych':'spadek straty QLIKE'}. Granice 95% i wartości p w tabeli dotyczą A, bez korekty. Są to porównania kierunkowe DM i warunkowe GW.</p>
 ${comparisons}
 <div class="cols topgap">${pair.map(k=>{const x=stat(k);return `<div class="card"><h3>${esc(k)}</h3>${kv('Holm · 1 640 prób',pval(x.holm))}${kv('Benjamini–Yekutieli',pval(x.fdr_by))}${kv('Pozostaje w zbiorze MCS',x.infer?(x.mcs?'Tak':'Nie'):blank)}${kv('Przewaga po korekcie',x.infer?(x.advantage?'Tak':'Nie'):blank)}</div>`}).join('')}</div>
 <p class="callout topgap">${r.infer?'Kontrola obejmuje też prosty model R2_BASE. Odróżnij nową rodzinę 1 640 prób od wcześniejszej korekty dla 1 248 hipotez. Dodatni wynik porównania nie daje niezależnego potwierdzenia.':'Za mało rozłącznych bloków do wiarygodnego wnioskowania. Nie przyznajemy statusu potwierdzenia.'}</p>
 </div>
 <div class="card"><h2>Wrażliwość na okres i reżim</h2><p class="sub">Niska, średnia i wysoka RV odnoszą się do poprzedniego bloku. Skrajna RV po prognozie to diagnoza znana dopiero po wyniku.</p>
 ${table(['Próba','N','A · '+S.left,isDir()?'Zrównow. A':'RMSE A','B · '+S.right,isDir()?'Zrównow. B':'RMSE B'],groups)}
 </div>${S.h==='I60'&&isDir()?`<div class="card"><h2>Dodatkowe kontrole XGB · oba lata</h2><p class="sub">Diagnostyka po wyniku I serii. Porównanie na identycznych datach. OPEN_RATIO mnoży RV pierwszej godziny przez historyczną proporcję ustaloną w treningu.</p>
 ${table(['Wariant','N','XGB','Wariant','Przewaga XGB','95% od','95% do'],checks.map(x=>tr([x.variant,x.n,pct(x.base_accuracy),pct(x.accuracy),pp(x.delta),pp(x.lower),pp(x.upper)])))}</div>`:''}
 <div class="cols">${cTable}<div class="card"><h2>Cała rodzina modeli · oba lata</h2><p class="sub">Test SPA i White Reality Check dotyczą całego zbioru kandydatów względem odniesienia. MCS wskazuje liczbę modeli bez podstaw do wykluczenia.</p>
 ${table(['Odniesienie','SPA p','White p','MCS'],mcs.map(x=>tr([x.reference,pval(x.spa_p),pval(x.rc_p),x.infer?x.mcs_size+' / '+x.members:blank])))}
 <p class="fine topgap">Bootstrap stacjonarny · 5 000 powtórzeń. Średnia długość bloku · ${r.block} sesji. Bramki nie oceniają rentowności.</p></div></div></div>`;
}
function catView(){
 const states=Object.fromEntries([...new Set(T.catalog.map(r=>r.status))].sort().map(k=>[k,k+' · '+T.catalog.filter(t=>t.status===k).length]));
 return `<div class="grid"><div class="kpis">${metric('Katalog','250','Unikatowe pozycje','Numeracja lokalna')+metric('Wykorzystane','189','W tym cechy i kontrole','52 oznaczone adaptacje','good')+metric('Braki danych','36','DATA_BLOCKED','Bez sztucznych zastępników')+metric('Późniejszy etap','25','GATED','Modele neuronowe')}</div>
 <div class="card"><div class="line"><h2>Mapa metod</h2>${btn('csv','Pobierz katalog · CSV')}</div>
 <p class="sub">Katalog odtworzono z opisu. Pozycja może być cechą, pomiarem, procedurą lub rodziną metod. Część pozycji prowadzi do kilku wariantów. Lokalna numeracja w obrębie grup może się różnić od pierwotnego arkusza.</p>
 <div class="filters topgap">${search('cat',S.cat,'Numer, ID, nazwa, dane lub opis')+select('cs','Klasyfikacja',{'':'Wszystkie',...states},S.cs)+select('phase','Etap wdrożenia',{'':'Obie serie i oczekujące','1':'Seria I','2':'Seria II','0':'Oczekujące'},S.phase)}</div>
 <div id="rows"></div><p class="fine topgap">ADAPTED — metoda w ograniczonej postaci. TRAIN_ONLY — aktualizacja w okresie treningowym. FEATURE — obliczana cecha. PROCEDURE — kontrola. Kliknij powiązany identyfikator, aby zobaczyć jego wynik.</p></div></div>`
}
function catRows(){
 const keep=T.catalog.filter(x=>(!S.cs||S.cs===x.status)&&(!S.phase||String(x.cycle)===S.phase)&&Object.values(x).join(' ').toLowerCase().includes(S.cat.toLowerCase()));
 downloads=keep;
 const nav=pager(keep.length,12);
 by('rows').innerHTML=table(['Nr','Metoda','Status','Seria','Warianty','Dane','Zakres'],keep.slice(S.page*12,S.page*12+12).map(x=>{
  const link=x.ids.split(/\s+/).filter(Boolean).map(k=>C[k]?btn('inspect',k,k):esc(k)).join(' ');
  return tr([x.no,{text:`<b>${esc(x.name)}</b><br><span class="fine">${esc(x.family)}</span>`},flag(x.status,x.cycle===0?'y':x.status==='ADAPTED'?'b':'g'),x.cycle===0?'—':x.cycle===1?'I':'II',{text:link||'—'},{text:esc(x.data)},{text:esc(x.note)}])
 }))+nav;
}
function rules(){
 return `<div class="grid details"><div class="card"><div class="line"><h2>Jak czytać dwa badania</h2>${flag('INSUFFICIENT_DATA','y')}</div>
 <p><b>Cel badawczy.</b> Oceniana jest zmienność jednego CFD USA500IDXUSD. Wzrost zmienności nie mówi, czy cena wzrośnie. Prognoza nie jest zleceniem ani symulacją zarobku.</p>
 <p><b>Seria I.</b> 148 modeli poziomu i 16 dodatkowych klasyfikatorów, czyli 164 warianty kierunku. Selekcja i kalibracja wyłącznie w treningu 2020–2024. Daty rynku 2025 i 2026 były wcześniej oglądane w innych analizach.</p>
 <p><b>Seria II.</b> Po wyniku I serii sprawdzono 48 wcześniej odłożonych podejść ilościowych oraz odniesienie R2_BASE. Każdy model wybrany w tej serii został wskazany na danych do końca 2024 r. Wynik ma charakter retrospektywny. Nie jest świeżą walidacją.</p>
 <p><b>Porównywalność.</b> 213 wariantów kierunku i 197 poziomu, cztery horyzonty, jeden kalendarz i jeden zestaw etykiet. W ocenie łącznej ponownie obliczono korekty dla 1 640 prób i poszerzono kontrole o R2_BASE. Wcześniejszy raport zachowuje pierwotną rodzinę 1 248 prób.</p></div>
 <div class="cols"><div class="card"><h2>Pomiar</h2>
 <p>Środek BID i ASK na otwarciu oraz zamknięciach M5. RV to suma kwadratów procentowych zmian logarytmicznych. Zmienność σ jest pierwiastkiem z RV. Przy dłuższych horyzontach najpierw uśredniamy dzienne wariancje.</p>
 <ul><li>I60 · o 10.30 prognoza do 11.30, porównana z tą samą godziną poprzedniej sesji.</li><li>D1, D5, D20 · przed otwarciem prognoza dla kolejnego bloku sesji w porównaniu z poprzednim blokiem. Ostatnie zamknięcie M5 o 09.25.</li><li>Bez sesji nocnej w etykiecie. Brak wymaganego punktu w dowolnym bloku wyklucza datę. Rok według terminu prognozy.</li></ul></div>
 <div class="card"><h2>Źródła i ograniczenia</h2><p>Eksporty M1 BID i ASK użytkownika. Kalendarz XNYS z uwzględnieniem świąt i DST. Cboe, Treasury, Fed i BLS z opóźnieniem co najmniej do kolejnego dnia. Wykorzystywany jest dzienny VIX. Historia rzeczywistej publikacji i rewizji jest niepełna.</p>
 <p>Dane o powierzchni opcji, rzeczywistym przepływie zleceń i zaskoczeniach makro wymagają osobnego źródła. Nie tworzono zastępników z cen. Brak świeżego okresu i potwierdzenia na papierze.</p></div></div>
 <div class="card"><h2>Miary, niepewność i próg</h2>
 <p>Klasa wzrostu wymaga ściśle większej RV. Na podstawie kalibracji lub klasyfikatora wskazujemy wzrost od 0,5. Zrównoważona trafność daje równą wagę obu klasom. MCC to korelacja oznaczeń kierunku. AUC ocenia porządkowanie, Brier i ECE oceniają jakość prawdopodobieństw. Niższy wynik Brier i ECE jest lepszy.</p>
 <p>QLIKE = Y/F − ln(Y/F) − 1 dla zaobserwowanej wariancji Y i prognozy F. Niższa wartość jest lepsza. MAE, RMSE i kwantyle dotyczą log σ. Przedziały 95% powstały w bootstrapie blokowym. Dla 20 sesji wnioskowanie jest wstrzymane.</p>
 <p>75% może wynikać częściowo z porównania z poprzednią znaną wartością. Dla niezależnych obserwacji z tego samego ciągłego rozkładu reguła powrotu do mediany ma oczekiwaną trafność 75%, nawet bez nowej informacji o przyszłym poziomie. Konieczne są silne odniesienia.</p></div>
 <div class="card"><h2>Odtworzenie i audyt</h2>
 <p>Dwa warianty okna treningowego i sześć kolejnych półroczy. Usuwamy nakładające się etykiety, stosujemy sesję przerwy. Wybory według wyników wewnętrznych z lat 2023–2024. Wagi i progi nie zmieniają się na danych testowych.</p>
 ${kv('Terminy × horyzonty × modele',f(I.sql.rows,0))}${kv('Ocenione prognozy kierunku',f(I.sql.scored,0))}${kv('Przeliczone agregaty SQL',f(I.sql.level_groups+I.sql.sign_groups,0))}${kv('Rozbieżności',I.sql.differences)}
 <p class="fine topgap">Skróty SHA-256 manifestów w kolejności serii</p>${I.locked.map(t=>`<p class="mono fine">${esc(t)}</p>`).join('')}
 </div></div>`
}

function refreshList(){
 if(S.tab==='rank')rankRows();
 if(S.tab==='days')dayRows();
 if(S.tab==='catalog')catRows();
}
function render(){
 downloads=[];
 frame();data=makeDays();
 by('view').innerHTML=({home:comparison,rank:rankView,days:dayView,tests:testView,catalog:catView,rules})[S.tab]();
 refreshList();plot();
}
function download(){
 if(!downloads.length)return;
 const header=Object.keys(downloads[0]);
 const cell=x=>{
   if(x==null)return blank;
   const val=typeof x==='number'?String(x).replace('.',','):String(x);
   return '"'+val.replaceAll('"','""')+'"';
 };
 const lines=[header.join(';'),...downloads.map(row=>header.map(k=>cell(row[k])).join(';'))];
 const url=URL.createObjectURL(new Blob(['\ufeff',lines.join('\r\n')],{type:'text/csv;charset=utf-8'}));
 const link=document.createElement('a');link.href=url;
 link.download='US500_'+S.tab+'_'+S.h+'_'+S.year+'_'+S.kind+'.csv';
 link.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
function handle(e){
 const b=e.target.closest('button[data-a]');if(!b)return;
 const a=b.dataset.a,v=b.dataset.v;
 if(a==='csv'){download();return}
 if(a==='page'){S.page=Number(v);refreshList();return}
 if(a==='sort'){S.desc=S.sort===v?!S.desc:['hits','accuracy','mcc','balanced','f1','auc','r2_har','gain_har'].includes(v);S.sort=v;S.page=0;refreshList();return}
 if(a==='tab'){S.tab=v;changes();S.cat='';S.cs=''}
 if(a==='h'){S.h=v;setChoices();changes()}
 if(a==='kind'){S.kind=v;setChoices();changes()}
 if(a==='reset'){setChoices();changes()}
 if(a==='year'){S.year=v;S.point=null;S.page=0}
 if(a==='asA'||a==='asB'||a==='inspect'){
   if(!isDir()&&!C[v].level){S.kind='direction';setChoices()}
   if(a==='asB')S.right=v;else S.left=v;
   S.tab='home';changes();
 }
 render();
 if(a==='asA'||a==='asB'||a==='inspect')by('tabs').scrollIntoView({block:'start'});
}
function change(e){
 const key=e.target.dataset.k;if(!key)return;
 S[key]=e.target.value;S.page=0;
 if(key==='left'||key==='right'){render();return}
 refreshList();
}
function type(e){const key=e.target.dataset.q;if(key){S[key]=e.target.value;S.page=0;refreshList()}}
async function start(){
 try{
  if(typeof DecompressionStream==='undefined')throw Error('Zaktualizuj przeglądarkę do bieżącej wersji.');
  const raw=atob(by('payload').textContent.trim());
  const bytes=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
  by('payload').remove();
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  const pack=await new Response(stream).json();
  T={};I=pack.info;F=pack.curves;
  for(const [k,v] of Object.entries(pack.tables)){
   T[k]=v.data.map(vals=>Object.fromEntries(v.columns.map((c,i)=>[c,vals[i]])));
  }
  C=Object.fromEntries(T.cards.map(x=>[x.id,x]));
  if(T.catalog.length!==250||T.hypotheses.length!==I.trials||T.cards.length!==213)throw Error('Niekompletna tabela.');
  setChoices();by('app').hidden=false;by('loading').hidden=true;
  render();
  by('app').addEventListener('click',handle);by('app').addEventListener('change',change);by('app').addEventListener('input',type);
  window.addEventListener('resize',()=>{clearTimeout(timer);timer=setTimeout(plot,100)});
  document.documentElement.dataset.ready='true';
 }catch(e){
  by('app').hidden=true;by('loading').hidden=false;
  by('loading').textContent='Nie udało się odczytać raportu. Pobierz pełny HTML i otwórz go w aktualnym Edge, Chrome lub Firefox. '+e.message;
  console.error(e);
 }
}
start();

