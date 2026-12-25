/* Optional in-page research extension. All scores and labels are provided locally by the exporter. */
extra=(()=>{
 const captions={full:'Zamknięcie',t15:'15 minut',t60:'1 godzina',t240:'4 godziny'};
 const family={M:'Markow',W:'Falki',X:'Hybrydy'};
 const groupNames={M:'Łańcuchy Markowa',W:'Transformaty falkowe',X:'Markow i falki'};
 const state={focus:'',key:'full',group:'all',order:'hits',page:0};
 const label=k=>captions[k],mkpanel=k=>D.mw.sizes[k];
 const joint=k=>D.panels[mkpanel(k)];
 const titleId=id=>esc(spec(id).title);
 const highlight=(id,txt='')=>act('mwFocus',id,txt||esc(id),'id');
 const periods=()=>records(D.mw.score).filter(r=>r.horizon===state.key&&r.period===S.yr);
 const description=(s,k)=>s===k.choice?'Wybór treningowy':s===k.best?'Lider po teście':'Wybrany do porównania';
 function selectPanel(k,reset=true){
  state.key=k;
  subgroup(mkpanel(k));
  if(reset||!D.mw.ids.includes(state.focus))state.focus=D.mw.choices[k].choice;
  S.key=state.focus;state.page=0
 }
 function init(){
  if(!D.mw)throw Error('Missing local extension');
  tabs[0][1]='Badanie bazowe';
  tabs.unshift(['mw','Markow i falki','M3 13h3l3-9 5 16 3-10 2 3h2 M3 20h4']);
  for(const [k,v] of Object.entries(D.mw.sizes))names[v]='Łącznie · '+captions[k].toLowerCase();
  S.tab='mw';selectPanel('full');S.cash=state.focus
 }
 function changeExtra(action,v){
  if(action==='tab'&&v==='mw'){
   if(S.panel!==mkpanel(state.key))selectPanel(state.key,false);
   S.tab='mw';render(true);return true
  }
  if(action==='tab'&&v==='rank'&&S.tab==='mw')subgroup(mkpanel(state.key));
  if(action==='tab'&&v==='days'&&S.tab==='mw'){S.key=state.focus;S.day='';S.dayPage=0;S.dir='all'}
  if(action==='tab'&&v==='cash'&&S.tab==='mw'&&state.key==='full'){S.cash=state.focus;S.weekPage=0}
  if(action==='year')state.page=0;
  if(!action.startsWith('mw'))return false;
  let scroll='';
  switch(action){
    case 'mwH':selectPanel(v);S.tab='mw';state.group='all';scroll='top';break;
    case 'mwFocus':if(!D.mw.ids.includes(v))return true;S.key=state.focus=v;scroll='focus';break;
    case 'mwOrder':state.order=v;state.page=0;break;
    case 'mwGroup':state.group=v;state.page=0;break;
    case 'mwPage':state.page=+v;scroll='models';break;
    case 'mwRanking':subgroup(mkpanel(v));S.tab='rank';scroll='top';break;
    case 'mwExplore':
     state.group=v;state.page=0;scroll='models';break;
    default:return false
  }
  render(scroll==='top');
  if(scroll&&scroll!=='top')document.getElementById('mw-'+scroll)?.scrollIntoView({block:'start'});
  return true
 }
 function book(id){
  const k=D.mw.choices.full, own=Object.values(k.by_family), wins=D.mw.summary.full[S.yr];
  const ids=[...new Set([k.choice,...own,wins.best,D.panels.full.chosen])];
  if(!D.mw.ids.includes(id))return {ids};
  const weekly=records(D.mw.week).filter(v=>v.id===id);
  const a=[D.finance.origin,...D.dates], last=S.yr==='both'?a.length-1:a.findLastIndex(d=>d.startsWith(S.yr));
  const d=new Date(a[last]+'T00:00:00Z');d.setUTCDate(d.getUTCDate()-7);
  const past=a.indexOf(d.toISOString().slice(0,10)), cash=curve(id), fund=records(D.finance.reference);
  const edge=past<0?null:100*(cash[last]/cash[past]-fund[last].SPY_NAV_TR/fund[past].SPY_NAV_TR);
  return {choice:k.choice,ids,weekly,weeklyId:id,roll:{edge_pp:edge}}
 }
 function headline(m,c,b,a5){
  const n=D.mw.ids.length;
  return title('Łańcuchy Markowa i falki',`Trening 2020–2024 &nbsp; · &nbsp; Bez douczania &nbsp; · &nbsp; Test od ${date(D.dates[dates()[0]])} do ${date(D.dates[dates().at(-1)])}`)+
  `<div class="between tagline"><div class="row">${segment('mwH',Object.entries(captions),state.key)}</div><div class="row">${tag(n+' nowych modeli','green')}${tag(m.distinct+' różnych serii')}${act('mwRanking',state.key,'Ranking '+num(meta().models)+' wariantów '+icon('next'),'btn')}</div></div>`+
  `<div class="cards">
  ${card('Wybór z treningu',pct(c.acc),`<b>${c.id}</b> · ${c.hits} z ${c.n} sesji<br>${pp(c.delta_A5)} względem A5`,'dark',icon('lock'))}
  ${card('Najlepszy nowy po teście',pct(b.acc),`<b>${esc(m.ties.slice(0,2).join(' i '))}${m.ties.length>2?' + '+(m.ties.length-2):''}</b> · ${b.hits} z ${b.n} sesji<br>${pp(b.delta_A5)} względem A5`)}
  ${card('Model odniesienia A5',pct(a5.acc),`${a5.hits} z ${a5.n} sesji<br>Zawsze wzrost · ${pct(loc('UP').acc)}`)}
  ${card('Cel trafności',pct(.75,0),`Potrzeba ${m.required} z ${m.n} trafień<br>Cel osiągnęło ${m.hits75} z ${n} nowych modeli`,'',tag(m.hits75?'Osiągnięty':'Nieosiągnięty',m.hits75?'green':'amber'))}</div>`
 }
 function statusBars(r){
  const labels=[['Wzrosty',r.tp,loc('UP').hits,r.recall_up,C[0]],['Spadki',r.tn,meta().n-loc('UP').hits-r.zero,r.recall_down,C[1]]];
  return labels.map(([s,h,n,x,c])=>`<div style="margin:12px 0 16px"><div class="between"><strong>${s}</strong><span>${h} / ${n} &nbsp; <b>${pct(x,1)}</b></span></div><div style="margin-top:7px;background:#e6eef0;border-radius:6px;overflow:hidden;height:10px"><div style="height:100%;width:${100*x}%;background:${c};border-radius:6px"></div></div></div>`).join('')
 }
 function mainPlot(r,m){
  const idx=dates(true), desc=description(r.id,m), option=options('mwFocus',D.mw.ids.map(x=>[x,x+' · '+family[x[0]]]),r.id,'Porównywany model');
  const contrast=r.id!==m.best?m.best:m.choice!==r.id?m.choice:'A4';
  const lines=[r.id,'A5',contrast].map((k,i)=>({name:k+(k===m.best?' · lider':k==='A5'?' · kontrola':''),color:C[i],values:sequence(k,idx)}));
  const tools=segment('chart',[['acc','Narastająco'],['roll','63 sesje']],S.chart);
  return `<div id="mw-focus" class="main-grid">${panel(head('Trafność w czasie',S.chart==='acc'?'Od 20. ocenionej sesji':'Okno 63 ocenionych sesji',tools)+
   plot(idx.map(i=>D.dates[i]),lines,{goal:.75,h:232})+
   note('Prognoza sprzed otwarcia w Nowym Jorku. Zmiana ceny od otwarcia do wskazanego momentu. Dzień bez ceny końcowej nie wchodzi do mianownika. Wstrzymanie prognozy daje zero punktów.'))}
  ${panel(head('Rozpoznanie kierunku',esc(r.id)+' · '+titleId(r.id),option)+
   statusBars(r)+metric('Trafność zrównoważona',pct(r.balanced))+
   metric('Trafność i przedział 95%',pct(r.acc)+' · '+pct(r.lo,1)+' – '+pct(r.hi,1))+
   metric('Prognozy wzrostu',pct(r.up_share))+
   `<div class="between m16">${tag(desc,r.id===m.choice?'green':'blue')}<div class="row">${act('days',r.id,'Sesje →','link')}${state.key==='full'?act('cash',r.id,'Portfel →','link'):''}</div></div>`)}</div>`
 }


 function compareFamilies(m,r,data){
  const k=state.key,n=D.mw.ids.length;
  const families=records(D.mw.families).filter(z=>z.horizon===k&&z.period===S.yr);
  const ahead=data.filter(x=>loc(x.id,'2025').delta_A5>0&&loc(x.id,'2026').delta_A5>0);
  const compare=table(['Rodzina','Różne serie','Wybór z treningu','Trafność','Mediana','Lider po teście','Trafność','Powyżej A5'],
   families.map(z=>[act('mwExplore',z.group,groupNames[z.group],'link'),z.distinct+' / '+z.models,
    highlight(z.chosen),'<b>'+pct(z.chosen_hits/z.n)+'</b>',pct(z.median),highlight(z.best),
    pct(z.best_hits/z.n),z.superior+' / '+z.models]));
  const diff=m.new_max-m.old_max;
  const sentence=diff===0?'Liderzy obu badań mają tyle samo trafień.':
    `Lider nowych modeli ma <b>${Math.abs(diff)} ${hitsNoun(Math.abs(diff))} ${diff>0?'więcej':'mniej'}</b> niż ${esc(m.best_old)} z badania bazowego.`;
  return info(`${sentence} Liczba nowych modeli z przewagą po korekcie wynosi <b>${m.confirmed}</b>. Okres testu był już analizowany w poprzednim badaniu.`,!m.confirmed)+
   panel(head('Porównanie rodzin','Każda rodzina zawiera 16 wariantów. Kliknij model, aby zobaczyć jego przebieg.',act('mwExplore','all','Lista modeli '+icon('next'),'btn'))+
   compare+note(`Łącznie ${m.above_a5} z ${n} modeli przewyższyło A5 w wybranym okresie. W obu latach z osobna wyższą trafność uzyskało ${ahead.length} z ${n}${ahead.length&&ahead.length<8?' ('+ahead.map(t=>highlight(t.id)).join(', ')+')':''}. Różne modele mogą wskazywać ten sam kierunek każdego dnia.`))+
   panel(head('Porównanie z wcześniejszymi metodami','Przy tych samych terminach prognozy i tej samej definicji wyniku.',act('mwRanking',state.key,'Pełny ranking '+icon('next'),'btn'))+
   focusTable([r.id,m.choice,m.best,m.chosen_old,m.best_old,'A4','A5','S14','PS14','A6_GB','UP'])+
   note('A4 opisuje przejścia stanów. S14 i PS14 korzystają z piramidy Haara. Wzrosty i spadki oznaczają odsetki prawidłowo rozpoznanych sesji danej klasy. Zestawienie liderów po teście służy wyłącznie opisowi danych.'))
 }
 function models(data,r){
  const subset=data.filter(x=>state.group==='all'||x.group===state.group).sort((a,b)=>b[state.order]-a[state.order]||a.id.localeCompare(b.id));
  const size=12, display=subset.slice(state.page*size,(state.page+1)*size);
  download('MW',subset.map(x=>({model:x.id,opis:x.title,wybor_treningowy:x.selected?1:0,wybor_rodziny:x.family_choice?1:0,
   pozycja:x.rank,pozycja_laczna:x.rank_all,n:x.n,trafienia:x.hits,trafnosc:x.acc,wobec_A5:x.delta_A5,wobec_A4:x.delta_A4,
   wzrosty:x.recall_up,spadki:x.recall_down,zrownowazona:x.balanced,odsetek_up:x.up_share,brak_prognozy:x.abstain,
   dol_CI:x.lo,gora_CI:x.hi,p_kor:x.p_adjusted,AUC:x.roc_auc,Brier:x.brier,
   test_2025:loc(x.id,'2025').acc,test_2026:loc(x.id,'2026').acc})));
  return `<div class="m16" id="mw-models">${panel(head('Wszystkie nowe modele','Kliknij identyfikator, by zmienić model na wykresie. Kłódka oznacza wybór z treningu.',exportBtn('MW','Pobierz tabelę'))+
   `<div class="between tagline">${segment('mwGroup',[['all','Wszystkie'],...Object.entries(family)],state.group)}${options('mwOrder',[['hits','Trafność'],['balanced','Trafność zrównoważona'],['recall_down','Rozpoznanie spadków'],['recall_up','Rozpoznanie wzrostów'],['roc_auc','AUC']],state.order,'Sortuj według')}</div>`+
   table(['Model','Metoda','Trafienia','Trafność','Wobec A5','Wzrosty','Spadki','Zrównow.','AUC','Dziennik'],
    display.map(a=>[highlight(a.id)+(a.selected?icon('lock'):''),esc(a.title),a.hits+' / '+a.n,
     '<b>'+pct(a.acc)+'</b>',color(a.delta_A5,pp(a.delta_A5)),pct(a.recall_up,1),pct(a.recall_down,1),pct(a.balanced,1),
     num(a.roc_auc,3),act('days',a.id,'Sesje','link')]),display.map(a=>a.id===r.id?'selected':''))+
   pagebar(subset.length,state.page,size,'mwPage')+note(`Dla ${esc(r.id)} miejsce wśród nowych wariantów to ${r.rank} z ${data.length}, a w połączonym zestawieniu ${r.rank_all} z ${num(meta().models)}. AUC opisuje zdolność oddzielenia obu kierunków bez wybierania progu.`))}</div>`
 }
 function diagnostics(data,r,m){
  const change=r.hits_alt-r.hits;
  const pair=state.key==='full'?records(D.finance.base[S.yr]).filter(z=>[r.id,m.choice,m.best,'A5'].includes(z.id)):[];
  const stress=records(D.finance.stress[S.yr]);
  const bias=panel(head('Co zmienia próg decyzji?',esc(r.id)+' · Analiza dodatkowa po poznaniu wyników')+
   table(['Próg','Trafienia','Trafność','Wzrosty','Spadki','Zrównow.'],[
    ['0,5000',r.hits+' / '+r.n,pct(r.acc),pct(r.recall_up),pct(r.recall_down),pct(r.balanced)],
    [num(r.threshold,4),r.hits_alt+' / '+r.n,pct(r.accuracy),pct(r.recall_up_alt),pct(r.recall_down_alt),pct(r.balanced_alt)]])+
   note(`Przy drugim progu zmieniło się ${r.changed} wskazań. Liczba trafień zmieniła się o ${sign(change)+change}. Próg pochodzi z częstości wzrostów w treningu po wygładzeniu. Zastosowano go jednakowo do wszystkich 48 metod w tym horyzoncie. Główny ranking i portfele pozostają przy progu 0,5.`));
  const qc=panel(head('Kompletność danych',esc(r.id)+' · Stały próg 0,5')+
   metric('Wydane prognozy / oceniane dni',r.emitted+' / '+r.n)+metric('Wstrzymane prognozy',num(r.abstain))+
   metric('Bez luk w sesji i w 128 zmianach M5',r.strict_base_hits+' / '+r.strict_n)+
   metric('A5 w tej samej próbie',r.strict_base_a5_hits+' / '+r.strict_n)+
   note('To dodatkowa kontrola na węższym zbiorze. Braki z całej sesji mogą być znane dopiero po zamknięciu. Nie używamy ich do wybierania dni prognozy.'));
  const fin=pair.length?panel(head('Symulacja rachunku dziennego','Kwoty w PLN po kosztach. Każdy model ma osobne 50 000 zł kapitału początkowego.',act('cash',r.id,'Portfel i S&P 500 →','btn'))+
   table(['Model','Stopa netto','P&L netto','Stres 2×','Śr. ekspozycja','Obsunięcie','SPY w PLN','Różnica'],
    pair.map(a=>[model(a.id,'cash'),pct(a.ret),pln(a.pnl,2),pct(lookup(stress,a.id).ret),pct(a.exposure),pct(a.maxdd),
      pct(lookup(records(D.finance.passive[S.yr]),'SPY_NAV_TR').ret),pp(a.ret-lookup(records(D.finance.passive[S.yr]),'SPY_NAV_TR').ret)]),
    pair.map(a=>a.id===r.id?'selected':''))+
   note('SPY z reinwestycją i przeliczeniem USD/PLN jest zastępnikiem S&P 500 Total Return. Dla SPY pominięto koszty replikacji. Godziny wejścia i wyjścia, stop oraz limity sprawiają, że trafność i wynik rachunku mierzą różne rzeczy.')):'';
  return `<div class="two m16">${bias}${qc}</div>`+fin+
   info(`<b>Zakres badania.</b> Użyto kwotowań USA500IDXUSD CFD. Łańcuchy i falki wykorzystują zaobserwowane ceny M5 do 09:25 czasu nowojorskiego. Nowe hipotezy powstały po analizie wcześniejszych wyników na tych datach. ${act('tab','audit','Zobacz kontrole →','link')}`)
 }


 function horizons(){
  return panel(head('Rozszerzenie o łańcuchy Markowa i falki','Model wybrano na podstawie treningu osobno dla każdego horyzontu. Wynik lidera jest opisowy.')+
   table(['Od otwarcia','Wybór treningowy','Trafienia','Trafność','A5','Lider nowych','Trafność','Maks. bazowe','Cel 75%'],
    ['t15','t60','t240','full'].map(k=>{
     const x=D.mw.summary[k][S.yr], data=records(joint(k).ranks[S.yr]), m=lookup(data,x.choice), a=lookup(data,'A5');
     return [act('mwH',k,label(k),'link'),esc(m.id),m.hits+' / '+m.n,pct(m.acc),pct(a.acc),esc(x.best),pct(x.new_max/m.n),pct(x.old_max/m.n),x.hits75+' / '+D.mw.ids.length]
    }))+note('Wybierz nazwę horyzontu, by przejść do jego szczegółów. Dalsza część dotyczy badania bazowego.'))
 }
 function auditExtra(){
  const m=D.mw;
  return panel(head('Rozszerzenie o 48 modeli','Oddzielny eksperyment eksploracyjny po poznaniu wyników bazowych na tych samych datach.')+
   `<div class="two"><div>${metric('Zamrożenie UTC',esc(m.frozen.slice(0,19).replace('T',' ')))}${metric('Otwarcie UTC',esc(m.opened.slice(0,19).replace('T',' ')))}${metric('Przygotowane prognozy',num(m.audit.rows))}${metric('Zestawienia sprawdzone w SQL',num(m.audit.summaries))}${metric('Rozbieżności SQL',num(m.audit.differences))}</div><div>${metric('Próby w korekcie',num(m.correction))}${metric('Cechy po odcięciu cen',num(m.replay[0].feature_columns))}${metric('Prognozy pierwszej sesji',num(m.replay[0].forecast_cells))}${metric('Rok 2025 bez notowań 2026',num(m.replay[1].forecast_cells))}${metric('Zmienione kierunki',num(m.replay.reduce((sum,z)=>sum+z.different,0)))}</div></div>`+
   `<div class="prose"><p>Poziom 0,5 służy wyłącznie do zamiany wyniku modelu na kierunek. Liczba wyjściowa nie jest potwierdzonym prawdopodobieństwem. Próg pomocniczy pochodzi ze zbioru uczącego. Pomysł jego sprawdzenia powstał po poznaniu wyniku głównego.</p>
   <p>Okno przed otwarciem ma do 128 kolejnych zmian ceny środkowej M5. Ostatni pomiar kończy się o 09:25, a poprzednia sesja i wcześniejsze poranki dostarczają dodatkowej historii. Luki przerywają łańcuchy. Filtry falkowe mają pełne oparcie w historii. Wartości zagregowanych cech mogą korzystać z median treningowych. Nie uzupełniamy cen.</p>
   <p>Parametry HMM ustalono na treningu. Stan jest filtrowany w przód, bez informacji z późniejszych sesji. Złożony model X16 używa wcześniejszych prognoz utworzonych na kolejnych przedziałach czasu. W każdym zadaniu wybór jest ustalony przed oceną nowych prognoz. Wszystkie portfele są hipotetyczne.</p></div>`+
   note('SHA-256 manifestu rozszerzenia')+`<div class="id break">${esc(m.hash)}</div>`)+
   `<h2 style="margin:22px 0 12px">Badanie bazowe</h2>`
 }
 function renderExtra(){
  const data=periods(),m=D.mw.summary[state.key][S.yr],r=lookup(data,state.focus);
  return headline(m,lookup(data,m.choice),lookup(data,m.best),loc('A5'))+mainPlot(r,m)+
    compareFamilies(m,r,data)+models(data,r)+diagnostics(data,r,m)
 }
 return {init,book,render:renderExtra,change:changeExtra,audit:auditExtra,horizons}
})();

