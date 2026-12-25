/* Offline pre-open comparison. No network, external libraries, live feeds or orders. */
'use strict';
const base=Date.parse('2020-01-01T00:00:00Z'), stop=Date.parse('2026-12-02T00:00:00Z');
const N=(stop-base)/60000;
const progress=s=>postMessage({state:s});
const check=(x,s)=>{if(!x)throw new Error(s)};
const crcTable=Uint32Array.from({length:256},(_,i)=>{let b=i;for(let j=0;j<8;j++)b=b&1?(b>>>1)^0xedb88320:b>>>1;return b>>>0});
const stamp=s=>{
 if(/^[0-9]+$/.test(s)){
   let x=Number(s);
   return (x>1e17?x/1e6:x>1e14?x/1000:x>1e11?x:x*1000);
 }
 const t=s.replace(' ','T');
 if(!/^\d\d\d\d-\d\d-\d\dT/.test(t))return NaN;
 return Date.parse(t+(/[zZ]|[+-]\d\d:?\d\d$/.test(t)?'':'Z'));
};
async function asStreams(f,side){
 check(f.size>0&&f.size<660000000,'Nieobsługiwany rozmiar wejścia.');
 const other=side==='BID'?'ask':'bid';
 check(!f.name.toLowerCase().includes(other),'Sprawdź przypisanie plików BID i ASK.');
 if(/\.csv$/i.test(f.name))return [{stream:f.stream(),n:f.size}];
 if(/\.gz$/i.test(f.name))return [{stream:f.stream().pipeThrough(new DecompressionStream('gzip'))}];
 check(/\.zip$/i.test(f.name),'Oczekiwano CSV, GZ lub ZIP.');
 const tail=new DataView(await f.slice(Math.max(0,f.size-65557)).arrayBuffer());
 let last=tail.byteLength-22;
 while(last>=0&&tail.getUint32(last,true)!==0x06054b50)last--;
 check(last>=0,'Uszkodzona końcówka ZIP.');
 const n=tail.getUint16(last+10,true),size=tail.getUint32(last+12,true),offset=tail.getUint32(last+16,true);
 check(n>0&&n<=250&&size<2000000&&offset+size<=f.size,'Nieobsługiwany katalog ZIP.');
 const body=new DataView(await f.slice(offset,offset+size).arrayBuffer());
 const members=[];let total=0,pos=0;
 for(let j=0;j<n;j++){
   const h=i=>body.getUint16(pos+i,true),u=i=>body.getUint32(pos+i,true);
   check(u(0)===0x02014b50,'Błąd katalogu ZIP.');
   const name=new TextDecoder().decode(new Uint8Array(body.buffer,pos+46,h(28)));
   if(/\.csv$/i.test(name)&&!name.startsWith('__MACOSX/')&&!name.toLowerCase().includes(other)){
     const method=h(10),loc=u(42),declared=u(24);
     total+=declared;
     check(total<=650000000&&[0,8].includes(method)&&!(h(8)&1),'Archiwum musi zawierać zwykły CSV w formacie Store lub Deflate.');
     const l=new DataView(await f.slice(loc,loc+30).arrayBuffer());
     check(l.getUint32(0,true)===0x04034b50,'Nieprawidłowy nagłówek ZIP.');
     const start=loc+30+l.getUint16(26,true)+l.getUint16(28,true);
     check(start+u(20)<=offset,'Ucięty plik ZIP.');
     let st=f.slice(start,start+u(20)).stream();
     if(method===8)st=st.pipeThrough(new DecompressionStream('deflate-raw'));
     members.push({stream:st,n:declared,crc:u(16)});
   }
   pos+=46+h(28)+h(30)+h(32);
 }
 check(members.length>0&&members.length<=40,'Brak odpowiedniego CSV w ZIP. Wybierz całe archiwum.');
 return members;
}
async function readFile(file,side){
 progress('Odczyt '+side+' i kontrola poprawności…');
 const seen=new Uint8Array(N),x=Array.from({length:4},()=>new Float64Array(N));
 const streams=await asStreams(file,side);
 let rows=0,dupes=0,skipped=0,invalid=0,total=0;
 for(const {stream,n,crc} of streams){
   const reader=stream.getReader(),dec=new TextDecoder('utf-8',{fatal:true});
   let sum=-1,text='',bytes=0,sep=',',cols;
   const line=s=>{
     s=s.trim();if(s==='')return;
     if(!cols)sep=s.includes(';')?';':',';
     if(s.includes('"'))s=s.replaceAll('"','');
     const parts=s.split(sep);
     if(!cols){
       const header=parts.map(z=>z.toLowerCase().replace(/[^a-z0-9]/g,''));
       cols=['open','high','low','close'].map(z=>header.indexOf(z));
       cols.push(header.findIndex(z=>['timestamp','datetime','date','time','gmt','gmttime','ts','utc'].includes(z)));
       check(cols.every(i=>i>=0),'CSV wymaga czasu UTC oraz kolumn open, high, low, close.');
       return;
     }
     const i=(stamp((parts[cols[4]]||'').trim())-base)/60000;
     check(Number.isInteger(i),'Oczekiwano znaczników Unix lub ISO 8601, początek pełnej minuty UTC.');
     if(i<0||i>=N){skipped++;return}
     const a=cols.slice(0,4).map(j=>+(sep===';'?(parts[j]||'').replace(',','.'):parts[j]));
     const [o,h,l,c]=a;
     if(seen[i]){
       check(a.every((z,j)=>Object.is(z,x[j][i])),'Sprzeczne świece o tym samym czasie.');
       dupes++;return;
     }
     seen[i]=(a.every(Number.isFinite)&&l>0&&Math.min(o,c)>=l&&Math.max(o,c)<=h)?1:2;
     if(seen[i]===2)invalid++;
     for(let j=0;j<4;j++)x[j][i]=a[j];
     rows++;if(!(rows%250000))progress(side+' · '+rows.toLocaleString('pl-PL')+' minut');
   };
   for(;;){
     let {done,value}=await reader.read();
     if(done)break;
     total+=value.byteLength;bytes+=value.byteLength;
     check(total<=650000000&&(!n||bytes<=n),'Przekroczony limit po dekompresji.');
     if(crc!==undefined)for(let k=0;k<value.length;k++)sum=(sum>>>8)^crcTable[(sum^value[k])&255];
     text+=dec.decode(value,{stream:true});
     let lines=text.split('\n');text=lines.pop();
     check(text.length<8000,'Nieprawidłowy wiersz CSV.');
     for(let s of lines)line(s);
   }
   line(text+dec.decode());
   check((n===undefined||bytes===n)&&(crc===undefined||(~sum>>>0)===crc),'Niezgodna długość lub CRC pliku.');
 }
 return {seen,x,stats:{rows,dupes,invalid,skipped}};
}
function match(b,a){
 const ok=new Uint8Array(N);let first=N,last=-1,matched=0,pairs=0,pos=0,missing=0;
 for(let i=0;i<N;i++){
   if(!b.seen[i]||!a.seen[i]){missing+=+(b.seen[i]!==a.seen[i]);continue}
   pairs++;
   if(b.seen[i]!==1||a.seen[i]!==1||b.x.some((s,j)=>s[i]>a.x[j][i]))continue;
   if(a.x[0][i]>b.x[0][i])pos++;
   first=Math.min(first,i);last=i;matched++;ok[i]=1;
 }
 check(matched>35000&&matched>=pairs*.9&&pos>.2*pairs,'Za mało poprawnych par. Sprawdź strony kwotowań i czas UTC.');
 const mid=(i,j)=>ok[i]?(b.x[j][i]+a.x[j][i])*.5:NaN;
 const block=i=>{
   for(let j=i;j<i+5;j++)if(!ok[j])return [NaN,NaN,NaN,NaN];
   const range=(side,f,k)=>f(side.x[k][i],side.x[k][i+1],side.x[k][i+2],side.x[k][i+3],side.x[k][i+4]);
   return [mid(i,0),(range(a,Math.max,1)+range(b,Math.max,1))*.5,
     (range(a,Math.min,2)+range(b,Math.min,2))*.5,mid(i+4,3)];
 };
 const iso=i=>new Date(base+i*60000).toISOString();
 return {mid,ok,block,stats:{matched,pairs,missing,first:iso(first),last:iso(last),bid:b.stats,ask:a.stats}};
}
const total=a=>a.reduce((s,x)=>s+x,0),mean=a=>total(a)/a.length;
const std=(a,ddof=1)=>{const u=mean(a);return Math.sqrt(total(a.map(x=>(x-u)**2))/(a.length-ddof))};
const clamp=(x,l,h)=>Math.max(l,Math.min(x,h));
const quantile=(a,q)=>{
 if(!a.length||!a.every(Number.isFinite))return NaN;
 a=[...a].sort((a,b)=>a-b);const f=(a.length-1)*q,i=Math.floor(f);return a[i]+(f-i)*(a[Math.ceil(f)]-a[i]);
};
const nan=n=>Array(n).fill(NaN);
function info(r){
 const bits=r.map(x=>+(x>0)),n=bits.length-3;
 const groups=Array(8).fill(0),last=[0,0],joint=Array(16).fill(0);
 let g,z;
 for(let i=0;i<n;i++){
   g=bits[i]*4+bits[i+1]*2+bits[i+2];z=bits[i+3];
   groups[g]++;last[z]++;joint[2*g+z]++;
 }
 const ent=a=>-total(a.map(x=>x/n*Math.log2(Math.max(x/n,1e-8))));
 const l=Math.log2(joint[2*g+z]*n/(groups[g]*last[z]));
 return [ent(groups)+ent(last)-ent(joint),l,l*(2*z-1)];
}
function tails(r){
 const vals=[];
 for(let sign of [1,-1]){
   const a=r.map(x=>Math.max(0,x*sign)),q=quantile(a,.9);
   const v=a.map(x=>x-q).filter(x=>x>0),n=v.length||1;
   const m=total(v)/n,s2=Math.max(1e-8,total(v.map(x=>x*x))/n-m*m);
   const k=clamp(.5*(1-m*m/s2),-1,.45),scale=m*(1-k);
   const extra=scale*(Math.abs(k)<1e-10?Math.LN10:Math.expm1(k*Math.LN10)/k);
   vals.push([k,extra]);
 }
 return [vals[0][0],vals[1][0],vals[0][1],vals[1][1]];
}
const cosine=Array.from({length:64},(_,i)=>Math.cos(Math.PI*i/32)),sine=Array.from({length:64},(_,i)=>Math.sin(Math.PI*i/32));
function spectrum(r){
 const std=Math.sqrt(mean(r.map(x=>x*x))+1e-10),a=r.map(x=>x/std),res=[];
 for(let delta of [1,3,7,15]){
   let max=-1,f=1;
   for(let k=1;k<=32;k++){
     let re=0,im=0;
     for(let i=0;i<64-delta;i++){
       let v=a[i]*a[i+delta];re+=v*cosine[(i*k)&63];im-=v*sine[(i*k)&63];
     }
     const mag=Math.hypot(re,im)/64;
     if(mag>max){max=mag;f=k}
   }
   res.push(max,f);
 }
 return res;
}
function differences(a){return a.slice(1).map((x,i)=>x-a[i])}
function preopen(p,open){
 const out=[];
 for(let t=open-6;t>=open-931;t-=5){
   let ok=true;
   for(let i=t;i<t+5;i++){
     let h=Math.floor(i/60)%24;
     if(!p.ok[i]||(h>=15&&h<21)){ok=false;break}
   }
   if(!ok&&t===open-6)return nan(3);
   if(ok)out.push(Math.log(p.mid(t+4,3)));
   if(out.length===129)return info(differences(out.reverse()));
 }
 return nan(3);
}
function samples(p,calendar){
 let close=[],log=[],tr=[],width=[],atr=[],hi=[],lo=[],pct=[],ret=[],rs=[],dc=[];
 const records=[],ema=[[50,0,0,NaN],[200,0,0,NaN]];
 let prior=nan(5);
 const tail=(s,n)=>s.length>=n?s.slice(-n):nan(n);
 for(const [date,open,end] of calendar){
   if(date<p.stats.first.slice(0,10)||date>p.stats.last.slice(0,10))continue;
   const o=p.mid(open,0),c=p.mid(end-1,3);
   const y=Number.isFinite(c-o)?Math.sign(Math.round((c-o)*1e6)):null;
   const r1=tail(ret,281),r2=tail(log,129);
   const x=[...preopen(p,open),
     ...(r1.every(Number.isFinite)?tails(r1.slice(-241,-1)):nan(4)),
     ...(r2.every(Number.isFinite)?spectrum(differences(r2.slice(-65))):nan(8))];
   const row={date,y,x,hist:prior,ord:records.length,p:{}};
   // Finish this session only after fixing the descriptors used in the forecast.
   for(let i=open;i<end;i+=5){
     const [a,h,l,z]=p.block(i);
     const last=close.at(-1),prev=Math.log(last),lr=Math.log(z)-prev;
     ret.push(1e4*Math.log(z/a));pct.push(z/a-1);rs.push(lr);
     log.push(1e4*Math.log(z));hi.push(h);lo.push(l);close.push(z);
     tr.push(Math.max(h-l,Math.abs(h-last),Math.abs(l-last)));
     const v=close.slice(-20);
     width.push(v.length===20?4*std(v,0)/mean(v):NaN);
     atr.push(tr.length>=14?mean(tr.slice(-14))/z:NaN);
     for(const e of ema){
       const alpha=2/(e[0]+1);
       e[2]*=1-alpha;
       if(!Number.isFinite(z))continue;
       e[3]=e[1]?(e[2]*e[3]+alpha*z)/(e[2]+alpha):z;e[1]++;e[2]=1;
     }
   }
   const brk=+(c>Math.max(...hi.slice(-21,-1)))-+(c<Math.min(...lo.slice(-21,-1)));
   const vol=Math.max(1e-7,std(tail(rs,20))),vl=Math.max(1e-7,std(tail(rs,260)));
   const trend=+(ema[1][1]>=200&&ema[0][3]>ema[1][3]),z=(Math.log(c)-Math.log(close.at(-21)))/(vol*Math.sqrt(20));
   const last260=pct.slice(-262,-2);
   const shock=(pct.at(-2)-mean(last260))/Math.max(1e-7,std(last260));
   const recoil=+(pct.at(-1)>0&&c>=(close.at(-2)+close.at(-2)/(1+pct.at(-2)))/2);
   const strength=mean([20,60,120].map(n=>{
     let a=differences(dc.slice(-n-1).map(Math.log)).filter(Number.isFinite);
     if(a.length<.90*n)return NaN;
     return Math.log(c/dc.at(-n))/(std(a)*Math.sqrt(n));
   }));
   const sq=[width,atr].every(v=>v.length>=262&&v.at(-2)<quantile(v.slice(-262,-2),.15));
   const rt=Number.isFinite(vl)&&Number.isFinite(vol);
   prior=[
     Number.isFinite(vol)?3*trend+brk+1:NaN,
     rt?4*(shock<-2?2:shock<0?1:0)+2*recoil+ +(vol>vl):NaN,
     Number.isFinite(strength)&&Number.isFinite(vol)?[-1,-.25,.25,1].filter(k=>strength>=k).length:NaN,
     rt&&Number.isFinite(z)?(vol>1.75*vl?3:z>=.75?1:z<=-.75?2:0):NaN,
     rt?6*(+sq)+3*(width.at(-1)>width.at(-2))+brk+1:NaN];
   row.terminal=prior[3];dc.push(close.at(-1));records.push(row);
 }
 return records;
}
function solve(A,b){
 // SPD Newton system with strictly positive regularization.
 const n=b.length;
 for(let k=0;k<n;k++){
   check(A[k][k]>0,'Niestabilność numeryczna dopasowania.');
   for(let i=k+1;i<n;i++){
     const m=A[i][k]/A[k][k];
     for(let j=k+1;j<n;j++)A[i][j]-=m*A[k][j];
     b[i]-=m*b[k];
   }
 }
 for(let i=n-1;i>=0;i--){
   for(let j=i+1;j<n;j++)b[i]-=b[j]*A[i][j];
   b[i]/=A[i][i];
 }
 return b;
}
const logistic=x=>1/(1+Math.exp(-x));
function fit(train,cols,y,penalty,point){
 const d=cols.length,n=train.length,k=d+1;
 const scale=cols.map(j=>{
   const a=train.map(r=>r.x[j]),med=quantile(a.filter(Number.isFinite),.5)||0;
   const clean=a.map(z=>Number.isFinite(z)?z:med);
   const s=std(clean,0);
   let w=1;
   if(point&&j<7)w=Math.exp(2*point[j<3?2:3]-1);
   return [med,mean(clean),s<=1e-10?1:s,w];
 });
 const g=point?point[4]:0,life=point?Math.exp(3.2+4.3*point[1]):0;
 const vec=row=>[1,...cols.map((j,m)=>{
   const [med,av,sd,w]=scale[m],a=row.x[j],z=clamp(((Number.isFinite(a)?a:med)-av)/sd,-5,5);
   return w*((1-g)*z+g*Math.tanh(z));
 })];
 const M=train.map(vec),prior=mean(y);
 const weights=train.map((r,j)=>point?2**((r.ord-train.at(-1).ord)/life)*(1+.6*point[5]*(.5/(y[j]?prior:1-prior)-1)):1);
 const w=mean(weights),reg=(point?Math.exp(-5+6*point[0]):penalty)*n;
 const coef=Array(k).fill(0);
 function predict(a){
   let s=0;for(let i=0;i<k;i++)s+=a[i]*coef[i];return logistic(s);
 }
 for(let iter=0;iter<6;iter++){
   const L=Array.from({length:k},()=>Array(k).fill(0)),rhs=Array(k).fill(0);
   for(let j=0;j<k;j++){L[j][j]=j?reg:1e-7;rhs[j]=-coef[j]*L[j][j]}
   for(let i=0;i<n;i++){
     let p=predict(M[i]),a=M[i],r=weights[i]/w;
     for(let j=0;j<k;j++){
       rhs[j]+=a[j]*r*(y[i]-p);
       const m=a[j]*r*p*(1-p);
       for(let v=0;v<k;v++)L[j][v]+=m*a[v];
     }
   }
   const step=solve(L,rhs);
   for(let j=0;j<k;j++)coef[j]+=step[j];
   if(Math.max(...step.map(Math.abs))<1e-7)break;
 }
 return row=>predict(vec(row));
}
function states(train,y,q,key){
 let prior=mean(y),v=q.hist[key];
 if(!Number.isFinite(v))return prior;
 const rows=train.filter(r=>r.hist[key]===v);
 const est=(sample,b)=>(sample.filter(r=>r.y>0).length+20*b)/(sample.length+20);
 const bp=est(rows,prior);
 if(key!==3)return bp;
 let sum=0,w=0;
 for(let j=0;j<4;j++){
   const g=rows.filter(r=>r.terminal===j);
   sum+=est(g,bp)*(1+g.length);w+=1+g.length;
 }
 return sum/w;
}
function run(rows,point){
 const ranges=(a,b)=>Array.from({length:b-a},(_,i)=>a+i);
 const periods=[...new Set(rows.filter(r=>r.date>='2022').map(r=>r.date.slice(0,7)))];
 for(let month of periods){
   const q=rows.filter(r=>r.date.startsWith(month)),idx=q[0].ord;
   const valid=rows.slice(0,Math.max(0,idx-1)).filter(r=>r.y);
   const window=n=>{
     let since=new Date(month+'-01T00:00:00Z');since.setUTCMonth(since.getUTCMonth()-n);
     const start=since.toISOString().slice(0,10);return valid.filter(r=>r.date>=start);
   };
   const t=window(6),t12=window(12),labels=s=>s.map(z=>+(z.y>0));
   if(t.length<35)continue;
   const y=labels(t),hist=mean(labels(valid));
   check(Math.min(total(y),t.length-total(y))>=3,'Za mało przykładów jednej z klas.');
   const models={PD19:fit(t,ranges(0,3),y,.05),E11:fit(t,ranges(3,7),y,.05),S17:fit(t,ranges(7,15),y,.05),
     MEM_01_3_2:fit(t12,ranges(0,15),labels(t12),.2),GPX_2_0001:fit(t,ranges(0,15),y,0,point)};
   const ct=t12.filter(r=>r.date>='2022'&&r.p.GPX_2_0001!==undefined);
   const strength=z=>({x:[Math.abs(clamp(z,.005,.995)-.5)]});
   const cal=ct.length>=75?fit(ct.map(r=>strength(r.p.GPX_2_0001)),[0],
       ct.map(r=>+((r.p.GPX_2_0001>=.5)===(r.y>0))),.1):null;
   for(const r of q){
     r.p.UP=1;r.p.DOWN=0;r.p.HIST=hist;
     for(let i=0;i<5;i++)r.p['A'+(i+1)]=states(t,y,r,i);
     for(let key in models)r.p[key]=models[key](r);
     let p=r.p.GPX_2_0001;
     const conf=cal?clamp(cal(strength(p)),.500001,.97):null;
     r.p.C_16_magnitude_12=cal?(p>=.5?conf:1-conf):p;
   }
 }
 const out=rows.filter(r=>r.date>='2023');
 check(out.some(r=>r.y!==null&&r.p.A5!==undefined),'Za mało danych z lat 2022–2026 do testu.');
 return out.map(({date,y,p})=>({date,y,p}));
}
onmessage=async e=>{
 try{
   const {bid,ask,calendar,point}=e.data;
   const b=await readFile(bid,'BID'),a=await readFile(ask,'ASK');
   progress('Kontrola par, spreadu i minut sesyjnych…');
   const p=match(b,a);
   progress('Agregacja M5 i obliczanie 15 cech modelu…');
   const rows=samples(p,calendar);
   progress('Dopasowania miesięczne i test prognoz…');
   const results=run(rows,point);
   postMessage({stats:p.stats,results});
 }catch(err){postMessage({failure:err.message})}
};
