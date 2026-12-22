'use strict';
const $=id=>document.getElementById(id);
const paths={pulse:'M2 12h5l3-8 4 16 3-8h5',bars:'M4 20v-6m7 6V4m7 16V9',info:'M12 11v5m0-9v.4 M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',upload:'M12 16V3m-5 5 5-5 5 5M3 15v5h18v-5',expand:'M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6',reset:'M3 4v6h6M3 10a9 9 0 1 1 1 7',play:'M7 4v16l13-8Z',pause:'M8 5v14M16 5v14',alert:'M12 9v4m0 4v.1M2 20 12 3l10 17Z',check:'M5 12l5 5L20 6',right:'M5 12h14m-6-6 6 6-6 6'};
const icon=k=>'<svg viewBox="0 0 24 24" fill="'+(k==='play'?'currentColor':'none')+'" stroke="currentColor" stroke-width="'+(k==='pause'?4:2)+'" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+paths[k]+'"/></svg>';
document.querySelectorAll('[data-i]').forEach(el=>el.outerHTML=icon(el.dataset.i));
const names={fall_forward:'Forward fall',walk:'Walking',sit_down:'Sitting down',empty:'Empty room'};
const clips=experiment.clips.sort((a,b)=>a.rep-b.rep||Object.keys(names).indexOf(a.activity)-Object.keys(names).indexOf(b.activity));
const title=r=>r.custom?'Imported recording':names[r.activity]+' · '+String(r.rep).padStart(2,'0');
let active=clips[0],filter='all',page=0,t=0,playing=false,frame,last,tab='lab';
const predicted=r=>r.sessionScore>=0,correct=r=>+predicted(r)===r.label;
function prep(id){
 const canvas=$(id),{width:w,height:h}=canvas.getBoundingClientRect(),k=window.devicePixelRatio||1;
 canvas.width=w*k;canvas.height=h*k;const c=canvas.getContext('2d');c.scale(k,k);return {c,w,h}
}
function plot(){
 if(tab!=='lab')return;
 const {c,w,h}=prep('plot'),a=active.trace,L=37,R=w-9,B=h-29,T=25;
 const lo=Math.floor(Math.min(...a)*10)/10,hi=Math.ceil(Math.max(...a)*10)/10+.001;
 const X=f=>L+(R-L)*f,Y=v=>T+(B-T)*(hi-v)/(hi-lo);
 c.font='11px -apple-system, Arial';c.fillStyle='#81899e';c.textAlign='right';
 for(let i=0;i<=4;i++){let y=T+i*(B-T)/4;c.fillText((hi-i*(hi-lo)/4).toFixed(2),L-9,y+4);c.fillStyle='#ebeaf4';c.fillRect(L,y,R-L,1);c.fillStyle='#81899e'}
 c.textAlign='center';for(let j=0;j<=5;j++)c.fillText(+(active.duration*j/5).toFixed(1)+'s',X(j/5),h-6);
 const gradient=c.createLinearGradient(0,T,0,B);gradient.addColorStop(0,'#8062ff63');gradient.addColorStop(1,'#8e74ff08');
 c.beginPath();a.forEach((v,i)=>c.lineTo(X(i/(a.length-1)),Y(v)));c.lineJoin='round';c.strokeStyle='#704df2';c.lineWidth=1.55;c.stroke();c.lineTo(R,B);c.lineTo(L,B);c.closePath();c.fillStyle=gradient;c.fill();
 if(active.cue){let x=X((active.cue-active.start)/active.duration);c.strokeStyle='#e19542';c.lineWidth=1.2;c.setLineDash([4,4]);c.beginPath();c.moveTo(x,T);c.lineTo(x,B);c.stroke();c.setLineDash([]);c.fillStyle='#ab6626';c.fillText('Action cue',Math.max(x,56),14)}
 if(t>0){let x=X(t);c.fillStyle='#201946';c.fillRect(x,T,1.5,B-T);c.beginPath();c.arc(x,Y(a[Math.round(t*(a.length-1))]),4,0,Math.PI*2);c.fill()}
}
function figure(){
 if(tab!=='lab')return;
 const {c,w,h}=prep('person'),fall=predicted(active);
 c.translate(w/2,h*.59);let scale=Math.min(w/360,h/225);c.scale(scale,scale);
 let seed=12;function rand(){seed=(seed*16807)%2147483647;return seed/2147483647}
 for(let i=0;i<1200;i++){c.fillStyle='rgba(191,178,255,'+rand()*.44+')';c.fillRect(rand()*560-280,rand()*220-115,1,1)}
 for(let k=0;k<28;k++){c.beginPath();for(let i=-350;i<=350;i+=3)c.lineTo(i,24+Math.sin(i/51+k*.052)*21+Math.sin(i/87)*15+k*1.6);c.strokeStyle='rgba(152,124,255,'+(.13+rand()*.18)+')';c.lineWidth=.7;c.stroke()}
 c.shadowBlur=18;c.shadowColor='#927aff';c.fillStyle='#b095ff55';c.beginPath();c.ellipse(0,71,74,3,0,0,7);c.fill();c.shadowBlur=0;
 // Stylized point-cloud class symbol, independent of the measured signal.
 function limb(a,b,ra,rb){
 const length=Math.hypot(a[0]-b[0],a[1]-b[1]),theta=Math.atan2(b[1]-a[1],b[0]-a[0]);
 for(let i=0;i<(length+4)*(ra+rb)*1.65;i++){let f=rand(),u=rand()*6.283,r=ra+(rb-ra)*f,off=Math.cos(u)*r,dx=(rand()-.5)*2.2;
 let x=a[0]+f*(b[0]-a[0])-Math.sin(theta)*off+dx,y=a[1]+f*(b[1]-a[1])+Math.cos(theta)*off;
 c.fillStyle=Math.sin(u)>.35?'#b2a2ff':'#f5f3ff';c.globalAlpha=.28+.71*rand();c.fillRect(x,y,1.18,1.18);
 if(rand()<.09){c.globalAlpha=.38;c.fillRect(x-rand()*38,y+rand()*11-5,1.3,1.3)}
 }c.globalAlpha=1}
 const [head,neck,hip,k1,k2,f1,f2,e1,e2,h1,h2]=fall?[[63,6],[45,6],[1,24],[-35,-11],[-41,33],[-82,-18],[-85,20],[23,-23],[50,37],[1,-46],[81,55]]:[[0,-68],[0,-49],[0,3],[-12,33],[14,31],[-17,66],[20,66],[-20,-22],[20,-22],[-24,6],[24,6]];
 for(const [k,f] of [[k1,f1],[k2,f2]]){limb(hip,k,11,6);limb(k,f,6.5,3);limb(f,[f[0]+(fall?-4:9),f[1]+(fall?-11:1)],4,2)}
 limb(hip,neck,11,15);limb(neck,head,6,5);
 for(let i=-12;i<=12;i++){let r=Math.sqrt(144-i*i);limb([head[0],head[1]+i],[head[0],head[1]+i+1],r,r)}
 for(const [e,v] of [[e1,h1],[e2,h2]]){limb(neck,e,6.5,4);limb(e,v,4.5,2.6);limb(v,[v[0]+3,v[1]+4],3,2)}
}
function update(){ $('time').innerHTML=(active.duration*t).toFixed(1)+'s <span>/ '+active.duration.toFixed(1)+'s</span>';$('seek').value=t*1000;plot()}
function pause(){playing=false;cancelAnimationFrame(frame);$('play').innerHTML=icon('play');$('play').ariaLabel='Play signal'}
function tick(now){t=Math.min(1,t+(now-last)*Number($('speed').value)/(active.duration*1000));last=now;update();if(t===1)pause();else frame=requestAnimationFrame(tick)}
$('play').onclick=()=>{if(playing)return pause();if(t===1)t=0;playing=true;last=performance.now();$('play').innerHTML=icon('pause');$('play').ariaLabel='Pause';frame=requestAnimationFrame(tick)};
$('reset').onclick=()=>{pause();t=0;update()};$('seek').oninput=e=>{t=e.target.value/1000;update()};
function fraction(e){return Math.max(0,Math.min(1,(e.offsetX-37)/($('plot').clientWidth-46)))}
$('plot').onpointermove=e=>{let f=fraction(e),tip=$('tip');tip.style.display='block';tip.style.left=Math.max(0,Math.min(e.offsetX-48,$('plot').clientWidth-115))+'px';tip.textContent=(active.duration*f).toFixed(2)+'s · '+active.trace[Math.round(f*(active.trace.length-1))].toFixed(3)};
$('plot').onpointerleave=()=>$('tip').style.display='none';$('plot').onclick=e=>{t=fraction(e);update()};
function select(r){
 active=r;pause();t=0;
 $('clipName').textContent=title(r);$('meta').textContent=(r.custom?'CSV':'S01')+'  ·  '+r.n+' packets  ·  Normalized CSI';
 $('prediction').innerHTML=predicted(r)?icon('alert')+'Fall detected':icon('check')+'No fall detected';
 $('result').classList.toggle('ok',!predicted(r));
 $('truth').textContent=r.custom?'Unknown':r.label?'Fall':'Non-fall';$('score').textContent=(r.sessionScore>=0?'+':'')+r.sessionScore.toFixed(3);
 $('desc').textContent=r.custom?'S01 model · Full clip prediction':(correct(r)?'Correct prediction':r.label?'Missed fall':'False alarm')+' · Held-out repetition '+r.rep;
 update();figure();library()
}
function library(){
 const a=clips.filter(r=>filter==='all'||filter===r.activity);
 $('count').textContent=a.length;
 $('filters').innerHTML=Object.entries({all:'All clips',...names}).map(([k,v])=>'<button class="'+(k===filter?'active':'')+'" data-filter="'+k+'">'+v+'</button>').join('');
 $('rows').innerHTML=a.slice(page*5,page*5+5).map(r=>'<tr class="'+(r===active?'selected':'')+'" data-id="'+r.id+'"><td><span class="mini">'+icon('pulse')+'</span>'+title(r)+'</td><td>'+r.duration.toFixed(1)+' s</td><td>'+r.n+'</td><td><span class="'+(predicted(r)?'fall':'safe')+'">'+(predicted(r)?'Fall':'Non-fall')+'</span></td><td>'+(correct(r)?'Correct':r.label?'Missed fall':'False alarm')+'</td><td><button class="open" aria-label="Load '+title(r)+'">'+(active===r?'Selected':'View')+icon('right')+'</button></td></tr>').join('');
 $('page').textContent=(1+page*5)+'–'+Math.min(page*5+5,a.length)+' of '+a.length+' recordings';$('prev').disabled=page===0;$('next').disabled=page*5+5>=a.length
}
$('filters').onclick=e=>{if(e.target.dataset.filter){filter=e.target.dataset.filter;page=0;select(clips.find(r=>filter==='all'||r.activity===filter))}};
$('rows').onclick=e=>{const row=e.target.closest('tr');if(row){select(clips.find(r=>r.id===row.dataset.id));window.scrollTo({top:0,behavior:'smooth'})}};
$('next').onclick=()=>{page++;library()};$('prev').onclick=()=>{page--;library()};
document.querySelectorAll('[data-tab]').forEach(btn=>btn.onclick=()=>{pause();tab=btn.dataset.tab;document.querySelectorAll('[data-tab]').forEach(b=>{b.classList.toggle('active',btn===b);$(b.dataset.tab).hidden=b!==btn});plot();figure()});
$('present').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}catch{document.body.classList.toggle('focus');document.querySelector('header').hidden=document.body.classList.contains('focus');$('present').textContent=document.body.classList.contains('focus')?'Exit presentation':'Present'}};
document.onfullscreenchange=()=>$('present').innerHTML=icon('expand')+(document.fullscreenElement?'Exit presentation':'Present');
window.onresize=()=>{plot();figure()};
clips.forEach(r=>r.sessionScore=decision(r.features,experiment.sessionModels[r.rep]));
select(active);
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
const sd=a=>{const m=mean(a);return Math.sqrt(mean(a.map(v=>(v-m)**2)))};
function infer(rows){
 const a=rows.map(v=>Array.from({length:192},(_,i)=>Math.hypot(v[i*2],v[i*2+1])));
 const avg=mean(a.map(mean));if(!avg)throw Error('No usable signal.');
 const norm=a.map(row=>row.map(v=>v/avg)),trace=norm.map(mean),out=[];
 for(const b of [norm,norm.map((r,i)=>r.map(v=>v/Math.max(trace[i],1e-8)))]){
  for(const k of [1,Math.max(2,Math.floor(b.length/20)),Math.floor(b.length/4)]){
   const d=b.slice(k).map((r,i)=>Math.sqrt(mean(r.map((v,j)=>(v-b[i][j])**2)))).sort((a,b)=>a-b);
   out.push(mean(d),sd(d));for(const q of [.1,.5,.9,.99]){let f=(d.length-1)*q,i=Math.floor(f);out.push(d[i]+(f-i)*(d[i+1]-d[i]))}
  }
  const spread=b[0].map((_,j)=>sd(b.map(r=>r[j])));out.push(mean(spread),sd(spread))
 }
 out.push(sd(trace),Math.max(...trace)-Math.min(...trace),mean(trace.slice(1).map((v,i)=>Math.abs(v-trace[i]))));
 return {trace,features:out,sessionScore:decision(out,experiment.model)}
}
function decision(out,m){
 const z=out.map((v,i)=>(v-m.mean[i])/m.scale[i]);
 const score=m.sv.reduce((sum,vec,j)=>sum+m.coef[j]*Math.exp(-m.gamma*vec.reduce((d,v,i)=>d+(v-z[i])**2,0)),m.bias);
 if(!Number.isFinite(score))throw Error('Invalid signal values.');
 return score
}
$('upload').onclick=()=>{pause();$('error').textContent='';$('modal').showModal()};$('close').onclick=()=>$('modal').close();
$('analyze').onclick=async()=>{
 try{
 const f=$('file').files[0];if(!f||f.size>6e6)throw Error('Select a CSV up to 6 MB.');
 const lines=(await f.text()).trim().split(/[\r\n]+/);if(lines.shift().trim()!=='host_time_s,line')throw Error('Expected an S01 file with the host_time_s,line header.');
 let start,last;
 const rows=lines.map((l,i)=>{const t=Number(l.split(',')[0]),match=l.match(/\[([^\]]+)\]/);
 if(!match||!Number.isFinite(t)||t<last||!l.includes('CSI_DATA'))throw Error('Invalid packet at row '+(i+2));
 if(!i)start=t;last=t;
 const a=match[1].split(',');if(a.length!==384||a.some(v=>!/^\s*-?\d+\s*$/.test(v)))throw Error('Expected 384 numerical values per row.');return a.map(Number)});
 if(rows.length<500||rows.length>1500||last-start<7||last-start>11)throw Error('Use one S01 clip with 7–11 seconds of packets.');
 let data=infer(rows);
 const matches=(r,d)=>r.n===d.trace.length&&r.trace.every((v,i)=>Math.abs(v-d.trace[i])<.000001);
 let known=clips.find(r=>matches(r,data));
 if(!known){
  const annotated=clips.find(r=>r.start>0);
  if(annotated&&rows.length>annotated.n){
   const trimmed=infer(rows.slice(-annotated.n));
   if(matches(annotated,trimmed)){known=annotated;data=trimmed}
  }
 }
 if(known)known.sessionScore=decision(data.features,experiment.sessionModels[known.rep]);
 if(known){filter='all';page=Math.floor(clips.indexOf(known)/5)}
 select(known||{...data,n:rows.length,custom:true,duration:last-start,start:0});$('modal').close()
 }catch(e){$('error').textContent=e.message}
};
const pct=v=>(100*v).toFixed(2)+'%';
const bar=(label,v)=>'<div class="flex between"><span>'+label+'</span><b>'+pct(v)+'</b></div><div class="bar"><div style="width:'+100*v+'%"></div></div>';
const stat=(label,v,note)=>'<div class="panel"><h2>'+label+'</h2><strong>'+v+'</strong><p>'+note+'</p></div>';
const ok=clips.filter(correct).length,alerts=experiment.stress.filter(v=>v>=0).length;
$('results').innerHTML=`<div class="intro"><h1>Model results</h1><p>Each score below identifies which recordings were held out of training.</p></div>
<div class="stats">${stat('S01 accuracy',ok*5+'%',ok+' of 20 clips correct · same session')}${stat('Fall recall','80%','4 of 5 falls detected · one missed')}${stat('Empty-room alerts',alerts+' / 59','Separate 10-second windows in one continuous capture')}</div>
<div class="panel article"><h2>S01 · Same participant and room</h2><p>Each of five folds reserved one repetition of all four activities and trained on the other 16 clips. The model missed forward fall 05 and flagged sitting down 03. With only five falls, a single error changes recall by 20 percentage points.</p>
<h3>Confusion matrix</h3><div class="scroll"><table><thead><tr><th>Actual class</th><th>Predicted fall</th><th>Predicted non-fall</th></tr></thead><tbody><tr><td>Fall</td><td>4</td><td>1</td></tr><tr><td>Non-fall</td><td>1</td><td>14</td></tr></tbody></table></div><p>Balanced accuracy 86.67% · Precision 80% · F1 80%. These estimates apply to repeated activities from one session.</p></div>
<div class="panel article"><h2>WiFall · Unseen participants</h2><p>Balanced accuracy averages sensitivity and specificity. Here each of the ten held-out participants contributes equally across 928 recordings.</p><br>
${bar('Original packet SVM with majority voting',.5428125)}${bar('Recording SVM trained on WiFall',mean(experiment.baseline))}${bar('Recording SVM with S01 added',mean(experiment.folds.slice(0,10).map(r=>r.balanced)))}
<p>The recording model improved the equal-person average. Pooled accuracy fell from 79.53% to 72.63% (674 of 928). The largest participant supplied 640 recordings. Adding S01 also reduced the equal-person average slightly. The WiFall model tested directly on S01 reached only ${pct(experiment.folds[10].balanced)} balanced accuracy. The two recording formats therefore use separate fitted models.</p>
<h3>WiFall recording model by held-out participant</h3>${experiment.baseline.map((v,i)=>bar('ID'+i,v)).join('')}</div>`;
$('about').innerHTML=`<div class="intro"><h1>About Nigraan</h1><p>Nasir Hayat · Machine Learning and Expert Systems · CS463</p></div>
<div class="panel article"><h2>Can WiFi distinguish a fall from routine movement?</h2><p>The Nigraan semester project uses recorded channel state information (CSI). Movement changes the radio signal. A support vector machine learns which patterns are associated with falls.</p>
<h3>1. Collect and clean</h3><p>WiFall contains 928 recordings from ten participants with 104 values per packet. S01 contains five forward falls, five walks, five sitting movements and five empty-room clips with 384 values per packet. The first 2.5 seconds of empty clip 01 are excluded using its annotation.</p>
<h3>2. Describe motion</h3><p>The analysis takes the length of each adjacent pair of readings and normalizes the recording. The plot shows the mean normalized strength per packet, spaced uniformly over the clip. The cue marks the instruction to move. It does not identify the instant of a fall.</p>
<h3>3. Classify the complete recording</h3><p>Changes across three time lags, variation across channels and signal level give 43 features. A scaled radial basis function SVM assigns positive scores to falls and negative scores to non-falls. The score measures the side of the decision boundary, not a probability.</p>
<h3>4. Interpret the demo</h3><p>The library displays predictions from the model that held out the selected repetition. Playback replays the signal. The figure represents the predicted class, not a reconstructed pose. New CSV files use a browser model fitted to all 20 S01 examples. Recognized library clips display their held-out result. No data is uploaded.</p>
<h3>Limits</h3><p>One S01 participant and one room cannot establish performance for other people or settings. The empty-room check skips the first three seconds, one malformed packet and the incomplete final window. This experiment cannot issue emergency alerts.</p></div>`;
