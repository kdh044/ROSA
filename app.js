const $=id=>document.getElementById(id),clip=$('clip'),cut=$('cut'),seek=$('seek');
function demoTab(i){
 let d=$('demo');d.poster='';d.src=i?'kitti.mp4':'demo.mp4';d.play().catch(()=>{});
 $('source').textContent=i?'Real driving · Pinhole and fisheye views':'Simulation · Four fisheye views';
 document.querySelectorAll('.switch button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j))
}
function draw(k){
 seek.value=k;$('counter').textContent='FRAME '+(k+1)+' / 31';$('value').textContent=(cut.value/100).toFixed(2);
 document.querySelectorAll('canvas').forEach((c,i)=>{
 let g=c.getContext('2d');g.setTransform(1,0,0,1,340,340);g.clearRect(-340,-340,680,680);g.strokeStyle='#325057';g.lineWidth=1;
 for(let n=-320;n<=320;n+=64){g.beginPath();g.moveTo(n,-320);g.lineTo(n,320);g.moveTo(-320,n);g.lineTo(320,n);g.stroke()}
 g.fillStyle='#dfeeed';g.font='16px Arial';g.fillText('50 m',6,-300);g.fillText('EGO',18,6);g.beginPath();g.moveTo(0,-17);g.lineTo(9,12);g.lineTo(-9,12);g.fill();
 for(const j of [0,i+1])for(const [x,y,w,h,a,s] of framesData[k][j]){
 if(j&&s<=cut.value/100)continue;
 g.save();g.translate(-y*6.4,-x*6.4);g.rotate(-Math.PI/2-a);g.strokeStyle=j?(i?'#58f3bc':'#ff9285'):'#fff';g.lineWidth=j?2.4:4;g.strokeRect(-w*3.2,-h*3.2,w*6.4,h*6.4);g.restore()
 }
 })
}
seek.oninput=()=>{clip.pause();clip.currentTime=(+seek.value+.45)/4;draw(+seek.value)}
cut.oninput=()=>draw(+seek.value)
function sync(){draw(Math.min(30,Math.floor(clip.currentTime*4)));if(!clip.paused)requestAnimationFrame(sync)}
clip.onplay=sync;clip.onseeked=()=>{if(clip.paused)sync()};draw(0)
