import { PALETTE, type AnalysisMode, type Prediction, type Race } from './types';

export const speedColor = (speed: number) => `hsl(${Math.max(0,Math.min(1,speed/132))*135}, 95%, 60%)`;

export interface AnalysisOptions {
  mode: AnalysisMode;
  full: boolean;
  all: boolean;
  speedMetric: 'speed' | 'acceleration';
  prediction: Prediction | null;
  action: number | null;
  focusAction: number | null;
}

// Each increment in the cumulative counter is one event, not one hot frame.
export function collisionBins(race: Race, end: number, selected: number, all: boolean, cell = 22) {
  const bins = new Map<string, {x:number;y:number;count:number}>();
  for(let i=1;i<=end;i++) for(const c of race.frames[i]) {
    if(!all && c.id!==selected) continue;
    const prev=race.frames[i-1][c.id];
    const count=c.collisions-prev.collisions;
    if(count<=0) continue;
    const x=Math.floor(c.x/cell)*cell+cell/2, y=Math.floor(c.y/cell)*cell+cell/2;
    const key=`${x},${y}`;
    const bin=bins.get(key) ?? {x,y,count:0};
    bin.count+=count; bins.set(key,bin);
  }
  return [...bins.values()];
}

export function drawAnalysis(ctx: CanvasRenderingContext2D, race: Race, frameIndex: number, selected: number, o: AnalysisOptions) {
  const end=Math.min(race.frames.length-1,o.full?race.frames.length-1:frameIndex);
  ctx.save(); ctx.lineCap='round'; ctx.lineJoin='round';
  if(o.mode==='prediction' && o.prediction) {
    const paths=[...o.prediction.paths].sort((a,b)=>Number(a.action===o.action)-Number(b.action===o.action));
    for(const p of paths) {
      if(o.focusAction!==null && p.action!==o.focusAction && p.action!==o.action) continue;
      const chosen=p.action===o.action;
      ctx.strokeStyle=chosen?'#70f0ba':p.collisions?'#ff766b':'#f4d279';
      ctx.globalAlpha=chosen?1:o.focusAction===p.action ? .95 : .55;
      ctx.lineWidth=chosen?4:2.5; ctx.setLineDash(chosen?[]:[6,4]);
      ctx.beginPath(); p.points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();
      ctx.setLineDash([]); const [x,y]=p.points[p.points.length-1];
      ctx.fillStyle=ctx.strokeStyle;ctx.beginPath();ctx.arc(x,y,chosen?4:3,0,Math.PI*2);ctx.fill();
    }
    const start=o.prediction.paths[0]?.points[0];
    if(start){ctx.globalAlpha=1;ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.beginPath();ctx.arc(start[0],start[1],6,0,Math.PI*2);ctx.stroke();}
  } else if(o.mode==='collisions') {
    const bins=collisionBins(race,end,selected,o.all);
    const max=Math.max(1,...bins.map(b=>b.count));
    for(const b of bins) {
      const intensity=b.count/max; const radius=12+12*Math.sqrt(intensity);
      const gradient=ctx.createRadialGradient(b.x,b.y,0,b.x,b.y,radius);
      gradient.addColorStop(0,`rgba(255,226,83,${.65+.35*intensity})`);
      gradient.addColorStop(.45,`rgba(255,83,47,${.42+.45*intensity})`);
      gradient.addColorStop(1,'rgba(255,50,30,0)');
      ctx.fillStyle=gradient;ctx.fillRect(b.x-radius,b.y-radius,2*radius,2*radius);
    }
  } else if(o.mode==='lines' || o.mode==='speed') {
    for(let id=0;id<race.drivers.length;id++) {
      if(o.mode==='speed' ? id!==selected : !o.all && id!==selected) continue;
      ctx.globalAlpha=id===selected || o.mode==='speed' ? .95:.75;
      ctx.lineWidth=id===selected?3.5:2.5;
      for(let i=1;i<=end;i++) {
        const a=race.frames[i-1][id], b=race.frames[i][id];
        if(a.finished!==null) break;
        if(o.mode==='lines') ctx.strokeStyle=PALETTE[race.drivers[id].color] || '#ffffff';
        else if(o.speedMetric==='speed') ctx.strokeStyle=speedColor((a.speed+b.speed)/2);
        else {const delta=b.speed-a.speed;ctx.strokeStyle=b.collisions>a.collisions?'#ff76e0':delta>0.5?'#68e5a2':delta<-.5?'#ff795c':'#e6df9e';}
        ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();
      }
    }
  }
  ctx.restore();
}
