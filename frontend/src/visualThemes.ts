import type { Track } from './types';

export const THEMES = {
  forest: { label: 'Pine forest', ground: '#284b37', flecks: ['#305a40','#365c43','#1e3d2d'], verge: '#20372b', gravel: '#8d886c', edge: '#d8d2b2', props: ['pine','pine','rock','bush'] },
  desert: { label: 'Canyon rally', ground: '#bb8050', flecks: ['#d29a62','#a76c43','#c38a55'], verge: '#805037', gravel: '#dbad74', edge: '#f5d9a2', props: ['cactus','rock','rock','bush'] },
  sakura: { label: 'Sakura valley', ground: '#62876a', flecks: ['#789773','#52785f','#91a582'], verge: '#375b43', gravel: '#b7a48d', edge: '#f8d7d5', props: ['sakura','sakura','lantern','rock'] },
  city: { label: 'Midnight city', ground: '#151f32', flecks: ['#233047','#1b293c','#293449'], verge: '#101722', gravel: '#39495b', edge: '#80a8c9', props: ['building','building','lamp','lamp'] },
  snow: { label: 'Alpine snow', ground: '#b6d0d5', flecks: ['#d2e2e4','#9fbfc8','#c4dce0'], verge: '#72939f', gravel: '#a2bec8', edge: '#eef7f7', props: ['snowpine','snowpine','rock','bush'] },
  coast: { label: 'Sunset coast', ground: '#bca36c', flecks: ['#d2b981','#a88e59','#e1c38a'], verge: '#706e48', gravel: '#e1bf87', edge: '#fff0c9', props: ['palm','palm','rock','bush'] },
} as const;
export type ThemeId = keyof typeof THEMES;
type Context = CanvasRenderingContext2D;
export type Bounds = { minX: number; maxX: number; minY: number; maxY: number; scale: number; translateX: number; translateY: number };
export function seededRandom(seed: number) {
  let state = seed >>> 0;
  return () => { state = (Math.imul(1664525, state) + 1013904223) >>> 0; return state / 4294967296; };
}
export function terrain(ctx: Context, theme: ThemeId, width: number, height: number, seed: number) {
  const t = THEMES[theme];
  const random = seededRandom(seed ^ 0x39f291);
  ctx.fillStyle = t.ground; ctx.fillRect(0, 0, width, height);
  for (let i = 0; i < width * height / 30; i++) {
    ctx.fillStyle = t.flecks[i % t.flecks.length];
    ctx.fillRect(Math.floor(random()*width), Math.floor(random()*height), 1+Math.floor(random()*4), 1+Math.floor(random()*2));
  }
  if (theme === 'city') {
    ctx.fillStyle = '#303b4a';
    for(let x=0;x<width;x+=32) ctx.fillRect(x,0,1,height);
    for(let y=0;y<height;y+=32) ctx.fillRect(0,y,width,1);
  }
  if (theme === 'coast') {
    for (let x=0;x<width;x+=2) {
      const shore = Math.floor(height*.74+Math.sin(x*.026)*12+Math.sin(x*.061)*4);
      ctx.fillStyle='#e4cf9a'; ctx.fillRect(x,shore-4,2,height-shore+4);
      ctx.fillStyle='#4c9b9d'; ctx.fillRect(x,shore,2,height-shore);
      ctx.fillStyle='#85c9bb'; ctx.fillRect(x,shore,2,3);
      ctx.fillStyle='#377f91'; ctx.fillRect(x,shore+14,2,height-shore-14);
    }
    for(let i=0;i<180;i++) {const x=Math.floor(random()*width),y=Math.floor(height*.87+random()*height*.13);ctx.fillStyle='#70b8bd';ctx.fillRect(x,y,3+Math.floor(random()*7),1);}
  }
}
function prop(ctx: Context, name: string, x: number, y: number, variant: number) {
  ctx.save(); ctx.translate(Math.round(x),Math.round(y));
  const rect=(color:string,x:number,y:number,w:number,h:number)=>{ctx.fillStyle=color;ctx.fillRect(x,y,w,h);};
  rect('#101b2633',-8,4,22,7);
  if (name==='pine'||name==='snowpine') {
    rect('#594735',-2,-2,4,12);
    for(let i=0;i<3;i++){const w=6+i*6, yy=-26+i*7;rect('#193e32',-w/2,yy,w,10);rect('#397759',-w/2,yy+1,w/2,5);if(name==='snowpine')rect('#e0eeee',-w/2,yy,w,3);}
  } else if(name==='sakura') {
    rect('#6b4850',-2,-9,4,19);rect('#984f73',-13,-19,26,15);rect('#c87d9e',-10,-25,20,18);rect('#f0b2c7',-13,-20,12,9);rect('#ffd0d8',-5,-25,10,5);rect('#e19ab6',3,-15,11,8);
  } else if(name==='cactus') {
    rect('#42714d',-3,-22,6,29);rect('#67945e',-3,-22,2,26);rect('#42714d',-10,-14,5,13);rect('#42714d',-10,-5,10,4);rect('#42714d',4,-18,4,15);rect('#42714d',0,-6,8,4);
  } else if(name==='palm') {
    rect('#836343',-2,-12,4,22);rect('#325b45',-13,-19,26,5);rect('#447d52',-4,-29,8,20);rect('#548f5d',-12,-23,10,5);rect('#6ca46a',4,-24,9,6);rect('#2b6449',-10,-13,8,4);rect('#2b6449',4,-13,9,4);
  } else if(name==='building') {
    const w=24+variant*4,h=28+variant*6;rect('#0c1423',-w/2+4,-h/2+5,w,h);rect('#38485d',-w/2,-h/2,w,h);rect('#26374b',-w/2+3,-h/2+3,w-6,h-6);rect('#526478',-w/2,-h/2,w,3);rect('#17273a',-w/2+4,-h/2+5,w-8,5);for(let i=0;i<3;i++)rect(i%2?'#61bfcf':'#d6a567',-w/2+4+i*6,h/2-7,3,2);
  } else if(name==='lamp'||name==='lantern') {
    rect('#26313c',-1,-15,2,22);rect(name==='lamp'?'#9de3ff':'#eab16a',-4,-18,8,6);rect('#fff0b5',-2,-17,4,3);
  } else if(name==='rock') {
    rect('#685d57',-8,-4,16,10);rect('#a39b8c',-6,-8,11,9);rect('#c0b6a3',-5,-7,5,3);
  } else {rect('#42654c',-7,-7,14,10);rect('#779269',-5,-9,10,7);}
  ctx.restore();
}
export function decorations(ctx: Context, track: Track, bounds: Bounds, theme: ThemeId) {
  const random=seededRandom(track.seed ^ 0x5a82ff);
  const list=THEMES[theme].props;
  const placed: [number,number][]=[];
  for(let i=0;i<560;i++) {
    const x=bounds.minX+random()*(bounds.maxX-bounds.minX),y=bounds.minY+random()*(bounds.maxY-bounds.minY);
    if (theme==='coast') {const sx=x*bounds.scale+bounds.translateX,sy=y*bounds.scale+bounds.translateY;const shore=440*.74+Math.sin(sx*.026)*12+Math.sin(sx*.061)*4;if(sy>shore-12)continue;}
    if(track.points.some(([px,py])=>(px-x)**2+(py-y)**2<65**2))continue;
    if(placed.some(([px,py])=>(px-x)**2+(py-y)**2<(theme==='city'?48:26)**2))continue;
    placed.push([x,y]); prop(ctx,list[Math.floor(random()*list.length)],x,y,Math.floor(random()*3));
  }
}
