import { useEffect, useRef, useState } from 'react';
import { drawAnalysis, type AnalysisOptions } from './raceAnalysis';
import { THEMES, terrain, decorations, type ThemeId } from './visualThemes';
import { PALETTE, type Car, type Driver, type Race, type Track } from './types';

const WIDTH = 640;
const HEIGHT = 440;
const TRACK_PADDING = 64;
const TRAIL_FRAMES = 100;

type Context = CanvasRenderingContext2D;
type CarPosition = Pick<Car, 'id' | 'x' | 'y' | 'angle' | 'slip'>;

function loadImage(name: string) {
  const image = new Image();
  image.src = '/assets/' + name + '.png';
  return image;
}

const assets: Record<string, HTMLImageElement> = {};
for (const name of [
  'asphalt',
  'wet',
  'ice',
  ...Object.keys(PALETTE).map((color) => 'car-' + color),
]) {
  assets[name] = loadImage(name);
}

function trackViewport(track: Track) {
  const xs = track.points.map(([x]) => x);
  const ys = track.points.map(([, y]) => y);
  const minX = Math.min(...xs) - TRACK_PADDING;
  const maxX = Math.max(...xs) + TRACK_PADDING;
  const minY = Math.min(...ys) - TRACK_PADDING;
  const maxY = Math.max(...ys) + TRACK_PADDING;
  const scale = Math.min(WIDTH / (maxX - minX), HEIGHT / (maxY - minY));
  return {
    scale,
    translateX: WIDTH / 2 - ((minX + maxX) / 2) * scale,
    translateY: HEIGHT / 2 - ((minY + maxY) / 2) * scale,
    minX,
    maxX,
    minY,
    maxY,
  };
}

type Viewport = ReturnType<typeof trackViewport>;

function applyViewport(ctx: Context, viewport: Viewport) {
  ctx.translate(viewport.translateX, viewport.translateY);
  ctx.scale(viewport.scale, viewport.scale);
}

function tile(ctx: Context, name: string, fallback: string) {
  const image = assets[name];
  if (image?.complete && image.naturalWidth) {
    return ctx.createPattern(image, 'repeat') || fallback;
  }
  return fallback;
}

function traceCenterline(ctx: Context, track: Track) {
  ctx.beginPath();
  ctx.moveTo(track.points[0][0], track.points[0][1]);
  for (const [x, y] of track.points.slice(1)) ctx.lineTo(x, y);
  ctx.closePath();
}

function drawCurb(ctx: Context, track: Track) {
  ctx.lineWidth = 3;
  for (let index = 0; index < track.points.length; index += 2) {
    const nextIndex = (index + 2) % track.points.length;
    const [x, y] = track.points[index];
    const [nextX, nextY] = track.points[nextIndex];
    const heading = track.headings[index];
    const nextHeading = track.headings[nextIndex];
    ctx.strokeStyle = index % 4 === 0 ? '#d45d4c' : '#e4d7b4';
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(x - Math.sin(heading) * 25 * side, y + Math.cos(heading) * 25 * side);
      ctx.lineTo(
        nextX - Math.sin(nextHeading) * 25 * side,
        nextY + Math.cos(nextHeading) * 25 * side,
      );
      ctx.stroke();
    }
  }
}

function drawStartLine(ctx: Context, track: Track) {
  const [x, y] = track.points[0];
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(track.headings[0]);
  for (let row = 0; row < 12; row++) {
    for (let column = 0; column < 2; column++) {
      ctx.fillStyle = (column + row) % 2 ? '#232b31' : '#e6e7d9';
      ctx.fillRect(column * 4 - 4, row * 4 - 24, 4, 4);
    }
  }
  ctx.restore();
}

function drawRoad(ctx: Context, track: Track, theme: ThemeId) {
  const colors = THEMES[theme];
  traceCenterline(ctx, track);
  // Wide strokes form the verge and road edges beneath the narrower surface.
  const edges = [
    { width: 74, color: colors.verge },
    { width: 68, color: colors.gravel },
    { width: 62, color: '#293238' },
    { width: 53, color: colors.edge },
  ];
  for (const { width, color } of edges) {
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  ctx.lineWidth = 48;
  ctx.strokeStyle = tile(ctx, track.surface === 'dry' ? 'asphalt' : track.surface, '#424a50');
  ctx.stroke();
  drawCurb(ctx, track);

  ctx.lineWidth = 0.85;
  ctx.strokeStyle = track.surface === 'ice' ? '#6c99a1' : '#74808a';
  ctx.setLineDash([7, 13]);
  traceCenterline(ctx, track);
  ctx.stroke();
  ctx.setLineDash([]);
  drawStartLine(ctx, track);
}

function renderBackground(track: Track, theme: ThemeId) {
  const canvas = document.createElement('canvas');
  canvas.width = WIDTH;
  canvas.height = HEIGHT;
  const ctx = canvas.getContext('2d')!;
  const viewport = trackViewport(track);
  ctx.imageSmoothingEnabled = false;
  terrain(ctx, theme, WIDTH, HEIGHT, track.seed);

  ctx.save();
  applyViewport(ctx, viewport);
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  decorations(ctx, track, viewport, theme);
  drawRoad(ctx, track, theme);
  ctx.restore();
  return { canvas, viewport };
}

function startingPositions(track: Track, driverCount: number): CarPosition[] {
  const [x, y] = track.points[0];
  const angle = track.headings[0];
  return Array.from({ length: driverCount }, (_, id) => {
    const offset = driverCount === 1 ? 0 : -9 + (id * 18) / (driverCount - 1);
    return {
      id,
      x: x - Math.sin(angle) * offset,
      y: y + Math.cos(angle) * offset,
      angle,
      slip: 0,
    };
  });
}

function interpolate(car: CarPosition, next: CarPosition | undefined, fraction: number) {
  // Interpolate through the shortest turn when the angle crosses ±π.
  const headingChange = next ? next.angle - car.angle : 0;
  const rotation = Math.atan2(Math.sin(headingChange), Math.cos(headingChange));
  return {
    id: car.id,
    x: car.x + (next ? next.x - car.x : 0) * fraction,
    y: car.y + (next ? next.y - car.y : 0) * fraction,
    angle: car.angle + rotation * fraction,
    slip: car.slip,
  };
}

function drawTrails(ctx: Context, race: Race, frameIndex: number, selected: number) {
  for (let frame = Math.max(0, frameIndex - TRAIL_FRAMES); frame < frameIndex; frame++) {
    const nextFrame = race.frames[frame + 1];
    for (const car of race.frames[frame]) {
      if (Math.abs(car.slip) > 0.13 || car.offroad) {
        ctx.strokeStyle = car.offroad ? '#b6a17799' : '#141b20a0';
        ctx.lineWidth = 1.4;
      } else if (car.id === selected) {
        ctx.strokeStyle = PALETTE[race.drivers[car.id].color] + '65';
        ctx.lineWidth = 1;
      } else {
        continue;
      }
      const next = nextFrame[car.id];
      ctx.beginPath();
      ctx.moveTo(car.x, car.y);
      ctx.lineTo(next.x, next.y);
      ctx.stroke();
    }
  }
}

function drawCar(
  ctx: Context,
  car: CarPosition,
  driver: Driver,
  selected: boolean,
  night: boolean,
) {
  const { x, y, angle, slip } = car;
  const color = PALETTE[driver.color] || PALETTE.cyan;
  ctx.save();
  ctx.translate(x, y);
  if (selected) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.arc(0, 0, 12, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = '#ffffff88';
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(Math.cos(angle + slip) * 18, Math.sin(angle + slip) * 18);
    ctx.stroke();
  }
  ctx.rotate(angle);
  if (night) {
    ctx.fillStyle = '#fff0a62c';
    ctx.beginPath(); ctx.moveTo(7,-4); ctx.lineTo(47,-15); ctx.lineTo(47,15); ctx.lineTo(7,4); ctx.closePath(); ctx.fill();
  }
  ctx.fillStyle = '#14201c88';
  ctx.fillRect(-7, -3, 17, 9);
  const sprite = assets['car-' + driver.color];
  if (sprite?.complete && sprite.naturalWidth) {
    ctx.drawImage(sprite, -9, -5.4, 18, 10.8);
  } else {
    ctx.fillStyle = color;
    ctx.fillRect(-8, -4, 16, 8);
  }
  ctx.restore();

}

export type CameraMode = 'overview' | 'selected' | 'leader';

function drawEffects(ctx: Context, race: Race, frameIndex: number, fraction: number) {
  for (let j=Math.max(1,frameIndex-8); j<=frameIndex; j++) {
    const age=frameIndex-j+fraction;
    for(const car of race.frames[j] || []) {
      const prev=race.frames[j-1]?.[car.id];
      if (!prev || car.finished !== null) continue;
      const hit=car.collisions>prev.collisions;
      if(hit && age<5) {
        ctx.globalAlpha=Math.max(0,1-age/5);
        for(let n=0;n<8;n++){const a=n*Math.PI/4+j;ctx.fillStyle=n%2?'#ffd76b':'#f9894c';ctx.fillRect(car.x+Math.cos(a)*age*4,car.y+Math.sin(a)*age*4,3,2);}
      }
      if ((Math.abs(car.slip)>.13||car.offroad)&&car.speed>5) {
        ctx.globalAlpha=Math.max(0,.45*(1-age/9));
        ctx.fillStyle=car.offroad?'#d5b88f':'#c2c9cb';
        for(let n=0;n<3;n++){const drift=Math.sin(j*7+car.id*3+n)*age*1.3;const x=car.x-Math.cos(car.angle)*8+drift,y=car.y-Math.sin(car.angle)*8+Math.cos(j+n)*age;const size=2+age*.55;ctx.fillRect(Math.round(x),Math.round(y),size,size);}
      }
      ctx.globalAlpha=1;
    }
  }
}

interface TrackCanvasProps {
  track: Track | null;
  race: Race | null;
  index: number;
  selected: number;
  trails: boolean;
  drivers: Driver[];
  showLabels: boolean;
  theme: ThemeId;
  camera: CameraMode;
  effects: boolean;
  countdown: number | null;
  analysis: AnalysisOptions;
}

export default function TrackCanvas({
  track,
  race,
  index,
  selected,
  trails,
  drivers,
  showLabels, theme, camera, effects, countdown, analysis,
}: TrackCanvasProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const background = useRef<ReturnType<typeof renderBackground> | null>(null);
  const [assetsReady, setAssetsReady] = useState(false);
  const overlay = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let active = true;
    Promise.all(
      Object.values(assets).map((image) =>
        image.complete
          ? Promise.resolve()
          : new Promise<void>((resolve) => {
            image.addEventListener('load', () => resolve(), { once: true });
            image.addEventListener('error', () => resolve(), { once: true });
          }),
      ),
    ).then(() => {
      if (active) setAssetsReady(true);
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    background.current = track ? renderBackground(track, theme) : null;
  }, [track, assetsReady, theme]);

  useEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = '#203e30';
    ctx.fillRect(0, 0, WIDTH, HEIGHT);
    if (!track || !background.current) return;


    const frameIndex = Math.floor(index);
    const fraction = index - frameIndex;
    const frame = race?.frames[Math.min(frameIndex, race.frames.length - 1)] || [];
    const nextFrame = race?.frames[Math.min(frameIndex + 1, race.frames.length - 1)] || frame;
    const cars = frame.length ? frame : startingPositions(track, drivers.length);

    const positions = cars.map(car=>interpolate(car,nextFrame[car.id],fraction));
    const vp=background.current.viewport;
    const leader=frame.reduce<Car|undefined>((best,c)=>!best || (c.finished!==null && best.finished===null) || (c.finished===null && best.finished===null && c.progress>best.progress) || (c.finished!==null && best.finished!==null && c.finished+3*c.collisions<best.finished+3*best.collisions) ? c : best,undefined);
    const target=positions.find(c=>c.id===(camera==='leader'?(leader?.id??0):selected));
    const zoom=camera==='overview'||!target?1:2.4;
    const left=target?Math.max(0,Math.min(WIDTH-WIDTH/zoom,target.x*vp.scale+vp.translateX-WIDTH/zoom/2)):0;
    const top=target?Math.max(0,Math.min(HEIGHT-HEIGHT/zoom,target.y*vp.scale+vp.translateY-HEIGHT/zoom/2)):0;
    ctx.drawImage(background.current.canvas,left,top,WIDTH/zoom,HEIGHT/zoom,0,0,WIDTH,HEIGHT);
    ctx.save();
    ctx.scale(zoom,zoom);ctx.translate(-left,-top);
    applyViewport(ctx, vp);
    if (trails && race && analysis.mode === 'none') drawTrails(ctx, race, frameIndex, selected);
    if (race && analysis.mode !== 'none') drawAnalysis(ctx, race, frameIndex, selected, analysis);
    if (effects && race && analysis.mode === 'none') drawEffects(ctx,race,frameIndex,fraction);
    for (const position of positions) {
      const car = position;
      const driver = drivers[car.id];
      if (driver) {
        drawCar(ctx, position, driver, car.id === selected, theme === 'city');
      }
    }
    ctx.restore();
    if (overlay.current) {
      const layer=overlay.current;
      // DOM text stays sharp at any CSS size and zoom level.
      for (const child of Array.from(layer.children) as HTMLElement[]) {
        const car=positions.find(c=>c.id===Number(child.dataset.car));
        if(!car){child.hidden=true;continue;}
        const x=(car.x*vp.scale+vp.translateX-left)*zoom;
        const y=(car.y*vp.scale+vp.translateY-top)*zoom;
        child.hidden=!showLabels||x<0||x>WIDTH||y<0||y>HEIGHT;
        child.style.left=`${x/WIDTH*100}%`;child.style.top=`${y/HEIGHT*100}%`;
      }
    }
  }, [track, race, index, selected, trails, drivers, showLabels, assetsReady, theme, camera, effects, analysis]);

  return (
    <div className="visualTrack">
      <canvas ref={canvas} width={WIDTH} height={HEIGHT} className="trackCanvas" aria-label="Top down racing track" />
      <div className="trackLabels" ref={overlay} aria-hidden="true" style={{visibility:track?'visible':'hidden'}}>
        {drivers.map((d,id)=><span key={id} data-car={id} className="carLabel" style={{color:PALETTE[d.color]}} hidden>{d.name || d.model}</span>)}
      </div>
      {track && <div className="trackInfo"><b>{THEMES[theme].label.toUpperCase()} / {track.seed}</b><span>{track.surface.toUpperCase()} · {Math.round(track.length)} M</span></div>}
      {camera!=='overview' && <div className="cameraTag">{camera==='leader'?'LEADER CAM':'FOLLOW CAM'}</div>}
      {countdown!==null && <div className="startLights" role="status"><div>{[1,2,3].map(n=><i key={n} className={n<=countdown?'lit':''}/>)}</div><b>{countdown}</b></div>}
    </div>
  );
}
