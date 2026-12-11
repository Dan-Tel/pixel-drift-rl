import { useMemo, useState } from 'react';
import { formatTime } from './format';
import TrackCanvas, { type CameraMode } from './TrackCanvas';
import { THEMES, type ThemeId } from './visualThemes';
import { useEngineAudio } from './useEngineAudio';
import { LABELS, PALETTE, type Car, type AnalysisMode } from './types';
import { useReplayPredictions } from './useReplayPredictions';
import { collisionBins, type AnalysisOptions } from './raceAnalysis';
import type { RaceSession } from './useRace';

const COLLISION_PENALTY_SECONDS = 3;

function adjustedTime(finish: number, collisions: number) {
  return finish + COLLISION_PENALTY_SECONDS * collisions;
}

function compareStandings(first: Car, second: Car) {
  if (first.finished !== null && second.finished !== null) {
    return (
      adjustedTime(first.finished, first.collisions) -
      adjustedTime(second.finished, second.collisions)
    );
  }
  if (first.finished !== null) return -1;
  if (second.finished !== null) return 1;
  return second.progress - first.progress || first.id - second.id;
}

export function RaceReplay({ session }: { session: RaceSession }) {
  return (
    <main className="center">
      <RaceArena session={session} />
      <Leaderboard session={session} />
    </main>
  );
}

function RaceArena({ session }: { session: RaceSession }) {
  const {
    seed,
    playing,
    countdown,
    ended,
    race,
    track,
    index,
    selected,
    actualDrivers,
    trails,
    labels,
    elapsed,
    speed,
    lastFrame,
    togglePlayback,
    seek,
    stepForward,
    setTrails,
    setLabels,
    setSpeed,
    downloadRace,
  } = session;
  const [theme, setTheme] = useState<ThemeId>('forest');
  const [camera, setCamera] = useState<CameraMode>('overview');
  const [effects, setEffects] = useState(true);
  const [mode, setMode] = useState<AnalysisMode>('none');
  const [full, setFull] = useState(false);
  const [all, setAll] = useState(true);
  const [speedMetric, setSpeedMetric] = useState<'speed'|'acceleration'>('speed');
  const [steps, setSteps] = useState(8);
  const [focusAction, setFocusAction] = useState<number|null>(null);
  const [showPredictionTable, setShowPredictionTable] = useState(false);
  const [livePrediction, setLivePrediction] = useState(true);
  const predictionEnabled = mode === 'prediction' && (!playing || livePrediction);
  const { predictions, error: predictionError, loading: predictionLoading } = useReplayPredictions(race, selected, steps, predictionEnabled);
  // Replay frame n stores the decision that moved the car from n-1 to n.
  // While playing, show the decision for the interval currently on screen;
  // when paused, match the recorded decision in Agent Inspector.
  const frameIndex = Math.floor(index);
  const predictionIndex = playing || frameIndex === 0 ? frameIndex + 1 : frameIndex;
  const decision = race?.frames[predictionIndex]?.[selected]?.decision;
  const prediction = predictionEnabled && decision ? predictions?.[predictionIndex] ?? null : null;
  const analysis:AnalysisOptions={mode,full,all,speedMetric,prediction,action:decision?.action??null,focusAction};
  const mapEnd=full?lastFrame:Math.floor(index);
  const hitCount=useMemo(()=>mode==='collisions'&&race?collisionBins(race,mapEnd,selected,all).reduce((n,b)=>n+b.count,0):0,[mode,race,mapEnd,selected,all]);
  const audio = useEngineAudio(playing, session.frame?.[selected], speed);
  return (
    <section className="panel arena">
      <div className="arenaTop">
        <div>
          <span className="eyebrow">TOP-DOWN / CIRCUIT VIEW</span>
          <h3>
            Pixel circuit <span className="muted">#{seed}</span>
          </h3>
        </div>
        <div className={'raceState ' + (playing ? 'live' : '')}>
          {countdown !== null ? 'STARTING' : ended ? 'FINISHED' : playing ? '● RACING' : race ? 'PAUSED' : 'READY'}
        </div>
      </div>
      <div className="visualControls">
        <label>BIOME <select aria-label="Visual theme" value={theme} onChange={e=>setTheme(e.target.value as ThemeId)}>{Object.entries(THEMES).map(([id,t])=><option key={id} value={id}>{t.label}</option>)}</select></label>
        <label>CAMERA <select aria-label="Camera mode" value={camera} onChange={e=>setCamera(e.target.value as CameraMode)}><option value="overview">Overview</option><option value="selected">Selected driver</option><option value="leader">Race leader</option></select></label>
        <label className="check"><input type="checkbox" checked={effects} onChange={e=>setEffects(e.target.checked)}/> Effects</label>
        <button type="button" aria-pressed={audio.enabled} title={audio.error||'Engine sound for selected driver'} onClick={()=>void audio.toggle()}>{audio.enabled?'Sound on':'Sound off'}</button>
      </div>
      <div className="analysisControls">
        <div className="analysisTabs" role="group" aria-label="Race analysis mode">
          {([['none','Race'],['prediction','Action prediction'],['collisions','Collision heatmap'],['lines','Racing lines'],['speed','Speed map']] as const).map(([id,label])=><button key={id} type="button" aria-pressed={mode===id} onClick={()=>setMode(id)}>{label}</button>)}
        </div>
        {mode!=='none' && mode!=='prediction' && <div className="analysisFilters">
          <label>Range <select value={full?'full':'elapsed'} onChange={e=>setFull(e.target.value==='full')}><option value="elapsed">Up to current frame</option><option value="full">Entire replay</option></select></label>
          {mode!=='speed' && <label>Drivers <select value={all?'all':'selected'} onChange={e=>setAll(e.target.value==='all')}><option value="all">All drivers</option><option value="selected">Selected driver</option></select></label>}
          {mode==='speed' && <label>Metric <select value={speedMetric} onChange={e=>setSpeedMetric(e.target.value as 'speed'|'acceleration')}><option value="speed">Speed</option><option value="acceleration">Speed change</option></select></label>}
        </div>}
        {mode==='prediction' && <div className="analysisFilters">
          <label>Horizon <select value={steps} onChange={e=>setSteps(Number(e.target.value))}>{[3,5,8,12,20].map(n=><option key={n} value={n}>{(n*(race?.dt??.16)).toFixed(2)} s</option>)}</select></label>
          <label>Compare <select value={focusAction??'all'} onChange={e=>setFocusAction(e.target.value==='all'?null:Number(e.target.value))}><option value="all">All actions</option>{race?.actions.map((a,i)=><option key={i} value={i}>{a}</option>)}</select></label>
          <label className="check"><input type="checkbox" checked={livePrediction} onChange={e=>setLivePrediction(e.target.checked)}/> Live prediction</label>
          <label className="check"><input type="checkbox" checked={showPredictionTable} onChange={e=>setShowPredictionTable(e.target.checked)}/> Show table</label>
        </div>}
      </div>
      {audio.error && <div className="visualAudioError">{audio.error}</div>}
      <TrackCanvas
        track={track}
        race={race}
        index={mode==='prediction' && !playing?Math.floor(index):index}
        selected={selected}
        drivers={actualDrivers}
        trails={trails}
        showLabels={labels}
        theme={theme}
        camera={camera}
        effects={effects}
        countdown={countdown}
        analysis={analysis}
      />
      {mode!=='none' && <div className="analysisLegend">
        {!race ? <span>Start a race to collect telemetry.</span> : mode==='prediction' ? <>
          <span><i style={{background:'#70f0ba'}}/> Chosen action</span><span><i style={{background:'#f4d279'}}/> Alternative</span><span><i style={{background:'#ff766b'}}/> Alternative hits barrier</span>
          <small>White ring = decision start. Each action is held fixed; this is a physics forecast, not the agent's plan.</small>
          <small className="predictionStatus" role={predictionError ? 'alert' : undefined}>
            {playing && !livePrediction ? 'Live prediction off.' : predictionError ? predictionError : predictionLoading ? 'Preparing replay forecasts…' : !decision ? 'No decision at this frame.' : playing ? 'Live · current action interval' : frameIndex === 0 ? 'Initial action' : 'Paused · recorded decision (before action)'}
          </small>
          {showPredictionTable && <div className="predictionTable"><table><thead><tr><th>Action</th><th>Δ progress</th><th>Reward*</th><th>Hits</th></tr></thead><tbody>{race.actions.map((name,i)=>{
            const path=prediction?.paths[i];
            return <tr key={i} className={i===decision?.action && prediction?'selected':''} onClick={()=>setFocusAction(i===focusAction?null:i)}><td>{name}</td><td>{path?.progress.toFixed(1)??'—'}</td><td>{path?.reward.toFixed(2)??'—'}</td><td>{path?.collisions??'—'}</td></tr>;
          })}</tbody></table><small>* Undiscounted simulated reward over the selected horizon, not a Q-value.</small></div>}

        </> : mode==='collisions' ? <><span><i style={{background:'#ff532f'}}/> {hitCount} barrier hits</span><small>Intensity relative to the busiest 22-unit cell. Locations use post-impact positions.</small></> : mode==='lines' ? <>{actualDrivers.filter((_,i)=>all||i===selected).map((d,i)=><span key={i}><i style={{background:PALETTE[d.color]}}/>{d.name} / {LABELS[d.model]}</span>)}</> : speedMetric==='speed' ? <><span className="speedGradient"/><span>0 → 132 units/s</span><small>Selected driver · segment mean speed</small></> : <><span><i style={{background:'#68e5a2'}}/> Speeding up</span><span><i style={{background:'#ff795c'}}/> Slowing down</span><span><i style={{background:'#e6df9e'}}/> Stable</span><span><i style={{background:'#ff76e0'}}/> Impact</span><small>Actual speed change, not throttle command.</small></>}
      </div>}
      <div className="controls">
        <div className="inline">
          <button disabled={!race} onClick={togglePlayback}>
            {playing ? 'Ⅱ' : '▶'}
          </button>
          <button title="Reset replay" disabled={!race} onClick={() => seek(0)}>
            ↺
          </button>
          <button title="Step forward" disabled={!race} onClick={stepForward}>
            ▷|
          </button>
          <span className="clock">{formatTime(elapsed)}</span>
        </div>
        <div className="inline">
          <label className="check">
            <input type="checkbox" checked={trails} onChange={(e) => setTrails(e.target.checked)} />
            Trails
          </label>
          <label className="check">
            <input type="checkbox" checked={labels} onChange={(e) => setLabels(e.target.checked)} />
            Labels
          </label>
          <select
            aria-label="Replay speed"
            value={speed}
            onChange={(e) => setSpeed(Number(e.target.value))}
          >
            {[0.25, 0.5, 1, 2, 4, 8].map((s) => (
              <option key={s} value={s}>
                {s}×
              </option>
            ))}
          </select>
        </div>
      </div>
      <input
        className="timeline"
        type="range"
        aria-label="Replay timeline"
        disabled={!race}
        min={0}
        max={Math.max(1, lastFrame)}
        step={1}
        value={Math.floor(index)}
        onChange={(event) => seek(Number(event.target.value))}
      />
      <div className="arenaFoot">
        <span>Ghost racing · +3s per barrier hit</span>
        <button disabled={!race} onClick={downloadRace}>
          ↓ Export replay
        </button>
      </div>
    </section>
  );
}

function Leaderboard({ session }: { session: RaceSession }) {
  const { elapsed, frame, actualDrivers, selected, setSelected, ended } = session;
  const standings = useMemo(() => {
    if (frame?.length) return [...frame].sort(compareStandings);
    return actualDrivers.map((_, id) => ({ id, progress: 0, finished: null, collisions: 0 }));
  }, [frame, actualDrivers]);
  return (
    <section className="panel standings">
      <div className="sectionHead">
        <h3>Live leaderboard</h3>
        <span>{formatTime(elapsed)}</span>
      </div>
      <div className="tableWrap">
        <table>
          <thead>
            <tr>
              <th>POS</th>
              <th>DRIVER / POLICY</th>
              <th>PROGRESS</th>
              <th>TIME + PEN.</th>
              <th>HITS</th>
            </tr>
          </thead>
          <tbody>
            {standings.map((car, rank) => {
              const driver = actualDrivers[car.id];
              return (
                <tr
                  key={car.id}
                  className={selected === car.id ? 'selected' : ''}
                  onClick={() => setSelected(car.id)}
                >
                  <td>
                    <span className="rank">{String(rank + 1).padStart(2, '0')}</span>
                  </td>
                  <td>
                    <div className="driverName">
                      <img src={`/assets/car-${driver.color}.png`} />
                      <div>
                        <b>{driver.name || 'Unnamed'}</b>
                        <small>{LABELS[driver.model]}{driver.checkpointLabel ? ` · ${driver.checkpointLabel}` : ''}</small>
                      </div>
                    </div>
                  </td>
                  <td>
                    <div className="progress">
                      <i
                        style={{
                          width: `${car.progress * 100}%`,
                          background: PALETTE[driver.color],
                        }}
                      />
                    </div>
                    <small>{(100 * car.progress).toFixed(1)}%</small>
                  </td>
                  <td>
                    {car.finished !== null
                      ? formatTime(adjustedTime(car.finished, car.collisions))
                      : ended
                        ? 'DNF'
                        : '—'}
                  </td>
                  <td>{car.collisions}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
