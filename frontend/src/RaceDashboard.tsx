import { AgentInspector } from './AgentInspector';
import { RaceReplay } from './RaceReplay';
import { RaceSetup } from './RaceSetup';
import type { Model } from './types';
import type { RaceSession } from './useRace';

export function RaceDashboard({ session, models }: { session: RaceSession; models: Model[] }) {
  const { busy, track, drivers, start, actualDrivers, selected, setSelected, frame, race } =
    session;
  return (
    <>
      <div className="headline">
        <div>
          <div className="eyebrow">SIMULATION / LIVE SESSION</div>
          <h2>Race control</h2>
          <p>One circuit. Different policies. Same physics.</p>
        </div>
        <button className="primary" disabled={busy || !track || !drivers.length} onClick={start}>
          {busy ? 'Preparing race…' : '▶  Start race'}
        </button>
      </div>
      <div className="dashboard">
        <RaceSetup session={session} models={models} />
        <RaceReplay session={session} />
        <AgentInspector
          actualDrivers={actualDrivers}
          selected={selected}
          setSelected={setSelected}
          car={frame?.[selected]}
          features={race?.features}
          actions={race?.actions}
        />
      </div>
    </>
  );
}
