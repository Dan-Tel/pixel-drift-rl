import { LABELS, PALETTE, type Model, type ModelId } from './types';
import { MAX_DRIVERS, MAX_SEED, type RaceSession } from './useRace';

const SURFACES = { dry: 'Dry', wet: 'Wet', ice: 'Ice' } as const;

export function RaceSetup({ session, models }: { session: RaceSession; models: Model[] }) {
  const {
    seed,
    surface,
    drivers,
    track,
    busy,
    equalStart,
    changeEqualStart,
    changeSeed,
    changeSurface,
    changeDriver,
    removeDriver,
    addDriver,
  } = session;
  return (
    <aside className="left">
      <section className="panel">
        <div className="sectionHead">
          <h3>Circuit setup</h3>
          <span>01</span>
        </div>
        <label>Track seed</label>
        <div className="inline">
          <input
            type="number"
            min="0"
            max={MAX_SEED}
            value={seed}
            disabled={busy}
            onChange={(event) => changeSeed(Number(event.target.value))}
          />
          <button
            title="Random track"
            disabled={busy}
            onClick={() => {
              changeSeed(Math.floor(Math.random() * 1000000));
            }}
          >
            ⟳
          </button>
        </div>
        <label>Surface</label>
        <div className="segments">
          {(Object.keys(SURFACES) as (keyof typeof SURFACES)[]).map((s) => (
            <button
              key={s}
              disabled={busy}
              className={surface === s ? 'active' : ''}
              onClick={() => {
                changeSurface(s);
              }}
            >
              {SURFACES[s]}
            </button>
          ))}
        </div>
        <div className="spec">
          <span>Length</span>
          <b>{track ? Math.round(track.length) + ' m' : '—'}</b>
        </div>
        <div className="spec">
          <span>Grip</span>
          <b>{track ? Math.round(track.grip * 100) + '%' : '—'}</b>
        </div>
        <div className="spec">
          <span>Physics step</span>
          <b>160 ms</b>
        </div>
      </section>
      <section className="panel">
        <div className="sectionHead">
          <h3>Starting grid</h3>
          <span>
            {drivers.length}/{MAX_DRIVERS}
          </span>
        </div>
        {drivers.map((d, i) => (
          <div key={i} className="driverEdit">
            <div className="driverTop">
              <span className="number" style={{ color: PALETTE[d.color] }}>
                {String(i + 1).padStart(2, '0')}
              </span>
              <input
                value={d.name}
                maxLength={32}
                disabled={busy}
                onChange={(e) => changeDriver(i, { name: e.target.value })}
                aria-label={`Driver ${i + 1} name`}
              />
              <button
                disabled={busy || drivers.length === 1}
                onClick={() => {
                  removeDriver(i);
                }}
                title="Remove driver"
              >
                ×
              </button>
            </div>
            <div className="driverBottom">
              <select
                aria-label={`Driver ${i + 1} model`}
                disabled={busy}
                value={d.model}
                onChange={(e) => changeDriver(i, { model: e.target.value as ModelId, checkpoint: null })}
              >
                {Object.entries(LABELS).map(([k, v]) => (
                  <option
                    key={k}
                    value={k}
                    disabled={models.find((m) => m.id === k)?.available === false}
                  >
                    {v}
                  </option>
                ))}
              </select>
              <select
                aria-label="Car color"
                disabled={busy}
                value={d.color}
                style={{ color: PALETTE[d.color] }}
                onChange={(e) => changeDriver(i, { color: e.target.value })}
              >
                {Object.keys(PALETTE).map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </div>
            {!!models.find((m) => m.id === d.model)?.checkpoints?.length && (
              <select className="checkpointSelect" aria-label={`Driver ${i + 1} checkpoint`}
                disabled={busy} value={d.checkpoint || 'latest'}
                onChange={(e) => changeDriver(i, {checkpoint: e.target.value === 'latest' ? null : e.target.value})}>
                <option value="latest">Latest saved</option>
                {models.find((m) => m.id === d.model)?.checkpoints?.map(c => <option key={c.id} value={c.id}>{c.label}</option>)}
              </select>
            )}
          </div>
        ))}
        <label className="registryToggle"><input type="checkbox" checked={equalStart} disabled={busy} onChange={e => changeEqualStart(e.target.checked)}/> Equal start (ghost comparison)</label>
        <button
          className="add"
          disabled={busy || drivers.length >= MAX_DRIVERS}
          onClick={addDriver}
        >
          + Add driver
        </button>
      </section>
    </aside>
  );
}
