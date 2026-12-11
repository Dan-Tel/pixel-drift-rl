import { formatTime } from './format';
import { LABELS, TRAINABLE_MODELS, type History, type TrainableModel } from './types';
import type { TrainingMetric, TrainingSession } from './useTraining';

export function TrainingLab({ session }: { session: TrainingSession }) {
  const {
    benchmark,
    models,
    job,
    train,
    trainModel,
    episodes,
    trainSeed,
    resume, setResume, resumeVersion, checkpointEvery, setCheckpointEvery,
    trainingField,
    modelHistory,
    refresh,
    changeTrainModel,
    setEpisodes,
    setTrainSeed,
    setTrainingField,
  } = session;
  const isTraining = job.status === 'running';
  const historyBatchSize = trainModel === 'dqn' || trainModel === 'ppo' ? 100 : 500;
  const completedEpisodes = job.history?.at(-1)?.episode || 0;
  const start = job.startEpisode || 0;
  const progress = Math.max(0, (completedEpisodes - start) / Math.max(1, (job.episodes || 1) - start) * 100);
  return (
    <>
      <div className="headline">
        <div>
          <div className="eyebrow">EXPERIMENTS / REINFORCEMENT LEARNING</div>
          <h2>Training lab</h2>
          <p>Train new agents or resume saved checkpoints, inspect learning and evaluate on held-out tracks.</p>
        </div>
      </div>
      <div className="labGrid">
        <section className="panel">
          <div className="sectionHead">
            <h3>New experiment</h3>
            <span>CPU / NUMBA</span>
          </div>
          <label>Algorithm</label>
          <select
            aria-label="Algorithm"
            value={trainModel}
            onChange={(e) => changeTrainModel(e.target.value as TrainableModel)}
            disabled={isTraining}
          >
            {TRAINABLE_MODELS.map((model) => (
              <option key={model} value={model}>
                {LABELS[model]}
              </option>
            ))}
          </select>
          <label>Starting checkpoint</label>
          <select disabled={isTraining} value={resume} onChange={e => setResume(e.target.value)}>
            <option value="">From scratch (new run)</option>
            {models.find(m => m.id === trainModel)?.checkpoints?.map(c => <option key={c.id} value={c.id}>{c.label} · {c.resumable ? 'resume' : 'warm start'}</option>)}
          </select>
          {resumeVersion && <p className="hint">{resumeVersion.resumable ? 'Restore training state at an episode boundary.' : 'Legacy weights only: optimizer and replay state reset.'} New total: {(resumeVersion.episodes + episodes).toLocaleString()} episodes.</p>}
          <label>{resume ? 'Additional episodes' : 'Episodes'} (500–500,000)</label>
          <input
            type="number"
            min="500"
            max="500000"
            step="500"
            value={episodes}
            onChange={(e) => setEpisodes(Number(e.target.value))}
            disabled={isTraining}
          />
          <label>Random seed</label>
          <input
            type="number"
            min="0"
            max="2147483647"
            value={resumeVersion?.seed ?? trainSeed}
            onChange={(e) => setTrainSeed(Number(e.target.value))}
            disabled={isTraining || !!resume}
          />
          <label>Save checkpoint every N episodes</label>
          <input type="number" min={500} max={500000} step={500} value={checkpointEvery} disabled={isTraining} onChange={e => setCheckpointEvery(Number(e.target.value))}/>
          <button
            className="primary wide"
            onClick={train}
            disabled={isTraining || !Number.isInteger(episodes) || episodes < 500 || episodes > 500000 || !Number.isInteger(checkpointEvery) || checkpointEvery < 500 || checkpointEvery > 500000 || Math.floor(episodes / checkpointEvery) + 4 > 100}
          >
            {isTraining ? 'Training…' : resumeVersion ? (resumeVersion.resumable ? 'Resume training' : 'Warm start') : 'Train from scratch'}
          </button>
          <p className="hint">
            Every run creates independent versions. Initial, milestone and final snapshots are saved automatically; previous models are never overwritten.
          </p>
          <div className="spec">
            <span>Status</span>
            <b>{job.status}</b>
          </div>
          {job.savedCheckpoint && <p className="hint">Saved: {job.savedEpisode?.toLocaleString()} episodes</p>}
          {job.error && <p className="error">{job.error}</p>}
          {isTraining && (
            <div className="progress">
              <i style={{ width: `${progress}%` }} />
            </div>
          )}
        </section>
        <section className="panel">
          <div className="sectionHead">
            <h3>Learning curve</h3>
            <span>{LABELS[trainModel]}</span>
          </div>
          <div className="segments">
            {(['reward', 'completion', 'collisions'] as const).map((f) => (
              <button
                key={f}
                className={trainingField === f ? 'active' : ''}
                onClick={() => setTrainingField(f)}
              >
                {f}
              </button>
            ))}
          </div>
          <LearningCurve history={modelHistory} field={trainingField} />
          <p className="hint">
            Each point is the average of up to {historyBatchSize} training episodes. Random starting
            positions are used during training; evaluation uses full laps.
          </p>
        </section>
        <section className="panel">
          <div className="sectionHead">
            <h3>Model garage</h3>
            <span>SAVED</span>
          </div>
          {models.map((m) => (
            <div className="modelRow" key={m.id}>
              <div>
                <b>{m.label}</b>
                <small>
                  {m.episodes !== undefined
                    ? `${m.episodes.toLocaleString()} episodes · ${m.seconds}s`
                    : m.available
                      ? 'Rule-based'
                      : 'Not trained'}
                </small>
              </div>
              <span className={m.available ? 'ok' : 'muted'}>
                {m.available ? 'READY' : 'MISSING'}
              </span>
              {!!m.checkpoints?.length && <details className="registryDetails"><summary>{m.checkpoints.length} checkpoints</summary>
                {m.checkpoints.map(c => <div key={c.id} className="registryVersion"><b>{c.label}</b><small>{c.id === m.latestCheckpoint ? 'Latest · ' : ''}{c.resumable ? 'Resume supported' : 'Weights only'}{c.parent ? ' · Branched' : ''}</small></div>)}
              </details>}
            </div>
          ))}
        </section>
      </div>
      <section className="panel benchmark">
        <div className="sectionHead">
          <h3>Held-out benchmark</h3>
          <span>{benchmark?.scenarios || 0} SCENARIOS</span>
        </div>
        <p className="muted">
          Same seeds and initial states for all policies · full laps · mixed dry, wet and ice ·{' '}
          {benchmark?.maxSeconds || 64}s timeout.
        </p>
        <div className="tableWrap">
          <table>
            <thead>
              <tr>
                <th>MODEL</th>
                <th>FINISH %</th>
                <th>RAW TIME*</th>
                <th>ADJ. TIME*</th>
                <th>COLLISIONS</th>
                <th>OFFROAD S</th>
                <th>REWARD</th>
                <th>PROGRESS %</th>
              </tr>
            </thead>
            <tbody>
              {benchmark?.results.map((r) => (
                <tr key={r.model}>
                  <td>
                    <b>{LABELS[r.model]}</b>{r.checkpoint && <small className="benchmarkVersion" title={r.checkpoint}>{r.checkpoint === 'legacy' ? 'legacy' : r.checkpoint.split('_').slice(0,2).join(' · ') + ' · ' + r.checkpoint.split('_')[2]?.slice(0,8)}</small>}
                  </td>
                  <td>{r.completion.toFixed(1)}%</td>
                  <td>{formatTime(r.meanTime)}</td>
                  <td>{formatTime(r.adjustedTime)}</td>
                  <td>{r.collisions.toFixed(2)}</td>
                  <td>{r.offroadSeconds.toFixed(2)}</td>
                  <td>{r.reward.toFixed(2)}</td>
                  <td>{r.progress.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint">
          *DNF is assigned the timeout in mean time. Adjusted time adds 3s per barrier hit, equally
          for every policy. Results are measured, not guaranteed. The predictive baseline is a
          separate, lookahead controller.
        </p>
        <button onClick={() => refresh()}>↻ Refresh results</button>
      </section>
    </>
  );
}

function LearningCurve({
  history,
  field = 'reward',
}: {
  history: History[];
  field?: TrainingMetric;
}) {
  const values = history.map((entry) => entry[field]);
  if (!values.length) return <p className="muted">No training data.</p>;
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const span = maximum - minimum || 1;
  const intervals = Math.max(1, values.length - 1);
  const points = values
    .map((value, index) => {
      const x = 10 + (index * 280) / intervals;
      const y = 85 - ((value - minimum) * 69) / span;
      return `${x},${y}`;
    })
    .join(' ');
  return (
    <div className="chart">
      <svg viewBox="0 0 300 96" role="img" aria-label={`${field} training curve`}>
        <path
          d="M10 16H290 M10 50H290 M10 85H290"
          stroke="#33434b"
          strokeDasharray="4 5"
          fill="none"
        />
        <polyline
          points={points}
          fill="none"
          stroke="var(--mint)"
          strokeWidth="2"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      <div className="chartLabels">
        <span>{minimum.toFixed(2)}</span>
        <span>{history.at(-1)?.episode.toLocaleString()} episodes</span>
        <span>{maximum.toFixed(2)}</span>
      </div>
    </div>
  );
}
