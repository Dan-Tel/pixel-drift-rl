import { LABELS, type Car, type Decision, type Driver } from './types';

const BIN_LABELS = [
  ['far left', 'left', 'center', 'right', 'far right'],
  ['hard left', 'left', 'slight left', 'aligned', 'slight right', 'right', 'hard right'],
  ['0–27', '27–54', '54–81', '81–108', '108+'],
  ['left', 'stable', 'right'],
  ['hard left', 'left', 'straight', 'right', 'hard right'],
  ['hard left', 'left', 'straight', 'right', 'hard right'],
  ['ice', 'wet', 'dry'],
];

interface AgentInspectorProps {
  actualDrivers: Driver[];
  selected: number;
  setSelected: (id: number) => void;
  car?: Car;
  features?: string[];
  actions?: string[];
}

function ActionScores({ decision, actions }: { decision: Decision; actions?: string[] }) {
  const { q, probabilities, visits, value } = decision;
  const scores = probabilities ?? q;
  if (!scores) {
    return <p className="muted tiny">Rule-based policy.</p>;
  }
  const minimum = Math.min(...scores);
  const maximum = Math.max(...scores);
  const heading = probabilities
    ? 'Action probabilities / PPO'
    : visits
      ? 'Action values / Q-table'
      : 'Action values / DQN';

  return (
    <>
      <div className="subhead">{heading}</div>
      <div className={visits ? 'qvalues' : 'qvalues noVisits'}>
        {scores.map((score, index) => {
          const width = probabilities
            ? 100 * score
            : maximum === minimum
              ? 50
              : 8 + (92 * (score - minimum)) / (maximum - minimum);
          return (
            <div key={index} className={decision.action === index ? 'chosen' : ''}>
              <span>{actions?.[index]}</span>
              <div className="qbar">
                <i style={{ width: `${width}%` }} />
              </div>
              <b>{probabilities ? `${(100 * score).toFixed(1)}%` : score.toFixed(2)}</b>
              {visits && <small title="Training visits">{visits[index]}×</small>}
            </div>
          );
        })}
      </div>
      {value !== undefined && (
        <div className="spec">
          <span>Critic value</span>
          <b>{value.toFixed(2)}</b>
        </div>
      )}
    </>
  );
}

export function AgentInspector({
  actualDrivers,
  selected,
  setSelected,
  car,
  features,
  actions,
}: AgentInspectorProps) {
  const decision = car?.decision;
  return (
    <aside className="right">
      <section className="panel inspector">
        <div className="sectionHead">
          <h3>Agent inspector</h3>
          <span>FRAME DATA</span>
        </div>
        <label>Follow driver</label>
        <select
          value={Math.min(selected, actualDrivers.length - 1)}
          onChange={(e) => setSelected(Number(e.target.value))}
        >
          {actualDrivers.map((d, i) => (
            <option key={i} value={i}>
              {d.name} / {LABELS[d.model]}{d.checkpointLabel ? ` · ${d.checkpointLabel}` : ''}
            </option>
          ))}
        </select>
        <div className="subhead">After action / frame telemetry</div>
        <div className="telemetry">
          <div>
            <small>SPEED</small>
            <strong>
              {car ? Math.round(car.speed) : 0}
              <em> units/s</em>
            </strong>
          </div>
          <div>
            <small>SLIP</small>
            <strong>
              {car ? ((car.slip * 180) / Math.PI).toFixed(1) : '0.0'}
              <em>°</em>
            </strong>
          </div>
          <div>
            <small>RETURN</small>
            <strong>{car ? car.reward.toFixed(1) : '0.0'}</strong>
          </div>
          <div>
            <small>OFFSET</small>
            <strong>
              {car ? car.offset.toFixed(1) : '0.0'}
              <em> u</em>
            </strong>
          </div>
        </div>
        <div className="subhead">Decision leading to this frame</div>
        {decision ? (
          <>
            {decision.before && decision.after && <>
              <div className="subhead">Before → after action</div>
              <table className="stateComparison"><thead><tr><th>Metric</th><th>Before</th><th>After</th></tr></thead><tbody>
                {([[0,'Distance',1],[1,'Offset',1],[2,'Heading (°)',180/Math.PI],[3,'Speed',1],[4,'Slip (°)',180/Math.PI],[5,'Hits',1]] as const).map(([i,label,scale])=><tr key={i}><td>{label}</td><td>{(decision.before[i]*scale).toFixed(i===5?0:2)}</td><td>{(decision.after[i]*scale).toFixed(i===5?0:2)}</td></tr>)}
              </tbody></table>
            </>}
            <div className="action">
              <b>{decision.actionName}</b>
              <span>Δ reward {decision.reward.toFixed(2)}</span>
            </div>
            <p className="muted tiny">{decision.reason}</p>
            <div className="subhead">
              {decision.observation
                ? 'Before action / neural inputs'
                : `Before action / state #${decision.state}`}
            </div>
            {(decision.observation ?? decision.bins).map((input, index) => (
              <div className="spec" key={index}>
                <span>{features?.[index]}</span>
                <b>
                  {decision.observation ? input.toFixed(3) : (BIN_LABELS[index]?.[input] ?? input)}
                </b>
              </div>
            ))}
            <ActionScores decision={decision} actions={actions} />
          </>
        ) : (
          <p className="muted">Start the race or advance a frame to inspect an actual action.</p>
        )}
        <p className="hint">
          Q-values and the critic's state value estimate discounted future reward.
        </p>
      </section>
    </aside>
  );
}
