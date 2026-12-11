import { useState } from 'react';
import { RaceDashboard } from './RaceDashboard';
import { TrainingLab } from './TrainingLab';
import { useRace } from './useRace';
import { useTraining } from './useTraining';

export function App() {
  const [tab, setTab] = useState<'race' | 'lab'>('race');
  const [error, setError] = useState('');
  const race = useRace(setError);
  const training = useTraining(setError);

  return (
    <div className="app">
      <header>
        <div className="brand">
          <div className="logo">▦</div>
          <div>
            <h1>
              PIXEL<span>DRIFT</span>
              <sup>RL</sup>
            </h1>
            <p>AUTONOMOUS RACING LAB / 01</p>
          </div>
        </div>
        <nav>
          <button className={tab === 'race' ? 'active' : ''} onClick={() => setTab('race')}>
            Race control
          </button>
          <button
            className={tab === 'lab' ? 'active' : ''}
            onClick={() => {
              setTab('lab');
              race.pause();
            }}
          >
            Training lab
          </button>
        </nav>
        <div className="status">
          <i /> {training.models.length ? 'ENGINE ONLINE' : 'CONNECTING'}
        </div>
      </header>
      {error && (
        <div className="error">
          {error}
          <button onClick={() => setError('')}>×</button>
        </div>
      )}
      {tab === 'race' ? (
        <RaceDashboard session={race} models={training.models} />
      ) : (
        <TrainingLab session={training} />
      )}
      <footer>
        <span>PIXEL DRIFT RL / RESEARCH BUILD</span>
        <span>Python physics · SARSA · Q-learning · DQN · PPO</span>
      </footer>
    </div>
  );
}
