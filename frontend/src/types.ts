export const TRAINABLE_MODELS = ['qlearning', 'sarsa', 'dqn', 'ppo'] as const;
export type TrainableModel = (typeof TRAINABLE_MODELS)[number];
export type ModelId = 'random' | 'greedy' | 'heuristic' | 'predictive' | TrainableModel;
export type Surface = 'dry' | 'wet' | 'ice';
export interface Driver {
  name: string;
  model: ModelId;
  color: string;
  checkpoint?: string | null;
  checkpointLabel?: string | null;
}
export interface Track {
  seed: number;
  surface: Surface;
  grip: number;
  length: number;
  halfWidth: number;
  points: number[][];
  ds: number;
  headings: number[];
}
export type PhysicsState = [number, number, number, number, number, number, number];
export type AnalysisMode = 'none' | 'prediction' | 'collisions' | 'lines' | 'speed';
export interface PredictionPath {
  action: number; points: number[][]; reward: number; collisions: number;
  offroadSteps: number; progress: number; finished: boolean;
}
export interface Prediction {
  dt: number; steps: number; paths: PredictionPath[];
}
export interface Decision {
  before: PhysicsState;
  after: PhysicsState;
  action: number;
  actionName: string;
  reason: string;
  state: number;
  bins: number[];
  q: number[] | null;
  visits: number[] | null;
  reward: number;
  curvature: number;
  ahead: number;
  observation?: number[];
  probabilities?: number[];
  value?: number;
}
export interface Car {
  id: number;
  x: number;
  y: number;
  angle: number;
  speed: number;
  slip: number;
  offset: number;
  progress: number;
  collisions: number;
  offroad: boolean;
  reward: number;
  finished: number | null;
  decision: Decision | null;
}
export interface Race {
  track: Track;
  drivers: Driver[];
  dt: number;
  frames: Car[][];
  features: string[];
  actions: string[];
}
export interface History {
  episode: number;
  reward: number;
  completion: number;
  collisions: number;
}
export interface Checkpoint {
  id: string; episodes: number; seed: number; label: string; runId: string;
  parent?: string | null; createdAt: number; resumable: boolean;
}
export interface Model {
  id: ModelId;
  label: string;
  available: boolean;
  episodes?: number;
  seconds?: number;
  history?: History[];
  checkpoints?: Checkpoint[];
  latestCheckpoint?: string;
}
export interface Result {
  model: ModelId;
  checkpoint?: string | null;
  completion: number;
  meanTime: number;
  adjustedTime: number;
  finishedMeanTime: number | null;
  collisions: number;
  offroadSeconds: number;
  reward: number;
  progress: number;
}
export interface Benchmark {
  scenarios: number;
  seedStart: number;
  maxSeconds: number;
  collisionPenaltySeconds: number;
  results: Result[];
}
export interface Job {
  status: string;
  model?: ModelId;
  episodes?: number;
  history?: History[];
  error?: string;
  startEpisode?: number;
  savedCheckpoint?: string;
  savedEpisode?: number;
}
export const PALETTE: Record<string, string> = {
  cyan: '#39c7e3',
  red: '#f46b62',
  lime: '#9cdd64',
  gold: '#ffcf63',
  purple: '#ba96fb',
  pink: '#f58cbe',
  white: '#e5e9ee',
  orange: '#ff9e59',
};
export const LABELS: Record<ModelId, string> = {
  random: 'Random',
  greedy: 'Greedy full throttle',
  heuristic: 'Reactive baseline',
  predictive: 'Predictive baseline',
  sarsa: 'SARSA',
  qlearning: 'Q-Learning',
  dqn: 'DQN',
  ppo: 'PPO',
};
export async function api<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const r = await fetch(
    '/api/' + path,
    body === undefined
      ? { signal }
      : {
          signal,
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
        },
  );
  if (!r.ok) {
    const e = await r.json().catch(() => ({ detail: r.statusText }));
    throw Error(typeof e.detail === 'string' ? e.detail : JSON.stringify(e.detail));
  }
  return r.json();
}
