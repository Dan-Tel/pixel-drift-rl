import { useCallback, useEffect, useRef, useState } from 'react';
import {
  api,
  type Benchmark,
  type History,
  type Job,
  type Model,
  type TrainableModel,
} from './types';

export type TrainingMetric = keyof Omit<History, 'episode'>;
const DEFAULT_EPISODES: Record<TrainableModel, number> = {
  qlearning: 250000,
  sarsa: 250000,
  dqn: 5000,
  ppo: 5000,
};

export function useTraining(setError: (message: string) => void) {
  const [models, setModels] = useState<Model[]>([]);
  const [benchmark, setBenchmark] = useState<Benchmark | null>(null);
  const [job, setJob] = useState<Job>({ status: 'idle' });
  const [trainModel, setTrainModel] = useState<TrainableModel>('qlearning');
  const [episodes, setEpisodes] = useState(DEFAULT_EPISODES.qlearning);
  const [trainSeed, setTrainSeed] = useState(42);
  const [resume, setResume] = useState('');
  const [checkpointEvery, setCheckpointEvery] = useState(10000);
  const resumeVersion = models.find(m => m.id === trainModel)?.checkpoints?.find(c => c.id === resume);
  const [trainingField, setTrainingField] = useState<TrainingMetric>('reward');
  const refreshOnCompletion = useRef(false);

  const refresh = useCallback(
    () =>
      Promise.all([
        api<Model[]>('models').then(setModels),
        api<Benchmark>('benchmark').then(setBenchmark),
      ]).catch((error) => setError(error.message)),
    [setError],
  );

  useEffect(() => {
    refresh();
  }, [refresh]);

  useEffect(() => {
    let active = true;
    let previousStatus = '';
    let previousCheckpoint = '';
    const poll = async () => {
      try {
        const currentJob = await api<Job>('training');
        if (!active) return;
        setJob(currentJob);
        if (
          currentJob.status === 'done' &&
          (previousStatus === 'running' || refreshOnCompletion.current)
        ) {
          refresh();
        }
        if (currentJob.status === 'done' || currentJob.status === 'error') {
          refreshOnCompletion.current = false;
        }
        if (currentJob.savedCheckpoint && currentJob.savedCheckpoint !== previousCheckpoint) {
          previousCheckpoint = currentJob.savedCheckpoint;
          api<Model[]>('models').then(data => { if (active) setModels(data); }).catch(() => {});
        }
        previousStatus = currentJob.status;
      } catch {
        // The next poll retries a failed status request.
      }
    };
    poll();
    const interval = window.setInterval(poll, 1000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, [refresh]);

  async function train() {
    try {
      setError('');
      await api('training', { model: trainModel, episodes, seed: resumeVersion?.seed ?? trainSeed, resume: resume || null, checkpointEvery });
      refreshOnCompletion.current = true;
      setJob({ status: 'running', model: trainModel, episodes: episodes + (resumeVersion?.episodes || 0), startEpisode: resumeVersion?.episodes || 0, history: [] });
    } catch (error) {
      setError((error as Error).message);
    }
  }

  function changeTrainModel(model: TrainableModel) {
    setEpisodes((current) =>
      current === DEFAULT_EPISODES[trainModel] ? DEFAULT_EPISODES[model] : current,
    );
    setTrainModel(model);
    setResume('');
  }

  const modelHistory =
    (job.status === 'running' || job.status === 'done') && job.model === trainModel
      ? job.history || []
      : models.find((model) => model.id === trainModel)?.history || [];

  return {
    models,
    benchmark,
    job,
    trainModel,
    episodes,
    trainSeed,
    resume, setResume, resumeVersion, checkpointEvery, setCheckpointEvery,
    trainingField,
    modelHistory,
    refresh,
    train,
    changeTrainModel,
    setEpisodes,
    setTrainSeed,
    setTrainingField,
  };
}

export type TrainingSession = ReturnType<typeof useTraining>;
