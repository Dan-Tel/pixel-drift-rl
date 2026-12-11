import { useEffect, useRef, useState } from 'react';
import { api, type Prediction, type Race } from './types';

type Predictions = (Prediction | null)[];
type Result = { race: Race; key: string; data?: Predictions; error?: string };

// The replay is already computed. Cache forecasts by race, driver and horizon,
// never by animation frame, so playback and seeking do not trigger network I/O.
export function useReplayPredictions(race: Race | null, selected: number, steps: number, enabled: boolean) {
  const cache = useRef(new WeakMap<Race, Map<string, Predictions>>());
  const [result, setResult] = useState<Result | null>(null);
  const key = `${selected}:${steps}`;
  useEffect(() => {
    if (!enabled || !race) return;
    let entries = cache.current.get(race);
    if (!entries) {
      entries = new Map();
      cache.current.set(race, entries);
    }
    const cached = entries.get(key);
    if (cached) {
      entries.delete(key);
      entries.set(key, cached);
      setResult({ race, key, data: cached });
      return;
    }
    const controller = new AbortController();
    let active = true;
    setResult(null);
    api<{ predictions: Predictions }>('predict-batch', {
      seed: race.track.seed,
      surface: race.track.surface,
      cars: race.frames.map(frame => frame[selected]?.decision?.before ?? null),
      steps,
    }, controller.signal).then(({ predictions }) => {
      if (!active) return;
      entries!.set(key, predictions);
      // Bound memory use when experimenting with multiple drivers/horizons.
      while (entries!.size > 4) entries!.delete(entries!.keys().next().value!);
      setResult({ race, key, data: predictions });
    }).catch(error => {
      if (active) setResult({ race, key, error: error.message });
    });
    return () => { active = false; controller.abort(); };
  }, [race, selected, steps, enabled, key]);
  const current = enabled && result?.race === race && result.key === key ? result : null;
  return { predictions: current?.data, error: current?.error, loading: enabled && !!race && !current?.data && !current?.error };
}
