import { useEffect, useRef, useState } from 'react';
import { api, PALETTE, type Driver, type Race, type Surface, type Track } from './types';

export const MAX_SEED = 2147483647;
export const MAX_DRIVERS = 8;

const DEFAULT_DRIVERS: Driver[] = [
  { name: 'Apex', model: 'qlearning', color: 'cyan' },
  { name: 'Ghost', model: 'sarsa', color: 'lime' },
  { name: 'Vector', model: 'greedy', color: 'gold' },
  { name: 'Chaos', model: 'random', color: 'red' },
];

export function useRace(setError: (message: string) => void) {
  const [seed, setSeed] = useState(100);
  const [surface, setSurface] = useState<Surface>('ice');
  const [drivers, setDrivers] = useState(DEFAULT_DRIVERS);
  const [track, setTrack] = useState<Track | null>(null);
  const [race, setRace] = useState<Race | null>(null);
  // The fractional part is used to interpolate the cars between server frames.
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [countdown, setCountdown] = useState<number | null>(null);
  const [speed, setSpeed] = useState(1);
  const [selected, setSelected] = useState(0);
  const [trails, setTrails] = useState(true);
  const [labels, setLabels] = useState(true);
  const [equalStart, setEqualStart] = useState(false);
  const [busy, setBusy] = useState(false);
  const inFlight = useRef(false);

  useEffect(() => {
    let active = true;
    api<Track>(`track?seed=${seed}&surface=${surface}`)
      .then((circuit) => {
        if (active) setTrack(circuit);
      })
      .catch((error) => {
        if (active) setError(error.message);
      });
    return () => {
      active = false;
    };
  }, [seed, surface, setError]);

  const lastFrame = (race?.frames.length || 1) - 1;
  const ended = !!race && index >= lastFrame;
  const elapsed = race ? index * race.dt : 0;
  const actualDrivers = race?.drivers || drivers;
  const frame = race?.frames[Math.floor(index)];

  useEffect(() => {
    if (!playing || !race) return;
    const { dt } = race;
    let request = 0;
    let lastTimestamp = 0;
    const tick = (timestamp: number) => {
      const elapsedMs = lastTimestamp ? Math.min(100, timestamp - lastTimestamp) : 0;
      lastTimestamp = timestamp;
      setIndex((current) => Math.min(lastFrame, current + (elapsedMs / 1000 / dt) * speed));
      request = requestAnimationFrame(tick);
    };
    request = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(request);
  }, [playing, race, speed, lastFrame]);

  useEffect(() => {
    if (race && index >= race.frames.length - 1) setPlaying(false);
  }, [index, race]);

  useEffect(() => {
    if (countdown === null) return;
    const timer = window.setTimeout(() => {
      if (countdown > 1) setCountdown(countdown - 1);
      else { setCountdown(null); setPlaying(true); }
    }, 1000);
    return () => window.clearTimeout(timer);
  }, [countdown]);

  function reset() {
    setCountdown(null);
    setPlaying(false);
    setRace(null);
    setIndex(0);
    setError('');
  }

  function changeSeed(nextSeed: number) {
    reset();
    setSeed(Math.max(0, Math.min(MAX_SEED, Math.floor(nextSeed || 0))));
  }

  function changeSurface(nextSurface: Surface) {
    reset();
    setSurface(nextSurface);
  }

  function changeDriver(index: number, patch: Partial<Driver>) {
    reset();
    setDrivers((current) =>
      current.map((driver, position) => (position === index ? { ...driver, ...patch } : driver)),
    );
  }

  function removeDriver(index: number) {
    reset();
    setDrivers((current) => current.filter((_, position) => position !== index));
    setSelected(0);
  }

  function addDriver() {
    reset();
    setDrivers((current) => {
      const color = Object.keys(PALETTE).find(
        (color) => !current.some((driver) => driver.color === color),
      );
      return [
        ...current,
        { name: `Driver ${current.length + 1}`, model: 'predictive', color: color || 'white' },
      ];
    });
  }

  async function start() {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setCountdown(null);
    setError('');
    setPlaying(false);
    try {
      const replay = await api<Race>('race', { seed, surface, drivers, equalStart });
      setRace(replay);
      setTrack(replay.track);
      setIndex(0);
      setSelected(0);
      setCountdown(3);
    } catch (error) {
      setError((error as Error).message);
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  }

  function pause() {
    setCountdown(null);
    setPlaying(false);
  }

  function togglePlayback() {
    setCountdown(null);
    if (ended) setIndex(0);
    setPlaying((current) => !current);
  }

  function seek(frameIndex: number) {
    pause();
    setIndex(frameIndex);
  }

  function stepForward() {
    pause();
    setIndex((current) => Math.min(lastFrame, Math.floor(current) + 1));
  }

  function downloadRace() {
    if (!race) return;
    const payload = new Blob([JSON.stringify(race)], { type: 'application/json' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(payload);
    link.download = `pixel-drift-${race.track.seed}.json`;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  return {
    seed,
    surface,
    drivers,
    track,
    race,
    index,
    playing,
    countdown,
    speed,
    selected,
    trails,
    labels,
    busy,
    equalStart,
    changeEqualStart: (value: boolean) => { reset(); setEqualStart(value); },
    lastFrame,
    ended,
    elapsed,
    actualDrivers,
    frame,
    changeSeed,
    changeSurface,
    changeDriver,
    removeDriver,
    addDriver,
    start,
    pause,
    togglePlayback,
    seek,
    stepForward,
    downloadRace,
    setSpeed,
    setSelected,
    setTrails,
    setLabels,
  };
}

export type RaceSession = ReturnType<typeof useRace>;
