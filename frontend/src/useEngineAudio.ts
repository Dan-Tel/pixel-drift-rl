import { useEffect, useRef, useState } from 'react';
import type { Car } from './types';

export function useEngineAudio(playing: boolean, car: Car | undefined, speed: number) {
  const [enabled, setEnabled] = useState(false);
  const [error, setError] = useState('');
  const engine = useRef<{ctx: AudioContext; oscillator: OscillatorNode; gain: GainNode; filter: BiquadFilterNode} | null>(null);
  async function toggle() {
    if(enabled) {setEnabled(false);return;}
    try {
      if (!engine.current) {
        const ctx=new AudioContext();
        const oscillator=ctx.createOscillator(),gain=ctx.createGain(),filter=ctx.createBiquadFilter();
        oscillator.type='sawtooth'; filter.type='lowpass';filter.frequency.value=300;gain.gain.value=0;
        oscillator.connect(filter);filter.connect(gain);gain.connect(ctx.destination);oscillator.start();
        engine.current={ctx,oscillator,gain,filter};
      }
      await engine.current.ctx.resume();setError('');setEnabled(true);
    } catch {setError('Audio unavailable in this browser');setEnabled(false);}
  }
  useEffect(()=>{
    const e=engine.current;if(!e)return;
    const t=e.ctx.currentTime, v=car?.speed??0;
    e.oscillator.frequency.setTargetAtTime(35+v*.9,t,.08);
    e.filter.frequency.setTargetAtTime(130+v*5,t,.08);
    e.gain.gain.setTargetAtTime(enabled&&playing&&!!car&&car.finished===null&&speed<=2?.035:0,t,.06);
  },[enabled,playing,car,speed]);
  useEffect(()=>()=>{const e=engine.current;engine.current=null;if(e)void e.ctx.close().catch(()=>{});},[]);
  return {enabled,toggle,error};
}
