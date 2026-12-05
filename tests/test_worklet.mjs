import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const workletPath = path.resolve("Extension/pcm-worklet.js");
const code = fs.readFileSync(workletPath, "utf8");

function makeWorklet(rate) {
  let cls = null;
  const ctx = vm.createContext({
    sampleRate: rate,
    Float32Array,
    Int16Array,
    Math,
    AudioWorkletProcessor: class {
      constructor() {
        this.port = { onmessage: null, postMessage: () => {} };
      }
    },
    registerProcessor: (_name, c) => {
      cls = c;
    }
  });
  vm.runInContext(code, ctx);
  assert.ok(cls, "registerProcessor must register Pcm16kWorkletProcessor");
  const instance = new cls();
  const samples = [];
  instance.port.postMessage = (buf) => {
    const arr = new Int16Array(buf);
    for (let i = 0; i < arr.length; i += 1) {
      samples.push(arr[i]);
    }
  };
  return { proc: instance, samples };
}

// 1) 44.1 kHz -> 16 kHz ramp boundary smoothness
let maxErr = 0;
let samples44 = 0;
{
  const { proc, samples } = makeWorklet(44100);
  const totalQuanta = 35;
  const totalInputSamples = totalQuanta * 128;
  const slope = 0.8 / totalInputSamples;
  for (let q = 0; q < totalQuanta; q += 1) {
    const block = new Float32Array(128);
    for (let i = 0; i < 128; i += 1) {
      block[i] = (q * 128 + i) * slope;
    }
    assert.equal(proc.process([[block]]), true);
  }
  proc.port.onmessage({ data: { type: "flush" } });
  samples44 = samples.length;
  assert.ok(samples44 >= 1600, `Expected >=1600 samples, got ${samples44}`);
  const ratio = 44100 / 16000;
  for (let k = 0; k < samples.length; k += 1) {
    const expected = Math.min(totalInputSamples - 1, k * ratio) * slope;
    maxErr = Math.max(maxErr, Math.abs(samples[k] / 32767.0 - expected));
  }
  assert.ok(maxErr < 0.001, `44.1kHz resampling error too high: ${maxErr}`);
}

// 2) 48 kHz (3:1 Windows default) continuity check
{
  const { proc, samples } = makeWorklet(48000);
  const quanta = 40;
  const slope48 = 0.9 / (quanta * 128);
  for (let q = 0; q < quanta; q += 1) {
    const block = new Float32Array(128);
    for (let i = 0; i < 128; i += 1) {
      block[i] = (q * 128 + i) * slope48;
    }
    assert.equal(proc.process([[block]]), true);
  }
  proc.port.onmessage({ data: { type: "flush" } });
  assert.ok(samples.length >= 1700, `Expected >=1700 samples at 48kHz, got ${samples.length}`);
  let err48 = 0;
  for (let k = 0; k < samples.length; k += 1) {
    const expected = k * 3 * slope48;
    err48 = Math.max(err48, Math.abs(samples[k] / 32767.0 - expected));
  }
  assert.ok(err48 < 0.0005, `48 kHz resampling error too high: ${err48}`);
}

// 3) 16 kHz passthrough + stereo mixdown + clamping [-1, 1]
{
  const { proc, samples } = makeWorklet(16000);
  const left = new Float32Array(128);
  const right = new Float32Array(128);
  left[0] = 0.2;
  right[0] = 0.6;
  left[1] = 2.5;
  right[1] = 2.5;
  left[2] = -2.5;
  right[2] = -2.5;
  for (let q = 0; q < 13; q += 1) {
    assert.equal(proc.process([[left, right]]), true);
  }
  proc.port.onmessage({ data: { type: "flush" } });
  assert.equal(samples.length, 13 * 128);
  assert.ok(Math.abs(samples[0] / 32767.0 - 0.4) < 0.001, "Stereo mixdown failed");
  assert.equal(samples[1], 32767, "Positive clamp failed");
  assert.equal(samples[2], -32768, "Negative clamp failed");
}

// 4) Pause/Resume & Reset/Stop
{
  const { proc, samples } = makeWorklet(16000);
  const half = new Float32Array(128).fill(0.5);
  proc.port.onmessage({ data: { type: "pause" } });
  for (let q = 0; q < 15; q += 1) {
    assert.equal(proc.process([[half]]), true);
  }
  proc.port.onmessage({ data: { type: "flush" } });
  assert.equal(samples.length, 0, "Paused worklet must emit 0 samples");

  proc.port.onmessage({ data: { type: "resume" } });
  assert.equal(proc.process([[half]]), true);
  proc.port.onmessage({ data: { type: "reset" } });
  proc.port.onmessage({ data: { type: "flush" } });
  assert.equal(samples.length, 0, "Reset must clear buffered samples");

  proc.port.onmessage({ data: { type: "stop" } });
  assert.equal(proc.process([[half]]), false, "Stopped worklet must return false");
}

console.log(`test_worklet.mjs PASSED (samples=${samples44}, maxErr=${maxErr.toFixed(6)})`);
