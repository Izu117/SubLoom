class Pcm16kWorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.chunkSamples = 1600; // 100 ms at 16 kHz
    this.srcFracPos = 0.0;
    this.lastSample = 0.0;
    this.outBuffer = new Int16Array(this.chunkSamples);
    this.outOffset = 0;
    this.monoBuf = null;
    this.paused = false;
    this.stopped = false;

    this.port.onmessage = (event) => {
      const cmd = event.data && event.data.type;
      if (cmd === "stop") {
        this.stopped = true;
      } else if (cmd === "pause") {
        this.paused = true;
        this.outOffset = 0;
      } else if (cmd === "resume") {
        this.paused = false;
        this.srcFracPos = 0.0;
        this.lastSample = 0.0;
        this.outOffset = 0;
      } else if (cmd === "reset") {
        this.srcFracPos = 0.0;
        this.lastSample = 0.0;
        this.outOffset = 0;
      } else if (cmd === "flush") {
        const stopped = event.data.stop === true;
        if (stopped) {
          this.stopped = true;
        }
        if (this.outOffset > 0) {
          const tail = new Int16Array(this.outBuffer.subarray(0, this.outOffset));
          this.port.postMessage(tail.buffer, [tail.buffer]);
          this.outOffset = 0;
        }
        this.port.postMessage({ type: "flushed", stopped });
      }
    };
  }

  process(inputs) {
    if (this.stopped) {
      return false;
    }
    if (this.paused) {
      return true;
    }
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) {
      return true;
    }

    const numChannels = input.length;
    const frameLen = input[0].length;
    const ratio = sampleRate / this.targetRate;

    if (!this.monoBuf || this.monoBuf.length !== frameLen) {
      this.monoBuf = new Float32Array(frameLen);
    }
    const mono = this.monoBuf;
    mono.fill(0);
    for (let ch = 0; ch < numChannels; ch += 1) {
      const chData = input[ch];
      for (let i = 0; i < frameLen; i += 1) {
        mono[i] += chData[i];
      }
    }
    if (numChannels > 1) {
      const inv = 1.0 / numChannels;
      for (let i = 0; i < frameLen; i += 1) {
        mono[i] *= inv;
      }
    }

    if (sampleRate === this.targetRate) {
      for (let i = 0; i < frameLen; i += 1) {
        this._pushSample(mono[i]);
      }
      return true;
    }

    // Zero-allocation boundary-safe linear interpolation from sampleRate to 16 kHz.
    let pos = this.srcFracPos;
    while (pos < frameLen - 1) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = idx < 0 ? this.lastSample : mono[idx];
      const s1 = mono[idx + 1];
      this._pushSample(s0 + (s1 - s0) * frac);
      pos += ratio;
    }
    this.srcFracPos = pos - frameLen;
    this.lastSample = mono[frameLen - 1];
    return true;
  }

  _pushSample(sample) {
    const clamped = sample < -1 ? -1 : sample > 1 ? 1 : sample;
    this.outBuffer[this.outOffset] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    this.outOffset += 1;
    if (this.outOffset >= this.chunkSamples) {
      const copy = new Int16Array(this.outBuffer);
      this.port.postMessage(copy.buffer, [copy.buffer]);
      this.outOffset = 0;
    }
  }
}

registerProcessor("pcm-16k-worklet", Pcm16kWorkletProcessor);
