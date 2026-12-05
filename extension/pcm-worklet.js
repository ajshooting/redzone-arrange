/**
 * AudioWorkletProcessor that captures mono Float32 PCM chunks off the main thread.
 * Emits 4096-sample chunks (~85 ms at 48 kHz) together with RMS loudness for the level meter.
 */

class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunkSize = 4096;
    this.buffer = new Float32Array(this.chunkSize);
    this.offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;

    const numChannels = input.length;
    const frameCount = input[0].length;
    const invCh = 1.0 / numChannels;

    for (let i = 0; i < frameCount; i++) {
      let sum = 0.0;
      for (let ch = 0; ch < numChannels; ch++) {
        sum += input[ch][i];
      }
      this.buffer[this.offset++] = sum * invCh;

      if (this.offset >= this.chunkSize) {
        let sq = 0.0;
        for (let k = 0; k < this.chunkSize; k++) {
          const v = this.buffer[k];
          sq += v * v;
        }
        const rms = Math.sqrt(sq / this.chunkSize);
        const out = this.buffer;
        this.port.postMessage({ pcm: out, rms }, [out.buffer]);
        this.buffer = new Float32Array(this.chunkSize);
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture-processor", PcmCaptureProcessor);
