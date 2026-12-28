# whisper.node

[![CI](https://github.com/mybigday/whisper.node/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mybigday/whisper.node/actions/workflows/ci.yml)
[![NPM Version](https://img.shields.io/npm/v/%40fugood%2Fwhisper.node)](https://www.npmjs.com/package/@fugood/whisper.node)
![NPM Downloads](https://img.shields.io/npm/dw/%40fugood%2Fwhisper.node)

An another Node binding of [whisper.cpp](https://github.com/ggml-org/whisper.cpp) to make same API with [whisper.rn](https://github.com/mybigday/whisper.rn) as much as possible.

- [whisper.cpp](https://github.com/ggerganov/whisper.cpp): Automatic speech recognition with multi-platform support
- [whisper.rn](https://github.com/mybigday/whisper.rn): React Native binding of whisper.cpp

## Platform Support

- macOS
  - arm64: CPU and Metal GPU acceleration
  - x86_64: CPU only
- Windows (x86_64 and arm64)
  - CPU
  - GPU acceleration via Vulkan
  - GPU acceleration via CUDA (x86_64)
- Linux (x86_64 and arm64)
  - CPU
  - GPU acceleration via Vulkan
  - GPU acceleration via CUDA
  - NPU acceleration via Qualcomm Hexagon (arm64 Snapdragon, experimental)
  - The x86_64 packages need a CPU with AVX2, FMA, F16C and BMI2 (Intel Haswell, AMD Zen or newer). Some Celeron, Pentium and Atom CPUs do not have them
- Web
  - WASM
  - Optional WebGPU through `ggml-webgpu` when the WASM package is built with `GGML_WEBGPU=ON`

## Installation

```sh
npm install @fugood/whisper.node
```

## Usage

### Basic Transcription

```js
import { initWhisper } from '@fugood/whisper.node'

const context = await initWhisper({
  filePath: 'path/to/ggml-base.en.bin',
  useGpu: true,
}, libVariant)

// transcribeFile returns { stop, promise }
const { stop: stop1, promise: promise1 } = context.transcribeFile('audio1.wav', {
  language: 'en',
  temperature: 0.0,
  // ...
})

const result1 = await promise1

// transcribeData also returns { stop, promise }
let audioBuffer // PCM 16-bit, mono, 16kHz (see "Raw PCM input" below)
const { stop: stop2, promise: promise2 } = context.transcribeData(audioBuffer, {
  language: 'en',
  temperature: 0.0,
  // ...
})

const result2 = await promise2

// You can also cancel transcription if needed
// await stop1() // Cancels the first transcription
// await stop2() // Cancels the second transcription
//
// stop() interrupts the decode; the job's promise then resolves with
// `isAborted: true` and the segments decoded so far (it does not reject).
// Native failures reject the promise. The context stays usable afterwards.

// Always release the context when done
await context.release()
```

`language` defaults to `'en'`; pass `'auto'` to detect it.

#### Raw PCM input

`transcribeData()` takes mono 16 kHz audio as signed 16-bit little-endian PCM (an `ArrayBuffer` or `Uint8Array` of the bytes, so a Node.js `Buffer` works, or an `Int16Array` of samples) or as a `Float32Array` of samples in -1..1. `ParakeetContext.transcribeData()`, `WhisperVadContext.detectSpeechData()` and VAD streams take the same inputs.

```js
const { promise } = context.transcribeData(float32Samples, options)
const { result } = await promise
```

#### Short audio: `audioCtx`

Whisper always encodes a 30 s window. For short clips, `audioCtx` shrinks the encoder context to speed things up, at some cost in accuracy: pass a fixed size (0 = model default, up to 1500 for stock models), or `'auto'` to fit it to the input length (~2 s of headroom, aligned to 64, at least 256, capped at the model's context). Any other value rejects the call.

```js
const { promise } = context.transcribeData(pcmBuffer, { audioCtx: 'auto' })
```

#### Decode quality signals and tokens

Each segment carries `t0` / `t1` in ms, plus `noSpeechProb` and `avgLogprob` (the mean log probability of its tokens), signals to drop hallucinated text on silence or noise; pick thresholds for your model and audio. With `language: 'auto'`, `languageProb` is the probability of the detected language.

`includeTokens: true` adds the segment's text tokens (a character split across tokens, common in CJK, comes with the token that completes it; the others get empty text). Their times, in ms like the segment's, need either `tokenTimestamps: true` (`t0` / `t1`) or a context created with `dtwAheadsPreset` (`tDtw`, aligned from the attention weights and more accurate; not available with flash attention, see `context.dtw`). Times that were not computed are -1.

```js
const context = await initWhisper({ filePath, dtwAheadsPreset: 'base.en' })
const { promise } = context.transcribeFile('audio.wav', { includeTokens: true })
const { segments } = await promise
segments[0].tokens.forEach(({ text, p, tDtw }) => console.log(text, p, tDtw / 1000))
```

`dtwAheadsPreset` names the model the context loads (`tiny.en` ... `large-v3-turbo`), or `n-top-most` for other models, which uses all heads of the top `dtwNTop` text layers.

The decoding can be tuned with `maxTokens` (a cap on the text tokens of a segment, which stops repetition loops on short clips), `singleSegment`, `noSpeechThold`, `logprobThold`, `entropyThold`, `suppressBlank` and `suppressNst`; see `TranscribeOptions` for what each one does.

#### Pin the compute threads to CPU cores

`cpu_mask` and `cpu_strict` place the `maxThreads` compute threads of a transcription on chosen cores. The names and the mask format are the same as in llama.node: hex with an optional `0x` prefix, bit N selects CPU N (`'0xfc'` is CPUs 2-7, `'0xC0'` is CPUs 6 and 7). An invalid mask rejects the call. With `cpu_strict: true`, each thread gets one CPU of the mask in order; otherwise the threads may run on any CPU in the mask.

```js
context.transcribeFile('audio.wav', { maxThreads: 2, cpu_mask: '0xC0', cpu_strict: true })
```

Give the mask at least `maxThreads` CPUs (and set `maxThreads`: its default is the number of CPUs, up to 8). ggml's compute threads busy-wait for each other, so more threads than CPUs to run them on make a job take many times longer.

The options take effect on Linux and Windows. They are ignored on macOS, which has no thread affinity, and in the browser. They cannot be combined with `nProcessors > 1`. Without `cpu_mask`, transcription threads behave as before.

With a context created with `dtwAheadsPreset`, the small alignment graph of the DTW token timestamps does not use that threadpool: for each decoding window it runs on ggml's default 4 threads, whatever `maxThreads` is. They inherit the mask, so they stay on the chosen cores, but `cpu_strict` does not place them one per core.

### NVIDIA Parakeet TDT

`ParakeetContext` runs NVIDIA's Parakeet TDT 0.6B v3 model through the Parakeet API included in whisper.cpp. The v3 model supports English plus 24 other European languages.

Download a GGUF model from [ggml-org/parakeet-GGUF](https://huggingface.co/ggml-org/parakeet-GGUF) before initializing the context:

| Model | Approximate size |
| --- | ---: |
| `ggml-parakeet-tdt-0.6b-v3-q4_0.bin` | 356 MB |
| `ggml-parakeet-tdt-0.6b-v3-q4_k.bin` | 416 MB |
| `ggml-parakeet-tdt-0.6b-v3-q8_0.bin` | 669 MB |
| `ggml-parakeet-tdt-0.6b-v3-f16.bin` | 1.26 GB |

```js
import { initParakeet } from '@fugood/whisper.node'

const parakeetContext = await initParakeet({
  filePath: 'path/to/ggml-parakeet-tdt-0.6b-v3-q4_0.bin',
  useGpu: true,
}, libVariant)

// transcribeFile / transcribeData return { stop, promise } like WhisperContext
const { stop, promise } = parakeetContext.transcribeFile('audio.wav', {
  maxThreads: 4,
})
const { result, segments, isAborted } = await promise

// Cancel an in-flight transcription when needed:
// await stop()

await parakeetContext.release()
```

`transcribeData()` accepts the same raw audio as `WhisperContext.transcribeData()` (PCM16 bytes or samples, or `Float32Array` samples); it must be mono at 16 kHz. Whisper-specific options (language, prompt, callbacks, tokens) are not supported, use `maxThreads` and a numeric `audioCtx` instead.

### Voice Activity Detection (VAD)

```js
import { initWhisperVad } from '@fugood/whisper.node'

// Speech model: whisper.cpp's ggml-silero-*.bin or a vad.cpp GGUF (Silero, FireRedVAD)
const vadContext = await initWhisperVad({
  filePath: 'path/to/ggml-silero-v6.2.0.bin',
  nThreads: 1, // Default: 1, best for the small per-hop graphs
}, libVariant)

// Offline detection: speech segments, t0/t1 in 10 ms units
const segments = await vadContext.detectSpeechFile('audio.wav')
const segments2 = await vadContext.detectSpeechData(audioBuffer, {
  threshold: 0.5,
  minSpeechDurationMs: 250,
  minSilenceDurationMs: 100,
  speechPadMs: 30,
})

// Stateful detection over live audio: the model state carries over between
// pushes, one speech probability per `hopSamples` (512 samples = 32 ms for Silero)
const stream = await vadContext.createStream()
const probs = await stream.push(pcmChunk) // any length
const lastProbs = await stream.flush() // end of audio
await stream.reset() // start a new audio stream
await stream.release()

await vadContext.release() // also frees its streams
```

**Note**: Audio data should be mono, 16 kHz: 16-bit PCM (`ArrayBuffer`, `Uint8Array` / `Buffer`, `Int16Array`) or float samples (`Float32Array`).

VAD runs on [vad.cpp](https://github.com/mybigday/vad.cpp), always on the CPU (`useGpu` is ignored). Probabilities follow official Silero exactly; `samplesOverlap` is ignored and `negThreshold` is available.

### Native Logs

```js
import {
  addNativeLogListener,
  isNativeLogEnabled,
  toggleNativeLog,
} from '@fugood/whisper.node'

const logs = addNativeLogListener((level, text) => {
  console.log(`[whisper ${level}] ${text}`)
})

await toggleNativeLog(true)
console.log(isNativeLogEnabled())

// ...

await toggleNativeLog(false)
logs.remove()
```

Log levels are emitted as lowercase `error`, `warn`, `info`, or `debug`
strings. The same helpers are available in Node.js and browser WASM builds.

### Browser WASM

The browser package keeps the same promise-based `initWhisper`,
`initWhisperVad`, and `initParakeet` entry points. In browsers, `filePath` is
treated as a URL and the model is fetched into the WASM filesystem.

```js
import { initWhisper, initWhisperVad } from '@fugood/whisper.node'

const whisper = await initWhisper({
  filePath: 'https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin',
  maxModelBytes: 1536 * 1024 * 1024,
  useGpu: false,
})

const { promise } = whisper.transcribeFile('https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav', {
  language: 'en',
  temperature: 0,
})

console.log(await promise)
await whisper.release()

const vad = await initWhisperVad({
  filePath: 'https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin',
  useGpu: false,
})
console.log(await vad.detectSpeechFile('https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav'))
await vad.release()
```

The browser package ships both single-thread and pthread WASM artifacts. On
cross-origin isolated pages (`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`), the loader uses the pthread
artifact with `SharedArrayBuffer`; otherwise it falls back to the single-thread
artifact automatically. Oversized model downloads fail before loading into
MEMFS. Firefox is capped at 256 MiB by default; other browsers default to 75% of
the configured WASM maximum memory. Pass `maxModelBytes` only when you know the
target browser can allocate the model. Whisper transcription defaults to up to 8
threads based on browser hardware concurrency when pthreads are available; pass
`maxThreads` to override it. Browser WASM clamps `maxThreads` to the compiled
pool limit of 8, or 1 in the single-thread fallback. Browser pages run model
loading, transcription, benchmarks, and VAD in a dedicated module worker by
default so the UI thread can keep rendering. Use the main `whisper.node` package
entrypoint in browser code too:

```js
import { configureWasm, initWhisper } from '@fugood/whisper.node'
```

Use `configureWasm({ worker: false })` only when you explicitly need the
in-thread runtime, `configureWasm({ threads: false })` to force the
single-thread artifact, or pass `workerPath`, `jsPath`, and `wasmPath` when
serving the package files from custom URLs. The older `workerUrl` and
`runtimeScriptUrl` option names still work. Model
downloads are cached in browser Cache Storage by default. Pass
`cacheModel: false` to disable persistent caching, `modelCacheName` to isolate
the cache namespace, or `modelCacheKey` when the fetch URL is a proxy or signed
URL but should reuse the same cached model.

Build the browser package with:

```sh
npm run build-wasm
```

Or build with the Emscripten Docker image:

```sh
npm run build-wasm-docker
```

`npm run build-wasm` enables `GGML_WEBGPU=ON` by default and emits
`wasm/whisper-node.js`, `wasm/whisper-node.wasm`,
`wasm/whisper-node.threads.js`, and `wasm/whisper-node.threads.wasm`. Use
`bash scripts/build-wasm.sh --no-webgpu` for a CPU-only WASM build, or
`--no-threads` / `--threads` to build only one CPU threading variant. Pass
`--single-file` only when you want the WASM binary embedded into each generated
JS file. Modern Emscripten embeds the pthread worker bootstrap in the main JS
file, so a separate `whisper-node.worker.js` is not expected. The browser
package also ships its own module `worker.js` wrapper for non-blocking model load
and inference. `npm run build-wasm-docker` uses `emscripten/emsdk:4.0.14-arm64`
on arm64 hosts such as Apple Silicon Macs, and `emscripten/emsdk:4.0.13` on
amd64 hosts. Override with `EMSCRIPTEN_IMAGE` or `EMSCRIPTEN_PLATFORM` when
needed. A local smoke page is available after building:

```sh
node examples/wasm/server.mjs
```

In the WASM package, `useGpu: true` enables WebGPU for whisper transcription
when the browser supports `navigator.gpu`. VAD always runs on the CPU
(vad.cpp's own kernels, with WASM SIMD).

## Lib Variants

- [x] `default`: General usage, not support GPU except macOS (Metal)
- [x] `vulkan`: Support GPU Vulkan (Windows/Linux), but some scenario might unstable
- [x] `cuda`: Support GPU CUDA (Windows/Linux), but only for limited capability
  > Linux: (x86_64: 8.9, arm64: 8.7)
  > Windows: x86_64 - 12.0
- [x] `snapdragon`: Qualcomm Snapdragon Hexagon NPU via ggml-hexagon (Linux arm64). The HTP skels ship in the platform package and `ADSP_LIBRARY_PATH` is set automatically; `GGML_HEXAGON_NDEV` defaults to 16

### Snapdragon (Hexagon NPU) benchmark

Pass `'snapdragon'` as the `libVariant` argument (e.g. `initWhisper({ filePath, useGpu: true }, 'snapdragon')`). The whisper model runs on the Hexagon NPU with flash attention always on.

Benchmark on Qualcomm IQ-9075 (HTP = `snapdragon` variant, CPU = `default` variant):

| Model                 | HTP encode | CPU encode | HTP decode | CPU decode | HTP transcribe | CPU transcribe |
| --------------------- | ---------: | ---------: | ---------: | ---------: | -------------: | -------------: |
| tiny.en               |      95 ms |     361 ms |     6.7 ms |     3.4 ms |         316 ms |         524 ms |
| base                  |     143 ms |     787 ms |     6.3 ms |     5.5 ms |         430 ms |         846 ms |
| base-q8_0             |     154 ms |     557 ms |     6.9 ms |     4.2 ms |         397 ms |         582 ms |
| small                 |     360 ms |    2824 ms |    16.3 ms |    14.0 ms |         915 ms |        2789 ms |
| distil-small.en-q8_0  |     320 ms |    1743 ms |     5.3 ms |     4.8 ms |         510 ms |        1530 ms |
| medium                |     812 ms |    8799 ms |    35.1 ms |    38.3 ms |        1915 ms |        8006 ms |
| large-v3-turbo-q8_0   |    2479 ms |    9400 ms |     9.8 ms |     8.2 ms |        2838 ms |        7616 ms |

The same backend is available on Android through [whisper.rn](https://github.com/mybigday/whisper.rn#hexagon-npu-experimental).

## License

MIT

---

<p align="center">
  <a href="https://bricks.tools">
    <img width="90px" src="https://avatars.githubusercontent.com/u/17320237?s=200&v=4">
  </a>
  <p align="center">
    Built and maintained by <a href="https://bricks.tools">BRICKS</a>.
  </p>
</p>
