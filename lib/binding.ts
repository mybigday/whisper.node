/** Alignment heads for DTW token timestamps: the model the context loads, or `n-top-most` */
export type DtwAheadsPreset =
  | 'tiny.en'
  | 'tiny'
  | 'base.en'
  | 'base'
  | 'small.en'
  | 'small'
  | 'medium.en'
  | 'medium'
  | 'large-v1'
  | 'large-v2'
  | 'large-v3'
  | 'large-v3-turbo'
  | 'n-top-most'

export interface NativeContextOptions {
  filePath: string,
  modelUrl?: string,
  /** Use flash attention. Always on when the model runs on the Hexagon NPU (snapdragon variant). */
  useFlashAttn?: boolean,
  useGpu?: boolean,
  /**
   * Compute DTW-aligned token timestamps (`tokens[].tDtw` with `includeTokens`), more
   * accurate than `tokenTimestamps`, with the alignment heads of this model (Default: off).
   * `n-top-most` uses all heads of the top `dtwNTop` text layers, for other models.
   * Not available with flash attention (so not on the Hexagon NPU): see `WhisperContext.dtw`.
   * An unknown preset fails the init.
   */
  dtwAheadsPreset?: DtwAheadsPreset,
  /** Text layers used by the `n-top-most` preset (Default: all) */
  dtwNTop?: number,
  maxModelBytes?: number,
}

export interface NativeVadContextOptions {
  /**
   * Speech model file: a vad.cpp GGUF (Silero, FireRedVAD) or whisper.cpp's
   * `ggml-silero-*.bin`
   */
  filePath: string,
  modelUrl?: string,
  /** @deprecated Ignored. VAD always runs on the CPU (vad.cpp's kernels), which is fastest for a single stream. */
  useGpu?: boolean,
  /** Number of threads to use during computation (Default: 1, best for the small per-hop graphs) */
  nThreads?: number,
  maxModelBytes?: number,
}

export interface NativeParakeetContextOptions {
  filePath: string,
  modelUrl?: string,
  useGpu?: boolean,
  maxModelBytes?: number,
}

export interface TranscribeOptions {
  /** Spoken language code, or 'auto' to detect it (Default: 'en') */
  language?: string
  /** Translate from source language to english (Default: false) */
  translate?: boolean
  /** Number of threads to use during computation (Default: the number of CPUs, up to 8) */
  maxThreads?: number
  /**
   * CPU affinity mask for the compute threads, as in llama.node's cpu_mask: hex with an
   * optional 0x prefix, bit N = CPU N (e.g. '0xfc' for CPUs 2-7, '0xC0' for CPUs 6 and 7).
   * The job then runs on a ggml threadpool of maxThreads threads placed on these CPUs.
   * Give the mask at least maxThreads CPUs: the compute threads busy-wait, so more
   * of them than CPUs make the job take many times longer.
   * Linux and Windows only: ignored on macOS, which has no thread affinity, and in the
   * browser. Not supported with nProcessors > 1. An invalid mask rejects the call.
   * With dtwAheadsPreset, the alignment graph of the DTW token timestamps does
   * not use that threadpool: it runs on ggml's default 4 threads, which stay on
   * these CPUs but follow neither maxThreads nor cpu_strict.
   */
  cpu_mask?: string
  /** Strict CPU placement: one compute thread per CPU of cpu_mask, in order (Default: false). Requires cpu_mask. */
  cpu_strict?: boolean
  /** Maximum number of text context tokens to store */
  maxContext?: number
  /** Maximum segment length in characters */
  maxLen?: number
  /** Enable token-level timestamps */
  tokenTimestamps?: boolean
  /** Enable tinydiarize (requires a tdrz model) */
  tdrzEnable?: boolean
  /** Word timestamp probability threshold */
  wordThold?: number
  /** Time offset in milliseconds */
  offset?: number
  /** Duration of audio to process in milliseconds */
  duration?: number
  /**
   * Encoder audio context size (whisper.cpp `audio_ctx`). A smaller context
   * encodes less than the model's full 30 s window, which is faster for short
   * audio at some cost in accuracy.
   * - number: fixed size, a non-negative integer (0 = model default, the
   *   default). Must not exceed the model's audio context (1500 for stock models).
   * - 'auto': fit to the input length (after `offset`/`duration`), with ~2 s
   *   of headroom, aligned to 64, at least 256 and capped at the model's
   *   audio context.
   *
   * Any other value rejects the call.
   */
  audioCtx?: number | 'auto'
  /** Initial decoding temperature */
  temperature?: number
  /** Temperature fallback increment applied between decoding retries */
  temperatureInc?: number
  /** Beam size for beam search */
  beamSize?: number
  /** Number of best candidates to keep */
  bestOf?: number
  /** Maximum number of text tokens per segment, 0 for no limit (Default: 0). A cap proportional to the audio length stops repetition loops early. */
  maxTokens?: number
  /** No timestamp-based splits: one segment per 30-second decoding window, so longer audio still gives several (Default: false) */
  singleSegment?: boolean
  /**
   * A segment whose no-speech probability is above this, and whose average log
   * probability is below `logprobThold`, is treated as silence and skipped (Default: 0.6)
   */
  noSpeechThold?: number
  /** Retry with a higher temperature when the average log probability is below this (Default: -1) */
  logprobThold?: number
  /**
   * Retry with a higher temperature when a result longer than 32 tokens has a token
   * entropy below this, i.e. it repeats itself; higher catches more repetition, 0 turns the check off (Default: 2.4)
   */
  entropyThold?: number
  /** Suppress blank outputs at the beginning of sampling (Default: true) */
  suppressBlank?: boolean
  /** Suppress non-speech tokens such as [MUSIC] or ♪ (Default: false) */
  suppressNst?: boolean
  /** Initial Prompt */
  prompt?: string
  /** Number of processors to use for parallel processing with whisper_full_parallel (Default: 1 to use whisper_full) */
  nProcessors?: number
  /**
   * Add each segment's text tokens (`segments[].tokens`) to the result (Default: false).
   * Token times need `tokenTimestamps` (t0 / t1) or a context initialized with DTW (tDtw).
   */
  includeTokens?: boolean
  /**
   * Progress callback, the progress is between 0 and 100
   */
  onProgress?: (progress: number) => void
  /**
   * Callback when new segments are transcribed
   */
  onNewSegments?: (result: TranscribeNewSegmentsResult) => void
}

export interface TranscribeNewSegmentsResult {
  nNew: number
  totalNNew: number
  result: string
  segments: TranscribeResult['segments']
}

export interface ParakeetTranscribeOptions {
  /** Number of threads to use during computation. */
  maxThreads?: number
  /** Override the model audio context size (0 uses the model default). */
  audioCtx?: number
}

/** A text token of a Whisper result (special and timestamp tokens are left out) */
export interface TranscribeToken {
  id: number
  /**
   * Text of the token. A character split across tokens (common in CJK) comes with
   * the token that completes it, earlier ones have empty text; the texts of a
   * segment's tokens add up to its text.
   */
  text: string
  /** Probability of the token */
  p: number
  /** Log probability of the token */
  plog: number
  /** Start / end in ms (as the segment's t0 / t1) with `tokenTimestamps`, else -1 */
  t0: number
  t1: number
  /** DTW-aligned time in ms when the context uses DTW (`dtwAheadsPreset`), else -1 */
  tDtw: number
}

export interface TranscribeResult {
  language?: string
  /** Whisper: probability of the language when it was auto-detected (`language: 'auto'`) */
  languageProb?: number
  result: string
  /** Segments, t0 / t1 in ms */
  segments: Array<{
    text: string
    t0: number
    t1: number
    /** Whisper: probability that the segment's audio window has no speech */
    noSpeechProb?: number
    /** Whisper: mean log probability of the segment's text tokens (low values suggest hallucination) */
    avgLogprob?: number
    /** Whisper with `includeTokens` */
    tokens?: TranscribeToken[]
  }>
  /**
   * True when the job was interrupted by stop() or release(); `result` and
   * `segments` then hold what was decoded before the interruption.
   */
  isAborted: boolean
}

/** Raw 16 kHz mono audio: signed 16-bit PCM as an `ArrayBuffer` / `Uint8Array` (so a `Buffer` too) of its bytes or an `Int16Array` of samples, or a `Float32Array` of samples in -1..1 */
export type AudioData = ArrayBuffer | Uint8Array | Int16Array | Float32Array

export interface VadOptions {
  /** Probability threshold to consider as speech (Default: 0.5) */
  threshold?: number,
  /**
   * Probability below which audio counts as silence while in speech, the lower
   * edge of the hysteresis (Default: max(threshold - 0.15, 0.01))
   */
  negThreshold?: number,
  /** Min duration for a valid speech segment in ms (Default: 250) */
  minSpeechDurationMs?: number,
  /** Min silence duration to consider speech as ended in ms (Default: 100) */
  minSilenceDurationMs?: number,
  /** Max duration of a speech segment before forcing a new segment in seconds (Default: no limit) */
  maxSpeechDurationS?: number,
  /** Padding added before and after speech segments in ms (Default: 30) */
  speechPadMs?: number,
  /**
   * @deprecated Ignored. It applied to whisper.cpp's windowed VAD; detection
   * now keeps the model state across the whole input, so nothing overlaps.
   */
  samplesOverlap?: number,
}

/** Speech segment, times in 10 ms units (centiseconds) */
export interface VadSegment {
  t0: number
  t1: number
}

/**
 * Stateful voice activity detection over live audio, created with
 * `WhisperVadContext.createStream()`.
 *
 * The model state carries over between pushes, so every sample is analyzed
 * once and each probability takes all earlier audio into account (Silero's
 * exact streaming semantics). Calls on one stream run in call order.
 */
export interface WhisperVadStream {
  /** Sample rate the stream expects (16000) */
  readonly sampleRate: number
  /** Samples covered by each probability (512 = 32 ms for Silero) */
  readonly hopSamples: number
  /**
   * Feed 16 kHz mono audio of any length: PCM16 (ArrayBuffer, Uint8Array,
   * Int16Array) or float samples (Float32Array). It is copied, so the buffer
   * may be reused right away. Resolves with the speech probabilities that
   * became available, in order: probability `i` of the stream covers samples
   * `[i * hopSamples, (i + 1) * hopSamples)`.
   */
  push(audio: AudioData): Promise<number[]>
  /** End of audio: resolves with the probabilities still pending (a partial hop is zero padded). */
  flush(): Promise<number[]>
  /** Clear the model state and buffered audio to start a new audio stream. */
  reset(): Promise<void>
  /** Free the stream. Releasing the context frees its streams as well. */
  release(): Promise<void>
}

export interface BenchResult {
  config: string
  nThreads: number
  encodeMs: number
  decodeMs: number
  batchdMs: number
  promptMs: number
}

export interface WhisperContext {
  new (options: NativeContextOptions): WhisperContext
  /** Whether DTW token timestamps are computed (`dtwAheadsPreset`, off with flash attention) */
  readonly dtw: boolean
  transcribe(
    filePath: string,
    options?: TranscribeOptions,
  ): {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
  transcribeFile(
    filePath: string,
    options?: TranscribeOptions,
  ): {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
  /** Transcribe raw audio data (mono, 16 kHz), see `AudioData` */
  transcribeData(
    audioData: AudioData,
    options?: TranscribeOptions,
  ): {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
  bench(nThreads: number): Promise<BenchResult>
  release(): Promise<void>
  /**
   * Release the context synchronously. Intended for process exit handlers,
   * where release() cannot be awaited.
   */
  releaseSync(): void
  getModelInfo(): object
  
  // static methods
  /**
   * Release every live context of this type synchronously.
   */
  releaseAllSync(): void
  toggleNativeLog(
    enable: boolean,
    callback?: (level: string, text: string) => void,
  ): void
}

export interface ParakeetContext {
  new (options: NativeParakeetContextOptions): ParakeetContext
  transcribe(
    filePath: string,
    options?: ParakeetTranscribeOptions,
  ): {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
  transcribeFile(
    filePath: string,
    options?: ParakeetTranscribeOptions,
  ): {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
  /** Transcribe raw audio data (mono, 16 kHz), see `AudioData` */
  transcribeData(
    audioData: AudioData,
    options?: ParakeetTranscribeOptions,
  ): {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
  release(): Promise<void>
  /**
   * Release the context synchronously. Intended for process exit handlers,
   * where release() cannot be awaited.
   */
  releaseSync(): void
  getModelInfo(): object

  // static methods
  /**
   * Release every live context of this type synchronously.
   */
  releaseAllSync(): void
  toggleNativeLog(
    enable: boolean,
    callback?: (level: string, text: string) => void,
  ): void
}

export interface WhisperVadContext {
  new (options: NativeVadContextOptions): WhisperVadContext
  /** Sample rate the model expects (16000) */
  readonly sampleRate: number
  /** Samples between consecutive speech probabilities (512 for Silero) */
  readonly hopSamples: number
  /** Model architecture, e.g. `silero` */
  readonly arch: string
  detectSpeech(filePath: string, options?: VadOptions): Promise<VadSegment[]>
  detectSpeechFile(filePath: string, options?: VadOptions): Promise<VadSegment[]>
  detectSpeechData(
    audioData: AudioData,
    options?: VadOptions,
  ): Promise<VadSegment[]>
  /** Create a stateful stream for live audio (see `WhisperVadStream`). */
  createStream(): Promise<WhisperVadStream>
  /** Free the model and every stream created on it. */
  release(): Promise<void>
  /**
   * Release the context synchronously. Intended for process exit handlers,
   * where release() cannot be awaited.
   */
  releaseSync(): void
  getModelInfo(): object
  
  // static methods
  /**
   * Release every live context of this type synchronously.
   */
  releaseAllSync(): void
  toggleNativeLog(
    enable: boolean,
    callback?: (level: string, text: string) => void,
  ): void
}

export interface Module {
  WhisperContext: WhisperContext
  WhisperVadContext: WhisperVadContext
  ParakeetContext: ParakeetContext
}

export type LibVariant = 'default' | 'vulkan' | 'cuda' | 'snapdragon'

const getPlatformPackageName = (variant?: LibVariant): string => {
  const platform = process.platform
  const arch = process.arch
  const variantSuffix = variant && variant !== 'default' ? `-${variant}` : ''
  return `@fugood/node-whisper-${platform}-${arch}${variantSuffix}`
}

const loadPlatformPackage = async (
  packageName: string,
): Promise<Module | null> => {
  try {
    return (await import(packageName)) as Module
  } catch (error) {
    return null
  }
}

const isNodeRuntime = (): boolean => {
  return (
    typeof process !== 'undefined' &&
    !!process.versions &&
    !!process.versions.node
  )
}

const normalizeLoadedModule = (module: unknown): Module => {
  const maybeModule = module as Module & { default?: Module }
  return maybeModule.WhisperContext ? maybeModule : (maybeModule.default as Module)
}

const importEsm = new Function(
  'specifier',
  'return import(specifier)',
) as (specifier: string) => Promise<unknown>

const loadWasmPackage = async (): Promise<Module> => {
  const module = await importEsm('@fugood/node-whisper-wasm')
  return normalizeLoadedModule(module)
}

export const loadModule = async (variant?: LibVariant): Promise<Module> => {
  if (!isNodeRuntime()) {
    if (variant && variant !== 'default') {
      console.warn(`Browser WASM build ignores native variant "${variant}"`)
    }
    return loadWasmPackage()
  }

  const packageName = getPlatformPackageName(variant)

  // Snapdragon: ggml-hexagon loads the HTP skels (libggml-htp-*.so) from
  // ADSP_LIBRARY_PATH, which the platform package ships next to index.node.
  if (variant === 'snapdragon') {
    if (!process.env.ADSP_LIBRARY_PATH) {
      try {
        // eslint-disable-next-line @typescript-eslint/no-var-requires
        const path = require('path') as typeof import('path')
        process.env.ADSP_LIBRARY_PATH = path.dirname(require.resolve(packageName))
      } catch {
        /* no-op */
      }
    }
    if (!process.env.GGML_HEXAGON_NDEV) process.env.GGML_HEXAGON_NDEV = '16'
  }

  // Try to load the requested variant
  let module = await loadPlatformPackage(packageName)
  if (module) {
    return module
  }

  // Fallback to default if variant not found
  module = await loadPlatformPackage(getPlatformPackageName())
  if (module) {
    if (variant && variant !== 'default') {
      console.warn(
        `Not found package for variant "${variant}", fallback to default`,
      )
    }
    return module
  }

  // Final fallback to local build
  console.warn(`Not found package for your platform, fallback to local build`)
  try {
    // @ts-ignore
    return (await import('../build/Release/index.node')) as Module
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : String(error)
    throw new Error(`Failed to load whisper.node: ${errorMessage}`)
  }
}
