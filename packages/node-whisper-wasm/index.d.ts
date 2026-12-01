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
  filePath: string
  modelUrl?: string
  useFlashAttn?: boolean
  useGpu?: boolean
  /**
   * Compute DTW-aligned token timestamps (`tokens[].tDtw` with `includeTokens`) with the
   * alignment heads of this model. Not available with flash attention: see `WhisperContext.dtw`.
   */
  dtwAheadsPreset?: DtwAheadsPreset
  /** Text layers used by the `n-top-most` preset (Default: all) */
  dtwNTop?: number
  maxModelBytes?: number
  cacheModel?: boolean
  modelCacheName?: string
  modelCacheKey?: string
  worker?: boolean
}

export interface NativeVadContextOptions {
  filePath: string
  modelUrl?: string
  useGpu?: boolean
  nThreads?: number
  maxModelBytes?: number
  cacheModel?: boolean
  modelCacheName?: string
  modelCacheKey?: string
  worker?: boolean
}

export interface NativeParakeetContextOptions {
  filePath: string
  modelUrl?: string
  useGpu?: boolean
  maxModelBytes?: number
  cacheModel?: boolean
  modelCacheName?: string
  modelCacheKey?: string
  worker?: boolean
}

export interface TranscribeOptions {
  /** Spoken language code, or 'auto' to detect it (Default: 'en') */
  language?: string
  translate?: boolean
  maxThreads?: number
  /** Accepted for compatibility with the native builds, ignored in the browser */
  cpu_mask?: string
  /** Accepted for compatibility with the native builds, ignored in the browser */
  cpu_strict?: boolean
  maxContext?: number
  maxLen?: number
  tokenTimestamps?: boolean
  tdrzEnable?: boolean
  wordThold?: number
  offset?: number
  duration?: number
  /**
   * Encoder audio context size: a non-negative integer (0 = model default, at most the
   * model's audio context, 1500 for stock models), or 'auto' to fit it to the input length
   */
  audioCtx?: number | 'auto'
  temperature?: number
  temperatureInc?: number
  beamSize?: number
  bestOf?: number
  /** Maximum number of text tokens per segment, 0 for no limit (Default: 0) */
  maxTokens?: number
  /** One segment per 30-second decoding window (Default: false) */
  singleSegment?: boolean
  noSpeechThold?: number
  logprobThold?: number
  entropyThold?: number
  suppressBlank?: boolean
  suppressNst?: boolean
  prompt?: string
  nProcessors?: number
  /** Add each segment's text tokens (`segments[].tokens`) to the result (Default: false) */
  includeTokens?: boolean
  onProgress?: (progress: number) => void
  onNewSegments?: (result: TranscribeNewSegmentsResult) => void
}

export interface TranscribeNewSegmentsResult {
  nNew: number
  totalNNew: number
  result: string
  segments: TranscribeResult['segments']
}

/** A text token of a Whisper result (special and timestamp tokens are left out) */
export interface TranscribeToken {
  id: number
  /** A character split across tokens comes with the token that completes it */
  text: string
  p: number
  plog: number
  /** Start / end in ms with `tokenTimestamps`, else -1 */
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
    /** Whisper: mean log probability of the segment's text tokens */
    avgLogprob?: number
    /** Whisper with `includeTokens` */
    tokens?: TranscribeToken[]
  }>
  isAborted: boolean
}

export interface ParakeetTranscribeOptions {
  /** Number of threads to use during computation. */
  maxThreads?: number
  /** Override the model audio context size (0 uses the model default). */
  audioCtx?: number
}

export interface VadOptions {
  /** Probability threshold to consider as speech (Default: 0.5) */
  threshold?: number
  /** Silence threshold while in speech (Default: max(threshold - 0.15, 0.01)) */
  negThreshold?: number
  minSpeechDurationMs?: number
  minSilenceDurationMs?: number
  /** Default: no limit */
  maxSpeechDurationS?: number
  speechPadMs?: number
  /** @deprecated Ignored since VAD runs on vad.cpp */
  samplesOverlap?: number
}

/** Speech segment, times in 10 ms units (centiseconds) */
export interface VadSegment {
  t0: number
  t1: number
}

/** Stateful VAD over live audio, from `WhisperVadContext.createStream()` */
export interface WhisperVadStream {
  readonly sampleRate: number
  readonly hopSamples: number
  /** Feed 16 kHz mono PCM16 (or Float32Array) audio; resolves with the new speech probabilities */
  push(audio: ArrayBuffer | ArrayBufferView | Float32Array): Promise<number[]>
  /** End of audio: resolves with the probabilities still pending */
  flush(): Promise<number[]>
  reset(): Promise<void>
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
  transcribeData(
    audioData: ArrayBuffer | ArrayBufferView | Float32Array,
    options?: TranscribeOptions,
  ): {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
  bench(nThreads: number): Promise<BenchResult>
  release(): Promise<void>
  getModelInfo(): object
}

export interface ParakeetContext {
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
  transcribeData(
    audioData: ArrayBuffer | ArrayBufferView | Float32Array,
    options?: ParakeetTranscribeOptions,
  ): {
    stop: () => Promise<void>
    promise: Promise<TranscribeResult>
  }
  release(): Promise<void>
  getModelInfo(): object
}

export interface WhisperVadContext {
  readonly sampleRate: number
  readonly hopSamples: number
  readonly arch: string
  createStream(): Promise<WhisperVadStream>
  detectSpeech(filePath: string, options?: VadOptions): Promise<VadSegment[]>
  detectSpeechFile(filePath: string, options?: VadOptions): Promise<VadSegment[]>
  detectSpeechData(
    audioData: ArrayBuffer | ArrayBufferView | Float32Array,
    options?: VadOptions,
  ): Promise<VadSegment[]>
  release(): Promise<void>
  getModelInfo(): object
}

export interface Module {
  WhisperContext: {
    new (options: NativeContextOptions): Promise<WhisperContext>
    toggleNativeLog(
      enable: boolean,
      callback?: (level: string, text: string) => void,
    ): void | Promise<void>
  }
  WhisperVadContext: {
    new (options: NativeVadContextOptions): Promise<WhisperVadContext>
    toggleNativeLog(
      enable: boolean,
      callback?: (level: string, text: string) => void,
    ): void | Promise<void>
  }
  ParakeetContext: {
    new (options: NativeParakeetContextOptions): Promise<ParakeetContext>
    toggleNativeLog(
      enable: boolean,
      callback?: (level: string, text: string) => void,
    ): void | Promise<void>
  }
}

export interface WasmRuntimeOptions {
  worker?: boolean
  workerUrl?: string
  workerPath?: string
  indexScriptUrl?: string
  scriptUrl?: string
  runtimeScriptUrl?: string
  jsPath?: string
  wasmPath?: string
  threads?: boolean
  locateFileBaseUrl?: string
  locateFile?: (path: string, prefix: string) => string
  mainScriptUrlOrBlob?: string | Blob
  modelCacheName?: string
  moduleFactory?: (options?: Record<string, unknown>) => Promise<unknown> | unknown
  moduleOptions?: Record<string, unknown>
  print?: (text: string) => void
  printErr?: (text: string) => void
}

export declare const WhisperContext: Module['WhisperContext']
export declare const WhisperVadContext: Module['WhisperVadContext']
export declare const ParakeetContext: Module['ParakeetContext']
export declare const DEFAULT_WASM_MODEL_SIZE_LIMIT_BYTES: number
export declare const MAX_WASM_THREADS: number
export declare const WASM_CONFIG_PATHS: {
  index: string
  js: string
  wasm: string
  threadsJs: string
  threadsWasm: string
  worker: string
}

export declare function configureWasm(options: WasmRuntimeOptions): void
export declare function isWasmThreadsSupported(): boolean
export declare function loadWasmModule(): Promise<unknown>
export declare function loadWhisperModule(): Promise<Module>
export declare function initWhisper(
  options: NativeContextOptions,
): Promise<WhisperContext>
export declare function initWhisperVad(
  options: NativeVadContextOptions,
): Promise<WhisperVadContext>
export declare function initParakeet(
  options: NativeParakeetContextOptions,
): Promise<ParakeetContext>
export declare function toggleNativeLog(
  enable: boolean,
  callback?: (level: string, text: string) => void,
): Promise<void>
export declare function addNativeLogListener(
  listener: (level: string, text: string) => void,
): { remove: () => void }
export declare function isNativeLogEnabled(): boolean

declare const _default: {
  WhisperContext: typeof WhisperContext
  WhisperVadContext: typeof WhisperVadContext
  ParakeetContext: typeof ParakeetContext
  configureWasm: typeof configureWasm
  loadWasmModule: typeof loadWasmModule
  loadWhisperModule: typeof loadWhisperModule
  initWhisper: typeof initWhisper
  initWhisperVad: typeof initWhisperVad
  initParakeet: typeof initParakeet
  toggleNativeLog: typeof toggleNativeLog
  addNativeLogListener: typeof addNativeLogListener
  isNativeLogEnabled: typeof isNativeLogEnabled
  isWasmThreadsSupported: typeof isWasmThreadsSupported
  DEFAULT_WASM_MODEL_SIZE_LIMIT_BYTES: typeof DEFAULT_WASM_MODEL_SIZE_LIMIT_BYTES
  MAX_WASM_THREADS: typeof MAX_WASM_THREADS
  WASM_CONFIG_PATHS: typeof WASM_CONFIG_PATHS
}

export default _default
