import fs from 'fs'
import os from 'os'
import path from 'path'
import {
  initWhisper,
  toggleNativeLog,
  addNativeLogListener,
  isNativeLogEnabled,
} from '../lib/index'

// Test configuration
const TEST_TIMEOUT = 30000 // 30 seconds timeout for model loading
const STOP_SETTLE_TIMEOUT = 60000 // how long a stopped job may take to settle on slow CI
const STOP_TEST_TIMEOUT = 180000
const SAMPLE_AUDIO_PATH = path.join(__dirname, '../src/whisper.rn/vendor/whisper.cpp/samples/jfk.wav')

// Helper function to create test audio data (16-bit PCM, mono, 16kHz)
function createTestAudioBuffer(durationMs = 1000, frequency = 440) {
  const sampleRate = 16000
  const samples = Math.floor((durationMs * sampleRate) / 1000)
  const buffer = new ArrayBuffer(samples * 2) // 16-bit = 2 bytes per sample
  const view = new Int16Array(buffer)

  for (let i = 0; i < samples; i += 1) {
    // Generate sine wave
    const t = i / sampleRate
    const amplitude = 16000 // Scale to 16-bit range
    view[i] = Math.sin(2 * Math.PI * frequency * t) * amplitude
  }

  return buffer
}

// Helper function to load WAV file and convert to ArrayBuffer
function loadWavFile(filePath: string) {
  if (!fs.existsSync(filePath)) {
    throw new Error(`Audio file not found: ${filePath}`)
  }

  const buffer = fs.readFileSync(filePath)

  // Simple WAV file parsing - skip header and get audio data
  // WAV header is typically 44 bytes
  const headerSize = 44
  const audioData = buffer.slice(headerSize)

  // Convert to ArrayBuffer
  return audioData.buffer.slice(
    audioData.byteOffset,
    audioData.byteOffset + audioData.byteLength,
  )
}

// The PCM16 samples of a WAV file (its "data" chunk), as a view into the file's bytes
function loadWavPcm(filePath: string) {
  const buffer = fs.readFileSync(filePath)
  let offset = 12 // RIFF header
  while (offset + 8 <= buffer.length) {
    const id = buffer.toString('ascii', offset, offset + 4)
    const size = buffer.readUInt32LE(offset + 4)
    if (id === 'data') {
      return buffer.subarray(offset + 8, offset + 8 + size)
    }
    offset += 8 + size + (size % 2)
  }
  throw new Error(`No data chunk in ${filePath}`)
}

// Resolves true if the promise settles (either way) within `ms`, false otherwise
function settlesWithin(promise: Promise<unknown>, ms: number): Promise<boolean> {
  return new Promise<boolean>((resolve) => {
    const timer = setTimeout(() => resolve(false), ms)
    const done = () => {
      clearTimeout(timer)
      resolve(true)
    }
    promise.then(done, done)
  })
}

describe('Whisper transcription', () => {
  const modelPath = path.join(
    __dirname,
    'models/ggml-tiny.en.bin',
  )

  test(
    'should load whisper model and get system info',
    async () => {
      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      expect(context).toBeDefined()

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test('toggleNativeLog should work correctly', async () => {
    const logs: Array<{ level: string; text: string }> = []

    // Add log listener
    const { remove } = addNativeLogListener((level, text) => {
      logs.push({ level, text })
    })

    try {
      // Enable native logging
      await toggleNativeLog(true)
      expect(isNativeLogEnabled()).toBe(true)

      // Load a model to trigger some logging
      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      // Wait a bit for any async logging
      await new Promise((resolve) => setTimeout(resolve, 100))

      // Clean up context
      await context.release()

      // We should have received some logs (though the exact content depends on the whisper implementation)
      expect(logs.length).toBeGreaterThan(0)
      expect(logs.some((log) => log.level === 'info')).toBe(true)
    } finally {
      // Always disable logging and remove listener, even if test fails
      await toggleNativeLog(false)
      expect(isNativeLogEnabled()).toBe(false)
      remove()
    }
  })

  test(
    'should transcribe JFK audio sample',
    async () => {
      const audioBuffer = loadWavFile(SAMPLE_AUDIO_PATH)

      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      let lastSegment = undefined
      const { promise } = context.transcribeData(audioBuffer, {
        language: 'en',
        temperature: 0.0,
        nProcessors: 1,
        onNewSegments: (seg) => {
          lastSegment = seg
        },
      })

      const result = await promise

      expect(result).toBeDefined()
      expect(typeof result.language).toBe('string')
      expect(typeof result.result).toBe('string')
      expect(result.result.length).toBeGreaterThan(0)
      expect(Array.isArray(result.segments)).toBe(true)
      expect(lastSegment).toBeDefined()

      // JFK sample should contain recognizable words
      const lowerText = result.result.toLowerCase()
      expect(lowerText).toMatch(/ask|not|what|your|country|can|do|for|you/)

      console.log('Language:', result.language)
      console.log('Transcription result:', result.result)

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'should transcribe with context reuse',
    async () => {
      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      const audioBuffer = createTestAudioBuffer(2000, 440)

      const { promise } = context.transcribeData(audioBuffer, {
        language: 'en',
        temperature: 0.0,
      })

      const result = await promise

      expect(result).toBeDefined()
      expect(typeof result.result).toBe('string')
      expect(Array.isArray(result.segments)).toBe(true)

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test('should handle transcription errors gracefully', async () => {
    const invalidModelPath = 'nonexistent/model.bin'

    await expect(initWhisper({ filePath: invalidModelPath })).rejects.toThrow()
  })

  test('should handle invalid audio data', async () => {
    const modelPath = path.join(
      __dirname,
      'models/ggml-tiny.en.bin',
    )

    const invalidBuffer = new ArrayBuffer(0) // Empty buffer

    const context = await initWhisper({
      filePath: modelPath,
      useGpu: false,
    })

    const { promise } = context.transcribeData(invalidBuffer)
    const result = await promise

    expect(result).toEqual({
      isAborted: false,
      result: '',
      segments: [],
    })

    await context.release()
  })

  test('should handle model loading errors', async () => {
    const invalidModelPath = 'nonexistent/model.bin'

    await expect(initWhisper({ filePath: invalidModelPath })).rejects.toThrow()
  })

  test(
    'should return correct API structure with stop and promise',
    async () => {
      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      const audioBuffer = createTestAudioBuffer(100, 440) // Very short audio

      const result = context.transcribeData(audioBuffer, {
        language: 'en',
        temperature: 0.0,
      })

      // Verify the API structure matches whisper.rn standard
      expect(result).toBeDefined()
      expect(typeof result).toBe('object')
      expect(typeof result.stop).toBe('function')
      expect(typeof result.promise).toBe('object')
      expect(typeof result.promise.then).toBe('function')
      expect(result.promise.constructor.name).toBe('Promise')

      // Wait for transcription to complete
      const transcriptionResult = await result.promise

      expect(transcriptionResult).toBeDefined()
      expect(typeof transcriptionResult.result).toBe('string')
      expect(Array.isArray(transcriptionResult.segments)).toBe(true)
      expect(typeof transcriptionResult.isAborted).toBe('boolean')

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'should call onProgress callback during transcription',
    async () => {
      const audioBuffer = loadWavFile(SAMPLE_AUDIO_PATH)

      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      const progressUpdates: number[] = []

      const { promise } = context.transcribeData(audioBuffer, {
        language: 'en',
        temperature: 0.0,
        onProgress: (progress) => {
          console.log('Progress:', progress)
          progressUpdates.push(progress)
        },
      })

      const result = await promise

      expect(result).toBeDefined()
      expect(progressUpdates.length).toBeGreaterThan(0)

      // Progress should be between 0 and 100
      progressUpdates.forEach((progress) => {
        expect(progress).toBeGreaterThanOrEqual(0)
        expect(progress).toBeLessThanOrEqual(100)
      })

      console.log('Total progress updates:', progressUpdates.length)

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'should call onNewSegments callback during transcription',
    async () => {
      const audioBuffer = loadWavFile(SAMPLE_AUDIO_PATH)

      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      const segmentUpdates: any[] = []

      const { promise } = context.transcribeData(audioBuffer, {
        language: 'en',
        temperature: 0.0,
        onNewSegments: (segmentResult) => {
          console.log(
            'New segments:',
            segmentResult.nNew,
            'Total:',
            segmentResult.totalNNew,
          )
          console.log('Segment text:', segmentResult.result)
          segmentUpdates.push(segmentResult)
        },
      })

      const result = await promise

      expect(result).toBeDefined()
      expect(segmentUpdates.length).toBeGreaterThan(0)

      // Verify segment structure
      segmentUpdates.forEach((update) => {
        expect(typeof update.nNew).toBe('number')
        expect(typeof update.totalNNew).toBe('number')
        expect(typeof update.result).toBe('string')
        expect(Array.isArray(update.segments)).toBe(true)
      })

      console.log('Total segment updates:', segmentUpdates.length)

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'should call both onProgress and onNewSegments callbacks',
    async () => {
      const audioBuffer = loadWavFile(SAMPLE_AUDIO_PATH)

      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      const progressUpdates: number[] = []
      const segmentUpdates: any[] = []

      const { promise } = context.transcribeData(audioBuffer, {
        language: 'en',
        temperature: 0.0,
        onProgress: (progress) => {
          progressUpdates.push(progress)
        },
        onNewSegments: (segmentResult) => {
          segmentUpdates.push(segmentResult)
        },
      })

      const result = await promise

      expect(result).toBeDefined()
      expect(progressUpdates.length).toBeGreaterThan(0)
      expect(segmentUpdates.length).toBeGreaterThan(0)

      console.log('Progress updates:', progressUpdates.length)
      console.log('Segment updates:', segmentUpdates.length)

      await context.release()
    },
    TEST_TIMEOUT,
  )

  // Repeat the JFK sample so the job is long enough to be interrupted mid-way
  function createLongSpeechBuffer(repeats: number) {
    const sample = new Int16Array(loadWavFile(SAMPLE_AUDIO_PATH))
    const out = new Int16Array(sample.length * repeats)
    for (let i = 0; i < repeats; i += 1) out.set(sample, i * sample.length)
    return out.buffer
  }

  test(
    'should settle the promise with isAborted after stop() on an in-flight job',
    async () => {
      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      // Stop from the first onNewSegments callback: the job is guaranteed to be
      // in flight at that point regardless of how fast the machine is.
      let stopCalls = 0
      const job = context.transcribeData(createLongSpeechBuffer(6), {
        language: 'en',
        maxThreads: 2,
        onNewSegments: () => {
          if (stopCalls === 0) {
            stopCalls += 1
            job.stop()
          }
        },
      })

      expect(await settlesWithin(job.promise, STOP_SETTLE_TIMEOUT)).toBe(true)
      expect(stopCalls).toBe(1)
      const result = await job.promise
      expect(result.isAborted).toBe(true)
      expect(typeof result.result).toBe('string')
      expect(Array.isArray(result.segments)).toBe(true)

      // The context stays usable after a stopped job
      const next = await context.transcribeData(createTestAudioBuffer(500, 440), {
        language: 'en',
      }).promise
      expect(next.isAborted).toBe(false)

      await context.release()
    },
    STOP_TEST_TIMEOUT,
  )

  test(
    'should settle the promise when the context is released mid-job',
    async () => {
      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
      })

      let released: Promise<void> | null = null
      const { promise } = context.transcribeData(createLongSpeechBuffer(6), {
        language: 'en',
        maxThreads: 2,
        onNewSegments: () => {
          if (!released) released = context.release()
        },
      })

      expect(await settlesWithin(promise, STOP_SETTLE_TIMEOUT)).toBe(true)
      expect(released).not.toBeNull()
      await released
    },
    STOP_TEST_TIMEOUT,
  )
})

describe('Whisper transcribe options and results', () => {
  const modelPath = path.join(__dirname, 'models/ggml-tiny.en.bin')
  // 11 s of speech: 176000 samples
  const pcm = loadWavPcm(SAMPLE_AUDIO_PATH)

  test(
    'transcribeData should accept PCM16 bytes, PCM16 samples and float samples',
    async () => {
      const context = await initWhisper({ filePath: modelPath, useGpu: false })
      const transcribe = async (audio: Parameters<typeof context.transcribeData>[0]) =>
        (await context.transcribeData(audio, { language: 'en' }).promise).result

      const arrayBuffer = pcm.buffer.slice(pcm.byteOffset, pcm.byteOffset + pcm.byteLength)
      const expected = await transcribe(arrayBuffer as ArrayBuffer)
      expect(expected.toLowerCase()).toContain('country')

      // A Buffer, at an odd offset of its ArrayBuffer
      const shifted = Buffer.concat([Buffer.alloc(1), pcm]).subarray(1)
      expect(shifted.byteOffset % 2).toBe(1)
      expect(await transcribe(shifted)).toBe(expected)

      const samples = new Int16Array(arrayBuffer)
      expect(await transcribe(samples)).toBe(expected)
      expect(await transcribe(Float32Array.from(samples, (v) => v / 32768))).toBe(expected)

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'transcribeData should reject values that are not audio',
    async () => {
      const context = await initWhisper({ filePath: modelPath, useGpu: false })

      const expected = 'Expected ArrayBuffer, Uint8Array, Int16Array or Float32Array'
      expect(() => context.transcribeData('audio' as any)).toThrow(expected)
      expect(() => context.transcribeData(new Float64Array(4) as any)).toThrow(expected)
      // PCM16 bytes that are not whole samples
      await expect(context.transcribeData(new Uint8Array(3)).promise).rejects.toThrow('must be even')

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'segments should carry decode quality signals, and tokens with includeTokens',
    async () => {
      const context = await initWhisper({ filePath: modelPath, useGpu: false })
      expect(context.dtw).toBe(false)

      const plain = await context.transcribeData(pcm, { language: 'en' }).promise
      expect(plain.segments.length).toBeGreaterThan(0)
      plain.segments.forEach((segment) => {
        expect(segment.noSpeechProb).toBeGreaterThanOrEqual(0)
        expect(segment.noSpeechProb).toBeLessThanOrEqual(1)
        expect(segment.avgLogprob).toBeLessThan(0)
        expect(segment.tokens).toBeUndefined()
      })
      // Only reported when the language was detected
      expect(plain.languageProb).toBeUndefined()

      const withTokens = await context.transcribeData(pcm, {
        language: 'en',
        includeTokens: true,
      }).promise
      expect(withTokens.result).toBe(plain.result)
      withTokens.segments.forEach((segment) => {
        const tokens = segment.tokens!
        expect(tokens.length).toBeGreaterThan(0)
        expect(tokens.map((token) => token.text).join('')).toBe(segment.text)
        const plogSum = tokens.reduce((sum, token) => sum + token.plog, 0)
        expect(segment.avgLogprob).toBeCloseTo(plogSum / tokens.length, 4)
        tokens.forEach((token) => {
          expect(Number.isInteger(token.id)).toBe(true)
          expect(token.p).toBeGreaterThan(0)
          expect(token.p).toBeLessThanOrEqual(1)
          expect(token.plog).toBeLessThanOrEqual(0)
          // No token timestamps asked for, no DTW on the context
          expect(token.t0).toBe(-1)
          expect(token.t1).toBe(-1)
          expect(token.tDtw).toBe(-1)
        })
      })

      const withTimes = await context.transcribeData(pcm, {
        language: 'en',
        includeTokens: true,
        tokenTimestamps: true,
      }).promise
      const audioMs = (pcm.byteLength / 2 / 16000) * 1000
      withTimes.segments.forEach((segment) => {
        segment.tokens!.forEach((token) => {
          // ms, as the segment times
          expect(token.t0).toBeGreaterThanOrEqual(0)
          expect(token.t1).toBeGreaterThanOrEqual(token.t0)
          expect(token.t1).toBeLessThanOrEqual(audioMs)
          expect(token.tDtw).toBe(-1)
        })
      })

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'onNewSegments should report the segments of the result',
    async () => {
      const context = await initWhisper({ filePath: modelPath, useGpu: false })

      const updates: any[] = []
      const result = await context.transcribeData(pcm, {
        language: 'en',
        includeTokens: true,
        tokenTimestamps: true,
        onNewSegments: (update) => updates.push(update),
      }).promise

      expect(updates.length).toBeGreaterThan(0)
      expect(updates.flatMap((update) => update.segments)).toEqual(result.segments)
      expect(updates.map((update) => update.result).join('')).toBe(result.result)
      expect(updates[updates.length - 1].totalNNew).toBe(result.segments.length)

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'should compute DTW token timestamps with dtwAheadsPreset',
    async () => {
      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
        dtwAheadsPreset: 'tiny.en',
      })
      expect(context.dtw).toBe(true)
      expect(context.getModelInfo()).toMatchObject({ dtw: true })

      const updates: any[] = []
      const result = await context.transcribeData(pcm, {
        language: 'en',
        includeTokens: true,
        onNewSegments: (update) => updates.push(update),
      }).promise
      expect(result.result.toLowerCase()).toContain('country')

      const audioMs = (pcm.byteLength / 2 / 16000) * 1000
      const times = result.segments.flatMap((segment) => segment.tokens!.map((token) => token.tDtw))
      expect(times.length).toBeGreaterThan(10)
      times.forEach((time, index) => {
        expect(time).toBeGreaterThanOrEqual(0)
        expect(time).toBeLessThanOrEqual(audioMs)
        // The alignment only moves forward
        if (index > 0) expect(time).toBeGreaterThanOrEqual(times[index - 1])
      })
      // With DTW the segments are reported once aligned
      expect(updates.flatMap((update) => update.segments)).toEqual(result.segments)

      await context.release()

      // All heads of the top text layers, for models without a preset
      const nTopMost = await initWhisper({
        filePath: modelPath,
        useGpu: false,
        dtwAheadsPreset: 'n-top-most',
        dtwNTop: 2,
      })
      expect(nTopMost.dtw).toBe(true)
      const aligned = await nTopMost.transcribeData(pcm, {
        language: 'en',
        includeTokens: true,
      }).promise
      aligned.segments.forEach((segment) => {
        segment.tokens!.forEach((token) => expect(token.tDtw).toBeGreaterThanOrEqual(0))
      })
      await nTopMost.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'should turn DTW off with flash attention and reject an unknown preset',
    async () => {
      const context = await initWhisper({
        filePath: modelPath,
        useGpu: false,
        useFlashAttn: true,
        dtwAheadsPreset: 'tiny.en',
      })
      expect(context.dtw).toBe(false)
      const result = await context.transcribeData(pcm, {
        language: 'en',
        includeTokens: true,
      }).promise
      result.segments.forEach((segment) => {
        segment.tokens!.forEach((token) => expect(token.tDtw).toBe(-1))
      })
      await context.release()

      await expect(
        initWhisper({ filePath: modelPath, useGpu: false, dtwAheadsPreset: 'nope' as any }),
      ).rejects.toThrow('Unknown dtwAheadsPreset: nope')
    },
    TEST_TIMEOUT,
  )

  test(
    'should apply audioCtx (number or auto) and reject invalid values',
    async () => {
      const context = await initWhisper({ filePath: modelPath, useGpu: false })
      const transcribe = async (options: Parameters<typeof context.transcribeData>[1]) =>
        (await context.transcribeData(pcm, { language: 'en', ...options }).promise).result

      const full = await transcribe({})
      expect(await transcribe({ audioCtx: 0 })).toBe(full)
      // A context of 64 positions only covers the first 1.28 s
      expect(await transcribe({ audioCtx: 64 })).not.toBe(full)

      // 'auto' fits the input: ceil(176000 / 320) + 100 positions, aligned to 64
      const fitted = await transcribe({ audioCtx: 704 })
      expect(fitted.toLowerCase()).toContain('country')
      expect(await transcribe({ audioCtx: 'auto' })).toBe(fitted)
      // After `duration`: 100 + 100 positions, at least 256
      expect(await transcribe({ audioCtx: 'auto', duration: 2000 })).toBe(
        await transcribe({ audioCtx: 256, duration: 2000 }),
      )

      for (const audioCtx of [-1, 1.5, Infinity, 'full', true]) {
        await expect(
          context.transcribeData(pcm, { audioCtx: audioCtx as any }).promise,
        ).rejects.toThrow("audioCtx must be a non-negative integer or 'auto'")
      }
      await expect(context.transcribeData(pcm, { audioCtx: 1501 }).promise).rejects.toThrow(
        "audioCtx must not exceed the model's audio context (1500)",
      )

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'should apply the decoding controls',
    async () => {
      const context = await initWhisper({ filePath: modelPath, useGpu: false })
      const transcribe = (options: Parameters<typeof context.transcribeData>[1]) =>
        context.transcribeData(pcm, { language: 'en', ...options }).promise

      const full = await transcribe({})
      expect(full.segments.length).toBeGreaterThan(1)

      const single = await transcribe({ singleSegment: true })
      expect(single.segments).toHaveLength(1)
      expect(single.result).toBe(full.result)

      const capped = await transcribe({ singleSegment: true, maxTokens: 4, includeTokens: true })
      expect(capped.segments).toHaveLength(1)
      expect(capped.segments[0].tokens!.length).toBeLessThanOrEqual(4)
      expect(full.result.startsWith(capped.result)).toBe(true)
      expect(capped.result.length).toBeLessThan(full.result.length)

      // Every window counts as silence: above the no-speech threshold, below the logprob one
      const silence = await transcribe({ noSpeechThold: 0, logprobThold: 0 })
      expect(silence.segments).toHaveLength(0)
      expect(silence.result).toBe('')

      const relaxed = await transcribe({ suppressBlank: false, suppressNst: true, entropyThold: 0 })
      expect(relaxed.result.toLowerCase()).toContain('country')

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'should report languageProb when the language is auto-detected',
    async () => {
      const context = await initWhisper({ filePath: modelPath, useGpu: false })

      const result = await context.transcribeData(pcm, { language: 'auto' }).promise
      expect(typeof result.language).toBe('string')
      expect(result.languageProb).toBeGreaterThan(0)
      expect(result.languageProb).toBeLessThanOrEqual(1)

      await context.release()
    },
    TEST_TIMEOUT,
  )

  test(
    'should validate cpu_mask and transcribe on the given CPUs',
    async () => {
      const context = await initWhisper({ filePath: modelPath, useGpu: false })
      const transcribe = async (options: Parameters<typeof context.transcribeData>[1]) =>
        (await context.transcribeData(pcm, { language: 'en', ...options }).promise).result

      await expect(context.transcribeData(pcm, { cpu_mask: '0xZZ' }).promise).rejects.toThrow(
        'Invalid cpu_mask: 0xZZ',
      )
      await expect(
        context.transcribeData(pcm, { cpu_mask: '0x1', nProcessors: 2 }).promise,
      ).rejects.toThrow('cpu_mask is not supported with nProcessors > 1')

      // As many threads as CPUs in the mask: ggml's compute threads busy-wait,
      // more of them than CPUs would take orders of magnitude longer.
      // (The mask is ignored on macOS, which has no thread affinity.)
      const twoCpus = os.cpus().length >= 2
      const maxThreads = twoCpus ? 2 : 1
      const cpu_mask = twoCpus ? '0x3' : '0x1'
      const expected = await transcribe({ maxThreads })
      expect(await transcribe({ maxThreads, cpu_mask })).toBe(expected)
      expect(await transcribe({ maxThreads, cpu_mask, cpu_strict: true })).toBe(expected)
      expect(await transcribe({ maxThreads: 1, cpu_mask: '1' })).toBe(expected)
      // Jobs without a mask are not affected by the ones before
      expect(await transcribe({ maxThreads })).toBe(expected)

      await context.release()
    },
    TEST_TIMEOUT,
  )
})
