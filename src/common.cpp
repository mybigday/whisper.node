#include "common.hpp"
#include "whisper.h"
#include "common-whisper.h"
#include <iostream>
#include <cstdarg>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <algorithm>
#include <thread>

// Global logging state
whisper_log_callback g_log_callback = nullptr;
bool g_log_enabled = false;

// Default logging callback
void whisper_log_callback_default(const char* level, const char* text) {
    std::cout << "[whisper.node " << level << "] " << text << std::endl;
}

// Setup logging
void setup_logging() {
    if (!g_log_callback) {
        g_log_callback = whisper_log_callback_default;
    }
}

// Cleanup logging
void cleanup_logging() {
    g_log_callback = nullptr;
    g_log_enabled = false;
    whisper_log_set(nullptr, nullptr);
    parakeet_log_set(nullptr, nullptr);
    cleanup_js_log_callback();
}

// WhisperSession implementation
WhisperSession::WhisperSession(const std::string& modelPath, whisper_context* context)
    : path(modelPath), ctx(context) {
}

WhisperSession::~WhisperSession() {
    if (ctx) {
        whisper_free(ctx);
        ctx = nullptr;
    }
}

bool WhisperSession::isValid() const {
    return ctx != nullptr;
}

void WhisperSession::lock() {
    mtx.lock();
}

void WhisperSession::unlock() {
    mtx.unlock();
}

// WhisperVadSession implementation
WhisperVadSession::WhisperVadSession(const std::string& modelPath, vad_model* model)
    : path(modelPath), ctx(model) {
    if (ctx) {
        sampleRate = vad_model_sample_rate(ctx);
        hopSamples = vad_model_hop_samples(ctx);
        arch = vad_model_arch(ctx);
    }
}

WhisperVadSession::~WhisperVadSession() {
    std::lock_guard<std::mutex> lock(mtx);
    freeLocked();
}

bool WhisperVadSession::isValid() const {
    return ctx != nullptr;
}

bool WhisperVadSession::retain() {
    std::lock_guard<std::mutex> lock(stateMtx);
    if (releasing) {
        return false;
    }
    inflight++;
    return true;
}

void WhisperVadSession::releaseLocked() {
    bool freeNow = false;
    {
        std::lock_guard<std::mutex> lock(stateMtx);
        freeNow = --inflight == 0 && releasing;
    }
    if (freeNow) {
        freeLocked();
    }
}

void WhisperVadSession::requestRelease() {
    bool idle = false;
    {
        std::lock_guard<std::mutex> lock(stateMtx);
        releasing = true;
        idle = inflight == 0;
    }
    if (idle) {
        // No call holds mtx for long (at most one finishing right now)
        std::lock_guard<std::mutex> lock(mtx);
        freeLocked();
    }
}

void WhisperVadSession::freeOrphansLocked() {
    std::vector<std::shared_ptr<VadStreamState>> collected;
    {
        std::lock_guard<std::mutex> lock(orphansMtx);
        collected.swap(orphans);
    }
    for (auto& state : collected) {
        if (state->stream) {
            vad_stream_free(state->stream);
            state->stream = nullptr;
        }
        streams.erase(state);
    }
}

void WhisperVadSession::freeLocked() {
    freeOrphansLocked();
    for (auto& state : streams) {
        if (state->stream) {
            vad_stream_free(state->stream);
            state->stream = nullptr;
        }
    }
    streams.clear();
    if (ctx) {
        vad_model_free(ctx);
        ctx = nullptr;
    }
}

// ParakeetSession implementation
ParakeetSession::ParakeetSession(const std::string& modelPath, parakeet_context* context)
    : path(modelPath), ctx(context) {
}

ParakeetSession::~ParakeetSession() {
    if (ctx) {
        parakeet_free(ctx);
        ctx = nullptr;
    }
}

bool ParakeetSession::isValid() const {
    return ctx != nullptr;
}

void ParakeetSession::lock() {
    mtx.lock();
}

void ParakeetSession::unlock() {
    mtx.unlock();
}

// Utility functions
namespace whisper_utils {

std::string getString(const Napi::Value& value, const std::string& defaultValue) {
    if (value.IsString()) {
        return value.As<Napi::String>().Utf8Value();
    }
    return defaultValue;
}

int getInt(const Napi::Value& value, int defaultValue) {
    if (value.IsNumber()) {
        return value.As<Napi::Number>().Int32Value();
    }
    return defaultValue;
}

float getFloat(const Napi::Value& value, float defaultValue) {
    if (value.IsNumber()) {
        return value.As<Napi::Number>().FloatValue();
    }
    return defaultValue;
}

bool getBool(const Napi::Value& value, bool defaultValue) {
    if (value.IsBoolean()) {
        return value.As<Napi::Boolean>().Value();
    }
    return defaultValue;
}

void TranscribeConfig::bindStrings() {
    if (!language.empty()) {
        params.language = language.c_str();
    }
    if (!prompt.empty()) {
        params.initial_prompt = prompt.c_str();
    }
}

// audioCtx: a non-negative integer (0 = model default) or 'auto'
static void parseAudioCtx(const Napi::Value& value, TranscribeConfig& config) {
    if (value.IsUndefined() || value.IsNull()) {
        return;
    }
    if (value.IsString() && value.As<Napi::String>().Utf8Value() == "auto") {
        config.audioCtxAuto = true;
        return;
    }
    if (value.IsNumber() && audioCtxFromNumber(value.As<Napi::Number>().DoubleValue(), config.params.audio_ctx)) {
        return;
    }
    throw std::invalid_argument(kInvalidAudioCtx);
}

TranscribeConfig createTranscribeConfig(const Napi::Object& options) {
    TranscribeConfig config;
    whisper_full_params& params = config.params;
    params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    const int hardware = static_cast<int>(std::thread::hardware_concurrency());
    params.n_threads = std::max(1, std::min(8, hardware == 0 ? 1 : hardware));

    auto propNames = options.GetPropertyNames();
    for (uint32_t i = 0; i < propNames.Length(); i++) {
        auto key = propNames.Get(i).As<Napi::String>().Utf8Value();
        auto value = options.Get(key);

        if (key == "translate" && value.IsBoolean()) {
            params.translate = value.As<Napi::Boolean>().Value();
        } else if (key == "maxThreads" && value.IsNumber()) {
            params.n_threads = value.As<Napi::Number>().Int32Value();
        } else if (key == "nProcessors" && value.IsNumber()) {
            config.nProcessors = std::max(1, value.As<Napi::Number>().Int32Value());
        } else if (key == "maxContext" && value.IsNumber()) {
            params.n_max_text_ctx = value.As<Napi::Number>().Int32Value();
        } else if (key == "maxLen" && value.IsNumber()) {
            params.max_len = value.As<Napi::Number>().Int32Value();
        } else if (key == "maxTokens" && value.IsNumber()) {
            params.max_tokens = std::max(0, value.As<Napi::Number>().Int32Value());
        } else if (key == "singleSegment" && value.IsBoolean()) {
            params.single_segment = value.As<Napi::Boolean>().Value();
        } else if (key == "tokenTimestamps" && value.IsBoolean()) {
            params.token_timestamps = value.As<Napi::Boolean>().Value();
        } else if (key == "includeTokens" && value.IsBoolean()) {
            config.includeTokens = value.As<Napi::Boolean>().Value();
        } else if (key == "tdrzEnable" && value.IsBoolean()) {
            params.tdrz_enable = value.As<Napi::Boolean>().Value();
        } else if (key == "wordThold" && value.IsNumber()) {
            params.thold_pt = value.As<Napi::Number>().FloatValue();
        } else if (key == "offset" && value.IsNumber()) {
            params.offset_ms = value.As<Napi::Number>().Int32Value();
        } else if (key == "duration" && value.IsNumber()) {
            params.duration_ms = value.As<Napi::Number>().Int32Value();
        } else if (key == "audioCtx") {
            parseAudioCtx(value, config);
        } else if (key == "temperature" && value.IsNumber()) {
            params.temperature = value.As<Napi::Number>().FloatValue();
        } else if (key == "temperatureInc" && value.IsNumber()) {
            params.temperature_inc = value.As<Napi::Number>().FloatValue();
        } else if (key == "beamSize" && value.IsNumber()) {
            params.beam_search.beam_size = value.As<Napi::Number>().Int32Value();
            // whisper.cpp only consults beam_size under WHISPER_SAMPLING_BEAM_SEARCH; the
            // default strategy is GREEDY, so without this the option had no effect.
            if (params.beam_search.beam_size > 1) {
                params.strategy = WHISPER_SAMPLING_BEAM_SEARCH;
            }
        } else if (key == "bestOf" && value.IsNumber()) {
            params.greedy.best_of = value.As<Napi::Number>().Int32Value();
        } else if (key == "noSpeechThold" && value.IsNumber()) {
            params.no_speech_thold = value.As<Napi::Number>().FloatValue();
        } else if (key == "logprobThold" && value.IsNumber()) {
            params.logprob_thold = value.As<Napi::Number>().FloatValue();
        } else if (key == "entropyThold" && value.IsNumber()) {
            params.entropy_thold = value.As<Napi::Number>().FloatValue();
        } else if (key == "suppressBlank" && value.IsBoolean()) {
            params.suppress_blank = value.As<Napi::Boolean>().Value();
        } else if (key == "suppressNst" && value.IsBoolean()) {
            params.suppress_nst = value.As<Napi::Boolean>().Value();
        } else if (key == "language" && value.IsString()) {
            config.language = value.As<Napi::String>().Utf8Value();
        } else if (key == "prompt" && value.IsString()) {
            config.prompt = value.As<Napi::String>().Utf8Value();
        } else if (key == "cpu_mask" && value.IsString()) {
            // Same option names and mask syntax as llama.node. Only parsed here:
            // the threadpool is created on the job thread, which ggml pins too.
            const std::string cpuMask = value.As<Napi::String>().Utf8Value();
            if (!parseCpuMask(cpuMask, config.cpu.mask)) {
                throw std::invalid_argument("Invalid cpu_mask: " + cpuMask);
            }
        } else if (key == "cpu_strict" && value.IsBoolean()) {
            config.cpu.strict = value.As<Napi::Boolean>().Value();
        }
    }

    if (config.cpu.hasMask() && config.nProcessors > 1) {
        // Only the calling thread's chunk could use the pool; the other
        // processors' threads would inherit its pinning instead.
        throw std::invalid_argument("cpu_mask is not supported with nProcessors > 1");
    }

    return config;
}

vad_segment_params createVadParamsFromOptions(const Napi::Object& options) {
    vad_segment_params params = vad_segment_default_params();

    auto propNames = options.GetPropertyNames();
    for (uint32_t i = 0; i < propNames.Length(); i++) {
        auto key = propNames.Get(i).As<Napi::String>().Utf8Value();
        auto value = options.Get(key);

        if (key == "threshold" && value.IsNumber()) {
            params.threshold = value.As<Napi::Number>().FloatValue();
        } else if (key == "negThreshold" && value.IsNumber()) {
            params.neg_threshold = value.As<Napi::Number>().FloatValue();
        } else if (key == "minSpeechDurationMs" && value.IsNumber()) {
            params.min_speech_ms = value.As<Napi::Number>().Int32Value();
        } else if (key == "minSilenceDurationMs" && value.IsNumber()) {
            params.min_silence_ms = value.As<Napi::Number>().Int32Value();
        } else if (key == "maxSpeechDurationS" && value.IsNumber()) {
            params.max_speech_s = value.As<Napi::Number>().FloatValue();
        } else if (key == "speechPadMs" && value.IsNumber()) {
            params.speech_pad_ms = value.As<Napi::Number>().Int32Value();
        }
        // samplesOverlap (whisper.cpp's windowed VAD) has no counterpart: vad.cpp
        // streams the whole buffer with exact Silero state, nothing overlaps.
    }

    return params;
}

parakeet_full_params createParakeetParamsFromOptions(const Napi::Object& options) {
    parakeet_full_params params = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY);
    const int hardware = static_cast<int>(std::thread::hardware_concurrency());
    params.n_threads = std::max(1, std::min(8, hardware == 0 ? 1 : hardware));
    params.no_context = true;

    auto propNames = options.GetPropertyNames();
    for (uint32_t i = 0; i < propNames.Length(); i++) {
        auto key = propNames.Get(i).As<Napi::String>().Utf8Value();
        auto value = options.Get(key);

        if (key == "maxThreads" && value.IsNumber()) {
            int nThreads = value.As<Napi::Number>().Int32Value();
            if (nThreads > 0) {
                params.n_threads = nThreads;
            }
        } else if (key == "audioCtx" && value.IsNumber()) {
            params.audio_ctx = value.As<Napi::Number>().Int32Value();
        }
    }

    return params;
}

// Texts are raw token bytes and may hold malformed UTF-8 (a segment cut inside
// a character): V8 replaces it with U+FFFD when it creates the string.
Napi::Array createSegmentsArray(Napi::Env env, const std::vector<SegmentData>& segments) {
    auto array = Napi::Array::New(env, segments.size());
    for (size_t i = 0; i < segments.size(); i++) {
        const SegmentData& segment = segments[i];
        auto item = Napi::Object::New(env);
        item.Set("text", Napi::String::New(env, segment.text));
        item.Set("t0", Napi::Number::New(env, static_cast<double>(segment.t0)));
        item.Set("t1", Napi::Number::New(env, static_cast<double>(segment.t1)));
        item.Set("noSpeechProb", Napi::Number::New(env, segment.noSpeechProb));
        item.Set("avgLogprob", Napi::Number::New(env, segment.avgLogprob));
        if (segment.hasTokens) {
            auto tokens = Napi::Array::New(env, segment.tokens.size());
            for (size_t t = 0; t < segment.tokens.size(); t++) {
                const TokenData& token = segment.tokens[t];
                auto tokenItem = Napi::Object::New(env);
                tokenItem.Set("id", Napi::Number::New(env, token.id));
                tokenItem.Set("text", Napi::String::New(env, token.text));
                tokenItem.Set("p", Napi::Number::New(env, token.p));
                tokenItem.Set("plog", Napi::Number::New(env, token.plog));
                tokenItem.Set("t0", Napi::Number::New(env, static_cast<double>(token.t0)));
                tokenItem.Set("t1", Napi::Number::New(env, static_cast<double>(token.t1)));
                tokenItem.Set("tDtw", Napi::Number::New(env, static_cast<double>(token.tDtw)));
                tokens.Set(static_cast<uint32_t>(t), tokenItem);
            }
            item.Set("tokens", tokens);
        }
        array.Set(static_cast<uint32_t>(i), item);
    }
    return array;
}

Napi::Object createTranscribeResult(Napi::Env env, const TranscribeResultData& data) {
    auto result = Napi::Object::New(env);
    result.Set("result", Napi::String::New(env, data.result));
    result.Set("isAborted", data.isAborted);
    if (!data.language.empty()) {
        result.Set("language", data.language);
    }
    if (data.languageProb >= 0.0f) {
        result.Set("languageProb", Napi::Number::New(env, data.languageProb));
    }
    result.Set("segments", createSegmentsArray(env, data.segments));
    return result;
}

Napi::Object createParakeetTranscribeResult(Napi::Env env, parakeet_context* ctx, bool aborted) {
    auto result = Napi::Object::New(env);
    result.Set("isAborted", aborted);
    result.Set("language", "");

    std::string text;
    auto segments = Napi::Array::New(env);
    if (ctx) {
        int n_segments = parakeet_full_n_segments(ctx);
        for (int i = 0; i < n_segments; i++) {
            const char* segment_text = parakeet_full_get_segment_text(ctx, i);
            std::string segment = segment_text ? segment_text : "";
            text += segment;

            auto segmentObj = Napi::Object::New(env);
            segmentObj.Set("text", segment);
            segmentObj.Set("t0", Napi::Number::New(env, static_cast<double>(parakeet_full_get_segment_t0(ctx, i) * 10))); // Convert to milliseconds
            segmentObj.Set("t1", Napi::Number::New(env, static_cast<double>(parakeet_full_get_segment_t1(ctx, i) * 10))); // Convert to milliseconds
            segments.Set(i, segmentObj);
        }
    }
    result.Set("result", text);
    result.Set("segments", segments);

    return result;
}

// Signed 16-bit PCM bytes to float samples. The bytes may sit at any offset
// (a view into a larger buffer), so samples are not read through an int16_t*.
static std::vector<float> pcm16ToFloat(const uint8_t* data, size_t size) {
    if (size % 2 != 0) {
        throw std::runtime_error("Audio buffer size must be even for 16-bit PCM");
    }

    const size_t numSamples = size / 2;
    std::vector<float> audioData(numSamples);
    for (size_t i = 0; i < numSamples; i++) {
        int16_t sample;
        std::memcpy(&sample, data + i * 2, sizeof(sample));
        audioData[i] = static_cast<float>(sample) / 32768.0f;
    }

    return audioData;
}

bool readAudioData(const Napi::Value& value, std::vector<float>& samples) {
    if (value.IsArrayBuffer()) {
        auto buffer = value.As<Napi::ArrayBuffer>();
        samples = pcm16ToFloat(static_cast<const uint8_t*>(buffer.Data()), buffer.ByteLength());
        return true;
    }
    if (!value.IsTypedArray()) {
        return false;
    }

    napi_typedarray_type type;
    size_t length = 0;  // elements
    void* data = nullptr;  // start of the view, whatever buffer backs it
    if (napi_get_typedarray_info(value.Env(), value, &type, &length, &data, nullptr, nullptr) != napi_ok) {
        return false;
    }
    switch (type) {
        case napi_float32_array:
            samples.resize(length);
            if (length > 0) {
                std::memcpy(samples.data(), data, length * sizeof(float));
            }
            return true;
        case napi_uint8_array:
            samples = pcm16ToFloat(static_cast<const uint8_t*>(data), length);
            return true;
        case napi_int16_array:
            samples = pcm16ToFloat(static_cast<const uint8_t*>(data), length * sizeof(int16_t));
            return true;
        default:
            return false;
    }
}

std::vector<float> loadAudioFile(const std::string& filePath) {
    std::vector<float> pcmf32;
    std::vector<std::vector<float>> pcmf32s;
    
    bool success = read_audio_data(filePath, pcmf32, pcmf32s, false);
    if (!success) {
        throw std::runtime_error("Failed to load audio file: " + filePath);
    }
    
    return pcmf32;
}

} // namespace whisper_utils
