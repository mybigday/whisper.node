#pragma once

// Whisper transcription helpers that depend on neither N-API nor Emscripten:
// shared by the Node addon (common.cpp, WhisperContext.cpp) and the browser
// WASM build (wasm/emscripten.cpp), so both give the same options and results.

#include <cstdint>
#include <string>
#include <vector>

#include "whisper.h"

namespace whisper_utils {

// A text token of a Whisper result. Times in ms, -1 when not computed.
struct TokenData {
    int id = 0;
    std::string text;
    float p = 0.0f;
    float plog = 0.0f;
    int64_t t0 = -1;
    int64_t t1 = -1;
    int64_t tDtw = -1;
};

// Times in ms
struct SegmentData {
    std::string text;
    int64_t t0 = 0;
    int64_t t1 = 0;
    float noSpeechProb = 0.0f;
    float avgLogprob = 0.0f;
    bool hasTokens = false;
    std::vector<TokenData> tokens;
};

struct TranscribeResultData {
    // Empty when whisper_full did not run (no audio, or stopped before it)
    std::string language;
    // Probability of the auto-detected language, < 0 if it was not detected
    float languageProb = -1.0f;
    std::string result;
    std::vector<SegmentData> segments;
    bool isAborted = false;
};

// False for a dtwAheadsPreset that whisper.cpp does not have. An empty preset turns DTW off.
bool applyDtwParams(whisper_context_params& params, const std::string& preset, int nTop);

// audioCtx given as a number: a non-negative integer (0 = model default).
// False, with audioCtx untouched, for anything else.
bool audioCtxFromNumber(double number, int& audioCtx);
// Error message for an audioCtx that is neither such a number nor 'auto'
extern const char* const kInvalidAudioCtx;

// Whisper encoder audio context fitted to the input length, for audioCtx: 'auto'
int fitAudioCtx(int64_t nSamples, int maxAudioCtx);
// Samples whisper_full actually encodes, after the offset / duration options
int64_t effectiveAudioSamples(int64_t nSamples, int offsetMs, int durationMs);

// Segments `start`.. of the last whisper_full call, their texts appended to resultText.
// Reads the context: call it on the thread that runs whisper_full.
std::vector<SegmentData> readSegments(
    whisper_context* ctx,
    int start,
    bool tdrzEnable,
    bool includeTokens,
    std::string* resultText = nullptr);
TranscribeResultData readTranscribeResult(whisper_context* ctx, bool tdrzEnable, bool includeTokens, bool aborted);

} // namespace whisper_utils
