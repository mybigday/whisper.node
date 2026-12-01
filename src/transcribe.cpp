#include "transcribe.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <utility>

namespace whisper_utils {

bool applyDtwParams(whisper_context_params& params, const std::string& preset, int nTop) {
    static const std::pair<const char*, whisper_alignment_heads_preset> kPresets[] = {
        {"tiny.en", WHISPER_AHEADS_TINY_EN},
        {"tiny", WHISPER_AHEADS_TINY},
        {"base.en", WHISPER_AHEADS_BASE_EN},
        {"base", WHISPER_AHEADS_BASE},
        {"small.en", WHISPER_AHEADS_SMALL_EN},
        {"small", WHISPER_AHEADS_SMALL},
        {"medium.en", WHISPER_AHEADS_MEDIUM_EN},
        {"medium", WHISPER_AHEADS_MEDIUM},
        {"large-v1", WHISPER_AHEADS_LARGE_V1},
        {"large-v2", WHISPER_AHEADS_LARGE_V2},
        {"large-v3", WHISPER_AHEADS_LARGE_V3},
        {"large-v3-turbo", WHISPER_AHEADS_LARGE_V3_TURBO},
        {"n-top-most", WHISPER_AHEADS_N_TOP_MOST},
    };
    params.dtw_token_timestamps = false;
    if (preset.empty()) {
        return true;
    }
    for (const auto& item : kPresets) {
        if (preset == item.first) {
            params.dtw_token_timestamps = true;
            params.dtw_aheads_preset = item.second;
            // An unset count means all text layers (resolved by whisper.cpp)
            if (item.second == WHISPER_AHEADS_N_TOP_MOST && nTop > 0) {
                params.dtw_n_top = nTop;
            }
            return true;
        }
    }
    return false;
}

const char* const kInvalidAudioCtx = "audioCtx must be a non-negative integer or 'auto'";

bool audioCtxFromNumber(double number, int& audioCtx) {
    if (std::isfinite(number) && number >= 0 && number <= INT_MAX && std::floor(number) == number) {
        audioCtx = static_cast<int>(number);
        return true;
    }
    return false;
}

// One encoder position covers 20 ms (two 10 ms mel frames) = 320 samples at
// 16 kHz. The fitted context adds ~2 s (100 positions) of headroom, is aligned
// to 64, never goes below 256 and never exceeds maxAudioCtx (the model's
// n_audio_ctx, 1500 for the stock 30 s window). Same as whisper.rn.
int fitAudioCtx(int64_t nSamples, int maxAudioCtx) {
    const int64_t samples = std::max<int64_t>(0, nSamples);
    const int64_t frames = (samples + 319) / 320;
    const int64_t padded = ((frames + 100 + 63) / 64) * 64;
    const int64_t fitted = std::max<int64_t>(256, padded);
    return static_cast<int>(std::min<int64_t>(maxAudioCtx, fitted));
}

int64_t effectiveAudioSamples(int64_t nSamples, int offsetMs, int durationMs) {
    constexpr int64_t kSampleRate = WHISPER_SAMPLE_RATE;
    int64_t samples = nSamples - std::max<int64_t>(0, offsetMs) * kSampleRate / 1000;
    if (durationMs > 0) {
        samples = std::min<int64_t>(samples, int64_t(durationMs) * kSampleRate / 1000);
    }
    return std::max<int64_t>(0, samples);
}

// Bytes of the longest prefix of `text` that ends on a character boundary: a
// trailing UTF-8 sequence that is not complete yet is left out.
static size_t completeUtf8Length(const std::string& text) {
    const size_t size = text.size();
    // A sequence is at most 4 bytes: look back for the last lead byte
    for (size_t back = 1; back <= 4 && back <= size; ++back) {
        const unsigned char c = static_cast<unsigned char>(text[size - back]);
        if ((c & 0xC0) == 0x80) {
            continue; // continuation byte
        }
        const size_t length = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        return back >= length ? size : size - back;
    }
    return size;
}

// whisper.cpp times are in 10 ms units, -1 when not computed
static int64_t tokenTimeMs(int64_t time) {
    return time >= 0 ? time * 10 : -1;
}

std::vector<SegmentData> readSegments(
    whisper_context* ctx,
    int start,
    bool tdrzEnable,
    bool includeTokens,
    std::string* resultText) {
    const whisper_token eot = whisper_token_eot(ctx);
    const int count = whisper_full_n_segments(ctx);
    std::vector<SegmentData> segments;
    if (count <= start) {
        return segments;
    }

    segments.reserve(static_cast<size_t>(count - start));
    for (int index = start; index < count; ++index) {
        const char* segmentText = whisper_full_get_segment_text(ctx, index);
        SegmentData segment;
        segment.text = segmentText ? segmentText : "";
        if (tdrzEnable && whisper_full_get_segment_speaker_turn_next(ctx, index)) {
            segment.text += " [SPEAKER_TURN]";
        }
        if (resultText) {
            resultText->append(segment.text);
        }
        segment.t0 = whisper_full_get_segment_t0(ctx, index) * 10;
        segment.t1 = whisper_full_get_segment_t1(ctx, index) * 10;
        segment.noSpeechProb = whisper_full_get_segment_no_speech_prob(ctx, index);
        segment.hasTokens = includeTokens;

        // Text tokens only: special and timestamp tokens (id >= eot) are skipped
        double plogSum = 0.0;
        int textTokens = 0;
        // A token can end inside a multi-byte character (common for CJK): its
        // incomplete bytes move to the next token, so every token text is a
        // valid string and the texts still add up to the segment's
        std::string pendingBytes;
        const int nTokens = whisper_full_n_tokens(ctx, index);
        for (int t = 0; t < nTokens; ++t) {
            const whisper_token_data data = whisper_full_get_token_data(ctx, index, t);
            if (data.id >= eot) {
                continue;
            }
            plogSum += data.plog;
            textTokens += 1;
            if (includeTokens) {
                const char* tokenText = whisper_full_get_token_text(ctx, index, t);
                pendingBytes += tokenText ? tokenText : "";
                const size_t complete = completeUtf8Length(pendingBytes);
                TokenData token;
                token.id = data.id;
                token.text = pendingBytes.substr(0, complete);
                token.p = data.p;
                token.plog = data.plog;
                token.t0 = tokenTimeMs(data.t0);
                token.t1 = tokenTimeMs(data.t1);
                token.tDtw = tokenTimeMs(data.t_dtw);
                pendingBytes.erase(0, complete);
                segment.tokens.push_back(std::move(token));
            }
        }
        // A segment cut inside a character (maxTokens, maxLen)
        if (!pendingBytes.empty() && !segment.tokens.empty()) {
            segment.tokens.back().text += pendingBytes;
        }
        segment.avgLogprob = textTokens > 0 ? static_cast<float>(plogSum / textTokens) : 0.0f;
        segments.push_back(std::move(segment));
    }

    return segments;
}

TranscribeResultData readTranscribeResult(whisper_context* ctx, bool tdrzEnable, bool includeTokens, bool aborted) {
    TranscribeResultData result;
    result.isAborted = aborted;
    // For an aborted job: the segments decoded so far
    result.segments = readSegments(ctx, 0, tdrzEnable, includeTokens, &result.result);
    const char* language = whisper_lang_str(whisper_full_lang_id(ctx));
    result.language = language ? language : "";
    result.languageProb = whisper_full_lang_prob(ctx);
    return result;
}

} // namespace whisper_utils
