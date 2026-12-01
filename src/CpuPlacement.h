#pragma once

#include <memory>
#include <string>

#include "ggml.h"

// Placement of a job's ggml CPU compute threads (cpu_mask / cpu_strict).
struct CpuParams {
    bool mask[GGML_MAX_N_THREADS] = {};
    bool strict = false;  // one compute thread per CPU of the mask, in order

    // At least one CPU set
    bool hasMask() const {
        for (bool set : mask) {
            if (set) {
                return true;
            }
        }
        return false;
    }
};

// cpu_mask as in llama.node / whisper.rn (llama.cpp common's parse_cpu_mask): a
// hex mask with an optional 0x prefix, bit N = CPU N ("0xfc": CPUs 2-7, "C0":
// CPUs 6 and 7). Bits are OR-ed into boolmask. Returns false for invalid input.
bool parseCpuMask(const std::string& mask, bool (&boolmask)[GGML_MAX_N_THREADS]);

// The ggml threadpool of one whisper_full* call, placed on a cpu mask: pass
// get() as whisper_full_params.threadpool. Without a mask there is no pool
// (get() returns nullptr) and ggml keeps creating its own pool per graph.
//
// Create and destroy it on the thread that runs whisper_full*: ggml pins that
// thread too (it is worker 0), and the destructor gives it its affinity back,
// since job threads are reused for jobs that have no mask.
//
// Linux and Windows only: ggml has no thread affinity on Apple platforms, so a
// pool would change nothing there but the thread lifetime.
class JobThreadpool {
public:
    JobThreadpool(const CpuParams& cpu, int nThreads);
    ~JobThreadpool();

    JobThreadpool(const JobThreadpool&) = delete;
    JobThreadpool& operator=(const JobThreadpool&) = delete;

    ggml_threadpool_t get() const { return threadpool_; }

private:
    struct SavedAffinity;  // the platform's cpu set

    ggml_threadpool_t threadpool_ = nullptr;
    // The job thread's affinity before the job
    std::unique_ptr<SavedAffinity> saved_;
};
