#include "CpuPlacement.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

#include "ggml-cpu.h"

#if defined(__linux__)
#include <sched.h>
#define WHISPER_NODE_THREAD_AFFINITY 1
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define WHISPER_NODE_THREAD_AFFINITY 1
#endif

// llama.cpp common's parse_cpu_mask (common/common.cpp), which llama.node and
// whisper.rn use for their cpu_mask, so the same strings mean the same CPUs.
bool parseCpuMask(const std::string& mask, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    // Discard potential 0x prefix
    size_t start_i = 0;
    if (mask.length() >= 2 && mask.substr(0, 2) == "0x") {
        start_i = 2;
    }

    size_t num_digits = mask.length() - start_i;
    num_digits = std::min<size_t>(num_digits, 128);

    size_t end_i = num_digits + start_i;

    for (size_t i = start_i, n = (num_digits * 4 - 1); i < end_i; i++, n -= 4) {
        char c = mask.at(i);
        int8_t id = c;

        if ((c >= '0' && c <= '9')) {
            id -= '0';
        } else if (c >= 'a' && c <= 'f') {
            id -= 'a' - 10;
        } else if (c >= 'A' && c <= 'F') {
            id -= 'A' - 10;
        } else {
            return false;
        }

        boolmask[n] = boolmask[n] || ((id & 8) != 0);
        boolmask[n - 1] = boolmask[n - 1] || ((id & 4) != 0);
        boolmask[n - 2] = boolmask[n - 2] || ((id & 2) != 0);
        boolmask[n - 3] = boolmask[n - 3] || ((id & 1) != 0);
    }

    return true;
}

#if defined(__linux__)

namespace {

using CpuSet = cpu_set_t;

// Affinity of the calling thread
bool getThreadAffinity(CpuSet& set) {
    CPU_ZERO(&set);
    return sched_getaffinity(0, sizeof(set), &set) == 0;
}

void setThreadAffinity(const CpuSet& set) {
    sched_setaffinity(0, sizeof(set), &set);
}

// False when the mask selects no CPU the set can hold
bool toCpuSet(const bool* mask, CpuSet& set) {
    bool any = false;
    CPU_ZERO(&set);
    for (int i = 0; i < GGML_MAX_N_THREADS && i < CPU_SETSIZE; i++) {
        if (mask[i]) {
            CPU_SET(i, &set);
            any = true;
        }
    }
    return any;
}

[[maybe_unused]] void toCpuMask(const CpuSet& set, bool* mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS && i < CPU_SETSIZE; i++) {
        mask[i] = CPU_ISSET(i, &set);
    }
}

} // namespace

#elif defined(_WIN32)

namespace {

// As ggml: the first 64 CPUs (of the thread's processor group)
using CpuSet = DWORD_PTR;
constexpr int kCpuSetBits = static_cast<int>(sizeof(CpuSet) * 8);

// Affinity of the calling thread. There is no getter: setting a mask returns
// the previous one, which is then put back.
bool getThreadAffinity(CpuSet& set) {
    DWORD_PTR processMask = 0;
    DWORD_PTR systemMask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &processMask, &systemMask) || processMask == 0) {
        return false;
    }
    set = SetThreadAffinityMask(GetCurrentThread(), processMask);
    if (set == 0) {
        return false;
    }
    SetThreadAffinityMask(GetCurrentThread(), set);
    return true;
}

void setThreadAffinity(const CpuSet& set) {
    SetThreadAffinityMask(GetCurrentThread(), set);
}

bool toCpuSet(const bool* mask, CpuSet& set) {
    set = 0;
    for (int i = 0; i < GGML_MAX_N_THREADS && i < kCpuSetBits; i++) {
        if (mask[i]) {
            set |= static_cast<CpuSet>(1) << i;
        }
    }
    return set != 0;
}

[[maybe_unused]] void toCpuMask(const CpuSet& set, bool* mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS && i < kCpuSetBits; i++) {
        mask[i] = ((set >> i) & 1) != 0;
    }
}

} // namespace

#endif

#if defined(WHISPER_NODE_THREAD_AFFINITY)

struct JobThreadpool::SavedAffinity {
    CpuSet set;
};

#if defined(WHISPER_NODE_GGML_OPENMP)
// With OpenMP, ggml places the OpenMP runtime's threads, which outlive the
// pool and keep that placement: a later job without a mask would still run on
// the CPUs of an earlier one. So once a job has used a mask, a job without one
// gets a pool on its own thread's affinity, which puts those threads back.
static std::atomic<bool> g_placedOpenMpThreads{false};
#endif

JobThreadpool::JobThreadpool(const CpuParams& cpu, int nThreads) {
    if (nThreads <= 0) {
        return;
    }

    CpuSet current{};
    const bool hasCurrent = getThreadAffinity(current);

    ggml_threadpool_params tpp = ggml_threadpool_params_default(nThreads);
    if (cpu.hasMask()) {
        std::memcpy(tpp.cpumask, cpu.mask, sizeof(tpp.cpumask));
        tpp.strict_cpu = cpu.strict;
#if defined(WHISPER_NODE_GGML_OPENMP)
        g_placedOpenMpThreads.store(true);
#endif
    } else {
#if defined(WHISPER_NODE_GGML_OPENMP)
        if (!hasCurrent || !g_placedOpenMpThreads.load()) {
            return;
        }
        toCpuMask(current, tpp.cpumask);
#else
        return;
#endif
    }

    if (hasCurrent) {
        saved_.reset(new SavedAffinity{current});
    }

    threadpool_ = ggml_threadpool_new(&tpp);
    if (threadpool_ == nullptr) {
        return;
    }

    // With cpu_strict, ggml narrows the calling thread to worker 0's single
    // CPU. whisper.cpp spawns plain std::threads from that thread (log-mel
    // workers, parallel beam sampling), which inherit its affinity on Linux and
    // would all run on one CPU. Give the calling thread the whole mask: those
    // threads then spread over it, and worker 0 stays inside the mask.
    // With OpenMP ggml only places threads inside its parallel regions, so this
    // is also what puts a job of one thread on the mask.
    CpuSet whole{};
    if (cpu.hasMask() && toCpuSet(cpu.mask, whole)) {
        setThreadAffinity(whole);
    }
}

JobThreadpool::~JobThreadpool() {
    if (threadpool_ != nullptr) {
        ggml_threadpool_free(threadpool_);
    }
    if (saved_) {
        setThreadAffinity(saved_->set);
    }
}

#else // no thread affinity on this platform

struct JobThreadpool::SavedAffinity {};

JobThreadpool::JobThreadpool(const CpuParams& /*cpu*/, int /*nThreads*/) {}

JobThreadpool::~JobThreadpool() = default;

#endif
