#pragma once

// Chinook host-RAM admission and the typed context_over_budget error (CPU only: no device, no llama/ggml header).
//
// Host RAM: the optional features that pin or hold host memory (--fnfl-host-embd, CPU vision's projector, the
// DFlash2 selector, the pinned staging buffers) are checked against /proc/meminfo's MemAvailable less a reserve
// (CHINOOK_HOST_RESERVE_MIB, default 1536) before the load, so a tight host refuses them with a clear line instead of
// the kernel's OOM killer taking the server mid-load. CHINOOK_HOST_ADMIT=0 turns the check off.
//
// context_over_budget: one line both a person and a coding agent can read, with the exact token numbers:
//   context_over_budget: prompt_tokens=P max_context_tokens=M excess_tokens=E active_slots=S engine=NAME
//   (compact prompt or raise -c)

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace fn::admission {

// MemAvailable from /proc/meminfo in MiB (kernels without it: MemFree + Cached); -1 when unreadable
inline int64_t read_host_mem_available_mib() {
    FILE * f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return -1;
    }
    int64_t avail_kib = -1, free_kib = -1, cached_kib = -1;
    char    line[256];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        long long v = 0;
        if (std::sscanf(line, "MemAvailable: %lld kB", &v) == 1) {
            avail_kib = int64_t(v);
        } else if (std::sscanf(line, "MemFree: %lld kB", &v) == 1) {
            free_kib = int64_t(v);
        } else if (std::sscanf(line, "Cached: %lld kB", &v) == 1) {
            cached_kib = int64_t(v);
        }
    }
    std::fclose(f);
    if (avail_kib >= 0) {
        return avail_kib / 1024;
    }
    if (free_kib >= 0) {
        return (free_kib + (cached_kib > 0 ? cached_kib : 0)) / 1024;
    }
    return -1;
}

// CHINOOK_HOST_RESERVE_MIB: the host RAM kept free for the OS, the shell and the page cache (default 1536 MiB)
inline int64_t host_reserve_mib() {
    constexpr int64_t def = 1536;
    const char *      e   = std::getenv("CHINOOK_HOST_RESERVE_MIB");
    if (e == nullptr || *e == '\0') {
        return def;
    }
    char *          end = nullptr;
    const long long v   = std::strtoll(e, &end, 10);
    return (end != nullptr && *end == '\0' && v >= 0) ? int64_t(v) : def;
}

// false only for CHINOOK_HOST_ADMIT=0
inline bool host_admit_enabled() {
    const char * e = std::getenv("CHINOOK_HOST_ADMIT");
    return e == nullptr || std::strcmp(e, "0") != 0;
}

// the check on a known MemAvailable (avail_mib < 0: unknown, admitted). True when avail - reserve >= requested, or
// the check is off; msg: the reason line either way (empty when nothing was checked)
inline bool check_host_budget_with(int64_t avail_mib, int64_t requested_mib, const char * purpose, std::string & msg) {
    msg.clear();
    if (requested_mib <= 0 || !host_admit_enabled() || avail_mib < 0) {
        return true;
    }
    const int64_t reserve = host_reserve_mib();
    const int64_t room    = avail_mib - reserve;
    char          buf[384];
    std::snprintf(buf, sizeof(buf),
                  "host RAM %s: %s needs %" PRId64 " MiB, host has %" PRId64 " MiB available - %" PRId64
                  " MiB reserve = %" PRId64 " MiB (CHINOOK_HOST_RESERVE_MIB; CHINOOK_HOST_ADMIT=0 skips the check)",
                  room >= requested_mib ? "ok" : "over budget", purpose != nullptr ? purpose : "request", requested_mib,
                  avail_mib, reserve, room);
    msg = buf;
    return room >= requested_mib;
}

// the check on /proc/meminfo now; avail_mib: what it read (-1: unreadable, admitted)
inline bool check_host_budget(int64_t requested_mib, const char * purpose, int64_t & avail_mib, std::string & msg) {
    avail_mib = read_host_mem_available_mib();
    return check_host_budget_with(avail_mib, requested_mib, purpose, msg);
}

// the typed error's text (machine-parseable key=value pairs, then the hint)
inline std::string format_context_over_budget(int32_t prompt_tokens, int32_t max_context_tokens, int32_t active_slots,
                                              const char * engine_name) {
    const int32_t excess = prompt_tokens > max_context_tokens ? prompt_tokens - max_context_tokens : 0;
    char          buf[320];
    std::snprintf(buf, sizeof(buf),
                  "context_over_budget: prompt_tokens=%d max_context_tokens=%d excess_tokens=%d active_slots=%d "
                  "engine=%s (compact prompt or raise -c)",
                  prompt_tokens, max_context_tokens, excess, active_slots,
                  engine_name != nullptr && *engine_name != '\0' ? engine_name : "unknown");
    return buf;
}

// true when err already carries the typed error
inline bool is_context_over_budget(const std::string & err) {
    return err.find("context_over_budget:") != std::string::npos;
}

} // namespace fn::admission
