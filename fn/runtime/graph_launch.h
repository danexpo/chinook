#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

namespace fn::runtime {

// Under compute-sanitizer or launch-blocking env vars, a multi-node cudaGraphLaunch can block the calling
// host thread until earlier nodes in the graph drain. On 2-GPU TP, card 0's graph polls card 1 over peer
// memory, so sequential launches on one host thread deadlock before card 1's graph is submitted. Detect
// blocking launch environments once and launch both cards concurrently from two host threads when active;
// normal production launches stay single-threaded with zero thread overhead.
inline bool parallel_graph_launch_needed() {
    static const bool needed = []() -> bool {
        auto env_on = [](const char * name) -> bool {
            const char * v = std::getenv(name);
            return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
        };
        if (env_on("FNFL_PARALLEL_GRAPH_LAUNCH") || env_on("CUDA_LAUNCH_BLOCKING") ||
            env_on("HIP_LAUNCH_BLOCKING")) {
            return true;
        }
#ifdef __linux__
        std::ifstream maps("/proc/self/maps");
        std::string   line;
        while (std::getline(maps, line)) {
            if (line.find("compute-sanitizer") != std::string::npos ||
                line.find("libsanitizer-public") != std::string::npos) {
                return true;
            }
        }
#endif
        return false;
    }();
    return needed;
}

// Launch 1 or 2 card graphs (n_cards == 1 for single-device mode, n_cards == 2 for 2-GPU TP).
// Each card sets its device, optionally records ev_before[c], launches exec[c] (if non-null) on st[c],
// and optionally records ev_after[c]. ok_card[c] is set true iff card c succeeded.
inline bool launch_graph_pair(int32_t       n_cards,
                              const int32_t dev[2],
                              void * const  exec[2],
                              void * const  st[2],
                              void * const  ev_before[2],
                              void * const  ev_after[2],
                              const char *  what,
                              bool          ok_card[2],
                              std::string & err) {
    ok_card[0] = false;
    ok_card[1] = false;
    auto run_card = [&](int32_t c, std::string & cerr) -> bool {
        cudaError_t e = cudaSetDevice(dev[c]);
        if (e != cudaSuccess) {
            cerr = std::string("cudaSetDevice: ") + cudaGetErrorString(e);
            return false;
        }
        cudaStream_t s = static_cast<cudaStream_t>(st[c]);
        if (ev_before != nullptr && ev_before[c] != nullptr) {
            e = cudaEventRecord(static_cast<cudaEvent_t>(ev_before[c]), s);
            if (e != cudaSuccess) {
                cerr = std::string("event: ") + cudaGetErrorString(e);
                return false;
            }
        }
        if (exec[c] != nullptr) {
            e = cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec[c]), s);
            if (e != cudaSuccess) {
                cerr = std::string(what) + ": " + cudaGetErrorString(e);
                return false;
            }
        }
        if (ev_after != nullptr && ev_after[c] != nullptr) {
            e = cudaEventRecord(static_cast<cudaEvent_t>(ev_after[c]), s);
            if (e != cudaSuccess) {
                cerr = std::string("event: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    };

    if (n_cards == 2 && exec[0] != nullptr && exec[1] != nullptr && parallel_graph_launch_needed()) {
        std::string err0, err1;
        std::thread t1([&]() { ok_card[1] = run_card(1, err1); });
        ok_card[0] = run_card(0, err0);
        t1.join();
        if (ok_card[0] && ok_card[1]) {
            return true;
        }
        err = !ok_card[0] ? err0 : err1;
        return false;
    }

    for (int32_t c = 0; c < n_cards; ++c) {
        std::string cerr;
        ok_card[c] = run_card(c, cerr);
        if (!ok_card[c]) {
            err = cerr;
            return false;
        }
    }
    return true;
}

} // namespace fn::runtime
