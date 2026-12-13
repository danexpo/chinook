// Standalone CLI wrapper for fnfl_qsa_bench (works on both HIP and CUDA without legacy PTX bench files).
// Usage:
//   fnfl-qsa-bench [DEVICE] [--cert | --dump-file PATH | all | acceptance] [FIXTURE]

#include "fn/kernels/qsa/qsa_bench.h"

#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char ** argv) {
    int device = 0;
    std::string mode = "all";
    std::string fixture;
    bool mode_set = false;
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cert") == 0) {
            if (mode != "dump-file") {
                mode = "cert";
                mode_set = true;
            }
        } else if (std::strcmp(argv[i], "--dump-file") == 0 && i + 1 < argc) {
            mode = "dump-file";
            mode_set = true;
            fixture = argv[++i];
        } else if (std::strncmp(argv[i], "--dump-file=", 12) == 0) {
            mode = "dump-file";
            mode_set = true;
            fixture = argv[i] + 12;
        } else {
            if (pos == 0) {
                device = std::atoi(argv[i]);
            } else if (pos == 1 && !mode_set) {
                mode = argv[i];
                mode_set = true;
            } else if (fixture.empty()) {
                fixture = argv[i];
            }
            ++pos;
        }
    }
    return fnfl_qsa_bench(device, mode.c_str(), fixture.c_str());
}
