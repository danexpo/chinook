// CPU-only unit tests for fn::standalone_engine defaults, fn::engine_descriptor registry,
// thread-safe immutable descriptor replacement, unsupported-backend refusal, and sibling GGUF discovery.

#include "fn/runtime/engine_iface.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

class dummy_engine final : public fn::standalone_engine {
public:
    bool load(const fnfl_load_params &, fnfl_model_meta &, std::string &) override { return true; }
    fnfl_status set_sampling(int32_t, const fnfl_sampling &, std::string &) override { return FNFL_OK; }
    fnfl_status prefill(int32_t, const int32_t *, int32_t, int32_t, int32_t *, fnfl_progress, void *) override {
        return FNFL_OK;
    }
    fnfl_status step(int32_t, fnfl_step_result &) override { return FNFL_OK; }
    fnfl_status truncate(int32_t, int32_t) override { return FNFL_OK; }
    fnfl_status slot_tokens(int32_t, std::vector<int32_t> &, int32_t &) const override { return FNFL_OK; }
    fnfl_status release_slot(int32_t) override { return FNFL_OK; }
    int32_t held(int32_t) const override { return 0; }
    std::string last_error() const override { return {}; }
    bool resident_tp() const override { return true; }
    fnfl_status read_begin(int32_t, const int32_t *, int32_t, int32_t, int32_t *, std::string &) override {
        return FNFL_OK;
    }
    fnfl_read_status read_step(int32_t, int32_t) override { return FNFL_READ_DONE; }
    void read_cancel(int32_t) override {}
    bool read_info(int32_t, fnfl_read_report &) const override { return true; }
    bool pool(fnfl_pool_report &) const override { return true; }
};

struct scoped_temp_dir {
    std::filesystem::path path;

    scoped_temp_dir() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "fnfl_engine_iface_test_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char * created = ::mkdtemp(buf.data());
        if (created != nullptr) {
            path = created;
        }
    }

    ~scoped_temp_dir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
};

void test_defaults() {
    dummy_engine e;
    std::string err;
    check(e.state_size(0, err) == -1 && !err.empty(), "default state_size returns -1");
    err.clear();
    check(e.state_dump(0, nullptr, 0, err) == FNFL_NOT_BUILT && !err.empty(), "default state_dump returns NOT_BUILT");
    err.clear();
    check(e.state_adopt(0, nullptr, 0, nullptr, 0, err) == FNFL_NOT_BUILT && !err.empty(),
          "default state_adopt returns NOT_BUILT");
    check(!e.state_adoptable(0), "default state_adoptable is false");
    uint8_t fp[32] = {};
    check(!e.state_fingerprint(fp), "default state_fingerprint is false");
    check(!e.has_vision(), "default has_vision is false");
    check(e.image_token() < 0, "default image_token is negative");
    check(e.image_start_tag() == nullptr, "default image_start_tag is null");
    check(e.image_end_tag() == nullptr, "default image_end_tag is null");
    check(e.prefill_images(0, nullptr, 0, 0, nullptr, nullptr, 0, nullptr, nullptr, nullptr, err) == FNFL_OK,
          "default prefill_images with 0 images delegates to prefill");
    err.clear();
    check(e.prefill_images(0, nullptr, 0, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, err) == FNFL_BAD_REQUEST &&
              !err.empty(),
          "default prefill_images with negative count refuses");
    err.clear();
    check(e.prefill_images(0, nullptr, 0, 0, nullptr, nullptr, 1, nullptr, nullptr, nullptr, err) == FNFL_BAD_REQUEST &&
              !err.empty(),
          "default prefill_images with >0 images refuses");
    err.clear();
    check(e.read_begin_images(0, nullptr, 0, 0, nullptr, nullptr, 0, nullptr, err) == FNFL_OK,
          "default read_begin_images with 0 images delegates to read_begin");
    err.clear();
    check(e.read_begin_images(0, nullptr, 0, 0, nullptr, nullptr, -1, nullptr, err) == FNFL_BAD_REQUEST && !err.empty(),
          "default read_begin_images with negative count refuses");
    err.clear();
    check(e.read_begin_images(0, nullptr, 0, 0, nullptr, nullptr, 1, nullptr, err) == FNFL_BAD_REQUEST && !err.empty(),
          "default read_begin_images with >0 images refuses");
}

void test_registry_and_refusal() {
    fn::clear_engine_registry_for_test();
    check(fn::find_engine("alpha") == nullptr, "empty registry returns null");
    check(fn::registered_engines().empty(), "empty registry list");

    fn::engine_descriptor d1;
    d1.arch_names          = {"alpha", "alpha_loop"};
    d1.err_prefix          = "alpha";
    d1.display_name        = "Alpha";
    d1.default_spec_d_cuda = 4;
    d1.default_spec_d_hip  = 3;
    d1.create              = []() { return std::make_unique<dummy_engine>(); };
    fn::register_engine(std::move(d1));

    const auto f1 = fn::find_engine("alpha");
    const auto f2 = fn::find_engine("alpha_loop");
    check(f1 != nullptr && f1 == f2, "multi-arch descriptor maps both names to same entry");
    check(f1->default_spec_d(false) == 4 && f1->default_spec_d(true) == 3, "backend-specific default_spec_d");
    check(f1->is_available(), "descriptor with factory is available");
    std::string err;
    check(fn::check_engine_available(*f1, err), "check_engine_available passes when factory set");
    auto inst = f1->create();
    check(inst != nullptr, "factory creates standalone_engine");

    // Replacing across two previously registered descriptors cleans up stale aliases and old entries
    fn::engine_descriptor db;
    db.arch_names   = {"beta"};
    db.err_prefix   = "beta";
    db.display_name = "Beta Old";
    db.create       = []() { return std::make_unique<dummy_engine>(); };
    fn::register_engine(std::move(db));
    check(fn::registered_engines().size() == 2, "two distinct entries registered");

    fn::engine_descriptor merged;
    merged.arch_names   = {"alpha", "beta"};
    merged.err_prefix   = "alpha";
    merged.display_name = "AlphaBeta v2";
    merged.create       = []() { return std::make_unique<dummy_engine>(); };
    fn::register_engine(std::move(merged));
    check(fn::registered_engines().size() == 1, "merged replacement removes both superseded entries");
    check(fn::find_engine("alpha_loop") == nullptr, "removed alias no longer resolves");
    check(fn::find_engine("alpha")->display_name == "AlphaBeta v2", "alpha resolves to replacement");
    check(fn::find_engine("beta")->display_name == "AlphaBeta v2", "beta resolves to replacement");
    // Prior snapshot f1 stays immutable and valid
    check(f1->display_name == "Alpha", "previously acquired snapshot stays immutable");

    // Disabled/unsupported backend descriptor with explicit refusal message
    fn::engine_descriptor d2;
    d2.arch_names         = {"delta"};
    d2.err_prefix         = "delta";
    d2.display_name       = "Delta-Volta";
    d2.cuda_only          = true;
    d2.min_sm             = 70;
    d2.max_sm             = 70;
    d2.unsupported_reason = "delta: custom refusal";
    d2.create             = nullptr;
    fn::register_engine(std::move(d2));

    const auto fd = fn::find_engine("delta");
    check(fd != nullptr && !fd->is_available(), "disabled descriptor registered but unavailable");
    err.clear();
    check(!fn::check_engine_available(*fd, err) && err == "delta: custom refusal",
          "custom unsupported_reason returned verbatim");

    // Fallback synthesized refusal message when unsupported_reason is empty
    fn::engine_descriptor d3;
    d3.arch_names   = {"gamma"};
    d3.err_prefix   = "gamma";
    d3.display_name = "Gamma";
    d3.cuda_only    = true;
    d3.min_sm       = 70;
    d3.max_sm       = 70;
    fn::register_engine(std::move(d3));
    err.clear();
    check(!fn::check_engine_available(*fn::find_engine("gamma"), err) &&
              err.find("CUDA sm_70") != std::string::npos,
          "synthesized refusal mentions CUDA sm_70");

    fn::clear_engine_registry_for_test();
}

void test_concurrent_replace() {
    fn::clear_engine_registry_for_test();
    fn::engine_descriptor init;
    init.arch_names   = {"conc"};
    init.display_name = "v0";
    init.create       = []() { return std::make_unique<dummy_engine>(); };
    fn::register_engine(std::move(init));

    std::atomic<bool> stop{false};
    std::thread writer([&]() {
        for (int i = 1; i <= 200; ++i) {
            fn::engine_descriptor d;
            d.arch_names   = {"conc"};
            d.display_name = "v" + std::to_string(i);
            d.create       = []() { return std::make_unique<dummy_engine>(); };
            fn::register_engine(std::move(d));
        }
        stop.store(true);
    });
    std::thread reader([&]() {
        while (!stop.load()) {
            const auto d = fn::find_engine("conc");
            if (d != nullptr) {
                (void) d->display_name.size();
                if (d->create) {
                    auto eng = d->create();
                    (void) eng;
                }
            }
        }
    });
    writer.join();
    reader.join();
    check(fn::find_engine("conc") != nullptr, "concurrent replace keeps descriptor readable");
    fn::clear_engine_registry_for_test();
}

void test_sibling_ggufs() {
    namespace fs = std::filesystem;
    scoped_temp_dir tmp;
    check(!tmp.path.empty(), "created unique temp directory");
    if (tmp.path.empty()) {
        return;
    }
    auto touch = [&](const char * name) {
        std::ofstream f(tmp.path / name);
        f << "x";
    };
    touch("model.gguf");
    touch("MTP-Beta-Q8_0.gguf");
    touch("mtp-alpha-f16.gguf");
    touch("mtp-notgguf.bin");
    touch("other.gguf");
    std::error_code ec;
    fs::create_symlink(tmp.path / "mtp-alpha-f16.gguf", tmp.path / "mtp-alpha-link.gguf", ec);
    fs::create_symlink(tmp.path / "does-not-exist.gguf", tmp.path / "mtp-dangling.gguf", ec);

    const std::vector<std::string> res = fn::find_sibling_ggufs((tmp.path / "model.gguf").string(), "mtp-");
    check(res.size() == 3, "finds case-insensitive sibling mtp-*.gguf files and ignores dangling symlink");
    if (res.size() >= 2) {
        check(fs::path(res[0]).filename().string() == "MTP-Beta-Q8_0.gguf" &&
                  fs::path(res[1]).filename().string() == "mtp-alpha-f16.gguf",
              "sibling list is lexicographically sorted");
    }

    // Model itself and symlinks to it are excluded even with a bare relative filename
    const fs::path prev_cwd = fs::current_path(ec);
    fs::current_path(tmp.path, ec);
    const std::vector<std::string> self = fn::find_sibling_ggufs("mtp-alpha-f16.gguf", "mtp-");
    fs::current_path(prev_cwd, ec);
    check(self.size() == 1 && fs::path(self[0]).filename().string() == "MTP-Beta-Q8_0.gguf",
          "excludes bare relative model_path and symlink equivalent to model_path");
}

} // namespace

int main() {
    test_defaults();
    test_registry_and_refusal();
    test_concurrent_replace();
    test_sibling_ggufs();
    if (g_fail != 0) {
        std::fprintf(stderr, "fnfl-engine-iface-test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("fnfl-engine-iface-test: PASS\n");
    return 0;
}
