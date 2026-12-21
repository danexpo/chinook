#include "fn/runtime/engine_iface.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <unordered_map>

namespace fn {
namespace {

struct engine_registry_state {
    std::mutex                                          mu;
    std::vector<std::unique_ptr<engine_descriptor>>     entries;
    std::unordered_map<std::string, engine_descriptor *> by_arch;
};

engine_registry_state & registry() {
    static engine_registry_state state;
    return state;
}

} // namespace

void register_engine(engine_descriptor desc) {
    if (desc.arch_names.empty()) {
        return;
    }
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);

    // If any arch is already registered, update the existing entry in place so repeated
    // registration calls stay idempotent and keep stable pointers.
    engine_descriptor * existing = nullptr;
    for (const std::string & a : desc.arch_names) {
        const auto it = reg.by_arch.find(a);
        if (it != reg.by_arch.end()) {
            existing = it->second;
            break;
        }
    }
    if (existing != nullptr) {
        *existing = std::move(desc);
        for (const std::string & a : existing->arch_names) {
            reg.by_arch[a] = existing;
        }
        return;
    }

    auto owned = std::make_unique<engine_descriptor>(std::move(desc));
    engine_descriptor * raw = owned.get();
    for (const std::string & a : raw->arch_names) {
        reg.by_arch[a] = raw;
    }
    reg.entries.push_back(std::move(owned));
}

const engine_descriptor * find_engine(const std::string & arch) {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    const auto it = reg.by_arch.find(arch);
    return it != reg.by_arch.end() ? it->second : nullptr;
}

std::vector<const engine_descriptor *> registered_engines() {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    std::vector<const engine_descriptor *> out;
    out.reserve(reg.entries.size());
    for (const auto & e : reg.entries) {
        out.push_back(e.get());
    }
    return out;
}

bool check_engine_available(const engine_descriptor & desc, std::string & err) {
    if (desc.is_available()) {
        return true;
    }
    if (!desc.unsupported_reason.empty()) {
        err = desc.unsupported_reason;
        return false;
    }
    const std::string prefix = !desc.err_prefix.empty()
                                   ? desc.err_prefix
                                   : (!desc.arch_names.empty() ? desc.arch_names.front() : std::string("engine"));
    std::string msg = prefix + ": this Chinook binary was built without ";
    if (!desc.display_name.empty()) {
        msg += desc.display_name + " ";
    }
    if (desc.cuda_only) {
        msg += "CUDA ";
    }
    if (desc.min_sm > 0 && desc.max_sm == desc.min_sm) {
        msg += "sm_" + std::to_string(desc.min_sm) + " ";
    } else if (desc.min_sm > 0) {
        msg += "sm_" + std::to_string(desc.min_sm) + "+ ";
    }
    msg += "support";
    err = std::move(msg);
    return false;
}

std::string ascii_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) { return char(std::tolower(ch)); });
    return s;
}

std::vector<std::string> find_sibling_ggufs(const std::string & model_path, const char * prefix) {
    namespace fs = std::filesystem;
    std::vector<std::string> found;
    if (model_path.empty() || prefix == nullptr) {
        return found;
    }
    const std::string pfx = ascii_lower(prefix);
    const fs::path model(model_path);
    const fs::path dir = model.parent_path().empty() ? fs::path(".") : model.parent_path();
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->path() == model) {
            continue;
        }
        const std::string name = ascii_lower(it->path().filename().string());
        if (name.rfind(pfx, 0) == 0 && name.size() > 5 && name.compare(name.size() - 5, 5, ".gguf") == 0) {
            found.push_back(it->path().string());
        }
    }
    std::sort(found.begin(), found.end());
    return found;
}

void clear_engine_registry_for_test() {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.by_arch.clear();
    reg.entries.clear();
}

} // namespace fn
