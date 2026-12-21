#include "fn/runtime/engine_iface.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace fn {
namespace {

struct engine_registry_state {
    std::mutex                                                                mu;
    std::vector<std::shared_ptr<const engine_descriptor>>                     entries;
    std::unordered_map<std::string, std::shared_ptr<const engine_descriptor>> by_arch;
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
    auto entry = std::make_shared<const engine_descriptor>(std::move(desc));
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);

    // Collect every existing descriptor superseded by any arch_name in the new entry,
    // remove all of their arch aliases and remove the old entries so no stale aliases or
    // unreachable descriptors survive replacement. Existing callers holding shared_ptr
    // snapshots remain completely race-free because descriptors are immutable once published.
    std::unordered_set<const engine_descriptor *> superseded;
    for (const std::string & a : entry->arch_names) {
        const auto it = reg.by_arch.find(a);
        if (it != reg.by_arch.end()) {
            superseded.insert(it->second.get());
        }
    }
    if (!superseded.empty()) {
        for (const engine_descriptor * old : superseded) {
            for (const std::string & old_arch : old->arch_names) {
                const auto it = reg.by_arch.find(old_arch);
                if (it != reg.by_arch.end() && it->second.get() == old) {
                    reg.by_arch.erase(it);
                }
            }
        }
        reg.entries.erase(
            std::remove_if(reg.entries.begin(), reg.entries.end(),
                           [&](const std::shared_ptr<const engine_descriptor> & e) {
                               return superseded.find(e.get()) != superseded.end();
                           }),
            reg.entries.end());
    }

    for (const std::string & a : entry->arch_names) {
        reg.by_arch[a] = entry;
    }
    reg.entries.push_back(std::move(entry));
}

std::shared_ptr<const engine_descriptor> find_engine(const std::string & arch) {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    const auto it = reg.by_arch.find(arch);
    return it != reg.by_arch.end() ? it->second : nullptr;
}

std::vector<std::shared_ptr<const engine_descriptor>> registered_engines() {
    auto & reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    return reg.entries;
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
    std::error_code dir_ec;
    for (fs::directory_iterator it(dir, dir_ec), end; !dir_ec && it != end; it.increment(dir_ec)) {
        std::error_code file_ec;
        if (!it->is_regular_file(file_ec) || file_ec) {
            continue;
        }
        std::error_code eq_ec;
        if (it->path() == model || (fs::equivalent(it->path(), model, eq_ec) && !eq_ec)) {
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
