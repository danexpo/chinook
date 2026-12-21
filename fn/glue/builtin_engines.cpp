#include "fn/glue/builtin_engines.h"

#include <mutex>

namespace fn::qwen35 { void register_engine(); }
namespace fn::qwen35moe { void register_engine(); }
namespace fn::gemma4 { void register_engine(); }
namespace fn::glm4moe { void register_engine(); }
namespace fn::bailingmoe3 { void register_engine(); }
namespace fn::inkling2 { void register_engine(); }
namespace fn::muse_glimmer { void register_engine(); }
namespace fn::nemochonk { void register_engine(); }

namespace fn {

void register_builtin_engines() {
    static std::once_flag once;
    std::call_once(once, []() {
        qwen35::register_engine();
        qwen35moe::register_engine();
        gemma4::register_engine();
        glm4moe::register_engine();
        bailingmoe3::register_engine();
        inkling2::register_engine();
        muse_glimmer::register_engine();
        nemochonk::register_engine();
    });
}

} // namespace fn
