// Stub descriptor for NemoChonk-Volta on builds without CUDA sm_70 support (e.g. ROCm HIP or
// non-Volta CUDA). Keeps CHINOOK_PLAN recognition and produces a clear refusal message on load
// without needing #ifdef FNFL_HAVE_NEMOCHONK guards in fnfl_glue.cpp.

#include "fn/nemochonk/nemochonk_desc.h"

namespace fn::nemochonk {

void register_engine() {
    fn::engine_descriptor desc = make_base_descriptor();
    desc.create                = nullptr;
    fn::register_engine(std::move(desc));
}

} // namespace fn::nemochonk
