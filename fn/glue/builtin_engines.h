#pragma once

// Explicit registration entry point for all built-in standalone engines linked into fnfl-glue.
// Calling this ensures every standalone engine's descriptor survives static archive (.a) linking
// without requiring linker-specific whole-archive flags.

namespace fn {

void register_builtin_engines();

} // namespace fn
