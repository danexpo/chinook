#ifndef FNFL_FNG_PREFIX_H
#define FNFL_FNG_PREFIX_H

// Renames every ggml entry point the bridge calls, so this translation unit links against the copy of
// upstream ggml whose definitions were renamed by `objcopy --prefix-symbols=fng_`.
//
// Why this file must be included BEFORE <ggml.h>: the macro rewrites the declarations in the header as
// well as the calls here, which is what makes the rename complete. Included after, you get a header
// declaring ggml_init and a call site asking for fng_ggml_init: an undefined reference (loud, good) or
// - worse - a silently different overload if something else provided the old name.
//
// The list must stay in lockstep with the archives. If you add a ggml call to fng_graph.cpp, add it
// here first, or the link fails with `undefined reference to fng_ggml_xxx` - which is the good failure
// mode. Anything NOT listed here resolves to the fork's own statically linked ggml, whose struct
// layouts differ (vendored 0.24.0 vs imported 1.1.1): a call to an unrenamed ggml function would be
// memory corruption, not a link error. That asymmetry is the entire reason this file exists.
//
// Measured: vendored libggml-base.so.0.24.0 exports 451 ggml_*/gguf_* definitions, upstream 1.1.1
// exports 1363, 341 share a name, and 18 of them are functions this bridge calls (ggml_init, ggml_free,
// ggml_new_tensor_{1d,2d,3d,4d}, ggml_nbytes, ggml_backend_graph_compute, ...). After objcopy the
// overlap is 0.

#define ggml_init                          fng_ggml_init
#define ggml_quantize_chunk                fng_ggml_quantize_chunk   // HR3 (PR E): fng_q8_0_to_q5_k
#define ggml_fp16_to_fp32                  fng_ggml_fp16_to_fp32     // HR3
#define ggml_free                          fng_ggml_free
#define ggml_used_mem                      fng_ggml_used_mem
#define ggml_tensor_overhead               fng_ggml_tensor_overhead
#define ggml_graph_overhead_custom         fng_ggml_graph_overhead_custom
// This tree exposes ggml_new_graph / ggml_new_graph_custom. `ggml_graph_new` is a name from a newer
// upstream and is NOT declared in this ggml.h - grepping for it returns nothing, which is how I found
// the mistake before a link error found it for me.
#define ggml_new_graph_custom              fng_ggml_new_graph_custom
#define ggml_new_tensor                    fng_ggml_new_tensor
#define ggml_new_tensor_1d                 fng_ggml_new_tensor_1d
#define ggml_new_tensor_2d                 fng_ggml_new_tensor_2d
#define ggml_new_tensor_3d                 fng_ggml_new_tensor_3d
#define ggml_new_tensor_4d                 fng_ggml_new_tensor_4d
#define ggml_set_name                      fng_ggml_set_name
#define ggml_set_input                     fng_ggml_set_input
#define ggml_set_output                    fng_ggml_set_output
#define ggml_set_no_alloc                  fng_ggml_set_no_alloc
// Not a ggml call: declared here so the bridge's own exported helper name stays consistent with the
// rest of the fng_* surface even though it renames nothing.
#define FNG_HAS_SET_DATA 1
#define ggml_reshape_2d                    fng_ggml_reshape_2d
#define ggml_reshape_3d                    fng_ggml_reshape_3d
#define ggml_reshape_4d                    fng_ggml_reshape_4d
#define ggml_view_2d                       fng_ggml_view_2d
#define ggml_view_3d                       fng_ggml_view_3d
#define ggml_view_3d                       fng_ggml_view_3d
#define ggml_view_4d                       fng_ggml_view_4d
#define ggml_permute                       fng_ggml_permute
#define ggml_cont                          fng_ggml_cont
#define ggml_cast                          fng_ggml_cast
#define ggml_scale                         fng_ggml_scale
#define ggml_get_rows                      fng_ggml_get_rows
#define ggml_mul                           fng_ggml_mul
#define ggml_sub                           fng_ggml_sub
#define ggml_op_name                       fng_ggml_op_name
#define ggml_cpy                           fng_ggml_cpy
#define ggml_concat                        fng_ggml_concat
#define ggml_mul_mat                       fng_ggml_mul_mat
#define ggml_add                           fng_ggml_add
#define ggml_norm                          fng_ggml_norm
#define ggml_rms_norm                      fng_ggml_rms_norm
#define ggml_unary                         fng_ggml_unary
#define ggml_soft_max                      fng_ggml_soft_max
#define ggml_soft_max_ext                  fng_ggml_soft_max_ext
#define ggml_flash_attn_ext                fng_ggml_flash_attn_ext
#define ggml_rope_multi                    fng_ggml_rope_multi
#define ggml_build_forward_expand          fng_ggml_build_forward_expand
#define ggml_graph_n_nodes                 fng_ggml_graph_n_nodes
#define ggml_type_size                     fng_ggml_type_size
#define ggml_row_size                      fng_ggml_row_size
#define ggml_nbytes                        fng_ggml_nbytes
#define ggml_nelements                     fng_ggml_nelements
#define ggml_backend_cpu_init              fng_ggml_backend_cpu_init
#define ggml_backend_cpu_set_n_threads     fng_ggml_backend_cpu_set_n_threads
#define ggml_backend_cpu_buffer_type       fng_ggml_backend_cpu_buffer_type
#define ggml_backend_graph_compute         fng_ggml_backend_graph_compute
#define ggml_backend_free                  fng_ggml_backend_free
#define ggml_gallocr_new                   fng_ggml_gallocr_new
#define ggml_gallocr_free                  fng_ggml_gallocr_free
#define ggml_gallocr_reserve               fng_ggml_gallocr_reserve
#define ggml_gallocr_alloc_graph           fng_ggml_gallocr_alloc_graph
#define ggml_gallocr_get_buffer_size       fng_ggml_gallocr_get_buffer_size
#define ggml_version                       fng_ggml_version
#define ggml_commit                        fng_ggml_commit

// Which ggml unary op reproduces FNFL's tanh-approximation GELU (fn/vision/vision_ref.cpp::gelu).
// Set from the build line (-DFNG_GGML_GELU_OP=GGML_UNARY_OP_GELU_QUICK) rather than baked in: the m2
// harness runs both arms and prints each one's deviation, because "is ggml's GELU the tanh form or the
// erf form?" is a question about this tree, and I would rather answer it with a measurement than with
// my recollection of upstream conventions. The default below is only what compiles if you forget -D.
#ifndef FNG_GGML_GELU_OP
#define FNG_GGML_GELU_OP GGML_UNARY_OP_GELU
#endif

#endif // FNFL_FNG_PREFIX_H
