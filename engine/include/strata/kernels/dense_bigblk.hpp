// include/strata/kernels/dense_bigblk.hpp - STRATA_DENSE_BIGBLK=1 (off by default): the dense projections of a 2048-wide model
// (q4_lite) on an sm_86 card with 64 SMs or more, in blocks that all fit on the card at once.  native_mmvq calls these.
#pragma once

namespace strata::kernels {

/// True when the switch is set and this call has a kernel here: 2048 -> 4096 / 8192 (IQ4_XS, Q4_K, Q5_K) and 4096 -> 2048 (those and
/// Q6_K), up to 8 columns, except the single-column calls where the default kernels are faster.  The variable is read on every call (a
/// verify window's calls are captured once).
bool dense_bigblk_takes(int ggml_type, int n_in, int n_out, int ncols);

/// Launches it: native_mmvq's bytes from the plain q8_1 blocks.  Only for a call dense_bigblk_takes accepts.  False, with nothing
/// launched, when a pointer is not aligned for these loads; the caller checks for a launch error.
bool dense_bigblk_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_out, int ncols, void* stream);

/// Launches so far (tests).
long long dense_bigblk_calls();

}  // namespace strata::kernels
