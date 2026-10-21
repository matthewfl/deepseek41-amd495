#pragma once

struct ds4_causal_visibility_range {
    int raw_first;
    int raw_last;
    int comp_first;
    int comp_last;
};

// Shared by the device bounds kernel and its host-side brute-force oracle.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
// Chronological raw prefixes can be deliberately cropped by the dependency
// cone. The caller proves the retained rows' absolute floor; the kernel only
// needs their contiguous count to derive exactly the same visibility bounds.
static inline bool ds4_causal_prior_rows_valid(int prior, int position, int window) {
    return position >= 0 && window > 0 && prior >= 0 &&
           prior <= (position < window ? position : window);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
// `ratio` is the layer's compression ratio: a compressed row becomes
// visible once its `ratio` source tokens are complete (V4: 4; V4.1: 1, 2).
static inline ds4_causal_visibility_range ds4_causal_visibility(
        int token, int n_tokens, int raw_rows, int n_comp_rows,
        int raw_window, int kv_start, int ratio = 4) {
    const int prior_rows = raw_rows - n_tokens;
    const int first = prior_rows + token - raw_window + 1;
    const int completed = (kv_start + token + 1) / ratio;
    const int visible = n_comp_rows < completed ? n_comp_rows : completed;
    return {first > 0 ? first : 0, prior_rows + token,
            visible > 0 ? raw_rows : raw_rows + n_comp_rows,
            visible > 0 ? raw_rows + visible - 1 : -1};
}
