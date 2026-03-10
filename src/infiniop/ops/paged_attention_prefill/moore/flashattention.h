#include "mccl.h"
#include <vector>
#include <string>

#ifdef __cplusplus
extern "C" {
#endif
void flash_attn_with_kvcache_graph_compatible(std::string const mode, bool is_prefill,
                             void *q, void *k_cache,
                             void *v_cache,
                             void *block_table,
                             void *attn_metadata, 
                             void *workspace,
                             double rln2_scale,
                             bool with_causal, 
                             void *out, 
                             std::vector<int32_t> size, std::vector<int32_t> stride, musaStream_t stream);

#ifdef __cplusplus
}
#endif

inline void gqa_attn_decode_with_kvcache(
    void *q,
    void *k_cache,
    void *v_cache,
    void *block_table,
    void *attn_metadata,
    void *workspace,
    bool with_causal,
    float softmax_scale,
    void *out,
    std::vector<int32_t> size, 
    std::vector<int32_t> stride,
    musaStream_t stream
){
    flash_attn_with_kvcache_graph_compatible(
        "GQA",
        false,
        q,
        k_cache,
        v_cache,
        block_table,
        attn_metadata,
        workspace,
        softmax_scale,
        with_causal,
        out,
        size,
        stride,
        stream
    );
}

inline void gqa_attn_prefill_with_kvcache(
    void *q,
    void *k_cache,
    void *v_cache,
    void *block_table,
    void *attn_metadata,
    bool with_causal,
    float softmax_scale,
    void *out,
    std::vector<int32_t> size,
    std::vector<int32_t> stride,
    musaStream_t stream
){
    flash_attn_with_kvcache_graph_compatible(
        "GQA",
        true,
        q,
        k_cache,
        v_cache,
        block_table,
        attn_metadata,
        attn_metadata,
        softmax_scale,
        with_causal,
        out,
        size,
        stride,
        stream
    );
}