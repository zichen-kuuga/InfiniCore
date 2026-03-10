#include "mccl.h"
#include <vector>
#include <string>

#ifdef __cplusplus
extern "C" {
#endif

void calc_paged_attn_meta_graph_compatible(
    bool is_prefill, void *cu_seq_q_lens, void *seq_kv_lens,
    int64_t num_q_heads, int64_t num_kv_heads, int64_t block_size,
    int32_t num_batch, void *out, musaStream_t stream);
#ifdef __cplusplus
}
#endif

inline void get_paged_gqa_decode_meta_graph_compatible(
    void *cu_seq_q_lens,
    void *seq_kv_lens,
    void *out,
    musaStream_t stream,
    int num_batch,
    int num_q_heads = 8,
    int num_kv_heads = 1,
    int block_size = 64
){
    calc_paged_attn_meta_graph_compatible(
        false,
        cu_seq_q_lens,
        seq_kv_lens,
        num_q_heads,
        num_kv_heads,
        block_size,
        num_batch,
        out,
        stream
    );
}


inline void get_paged_gqa_prefill_meta_graph_compatible(
    void *cu_seq_q_lens,
    void *seq_kv_lens,
    void *out,
    musaStream_t stream,
    int num_batch,
    int num_q_heads = 8,
    int num_kv_heads = 1,
    int block_size = 64
){
    calc_paged_attn_meta_graph_compatible(
        true,
        cu_seq_q_lens,
        seq_kv_lens,
        num_q_heads,
        num_kv_heads,
        block_size,
        num_batch,
        out,
        stream
    );
}