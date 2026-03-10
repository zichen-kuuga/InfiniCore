#include "infinicore/ops/paged_attention_meta.hpp"
#include "../../utils.hpp"

namespace infinicore::op {

INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(PagedAttention_meta);

PagedAttention_meta::PagedAttention_meta(Tensor &input_offsets, Tensor &total_sequence_lengths, Tensor &mtt_tasks, int num_batch, int num_q_heads, int num_kv_heads, int block_size) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(input_offsets, total_sequence_lengths, mtt_tasks);
    INFINICORE_GRAPH_OP_DISPATCH(input_offsets->device().getType(),
                                 input_offsets, total_sequence_lengths, mtt_tasks, num_batch, num_q_heads, num_kv_heads, block_size);
}

void PagedAttention_meta::execute(Tensor &input_offsets, Tensor &total_sequence_lengths, Tensor &mtt_tasks, int num_batch, int num_q_heads, int num_kv_heads, int block_size) {
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(
        PagedAttention_meta,
        input_offsets, total_sequence_lengths, mtt_tasks, num_batch, num_q_heads, num_kv_heads, block_size);
}

void paged_attention_decode_meta(
    Tensor &input_offsets,
    Tensor &total_sequence_lengths,
    Tensor &mtt_tasks,
    int num_batch,
    int num_q_heads,
    int num_kv_heads,
    int block_size){
        PagedAttention_meta::execute(input_offsets, total_sequence_lengths, mtt_tasks, num_batch, num_q_heads,
                                                 num_kv_heads, block_size);
    }

} // namespace infinicore::op
