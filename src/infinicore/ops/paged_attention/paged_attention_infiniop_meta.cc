#include "infinicore/ops/paged_attention_meta.hpp"

#include "../infiniop_impl.hpp"

namespace infinicore::op::paged_attention_meta_impl::infiniop {

struct PlannedMeta_meta {
    graph::GraphTensor input_offsets, total_sequence_lengths, mtt_tasks;
    int num_batch, num_q_heads, num_kv_heads, block_size;
};

void *plan(Tensor &input_offsets, Tensor &total_sequence_lengths, Tensor &mtt_tasks,
           int num_batch, int num_q_heads, int num_kv_heads, int block_size) {

    return new PlannedMeta_meta{
        graph::GraphTensor(input_offsets),
        graph::GraphTensor(total_sequence_lengths),
        graph::GraphTensor(mtt_tasks),
        num_batch, num_q_heads, num_kv_heads, block_size};
}

void run(void *planned_meta) {
    auto *p = reinterpret_cast<PlannedMeta_meta *>(planned_meta);

    INFINICORE_CHECK_ERROR(
        infiniopPagedAttentionDecode_meta(
            p->input_offsets->data(),
            p->total_sequence_lengths->data(),
            p->mtt_tasks->data(),
            p->num_batch,
            p->num_q_heads,
            p->num_kv_heads,
            p->block_size,
            context::getStream()));
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta_meta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

INFINICORE_GRAPH_OP_REGISTER_ALLDEVICE(PagedAttention_meta, &plan, &run, &cleanup);

} // namespace infinicore::op::paged_attention_impl::infiniop
