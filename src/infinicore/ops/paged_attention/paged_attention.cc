#include "infinicore/ops/paged_attention.hpp"
#include "../../utils.hpp"

namespace infinicore::op {

INFINICORE_GRAPH_OP_DISPATCHERS_IMPL(PagedAttention);

PagedAttention::PagedAttention(Tensor out, const Tensor &q, const Tensor &k_cache, const Tensor &v_cache,
                               const Tensor &block_tables, const Tensor &kv_lens,
                               std::optional<Tensor> alibi_slopes, float scale, Tensor &mtt_tasks, Tensor &mate_workspace_buffer) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, q, k_cache, v_cache, block_tables, kv_lens);
    INFINICORE_GRAPH_OP_DISPATCH(out->device().getType(),
                                 out, q, k_cache, v_cache, block_tables, kv_lens, alibi_slopes, scale, mtt_tasks, mate_workspace_buffer);
}

void PagedAttention::execute(Tensor out, const Tensor &q, const Tensor &k_cache, const Tensor &v_cache,
                             const Tensor &block_tables, const Tensor &kv_lens,
                             std::optional<Tensor> alibi_slopes, float scale, Tensor &mtt_tasks, Tensor &mate_workspace_buffer) {
    INFINICORE_GRAPH_OP_RECORD_OR_RUN(
        PagedAttention,
        out, q, k_cache, v_cache, block_tables, kv_lens, alibi_slopes, scale, mtt_tasks, mate_workspace_buffer);
}

Tensor paged_attention(const Tensor &q, const Tensor &k_cache, const Tensor &v_cache,
                       const Tensor &block_tables, const Tensor &kv_lens,
                       std::optional<Tensor> alibi_slopes, float scale) {
    auto out = Tensor::empty(q->shape(), q->dtype(), q->device());
    auto mtt_tasks = Tensor::empty({16000}, infinicore::DataType::I32, q->device());
    auto mate_workspace_buffer = Tensor::empty({128 * 1024 * 1024}, infinicore::DataType::U8, q->device());
    paged_attention_(out, q, k_cache, v_cache, block_tables, kv_lens, alibi_slopes, scale, mtt_tasks, mate_workspace_buffer);
    return out;
}

void paged_attention_(Tensor out, const Tensor &q, const Tensor &k_cache, const Tensor &v_cache,
                      const Tensor &block_tables, const Tensor &kv_lens,
                      std::optional<Tensor> alibi_slopes, float scale, Tensor &mtt_tasks, Tensor &mate_workspace_buffer) {
    PagedAttention::execute(out, q, k_cache, v_cache, block_tables, kv_lens, alibi_slopes, scale, mtt_tasks, mate_workspace_buffer);
}

} // namespace infinicore::op
