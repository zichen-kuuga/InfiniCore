#include "infinicore/ops/paged_attention.hpp"

#include "../infiniop_impl.hpp"

namespace infinicore::op::paged_attention_impl::infiniop {

INFINIOP_CACHABLE_DESCRIPTOR(Descriptor, PagedAttention, 100);

struct PlannedMeta {
    std::shared_ptr<Descriptor> descriptor;
    graph::GraphTensor workspace, out, q, k_cache, v_cache, block_tables, cache_lens, mtt_tasks, mate_workspace_buffer;
    std::optional<graph::GraphTensor> alibi_slopes;
    float scale;
};

void *plan(Tensor out, const Tensor &q, const Tensor &k_cache, const Tensor &v_cache,
           const Tensor &block_tables, const Tensor &cache_lens,
           std::optional<Tensor> alibi_slopes, float scale, Tensor &mtt_tasks, Tensor &mate_workspace_buffer) {
    size_t seed = hash_combine(out, q, k_cache, v_cache, block_tables, cache_lens, alibi_slopes);
    INFINIOP_CACHABLE_DESCRIPTOR_GET_OR_CREATE(
        Descriptor, descriptor, PagedAttention,
        seed,
        out->desc(), q->desc(), k_cache->desc(), v_cache->desc(),
        block_tables->desc(), cache_lens->desc(),
        alibi_slopes ? alibi_slopes.value()->desc() : nullptr,
        scale);

    INFINIOP_WORKSPACE_TENSOR(workspace, PagedAttention, descriptor);

    return new PlannedMeta{
        descriptor,
        graph::GraphTensor(workspace),
        graph::GraphTensor(out),
        graph::GraphTensor(q),
        graph::GraphTensor(k_cache),
        graph::GraphTensor(v_cache),
        graph::GraphTensor(block_tables),
        graph::GraphTensor(cache_lens),
        graph::GraphTensor(mtt_tasks),
        graph::GraphTensor(mate_workspace_buffer),
        alibi_slopes ? std::optional<graph::GraphTensor>(graph::GraphTensor(*alibi_slopes)) : std::nullopt,
        scale};
}

void run(void *planned_meta) {
    auto *p = reinterpret_cast<PlannedMeta *>(planned_meta);

    std::vector<int32_t> size = {
        static_cast<int32_t>(p->q->shape()[0]), static_cast<int32_t>(p->q->shape()[1]), static_cast<int32_t>(p->q->shape()[2]), 
        static_cast<int32_t>(p->k_cache->shape()[0]), static_cast<int32_t>(p->k_cache->shape()[1]), static_cast<int32_t>(p->k_cache->shape()[2]), 
        static_cast<int32_t>(p->out->shape()[2]), static_cast<int32_t>(p->block_tables->shape()[0]), static_cast<int32_t>(p->block_tables->shape()[1]), static_cast<int32_t>(p->mtt_tasks->shape()[0])
    };

    std::vector<int32_t> stride = {
        static_cast<int32_t>(p->out->strides()[0]), static_cast<int32_t>(p->out->strides()[1]),
        static_cast<int32_t>(p->k_cache->strides()[0]), static_cast<int32_t>(p->k_cache->strides()[2]),
        static_cast<int32_t>(p->q->strides()[0]), static_cast<int32_t>(p->q->strides()[1]),
    };

    INFINICORE_CHECK_ERROR(
        infiniopPagedAttention(
            p->descriptor->desc,
            p->workspace->data(),
            p->workspace->numel(),
            p->out->data(),
            p->q->data(),
            p->k_cache->data(),
            p->v_cache->data(),
            p->block_tables->data(),
            p->cache_lens->data(),
            p->alibi_slopes.has_value() ? p->alibi_slopes.value()->data() : nullptr,
            context::getStream(),
            p->scale,
            p->mtt_tasks->data(),
            p->mate_workspace_buffer->data(),
            size,
            stride));
}

void cleanup(void **planned_meta_ptr) {
    delete *reinterpret_cast<PlannedMeta **>(planned_meta_ptr);
    *planned_meta_ptr = nullptr;
}

INFINICORE_GRAPH_OP_REGISTER_ALLDEVICE(PagedAttention, &plan, &run, &cleanup);

} // namespace infinicore::op::paged_attention_impl::infiniop
