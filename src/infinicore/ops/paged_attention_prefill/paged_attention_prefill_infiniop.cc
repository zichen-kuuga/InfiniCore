#include "../../utils.hpp"
#include "infinicore/common/hash.hpp"
#include "infinicore/ops/common/cache.hpp"
#include "infinicore/ops/paged_attention_prefill.hpp"
#include <infiniop.h>

namespace infinicore::op::paged_attention_prefill_impl::infiniop {

thread_local common::OpCache<size_t, infiniopPagedAttentionPrefillDescriptor_t> caches(
    100, // capacity
    [](infiniopPagedAttentionPrefillDescriptor_t &desc) {
        if (desc != nullptr) {
            INFINICORE_CHECK_ERROR(infiniopDestroyPagedAttentionPrefillDescriptor(desc));
            desc = nullptr;
        }
    });

void calculate(Tensor out, Tensor q, Tensor k_cache, Tensor v_cache,
               Tensor block_tables, Tensor kv_lens, Tensor cum_seqlens_q,
               std::optional<Tensor> alibi_slopes, float scale, Tensor mtt_tasks) {
    size_t seed = hash_combine(out, q, k_cache, v_cache, block_tables, kv_lens, cum_seqlens_q, alibi_slopes, scale);

    auto device = context::getDevice();
    auto &cache = caches.getCache(device);

    auto desc_opt = cache.get(seed);
    infiniopPagedAttentionPrefillDescriptor_t desc = nullptr;

    if (!desc_opt) {
        INFINICORE_CHECK_ERROR(infiniopCreatePagedAttentionPrefillDescriptor(
            context::getInfiniopHandle(device), &desc,
            out->desc(),
            q->desc(),
            k_cache->desc(),
            v_cache->desc(),
            block_tables->desc(),
            kv_lens->desc(),
            cum_seqlens_q->desc(),
            alibi_slopes.has_value() ? alibi_slopes.value()->desc() : nullptr,
            scale));
        cache.put(seed, desc);
    } else {
        desc = *desc_opt;
    }

    size_t workspace_size = 0;
    INFINICORE_CHECK_ERROR(infiniopGetPagedAttentionPrefillWorkspaceSize(desc, &workspace_size));
    std::shared_ptr<Memory> workspace = context::allocateMemory(workspace_size);

    std::vector<int32_t> size = {
        static_cast<int32_t>(q->shape()[0]), static_cast<int32_t>(q->shape()[1]), static_cast<int32_t>(q->shape()[2]), 
        static_cast<int32_t>(k_cache->shape()[0]), static_cast<int32_t>(k_cache->shape()[1]), static_cast<int32_t>(k_cache->shape()[2]), 
        static_cast<int32_t>(out->shape()[2]), static_cast<int32_t>(block_tables->shape()[0]), static_cast<int32_t>(block_tables->shape()[1]), static_cast<int32_t>(mtt_tasks->shape()[0])
    };

    std::vector<int32_t> stride = {
        static_cast<int32_t>(out->strides()[0]), static_cast<int32_t>(out->strides()[1]),
        static_cast<int32_t>(k_cache->strides()[0]), static_cast<int32_t>(k_cache->strides()[2]),
        static_cast<int32_t>(q->strides()[0]), static_cast<int32_t>(q->strides()[1])
    };

    // INFINICORE_CHECK_ERROR(infiniopPagedAttentionPrefill(
    //     desc,
    //     workspace->data(),
    //     workspace_size,
    //     out->data(),
    //     q->data(),
    //     k_cache->data(),
    //     v_cache->data(),
    //     block_tables->data(),
    //     mtt_tasks->data(),
    //     cum_seqlens_q->data(),
    //     alibi_slopes.has_value() ? alibi_slopes.value()->data() : nullptr,
    //     context::getStream(),
    //     scale,
    //     size,
    //     stride));
}

void meta(
    Tensor input_offsets,
    Tensor total_sequence_lengths,
    Tensor mtt_tasks,
    int num_batch,
    int num_q_heads,
    int num_kv_heads,
    int block_size){

    INFINICORE_CHECK_ERROR(infiniopPagedAttentionPrefill_meta(
        input_offsets->data(),
        total_sequence_lengths->data(),
        mtt_tasks->data(),
        num_batch,
        num_q_heads,
        num_kv_heads,
        block_size,
        context::getStream()));

}

static bool registered = []() {
    PagedAttentionPrefill::dispatcher().registerAll(&calculate, false);
    PagedAttentionPrefill::dispatcher_meta().registerAll(&meta, false);
    return true;
}();

} // namespace infinicore::op::paged_attention_prefill_impl::infiniop
