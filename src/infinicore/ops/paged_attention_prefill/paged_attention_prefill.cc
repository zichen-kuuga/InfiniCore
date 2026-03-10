#include "infinicore/ops/paged_attention_prefill.hpp"

#include "../../utils.hpp"

namespace infinicore::op {

common::OpDispatcher<PagedAttentionPrefill::schema> &PagedAttentionPrefill::dispatcher() {
    static common::OpDispatcher<PagedAttentionPrefill::schema> dispatcher_;
    return dispatcher_;
};

void PagedAttentionPrefill::execute(Tensor out, Tensor q, Tensor k_cache, Tensor v_cache,
                                    Tensor block_tables, Tensor kv_lens, Tensor cum_seqlens_q,
                                    std::optional<Tensor> alibi_slopes, float scale, Tensor mtt_tasks) {
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, q, k_cache, v_cache, block_tables, kv_lens, cum_seqlens_q);

    infinicore::context::setDevice(out->device());

    dispatcher().lookup(out->device().getType())(out, q, k_cache, v_cache, block_tables,
                                                 kv_lens, cum_seqlens_q, alibi_slopes, scale, mtt_tasks);
}

common::OpDispatcher<PagedAttentionPrefill::schema_meta> &PagedAttentionPrefill::dispatcher_meta() {
    static common::OpDispatcher<PagedAttentionPrefill::schema_meta> dispatcher_;
    return dispatcher_;
};

void PagedAttentionPrefill::meta(
    Tensor input_offsets,
    Tensor total_sequence_lengths,
    Tensor mtt_tasks,
    int num_batch,
    int num_q_heads,
    int num_kv_heads,
    int block_size){
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(input_offsets, total_sequence_lengths, mtt_tasks);
    infinicore::context::setDevice(input_offsets->device());

    dispatcher_meta().lookup(input_offsets->device().getType())(input_offsets, total_sequence_lengths, mtt_tasks, num_batch, num_q_heads,
                                                 num_kv_heads, block_size);
    }

void paged_attention_prefill_meta(
    Tensor input_offsets,
    Tensor total_sequence_lengths,
    Tensor mtt_tasks,
    int num_batch,
    int num_q_heads,
    int num_kv_heads,
    int block_size){
        PagedAttentionPrefill::meta(input_offsets, total_sequence_lengths, mtt_tasks, num_batch, num_q_heads,
                                                 num_kv_heads, block_size);
    }

Tensor paged_attention_prefill(Tensor q, Tensor k_cache, Tensor v_cache,
                               Tensor block_tables, Tensor kv_lens, Tensor cum_seqlens_q,
                               std::optional<Tensor> alibi_slopes, float scale) {

    auto out = Tensor::empty(q->shape(), q->dtype(), q->device());
    auto mtt_tasks = Tensor::empty({16000}, infinicore::DataType::I32, q->device());
    paged_attention_prefill_(out, q, k_cache, v_cache, block_tables, kv_lens, cum_seqlens_q, alibi_slopes, scale, mtt_tasks);
    return out;
}

void paged_attention_prefill_(Tensor out, Tensor q, Tensor k_cache, Tensor v_cache,
                              Tensor block_tables, Tensor kv_lens, Tensor cum_seqlens_q,
                              std::optional<Tensor> alibi_slopes, float scale, Tensor mtt_tasks) {

    PagedAttentionPrefill::execute(out, q, k_cache, v_cache, block_tables, kv_lens, cum_seqlens_q, alibi_slopes, scale, mtt_tasks);
}

} // namespace infinicore::op
