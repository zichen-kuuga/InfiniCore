#include <musa_fp16.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "../../../devices/moore/moore_common.h"
#include "../../../devices/moore/moore_kernel_common.h"
#include "paged_attention_prefill_kernel.h"
#include "paged_attention_prefill_moore.h"
#include "flashattention.h"
#include "flashattention_meta.h"

template <typename Tdata, typename Tcompute>
infiniStatus_t launchPagedAttentionPrefill(
    Tdata *out, const Tdata *q, const Tdata *k_cache, const Tdata *v_cache,
    const int64_t *block_tables,
    const int64_t *seq_lens,
    const int64_t *cum_seq_lens_q,
    const float *alibi_slopes,
    const size_t num_heads,
    const size_t num_seqs,
    const size_t num_kv_heads,
    const float scale,
    const size_t max_num_blocks_per_seq,
    const size_t page_block_size,
    const size_t total_q_tokens,
    const size_t head_size,
    const ptrdiff_t k_batch_stride,
    const ptrdiff_t k_head_stride,
    const ptrdiff_t q_stride,
    const ptrdiff_t q_head_stride,
    musaStream_t stream) {

    if (total_q_tokens == 0 || num_heads == 0) {
        return INFINI_STATUS_BAD_TENSOR_SHAPE;
    }

    dim3 grid(total_q_tokens, num_heads);
    dim3 block(head_size);

    op::paged_attention_prefill::cuda::pagedAttentionPrefillKernel<Tdata, Tcompute>
        <<<grid, block, 0, stream>>>(
            out, q, k_cache, v_cache,
            block_tables, seq_lens, cum_seq_lens_q, alibi_slopes,
            num_heads, num_kv_heads, scale,
            max_num_blocks_per_seq, page_block_size,
            k_batch_stride, k_head_stride,
            q_stride, q_head_stride,
            head_size,
            num_seqs);

    return INFINI_STATUS_SUCCESS;
}

namespace op::paged_attention_prefill::moore {

struct Descriptor::Opaque {
    std::shared_ptr<device::moore::Handle::Internal> internal;
};

Descriptor::~Descriptor() {
    delete _opaque;
}

infiniStatus_t Descriptor::create(
    infiniopHandle_t handle,
    Descriptor **desc_ptr,
    infiniopTensorDescriptor_t out_desc,
    infiniopTensorDescriptor_t q_desc,
    infiniopTensorDescriptor_t k_cache_desc,
    infiniopTensorDescriptor_t v_cache_desc,
    infiniopTensorDescriptor_t block_tables_desc,
    infiniopTensorDescriptor_t seq_lens_desc,
    infiniopTensorDescriptor_t cum_seq_lens_q_desc,
    const std::optional<infiniopTensorDescriptor_t> &alibi_slopes_desc,
    float scale) {

    auto info = PagedAttentionPrefillInfo::create(
        out_desc, q_desc, k_cache_desc, v_cache_desc,
        block_tables_desc, seq_lens_desc,
        cum_seq_lens_q_desc,
        alibi_slopes_desc, scale);

    CHECK_RESULT(info);

    *desc_ptr = new Descriptor(
        new Opaque{reinterpret_cast<device::moore::Handle *>(handle)->internal()},
        info.take(), 0, handle->device, handle->device_id);

    return INFINI_STATUS_SUCCESS;
}

infiniStatus_t Descriptor::calculate(infiniopCreatePagedAttentionPrefillDescriptor
    void *workspace, size_t workspace_size,
    void *out, const void *q, const void *k_cache, const void *v_cache,
    const void *block_tables,
    const void *mtt_tasks,
    const void *cum_seq_lens_q,
    const void *alibi_slopes,
    void *stream_,
    float scale,
    void* size_ptr, 
    void* stride_ptr) const {

    const int32_t* size_int32_ptr = static_cast<const int32_t*>(size_ptr);
    const int32_t* stride_int32_ptr = static_cast<const int32_t*>(stride_ptr);
    const int32_t* mtt_tasks_int32_ptr = static_cast<const int32_t*>(mtt_tasks);

    std::vector<int32_t> size(size_int32_ptr, size_int32_ptr + 10);
    std::vector<int32_t> stride(stride_int32_ptr, stride_int32_ptr + 6);
    std::vector<int32_t> task(mtt_tasks_int32_ptr, mtt_tasks_int32_ptr + 2048);

    std::cout << "size vector (" << size.size() << " elements): [";
    for (size_t i = 0; i < size.size(); ++i) {
        std::cout << size[i];
        if (i < size.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    std::cout << "stride vector (" << stride.size() << " elements): [";
    for (size_t i = 0; i < stride.size(); ++i) {
        std::cout << stride[i];
        if (i < stride.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    std::cout << "task vector (" << task.size() << " elements): [";
    for (size_t i = 0; i < task.size(); ++i) {
        std::cout << task[i];
        if (i < task.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    musaStream_t stream = (musaStream_t)stream_;

    gqa_attn_prefill_with_kvcache(
        const_cast<void*>(q),
        const_cast<void*>(k_cache),
        const_cast<void*>(v_cache),
        const_cast<void*>(block_tables),
        const_cast<void*>(mtt_tasks),
        true, 
        scale,
        out,
        size,
        stride,
        stream
    );

    return INFINI_STATUS_SUCCESS;
}


infiniStatus_t Descriptor::meta(
    void *input_offsets,
    void *total_sequence_lengths, 
    void *mtt_tasks,
    int num_batch,
    int num_q_heads,
    int num_kv_heads,
    int block_size,
    void *stream_)  {
    musaStream_t stream = (musaStream_t)stream_;

    get_paged_gqa_prefill_meta_graph_compatible(
        input_offsets,
        total_sequence_lengths,
        mtt_tasks,
        stream,
        num_batch,
        num_q_heads,
        num_kv_heads,
        block_size
    );

    return INFINI_STATUS_SUCCESS;
}

} // namespace op::paged_attention_prefill::moore
