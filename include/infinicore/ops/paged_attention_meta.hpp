#pragma once

#include "../device.hpp"
#include "../graph/graph.hpp"
#include "common/op.hpp"
#include <optional>

namespace infinicore::op {

INFINICORE_GRAPH_OP_CLASS(PagedAttention_meta, Tensor &, Tensor &, Tensor &, int, int, int, int);

void paged_attention_decode_meta(
    Tensor &input_offsets,
    Tensor &total_sequence_lengths,
    Tensor &mtt_tasks,
    int num_batch,
    int num_q_heads,
    int num_kv_heads,
    int block_size);

} // namespace infinicore::op
