import ctypes
from ctypes import c_uint64, c_uint32
import math
from convert_tesnor import parse_tensor_file
import torch
from libinfiniop import (
    LIBINFINIOP,
    InfiniDeviceNames,
    InfiniDtype,
    InfiniDtypeNames,
    TestTensor,
    TestWorkspace,
    check_error,
    debug,
    get_args,
    get_test_devices,
    get_tolerance,
    infiniopOperatorDescriptor_t,
    profile_operation,
    test_operator,
)

# =====================================================================
# Configuration
# =====================================================================
_TEST_CASES = [
    # num_seqs, q_heads, kv_heads, head_size, block_size, max_step_len, num_rounds,
    # (1, 1, 1, 8, 4, 8, 1),
    (1, 32, 2, 128, 64, 16, 1),
    # (2, 8, 8, 128, 16, 32, 2),
    # (4, 16, 16, 128, 8, 64, 3),
]

# _TENSOR_DTYPES = [InfiniDtype.BF16, InfiniDtype.F16]
# _TENSOR_DTYPES = [InfiniDtype.BF16]
_TENSOR_DTYPES = [InfiniDtype.BF16]

_TOLERANCE_MAP = {
    # InfiniDtype.F16: {"atol": 1e-2, "rtol": 1e-2},
    InfiniDtype.BF16: {"atol": 2e-2, "rtol": 2e-2},
}

DEBUG = False
PROFILE = False
NUM_PRERUN = 5
NUM_ITERATIONS = 10

# =====================================================================
# Helper Classes & Reference Implementation
# =====================================================================
class SimpleCacheManager:
    def __init__(self, num_blocks, block_size):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))
        self.request_to_blocks = {}
        self.request_to_len = {}

    def allocate_slots(self, request_id, num_new_tokens):
        if request_id not in self.request_to_len:
            self.request_to_len[request_id] = 0
            self.request_to_blocks[request_id] = []

        start_pos = self.request_to_len[request_id]
        new_total_len = start_pos + num_new_tokens
        needed_blocks = (new_total_len + self.block_size - 1) // self.block_size
        added_blocks = needed_blocks - len(self.request_to_blocks[request_id])

        for _ in range(added_blocks):
            self.request_to_blocks[request_id].append(self.free_blocks.pop(0))

        self.request_to_len[request_id] = new_total_len
        return self.request_to_blocks[request_id], new_total_len


def ref_flash_paged_attention(
    query_new, k_cache, v_cache, block_tables, seq_lens, cum_seq_lens_q, scale
):
    block_size = k_cache.shape[2]
    outputs = torch.zeros_like(query_new)
    num_seqs = len(cum_seq_lens_q) - 1
    for i in range(num_seqs):
        num_new = cum_seq_lens_q[i + 1].item() - cum_seq_lens_q[i].item()
        total_len = seq_lens[i].item()
        cache_len = total_len - num_new

        table = block_tables[i]
        keys_all, values_all = [], []
        for j in range(total_len):
            b_id = table[j // block_size].item()
            off = j % block_size
            keys_all.append(k_cache[b_id, :, off, :])
            values_all.append(v_cache[b_id, :, off, :])

        K = torch.stack(keys_all, dim=0) # 形状: (total_len, kv_heads, head_size)
        V = torch.stack(values_all, dim=0)
        Q = query_new[cum_seq_lens_q[i] : cum_seq_lens_q[i + 1], :, :] # 形状: (num_new, q_heads, head_size)

        # ================== 新增的 GQA/MQA 对齐逻辑 ==================
        num_q_heads = Q.shape[1]
        num_kv_heads = K.shape[1]
        if num_q_heads != num_kv_heads:
            assert num_q_heads % num_kv_heads == 0, "q_heads 必须是 kv_heads 的整数倍"
            num_groups = num_q_heads // num_kv_heads
            # 在 head 维度 (dim=1) 上复制，使 K, V 的形状变为 (total_len, q_heads, head_size)
            K = torch.repeat_interleave(K, num_groups, dim=1)
            V = torch.repeat_interleave(V, num_groups, dim=1)
        # ============================================================

        # 现在的维度一致了，可以安全执行 einsum
        scores = torch.einsum("qhd,khd->hqk", Q, K).float() * scale
        mask = torch.full((num_new, total_len), float("-inf"), device=Q.device)
        for q_idx in range(num_new):
            mask[q_idx, : cache_len + q_idx + 1] = 0.0

        scores = scores + mask.unsqueeze(0)
        attn_weights = torch.softmax(scores, dim=-1).to(Q.dtype)
        out = torch.einsum("hqk,khd->qhd", attn_weights, V)

        outputs[cum_seq_lens_q[i] : cum_seq_lens_q[i + 1], :, :] = out

    return outputs
# =====================================================================
# Test Operator Implementation
# =====================================================================

# num_seqs, q_heads, kv_heads, head_size, block_size, max_step_len, num_rounds,
# (1, 1, 1, 32, 8, 16, 1),

def test_flash_attention(
    handle,
    device,
    num_seqs,
    num_heads,
    num_kv_heads,
    head_size,
    block_size,
    max_step_len,
    num_rounds,
    dtype=InfiniDtype.F16,
    sync=None,
):
    print(
        f"Testing FlashPagedAttention on {InfiniDeviceNames[device]} "
        f"seqs:{num_seqs}, q_heads:{num_heads}, num_kv_heads:{num_kv_heads}, head_size:{head_size}, "
        f"block_size:{block_size}, max_step_len:{max_step_len}, num_rounds:{num_rounds}, dtype:{InfiniDtypeNames[dtype]}"
    )

    # Initialize persistent resources
    num_blocks = 2
    manager = SimpleCacheManager(num_blocks, block_size)
    scale1 = head_size**-0.5
    scaling_ = 1.0 / math.sqrt(float(head_size))
    scale = scaling_ * math.log2(math.e)

    k_cache = TestTensor((num_blocks, num_kv_heads, block_size, head_size), None, dtype, device)
    v_cache = TestTensor((num_blocks, num_kv_heads, block_size, head_size), None, dtype, device)

    for r in range(num_rounds):
        # query_lens_cpu = torch.randint(1, max_step_len + 1, (num_seqs,), dtype=torch.int32)
        query_lens_cpu = torch.randint(8, 9, (num_seqs,), dtype=torch.int32)
        q_total_tokens = query_lens_cpu.sum().item()
        q_packed_tensors = torch.zeros(q_total_tokens, num_heads, head_size)

        seq_lens_list = []
        all_block_tables = []
        cum_seq_lens_q_list = []
        cum_q_lens = 0

        for i in range(num_seqs):
            cum_seq_lens_q_list.append(cum_q_lens)
            cur_q_len = query_lens_cpu[i].item()
            table, total_len = manager.allocate_slots(i, cur_q_len)
            cur_seq_lens = total_len - cur_q_len
            seq_lens_list.append(total_len)
            all_block_tables.append(table)

            # Simulated KV insertion
            # k_new = torch.ones(cur_q_len, num_kv_heads, head_size) + 1
            # v_new = torch.ones(cur_q_len, num_kv_heads, head_size) + 2
            # q_val = torch.ones(cur_q_len, num_heads, head_size)

            k_new = torch.randn(cur_q_len, num_kv_heads, head_size)
            v_new = torch.randn(cur_q_len, num_kv_heads, head_size)
            q_val = torch.randn(cur_q_len, num_heads, head_size)

            # k 全同，v 不同，q 全1
            # k_new = torch.ones(cur_q_len, num_kv_heads, head_size)   # k 全1
            # v_new = torch.zeros(cur_q_len, num_kv_heads, head_size)
            # v_new[0] = 10.0   # v[0] = 10
            # v_new[1] = 30.0   # v[1] = 30
            # v_new[2] = 50.0   # v[2] = 50
            # q_val = torch.ones(cur_q_len, num_heads, head_size)

            q_packed_tensors[cum_q_lens : cum_q_lens + cur_q_len] = q_val

            cum_q_lens += cur_q_len

            for t in range(cur_q_len):
                logical_pos = cur_seq_lens + t
                b_id = table[logical_pos // block_size]
                off = logical_pos % block_size
                k_cache.torch_tensor()[b_id, :, off, :] = k_new[t]
                v_cache.torch_tensor()[b_id, :, off, :] = v_new[t]

        cum_seq_lens_q_list.append(cum_q_lens)
        k_cache.actual_tensor().copy_(k_cache._torch_tensor)
        v_cache.actual_tensor().copy_(v_cache._torch_tensor)

        # Wrap tensors for Infiniop
        q_new = TestTensor.from_torch(q_packed_tensors, dtype, device)
        out = TestTensor.from_torch(q_packed_tensors, dtype, device)
        out.actual_tensor().zero_()

        seq_lens_tt = TestTensor.from_torch(torch.tensor(seq_lens_list, dtype=torch.int32), InfiniDtype.I32, device)
        cum_seq_tt = TestTensor.from_torch(torch.tensor(cum_seq_lens_q_list, dtype=torch.int32), InfiniDtype.I32, device)

        max_blocks = max(len(t) for t in all_block_tables)
        padded_tables = [t + [-1] * (max_blocks - len(t)) for t in all_block_tables]
        block_tables_tt = TestTensor.from_torch(torch.tensor(padded_tables, dtype=torch.int32), InfiniDtype.I32, device)
        # q = parse_tensor_file("/home/dist/InfiniLM/xout/q")
        # k = parse_tensor_file("/home/dist/InfiniLM/xout/k")
        # v = parse_tensor_file("/home/dist/InfiniLM/xout/v")
        # block_table = parse_tensor_file("/home/dist/InfiniLM/xout/block_table")
        # total_sequence_length = parse_tensor_file("/home/dist/InfiniLM/xout/total_sequence_length")
        # input_offsets = parse_tensor_file("/home/dist/InfiniLM/xout/input_offsets")
        # mtt_task = parse_tensor_file("/home/dist/InfiniLM/xout/mtt_task")
        # attn_out = parse_tensor_file("/home/dist/InfiniLM/xout/attn_out")
        
        
        # q_new = TestTensor.from_torch(q, InfiniDtype.BF16, device)
        # k_cache = TestTensor.from_torch(k, InfiniDtype.BF16, device)
        # v_cache = TestTensor.from_torch(v, InfiniDtype.BF16, device)
        # block_tables_tt = TestTensor.from_torch(block_table, InfiniDtype.I32, device)
        # seq_lens_tt = TestTensor.from_torch(total_sequence_length, InfiniDtype.I32, device)
        # cum_seq_tt = TestTensor.from_torch(input_offsets, InfiniDtype.I32, device)
        # metadata = TestTensor.from_torch(mtt_task, InfiniDtype.I32, device)
        # out_torch = torch.zeros_like(attn_out)
        # out = TestTensor.from_torch(out_torch, dtype, device)
        # attn_out_testtensor = TestTensor.from_torch(attn_out, InfiniDtype.BF16, device)
        # Reference output
        ans = ref_flash_paged_attention(
            q_new.torch_tensor(),
            k_cache.torch_tensor(),
            v_cache.torch_tensor(),
            block_tables_tt.torch_tensor(),
            seq_lens_tt.torch_tensor(),
            cum_seq_tt.torch_tensor(),
            scale1
        )

        # Create descriptor
        descriptor = infiniopOperatorDescriptor_t()
        check_error(LIBINFINIOP.infiniopCreatePagedAttentionPrefillDescriptor(
            handle,
            ctypes.byref(descriptor),
            out.descriptor,
            q_new.descriptor,
            k_cache.descriptor,
            v_cache.descriptor,
            block_tables_tt.descriptor,
            seq_lens_tt.descriptor,
            cum_seq_tt.descriptor,
            None,   # alibi slopes
            scale
        ))

        workspace_size = c_uint64(128 * 1024 * 1024)
        check_error(LIBINFINIOP.infiniopGetPagedAttentionPrefillWorkspaceSize(descriptor, ctypes.byref(workspace_size)))
        workspace = TestWorkspace(workspace_size.value, device)

        # meta_size = 32000 * 8                # 16000 个 int32，每个 4 bytes = 64000 bytes
        # metadata = TestWorkspace(meta_size, device)
        metadata = TestTensor.from_torch(torch.tensor([0]*(16000), dtype=torch.int32), InfiniDtype.I32, device)

        stream = torch.musa.current_stream()
        cuda_stream_ptr = ctypes.c_void_p(stream.musa_stream)
        # meta
        # print("cum_seq_tt:", cum_seq_tt.actual_tensor())
        # print("seq_lens_tt:", seq_lens_tt.actual_tensor())
        print("num_seqs:", num_seqs, "num_heads:", num_heads, "num_kv_heads:", num_kv_heads)
        check_error(LIBINFINIOP.infiniopPagedAttentionPrefill_meta(
            cum_seq_tt.data(),   # cu_seq_q_lens
            seq_lens_tt.data(),  # seq_kv_lens
            metadata.data(),
            num_seqs,
            num_heads,
            num_kv_heads,
            64,
            cuda_stream_ptr
        ))
         
        size_torch = [
            q_new.shape[0], q_new.shape[1], q_new.shape[2],
            k_cache.shape[0], k_cache.shape[1], k_cache.shape[2],
            out.shape[2],
            block_tables_tt.shape[0], block_tables_tt.shape[1],
            metadata.shape[0]
        ]

        # 提取步长（每个维度的步长）
        # (num_blocks, num_kv_heads, block_size, head_size)
        stride_torch = [
            out.strides[0], out.strides[1],
            # k_cache.strides[0], k_cache.strides[2],
            num_kv_heads*block_size*head_size, head_size,
            q_new.strides[0], q_new.strides[1]
        ]
        
        size = torch.tensor(size_torch, dtype=torch.int32).contiguous().cpu()
        stride = torch.tensor(stride_torch, dtype=torch.int32).contiguous().cpu()
        
        # size_ptr = ctypes.cast(size.data_ptr(), ctypes.POINTER(ctypes.c_int32))
        # stride_ptr = ctypes.cast(stride.data_ptr(), ctypes.POINTER(ctypes.c_int32))
        # Run operator

        check_error(LIBINFINIOP.infiniopPagedAttentionPrefill(
            descriptor,
            workspace.data(),
            workspace_size.value,
            out.data(),
            q_new.data(),
            k_cache.data(),
            v_cache.data(),
            block_tables_tt.data(),
            metadata.data(),  # attn metadata
            cum_seq_tt.data(),
            None,
            cuda_stream_ptr,  # stream
            scale,
            size.data_ptr(),
            stride.data_ptr()
        ))

        print("block_tables:", block_tables_tt.torch_tensor())
        print("seq_lens:", seq_lens_tt.torch_tensor())
        print("cum_seq:", cum_seq_tt.torch_tensor())

        # print("out.actual_tensor():")
        # print(out.actual_tensor())

        # print("ans:")
        # print(ans)
        
        # Validation
        atol, rtol = get_tolerance(_TOLERANCE_MAP, dtype)
        if DEBUG:
            debug(out.actual_tensor(), ans, atol=atol, rtol=rtol)

        assert torch.allclose(out.actual_tensor(), ans, atol=atol, rtol=rtol)

        # Destroy descriptor
        check_error(LIBINFINIOP.infiniopDestroyPagedAttentionPrefillDescriptor(descriptor))

# =====================================================================
# Main Execution
# =====================================================================
if __name__ == "__main__":
    args = get_args()
    DEBUG = args.debug
    PROFILE = args.profile
    NUM_PRERUN = args.num_prerun
    NUM_ITERATIONS = args.num_iterations

    for device in get_test_devices(args):
        test_operator(device, test_flash_attention, _TEST_CASES, _TENSOR_DTYPES)

    print("\033[92mFlashPagedAttention test passed!\033[0m")
