import torch
import re

def parse_tensor_file(filepath):
    """
    解析tensor文件，返回PyTorch tensor
    
    文件格式:
    第一行: Tensor: shape[ ... ] strides[ ... ] dtype=... device=...
    后续行: 数据，空格分隔，可能跨多行
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    if not lines:
        return None
    
    # 解析第一行获取元数据
    first_line = lines[0].strip()
    
    # 提取shape
    shape_match = re.search(r'shape\[\s*(.*?)\s*\]', first_line)
    if not shape_match:
        raise ValueError("无法解析shape信息")
    shape = tuple(map(int, shape_match.group(1).split()))
    
    # 提取dtype
    dtype_match = re.search(r'dtype=(\w+)', first_line)
    if not dtype_match:
        raise ValueError("无法解析dtype信息")
    dtype_str = dtype_match.group(1)
    
    # 映射dtype字符串到PyTorch类型
    dtype_map = {
        'I32': torch.int32,
        'I64': torch.int64,
        'F32': torch.float32,
        'F64': torch.float64,
        'BF16': torch.bfloat16,
        'F16': torch.float16,
        'U8': torch.uint8,
        'I8': torch.int8,
        'BOOL': torch.bool,
    }
    dtype = dtype_map.get(dtype_str)
    if dtype is None:
        raise ValueError(f"不支持的数据类型: {dtype_str}")
    
    # 提取device（可选）
    device_match = re.search(r'device=(\S+)', first_line)
    device = device_match.group(1) if device_match else 'cpu'
    
    # 提取所有数据（跳过第一行）
    data_lines = lines[1:]
    data_str = ' '.join(line.strip() for line in data_lines if line.strip())
    
    # 将数据转换为list of strings，然后创建tensor
    data_list = [x for x in data_str.split() if x]
    
    # 验证数据数量是否与shape一致
    expected_size = torch.prod(torch.tensor(shape)).item()
    if len(data_list) != expected_size:
        raise ValueError(f"数据数量不匹配: 期望 {expected_size}, 实际 {len(data_list)}")
    
    # 对于bfloat16，需要先创建float32 tensor再转换
    if dtype == torch.bfloat16:
        # 先转为float32
        float_values = [float(x) for x in data_list]
        tensor = torch.tensor(float_values, dtype=torch.float32, device="musa:0")
        tensor = tensor.to(dtype=torch.bfloat16)
    else:
        # 其他类型直接转换
        # 根据数据类型选择合适的转换
        if dtype in [torch.int32, torch.int64, torch.int8, torch.uint8]:
            values = [int(x) for x in data_list]
        elif dtype == torch.bool:
            values = [x.lower() in ['true', '1', 't'] for x in data_list]
        else:
            values = [float(x) for x in data_list]
        
        tensor = torch.tensor(values, dtype=dtype, device="musa:0")
    
    # reshape
    tensor = tensor.reshape(shape)
    
    return tensor

# # 使用示例
# if __name__ == "__main__":
#     # 示例1: int32数据
#     print("示例1 - int32:")
#     tensor = parse_tensor_file("/home/dist/InfiniLM/xout/mtt_task")
#     print(f"Shape: {tensor.shape}")
#     print(f"Dtype: {tensor.dtype}")
#     print(f"Device: {tensor.device}")
#     print(f"Data: {tensor}")
    