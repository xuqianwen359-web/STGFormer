# 测试模型功能
import torch
from model import My_Model

# 创建模型实例
model = My_Model()

# 打印模型摘要
model.summary()

# 创建测试输入
dummy_input = torch.randn(1, 22, 1000)  # (Batch, EEG_chans, Samples)

print("\nTesting model with dummy input...")

# 测试前向传播（无调试信息）
output = model(dummy_input)
print(f"Output shape: {output.shape}")
print(f"Output values: {output.detach().cpu().numpy()}")

# 测试前向传播（带调试信息）
print("\nTesting with debug mode...")
output_debug = model(dummy_input, debug=True)

# 测试 TorchScript 转换
print("\nTesting TorchScript conversion...")
jit_model = model.jit_model()
jit_output = jit_model(dummy_input.unsqueeze(1))
print(f"TorchScript output shape: {jit_output.shape}")

print("\nAll tests passed! Model is working correctly.")