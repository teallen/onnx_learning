#!/usr/bin/env python3
"""
简单的神经网络模型训练和导出为 ONNX 格式
这是一个最小示例，用于学习 ONNX 部署流程
"""

import torch
import torch.nn as nn
import torch.onnx
import numpy as np


class SimpleNet(nn.Module):
    """简单的三层神经网络，用于二分类"""
    
    def __init__(self, input_size=10, hidden_size=64, output_size=2):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.softmax(x)
        return x


def train_simple_model():
    """训练一个简单的模型（这里用随机数据演示）"""
    print("步骤 1: 创建和训练模型...")
    
    model = SimpleNet(input_size=10, hidden_size=64, output_size=2)
    
    # 生成一些随机训练数据
    X_train = torch.randn(100, 10)
    y_train = torch.randint(0, 2, (100,))
    
    # 简单训练（仅用于演示）
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(50):
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch [{epoch+1}/50], Loss: {loss.item():.4f}")
    
    print("✓ 模型训练完成\n")
    return model


def export_to_onnx(model, onnx_path="model.onnx"):
    """将 PyTorch 模型导出为 ONNX 格式"""
    print("步骤 2: 导出模型到 ONNX 格式...")
    
    # 设置为评估模式
    model.eval()
    
    # 创建示例输入（batch_size=1, input_size=10）
    dummy_input = torch.randn(1, 10)
    
    # 导出模型
    torch.onnx.export(
        model,                      # 要导出的模型
        dummy_input,                # 示例输入
        onnx_path,                  # 输出文件路径
        export_params=True,         # 存储训练好的参数
        opset_version=11,           # ONNX 版本
        do_constant_folding=True,   # 优化常量折叠
        input_names=['input'],      # 输入名称
        output_names=['output'],    # 输出名称
        dynamic_axes={              # 动态轴（支持不同 batch size）
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✓ 模型已导出到: {onnx_path}\n")


def verify_onnx_model(onnx_path="model.onnx"):
    """验证导出的 ONNX 模型"""
    print("步骤 3: 验证 ONNX 模型...")
    
    import onnx
    
    # 加载 ONNX 模型
    onnx_model = onnx.load(onnx_path)
    
    # 检查模型格式是否正确
    onnx.checker.check_model(onnx_model)
    
    print("✓ ONNX 模型验证通过")
    print(f"  模型输入: {onnx_model.graph.input[0].name}")
    print(f"  模型输出: {onnx_model.graph.output[0].name}\n")


if __name__ == "__main__":
    print("=" * 60)
    print("ONNX 模型导出示例")
    print("=" * 60 + "\n")
    
    # 1. 训练模型
    model = train_simple_model()
    
    # 2. 导出为 ONNX
    export_to_onnx(model, "model.onnx")
    
    # 3. 验证 ONNX 模型
    verify_onnx_model("model.onnx")
    
    print("=" * 60)
    print("完成！现在可以运行 inference.py 进行推理")
    print("=" * 60)
