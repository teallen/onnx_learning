# ONNX 模型部署与推理加速 - 最小示例

这是一个用于学习 ONNX 模型部署和推理加速的最小示例项目。

## 📋 项目简介

本项目展示了完整的机器学习模型部署流程：
1. **训练模型** - 使用 PyTorch 训练一个简单的神经网络
2. **导出 ONNX** - 将 PyTorch 模型转换为 ONNX 格式
3. **推理加速** - 使用 ONNX Runtime 进行高效推理

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

**依赖包说明：**
- `torch` - PyTorch 深度学习框架
- `onnx` - ONNX 模型格式库
- `onnxruntime` - ONNX 推理引擎
- `numpy` - 数值计算库

### 2. 训练并导出模型

```bash
python train_and_export.py
```

这个脚本会：
- 创建一个简单的三层神经网络（用于二分类）
- 使用随机数据训练模型
- 将训练好的模型导出为 `model.onnx`
- 验证 ONNX 模型的有效性

### 3. 运行推理

```bash
python inference.py
```

这个脚本会：
- 加载 ONNX 模型
- 执行单样本推理
- 执行批量推理
- 对比优化前后的性能差异

## 📊 项目结构

```
onnx_learning/
├── README.md              # 项目说明文档
├── requirements.txt       # Python 依赖
├── train_and_export.py    # 模型训练和导出脚本
├── inference.py           # ONNX 推理脚本
└── model.onnx            # 导出的 ONNX 模型（运行后生成）
```

## 🎯 核心知识点

### ONNX 的优势

1. **跨平台** - 一次导出，到处运行
2. **框架无关** - 支持 PyTorch、TensorFlow 等多种框架
3. **高性能** - ONNX Runtime 针对推理进行了深度优化
4. **易部署** - 无需依赖原始训练框架

### 推理加速技术

本项目展示了几种常见的推理加速方法：

#### 1. 图优化（Graph Optimization）
```python
sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
```
- 常量折叠
- 算子融合
- 冗余节点消除

#### 2. 多线程并行
```python
sess_options.intra_op_num_threads = 4  # 算子内并行
sess_options.inter_op_num_threads = 4  # 算子间并行
```

#### 3. 执行提供者（Execution Providers）
- **CPUExecutionProvider** - CPU 执行
- **CUDAExecutionProvider** - GPU 加速（需要 CUDA）
- **TensorRTExecutionProvider** - NVIDIA TensorRT 加速
- **OpenVINOExecutionProvider** - Intel OpenVINO 加速

#### 4. 批量推理
使用更大的 batch size 可以提高吞吐量：
```python
batch_input = np.random.randn(8, 10)  # batch_size=8
```

## 🔧 进阶优化

### 使用 GPU 加速

如果你有 NVIDIA GPU，可以安装支持 CUDA 的版本：

```bash
pip install onnxruntime-gpu
```

ONNX Runtime 会自动检测并使用 GPU。

### 模型量化

可以使用量化技术进一步压缩模型和加速推理：

```python
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic

# 动态量化
quantize_dynamic("model.onnx", "model_quantized.onnx")
```

### 使用 TensorRT

在 NVIDIA GPU 上，可以使用 TensorRT 获得更好的性能：

```python
providers = [
    ('TensorrtExecutionProvider', {
        'trt_max_workspace_size': 2147483648,  # 2GB
    }),
    'CUDAExecutionProvider',
    'CPUExecutionProvider'
]
session = ort.InferenceSession("model.onnx", providers=providers)
```

## 📈 性能测试

运行 `inference.py` 会输出性能对比：

```
【未优化版本】
  平均推理时间: 0.0523 毫秒/次
  吞吐量: 19120.45 样本/秒

【优化版本】
  平均推理时间: 0.0234 毫秒/次
  吞吐量: 42735.04 样本/秒

加速比: 2.23x
性能提升: 123.4%
```

## 🎓 学习资源

- [ONNX 官方文档](https://onnx.ai/)
- [ONNX Runtime 文档](https://onnxruntime.ai/)
- [PyTorch ONNX 导出教程](https://pytorch.org/tutorials/advanced/super_resolution_with_onnxruntime.html)

## 📝 注意事项

1. 模型导出时需要指定 `opset_version`，建议使用 11 或更高版本
2. 使用动态轴（dynamic_axes）可以支持不同的 batch size
3. 推理前需要将数据转换为 `np.float32` 类型
4. 第一次推理通常较慢（包含初始化），建议进行预热（warm-up）

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License
