#!/usr/bin/env python3
"""
使用 ONNX Runtime 进行模型推理
展示如何加速推理的不同方法
"""

import onnxruntime as ort
import numpy as np
import time


def create_onnx_session(model_path="model.onnx", use_optimization=True):
    """
    创建 ONNX Runtime 推理会话
    
    Args:
        model_path: ONNX 模型文件路径
        use_optimization: 是否使用优化选项
    """
    # 设置会话选项以优化性能
    sess_options = ort.SessionOptions()
    
    if use_optimization:
        # 启用所有优化
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # 设置线程数（根据 CPU 核心数调整）
        sess_options.intra_op_num_threads = 4
        sess_options.inter_op_num_threads = 4
        
        print("✓ 已启用图优化和多线程")
    else:
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        print("✗ 未启用优化")
    
    # 创建推理会话
    # 可以指定执行提供者 (Execution Providers) 来加速:
    # - 'CUDAExecutionProvider': 使用 CUDA (GPU)
    # - 'CPUExecutionProvider': 使用 CPU
    providers = ['CPUExecutionProvider']  # 默认使用 CPU
    
    # 如果有 GPU，可以尝试使用 CUDA
    available_providers = ort.get_available_providers()
    print(f"可用的执行提供者: {available_providers}")
    
    if 'CUDAExecutionProvider' in available_providers:
        providers.insert(0, 'CUDAExecutionProvider')
        print("✓ 将使用 GPU 加速")
    else:
        print("✓ 将使用 CPU")
    
    session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
    
    return session


def inference_single(session, input_data):
    """单次推理"""
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    result = session.run([output_name], {input_name: input_data})
    return result[0]


def benchmark_inference(session, num_runs=1000, batch_size=1):
    """
    性能基准测试
    
    Args:
        session: ONNX Runtime 会话
        num_runs: 运行次数
        batch_size: 批处理大小
    """
    print(f"\n开始性能测试 (运行 {num_runs} 次，批大小={batch_size})...")
    
    # 生成随机测试数据
    input_data = np.random.randn(batch_size, 10).astype(np.float32)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    # 预热（warm-up）
    for _ in range(10):
        session.run([output_name], {input_name: input_data})
    
    # 正式计时
    start_time = time.time()
    for _ in range(num_runs):
        session.run([output_name], {input_name: input_data})
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = (total_time / num_runs) * 1000  # 转换为毫秒
    throughput = num_runs * batch_size / total_time
    
    print(f"  总耗时: {total_time:.3f} 秒")
    print(f"  平均推理时间: {avg_time:.4f} 毫秒/次")
    print(f"  吞吐量: {throughput:.2f} 样本/秒")
    
    return avg_time


def compare_optimizations(model_path="model.onnx"):
    """比较不同优化级别的性能差异"""
    print("\n" + "=" * 60)
    print("性能对比测试")
    print("=" * 60)
    
    # 测试未优化版本
    print("\n【未优化版本】")
    session_no_opt = create_onnx_session(model_path, use_optimization=False)
    time_no_opt = benchmark_inference(session_no_opt, num_runs=1000)
    
    # 测试优化版本
    print("\n【优化版本】")
    session_opt = create_onnx_session(model_path, use_optimization=True)
    time_opt = benchmark_inference(session_opt, num_runs=1000)
    
    # 计算加速比
    speedup = time_no_opt / time_opt
    print(f"\n加速比: {speedup:.2f}x")
    print(f"性能提升: {(speedup - 1) * 100:.1f}%")


def main():
    model_path = "model.onnx"
    
    print("=" * 60)
    print("ONNX Runtime 推理示例")
    print("=" * 60 + "\n")
    
    # 1. 创建推理会话
    print("步骤 1: 创建 ONNX Runtime 会话...")
    session = create_onnx_session(model_path, use_optimization=True)
    print(f"✓ 会话创建成功\n")
    
    # 2. 打印模型信息
    print("步骤 2: 模型信息")
    print(f"  输入名称: {session.get_inputs()[0].name}")
    print(f"  输入形状: {session.get_inputs()[0].shape}")
    print(f"  输入类型: {session.get_inputs()[0].type}")
    print(f"  输出名称: {session.get_outputs()[0].name}")
    print(f"  输出形状: {session.get_outputs()[0].shape}\n")
    
    # 3. 执行推理
    print("步骤 3: 执行推理...")
    test_input = np.random.randn(1, 10).astype(np.float32)
    output = inference_single(session, test_input)
    print(f"  输入形状: {test_input.shape}")
    print(f"  输出形状: {output.shape}")
    print(f"  预测结果: {output}")
    print(f"  预测类别: {np.argmax(output)}\n")
    
    # 4. 批量推理
    print("步骤 4: 批量推理（batch_size=8）...")
    batch_input = np.random.randn(8, 10).astype(np.float32)
    batch_output = inference_single(session, batch_input)
    print(f"  批量输入形状: {batch_input.shape}")
    print(f"  批量输出形状: {batch_output.shape}")
    print(f"  预测类别: {np.argmax(batch_output, axis=1)}\n")
    
    # 5. 性能对比
    compare_optimizations(model_path)
    
    print("\n" + "=" * 60)
    print("推理完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
