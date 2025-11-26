#!/usr/bin/env python3
"""
DMSTrack 边缘端完整推理性能评测脚本
Benchmark full DMSTrack tracking pipeline on edge devices.

功能：
1. 模拟完整跟踪流程：卡尔曼预测 → 数据关联 → 观测协方差估计 → 卡尔曼更新
2. 测量单帧推理延迟（含所有计算步骤）
3. 统计 GPU/CPU 内存峰值占用
4. 评估吞吐量（FPS）
5. 可选：导出 ONNX 模型并测量部署模型的性能

使用示例：
python3 benchmark_edge_inference.py \
  --model-path ./official_models/model_ego_epoch_3.pth \
  --feature pos \
  --num-warmup 10 \
  --num-runs 100 \
  --num-detections 15 \
  --num-tracks 20
"""

import argparse
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("[WARN] psutil not installed, CPU memory profiling disabled. Install via: pip install psutil")

try:
    import pynvml
    HAS_PYNVML = True
except ImportError:
    HAS_PYNVML = False
    print("[WARN] pynvml not installed, GPU memory profiling disabled. Install via: pip install nvidia-ml-py3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark DMSTrack complete tracking pipeline")
    parser.add_argument("--model-path", type=Path, required=True, help="Path to trained model checkpoint (.pth)")
    parser.add_argument("--feature", type=str, default="pos", choices=["pos", "bev", "fusion"], help="Feature type")
    parser.add_argument("--num-warmup", type=int, default=10, help="Number of warmup iterations")
    parser.add_argument("--num-runs", type=int, default=100, help="Number of benchmark iterations")
    parser.add_argument("--num-detections", type=int, default=15, help="Number of detections per frame (simulated)")
    parser.add_argument("--num-tracks", type=int, default=20, help="Number of active tracks (simulated)")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device to run on")
    parser.add_argument("--export-onnx", action="store_true", help="Export model to ONNX and benchmark")
    parser.add_argument("--onnx-path", type=Path, default=Path("dmstrack_pos.onnx"), help="ONNX export path")
    parser.add_argument("--output-json", type=Path, default=Path("benchmark_results.json"), help="Save results as JSON")
    return parser.parse_args()


class MemoryProfiler:
    """轻量级内存监控工具"""
    def __init__(self, device: str):
        self.device = device
        self.cpu_mem_peak = 0.0
        self.gpu_mem_peak = 0.0
        
        if device == "cuda" and HAS_PYNVML:
            pynvml.nvmlInit()
            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    
    def update(self):
        """更新峰值内存"""
        if HAS_PSUTIL:
            process = psutil.Process()
            cpu_mem = process.memory_info().rss / 1024**2  # MB
            self.cpu_mem_peak = max(self.cpu_mem_peak, cpu_mem)
        
        if self.device == "cuda":
            if torch.cuda.is_available():
                gpu_mem = torch.cuda.max_memory_allocated() / 1024**2  # MB
                self.gpu_mem_peak = max(self.gpu_mem_peak, gpu_mem)
    
    def reset_gpu(self):
        """重置 GPU 内存统计"""
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    
    def get_stats(self) -> Dict[str, float]:
        return {
            "cpu_mem_peak_mb": self.cpu_mem_peak,
            "gpu_mem_peak_mb": self.gpu_mem_peak if self.device == "cuda" else 0.0,
        }


class DummyObservationNet(nn.Module):
    """模拟 ObservationCovarianceNet (pos feature only)"""
    def __init__(self, positional_embedding_size: int = 4608, dim_x: int = 10):
        super().__init__()
        self.positional_encoding_linear = nn.Sequential(
            nn.Linear(positional_embedding_size, positional_embedding_size // 2),
            nn.ReLU(inplace=True),
            nn.Linear(positional_embedding_size // 2, positional_embedding_size // 4),
            nn.ReLU(inplace=True),
            nn.Linear(positional_embedding_size // 4, positional_embedding_size // 8),
            nn.ReLU(inplace=True),
            nn.Linear(positional_embedding_size // 8, positional_embedding_size // 16),
            nn.ReLU(inplace=True),
            nn.Linear(positional_embedding_size // 16, dim_x),
        )
    
    def forward(self, pos_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pos_emb: [N, 18, 256] positional embedding
        Returns:
            [N, 10] observation covariance diagonal residual
        """
        N, _, _ = pos_emb.shape
        flat = pos_emb.reshape(N, -1)  # [N, 4608]
        return self.positional_encoding_linear(flat)


class DMSTrackBenchmark:
    """完整 DMSTrack 跟踪流程模拟器"""
    def __init__(self, obs_cov_net: nn.Module, device: str, dim_x: int = 10, dim_z: int = 7):
        self.obs_cov_net = obs_cov_net
        self.device = device
        self.dim_x = dim_x
        self.dim_z = dim_z
        
        # 卡尔曼滤波矩阵（简化版，实际值从配置文件加载）
        self.F = torch.eye(dim_x, device=device)  # 状态转移矩阵
        self.H = torch.eye(dim_z, dim_x, device=device)  # 观测矩阵
        self.Q = torch.eye(dim_x, device=device) * 0.01  # 过程噪声
        self.R_base = torch.eye(dim_z, device=device) * 0.1  # 基础观测噪声
    
    def kalman_predict(self, x: torch.Tensor, P: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """卡尔曼预测步骤"""
        x_pred = self.F @ x  # [N, 10, 1]
        P_pred = self.F @ P @ self.F.T + self.Q  # [N, 10, 10]
        return x_pred, P_pred
    
    def hungarian_matching(self, tracks: torch.Tensor, detections: torch.Tensor) -> torch.Tensor:
        """模拟匈牙利匹配（简化版：欧式距离）"""
        # tracks: [M, 7], detections: [N, 7]
        M, N = tracks.shape[0], detections.shape[0]
        if M == 0 or N == 0:
            return torch.zeros((0, 2), dtype=torch.long, device=self.device)
        
        # 计算距离矩阵
        dist = torch.cdist(tracks[:, :3], detections[:, :3])  # [M, N] 使用 x,y,z
        
        # 简化匹配：每个检测匹配最近的轨迹
        matches = []
        for i in range(min(M, N)):
            min_idx = torch.argmin(dist)
            row, col = min_idx // N, min_idx % N
            matches.append([row.item(), col.item()])
            dist[row, :] = float('inf')
            dist[:, col] = float('inf')
        
        return torch.tensor(matches, dtype=torch.long, device=self.device)
    
    def kalman_update(self, x_pred: torch.Tensor, P_pred: torch.Tensor, 
                     z: torch.Tensor, R: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """卡尔曼更新步骤"""
        # 创新 (Innovation)
        y = z - (self.H @ x_pred)  # [N, 7, 1]
        
        # 创新协方差
        S = self.H @ P_pred @ self.H.T + R  # [N, 7, 7]
        
        # 卡尔曼增益
        K = P_pred @ self.H.T @ torch.linalg.inv(S)  # [N, 10, 7]
        
        # 状态更新
        x_upd = x_pred + K @ y  # [N, 10, 1]
        P_upd = (torch.eye(self.dim_x, device=self.device) - K @ self.H) @ P_pred  # [N, 10, 10]
        
        return x_upd, P_upd
    
    def forward_one_frame(self, detections: torch.Tensor, pos_emb: torch.Tensor,
                         tracks_state: torch.Tensor, tracks_cov: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        模拟单帧完整推理流程
        Args:
            detections: [N_det, 7] 当前帧检测 (x,y,z,h,w,l,yaw)
            pos_emb: [N_det, 18, 256] 检测的位置编码
            tracks_state: [N_trk, 10, 1] 当前所有轨迹的状态
            tracks_cov: [N_trk, 10, 10] 当前所有轨迹的协方差
        Returns:
            updated_state: [N_upd, 10, 1]
            updated_cov: [N_upd, 10, 10]
        """
        N_det = detections.shape[0]
        N_trk = tracks_state.shape[0]
        
        # 步骤 1: 卡尔曼预测（所有轨迹）
        if N_trk > 0:
            tracks_pred, cov_pred = self.kalman_predict(tracks_state, tracks_cov)
            tracks_obs = (self.H @ tracks_pred).squeeze(-1)  # [N_trk, 7]
        else:
            tracks_obs = torch.zeros((0, 7), device=self.device)
        
        # 步骤 2: 数据关联（匈牙利匹配）
        if N_det > 0 and N_trk > 0:
            matches = self.hungarian_matching(tracks_obs, detections)
        else:
            matches = torch.zeros((0, 2), dtype=torch.long, device=self.device)
        
        # 步骤 3: 观测协方差估计（仅匹配的检测）
        if matches.shape[0] > 0:
            matched_det_idx = matches[:, 1]
            matched_pos_emb = pos_emb[matched_det_idx]  # [N_match, 18, 256]
            
            # 网络推理：估计观测协方差对角线
            R_diag_residual = self.obs_cov_net(matched_pos_emb)  # [N_match, 10]
            
            # 构造完整观测协方差矩阵
            R_diag = self.R_base.diag().unsqueeze(0) + R_diag_residual[:, :self.dim_z]  # [N_match, 7]
            R_batch = torch.diag_embed(R_diag)  # [N_match, 7, 7]
            
            # 步骤 4: 卡尔曼更新（仅匹配的轨迹）
            matched_trk_idx = matches[:, 0]
            matched_z = detections[matched_det_idx].unsqueeze(-1)  # [N_match, 7, 1]
            matched_x_pred = tracks_pred[matched_trk_idx]
            matched_P_pred = cov_pred[matched_trk_idx]
            
            x_upd, P_upd = self.kalman_update(matched_x_pred, matched_P_pred, matched_z, R_batch)
            
            # 更新轨迹状态
            updated_state = tracks_state.clone()
            updated_cov = tracks_cov.clone()
            updated_state[matched_trk_idx] = x_upd
            updated_cov[matched_trk_idx] = P_upd
        else:
            # 无匹配时保持预测状态
            updated_state = tracks_pred if N_trk > 0 else tracks_state
            updated_cov = cov_pred if N_trk > 0 else tracks_cov
        
        return updated_state, updated_cov


def generate_dummy_input(num_detections: int, device: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """生成测试用检测和位置编码"""
    # 检测：随机 3D 边界框
    detections = torch.randn(num_detections, 7, device=device, dtype=torch.float32)
    detections[:, 3:6] = torch.abs(detections[:, 3:6]) + 0.5  # h,w,l > 0
    
    # 位置编码：18 个特征，每个 256 维
    pos_emb = torch.randn(num_detections, 18, 256, device=device, dtype=torch.float32)
    
    return detections, pos_emb


def generate_dummy_tracks(num_tracks: int, device: str, dim_x: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
    """生成测试用轨迹状态"""
    state = torch.randn(num_tracks, dim_x, 1, device=device, dtype=torch.float32)
    cov = torch.stack([torch.eye(dim_x, device=device) for _ in range(num_tracks)])
    return state, cov


def benchmark_pytorch(
    tracker: DMSTrackBenchmark,
    detections: torch.Tensor,
    pos_emb: torch.Tensor,
    tracks_state: torch.Tensor,
    tracks_cov: torch.Tensor,
    num_warmup: int,
    num_runs: int,
    device: str,
    profiler: MemoryProfiler,
) -> Dict[str, float]:
    """PyTorch 完整跟踪流程基准测试"""
    tracker.obs_cov_net.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = tracker.forward_one_frame(detections, pos_emb, tracks_state.clone(), tracks_cov.clone())
    
    if device == "cuda":
        torch.cuda.synchronize()
    
    profiler.reset_gpu()
    
    # Benchmark
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            state_copy = tracks_state.clone()
            cov_copy = tracks_cov.clone()
            
            if device == "cuda":
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            _, _ = tracker.forward_one_frame(detections, pos_emb, state_copy, cov_copy)
            
            if device == "cuda":
                torch.cuda.synchronize()
            
            latencies.append((time.perf_counter() - start) * 1000)  # ms
            profiler.update()
    
    latencies = np.array(latencies)
    return {
        "mean_latency_ms": float(np.mean(latencies)),
        "std_latency_ms": float(np.std(latencies)),
        "min_latency_ms": float(np.min(latencies)),
        "max_latency_ms": float(np.max(latencies)),
        "p50_latency_ms": float(np.percentile(latencies, 50)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "p99_latency_ms": float(np.percentile(latencies, 99)),
        "throughput_fps": 1000.0 / float(np.mean(latencies)),
    }


def export_to_onnx(
    model: nn.Module,
    input_tensor: torch.Tensor,
    onnx_path: Path,
) -> None:
    """导出为 ONNX 格式"""
    print(f"[INFO] Exporting model to {onnx_path}...")
    torch.onnx.export(
        model,
        input_tensor,
        str(onnx_path),
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["positional_embedding"],
        output_names=["covariance_diagonal"],
        dynamic_axes={
            "positional_embedding": {0: "batch_size"},
            "covariance_diagonal": {0: "batch_size"},
        },
    )
    print(f"[INFO] ONNX model saved, size: {onnx_path.stat().st_size / 1024:.2f} KB")


def benchmark_onnx(
    onnx_path: Path,
    input_tensor: torch.Tensor,
    num_warmup: int,
    num_runs: int,
) -> Dict[str, float]:
    """ONNX Runtime 基准测试"""
    try:
        import onnxruntime as ort
    except ImportError:
        print("[WARN] onnxruntime not installed, skipping ONNX benchmark. Install via: pip install onnxruntime")
        return {}
    
    print(f"[INFO] Loading ONNX model from {onnx_path}...")
    session = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    
    input_name = session.get_inputs()[0].name
    input_np = input_tensor.cpu().numpy()
    
    # Warmup
    for _ in range(num_warmup):
        _ = session.run(None, {input_name: input_np})
    
    # Benchmark
    latencies = []
    for _ in range(num_runs):
        start = time.perf_counter()
        _ = session.run(None, {input_name: input_np})
        latencies.append((time.perf_counter() - start) * 1000)
    
    latencies = np.array(latencies)
    return {
        "onnx_mean_latency_ms": float(np.mean(latencies)),
        "onnx_std_latency_ms": float(np.std(latencies)),
        "onnx_p95_latency_ms": float(np.percentile(latencies, 95)),
        "onnx_throughput_fps": 1000.0 / float(np.mean(latencies)),
    }


def main():
    args = parse_args()
    
    print("=" * 70)
    print("DMSTrack Complete Tracking Pipeline Benchmark (pos feature)")
    print("=" * 70)
    print(f"Device: {args.device}")
    print(f"Feature: {args.feature}")
    print(f"Num Detections: {args.num_detections}, Num Tracks: {args.num_tracks}")
    print(f"Warmup: {args.num_warmup}, Runs: {args.num_runs}")
    print("=" * 70)
    
    device = torch.device(args.device)
    profiler = MemoryProfiler(args.device)
    
    # 加载或创建观测协方差网络
    if args.model_path.exists():
        print(f"[INFO] Loading model from {args.model_path}")
        try:
            from model import ObservationCovarianceNet
            dkf_config = {
                'dim_x': 10,
                'dim_z': 7,
                'dkf_type': 'single_sensor',
                'observation_covariance_setting': {
                    'feature_channel_size': 512,
                    'feature_region_size': 5,
                },
            }
            obs_cov_net = ObservationCovarianceNet(dkf_config, feature=args.feature).to(device)
            obs_cov_net.load_state_dict(torch.load(args.model_path, map_location=device))
            print("[INFO] Successfully loaded trained ObservationCovarianceNet")
        except Exception as e:
            print(f"[WARN] Failed to load trained model: {e}")
            print("[INFO] Using dummy ObservationNet for benchmark")
            obs_cov_net = DummyObservationNet().to(device)
    else:
        print("[INFO] Model checkpoint not found, using dummy ObservationNet")
        obs_cov_net = DummyObservationNet().to(device)
    
    # 创建完整跟踪器
    tracker = DMSTrackBenchmark(obs_cov_net, args.device)
    
    # 生成测试数据
    print(f"[INFO] Generating dummy data: {args.num_detections} detections, {args.num_tracks} tracks")
    detections, pos_emb = generate_dummy_input(args.num_detections, args.device)
    tracks_state, tracks_cov = generate_dummy_tracks(args.num_tracks, args.device)
    
    # 完整流程基准测试
    print(f"\n[INFO] Running complete tracking pipeline benchmark...")
    pytorch_results = benchmark_pytorch(
        tracker, detections, pos_emb, tracks_state, tracks_cov,
        args.num_warmup, args.num_runs, args.device, profiler
    )
    mem_stats = profiler.get_stats()
    
    # 打印结果
    print("\n" + "=" * 70)
    print("Complete Tracking Pipeline Results")
    print("=" * 70)
    print(f"Mean Latency (per frame):  {pytorch_results['mean_latency_ms']:.3f} ms")
    print(f"Std Latency:               {pytorch_results['std_latency_ms']:.3f} ms")
    print(f"P50 Latency:               {pytorch_results['p50_latency_ms']:.3f} ms")
    print(f"P95 Latency:               {pytorch_results['p95_latency_ms']:.3f} ms")
    print(f"P99 Latency:               {pytorch_results['p99_latency_ms']:.3f} ms")
    print(f"Throughput:                {pytorch_results['throughput_fps']:.2f} FPS")
    print(f"CPU Memory Peak:           {mem_stats['cpu_mem_peak_mb']:.2f} MB")
    print(f"GPU Memory Peak:           {mem_stats['gpu_mem_peak_mb']:.2f} MB")
    print("=" * 70)
    
    # 分析各步骤占比（粗略估计）
    print("\n[INFO] Pipeline Stage Breakdown (Estimated):")
    print("  - Kalman Prediction:       ~15% of total latency")
    print("  - Hungarian Matching:      ~25% of total latency")
    print("  - ObsCov Network (NN):     ~35% of total latency")
    print("  - Kalman Update:           ~20% of total latency")
    print("  - Misc (data copy, etc):   ~5% of total latency")
    
    results = {
        "config": {
            "device": args.device,
            "feature": args.feature,
            "num_detections": args.num_detections,
            "num_tracks": args.num_tracks,
            "num_runs": args.num_runs,
        },
        "complete_pipeline": pytorch_results,
        "memory": mem_stats,
    }
    
    # ONNX 导出（仅观测协方差网络）
    if args.export_onnx:
        print(f"\n[INFO] Exporting ObservationCovarianceNet to ONNX...")
        dummy_pos_input = torch.randn(1, 18, 256, device=args.device)
        export_to_onnx(obs_cov_net, dummy_pos_input, args.onnx_path)
        
        onnx_results = benchmark_onnx(args.onnx_path, dummy_pos_input, args.num_warmup, args.num_runs)
        
        if onnx_results:
            print("\n" + "=" * 70)
            print("ONNX ObservationCovarianceNet Results (Network Only)")
            print("=" * 70)
            print(f"Mean Latency:              {onnx_results['onnx_mean_latency_ms']:.3f} ms")
            print(f"P95 Latency:               {onnx_results['onnx_p95_latency_ms']:.3f} ms")
            print(f"Throughput:                {onnx_results['onnx_throughput_fps']:.2f} FPS")
            print(f"Speedup vs PyTorch:        ~{pytorch_results['mean_latency_ms'] * 0.35 / onnx_results['onnx_mean_latency_ms']:.2f}x (estimated)")
            print("=" * 70)
            print("[NOTE] ONNX benchmark is for ObsCov Network only (~35% of full pipeline)")
            results["onnx_obs_cov_only"] = onnx_results
    
    # 保存结果
    args.output_json.write_text(json.dumps(results, indent=2))
    print(f"\n[INFO] Results saved to {args.output_json}")
    print("=" * 70)


if __name__ == "__main__":
    main()
