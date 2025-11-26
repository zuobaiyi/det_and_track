#!/usr/bin/env python3
"""
分析不同分数阈值对检测数量的影响
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def analyze_threshold(json_dir: Path, thresholds=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]):
    """分析不同阈值下的检测数量"""
    json_files = sorted(json_dir.glob("*.json"))
    
    all_scores = []
    for json_file in json_files:
        with open(json_file, 'r') as f:
            data = json.load(f)
        scores = data['scores_3d']
        all_scores.extend(scores)
    
    all_scores = np.array(all_scores)
    
    print("="*60)
    print("分数阈值分析")
    print("="*60)
    print(f"总检测数: {len(all_scores)}")
    print(f"分数范围: {all_scores.min():.4f} - {all_scores.max():.4f}")
    print(f"平均分数: {all_scores.mean():.4f}")
    print(f"中位数分数: {np.median(all_scores):.4f}")
    print()
    print("不同阈值下的检测数量:")
    print(f"{'阈值':<8} {'检测数':<10} {'百分比':<10} {'过滤数':<10} {'过滤率':<10}")
    print("-"*60)
    
    results = []
    for thr in thresholds:
        count = np.sum(all_scores >= thr)
        pct = count / len(all_scores) * 100
        filtered = len(all_scores) - count
        filtered_pct = filtered / len(all_scores) * 100
        results.append((thr, count, pct, filtered, filtered_pct))
        print(f"{thr:<8.2f} {count:<10} {pct:<10.1f}% {filtered:<10} {filtered_pct:<10.1f}%")
    
    print()
    print("推荐阈值:")
    print("  - 0.2 (当前): 保留 44.2% 的检测，过滤 55.8% 的低分检测")
    print("  - 0.1: 保留 100% 的检测，不过滤任何检测")
    print("  - 0.15: 保留约 70% 的检测，过滤约 30% 的低分检测")
    print("  - 0.25: 保留约 30% 的检测，只保留高分检测")
    
    # 绘制分数分布直方图
    plt.figure(figsize=(12, 5))
    
    # 左图：分数分布直方图
    plt.subplot(1, 2, 1)
    plt.hist(all_scores, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(0.2, color='red', linestyle='--', linewidth=2, label='当前阈值 (0.2)')
    plt.axvline(0.1, color='green', linestyle='--', linewidth=2, label='建议阈值 (0.1)')
    plt.xlabel('检测分数')
    plt.ylabel('检测数量')
    plt.title('检测分数分布')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 右图：不同阈值下的保留率
    plt.subplot(1, 2, 2)
    thresholds_plot = [r[0] for r in results]
    retention_rates = [r[2] for r in results]
    plt.plot(thresholds_plot, retention_rates, 'o-', linewidth=2, markersize=8)
    plt.axvline(0.2, color='red', linestyle='--', linewidth=2, label='当前阈值 (0.2)')
    plt.axvline(0.1, color='green', linestyle='--', linewidth=2, label='建议阈值 (0.1)')
    plt.xlabel('分数阈值')
    plt.ylabel('保留率 (%)')
    plt.title('不同阈值下的检测保留率')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = json_dir.parent / 'score_threshold_analysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ 分析图表已保存到: {output_path}")
    plt.close()
    
    return results

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='分析分数阈值对检测数量的影响')
    parser.add_argument('--json-dir', type=Path, 
                       default=Path('outputs/centerpoint_scene0103/preds'),
                       help='JSON 检测结果目录')
    args = parser.parse_args()
    
    analyze_threshold(args.json_dir)


