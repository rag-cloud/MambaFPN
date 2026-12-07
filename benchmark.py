"""MambaFPN 效率测试脚本 - 保存结果用于论文"""

import torch
import time
import json
import argparse
from pathlib import Path
from datetime import datetime

from mambafpn import MambaFPNModel


def benchmark_model(model, seq_lengths, batch_size=1, n_steps=100, device='cuda'):
    """
    测试模型在不同序列长度下的推理速度和内存
    
    Args:
        model: MambaFPN 模型
        seq_lengths: 测试的序列长度列表
        batch_size: 批大小
        n_steps: 生成步数
        device: cuda / cpu
    
    Returns:
        results: dict，包含各长度下的性能指标
    """
    model.eval()
    results = {}
    
    for L in seq_lengths:
        print(f"\n测试 L={L}, batch={batch_size}...")
        
        # 生成随机输入
        x = torch.randint(0, 30, (batch_size, L)).to(device)
        
        # 预热
        with torch.no_grad():
            _ = model(x[:, :10])
        
        # 重置内存统计
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        
        # 测生成速度
        if device == 'cuda':
            torch.cuda.synchronize()
        start_time = time.time()
        
        generated = x.clone()
        with torch.no_grad():
            for _ in range(n_steps):
                out = model(generated)
                next_token = torch.argmax(out[0][:, -1, :], dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=1)
        
        if device == 'cuda':
            torch.cuda.synchronize()
        elapsed = time.time() - start_time
        
        # 计算指标
        total_tokens = n_steps * batch_size
        tokens_per_sec = total_tokens / elapsed
        ms_per_token = (elapsed / total_tokens) * 1000
        
        # 内存
        if device == 'cuda':
            peak_mem = torch.cuda.max_memory_allocated() / 1024**3  # GB
        else:
            import psutil
            peak_mem = psutil.Process().memory_info().rss / 1024**3
        
        results[L] = {
            'seq_len': L,
            'batch_size': batch_size,
            'tokens_per_sec': round(tokens_per_sec, 2),
            'ms_per_token': round(ms_per_token, 2),
            'peak_memory_gb': round(peak_mem, 3),
            'n_steps': n_steps,
            'total_time_sec': round(elapsed, 2)
        }
        
        print(f"  速度: {tokens_per_sec:.2f} tokens/sec")
        print(f"  延迟: {ms_per_token:.2f} ms/token")
        print(f"  内存: {peak_mem:.2f} GB")
    
    return results


def save_results(results, model_name, output_dir='runs/benchmark'):
    """保存测试结果"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 保存 JSON
    json_path = output_dir / f'{model_name}_{timestamp}.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model': model_name,
            'timestamp': timestamp,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A',
            'results': results
        }, f, indent=2, ensure_ascii=False)
    
    # 保存 Markdown
    md_path = output_dir / f'{model_name}_{timestamp}.md'
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(f"# {model_name} 效率测试报告\n\n")
        f.write(f"- 测试时间: {timestamp}\n")
        f.write(f"- 设备: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}\n\n")
        
        f.write("## 结果汇总\n\n")
        f.write("| 序列长度 | 批大小 | Tokens/sec | 延迟 (ms/token) | 峰值内存 (GB) |\n")
        f.write("|---------|-------|-----------|----------------|--------------|\n")
        
        for L, r in results.items():
            f.write(f"| {r['seq_len']} | {r['batch_size']} | {r['tokens_per_sec']:.2f} | {r['ms_per_token']:.2f} | {r['peak_memory_gb']:.2f} |\n")
    
    print(f"\n结果已保存:")
    print(f"  JSON: {json_path}")
    print(f"  Markdown: {md_path}")
    
    return json_path, md_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='mambafpn/cfg/mambafpn.yaml')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--seq-lens', type=int, nargs='+', default=[512, 1024, 2048, 4096])
    parser.add_argument('--n-steps', type=int, default=100)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-dir', default='runs/benchmark')
    args = parser.parse_args()
    
    # 加载模型
    print("加载模型...")
    model = MambaFPNModel(args.cfg).to(args.device)
    model.eval()
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,} ({n_params/1e6:.2f}M)")
    
    # 测试
    print(f"\n开始测试...")
    print(f"设备: {args.device}")
    if args.device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    results = benchmark_model(
        model, 
        args.seq_lens, 
        batch_size=args.batch_size,
        n_steps=args.n_steps,
        device=args.device
    )
    
    # 保存
    model_name = Path(args.cfg).stem
    save_results(results, model_name, args.output_dir)
    
    print("\n测试完成！")


if __name__ == '__main__':
    main()
