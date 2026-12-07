"""Transformer 基线效率测试 - 用于对比 MambaFPN"""

import torch
import time
import json
import argparse
from pathlib import Path
from datetime import datetime

import torch.nn as nn


class TransformerBlock(nn.Module):
    """标准 Transformer Block"""
    def __init__(self, d_model, num_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, causal_mask=None):
        # Self-attention with residual
        attn_out, _ = self.attn(x, x, x, attn_mask=causal_mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # FFN with residual
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        
        return x


class TransformerLM(nn.Module):
    """Decoder-only Transformer 语言模型"""
    def __init__(self, vocab_size=32000, d_model=256, n_layers=6, num_heads=8, max_len=8192):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.max_len = max_len
        
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads) for _ in range(n_layers)
        ])
        
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # 因果 mask 缓存
        self.register_buffer("causal_mask", None)
    
    def get_causal_mask(self, seq_len, device):
        if self.causal_mask is None or self.causal_mask.size(0) < seq_len:
            mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
            mask = mask.masked_fill(mask == 1, float('-inf'))
            self.causal_mask = mask
        return self.causal_mask[:seq_len, :seq_len]
    
    def forward(self, input_ids):
        x = self.embedding(input_ids)
        seq_len = x.size(1)
        
        if seq_len > self.max_len:
            raise ValueError(f"序列长度 {seq_len} 超过最大长度 {self.max_len}")
        
        x = x + self.pos_encoding[:, :seq_len]
        
        causal_mask = self.get_causal_mask(seq_len, x.device)
        
        for block in self.blocks:
            x = block(x, causal_mask)
        
        x = self.final_norm(x)
        logits = self.lm_head(x)
        
        # 模拟 MambaFPN 的输出格式 (content, structure)
        # 这里只返回 content，structure 用占位符
        return logits, torch.zeros(x.size(0), x.size(1), 2, device=x.device)


def benchmark_model(model, seq_lengths, batch_size=1, n_steps=100, device='cuda'):
    """测试模型性能"""
    model.eval()
    results = {}
    
    for L in seq_lengths:
        print(f"\n测试 L={L}, batch={batch_size}...")
        
        x = torch.randint(0, 32000, (batch_size, L)).to(device)
        
        # 预热
        with torch.no_grad():
            _ = model(x[:, :10])
        
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        
        # 测速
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
        
        total_tokens = n_steps * batch_size
        tokens_per_sec = total_tokens / elapsed
        ms_per_token = (elapsed / total_tokens) * 1000
        
        if device == 'cuda':
            peak_mem = torch.cuda.max_memory_allocated() / 1024**3
        else:
            peak_mem = 0
        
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
    """保存结果"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # JSON
    json_path = output_dir / f'{model_name}_{timestamp}.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model': model_name,
            'timestamp': timestamp,
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A',
            'results': results
        }, f, indent=2, ensure_ascii=False)
    
    # Markdown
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
    parser.add_argument('--d-model', type=int, default=256)
    parser.add_argument('--n-layers', type=int, default=6)
    parser.add_argument('--num-heads', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--seq-lens', type=int, nargs='+', default=[512, 1024, 2048, 4096])
    parser.add_argument('--n-steps', type=int, default=100)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-dir', default='runs/benchmark')
    args = parser.parse_args()
    
    print("构建 Transformer 基线...")
    model = TransformerLM(
        vocab_size=32000,
        d_model=args.d_model,
        n_layers=args.n_layers,
        num_heads=args.num_heads,
        max_len=8192
    ).to(args.device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_params:,} ({n_params/1e6:.2f}M)")
    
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
    
    model_name = f"transformer_d{args.d_model}_l{args.n_layers}"
    save_results(results, model_name, args.output_dir)
    
    print("\n测试完成！")


if __name__ == '__main__':
    main()
