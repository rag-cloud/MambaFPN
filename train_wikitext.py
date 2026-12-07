# train_wikitext.py

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from mambafpn import MambaFPNModel


class WikiTextDataset(Dataset):
    """WikiText 数据集"""
    
    def __init__(self, file_path, seq_len=256, max_vocab=30000, vocab=None):
        self.seq_len = seq_len
        
        # 读取文本
        print(f"读取 {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # 简单分词（按空格）
        words = text.split()
        print(f"总词数: {len(words):,}")
        
        if vocab is not None:
            # 与训练集共享词表（验证/测试必须这样做，PPL 才有意义）
            self.vocab = vocab
        else:
            # 构建词表
            from collections import Counter
            word_counts = Counter(words)
            vocab_words = [w for w, _ in word_counts.most_common(max_vocab - 2)]
            
            self.vocab = {'<unk>': 0, '<pad>': 1}
            for word in vocab_words:
                self.vocab[word] = len(self.vocab)
        
        self.vocab_size = len(self.vocab)
        print(f"词表大小: {self.vocab_size:,}")
        
        # 转为索引
        self.data = [self.vocab.get(w, 0) for w in words]
        
        # 计算样本数
        self.n_samples = (len(self.data) - 1) // seq_len
        print(f"样本数: {self.n_samples:,}")
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        start = idx * self.seq_len
        end = start + self.seq_len
        
        x = torch.tensor(self.data[start:end], dtype=torch.long)
        y = torch.tensor(self.data[start+1:end+1], dtype=torch.long)
        
        return x, y


def train_epoch(model, dataloader, optimizer, device, epoch, lambda_structure=0.1):
    """训练一个 epoch"""
    model.train()
    
    total_content_loss = 0
    total_struct_loss = 0
    n_batches = 0
    
    start_time = time.time()
    
    for batch_idx, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)
        
        # 前向传播
        content, structure = model(x)
        
        # 内容损失
        loss_content = F.cross_entropy(
            content.reshape(-1, content.size(-1)), 
            y.reshape(-1)
        )
        
        # 结构损失（伪标签：低频词 = 重要）
        with torch.no_grad():
            freq = torch.bincount(x.reshape(-1), minlength=model.cfg['vocab_size']).float()
            tok_freq = freq[x]
            median = tok_freq[tok_freq > 0].median()
            labels = (tok_freq <= median).long()
        
        loss_struct = F.cross_entropy(
            structure.reshape(-1, structure.size(-1)),
            labels.reshape(-1)
        )
        
        # 总损失
        loss = loss_content + lambda_structure * loss_struct
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_content_loss += loss_content.item()
        total_struct_loss += loss_struct.item()
        n_batches += 1
        
        # 每 100 批打印一次
        if (batch_idx + 1) % 100 == 0:
            elapsed = time.time() - start_time
            print(f"  Batch {batch_idx+1}/{len(dataloader)}, "
                  f"Content: {total_content_loss/n_batches:.4f}, "
                  f"Struct: {total_struct_loss/n_batches:.4f}, "
                  f"Time: {elapsed:.1f}s", flush=True)
    
    avg_content = total_content_loss / n_batches
    avg_struct = total_struct_loss / n_batches
    
    return avg_content, avg_struct


def evaluate(model, dataloader, device):
    """评估模型（计算困惑度）"""
    model.eval()
    
    total_loss = 0
    n_batches = 0
    
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            content, _ = model(x)
            loss = F.cross_entropy(
                content.reshape(-1, content.size(-1)),
                y.reshape(-1)
            )
            
            total_loss += loss.item()
            n_batches += 1
    
    avg_loss = total_loss / n_batches
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    return avg_loss, perplexity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/wikitext-103-raw/wiki.train.raw')
    parser.add_argument('--valid', default='data/wikitext-103-raw/wiki.valid.raw')
    parser.add_argument('--cfg', default='mambafpn/cfg/mambafpn.yaml')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--seq-len', type=int, default=256)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--lambda-structure', type=float, default=0.1)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max-samples', type=int, default=0,
                        help='只用训练集前 N 个样本（0=全部），用于快速验证')
    parser.add_argument('--save-dir', default='runs/wikitext')
    args = parser.parse_args()
    
    # 创建保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    print("="*60)
    print("加载 WikiText-103 数据集")
    print("="*60)
    
    train_dataset = WikiTextDataset(args.data, args.seq_len)
    valid_dataset = WikiTextDataset(args.valid, args.seq_len, vocab=train_dataset.vocab)
    
    if args.max_samples > 0:
        train_dataset.n_samples = min(args.max_samples, train_dataset.n_samples)
        print(f"子集训练: 前 {train_dataset.n_samples:,} 个样本")
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # 更新配置中的词表大小
    import yaml
    cfg = yaml.safe_load(open(args.cfg, encoding='utf-8'))
    cfg['vocab_size'] = train_dataset.vocab_size
    
    # 保存临时配置
    temp_cfg = save_dir / 'temp_cfg.yaml'
    with open(temp_cfg, 'w', encoding='utf-8') as f:
        yaml.dump(cfg, f)
    
    # 创建模型
    print("\n" + "="*60)
    print("创建模型")
    print("="*60)
    
    model = MambaFPNModel(str(temp_cfg)).to(args.device)
    model.info()
    
    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(train_loader)
    )
    
    # 训练循环
    print("\n" + "="*60)
    print("开始训练")
    print("="*60)
    
    best_ppl = float('inf')
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-"*60)
        
        # 训练
        train_content, train_struct = train_epoch(
            model, train_loader, optimizer, args.device, epoch, args.lambda_structure
        )
        
        # 验证
        valid_loss, valid_ppl = evaluate(model, valid_loader, args.device)
        
        scheduler.step()
        
        print(f"\nEpoch {epoch+1} 结果:")
        print(f"  训练 - Content: {train_content:.4f}, Struct: {train_struct:.4f}")
        print(f"  验证 - Loss: {valid_loss:.4f}, PPL: {valid_ppl:.2f}")
        
        # 保存最佳模型
        if valid_ppl < best_ppl:
            best_ppl = valid_ppl
            save_path = save_dir / 'best_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'valid_ppl': valid_ppl,
                'vocab_size': train_dataset.vocab_size,
                'vocab': train_dataset.vocab
            }, save_path)
            print(f"  保存最佳模型 (PPL: {valid_ppl:.2f})")
    
    # 保存最终模型
    final_path = save_dir / 'final_model.pt'
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'vocab_size': train_dataset.vocab_size,
        'vocab': train_dataset.vocab
    }, final_path)
    
    print("\n" + "="*60)
    print("训练完成！")
    print(f"最佳验证 PPL: {best_ppl:.2f}")
    print(f"模型保存于: {save_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
