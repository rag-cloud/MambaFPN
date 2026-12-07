# MambaFPN 测试文档

> 版本：v1.0  
> 日期：2026-12-05  
> 用途：验证 MambaFPN 的三个核心指标  
> 目标：**和 Transformer 一样准，但更快、更能处理长文本**

---

## 1. 测试目标

| 指标 | 验证内容 | 成功标准 |
|---|---|---|
| **困惑度（PPL）** | 在标准数据集上预测下一个词的准确性 | 不劣于同参数量 Transformer 超过 5% |
| **LAMBADA** | 长文本依赖能力 | 明显高于 Transformer（Mamba 优势） |
| **效率** | 推理速度、内存占用 | 速度 > 2× Transformer，内存 < 50% |

---

## 2. 测试环境

```bash
# 硬件要求
GPU: 至少 24GB 显存（如 RTX 3090/4090）
CPU: 16 核以上
内存: 64GB

# 软件环境
Python 3.10+
PyTorch 2.0+
CUDA 11.8+
datasets
transformers
accelerate

# Mamba 官方库（必须）
pip install mamba-ssm -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 3. 测试数据集

| 数据集 | 用途 | 大小 | 下载方式 |
|---|---|---|---|
| **WikiText-103** | 困惑度测试 | 103M 词 | HuggingFace `wikitext` |
| **LAMBADA** | 长文本依赖 | 10K 测试集 | HuggingFace `lambada` |
| **PG-19**（可选） | 超长文本 | 书籍级 | 需要申请 |

---

## 4. 基线模型

| 模型 | 参数量 | 用途 |
|---|---|---|
| **GPT-2 Small** | 124M | 最小 Transformer 基线 |
| **GPT-2 Medium** | 355M | 中等 Transformer 基线 |
| **Mamba-130M** | 130M | 原版 Mamba 基线 |
| **MambaFPN（哥哥）** | ~130M | 待测模型 |

**注意**：所有模型参数量尽量对齐，确保公平对比。

---

## 5. 测试脚本

### 5.1 困惑度测试（WikiText-103）

```python
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

def evaluate_ppl(model, tokenizer, dataset, device, max_len=1024, stride=512):
    """
    计算困惑度（Perplexity）

    Args:
        model: 待测模型
        tokenizer: 分词器
        dataset: 测试数据集
        device: cuda / cpu
        max_len: 上下文长度
        stride: 滑动窗口步长（< max_len 以复用上下文）

    Returns:
        ppl: 困惑度（越低越好）
    """
    model.eval()
    encodings = tokenizer("\n\n".join(dataset["text"]), return_tensors="pt")

    nlls = []  # 负对数似然
    prev_end_loc = 0

    for begin_loc in tqdm(range(0, encodings.input_ids.size(1), stride)):
        end_loc = min(begin_loc + max_len, encodings.input_ids.size(1))
        trg_len = end_loc - prev_end_loc  # 实际预测的目标长度

        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(device)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100  # 不计算上下文部分的 loss

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            neg_log_likelihood = outputs.loss * trg_len

        nlls.append(neg_log_likelihood)
        prev_end_loc = end_loc

        if end_loc == encodings.input_ids.size(1):
            break

    ppl = torch.exp(torch.stack(nlls).sum() / end_loc)
    return ppl.item()

# 使用示例
if __name__ == "__main__":
    device = "cuda"

    # 加载数据集
    dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")

    # 测试 MambaFPN（假设已训练好）
    from mamba_fpn import MambaFPN  # 哥哥的设计
    model = MambaFPN(vocab_size=50257, d_model=768).to(device)
    model.load_state_dict(torch.load("mamba_fpn_wikitext.pt"))

    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    ppl = evaluate_ppl(model, tokenizer, dataset, device)
    print(f"MambaFPN PPL: {ppl:.2f}")

    # 对比 GPT-2
    from transformers import GPT2LMHeadModel
    gpt2 = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    ppl_gpt2 = evaluate_ppl(gpt2, tokenizer, dataset, device)
    print(f"GPT-2 PPL: {ppl_gpt2:.2f}")
```

---

### 5.2 LAMBADA 长文本测试

```python
def evaluate_lambada(model, tokenizer, device, max_len=2048):
    """
    LAMBADA：预测长段落最后一个词

    Args:
        model: 待测模型
        tokenizer: 分词器
        device: cuda / cpu
        max_len: 最大上下文长度

    Returns:
        accuracy: 预测准确率（越高越好）
    """
    from datasets import load_dataset
    dataset = load_dataset("lambada", split="validation")

    model.eval()
    correct = 0
    total = 0

    for example in tqdm(dataset):
        text = example["text"]
        words = text.split()

        # 最后一个词是目标，前面是上下文
        context = " ".join(words[:-1])
        target = words[-1]

        # 编码
        input_ids = tokenizer(context, return_tensors="pt", truncation=True, max_length=max_len).input_ids.to(device)

        # 预测
        with torch.no_grad():
            outputs = model(input_ids)
            if hasattr(outputs, 'logits'):
                logits = outputs.logits
            else:
                logits = outputs[0]  # 哥哥的模型可能返回 tuple

        # 取最后一个位置的预测
        next_token_logits = logits[0, -1, :]
        predicted_id = torch.argmax(next_token_logits).item()
        predicted_word = tokenizer.decode([predicted_id]).strip()

        # 对比（忽略大小写和标点）
        if predicted_word.lower().strip('.,!?') == target.lower().strip('.,!?'):
            correct += 1
        total += 1

    accuracy = correct / total
    return accuracy

# 使用示例
if __name__ == "__main__":
    device = "cuda"

    # 测试 MambaFPN
    model = MambaFPN(vocab_size=50257, d_model=768).to(device)
    model.load_state_dict(torch.load("mamba_fpn_lambada.pt"))
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    acc = evaluate_lambada(model, tokenizer, device)
    print(f"MambaFPN LAMBADA Accuracy: {acc:.4f}")

    # 对比 GPT-2
    gpt2 = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    acc_gpt2 = evaluate_lambada(gpt2, tokenizer, device)
    print(f"GPT-2 LAMBADA Accuracy: {acc_gpt2:.4f}")
```

---

### 5.3 效率测试（速度 + 内存）

```python
import time
import torch
import psutil
import os

def benchmark_efficiency(model, tokenizer, device, seq_lengths=[512, 1024, 2048, 4096]):
    """
    测试推理速度和内存占用

    Args:
        model: 待测模型
        tokenizer: 分词器
        device: cuda / cpu
        seq_lengths: 测试的序列长度列表

    Returns:
        results: dict，包含各长度下的速度和内存
    """
    model.eval()
    results = {}

    for seq_len in seq_lengths:
        print(f"\nTesting seq_len={seq_len}...")

        # 生成随机输入
        input_ids = torch.randint(0, 50257, (1, seq_len), device=device)

        # 预热（CUDA 初始化）
        with torch.no_grad():
            _ = model(input_ids[:, :10])

        # 测试生成速度（逐 token 生成 100 步）
        torch.cuda.synchronize() if device == "cuda" else None
        start_time = time.time()

        generated = input_ids
        with torch.no_grad():
            for _ in range(100):
                outputs = model(generated)
                if hasattr(outputs, 'logits'):
                    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
                else:
                    next_token = torch.argmax(outputs[0][:, -1, :], dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=1)

        torch.cuda.synchronize() if device == "cuda" else None
        end_time = time.time()

        # 计算指标
        total_tokens = 100
        total_time = end_time - start_time
        tokens_per_sec = total_tokens / total_time

        # 内存占用
        if device == "cuda":
            peak_memory = torch.cuda.max_memory_allocated() / 1024**3  # GB
            torch.cuda.reset_peak_memory_stats()
        else:
            process = psutil.Process(os.getpid())
            peak_memory = process.memory_info().rss / 1024**3  # GB

        results[seq_len] = {
            "tokens_per_sec": tokens_per_sec,
            "time_per_token_ms": (total_time / total_tokens) * 1000,
            "peak_memory_gb": peak_memory
        }

        print(f"  Speed: {tokens_per_sec:.2f} tokens/sec")
        print(f"  Time per token: {(total_time / total_tokens) * 1000:.2f} ms")
        print(f"  Peak memory: {peak_memory:.2f} GB")

    return results

# 使用示例
if __name__ == "__main__":
    device = "cuda"

    # 测试 MambaFPN
    model = MambaFPN(vocab_size=50257, d_model=768).to(device)
    model.load_state_dict(torch.load("mamba_fpn.pt"))
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    results_mamba = benchmark_efficiency(model, tokenizer, device)

    # 对比 GPT-2
    gpt2 = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
    results_gpt2 = benchmark_efficiency(gpt2, tokenizer, device)

    # 打印对比表格
    print("\n" + "="*60)
    print("Efficiency Comparison")
    print("="*60)
    print(f"{'Seq Len':<10} {'Model':<15} {'Tokens/sec':<15} {'Memory (GB)':<15}")
    print("-"*60)
    for seq_len in [512, 1024, 2048, 4096]:
        if seq_len in results_mamba:
            m = results_mamba[seq_len]
            g = results_gpt2.get(seq_len, {})
            print(f"{seq_len:<10} {'MambaFPN':<15} {m['tokens_per_sec']:<15.2f} {m['peak_memory_gb']:<15.2f}")
            if g:
                print(f"{'':<10} {'GPT-2':<15} {g['tokens_per_sec']:<15.2f} {g['peak_memory_gb']:<15.2f}")
```

---

## 6. 结果记录模板

```markdown
## 测试结果

### 困惑度（WikiText-103）

| 模型 | PPL | 参数量 | 备注 |
|---|---|---|---|
| GPT-2 Small | XX.XX | 124M | HuggingFace 预训练 |
| Mamba-130M | XX.XX | 130M | 官方预训练 |
| **MambaFPN** | **XX.XX** | **~130M** | **哥哥的设计** |

### LAMBADA 准确率

| 模型 | Accuracy | 上下文长度 | 备注 |
|---|---|---|---|
| GPT-2 Small | XX.XX% | 1024 | |
| Mamba-130M | XX.XX% | 2048 | |
| **MambaFPN** | **XX.XX%** | **2048** | |

### 效率对比

| 序列长度 | 模型 | Tokens/sec | 内存 (GB) |
|---|---|---|---|
| 512 | GPT-2 | XX.XX | X.XX |
| 512 | MambaFPN | XX.XX | X.XX |
| 1024 | GPT-2 | XX.XX | X.XX |
| 1024 | MambaFPN | XX.XX | X.XX |
| 2048 | GPT-2 | XX.XX | X.XX |
| 2048 | MambaFPN | XX.XX | X.XX |
| 4096 | GPT-2 | XX.XX | X.XX |
| 4096 | MambaFPN | XX.XX | X.XX |

### 结论

- [ ] 困惑度不劣于 Transformer 超过 5%
- [ ] LAMBADA 明显高于 Transformer
- [ ] 速度 > 2× Transformer
- [ ] 内存 < 50% Transformer
```

---

## 7. 常见问题

| 问题 | 解决方案 |
|---|---|
| Mamba 官方库装不上 | 用 `pip install mamba-ssm --no-build-isolation` |
| 显存不够 | 减少 batch_size 或 seq_len，或用梯度累积 |
| LAMBADA 下载失败 | 手动下载 https://zenodo.org/record/2630551 |
| 结果波动大 | 固定随机种子，多次运行取平均 |

---

## 8. 下一步

测试通过后：
1. 写论文实验章节
2. 开源代码和模型
3. 考虑 arXiv 投稿

---

**文档生成完毕。哥哥直接把这个交给模型或专业的人，说"按这个跑测试"就行。**
