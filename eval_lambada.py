# LAMBADA 评测：长段落末词预测准确率
# LAMBADA 数据格式：每行 {"text": "<整个段落，最后一个词是预测目标>", "domain": ...}
# 评测方式：把段落喂给模型，用倒数第二个位置的输出预测最后一个词（词级，与训练一致）
# 附带状态持久化对照：段落前半导出状态 → 后半带状态预测，看记忆是否有帮助
#
# 用法：
#   python eval_lambada.py                          # 默认 chained 模型 + test 集
#   python eval_lambada.py --ckpt runs/wt103_full/best_model.pt --split test
#   python eval_lambada.py --limit 500              # 先跑 500 条快速看数

import argparse
import json
import time

import torch
import torch.nn.functional as F
import yaml

from mambafpn import MambaFPNModel

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', default='runs/wt103_chained/chained_model.pt')
    parser.add_argument('--data', default='data/lambada/lambada.{split}.jsonl')
    parser.add_argument('--split', default='test', choices=['test', 'validation'])
    parser.add_argument('--limit', type=int, default=0, help='只评前 N 条（0=全部）')
    parser.add_argument('--seq-len', type=int, default=256, help='与训练一致的序列长度')
    args = parser.parse_args()

    print('device:', DEVICE)

    # ---- 模型与词表 ----
    ckpt = torch.load(args.ckpt, map_location=DEVICE)
    cfg = yaml.safe_load(open('mambafpn/cfg/mambafpn.yaml', encoding='utf-8'))
    cfg['vocab_size'] = len(ckpt['vocab'])
    model = MambaFPNModel(cfg, verbose=False).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    vocab = ckpt['vocab']
    print(f"模型: {args.ckpt} ({len(vocab):,} 词表)")

    # ---- 数据 ----
    path = args.data.format(split=args.split)
    items = [json.loads(l) for l in open(path, encoding='utf-8')]
    if args.limit > 0:
        items = items[:args.limit]
    print(f"数据: {path} ({len(items):,} 条)\n")

    def encode(words):
        return [vocab.get(w, 0) for w in words]

    n_evaluated = n_skipped = 0
    nll_zero = nll_state = 0.0   # 目标词的 NLL（连续指标，准确率全 0 时仍可比较）
    # top-1/5/10 命中计数（top-1 对弱模型太严苛，top-k 更有区分度）
    hits = {'zero': {1: 0, 5: 0, 10: 0}, 'state': {1: 0, 5: 0, 10: 0}}
    t0 = time.time()

    for i, item in enumerate(items):
        words = item['text'].split()
        if len(words) < 3:
            n_skipped += 1
            continue
        ctx_words, target_word = words[:-1], words[-1]
        target_id = vocab.get(target_word, -1)
        if target_id < 0:
            n_skipped += 1  # 目标词不在词表，跳过（不计对错，避免 <unk> 干扰）
            continue

        ids = encode(ctx_words)[-args.seq_len + 1:]
        x = torch.tensor([ids], dtype=torch.long, device=DEVICE)

        with torch.no_grad():
            # (a) 整段输入（LAMBADA 标准做法）
            content, _ = model(x)
            logits = content[0, -1].clone()
            logits[0] = float('-inf')  # 目标不可能是 <unk>，屏蔽它
            top10 = logits.topk(10).indices.tolist()
            nll_zero += F.cross_entropy(logits.unsqueeze(0),
                                        torch.tensor([target_id], device=DEVICE)).item()
            for k in (1, 5, 10):
                hits['zero'][k] += (target_id in top10[:k])

            # (b) 状态对照：前半段导出状态，后半段带状态预测
            half = len(ids) // 2
            if half >= 4:
                _, _, states = model(torch.tensor([ids[:half]], dtype=torch.long, device=DEVICE),
                                     return_state=True)
                content, _, _ = model(torch.tensor([ids[half:]], dtype=torch.long, device=DEVICE),
                                      states=states)
                logits_s = content[0, -1].clone()
                logits_s[0] = float('-inf')
                top10_s = logits_s.topk(10).indices.tolist()
                nll_state += F.cross_entropy(logits_s.unsqueeze(0),
                                             torch.tensor([target_id], device=DEVICE)).item()
                for k in (1, 5, 10):
                    hits['state'][k] += (target_id in top10_s[:k])

        n_evaluated += 1
        if (i + 1) % 1000 == 0:
            print(f'  {i+1}/{len(items)}  条  ({time.time()-t0:.0f}s)', flush=True)

    dt = time.time() - t0
    print('\n' + '=' * 60)
    pct = lambda n: n / n_evaluated * 100
    print(f'LAMBADA {args.split} 结果（{n_evaluated:,} 条有效, 跳过 {n_skipped:,} 条 OOV/过短, {dt:.0f}s）')
    print(f'  注意: LAMBADA 目标词约一半是专有名词（人名/地名），30k 词表下天然 OOV，')
    print(f'  词级模型的准确率上限约为 {n_evaluated / (n_evaluated + n_skipped) * 100:.0f}%，与子词模型（GPT 系 ~60-75%）不可直接比较')
    print(f'  {"":<22} top-1     top-5     top-10')
    print(f'  标准（整段输入）      : {pct(hits["zero"][1]):6.2f}%  {pct(hits["zero"][5]):6.2f}%  {pct(hits["zero"][10]):6.2f}%')
    print(f'  带状态（半段记忆）    : {pct(hits["state"][1]):6.2f}%  {pct(hits["state"][5]):6.2f}%  {pct(hits["state"][10]):6.2f}%')
    print(f'  目标词平均 NLL        : 标准 {nll_zero / n_evaluated:.4f}  vs  带状态 {nll_state / n_evaluated:.4f}'
          f'（差值 {-(nll_state - nll_zero) / n_evaluated:+.4f}，负 = 记忆有帮助）')
    print('=' * 60)


if __name__ == '__main__':
    main()
