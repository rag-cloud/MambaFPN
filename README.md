# MambaFPN

**A language model骨架 that treats long-term memory as a compressed state, not a growing KV cache.**
> 一个受 YOLO 骨架思想启发、以状态空间为长期记忆载体的语言模型框架。

---

## 设计思想

随着以 Transformer 为基础框架的大模型不断发展，可以看到各大公司针对提示词工程下了很多功夫：堆叠更多模型、塞入更多背景材料，以获取更多方面的考虑。这样做的结果是 token 使用爆炸——所需上下文越来越长，提示词长度变得无法控制，成本随之失控。

因此我一直在想：**有没有一种语言模型可以缓解这种情况？**

看到 Mamba 的选择性状态空间（Selective State Space）后有了第一个想法：如果模型的记忆载体是一个**固定大小的压缩状态**，那么上下文的成本上限就是状态空间的大小，而不是不断增长的 KV cache。又恰巧最近在学 YOLOv8 的框架，于是产生了第二个想法：既然 Transformer 的注意力机制对关键词的提取如此精准，那么——

- 把**注意力当作可学习的下采样器**（像 YOLO 骨干网的池化/步长卷积，但由语义驱动）；
- 把 **Mamba 层当作压缩信息的筛子**（有损压缩，状态与序列长度无关）；
- 利用**多尺度结构**在不同粒度上提取信息（细粒度语法 → 短语结构 → 全局语义）；
- 用 **FPN 融合**多尺度特征；
- 用**解耦头**把抽象特征转换成真正需要的内容（内容头：说什么；结构头：怎么判断）。

于是就有了这个框架：**以状态空间存下所有上下文信息进行处理——记忆的上限是状态空间的大小，而非堆叠模型的 KV cache。** 最终想实现的是以状态记忆变化、近似类人思考方式的模型：不是每次对话都从零开始重新读一遍历史，而是带着"上一次沉淀下来的心智状态"继续思考。有损压缩不是缺陷——人脑本身就是高效的有损压缩机器，只保留语义精髓。

---

## 架构

```
输入词元 (B, L)
    ↓
TokenEmbedding（词嵌入 + 位置编码）
    ↓
┌─ Stage 1: [MambaBlock × 2]              ← 细粒度：局部语法
│           ↓ AttentionDownsample (L→L/2)   （可学习下采样，块因果掩码）
│  Stage 2: [MambaBlock × 2]              ← 中粒度：短语结构
│           ↓ AttentionDownsample (L/2→L/4)
│  Stage 3: [MambaBlock × 2]              ← 粗粒度：全局语义
└─
    ↓
FPNNeck（自顶向下多尺度因果融合）
    ↓
DecoupledHead:
├── 内容头: 预测下一个词
└── 结构头: 预测词重要性（2 类，Agent 化的种子）
```

- **MambaBlock（筛子主体）**：选择性状态空间，Δ 控制"筛子开合"；支持状态导出/注入（跨段、跨对话续传）。
- **AttentionDownsample / AttentionUpsample（抓手）**：可学习 query bank + 运行时插值，支持任意序列长度；**全程块因果掩码**，杜绝未来信息泄漏。
- **FPNNeck**：深层语义对齐回浅层后融合（可选 PAN 自底向上）。
- **DecoupledHead**：内容头与 Embedding 权重共享（weight tying）；结构头是"生成前的先行判断"，未来可扩展为检索/工具/拒答开关。

模型用 ultralytics 风格的 YAML 配置（`mambafpn/cfg/mambafpn.yaml`），改 yaml 即改架构，支持 n/s/m/l/x 五档缩放。

---

## 验证结果（真实跑出的数据，本地 RTX 5060 Ti 16GB）

> 词级 30k 词表、seq 256、batch 8、WikiText-103、同优化设置的公平对比。

| 验证项 | 结果 |
|---|---|
| WikiText-103 预训练（24.5M 参数，2 epoch） | **valid PPL 56.51**（train loss 4.16） |
| 公平基线 Transformer 26.2M（同数据同配置，`train_transformer.py`） | valid PPL **52.09**（快 13×，但见下方"已知局限"——本地无 mamba CUDA 内核，速度对比不公平） |
| 状态持久化无缝性 | 分段前向 vs 整段前向最大误差 **5.96e-08** |
| 状态体积 | 每对话 **228 KB**（6 个 MambaBlock 的 SSM+卷积缓存），vs Transformer KV cache 3.1 MB（200 词前文），**压缩比 14:1** |
| 状态效用（零状态训练模型直接注入状态） | 收益随训练量单调增长：**0.029 → 0.062 → 0.090 NLL**；排序始终 零状态 > 有损记忆 > 全文可见 |
| 链式训练配方（lr 2e-5、1500 步、链式:标准=1:1） | 零状态 PPL 无损（52.2 vs 56.5 反升），信息捕获率翻倍（(c)−(b) 差距 0.107 → 0.050） |
| LAMBADA 全量 5153 条（定型模型） | top-1 **0.82%** / top-5 2.11% / top-10 3.27%（此前全为 0%；词级词表上限约 50%，专有名词 OOV）；带状态 NLL 差值 **-0.178**（长文本记忆收益最大） |
| 长序列效率 | L=4096 稳定 **9.1 tok/s / 1.16 GB**（对照简化 Transformer 直接卡死） |

### 两个重要的教训（写在这里，免得后来者再踩）

1. **FPN 未来信息泄漏事故**：`nn.MultiheadAttention` 默认是**双向**注意力，FPN 各尺度摘要携带未来词信息回流到早期位置，内容头会滑入"复制下一个词"的退化捷径（valid PPL 假降至 1.03）。已修复：全部注意力加块因果掩码、`_causal_interp` 因果插值、全局均值改因果加权均值，并有门卫脚本 `test_causality.py`（修改未来词后过去位置输出必须为 0）。**修复前所有 LM 指标作废，上表全部为修复后的数据。**
2. **评测状态收益必须看绝对 NLL**：纯链式训练造出的"高收益 0.226 NLL"其实是把零状态基线砸烂（PPL 61→115）造出来的分母假象。绝对带状态 NLL 才是部署时的真实体验。

---

## 快速开始

```bash
pip install torch pyyaml          # 可选: mamba-ssm（有 CUDA 内核会自动启用）

# 冒烟测试（合成数据）
python train.py

# WikiText-103 预训练（数据需自备至 data/wikitext-103-raw/）
python train_wikitext.py --epochs 2 --batch-size 8 --save-dir runs/wt103_full

# 因果性门卫（修改未来词，过去输出必须纹丝不动）
python test_causality.py

# 状态持久化验证（无缝性 / 状态效用 / 状态体积）
python test_state_persistence.py --ckpt <checkpoint>

# 链式状态训练（让"带状态续写"进入训练分布）
python train_chained.py --ckpt <checkpoint> --steps 1500

# LAMBADA 长文本评测（数据 data/lambada/lambada.test.jsonl）
python eval_lambada.py --ckpt <checkpoint>

# Transformer 公平基线 / 效率对比 / 消融
python train_transformer.py --epochs 2
python benchmark.py && python benchmark_transformer.py && python ablation.py
```

数据来源备注：WikiText/LAMBADA 官方源（metamind S3、zenodo）下载受限，实际使用 HuggingFace 镜像（hf-mirror.com）获取等价数据。

---

## 已知局限

- **速度对比对 MambaFPN 不公平**：本地 Blackwell（sm_120）编译不了 mamba-ssm CUDA 内核，当前用纯 PyTorch 分块并行扫描（慢 5-10×），而 Transformer 基线走 cuDNN。124M 公平对比 + mamba 内核速度实测计划在云端 GPU（3090）上进行。
- 词级 30k 词表在 LAMBADA 上天然有 ~50% 上限（专有名词 OOV），与子词模型（GPT 系 60-75%）不可直接比较。
- 结构头的价值（检索/工具/拒答开关）尚待指令微调阶段（Alpaca/ShareGPT）验证。

## 路线图

- [x] 框架实现（YAML 可配置、训练/推理全链路）
- [x] 因果化修复与未来信息泄漏门卫
- [x] 状态持久化机制 + 效用闭环（228 KB / 14:1 / 收益单调增长）
- [x] 25M 本地公平基线对比
- [ ] 云端 124M 公平对比 + mamba 内核速度实测
- [ ] 指令微调与对话能力（结构头价值验证）
- [ ] 多分辨率状态 / 动态 Query 下采样 / 状态即人格（概念见设计文档）

---

## 文档

- [MambaFPN_设计初衷与验证路线](MambaFPN_设计初衷与验证路线.md) — 完整的思想、验证留痕与结论（最全面，v1.7）
- [MambaFPN_Design](MambaFPN_Design.md) — 设计文档与教学版骨架代码
- [MambaFPN_Test](MambaFPN_Test.md) — 测试计划与评测脚本模板

## License

[Apache-2.0](LICENSE)
