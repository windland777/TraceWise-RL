# 用同一批告警学习两件事

给模型一条内存告警，下一步该先查容器状态还是查代码？查到内存持续上涨后，信息够不够提交诊断？这个实验把两个问题拆开训练。

1. **SFT 学习下一步怎么写。** `data.py` 对齐教师轨迹的前缀与目标响应。63 条轨迹贡献 667 个前缀，按告警 ID、描述相似度和敏感标记筛查，隔离 4 条轨迹对应的 54 个前缀。剩下 554 个工具调用和 59 个最终诊断。`sft.py` 只在目标响应及结束符计算交叉熵。历史观测参与推理，不计入监督损失。
2. **GRPO 学习多步决策。** `grpo.py` 从 SFT 权重出发，同一告警采样 4 条路径。每步模型只看到告警摘要、已获取的证据与既有决策，在合法选项中选一个字母。`environment.py` 返回该动作对应的历史观测前 240 个字符。最多取证 4 次，两次后可提前结束。然后依次选择服务、类别、方案，必要时再选修复动作。

这两步的输出接口有差异。SFT 生成 JSON，GRPO 选择动作，后者并不能证明模型自由生成完整工具调用的能力。采样策略实时更新，工具反馈来自记录，训练不会执行历史命令或变更线上服务。

## 先核验已有结果

从 `TraceWise-RL` 目录打开 PowerShell。第一条只需 Python 3.10+ 标准库。后两条用本机已有环境调用权限 Hook 和评分器。

```powershell
python -B -X utf8 -m training.check
$py = '..\aiops-rca-agent\.repro\aiops-rl\Scripts\python.exe'
& $py -B -X utf8 -m training.hooks
& $py -B -X utf8 -m training.reward ../aiops-rca-agent/runs/orig-train-02/rl/samples.jsonl
```

- `check` 核对数据拆分与授权摘要。`hooks` 对 244 个可选工具记录重新检查权限，每个告警的“读取详情”单独处理。
- `reward` 按保存的动作重建每条证据及奖励，逐项核对明细与汇总。主实验有 59 组、236 条轨迹，619 次读取工具观测，114 次打开告警详情。53 组的奖励有差异，另 6 组的组内优势为零。
- `reward.py` 同时保留评分器直接返回的均值 2.9837 和按合法类别集合匹配后的训练均值 3.0629。19 组中，总分最高的路径没有获得最高终局分，说明过程奖励可能掩盖错误诊断。处置路由是评分器推算值，修复成功与否需要另行验证。

需要核对模型实际看到的文本时，在同一目录打开 WSL，使用本机已有 Python 环境。此处只载入分词器。命令会复核 613 个监督目标、236 条轨迹中的 1,654 个决策，检查输入指纹、菜单顺序和已选动作。

```bash
py=../agentic-search-rl/.repro/train/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$py" -B -m training.check --tokens
```

## 训练参数及可选的重跑命令

只看已有结果时到这里即可。下列命令会训练新适配器，要求 CUDA 支持 BF16，启动时空闲显存至少 12 GiB。请在上面的 WSL 会话里执行。输出目录必须全新，避免覆盖已有实验。

```bash
set -e
run="runs/train-$(date +%Y%m%d-%H%M%S)"
"$py" -B -m training.sft "$run"
"$py" -B -m training.grpo "$run"
"$py" -B -m training.check --tokens --run "$run"
"$py" -B -m training.reward "$run/rl/samples.jsonl"
```

| 阶段 | 配置 | 主实验存档 |
| --- | --- | --- |
| SFT | Qwen3-1.7B，LoRA 仅作用于 q_proj、v_proj，秩 8，alpha 16，批量 12，学习率 3e-5，1 轮 | 52 次更新，`sft/targets.json` 和 `sft/done.json` |
| GRPO | 每批 4 条告警，每条采样 4 次，温度 1.35，批内更新 2 次，裁剪 0.2，KL 系数 0.02，学习率 8e-6 | 30 次更新，`rl/samples.jsonl` 和 `rl/done.json` |

`objective.py` 调用 veRL 的组内优势估计与裁剪策略损失。完整轨迹总分经组内标准化后分配给这条轨迹的每个动作，观测与填充位置均不参与策略损失。`grpo.py` 另外计算当前策略相对冻结 SFT 策略的合法动作分布 KL。采样和参数更新在本机单卡完成，无需启动分布式训练服务。

## 输入、依赖与来源

`paths.py` 在导入时读取以下环境变量。移动资源时请指向当前系统可访问的绝对路径。

| 环境变量 | 默认位置 | 内容 |
| --- | --- | --- |
| `TW_RL_UPSTREAM` | `../upstream/aiops-agentic-rl` | 本机授权的 AIOps 数据、奖励模块与自动化权限检查，需含 `AIops-agent` 子模块 |
| `TW_RL_ARCHIVE` | `../aiops-rca-agent` | `runs/orig-eval-01/overlap.json`、`runs/orig-env-01/hooks.json`、`runs/orig-train-02` |
| `TW_RL_MODEL` | `~/models/Qwen3-1.7B` | 本地模型与分词器 |

训练模块整理自本地 `orig_*.py` 及单卡训练辅助函数。上述数据、外部评分器、模型和历史产物保留在各自目录，遵循对应授权。训练环境实测版本为 Python 3.10、PyTorch 2.7.1+cu128、Transformers 4.57.1、PEFT 0.17.1、veRL 0.6.0、OmegaConf 2.3.0、NumPy 1.26.4。命令中的 `agentic-search-rl` 仅提供现成 Python 环境，训练不导入其业务模块。
