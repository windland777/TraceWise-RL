# 一张推荐服务 OOM 工单，何时值得再查一次代码

本页讲解的是同一份历史记录下的概率对照。要看模型在 SDK 中自主调用真实工具、向修复会话交接以及九次独立故障的结果，请打开[现场三阶段对照](LIVE.md)。

在 TraceWise-RL 根目录执行。前两条仅需本项目和 Python 标准库。`--check` 读取双 Agent 的本机事件流，核对输入摘要、内存与容器状态。最后一条重新在本机 GPU 推理。

```powershell
python -B -X utf8 -m bridge
python -B -X utf8 -m unittest bridge.test_bridge -v
python -B -X utf8 -m bridge --check
python -B -X utf8 -m bridge --infer
```

## 先看第三步

| Qwen3-1.7B | 依次读取的记录 | 处置建议 |
| --- | --- | --- |
| Base | 容器、指标 | 转人工 |
| SFT | 指标、容器 | 转人工 |
| GRPO | 指标、容器、代码差异 | 建议修复，限制历史记录长度 |

在 `sample.json` 对比 `sft.steps[2]` 和 `grpo.steps[2]`。两个模型看到完全相同的前两项观测与动作菜单。两份输入的 token 摘要一致。此时只有查看代码和结束取证两个合法动作，SFT 分配给查看代码的概率为 28.72%，GRPO 为 68.07%。这是按合法动作重新归一化的模型概率，不能当作正确率。Base 的观测顺序不同，第三步的输入也不同。

## 如何复核交接

1. `__init__.py` 取同级 `TraceWise-Agent/runs/s4-live-20261223-233227-402479/report.json` 里的告警标题，仅读取 `events.jsonl` 中诊断会话在处置前实际取得的三项 inspect 观测。告警明确包含服务名与 OOM。部署观测仅保留变更语句，不传入提交标题、模型诊断、候选补丁或修复后的数据。
2. `__main__.py` 复用 `training.environment.Recorded`、`training.policy.encode` 与 `training.grpo.Policy`。每步只展示自行选择过的观测。取证至少两项，第三项可选。合法菜单内温度为 1，按最大概率决策。动作 `bound_history` 只表示建议，没有写入代码或调用运维工具。
3. `--infer` 使用本机 WSL Ubuntu-24.04 及同级 `agentic-search-rl/.repro/train/bin/python`，读取 `~/models/Qwen3-1.7B` 和 `aiops-rca-agent/runs/orig-train-02/{sft,rl}`。也可从 Linux 使用已配好的 GPU 环境运行。可用 `TW_RL_MODEL` 和 `TW_RL_ARCHIVE` 改模型及本机实验目录。加载时验证两个适配器摘要和父子关系，仅写本目录 `latest.json`。初次三阶段推理结果另保留为 `sample.json`。

### 对照同一次工程演练

在 `TraceWise-RL` 目录执行下面的 PowerShell 命令，可把两个项目放在同一张工单上讲。第一行查看双 Agent 实际的取证、编辑、测试及容器数据。第二行只看 1.7B 读到的证据与决策。

```powershell
python -X utf8 ..\TraceWise-Agent\demo.py --run ..\TraceWise-Agent\runs\s4-live-20261223-233227-402479
python -X utf8 -m bridge --check
```

这次 9B 实机演练在故障容器上测到 127.5 MiB 和一次 OOM。修复容器完成 531,662 次内部调用，采样峰值 14.6 MiB。上述修复数据只用于工程验收。单独运行工程目录的 `python demo.py` 会读另一场随库收录的演练，两次采样数据应分别核对。

这次推理使用实际故障记录，但取证空间限制在这单已有的三种观测。它展示跨项目读取证据和模型决策的可行性，不能推断未见故障的诊断能力。它不计入 13 场景成绩，也不会改变双 Agent 的执行流程。
