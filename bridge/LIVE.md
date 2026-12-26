# 把 1.7B 放进实际诊断会话

本页记录首次 9 单接入验证，保留当时的工具菜单和实验结果。当前的 [13 类场景验收](MATRIX.md) 单独统计。现在重跑商品与广告服务时还可查询 Jaeger 和 flagd，因此工具序列可能变化。Kafka 积压可通过 `--case s3` 单独执行。

这次实验回答两个问题。第一，学生能否在真实工具返回之后继续决策，完整走过 SDK、权限检查与控制器。第二，正确取证后，选出的处置办法是否合理。两项分别验收。

**[打开本机实验记录](../index.html)**　·　[动作到工具的适配](sdk_session.py)　·　[按步推理](worker.py)　·　[现场读数](otel.py)　·　[逐项复核](score.py)

## 现场结果

正式批次为 `sdk-20261224-013228-004739`。每类故障独立触发三次，分别用 Base、SFT、GRPO。相同场景的首轮输入摘要相同，后续读数随现场变化。另一次商品服务 Base 试跑不计入本表。九个诊断会话合计 56 次模型决策、25 次真实取证，全部能从策略选择追溯到 SDK 授权和 MCP 回执。

| 实际故障 | Base | SFT | GRPO |
| --- | --- | --- | --- |
| 商品详情返回 500 | 资源异常，转人工 | 资源异常，转人工 | 资源异常，建议运维处置 |
| 广告服务高负载 | 资源异常，转人工 | 资源异常，转人工 | 资源异常，转人工 |
| 推荐服务 OOM | 发布回归，选择代码修复但拒绝补丁 | 发布回归，转人工 | 发布回归，查部署差异，建议限制历史长度并交接 9B |

**怎么读这三行？** 商品故障要求归为配置或依赖，三个阶段都错了。GRPO 选对处置，不能算整单通过。广告故障期间，独立探针看到 CPU 分别达到 4.153、4.017、3.998 核，三次均识别资源异常，也均选择转人工。两类有唯一动作要求的工单中，模型动作分别命中 0/2、0/2、1/2。告警标题明示服务名，不能拿服务命中证明未知根因定位能力。

推荐服务三次都发生了 OOM，容器均以 137 退出。只有 GRPO 主动读完部署差异并选中限制历史长度。9B 在独立会话中读取隔离副本，第一次拟定的容量不符合要求，第二次待替换原文不匹配，Hook 两次拦截，第三次编辑获准。两项目标测试从 1 败 1 过变成 2 过。5,000 次探针调用后，历史记录增量从 5,000 条降为 999 条。全套测试仍有 7 个既有失败，未新增失败。修复容器在 128 MiB 上限下完成 526,794 次内部调用，采样峰值 15.28 MiB，观测到 0 次 OOM。只验收了这一份隔离补丁，没有发布。

**范围**　同一故障每阶段仅一单。三个阶段的故障类型均命中 2/3。现有数据能证明模型调用和修复交接跑通，不能证明 GRPO 的整体准确率或修复成功率提升。复查结果以本机控制器的 `route` 和 `verified` 为准。`original_route` 是控制器内部的分流标签，不代表执行过外部操作。

可直接核对 [GRPO 事件流](../runs/sdk-20261224-013228-004739/s4/grpo/events.jsonl)、[补丁差异](../runs/sdk-20261224-013228-004739/s4/grpo/candidate.diff)、[回归报告](../runs/sdk-20261224-013228-004739/s4/grpo/pytest-after.json)、[容器验收](../runs/sdk-20261224-013228-004739/s4/grpo/report.json) 和[本地卡片](../runs/sdk-20261224-013228-004739/s4/grpo/feishu-card.html)。上述原始文件只在本机保留，离线展示读取[脱敏汇总](../reports/live.json)。

## 1. 看清模型和程序各自做了什么

```text
                   当次告警
                      |
            TraceWise 诊断 Agent
             Claude Agent SDK
                      |
    +------------> 1.7B 策略 <---- Base / SFT / GRPO
    |                 |
    |     从允许的动作中选择下一步
    |                 |
    |        +--------+--------+
    |        |                 |
    |    inspect 查证       提交结构化诊断
    |        |                 |
    |   PreToolUse Hook     服务、类别、处置、补丁选项
    |        |                 |
    |      MCP 工具         控制器核验证据与权限
    |        |                 |
    |   当前环境返回         +---+--------------+
    +--------+             |                  |
                         人工复核          授权修复
                                              |
                                     释放 1.7B 显存
                                              |
                                   9B 独立修复会话
                                              |
                                  隔离编辑、回归、容器验证
```

- **模型选择动作。** [worker.py](worker.py) 保持训练时的提示模板、合法动作与顺序，按温度 1 计算合法选项的条件概率，选最大值。Base 无任务训练增量，SFT 与 GRPO 分别恢复完整适配器，切换前校验摘要和父权重。使用单字母动作，SDK 收到的是适配器翻译后的工具 JSON。
- **SDK 实际执行。** [sdk_session.py](sdk_session.py) 复用工程的 `Session.invoke` 与 `Session.run`。每一步检查 SDK 返回的工具名、来源、顺序和内容是否与 MCP 回执一致，才将已读取证据交给学生。每次最多选一个新来源。至少取证两次，本次每单有三个可用来源。没有将预期答案或采样窗口的验收数据发给模型。
- **控制器负责分流。** `escalate`、未知服务或 `abstain` 进入人工复核。`hybrid` 映射为运维建议和修复需求。`confidence` 取 0 或 0.6 仅用于兼容控制器的路由阈值。证据列表由实际读过的来源填充，这两个字段均不计作模型能力。原始选择保存在 `policy_decisions`。
- **权限相互独立。** 每轮都在隔离的本地 SDK 会话里执行。诊断只开放 `inspect`。没有命令执行、生产变更、记忆写入、Skill 注入或飞书外发。代码修复只允许授权的推荐服务工单，必须先查部署差异，再进入隔离工作目录。单卡依次加载两个模型，9B 只接收交接内容并自行写补丁。

## 2. 在自己电脑上复查

工作目录为 `TraceWise-RL`。下面只读本机已有事件，既不启动服务也不触发故障。

```powershell
$run = 'runs/sdk-20261224-013228-004739'
python -B -X utf8 -m bridge.score $run
python -B -X utf8 -m bridge.export_live $run
Get-Content -Encoding utf8 "$run/s4/grpo/events.jsonl" |
    ForEach-Object { $_ | ConvertFrom-Json } |
    Select-Object role, event, tool, decision
```

从 `schedule.json` 找到场景和模型阶段。进入例如 `s4/grpo/`，按时间读 `events.jsonl`。每次 `generation.policy.steps` 对应学生实际选的字母、动作分布与提示摘要。紧随其后的 `pre_tool_use` 和 `tool` 要有相同的工具调用 ID。`sdk_result` 表示这个角色完成交接。最终结果查 `report.json`。`feishu-card.html` 为离线预览。

商品和广告单独核对 `window.json`，包含正常、故障、实际读取和回滚复测。商品故障要求现场请求返回 5xx，广告故障要求 CPU 较基线增加至少一个核。控制探针与模型读取分开记录。推荐服务核对 `oom.json`、`leak-inspect-oom.json`、`leak-events.json` 及样本。重启为实验程序完成，不能归为学生自动止血。

## 3. 重新实测

需要现有 Windows SDK 环境、WSL Ubuntu-24.04、Docker、两个本机模型和 1.7B 适配器。训练和适配器目录见[训练环境](../training/README.md)。本机启动器与个人路径见[工程说明](../../TraceWise-Agent/runtime/README.md)。启动其他模型前先确保 GPU 空闲。默认依次使用三种权重，无需重训。

在 `TraceWise-RL` 下只跑 GRPO 的推荐服务故障。该命令会在本机创建一个私有网络隔离、128 MiB 受限的容器，触发一次真实 OOM。可用 `--help` 只看参数。

```powershell
$py = '..\aiops-rca-agent\.repro\aiops-rl\Scripts\python.exe'
& $py -B -X utf8 ..\TraceWise-Agent\runtime\dual_agent.py live17 --case s4 --stage grpo
```

完整三阶段对照使用九次独立故障。商品和广告需要本机专用 aiops01 环境。先查 `status`。以下启停步骤针对实验前已停止的环境，原本就在运行的环境可直接用 `check`，结束时保留它。

```powershell
$py = '..\aiops-rca-agent\.repro\aiops-rl\Scripts\python.exe'
$stack = '..\aiops-rca-agent\stack\manage.py'
& $py -B -X utf8 $stack status
& $py -B -X utf8 $stack start
if ($LASTEXITCODE) { throw '环境启动未通过' }
try {
    & $py -B -X utf8 -m bridge.live --case s1 s2 s4 --stage base sft grpo
    if ($LASTEXITCODE) { throw '请查看本次运行目录的最后一条事件' }
    & $py -B -X utf8 $stack check
    if ($LASTEXITCODE) { throw '服务复查未通过' }
} finally {
    & $py -B -X utf8 $stack stop
}
```

命令为每次启动新建 `runs/sdk-时间戳`，单阶段不会混入配对对照。`s1` 和 `s2` 都等学生第一次请求工具后才打开限时故障窗口，独立进程负责回滚。入口在每单结束后检查服务、回滚与清理，出现异常即停止。`s4` 每次用相同提交和负载配置重新构建隔离容器，Docker 退出时检查并删除本次容器，保留日志。实测读数可以不同。想在完全相同的输入上比较概率，请看[同输入复盘](README.md)。
