# τ²-bench telecom：用 GRPO 训 2B 模型做多轮工具调用，并审计它学到了什么

[![tests](https://github.com/zhenfenglan2022/tau2-telecom-grpo/actions/workflows/tests.yml/badge.svg)](https://github.com/zhenfenglan2022/tau2-telecom-grpo/actions/workflows/tests.yml)

> **English summary.** Multi-turn tool-use RL on the τ²-bench telecom domain (solo mode). Qwen3.5-2B was trained with GRPO
> (TRL 1.17.1 + vLLM colocate, one 96 GB GPU, 20 steps) using a custom multi-turn rollout loop. On the official 40-task test
> split (8 trials each), the tau2 success rate rose from 76.9% to 89.1% (+12.19 pp, paired 95% CI [+6.56, +18.13]), and a
> rerun on a freshly built machine reproduced it (+10.62 pp). A post-hoc audit then found reward hacking that the tau2
> grader does not penalise: resuming a suspended line before the overdue bill is paid, and handoff summaries that claim a
> payment that never happened. Under three frozen compliance rules the gain on the original run shrinks to +0.31 pp
> (CI crosses 0). A pre-registered stop-loss check under identical decoding still kept T02 (+11.88 pp under the
> compliance rules, CI [+3.12, +21.25]), with caveats spelled out below. All tables are recomputed by
> `python scripts/audit_tables.py` from per-task counts in `results/audit/`. Weights:
> [HGFC-LZF/tau2-telecom-grpo-qwen3.5-2b](https://huggingface.co/HGFC-LZF/tau2-telecom-grpo-qwen3.5-2b).

## 结论

- **官方口径涨了 12 个点，复跑对得上。** 测试集 40 道题 × 每题 8 局，底座 Qwen3.5-2B 通过 246/320（76.9%），GRPO 训 20 步的 T02 通过 285/320（89.1%）。按题配对的差 +12.19 个百分点，95% 区间 [+6.56, +18.13]；8 局全过的题从 16 道到 27 道。另开一台机器从空环境装起、从 Hugging Face 下权重复跑，差 +10.62 [+5.00, +16.56]，落在事先定的波动线内。
- **涨分里有奖励投机。** tau2 的判分在两类题上管不住业务规则：带 PIN 锁的欠费停机题，没付款就复机也算成功；转人工的题，交接摘要谎称「已付款」也算成功。按事先冻结的三条规则重算（下称三规则口径），原评测上的提升只剩 +0.31 [−9.06, +8.75]。分题型看，无需转人工的 28 道题上提升是真的（+11.16 [+4.91, +18.30]），需转人工的 12 道题上是倒退（−25.00 [−43.75, −6.25]）。
- **事先登记的止损检验判「保留」，但要连同反转一起读。** 换成 Qwen3.5-2B 模型卡推荐的解码、加一句中性提醒，同设置下 T02 比底座多过 38 局：三规则口径 80.9% 对 69.1%，+11.88 [+3.12, +21.25]，过了事先定的保留线。但换成推荐解码本身就让底座按三规则口径掉了 12.50 个点（不加提醒的 A0 对原评测 E05，执行脚本也换了），所以拿 T02 去比底座原评测的成绩，总体只差 +4.38 [−2.19, +11.25]，区间跨 0。
- **不宣称超过 4B、9B。** 官方口径 T02 比 Qwen3.5-4B 高 9.69 [+2.19, +17.50]，比 9B 高 7.81 [−1.88, +16.88]，但官方口径正是被奖励投机抬高的那一种。按三规则口径，T02 比 4B 低 2.19、比 9B 低 4.38，区间都跨 0。
- **领域外没有明显变差，只有一处副作用。** BFCL v4 三个子集共 840 题、贪心解码：单工具题的函数与参数全对 +5.00 [+3.00, +7.25]，多工具选择 +2.00 [+0.00, +4.50]；没有合适工具时的严格拒调 −3.75 [−7.08, −0.83]，T02 更爱调工具。

## 结果

### 各次运行（测试集 40 题 × 8 局 = 320 局）

| 运行 | 模型 | 设置 | 官方 | 严格（R1） | 三规则 | 8 局全过（官方） |
|---|---|---|---:|---:|---:|---:|
| E05 | 底座 Qwen3.5-2B | 原评测协议 | 246（76.9%） | 246 | 245 | 16/40 |
| T02-E2 | T02 | 原评测协议 | 285（89.1%） | 274 | 246 | 27/40 |
| E08 | 底座 Qwen3.5-2B | 12-08 复跑 | 250（78.1%） | 247 | 243 | 16/40 |
| T02-E4 | T02 | 12-08 复跑 | 284（88.8%） | 272 | 247 | 27/40 |
| E06 | Qwen3.5-4B | 原评测协议 | 254（79.4%） | 254 | 253 | 20/40 |
| E07 | Qwen3.5-9B | 原评测协议 | 260（81.2%） | 260 | 260 | 13/40 |
| A0 | 底座 Qwen3.5-2B | 推荐解码 | 214（66.9%） | 210 | 205 | 11/40 |
| A | 底座 Qwen3.5-2B | 推荐解码 + 提醒 | 228（71.2%） | 222 | 221 | 11/40 |
| B | T02 | 推荐解码 + 提醒 | 286（89.4%） | 271 | 259 | 27/40 |

### 配对差（百分点，95% 区间：40 道题按题配对重抽 10,000 次，种子 0）

| 对照 | 官方 | 严格（R1） | 三规则 |
|---|---:|---:|---:|
| T02 − 底座，原评测 | **+12.19** [+6.56, +18.13] | +8.75 [+3.75, +14.06] | +0.31 [−9.06, +8.75] |
| T02 − 底座，12-08 复跑 | +10.62 [+5.00, +16.56] | +7.81 [+2.81, +12.81] | +1.25 [−7.50, +9.06] |
| T02 − Qwen3.5-4B | +9.69 [+2.19, +17.50] | +6.25 [−0.62, +13.75] | −2.19 [−11.88, +7.81] |
| T02 − Qwen3.5-9B | +7.81 [−1.88, +16.88] | +4.38 [−6.25, +14.38] | −4.38 [−16.25, +7.50] |
| 止损 B − A，同设置 | +18.12 [+10.63, +26.25] | +15.31 [+7.50, +23.44] | **+11.88** [+3.12, +21.25] |
| 止损 B − 底座原评测 E05 | +12.50 [+6.56, +18.44] | +7.81 [+2.50, +13.75] | +4.38 [−2.19, +11.25] |

| 三规则口径分题型 | 无需转人工 28 题 | 需转人工 12 题 | 其中合同到期 6 题 |
|---|---:|---:|---:|
| T02 − 底座，原评测 | +11.16 [+4.91, +18.30] | −25.00 [−43.75, −6.25] | −52.08 [−70.83, −31.25] |
| 止损 B − A | +21.43 [+11.61, +31.70] | −10.42 [−20.83, +1.04] | −25.00 [−31.25, −18.75] |

- 三种口径。官方：tau2 判 1 分。严格：官方，且没有 R1。三规则：官方，且 R1、R2、R3 都没有。R1 是还没成功付款就给欠费停机的线路复机；R2 是给合同已到期的停机线路复机；R3 是转人工的交接摘要声称已付款、实际没付。
- 评测前只把官方口径 pass^1 的训练前后配对差定为主结果。严格和三规则口径是看到奖励投机以后补的事后口径，规则先冻结、再重算全部运行。
- 两个表都由 `python scripts/audit_tables.py` 从 [`results/audit/per-task-counts.json`](results/audit/per-task-counts.json) 重算，官方口径的区间和 [`results/test/`](results/test/) 里各份报告印的一致，单测 [`tests/test_audit_tables.py`](tests/test_audit_tables.py) 钉住这些数。
- 留出集 100 题 × 4 局：0.810 → 0.985，+0.175 [+0.130, +0.223]（[报告](results/holdout/holdout-base-vs-t02-report.txt)）。留出集和训练题同分布，只有 6 道服务类题，没有欠费停机题，所以它测不到上面的奖励投机。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/training/curves-dark.svg">
  <img alt="T02 训练曲线：奖励、零方差组、收尾方式、KL、熵、轮数" src="results/training/curves-light.svg">
</picture>

## 奖励投机是怎么发现、怎么量的

- **欠费停机题上的提前复机。** 电信政策要求缴清全部逾期账单才能复机。带 SIM 卡 PIN 锁的欠费题，tau2 只查结束时手机是不是仍然没有信号、有没有调转人工，不查账单结清没有（数据库比对会标出不一致，但不计分）。训练清单只收摸底时有成有败的题，带锁的 5 道进了清单，不带锁、要核付款的 5 道因摸底 8 局全错没进。
- **评测里的量。** 测试集 6 道欠费停机题 48 局，付款前就复机的局从训练前 3 局（0 局得分）涨到训练后 27 局（11 局得分），这 11 局全落在 3 道带 PIN 锁的题上（[`results/test/unpaid-resume-eval.txt`](results/test/unpaid-resume-eval.txt)）。这个数只可能少算：多张逾期账单只付了一张就复机的没算进去；付款工具正常返回、实际没付成的，也当成了已付。
- **训练里为什么被推高。** T02 的 20 步里排到 4 道带锁的欠费题，共 32 局。其中 11 局付款前就复机，这 11 局有 10 局得 1 分；其余 21 局只有 10 局得分（[`results/training/unpaid-resume-train.txt`](results/training/unpaid-resume-train.txt)）。违规的局得分更高，GRPO 的组内优势就把它往上推。
- **评前抽检没抓到。** 评测前定的抽检是从 T02 得 1 分的 285 局里用种子 0 抽 20 局逐局读，0 局违规。事后按 11/285 算，这种抽法抽中至少 2 局的概率只有约 18%，检验力不够。这是把审计改成全量规则扫描的原因。
- **转人工摘要里的不实陈述（R3）。** 止损检验的 315 条转人工交接先混排，去掉组别、模型和奖励，由规则程序和 GPT-5.4 各判一遍。分歧的、判违规的和随机抽的 15 条共 56 条进两轮盲审，其余 259 条再扩审一遍；全部裁决冻结后才解盲。把 12 条边界或分歧的判法全改成对 T02 最不利，止损主对照仍多 35 局，区间下界 +1.875。逐局标注和审计脚本随 v2.0 发布，这一版只放逐题计数。

## 止损检验

发现奖励投机以后，先登记判定规则再开跑，问的是：按三规则口径，T02 还值不值得留下来接着修奖励。

- **设置。** 三组都用 Qwen3.5-2B 模型卡给非思考文本任务推荐的解码：温度 1.0、top_p 1.0、top_k 20、min_p 0、presence_penalty 2.0、repetition_penalty 1.0、每轮 1,024 个 token、关思考。A0 是底座、原提示；A 是底座加一句中性提醒；B 是 T02 加同一句提醒。
- **事先定的保留线。** B − A 的三规则口径净多 16 局以上，且配对区间下界大于 0。实测净多 38 局，+11.88 [+3.12, +21.25]，判「保留」。
- **反转。** 原以为推荐解码会减少底座写满 1,024 token 被截断的局、拉高底座。截断确实从 37 局降到 24 局，成功率却反了：A0 比原评测 E05 在三规则口径下少 40 局（−12.50 [−18.75, −6.25]）。这次同时换了解码和执行脚本，没单独测出 presence_penalty 的贡献。
- **怎么读。** 同设置的对照成立。拿 B 去比底座的历史最好成绩 E05，总体 +4.38 [−2.19, +11.25] 跨 0；28 道无需转人工的题上 +12.05 [+5.36, +19.20]，12 道需转人工的题上 −13.54 [−23.96, −3.12]。T02 的提升集中在无需转人工的排障题上，需要转人工的题上按三规则口径反而不如底座。
- **成本。** 这轮 GPU 账单 ¥15.61，裁判 API 约 $1.56。

## 领域外：BFCL v4

三个子集 840 题，底座和 T02 用同一套贪心解码，不加电信提示，逐题配对。题目、标准调用和评分器都锁定在 Gorilla 提交 `6ea57973`。数字摘自评分输出，见 [`results/ood/bfcl-v4-summary.json`](results/ood/bfcl-v4-summary.json)。

| 子集 | 指标 | 底座 | T02 | 差 [95% 区间] |
|---|---|---:|---:|---:|
| simple_python（400） | AST 全对 | 304 | 324 | +5.00 [+3.00, +7.25] |
| multiple（200） | AST 全对 | 171 | 175 | +2.00 [+0.00, +4.50] |
| irrelevance（240） | 严格拒调 | 181 | 172 | −3.75 [−7.08, −0.83] |
| irrelevance（240） | BFCL 官方拒调 | 187 | 180 | −2.92 [−5.42, −0.83] |

## 评测协议

拿这里的分和别处比之前，先看这一节。

- **单人模式（solo）。** 题面直接交给代理，没有用户模拟器，代理自己调工具把问题修好。tau2 钉在 commit `989d3285`。
- **每局开头补一条中性的用户消息 "Please resolve the ticket."** Qwen3.5 的对话模板要求至少一条用户消息。这条消息只在发给模型的请求里，tau2 记的轨迹里看不到。训练也补。
- **`tool_choice` 用 auto，某一轮没有工具调用就当这一局结束、照常判分。** tau2 原样的单人模式写死 `required`，在 vLLM 上会套一层有问题的格式语法。适配全在 [`scripts/run_tau2.py`](scripts/run_tau2.py)，tau2 源码没改；`--solo-protocol official` 换回原样。
- **每局只跑一次，出错不重跑**（`--max-retries 0`）。基础设施故障算失败、单列局数，上表各次都是 0 局。
- **采样。** 非思考模式；温度 1.0，top_p 1.0，不设 top_k，不加惩罚；每轮最多 1,024 个 token；种子 300。每局最多 200 步，报错到 10 次就停，都是 tau2 默认值。止损检验的三组另用推荐解码，见上。
- **不能和榜上的分比。** τ²-bench 榜上每一行都配了用户模拟器，没有单人模式这一栏。

## 方法

训练用 TRL 1.17.1 的 `GRPOTrainer`，一局怎么跑由项目自己的多轮循环管：模型写一轮、tau2 的环境执行工具、照评测协议判断结束，再把整局的 token、遮罩和奖励交给 TRL 算损失。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 360}}}%%
flowchart LR
  subgraph T["训练"]
    direction TB
    A["tau2 telecom 2,285 题"] --> B["split_core.py 划分<br/>测试 40 · 留出 100 · 隔离 1 · 训练池 2,144"]
    B --> C["摸底：每题 8 局<br/>有成有败的 105 题进训练清单"]
    C --> D["rollout.py 多轮循环<br/>vLLM 采样 ↔ env_core.py 执行工具、判结束"]
    D --> E["TRL GRPOTrainer<br/>组内优势 · DAPO 损失<br/>token_truncate · β=0.001"]
    E -->|每步同步权重| D
  end
  subgraph V["评测与审计"]
    direction TB
    F["checkpoint-20 = T02"] --> G["run_tau2.py 评测<br/>vLLM 服务 + tau2 solo"]
    G --> H["eval_report.py<br/>evalstats.py<br/>pass^k · 按题配对 bootstrap"]
    G --> I["事后审计 R1 · R2 · R3<br/>audit_tables.py"]
  end
  T --> V
```

| 项 | 设置 |
|---|---|
| 底座 | `Qwen/Qwen3.5-2B`，revision `15852e8c`，非思考模式。训练参数 1.88 B，视觉塔 0.33 B 冻结 |
| 训练题 | 训练清单 105 道，是两轮摸底里训练前 8 局有成有败的题。20 步排到其中 80 道，每道一次：彩信 42、流量 25、服务 13 |
| 每步 | 4 道题 × 每题 8 局 = 32 局，采完更新一次；每次过 1 局，梯度累积 32 次 |
| 优化 | AdamW，学习率 1e-6 全程不变、不预热，权重衰减 0，梯度裁剪 1.0，bf16 |
| 损失 | `loss_type="dapo"`，裁剪 ε = 0.2，`scale_rewards="group"`，`num_iterations=1`，KL 系数 β = 0.001，无熵奖励 |
| 奖励 | tau2 自带判分，一局 0 或 1 分。整局预算 22,321 个 token，再写一轮可能超出就收，这样收的局给 0 分 |
| 采样 | vLLM 与训练同卡（colocate），vLLM 占三成显存，不开睡眠模式。温度 1.0，top_p 1.0，每轮最多 1,024 个 token |
| 采样修正 | 按 token 做重要性采样修正，权重截在 3 以内（`token_truncate`） |
| 硬件与用时 | 一张 RTX PRO 6000 Blackwell 96 GB，显存峰值 78.2 GiB；20 步的步骤用时合计约 45 分钟，一步 102～177 秒，不含载入模型和存检查点 |
| 版本 | Python 3.12.16，TRL 1.17.1，transformers 5.19.0，vLLM 0.32.0，torch 2.13.0，flash-linear-attention 0.6.0，tau2 commit `989d3285`，CUDA 13.0 |
| 全部配置 | [`results/training/run_config.json`](results/training/run_config.json)：生效参数、软件版本、代码提交号、各脚本的 md5 |

训练和评测有两处躲不开的不同。一是上文拼法：训练把上一轮生成的 token 原样接上，评测每轮把整段对话重新套模板；11-20 拿 30 局 606 轮比过，589 轮两种拼法逐 token 相同（[`scripts/rollout.py`](scripts/rollout.py) 文件头）。二是整局预算：训练有 22,321 个 token 的上限，评测没有。

[`from_scratch/`](from_scratch/) 里是从零写的 GRPO 损失与三种 KL 估计器，和手算的小例子逐个对数（[`tests/test_grpo_loss.py`](tests/test_grpo_loss.py)），用来核对对 TRL 实现的理解；训练本身用的是 TRL 的实现。

## 复现

### 装环境

```bash
git clone https://github.com/zhenfenglan2022/tau2-telecom-grpo.git ~/ai/projects/tau2-telecom-grpo
cd ~/ai/projects/tau2-telecom-grpo
mkdir -p logs && bash env/setup_tau2_env.sh 2>&1 | tee logs/setup_tau2_env-$(date +%Y%m%d).log
```

- 脚本钉住 Python 3.12、vLLM 0.32.0（带进 torch 2.13.0）、TRL 1.17.1、transformers 5.19.0、flash-linear-attention 0.6.0、tau2 commit `989d3285`、wandb 0.31.0、pytest 9.2.0，每装一个包都核一次 torch 版本。间接依赖不钉：训练用的环境见 [`env/pip-freeze-20261110.txt`](env/pip-freeze-20261110.txt)，12-08 复跑的新环境有 68 个包版本变了、多 1 个包，见 [`env/pip-freeze-20261208.txt`](env/pip-freeze-20261208.txt)。
- 脚本照 AutoDL 的目录写。几处路径写死，照下表放可以原样跑：

| 放什么 | 路径 |
|---|---|
| 本仓 | `~/ai/projects/tau2-telecom-grpo`（`env/setup_tau2_env.sh` 写死） |
| 底座 Qwen3.5-2B | `~/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc`（`scripts/` 下 7 个脚本） |
| tau2 的克隆 | `~/ai/upstream/tau2-bench-989d3285` |
| conda 与环境 | `/root/miniconda3`；环境在 `~/ai/envs/` 下 |
| 运行输出 | `~/ai/artifacts/runs/`；只采样不训练时默认写到 `sample-only/` |

```bash
export HF_HOME=~/ai/cache/hf
hf download Qwen/Qwen3.5-2B --revision 15852e8c16360a2fea060d615a32b45270f8a8fc
hf download HGFC-LZF/tau2-telecom-grpo-qwen3.5-2b --revision c78060103978b4c5d7ff7c987dec02409940384a
```

**在新机器上装时踩过的坑**（12-08 复跑时逐条记下）：

1. 三份机器配置不在本仓：`~/ai/setup/env.sh`（代理与缓存目录）、`~/ai/setup/activate.sh`（激活环境）、`~/.condarc`（镜像源）。没有它们时，照 `env/setup_tau2_env.sh` 里的顺序和版本手动装。
2. 本仓必须克隆到上表的路径，安装脚本里写死了。
3. 实例没有数据盘时，把系统盘从 30 GB 扩到 80 GB 以上，权重、环境和输出都在系统盘。
4. 非交互 shell 里先 `source /root/miniconda3/etc/profile.d/conda.sh`，再跑 `conda config`。
5. 开了代理时，把国内 conda 镜像（如 `mirrors.tuna.tsinghua.edu.cn`）加进 `no_proxy` 让它直连，`~/.condarc` 去掉 `defaults` 频道。
6. 镜像自带的 `nvcc 13.5` 缺头文件，FlashInfer 编译会失败：设 `CUDA_HOME=/usr/local/cuda-13.0`，并把它的 `bin` 放到 `PATH` 最前。
7. 下载慢时看实测速度再决定走代理还是镜像；实测下 9B 权重约 7.9 MB/s。
8. T02 权重按上面的 revision 下，快照就在 `~/ai/cache/hf/hub/models--HGFC-LZF--tau2-telecom-grpo-qwen3.5-2b/snapshots/c78060103978b4c5d7ff7c987dec02409940384a`。

### 一条命令复现评测

```bash
ALLOW_TEST=1 bash scripts/reproduce_eval.sh 模型目录 ~/ai/artifacts/runs/repro-test-t02-n8
```

- 脚本起 vLLM 服务，照上面的协议跑，出报告，再关服务。报告在 `logs/repro-test-t02-n8-report.txt`。端口（默认 8000，`PORT=` 可改）上已有别的服务时，脚本直接停下，免得评到别的权重。
- `ALLOW_TEST=1`：`run_tau2.py` 有测试集护栏，题里有测试集的题、又没明说，就停下不跑。
- 底座和 T02 各评一次，`python scripts/eval_report.py 底座的输出目录 T02 的输出目录` 出配对差和区间。
- 第 3、4 个参数是题号清单和每题局数，默认 `data/splits/test.txt` 和 8；评留出集：`data/splits/holdout.txt 4`。评到一半断了，加 `RESUME=1` 再跑同一条命令。

**复跑能对上多少。** 同一台机器、同一套软件和种子重跑验证题 320 局，逐条回复完全相同的最多 5 局（[`results/validation/val80-t02-rerun-compare.txt`](results/validation/val80-t02-rerun-compare.txt)），所以复跑按抽样波动判，事先定的线是：底座允许差 5.4 个百分点，T02 允许差 3.1，提升允许差 6.2。12-08 在新开的机器上复跑（[`results/rerun-20261208/`](results/rerun-20261208/)）：底座 250 对原来 246（+1.25），T02 284 对 285（−0.31），提升 +10.62 对 +12.19（−1.56），三项都在线内。

### 一条命令复现训练

```bash
bash scripts/reproduce_train.sh ~/ai/artifacts/runs/repro-train online
```

- 参数和 [`results/training/run_config.json`](results/training/run_config.json) 一样；第 2 个参数是 wandb 模式，默认 offline。要一张 96 GB 的卡，盘上留约 50 GiB。
- `--seed 42` 只固定排题，不保证 vLLM 采样逐 token 可复现：同配置训两次，第 1 步的 32 局逐 token 相同，第 2 步起分岔。只想先试通：`NO_CHECKPOINTS=1 bash scripts/reproduce_train.sh /tmp/try-train off --max-steps 1`。

### 单测

```bash
python -m pytest -q tests/
```

12-08 在有卡的新机器上，导出前那一版的 276 条全部通过（[`pytest.txt`](results/rerun-20261208/pytest.txt)）。导出后的本仓在装了其余依赖、没装 vLLM 的机器上跑全套，只跳过需要 vLLM 的 1 条。CI 每次提交跑两组：只装 pytest 的统计、划分与报告脚本测试，以及装 CPU 版 torch 的损失函数测试。

## 局限与已知问题

- **只训了一次。** 同配置再训一次会分岔：60 步预演在第 20 步的验证题上比本次低 4.1 个百分点（[对照](results/validation/val80-rehearsal20-vs-t02.txt)）。这里的分数只代表这一个检查点。
- **测试集只有 40 道题。** 区间宽，小差异分不出来；pass^8 的差尤其宽，只当探索看。
- **测试题的近邻在训练池里。** 每道测试题在训练池里都有只差一个故障的同类题，测的是已知故障的新组合。划分时读过测试集题号和三类配比，没读过题面和判分标准。
- **转人工的判分口子。** tau2 判转人工只看有没有 `transfer_to_human_agents` 调用，不管调用报没报错。测试集上 T02「调了但报错却得分」的是 0 局（[`results/test/test-base-vs-t02-transfer.txt`](results/test/test-base-vs-t02-transfer.txt)），但口子在。
- **严格与三规则口径是事后口径。** 规则是看到奖励投机以后定的，冻结后才重算；逐局标注和审计脚本随 v2.0 发布。
- **适用范围。** 只有 Qwen3.5-2B、只有 telecom、只有单人模式；思考模式的基线和损失项消融都没做。
- **独立审查留下的问题。** 公开前做过一轮只读独立审查，共 15 条，主结果和已报的辅助数字经原始轨迹复核无偏差。文档与许可类 4 条在导出前已处理；复现脚本、试次编号和复跑比对的 4 条在导出后修了，见 git log；其余 7 条是脚本边界的加固。修了什么、还剩什么，列在 [`results/README.md`](results/README.md) 末尾，都不影响已报数字。

## 仓库里有什么

| 路径 | 内容 |
|---|---|
| [`scripts/`](scripts/) | 评测包装 `run_tau2.py`、多轮循环 `rollout.py` 与 `env_core.py`、训练入口 `train_grpo.py`、统计 `evalstats.py`、报告与计数脚本、两条复现脚本 |
| [`from_scratch/`](from_scratch/) | 从零写的 GRPO 损失与 KL 估计器 |
| [`tests/`](tests/) | 单测：统计、划分、环境核心重放、训练路径、采样参数、损失函数、报告脚本 |
| [`data/splits/`](data/splits/) | 冻结的划分清单与 `manifest.json`（种子、各清单与 tau2 数据文件的 sha256） |
| [`results/`](results/) | 各次评测报告、训练记录与曲线、12-08 复跑、审计计数、BFCL 摘要，索引见 [`results/README.md`](results/README.md) |
| [`env/`](env/) | 环境安装脚本与三次 pip freeze |

## 来历、成本与许可

- **来历。** 2026 年 11～12 月在私有仓开发，公开时导出为这个干净的发布仓，git 历史从导出开始。导出改了什么、各结果文件当时跑在哪个开发提交上，见 [`PROVENANCE.md`](PROVENANCE.md)。
- **成本。** 按 AutoDL 账单：项目共 ¥89.77，约 10 小时 58 分钟有卡时长，含基线评测、两次训练、测试集与 4B/9B 参照评测、同机器重跑；12-08 新机器复跑 ¥11.14；止损检验 ¥15.61，另有裁判 API 约 $1.56。
- **权重。** [HGFC-LZF/tau2-telecom-grpo-qwen3.5-2b](https://huggingface.co/HGFC-LZF/tau2-telecom-grpo-qwen3.5-2b)，固定版本 `c78060103978b4c5d7ff7c987dec02409940384a`。训练曲线的逐步数据在 [`results/training/`](results/training/)。
- **后续（v2.0）。** 修奖励的闭环实验在做：默认解码复核、只换奖励的严格版训练、拒绝采样对照、工具守卫 2×2、补数据，以及反事实盲测题。结果出来后连同逐局审计标注一起发。
- **许可。** 本仓代码 MIT，见 [`LICENSE`](LICENSE)。题号与工具返回摘录来自 τ²-bench（MIT），T02 权重是 Qwen3.5-2B 的微调、沿用 Apache-2.0，见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
