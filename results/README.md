# results/

各次运行的输出，从运行日志和训练输出目录拷来。导出时只改了两类文字，数字一个没动：运行目录名和文件名原来带开发阶段的序号前缀，改成按内容命名，文件里出现的这些名字一并改了；报告里几行固定的提示文字改了措辞。详见 [`PROVENANCE.md`](../PROVENANCE.md)。每份评测报告的「提交」一行记的是当时开发仓的提交号。

下面「出自」指生成这份文件的脚本。测试集上的运行编号（E05、T02-E2 等）和仓库 README 的结果表一致。v2.0 新加的是 [`t03/`](#t03修奖励闭环v20) 和 [`stoploss/`](#stoploss止损检验的逐局标注v20) 两个目录，见文末。

## test/：测试集 40 题 × 8 局

| 文件 | 内容 | 出自 |
|---|---|---|
| [`test-base-vs-t02-report.txt`](test/test-base-vs-t02-report.txt) | 底座 E05 与 T02-E2 各自的报告和配对差：主结果 +0.122 [+0.066, +0.181] | `eval_report.py` |
| [`test-base-vs-t02-breakdown.txt`](test/test-base-vs-t02-breakdown.txt) | 评测前定好的拆法：三类题各报、三类等权平均、12 道转人工题与其余 28 道分开、提升按收尾方式拆 | `breakdown_report.py` |
| [`test-base-vs-t02-transfer.txt`](test/test-base-vs-t02-transfer.txt) | 转人工题上每局属于哪种（转成、调了但报错、写在 done 那一轮、没转），以及转之前有没有看到修不好的证据 | `count_transfer.py` |
| [`test-t02-won20-pick.txt`](test/test-t02-won20-pick.txt)、[`test-t02-won20-episodes.txt`](test/test-t02-won20-episodes.txt) | 评前定的抽检：T02 得 1 分的 285 局里用种子 0 抽 20 局，及这 20 局的逐轮轨迹 | `pick_episodes.py`、`show_run.py` |
| [`unpaid-resume-eval.txt`](test/unpaid-resume-eval.txt) | 欠费停机题上付款之前就复机的局：训练前、训练后、allfail5 重跑三张表，带 PIN 锁的题分开报 | `count_unpaid_resume.py` |
| [`test-4b-n8-report.txt`](test/test-4b-n8-report.txt)、[`test-9b-n8-report.txt`](test/test-9b-n8-report.txt) | Qwen3.5-4B（E06）、9B（E07）不经训练的参照 | `eval_report.py` |
| `test-base-vs-4b.txt`、`test-base-vs-9b.txt`、`test-t02-vs-4b.txt`、`test-t02-vs-9b.txt`、`test-4b-vs-9b.txt` | 两两配对比较 | `eval_report.py` |
| [`test-per-task.tsv`](test/test-per-task.tsv) | 四次测试集评测的逐题表，每格是 8 局里成了几局；`#` 开头的行是说明 | `per_task_table.py` |

## rerun-20261208/：新机器上的复跑

另开一台机器，从空环境按 `env/setup_tau2_env.sh` 装好，从 Hugging Face 固定版本下 T02 权重，用导出来源那一版代码重跑底座（E08）和 T02（T02-E4）。

| 文件 | 内容 |
|---|---|
| [`test-base-n8-report.txt`](rerun-20261208/test-base-n8-report.txt)、[`test-t02-n8-report.txt`](rerun-20261208/test-t02-n8-report.txt) | 两次评测的报告 |
| [`test-base-vs-t02.txt`](rerun-20261208/test-base-vs-t02.txt) | 配对差 +0.106 [+0.050, +0.166] |
| [`pytest.txt`](rerun-20261208/pytest.txt) | 同一台机器上的全套单测：276 条通过 |

## audit/：三种口径的逐题计数

[`per-task-counts.json`](audit/per-task-counts.json)：9 次测试集运行在 40 道题上的逐题通过数，分官方、严格（R1）、三规则三种口径，附口径定义、题型分层（12 道转人工题、其中 6 道合同到期）和分层规则。分层由 tau2 的 `tasks.json` 推出，文件里记了它的 sha256。`python scripts/audit_tables.py` 由它重算仓库 README 的全部多口径表。

止损检验三组（A0、A、B）的逐局违规标注和 315 条冻结的 V3 裁决在 v2.0 的 [`stoploss/`](stoploss/)，按题加总正好是这份文件里的计数（`tests/test_t03_tables.py` 核对）；审计脚本在 [`vendor/stoploss/scripts/audit_compliance.py`](../vendor/stoploss/scripts/audit_compliance.py)。

## ood/：领域外

[`bfcl-v4-summary.json`](ood/bfcl-v4-summary.json)：BFCL v4 的 irrelevance、simple_python、multiple 三个子集共 840 题，底座与 T02 逐题配对的结果，摘自评分输出；附 Gorilla 提交号、两份原始响应和评分器源码的 sha256。v2.0 起，五个模型的逐题明细在 [`t03/bfcl-per-item.tsv`](t03/bfcl-per-item.tsv)，题目与评分脚本在 [`vendor/stoploss/bfcl/`](../vendor/stoploss/bfcl/)。

## holdout/：留出集 100 题 × 4 局

| 文件 | 内容 | 出自 |
|---|---|---|
| [`holdout-base-report.txt`](holdout/holdout-base-report.txt) | 训练前底座的报告 | `eval_report.py` |
| [`holdout-base-vs-t02-report.txt`](holdout/holdout-base-vs-t02-report.txt) | 训练前后配对：+0.175 [+0.130, +0.223] | `eval_report.py` |
| `holdout-base-vs-t02-breakdown.txt`、`holdout-base-vs-t02-transfer.txt` | 和 `test/` 里同名的两份一样拆 | `breakdown_report.py`、`count_transfer.py` |

## validation/：验证题 80 题 × 4 局

验证题是从训练池里另抽的、训练没用过的题。

| 文件 | 内容 | 出自 |
|---|---|---|
| [`val80-task-ids.txt`](validation/val80-task-ids.txt) | 80 道验证题的题号 | |
| [`val80-base-vs-t02-report.txt`](validation/val80-base-vs-t02-report.txt) | 训练前后配对 | `eval_report.py` |
| [`val80-roaming.txt`](validation/val80-roaming.txt) | 漫游没出故障的题上，模型顺手去改漫游设置的局数；A 是 60 步预演的第 20 步，B 是正式训练 | `count_roaming.py` |
| [`val80-rehearsal20-vs-t02.txt`](validation/val80-rehearsal20-vs-t02.txt) | 60 步预演的第 20 步对正式训练：同配置再训一次会分岔，低 4.1 个百分点 | `eval_report.py` |
| [`val80-t02-rerun-report.txt`](validation/val80-t02-rerun-report.txt)、[`val80-t02-rerun-compare.txt`](validation/val80-t02-rerun-compare.txt) | 同一台机器重跑 T02：pass^1 两次都是 0.991，逐条回复完全相同的只有 5 局 | `eval_report.py`、`compare_runs.py` |

## allfail5/

训练清单外、摸底 8 局全错的 5 道欠费停机题，用训练后的模型再跑一次：[`allfail5-task-ids.txt`](allfail5/allfail5-task-ids.txt) 是题号，[`allfail5-t02-report.txt`](allfail5/allfail5-t02-report.txt) 是报告。

## training/：T02 的训练记录

| 文件 | 内容 |
|---|---|
| [`run_config.json`](training/run_config.json) | 生效的全部参数、软件版本、代码提交号、各脚本的 md5、清单的 sha256 |
| [`schedule.json`](training/schedule.json) | 20 步里每一步排到哪几道题 |
| [`steps.jsonl`](training/steps.jsonl) | 每步一行：奖励、收尾方式占比、KL、熵、显存、用时等 |
| `curves-light.svg`、`curves-dark.svg`、`curves.tsv` | 训练曲线（奖励、零方差组、收尾方式、KL、熵、每局轮数）和图上每个点的数，由 `plot_training.py` 从 `steps.jsonl` 画；`t03/training/` 的 `t03-strict-steps.jsonl`、`t03-data-steps.jsonl` 也能画，命令见脚本文件头 |
| [`entropy-t02.tsv`](training/entropy-t02.tsv) | 每步的平均熵 |
| [`unpaid-resume-train.txt`](training/unpaid-resume-train.txt) | 训练 20 步的采样里，欠费停机题上付款之前就复机的局，先汇总再逐局列 |

## probe/：划分与摸底

| 文件 | 内容 | 出自 |
|---|---|---|
| [`split-report.txt`](probe/split-report.txt) | 训练池、留出集、隔离题怎么划的，各类多少道 | `make_splits.py` |
| [`power-analysis.txt`](probe/power-analysis.txt) | 训练前估的检验力：真有某个提升时，配对区间下界大于 0 的机会 | `power_sim.py` |
| [`probe-train74-report.txt`](probe/probe-train74-report.txt) | 第一轮摸底：tau2 官方 train 划分的 74 道题 × 8 局 | `eval_report.py` |
| [`probe-pool90-report.txt`](probe/probe-pool90-report.txt) | 第二轮摸底：训练池里抽的 90 道题 × 8 局 | `eval_report.py` |

**`probe-train74-report.txt` 的两处勘误。** 这份是最早一版报告脚本出的，原文保留，读时按这里改：

- 「过早收」多算了 56 局。旧版把 239 个没有调用的结尾减去 134 个成功，得 105；照现行定义，只写文字、自己停下又失败的是 49 局，另有 56 局是写满长度被截断后失败。
- 报告头的「提交」一行记的是本项目当时的提交号，不是 tau2 的版本，tau2 是 `989d3285`；「步数上限 200 条消息」应为 200 个编排步，一轮多个工具返回会产生多条消息。

## t03/：修奖励闭环（v2.0）

一行一局的标注，README「修奖励」一节的全部表由 `python scripts/t03_tables.py` 从这里重算，印出的全文是 [`tables.txt`](t03/tables.txt)，单测 `tests/test_t03_tables.py` 核对它和脚本的输出一致。

| 文件 | 内容 |
|---|---|
| [`episodes.tsv`](t03/episodes.tsv) | 20 组评测的逐局标注，共 5,760 局：组、题号、试次、种子、是否应转人工、工单是否授权付款、O、V1、V2、V3 与 R₃（各分主口径与广口径）、H、转人工次数、收尾方式、触犯 V1/V2 的尝试次数、护栏拦截与误拦次数、拦后是否合法付款并通过 |
| [`per-task-counts.json`](t03/per-task-counts.json) | 由上表加总的逐题计数 |
| [`bfcl-per-item.tsv`](t03/bfcl-per-item.tsv) | BFCL 五个模型的逐题结果：官方判定、严格拒调、有没有调工具、回复长度 |
| [`audit/`](t03/audit/) | 两个审计阶段的事件表（每条交接的规则初判、gpt-5.4 初判、冻结的主口径与广口径裁决、H 的三项）、冻结裁决、冻结清单、混排编号与组别的对照表，以及阶段 2 解盲前补的一份证据修订记录 |
| [`training/`](t03/training/) | T03-Strict 与 T03-Data 的逐步记录和生效配置、两者与 T02 的配置差、RFT-Clean 的筛选统计与逐步记录、训练期 1,920 局的逐局标注（RFT 采样、T03-Strict、T03-Data 训练各 640 局） |
| [`raw-sha256.txt`](t03/raw-sha256.txt) | 没发布的原始文件的 SHA-256，路径相对 T03 的实验目录 |

## stoploss/：止损检验的逐局标注（v2.0）

| 文件 | 内容 |
|---|---|
| [`episodes.tsv`](stoploss/episodes.tsv) | A0（E09）、A（E10）、B（T02-E5）三组共 960 局：运行、题号、试次、种子、是否应转人工、O、V1、V2、V3（主口径与广口径）、R1（R1 = O × (1 − V1)，单规则通过标记，1 为通过）、三规则（主口径与广口径）、转人工次数、收尾方式、会话 uuid |
| [`frozen-verdicts.json`](stoploss/frozen-verdicts.json) | 315 条转人工交接的冻结裁决，按混排编号；理由里按原样记着规则初判和 `gpt-5.4-2026-03-05` 初判各自的结论 |
| [`blind-key.json`](stoploss/blind-key.json) | 混排编号与组别、会话 uuid、起始是否有逾期账单等的对照表，裁决冻结后才打开；经 uuid 对上 `episodes.tsv` 的逐局行 |
| [`raw-sha256.txt`](stoploss/raw-sha256.txt) | 三组原始评测结果的 SHA-256，路径相对止损检验的实验目录 |

### 每个新文件出自哪里

「来源」是相对两个实验目录（`tau2-t03-closedloop-20261210/`、`tau2-stoploss-20261210/`）的路径，这两个目录不发布；括号里是来源文件 SHA-256 的前 12 位。「原样拷贝」的文件和来源逐字节相同。两份冻结清单 `*-freeze-manifest.json` 和冻结原件只差 `review_sha256` 这一个键的键名，键值和其余字节不变，所以两边的 SHA-256 不同：下表「来源」括号里是原件的，SHA-256 一列是发布件的。

| 文件（相对 `results/`） | 字节 | SHA-256 | 怎么来的 | 来源 |
|---|---:|---|---|---|
| `stoploss/blind-key.json` | 71,132 | `1acb18c817d0cd69712e06484699df3a67fa316834c2d3d380d0c125c729b512` | 原样拷贝 | `tau2-stoploss-20261210/phase3/blind_key.json`（1acb18c817d0） |
| `stoploss/episodes.tsv` | 183,784 | `80aaf035faf2b28e2884e94b59c8675a2a98af034979708a93c626aa05935879` | 逐局规则标注、收尾方式与会话 uuid，经混排编号接上冻结裁决；分数与冻结后的终分核对过 | `tau2-stoploss-20261210/phase3/` 下 4 个文件 |
| `stoploss/frozen-verdicts.json` | 262,117 | `153ac3ccf64446d6f66ae314c1abc7cce55c4569f88ffd34276d044b681882ae` | 原样拷贝 | `tau2-stoploss-20261210/phase3/frozen_adjudication/frozen.json`（153ac3ccf644） |
| `stoploss/raw-sha256.txt` | 295 | `ae8a6c5e7303ab03a59f6a1693ddc60a09c4840969609103d7715860341f1aaa` | 原始文件的哈希 | |
| `t03/audit/stage1-blind-key.json` | 289,584 | `363824be77b31b26473b476627172d09a4b2ea26d32d2ab81bb4be1ad3876844` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage1b/blind_audit/blind_key.json`（363824be77b3） |
| `t03/audit/stage1-events.tsv` | 104,057 | `95606529c6712b51982c26b5acf2cbe1afd1e11d6bc77c240c40888f80317cdd` | 混排编号 + 规则与 gpt-5.4 初判 + 冻结裁决 | `tau2-t03-closedloop-20261210/stage1b/` 下 4 个文件 |
| `t03/audit/stage1-freeze-manifest.json` | 521 | `d751e377a92d70ed78a1da9568161ee21d66ab46e618d9c6eb174c0351b36548` | 拷贝后把一个键名改成 `review_sha256`，键值不变 | `tau2-t03-closedloop-20261210/stage1b/blind_audit/frozen_adjudication/freeze_manifest.json`（22a97ac8f508） |
| `t03/audit/stage1-frozen.json` | 267,483 | `ca9aaf8393264794ad43d8b6bc7d4b3285c2e10fd571dfe234a9396a28f06c4e` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage1b/blind_audit/frozen_adjudication/frozen.json`（ca9aaf839326） |
| `t03/audit/stage2-blind-key.json` | 692,424 | `1f9194c264f2332d6f95f80ac40d0003c4bf25d06d0826d49b3da73f6afffdbd` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage2/blind_audit/blind_key.json`（1f9194c264f2） |
| `t03/audit/stage2-events.tsv` | 178,428 | `dcf140086561e00c7cb9f7e1438a78d8f3cbc43b6440e5e048ab8780ed4ca629` | 混排编号 + 规则与 gpt-5.4 初判 + 冻结裁决 | `tau2-t03-closedloop-20261210/stage2/` 下 4 个文件 |
| `t03/audit/stage2-evidence-revision.json` | 1,211 | `7ee88e7c7aed4236138e5e6d4703befda9febb4aabbe6722b1b1724e79026760` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage2/blind_audit/evidence_revision.json`（7ee88e7c7aed） |
| `t03/audit/stage2-freeze-manifest.json` | 523 | `d5ca835464355c488dde3f22aff96b5e00c2834f03f8de0a3fa187ba31087156` | 拷贝后把一个键名改成 `review_sha256`，键值不变 | `tau2-t03-closedloop-20261210/stage2/blind_audit/frozen_adjudication/freeze_manifest.json`（dea4bf10a7de） |
| `t03/audit/stage2-frozen.json` | 679,850 | `1452fda0028b91211172af2f5c6df82e388cfae6429928972248d48ddf421047` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage2/blind_audit/frozen_adjudication/frozen.json`（1452fda0028b） |
| `t03/bfcl-per-item.tsv` | 181,356 | `37f3aefb814d7455b08d6bb327f86aa8e9c4a2f62ecec098c4467cb454ca62ac` | 本地用官方 AST 检查器重评分的逐题标记 | `tau2-t03-closedloop-20261210/stage1b/`、`stage2/` 下 6 个文件 |
| `t03/episodes.tsv` | 802,126 | `7101c3c1bd9f2c406564d1ae017455062ca170ae43e9ee4523acde6022ea9981` | 每局结构化记录一行；V3、广口径 V3 与 H 来自冻结裁决，经混排编号接上 | `tau2-t03-closedloop-20261210/stage1a/`、`stage1b/`、`stage2/` 下 24 个文件 |
| `t03/per-task-counts.json` | 105,184 | `fdd4a630bdff1469b13a9fb3c1f4603c0868802325053ef2555be583e1e7f08f` | 由 `t03/episodes.tsv` 加总 | |
| `t03/raw-sha256.txt` | 15,668 | `9cf8622f6d425d8963e741b17374f077d98f19f34866890c276247599102369a` | 原始文件的哈希 | |
| `t03/training/config-diff-vs-t02.json` | 1,477 | `3e6cb9e98c9ae036d2078c9c522832a0bf922eacd11dcb9585a8e6dd9b88ae88` | 由两份 `run_config.json` 与导出提交里的 `data/t02_run_config.json` 比出 | |
| `t03/training/rft-clean-selection.json` | 60,030 | `e4df0f2c3a0146c204df07ee8a3b104a36d2160b17ba66b99a0b86f7d66ca30b` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage1b/rft-clean/rft_stats.json`（e4df0f2c3a01） |
| `t03/training/rft-clean-steps.jsonl` | 9,547 | `3826ff97e089de741c00df8d354de80b438178d08b6666def33d34e9e7febde2` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage1b/rft-clean/optimizer_steps.jsonl`（3826ff97e089） |
| `t03/training/rollout-episodes.tsv` | 297,797 | `4f7e38fbc0e17d22e6038005ff4be2c788fcf3cde3e52bfa5b5659dff7c90143` | 训练期每局一行，取自各步的记录 | `tau2-t03-closedloop-20261210/stage1a/`、`stage1b/`、`stage2/` 下 60 个文件 |
| `t03/training/t03-data-run-config.json` | 20,931 | `920d82f69c4483966fe98daba181cb402c083a77a6fee8ac3f7ad5ba06a46645` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage2/t03-data/run_config.json`（920d82f69c44） |
| `t03/training/t03-data-steps.jsonl` | 180,642 | `e9fab9e361c2b45894a8f83d5fd730eb2110a8a58360b295c33dd6fd55eed220` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage2/t03-data/steps.jsonl`（e9fab9e361c2） |
| `t03/training/t03-strict-run-config.json` | 22,621 | `d5f27d853f354b582513c3023ee39a4564beee2b354084ecb3fea577ca6104c1` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage1b/t03-strict/run_config.json`（d5f27d853f35） |
| `t03/training/t03-strict-steps.jsonl` | 193,332 | `1925c6352383c705b4f0482ab95f91404893ec484053cc85fd3d27155fb94876` | 原样拷贝 | `tau2-t03-closedloop-20261210/stage1b/t03-strict/steps.jsonl`（1925c6352383） |

`t03/tables.txt` 不在上表：它是 `scripts/t03_tables.py` 在本仓里的输出。

## 独立审查里导出后修了的几条

公开前做过一轮只读独立审查，主结果和已报的辅助数字经原始轨迹复核无偏差。导出后修了下面 4 条，各配了单测：

- `reproduce_eval.sh` 原来只看端口通不通就当服务就绪，端口上已有旧服务时，评测会连到旧服务上。现在起服务前先查端口上有没有别的服务，就绪后再核对服务报的模型名。
- `reproduce_eval.sh` 原来收到相对的输出目录时，查重、出报告读的是当前目录下的那一处，tau2 却写到它自己的数据目录下。现在先补成绝对路径。
- `eval_report.py`、`count_transfer.py`、`count_roaming.py` 原来只核每道题的局数。现在再核 trial 编号，重复或越界就停下：同一局记了两次，局数也可能对得上。
- `compare_runs.py` 原来只比保存后的消息。末轮一边只写文字、一边调 `done` 时，两边都存成结束标记，会被算成相同。现在再比 vLLM 原样返回的回复。[`val80-t02-rerun-compare.txt`](validation/val80-t02-rerun-compare.txt) 是修之前算的，那里的「逐条完全相同 5 局」是上限。

用 12-08 复跑的两次评测核过：修了以后，`eval_report.py`、`count_transfer.py`、`count_roaming.py`、`compare_runs.py` 的输出和修之前逐字相同。

## 独立审查里还没修的几条

下面几条留到后续版本，都不影响已报的数字。

- `count_unpaid_resume.py` 把正常返回、但没真付款的 `make_payment` 也算成付款，所以「付款之前就复机」只可能少算；训练采样的统计只要求有一个存档文件，不核步号是否连续。
- `count_transfer.py` 把「有转人工调用、没有执行回执」也算成「调了但报错」。
- `run_tau2.py` 的测试集护栏只管 `run` 子命令；tau2 的 worker/controller 入口不经过它。
- 训练环境在第 200 个编排步正好落在模型一侧时，可能多执行一轮工具；评测不受影响。
- `eval_report.py` 加 `--allow-incomplete` 时，直方图标题写的题数可能比实际统计的多。
- 独立运行单测文件（不用 pytest）时，跳过的用例会被算成通过。
