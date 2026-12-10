# results/

各次运行的输出，从运行日志和训练输出目录拷来。导出时只改了两类文字，数字一个没动：运行目录名和文件名原来带开发阶段的序号前缀，改成按内容命名，文件里出现的这些名字一并改了；报告里几行固定的提示文字改了措辞。详见 [`PROVENANCE.md`](../PROVENANCE.md)。每份评测报告的「提交」一行记的是当时开发仓的提交号。

下面「出自」指生成这份文件的脚本。测试集上的运行编号（E05、T02-E2 等）和仓库 README 的结果表一致。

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

逐局的违规标注、冻结的 R3 裁决和审计脚本不在这一版，随 v2.0 发布。

## ood/：领域外

[`bfcl-v4-summary.json`](ood/bfcl-v4-summary.json)：BFCL v4 的 irrelevance、simple_python、multiple 三个子集共 840 题，底座与 T02 逐题配对的结果，摘自评分输出；附 Gorilla 提交号、两份原始响应和评分器源码的 sha256。逐题明细和评分脚本不在这一版。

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
| `curves-light.svg`、`curves-dark.svg`、`curves.tsv` | 训练曲线（奖励、零方差组、收尾方式、KL、熵、每局轮数）和图上每个点的数，由 `plot_training.py` 从 `steps.jsonl` 画 |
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
