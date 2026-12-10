# 来历与导出说明

本仓 2026 年 11～12 月在私有仓开发：24 个提交，2026-11-10 至 2026-12-08。公开时，从开发仓提交 `4a7e20884b129668cb4b87bd25163acdc1765c0f` 导出成这个发布仓，git 历史从导出开始。没有改写或补造任何提交时间。

## 导出改了什么

全部是文字改动，由导出脚本按一张逐条列出的改动表执行，再逐个文件核对。开发仓的 100 个文件里：

1. **删掉 2 个文件。** 一份只和开发过程有关的说明，一份模型卡草稿；模型卡以 Hugging Face 上的为准。
2. **47 个文件删掉了开头记录开发过程的注释块。**
3. **34 个脚本、测试与配置文件改了注释、文档串或打印提示的措辞**，主要是去掉开发阶段的编号和对内部文档的引用。核对办法：对每个 Python 文件去掉文档串、把字符串常量置空后比较抽象语法树，43 个文件都和导出来源相同；一个测试文件里两个常量改了名，比较时已按新名对齐。Shell 脚本的非注释行逐行相同。
4. **运行目录名和结果文件名改成按内容命名**，原名带开发阶段的序号前缀，共 34 个文件改了路径。40 个文件的内容里出现这些名字，一并替换，名字里的题数、局数不变。一个目录改了名，现名 `from_scratch/`；只采样不训练时的默认输出目录随之改成 `sample-only/`。
5. **17 份结果文件里几行固定的提示文字改了措辞**，例如报告头的操作提示和区间说明里的称呼。结果里的数字一个没动：导出后逐行核对，数字有变化的只有第 6 条的哈希值，和一行提示里删掉的内部文档章节号。
6. **`data/splits/manifest.json` 的 `split_core_sha256` 重新钉了值**，因为 `scripts/split_core.py` 的注释改了。开发仓文件的值是 `2d84c62b9b730db2dd4031d2186369ca02de19b37104ab2a71c3b26debdd6c1d`，本仓文件的值是 `0dac181d985801c326252d7e8806b8959bfa4d4a81f2a08efa2f1ec21587ebb8`。各题号清单和它们的 sha256 都没变；`scripts/make_splits.py` 重算划分前会核对这个值。

导出时另加了这些文件：`README.md` 与 `results/README.md`（重写）、本页、[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)、`.github/workflows/tests.yml`、`scripts/audit_tables.py` 与 `tests/test_audit_tables.py`、`results/audit/per-task-counts.json`、`results/ood/bfcl-v4-summary.json`，以及 12-08 复跑的 `results/rerun-20261208/` 和 `env/pip-freeze-20261208.txt`。导出之后的改动都在本仓的 git 历史里。

## 结果文件对应开发仓的哪个提交

评测报告和训练配置里记的提交号都是开发仓的。下表列出每个提交号出现在哪些结果文件里，路径相对 `results/`：

| 开发仓提交 | 日期 | 出现在 |
|---|---|---|
| `fc9609dd4f698ccc46761408f8540b478e68d7ca` | 2026-11-18 | `probe/probe-train74-report.txt`（报告头把它标成 tau2，实为本项目的提交，见 [`results/README.md`](results/README.md) 的勘误） |
| `42f08753fb89c6771272b64c3d62f154c7b36195` | 2026-11-20 | `probe/probe-pool90-report.txt`、`holdout/holdout-base-report.txt`、`holdout/holdout-base-vs-t02-report.txt` |
| `820400a8079a6f0ef1859f06993879903f34860f` | 2026-11-27 | `validation/val80-base-vs-t02-report.txt`、`validation/val80-rehearsal20-vs-t02.txt` |
| `4e4d860c7b95aa769706bf880d01425cbecd5913` | 2026-11-28 | `training/run_config.json`（T02 训练，记为这个提交加未提交的改动），`holdout/holdout-base-vs-t02-report.txt`、`validation/` 下 3 份报告 |
| `96762755085b5bce75d5b318695839d0ea7e71d0` | 2026-12-06 | `test/` 下底座与 T02 的报告、逐题表、抽检轨迹和 3 份与 4B/9B 的对照，`allfail5/allfail5-t02-report.txt` |
| `91155401f14502fa789735ac5cbc88d9f0386599` | 2026-12-08 | `test/` 下 4B、9B 的报告与对照、逐题表，`validation/val80-t02-rerun-report.txt` |
| `4a7e20884b129668cb4b87bd25163acdc1765c0f` | 2026-12-08 | `rerun-20261208/` 下 3 份报告；也是本仓的导出来源 |

公开前的只读独立审查针对开发仓提交 `2dd9e83919bca7cf5626ba59e65ce555ecbefe29`（2026-12-08）。审查记录不随仓发布，结论见 README 的「局限与已知问题」和 [`results/README.md`](results/README.md) 末尾。

`training/run_config.json` 和各报告里记的脚本 md5，指开发仓当时的文件。本仓脚本的注释改过，md5 对不上是预期的；逻辑是否相同，按上面第 3 条的办法核对。

## 权重

| 模型 | 仓库与固定版本 | 权重文件的 SHA-256 |
|---|---|---|
| 底座 | `Qwen/Qwen3.5-2B`，revision `15852e8c16360a2fea060d615a32b45270f8a8fc` | `model.safetensors-00001-of-00001.safetensors`：`aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1` |
| T02 | `HGFC-LZF/tau2-telecom-grpo-qwen3.5-2b`，revision `c78060103978b4c5d7ff7c987dec02409940384a` | `model.safetensors`：`136c557466d8f2bfc50e8f758df4b9366f956e6f243ad576f93db60c8944e75e` |

T02 是训练输出的 `checkpoint-20`。

## 没随本仓发布的

- 开发过程中的笔记、审查记录和草稿。
- 止损检验与 BFCL 的逐局、逐题原始输出。本仓只放从中算出的逐题计数和摘要，摘要里记了源文件的 sha256；逐局标注和审计脚本随 v2.0 发布。
- 导出时生成的逐文件对照表：每个文件在开发仓的路径与 sha256、本仓的路径与 sha256、经过了哪几步改动。它存档在作者处。
