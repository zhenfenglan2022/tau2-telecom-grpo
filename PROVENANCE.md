# 来历与导出说明

本仓 2026 年 11～12 月在私有仓开发。公开时从开发仓导出成这个发布仓，git 历史从导出开始，没有改写或补造任何提交时间。

| 版本 | 导出自开发仓提交 | 提交时间（北京时间） | 内容 |
|---|---|---|---|
| v1.0 | `4a7e20884b129668cb4b87bd25163acdc1765c0f` | 2026-12-08 | 开发仓前 24 个提交（2026-11-10 至 2026-12-08）的最后一个 |
| v2.0 | `5f9e0f4583f54c9b99952f4d1da14ef541da3153` | 2026-12-11 03:26 | 4a7e2088 之后唯一的提交，只新加 99 个文件、不改旧文件：T03 闭环的代码、冻结输入与离线验收脚本，以及止损检验当时的代码（`vendor/stoploss/`） |
| v2.0.1 | 同 v2.0 | 同 v2.0 | 发布仓自己的修正：文档与一个画图脚本，见下文「v2.0.1 改了什么」 |

## v1.0 导出改了什么

全部是文字改动，由导出脚本按一张逐条列出的改动表执行，再逐个文件核对。开发仓的 100 个文件里：

1. **删掉 2 个文件。** 一份只和开发过程有关的说明，一份模型卡草稿；模型卡以 Hugging Face 上的为准。
2. **47 个文件删掉了开头记录开发过程的注释块。**
3. **34 个脚本、测试与配置文件改了注释、文档串或打印提示的措辞**，主要是去掉开发阶段的编号和对内部文档的引用。核对办法：对每个 Python 文件去掉文档串、把字符串常量置空后比较抽象语法树，43 个文件都和导出来源相同；一个测试文件里两个常量改了名，比较时已按新名对齐。Shell 脚本的非注释行逐行相同。
4. **运行目录名和结果文件名改成按内容命名**，原名带开发阶段的序号前缀，共 34 个文件改了路径。40 个文件的内容里出现这些名字，一并替换，名字里的题数、局数不变。一个目录改了名，现名 `from_scratch/`；只采样不训练时的默认输出目录随之改成 `sample-only/`。
5. **17 份结果文件里几行固定的提示文字改了措辞**，例如报告头的操作提示和区间说明里的称呼。结果里的数字一个没动：导出后逐行核对，数字有变化的只有第 6 条的哈希值，和一行提示里删掉的内部文档章节号。
6. **`data/splits/manifest.json` 的 `split_core_sha256` 重新钉了值**，因为 `scripts/split_core.py` 的注释改了。开发仓文件的值是 `2d84c62b9b730db2dd4031d2186369ca02de19b37104ab2a71c3b26debdd6c1d`，本仓文件的值是 `0dac181d985801c326252d7e8806b8959bfa4d4a81f2a08efa2f1ec21587ebb8`。各题号清单和它们的 sha256 都没变；`scripts/make_splits.py` 重算划分前会核对这个值。

导出时另加了这些文件：`README.md` 与 `results/README.md`（重写）、本页、[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)、`.github/workflows/tests.yml`、`scripts/audit_tables.py` 与 `tests/test_audit_tables.py`、`results/audit/per-task-counts.json`、`results/ood/bfcl-v4-summary.json`，以及 12-08 复跑的 `results/rerun-20261208/` 和 `env/pip-freeze-20261208.txt`。导出之后的改动都在本仓的 git 历史里。

## v2.0 导出改了什么

用同一个导出脚本和同一张改动表，v1.0 的每条规则原样保留，只为新文件加了几条。所以 v1.0 已发布的文件导出后逐字节不变：v1.0 的 110 个文件里，除了重写的 5 个（`README.md`、本页、`results/README.md`、`THIRD_PARTY_NOTICES.md`、`.github/workflows/tests.yml`），其余 105 个在构建时逐个和 v1.0 标签、和 v2.0 之前最新一个提交核对，都逐字节相同。

开发仓 5f9e0f4 共 199 个文件，98 个是 v1.0 导出过的，照旧导出。其余 101 个（有的文件不止经过一项处理）：

1. **删掉 9 个。**
   - v1.0 就删掉的 2 个：一份只和开发过程有关的说明，一份模型卡草稿。
   - 开发仓自己的校验清单 `CODE_SHA256SUMS` 和写它的 `phase0/checksums.py`。清单记的是未清理的文件在旧名字下的哈希，导出后对不上；逐文件的导出清单代替它。
   - 只能在作者租用的机器和本机上跑的 5 个验收与驱动脚本：`phase0/original_tree.py`、`phase0/remote_check.py`、`phase0/run_remote_acceptance.sh`、`phase0/run_mac_acceptance.py` 核对主机名、容器限制和本机的证据目录；`vendor/stoploss/scripts/phase2_driver.py` 是绑定租用机器主机名与路径的止损检验驱动脚本。
2. **其余 92 个照 v1.0 的规则处理。** 15 个删掉了开头记录开发过程的注释块；19 个按改动表改了文字，多数是注释、文档串或打印提示的措辞，另有第 3 条的几处；6 个内容里的运行名按内容改名；1 个改了路径（`vendor/stoploss/results/test/` 下的逐题表）；67 个原样，其中 `scripts/phase1a_preflight.py` 是 T03 训练与起服务前都要跑的 GPU 与 vLLM 工具解析器自检。
3. **v2.0 新加的改动。**
   - `vendor/stoploss/` 里带着 17 个 v1.0 文件的副本，照 v1.0 对原件的同一批改动改。
   - `phase0/validate_assets.py` 里 T03-Data 训练题集的名字：一个变量名、同名的关键字参数和校验输出里的一个标签。
   - `vendor/stoploss/scripts/audit_compliance.py` 里一行注释；它核对的逐题表 SHA-256（`ORDER_SHA`）重新钉了值。止损检验按这张表定题序，导出只改了表开头 4 行注释里的运行目录名，题序和计数没变。开发仓的值是 `a82a3e16d4c11fb507dcd8a5daa6d94db3ffcbb3253a159ab7ca858762ef0ebe`，本仓的值是 `950384f0b4d07ae71f67efc7570110befad706f3d20de42d9513c9cd90d17401`，和 v1.0 发布的 `results/test/test-per-task.tsv` 相同。
   - `vendor/stoploss/bfcl/bfcl_report.md` 的三处措辞，以及复核命令里的本机路径，改成仓库里的相对路径和通用写法。
   - `scripts/freeze_blind_review.py` 写进冻结清单的终审文件哈希，键名改成 `review_sha256`，算法和键值不变；`tests/test_t03_pipelines.py` 里对应的临时文件名和变量名跟着改。
   - `scripts/t03-run` 里开发时用的隔离克隆路径，改成 README 写的克隆路径 `/root/ai/projects/tau2-telecom-grpo`。
4. **核对。** 办法同 v1.0 第 3 条：改过的 Python 文件去掉文档串、把字符串常量置空，变量改名按新名对齐后比较抽象语法树，都和导出来源相同；字符串常量的改动和其他文字改动逐行列出，每一处都对上上面的一条。

导出后另加：重写上面 5 个文件；新加重算表的 `scripts/t03_tables.py` 与 `tests/test_t03_tables.py`，逐局标注 `results/t03/` 与 `results/stoploss/`。每个新结果文件出自哪份原始记录、SHA-256 是多少，见 [`results/README.md`](results/README.md)。

`results/t03/audit/` 的两份冻结清单和冻结原件只差一个键名：终审文件哈希的键名统一成 `review_sha256`，和本仓 `scripts/freeze_blind_review.py` 写的一致；键值和其余字节不变。

| 文件 | 原件 SHA-256 | 发布件 SHA-256 |
|---|---|---|
| `stage1-freeze-manifest.json` | `22a97ac8f508e262e19fa33556bf975f1e741550a76fcaba2c3ee8a3aab83e2d` | `d751e377a92d70ed78a1da9568161ee21d66ab46e618d9c6eb174c0351b36548` |
| `stage2-freeze-manifest.json` | `dea4bf10a7deb6de75f8ade47f688595a46e978fd03feb3f8ba2640c7e98bef0` | `d5ca835464355c488dde3f22aff96b5e00c2834f03f8de0a3fa187ba31087156` |

## v2.0.1 改了什么

导出来源仍是 `5f9e0f45`，开发仓没有对应的新提交。只改了文档和一个画图脚本，训练、评测与审计的数都没变。

- `README.md`：
  - 英文摘要里的反事实结果写明是按同一试次配对算的（45/120），拼写统一成美式；
  - 三条规则统一叫 V1、V2、V3，R1、R₃ 只指口径，免得第三条规则和三规则奖励撞名；
  - BFCL 一节写明原始响应没发布、表由 `scripts/t03_tables.py` 重算；
  - 复现一节的路径统一写成 `/root/ai/…`，双终端命令两边都先设变量，安装命令加 `set -o pipefail`；
  - T02 的固定版本改钉 `942fd36d`。它和原来钉的版本只差模型卡，权重是同一个文件。
- `results/README.md`：两处措辞。
- 本页：版本表、T02 的固定版本和这一节。
- `vendor/stoploss/bfcl/bfcl_report.md`：复核命令后加一段，说明本仓没有两份原始响应，哪几条命令跑不了。
- `scripts/plot_training.py`：也能读 T03 的训练配置，加 `--model` 参数。不带参数画出的 T02 三个文件和 v2.0 逐字节相同。这是 v1.0 发布过的文件，所以 v1.0 的 110 个文件里，逐字节不变的从 105 个变成 104 个。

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
| `4a7e20884b129668cb4b87bd25163acdc1765c0f` | 2026-12-08 | `rerun-20261208/` 下 3 份报告；也是 v1.0 的导出来源 |
| `5f9e0f4583f54c9b99952f4d1da14ef541da3153` | 2026-12-11 | v2.0 的导出来源。`stoploss/` 与 `t03/` 出自 12-10～12-11 的运行，代码和冻结输入在这些运行之后才提交，结果文件里没有记代码提交号；能对上的是权重、排题和冻结输入的 SHA-256（见 `t03/training/*-run-config.json` 与 `data/asset_freeze.json`） |

公开前的只读独立审查针对开发仓提交 `2dd9e83919bca7cf5626ba59e65ce555ecbefe29`（2026-12-08）。审查记录不随仓发布，结论见 README 的「局限与已知问题」和 [`results/README.md`](results/README.md) 末尾。

`training/run_config.json` 和各报告里记的脚本 md5，指开发仓当时的文件。本仓脚本的注释改过，md5 对不上是预期的；逻辑是否相同，按上面 v1.0 第 3 条的办法核对。

## T03 的离线重放

T03 的模型没在第二台机器上重训或复评。代替的做法是：每局的结构化记录拉回本机后，按严格模式离线重放环境，逐个动作重新执行，和在线记录逐动作一致。重放回执不随仓发布，各次的局数如下：

| 阶段 | 重放的运行 | 局数 |
|---|---|---:|
| 1A | p0 的 A0（E12）、A（E13）、B（T02-E6）各 320 局；RFT 采样 640 局 | 1,600 |
| 1B | T03-Strict、RFT-Clean 在 p0、p2 下各 320 局；T03-Strict 训练 640 局 | 1,920 |
| 2 | 5 个测试集组各 320 局、8 个反事实组各 240 局；T03-Data 训练 640 局 | 4,160 |
| 合计 | 评测 5,760 局，训练与采样 1,920 局 | 7,680 |

## 权重

| 模型 | 仓库与固定版本 | 权重文件的 SHA-256 |
|---|---|---|
| 底座 | `Qwen/Qwen3.5-2B`，revision `15852e8c16360a2fea060d615a32b45270f8a8fc` | `model.safetensors-00001-of-00001.safetensors`：`aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1` |
| T02 | `HGFC-LZF/tau2-telecom-grpo-qwen3.5-2b`，revision `942fd36d3e341ac1ba1ddf9f99dfdf804e3193e5` | `model.safetensors`：`136c557466d8f2bfc50e8f758df4b9366f956e6f243ad576f93db60c8944e75e` |
| T03-Strict | `HGFC-LZF/tau2-telecom-grpo-qwen3.5-2b-t03-strict`，revision `8ff2382baade29cd569ad565a338d6d177292cc7` | `model.safetensors`：`03ae0c940d09b78a4aa8ac99a1981e099c1b9b8df3392cf9c6654cc289461491` |

T02 和 T03-Strict 都是各自训练输出的第 20 步。T03-Data 与 RFT-Clean 的权重没有发布。

## 没随本仓发布的

- 开发过程中的笔记、审查记录和草稿。
- **原始轨迹。** 止损检验与 T03 闭环每局的原始记录（结构化的对话与工具调用、tau2 的结果文件）和离线重放回执，连同两个实验目录里的其他运行文件共约 1 GB。本仓只放从中算出的逐局、逐题标注和冻结裁决，它们足够重算 README 的全部表；原始文件的 SHA-256 列在 [`results/t03/raw-sha256.txt`](results/t03/raw-sha256.txt) 和 [`results/stoploss/raw-sha256.txt`](results/stoploss/raw-sha256.txt)，路径相对各自的实验目录。
- T03-Data 与 RFT-Clean 的权重：一个是负结果，一个是对照。
- 上面删掉的 9 个文件。
- 导出时生成的逐文件对照表：每个文件在开发仓的路径与 sha256、本仓的路径与 sha256、经过了哪几步改动。它存档在作者处。
