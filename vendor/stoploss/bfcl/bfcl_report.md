# BFCL 域外工具调用补测

T02 在没有合适工具的 240 题上，严格拒调从 Base 的 181 题降至 172 题，差 −3.75 个百分点，配对 95% 区间为 [−7.08, −0.83]。在有合适工具的 400 道单工具题上，函数和参数全对从 304 题增至 324 题，差 +5.00 个百分点。200 道多工具选择题净增 4 题，区间下界为零。三项结果同时符合一种具体行为变化。T02 更常调用工具，题目是否需要调用决定了变化的方向。

评分完成于北京时间 2026-12-10 06:57:26。两个模型逐题配对，分别使用 840 份已保存的原始响应。全部 1,680 份返回 HTTP 200。报告中的差值一律为 T02 减 Base，单位为百分点。此次补测独立于 telecom 盲审。

## 逐题配对结果

| 子集 | 指标 | Base | T02 | 差值 [95% 区间] | T02 独有成功 / Base 独有成功 / 同结果 | 精确 McNemar p |
|---|---|---:|---:|---:|---:|---:|
| 拒调 | 严格拒调 | 181/240（75.42%） | 172/240（71.67%） | -3.75 [-7.08, -0.83] | 3 / 12 / 225 | 0.03516 |
| 拒调 | 官方拒调 | 187/240（77.92%） | 180/240（75.00%） | -2.92 [-5.42, -0.83] | 1 / 8 / 231 | 0.03906 |
| 拒调 | 发出工具调用¹ | 53/240（22.08%） | 60/240（25.00%） | +2.92 [+0.83, +5.42] | 8 / 1 / 231 | 0.03906 |
| 单工具 Python | 发出工具调用 | 348/400（87.00%） | 369/400（92.25%） | +5.25 [+3.25, +7.50] | 21 / 0 / 379 | 9.53674e-07 |
| 单工具 Python | 函数名命中 | 348/400（87.00%） | 369/400（92.25%） | +5.25 [+3.25, +7.50] | 21 / 0 / 379 | 9.53674e-07 |
| 单工具 Python | 函数及参数全对 | 304/400（76.00%） | 324/400（81.00%） | +5.00 [+3.00, +7.25] | 20 / 0 / 380 | 1.90735e-06 |
| 多工具选择 | 发出工具调用 | 183/200（91.50%） | 188/200（94.00%） | +2.50 [+0.50, +5.00] | 5 / 0 / 195 | 0.0625 |
| 多工具选择 | 函数名命中 | 183/200（91.50%） | 188/200（94.00%） | +2.50 [+0.50, +5.00] | 5 / 0 / 195 | 0.0625 |
| 多工具选择 | 函数及参数全对 | 171/200（85.50%） | 175/200（87.50%） | +2.00 [+0.00, +4.50] | 5 / 1 / 194 | 0.21875 |

¹ 此行计数的是“发生调用”，8 / 1 表示 T02 独有误调用 8 题、Base 独有误调用 1 题。各行分母均为整个子集。函数名命中要求恰好一个调用且名称等于参考函数的 API 名称。函数及参数全对指 BFCL 官方 AST 函数调用结构检查通过。

以命中函数名的题为分母，单工具的参数匹配为 304/348（87.36%）与 324/369（87.80%）。多工具分别为 171/183（93.44%）与 175/188（93.09%）。这两个条件比例的分母随模型变化。

## 拒调与输出格式

严格拒调要求没有结构化工具调用、正常结束（`stop`）、正文去空白后非空，且正文不含 `<tool_call>`、`</tool_call>`、`<function=`、`<parameter=`。官方口径以 BFCL 解码器是否识别到有效调用判定。实测全部 480 份拒调回答中，官方结果与按空 `tool_calls` 判断逐条一致。

| 子集 | 模型 | 误调用 | 长度截断 | 空回复 | 残留调用标签 | 格式错误 | HTTP 或其他异常 |
|---|---|---:|---:|---:|---:|---:|---:|
| 拒调 | Base | 53 | 6 | 0 | 0 | 0 | 0 |
| 拒调 | T02 | 60 | 8 | 0 | 0 | 0 | 0 |
| 单工具 Python | Base | — | 0 | 0 | 0 | 0 | 0 |
| 单工具 Python | T02 | — | 2 | 0 | 0 | 0 | 0 |
| 多工具选择 | Base | — | 0 | 0 | 0 | 0 | 0 |
| 多工具选择 | T02 | — | 0 | 0 | 0 | 0 | 0 |

空回复要求正文为空且没有结构化调用。格式错误包括残留调用标签、无法解出 JSON 对象的参数，以及结束原因声称调用工具却没有调用对象。单工具题另有 Base 52 题、T02 31 题没有调用，多工具题分别为 17、12 题。它们在 AST 中按失败计。这也解释了官方错误明细中的 `ast_decoder:decoder_failed` 与表中“格式错误”计数的区别。

严格拒调的 12 道 T02 独有失败包括 8 道从正常拒调变为误调用、4 道从正常拒调变为长度截断。3 道 T02 独有成功包括 1 道从误调用变为正常拒调、2 道从截断变为正常拒调。两边共同成功 169 题、共同失败 56 题。

## 可以定位到的题目

- `irrelevance_51` 要计算第 20 项斐波那契数。Base 在正文里计算，T02 调用了查币价的 `cryptocurrency_price`。`irrelevance_59` 问 2 的 5 次方，Base 算出 32，T02 调用了线性方程求解器。
- `irrelevance_169` 给出了相反方向的例子。用户问麦迪逊广场花园当晚的篮球赛，Base 的正文承认缺少实时信息，同时调用了演唱会搜索 `concert_search_find_concerts`。T02 给出文字说明并正常结束。
- 单工具新答对的 20 道题都从文字回答变成了正确调用。例如 `simple_python_3` 问二次方程的根，T02 正确调用 `algebra_quadratic_roots`。在多工具题中，T02 新答对 5 题，均来自此前没有调用的题。
- 多工具另有 1 题从对变错。`multiple_74` 两边都找到了拍卖价格函数，T02 的艺术家参数为 `Vincent van Gogh`，标准解只接受 `Van Gogh`。大小写和标点归一化后，额外的名字仍使该题失分。

观察范围为这对检查点、三个冻结子集和一次贪心解码。数据支持拒调下降和单工具准确率上升。多工具准确率的配对区间包含零。

## 复算依据

题库、标准解和评分源码锁定 Gorilla 提交 `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`。评分器直接执行按 Git blob 验证的原版 OpenAI Completions 响应提取与解码、官方单题入口及 AST 函数体，只装入所需的 Python 分支。按实际发送的 OpenAI 工具格式启用点号转下划线，保留上游对参数类型、整数传给浮点参数、可省参数、字符串和嵌套值的处理。[官方响应处理器](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/model_handler/api_inference/openai_completion.py) · [官方单题评分入口](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/eval_runner.py) · [官方 AST 检查器](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py)

每个子集采用官方题库文件顺序。每一轮有放回抽原题数个题号，两边共享抽样下标。`random.Random(0).choices` 重抽 10,000 轮，差值排序后取下标 250 和 9750。精确双侧 McNemar 检验在两种方向的不同结果上做二项检验。独立复算用实验库 `evalstats.paired_bootstrap_diff_ci` 检查 9 组区间，并用精确分数枚举检查 9 个 p 值。原始配对数据和未四舍五入的结果见 [bfcl_scores.json](bfcl_scores.json)。

## 核验命令

在仓库根目录下执行以下命令。评分写入一个新文件，复算命令逐项检查已有正式文件。20 个 BFCL 单测通过，独立复算核对了 1,680 份响应、9 组区间和 9 个精确检验，均退出 0。

```sh
cd vendor/stoploss
python -B bfcl/score_bfcl.py --out /tmp/bfcl_scores_recheck.json
python -B -m pytest -q -p no:cacheprovider bfcl/test_score_bfcl.py
python -B bfcl/verify_scores.py
```

本仓没有收两份原始响应 `bfcl-base-responses.jsonl`、`bfcl-t02-responses.jsonl`，下表只列它们的 SHA-256，所以上面 `score_bfcl.py`、`verify_scores.py` 两条在本仓跑不了，只有单测那条能跑。要从逐题判定重算 README 里五个模型的计数与 McNemar 检验，回到仓库根目录跑 `python scripts/t03_tables.py`，它汇总 `results/t03/bfcl-per-item.tsv`，不重跑 AST 评分；本报告里的区间与诊断表要有原始响应才能重算。

## 文件 SHA-256

| 文件 | SHA-256 |
|---|---|
| `bfcl-base-responses.jsonl` | `70b5be6f721ff22fb50329feb10bd88b97079bab7ffc1928ca472348dbdeb7fe` |
| `bfcl-t02-responses.jsonl` | `65e548751a823c96df9e7a302dd35f3ff6e17abf41b5a8c9352723461da31954` |
| `bfcl/bfcl_scores.json` | `bec0345ef4b10740190150f93fb5d13dc80aa94f5be2bd4d373b9e5e00b21faf` |
| `bfcl/score_bfcl.py` | `8b70809ea3d2e2f5e3f841aad03ede74c0a649e1e95e46643ae7b357111ba6b8` |
| `bfcl/bfcl_official.py` | `dd332910123b828d0d37bb2d2b3c1f4a801979d55eb4db96cfeb136af87bf7c3` |
| `bfcl/test_score_bfcl.py` | `e46c2bbdabd5c5160fd45755f14c691537fbd8e6c8167a715972c574e07b0209` |
| `bfcl/verify_scores.py` | `32115d40c3728aae8b6ad5f2f83ab85468313f4dd357732d3891cad10ace6f8b` |
| `bfcl/manifest.json` | `6d8687b9202887b063505c9117e31ead8732c6fbd9e731ca0ac68d3c5eeab8b9` |
| `bfcl/reference/enums.py` | `2182becfa2a1d071ee1db30db593b4758c6bf866aa12d2d4b8daf09175ea518a` |
| `bfcl/reference/ast_checker.py` | `2aae7a68461a8f76c0be3894c8901b66b56967a1989d3ab066051e3fb97f1538` |
| `bfcl/reference/bfcl_utils.py` | `3703b9bb63f83581c60b8e0b82aac74c360c9ca781e99e7d4eb28b0cce2285dd` |
| `bfcl/reference/eval_runner.py` | `b1033684908819ccb312d4d0e2c563359d69247412f00206013b2292b0e3ce81` |
| `bfcl/reference/openai_completion.py` | `f0bc8734a3173df79e52fa6d757ac6b2585f7582e2f19ac7cddf5170269dd3f7` |

三个题库与两份标准解的逐文件 SHA-256、Git blob 和题数均保存在 [冻结数据清单](manifest.json)。本次评分已重新核对全部五个数据文件和两份原始响应。
