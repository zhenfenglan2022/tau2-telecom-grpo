#!/usr/bin/env bash
#
# 一条命令复现评测：起 vLLM 服务 → 照评测协议跑 → 出报告 → 关服务。
# 起服务和跑题的参数，和当初评测试集时一字不差，只多写明了一个种子：
#   非思考模式；tool_choice 用 auto；温度 1.0、top_p 1.0、每轮 max_tokens 1024；
#   种子 300（tau2 的默认值，这里写明，免得以后 tau2 改默认值）；每题 8 次；并发 32；
#   某一轮没有工具调用，就当这一局结束，由 run_tau2.py 补 done、照常判分。
#
# 用法：在仓库根目录、激活装好 tau2 与 vLLM 的环境以后跑
#   bash scripts/reproduce_eval.sh 模型目录 输出目录 [题号清单] [每题次数]
#   - 题号清单默认 data/splits/test.txt，每题次数默认 8。
#   - 评测试集要另加环境变量 ALLOW_TEST=1。run_tau2.py 有测试集护栏：题里有测试集的题、
#     命令里又没写 --allow-test，就停下不跑。脚本不自动加，免得护栏形同虚设。
#   - SERVED_NAME：给 vLLM 服务起的名字，默认 qwen3.5-2b；评 4B 时写 qwen3.5-4b。
#     名字只进记录，不影响采样。
#   - PORT：默认 8000。
#   - 输出目录要还不存在。评到一半断了，要接着评，加 RESUME=1 再跑同一条命令：
#     run_tau2.py 先查已有的局里报错的是哪一种，再交给 tau2 续跑。
# 例：
#   ALLOW_TEST=1 bash scripts/reproduce_eval.sh ~/ai/artifacts/runs/train-t02/checkpoint-20 ~/ai/artifacts/runs/repro-test-t02-n8
# 跑完的报告在 logs/输出目录名-report.txt；跑题的终端输出在 logs/输出目录名.txt，服务日志在 logs/vllm-serve-输出目录名.txt。
set -euo pipefail

MODEL=${1:?第 1 个参数：模型目录}
OUT=${2:?第 2 个参数：输出目录}
TASKS=${3:-data/splits/test.txt}
TRIALS=${4:-8}
NAME=${SERVED_NAME:-qwen3.5-2b}
PORT=${PORT:-8000}
# 相对路径先补成绝对路径：tau2 会把相对的 --save-to 放到它自己的数据目录下，和这里查重、出报告读的就不是一处。
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
TAG=$(basename "$OUT")

if [ ! -f scripts/run_tau2.py ]; then echo "[reproduce_eval] 请在仓库根目录跑" >&2; exit 2; fi
if ! command -v vllm >/dev/null; then echo "[reproduce_eval] 找不到 vllm：先激活环境" >&2; exit 2; fi
if [ ! -d "$MODEL" ]; then echo "[reproduce_eval] 模型目录不存在：$MODEL" >&2; exit 2; fi
if [ ! -f "$TASKS" ]; then echo "[reproduce_eval] 题号清单不存在：$TASKS" >&2; exit 2; fi
if [ -e "$OUT" ] && [ "${RESUME:-0}" != 1 ]; then
  echo "[reproduce_eval] 输出目录已存在：$OUT。复现从空目录开始；要接着评，加 RESUME=1" >&2
  exit 2
fi

ALLOW=()
if [ "${ALLOW_TEST:-0}" = 1 ]; then ALLOW=(--allow-test); fi

mkdir -p logs "$(dirname "$OUT")"
SERVE_LOG="logs/vllm-serve-$TAG.txt"

# 端口上已经有服务在答，就不起：否则新服务起不来，评测却会连到旧服务，评的就不是这份权重。
if curl -s -o /dev/null --max-time 5 "http://127.0.0.1:$PORT/v1/models"; then
  echo "[reproduce_eval] 端口 $PORT 上已经有服务在答：先关掉它，或用 PORT=别的端口" >&2
  exit 2
fi

# setsid 让服务自成一个进程组，结束时连同它起的子进程一起关掉。
setsid vllm serve "$MODEL" \
  --served-model-name "$NAME" \
  --port "$PORT" \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --language-model-only \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  >"$SERVE_LOG" 2>&1 &
SERVER=$!
stop_server() {
  kill -TERM -- "-$SERVER" 2>/dev/null || true
  wait "$SERVER" 2>/dev/null || true
}
trap stop_server EXIT

echo "[reproduce_eval] 起服务：$MODEL，名字 $NAME，日志 $SERVE_LOG，输出到 $OUT。最多等 20 分钟"
ready=0
for _ in $(seq 1 240); do
  if ! kill -0 "$SERVER" 2>/dev/null; then echo "[reproduce_eval] 服务没起来，看 $SERVE_LOG" >&2; exit 1; fi
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then ready=1; break; fi
  sleep 5
done
if [ "$ready" != 1 ]; then echo "[reproduce_eval] 20 分钟还没就绪，看 $SERVE_LOG" >&2; exit 1; fi
served=$(curl -sf "http://127.0.0.1:$PORT/v1/models" \
  | python -c 'import json, sys; print(" ".join(m["id"] for m in json.load(sys.stdin)["data"]))') \
  || { echo "[reproduce_eval] 读不出端口 $PORT 上服务的模型名，看 $SERVE_LOG" >&2; exit 1; }
case " $served " in
  *" $NAME "*) ;;
  *) echo "[reproduce_eval] 端口 $PORT 上的服务报的模型名是「$served」，不是 $NAME" >&2; exit 1 ;;
esac
echo "[reproduce_eval] 服务就绪。权重精度：$(grep -m1 -o 'dtype=torch[.a-z0-9]*' "$SERVE_LOG" || echo 日志里没找到)"

python scripts/run_tau2.py run \
  --domain telecom --agent llm_agent_solo --user dummy_user \
  --agent-llm "hosted_vllm/$NAME" \
  --agent-llm-args "{\"api_base\": \"http://127.0.0.1:$PORT/v1\", \"temperature\": 1.0, \"top_p\": 1.0, \"max_tokens\": 1024}" \
  --task-split-name full --task-ids-file "$TASKS" ${ALLOW[@]+"${ALLOW[@]}"} \
  --num-trials "$TRIALS" --seed 300 --max-concurrency 32 \
  --save-to "$OUT" \
  2>&1 | tee "logs/$TAG.txt"

python scripts/eval_report.py "$OUT" >"logs/$TAG-report.txt"
echo "[reproduce_eval] 局数齐了。报告：logs/$TAG-report.txt"
