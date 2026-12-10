#!/usr/bin/env bash
#
# 新建 tau2 环境，装项目开工时定下的那一组版本，再加两个辅助包。
# 只装包，不用 GPU，无卡模式可以跑。
#
# 用法（在项目根目录）：
#   mkdir -p logs && bash env/setup_tau2_env.sh 2>&1 | tee logs/setup_tau2_env-$(date +%Y%m%d).log
# logs/ 不进仓库，新克隆的仓库里没有它，所以先建。
# 前提：AutoDL 上先跑过 ~/ai/setup/proxy-up.sh，下载都走代理。
#
# 可以重复跑：环境、克隆已经在的就跳过，只补装缺的。
#
# 想在不动现有环境的前提下，从头验一遍这个脚本，就换一个环境名和克隆目录，版本清单另存：
#   ENV_NAME=tau2-check TAU2_DIR=/tmp/tau2-check FREEZE_DIR=/tmp \
#     bash env/setup_tau2_env.sh 2>&1 | tee /tmp/setup-check.log

set -eo pipefail

ENV_NAME=${ENV_NAME:-tau2}
PYTHON_VERSION=3.12
VLLM_VERSION=0.32.0
TRL_VERSION=1.17.1
TRANSFORMERS_VERSION=5.19.0
FLA_VERSION=0.6.0
WANDB_VERSION=0.31.0
PYTEST_VERSION=9.2.0
TORCH_EXPECTED=2.13.0
TAU2_COMMIT=989d3285ae669e49503324bdb9981bf14fccedeb
TAU2_DIR="${TAU2_DIR:-$HOME/ai/upstream/tau2-bench-${TAU2_COMMIT:0:8}}"
PROJECT_DIR="$HOME/ai/projects/tau2-telecom-grpo"
FREEZE_DIR="${FREEZE_DIR:-$PROJECT_DIR/env}"

# 无卡模式只有 0.5 核、2 GiB 内存：
#   --no-cache-dir：不写 pip 缓存，免得装大包时内存被撑爆
#   --no-compile：装的时候不预编译 .pyc，首次 import 时再编，省下 0.5 核上的大把时间
PIP_INSTALL="python -m pip install --no-cache-dir --no-compile"

step() { echo; echo "=== [$(date '+%F %T')] $*"; }

# 每装完一个包都核对一次：torch 被换掉，vLLM 的编译件就和它对不上。
# pip 这时只在输出末尾打一行依赖冲突的 ERROR，不会停下；
# 编译件对不上的错，要等 import、起服务或训练时才炸。
check_torch() {
  local v
  v=$(python -c 'import importlib.metadata as m; print(m.version("torch"))')
  if [ "$v" != "$TORCH_EXPECTED" ]; then
    echo "❌ torch 变成了 $v，应为 $TORCH_EXPECTED。停在这里，别往下装。"
    exit 1
  fi
  echo "torch 仍是 $v"
}

step "0. 准备：conda 与代理"
source /root/miniconda3/etc/profile.d/conda.sh
# env.sh 设代理、缓存与临时目录。它的最后一行在非 AutoDL 机器上返回非零，不算错。
source "$HOME/ai/setup/env.sh" || true
echo "https_proxy=${https_proxy:-未设}"

step "1. 建 conda 环境 $ENV_NAME（Python $PYTHON_VERSION）"
if conda env list | awk '{print $NF}' | grep -qx "$HOME/ai/envs/$ENV_NAME"; then
  echo "环境已存在，跳过创建"
else
  conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
fi
# activate.sh 的最后一行同样可能返回非零，激活成没成功看下一行的判断。
source "$HOME/ai/setup/activate.sh" "$ENV_NAME" || true
if [ "${CONDA_DEFAULT_ENV:-}" != "$ENV_NAME" ]; then
  echo "❌ 没有激活到 $ENV_NAME"
  exit 1
fi
echo "python = $(command -v python)"
python -V
python -m pip install --no-cache-dir -U pip

step "2. vLLM $VLLM_VERSION：先装它，由它决定 torch 的版本"
$PIP_INSTALL "vllm==$VLLM_VERSION"
check_torch

step "3. TRL $TRL_VERSION"
$PIP_INSTALL "trl==$TRL_VERSION"
check_torch

step "4. transformers $TRANSFORMERS_VERSION"
$PIP_INSTALL "transformers==$TRANSFORMERS_VERSION"
check_torch

step "5. flash-linear-attention $FLA_VERSION：Qwen3.5 线性注意力层的快速内核"
$PIP_INSTALL "flash-linear-attention==$FLA_VERSION"
check_torch

step "6. tau2，钉在 commit ${TAU2_COMMIT:0:8}"
mkdir -p "$HOME/ai/upstream"
if git -C "$TAU2_DIR" cat-file -e "${TAU2_COMMIT}^{commit}" 2>/dev/null; then
  echo "已有克隆，commit 也在：$TAU2_DIR"
else
  if [ ! -d "$TAU2_DIR/.git" ]; then
    git init --quiet "$TAU2_DIR"
    git -C "$TAU2_DIR" remote add origin https://github.com/sierra-research/tau2-bench.git
  fi
  # 只取钉住的这一个 commit，不拉全部历史。
  # 11-09 第一次用 git clone 拉全部历史，下到 300 多 MB 时失败：fetch-pack: invalid index-pack output。
  git -C "$TAU2_DIR" fetch --depth 1 origin "$TAU2_COMMIT"
fi
git -C "$TAU2_DIR" checkout --quiet "$TAU2_COMMIT"
if [ "$(git -C "$TAU2_DIR" rev-parse HEAD)" != "$TAU2_COMMIT" ]; then
  echo "❌ tau2 的 commit 对不上"
  exit 1
fi
echo "tau2 commit = $(git -C "$TAU2_DIR" rev-parse HEAD)"
$PIP_INSTALL -e "$TAU2_DIR"
check_torch

step "7. 辅助包：wandb 记训练曲线，pytest 跑单测"
# 11-10 补的一步：11-09 只装了核心包，这两样漏了。
# 预演过：只新增 7 个包，已有的一个都不动。
# wandb 0.31.0 钉死依赖 cwevals 0.0.1b1，是 CoreWeave 的评测客户端，wandb 的母公司出的。
$PIP_INSTALL "wandb==$WANDB_VERSION" "pytest==$PYTEST_VERSION"
check_torch

step "8. 查依赖冲突，记下装出来的全部版本"
if python -m pip check; then
  PIP_CHECK=ok
else
  PIP_CHECK=conflict
  echo "⚠️ pip check 报了冲突，原样留在上面，先别自己降版本"
fi
mkdir -p "$FREEZE_DIR"
FREEZE="$FREEZE_DIR/pip-freeze-$(date +%Y%m%d).txt"
python -m pip freeze > "$FREEZE"
echo "版本清单：$FREEZE"
python -c '
import importlib.metadata as m
for name in ["torch", "vllm", "trl", "transformers", "flash-linear-attention", "tau2", "openai", "wandb", "pytest"]:
    try:
        print(f"{name:24s}{m.version(name)}")
    except m.PackageNotFoundError:
        print(f"{name:24s}未安装")
'

echo
if [ "$PIP_CHECK" = ok ]; then
  echo "✅ 装完，pip check 无冲突"
else
  echo "⚠️ 装完，但 pip check 有冲突"
fi
