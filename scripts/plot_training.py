#!/usr/bin/env python3
"""画一次训练的曲线：六个小图，浅色、深色各一张 SVG，另出一份同样数的 TSV。

只用标准库，不用装画图的包。读的是 train_grpo.py 每一步写进输出目录的 steps.jsonl，
results/training/ 里是 T02 那一份的原样拷贝。文件最后一行是训练结束时的汇总，没有奖励，跳过。

用法：在仓库根目录跑
  python scripts/plot_training.py [--steps 文件] [--config 文件] [--lang zh|en] [--out 目录] [--run 名字] [--model 名字]
T03 的训练记录在 results/t03/training/，配置文件的结构不同（见 load），例如：
  python scripts/plot_training.py --steps results/t03/training/t03-strict-steps.jsonl \
    --config results/t03/training/t03-strict-run-config.json --run T03-Strict --model Qwen3.5-2B --out 输出目录
不给参数时读 results/training/ 下的 steps.jsonl 和 run_config.json，写回同一个目录：
  curves-light.svg、curves-dark.svg：README 里用 <picture> 按浅色、深色主题挑一张；
  curves.tsv：图上每个点的数，要引数或分不清颜色时看它。

六个小图（括号里是 steps.jsonl 的键）：
  训练批平均奖励（reward）：每步全部局的平均，每局判分 0 或 1。
  零方差的组（frac_reward_zero_std × 每步题数）：一道题的几局同分，优势全是 0。
  收尾方式（ending/*）：调 done、只写文字、其他三类各占这一步全部局的比例。
  KL（kl）、熵（entropy）：TRL 记的数。TRL 1.17.1 求平均时乘了环境遮罩，只算模型写的 token
    （grpo_trainer.py 的 _compute_loss 里 mask = completion_mask * tool_mask）。
  每局轮数（episode/num_turns）：每步全部局的平均。
"""

import argparse
import json
import math
import sys
from pathlib import Path

FONT = ('system-ui, -apple-system, "Segoe UI", "PingFang SC", "Hiragino Sans GB", '
        '"Microsoft YaHei", "Noto Sans CJK SC", sans-serif')

# 颜色：分类色按固定顺序取前三个；浅色、深色各一套，深色不是浅色反过来，是同一色系另取的一级。
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7",
                  axis="#c2c2c2", series=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030",
                 axis="#474747", series=["#338ced", "#e76624", "#00a888"]),
}

# 评测协议的 8 种收尾方式，加训练才有的超出整局预算。
ENDING_NAMES = {
    "zh": {"done": "调 done", "text": "只写文字", "empty": "空回复", "malformed": "调用写坏",
           "length": "写满长度", "max_steps": "步数用完", "too_many_errors": "报错到上限",
           "infrastructure_error": "基础设施故障", "budget": "超出整局预算"},
    "en": {"done": "called done", "text": "text only", "empty": "empty reply",
           "malformed": "malformed call", "length": "hit max tokens", "max_steps": "max steps",
           "too_many_errors": "too many errors", "infrastructure_error": "infrastructure error",
           "budget": "over token budget"},
}

TEXT = {
    "zh": dict(
        title="{run}训练曲线（{model}，GRPO，{steps} 步）",
        sub="横轴都是训练步 1～{steps}；每步 {tasks} 道题、每题 {gens} 局，共 {eps} 局",
        reward=("训练批平均奖励", "每步 {eps} 局的平均，每局判分 0 或 1"),
        zero=("零方差的组", "每步 {tasks} 组里，{gens} 局同分、优势全是 0 的组数"),
        ending=("收尾方式：占每步 {eps} 局的比例", ""),
        other="其他", other_is="其他＝{names}",
        kl=("KL（对训练前的模型）", "k3 估计，模型写的每个 token 的平均"),
        entropy=("熵", "模型写的每个 token 的平均，单位 nat"),
        turns=("每局轮数", "每步 {eps} 局的平均"),
        foot="数据：{steps_file}，图上每个点的数在 curves.tsv。每步的题不一样，排题见 schedule.json。",
        sep="、",
    ),
    "en": dict(
        title="{run}training curves ({model}, GRPO, {steps} steps)",
        sub="x-axis: training step 1–{steps}; {tasks} tasks × {gens} episodes = {eps} episodes per step",
        reward=("Mean reward of the batch", "mean of {eps} episodes, each scored 0 or 1"),
        zero=("Zero-variance groups", "of {tasks} groups: all {gens} episodes scored the same"),
        ending=("How episodes ended (share of {eps})", ""),
        other="other", other_is="other = {names}",
        kl=("KL to the initial model", "k3 estimate, mean over model-written tokens"),
        entropy=("Entropy", "mean over model-written tokens, nats"),
        turns=("Turns per episode", "mean of {eps} episodes"),
        foot="Data: {steps_file}; every plotted value is in curves.tsv. "
             "Tasks differ from step to step; see schedule.json.",
        sep=", ",
    ),
}

W = 960            # 整张图宽
PAD = 20           # 四边留白
HEAD = 58          # 标题区高
COL_GAP, ROW_GAP = 32, 28
PANEL_HEAD = 46    # 小图标题 + 说明
PLOT_H = 120       # 画数据的区域高
X_BAND = 22        # 横轴刻度那一条
Y_LABEL_W = 38     # 纵轴刻度留的宽
END_LABEL_W = 42   # 线末端写数留的宽
FOOT = 30


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def fmt_tick(v):
    s = f"{v:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def nice_ticks(vmax, max_ticks=5):
    """0 起、步长取 1、2、2.5、5 乘 10 的幂，刻度不超过 max_ticks 个，最后一个不小于 vmax。"""
    if vmax <= 0:
        return [0, 1]
    for k in range(-6, 7):
        for m in (1, 2, 2.5, 5):
            step = m * 10 ** k
            n = math.ceil(vmax / step - 1e-9)
            if n + 1 <= max_ticks:
                return [round(i * step, 10) for i in range(n + 1)]
    raise ValueError(vmax)


def load(steps_file, config_file):
    rows = []
    for line in Path(steps_file).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "reward" in r:          # 最后一行是训练结束时的汇总，没有 reward
            rows.append(r)
    if not rows:
        sys.exit(f"{steps_file} 里没有带 reward 的行")
    steps = [r["step"] for r in rows]
    if steps != list(range(1, len(rows) + 1)):
        sys.exit(f"步号不是从 1 连着往上数：{steps}")
    cfg = json.loads(Path(config_file).read_text(encoding="utf-8"))
    if "args" in cfg:          # train_grpo.py（T02）写的 run_config.json
        args = cfg["args"]
        tasks, gens = args["num_tasks"], args["num_generations"]
    else:                      # train_grpo_v2.py（T03）写的配置只存 TRL 的 GRPOConfig，每步生成的局数除以每题局数是题数
        gens = cfg["config"]["num_generations"]
        tasks = cfg["config"]["generation_batch_size"] // gens
    meta = dict(tasks=tasks, gens=gens, model=model_name(cfg.get("model")))
    meta["eps"] = meta["tasks"] * meta["gens"]
    return rows, meta


def model_name(path):
    """run_config.json 的 model 是本地快照路径；从 hub 缓存的目录名 models--组织--模型 取出模型名。"""
    if not isinstance(path, str) or not path:
        return ""
    for part in Path(path).parts:
        if part.startswith("models--"):
            return part.split("--")[-1]
    return Path(path).name


def series(rows, tasks):
    keys = sorted({k.split("/", 1)[1] for r in rows for k in r if k.startswith("ending/")})
    data = dict(step=[], reward=[], zero=[], done=[], text=[], other=[], kl=[], entropy=[], turns=[])
    other_keys = set()
    for r in rows:
        ends = {k: r[f"ending/{k}"] for k in keys}
        total = sum(ends.values())
        if abs(total - 1) > 1e-6:
            sys.exit(f"第 {r['step']} 步收尾方式的比例加起来是 {total}，不是 1")
        rest = {k: v for k, v in ends.items() if k not in ("done", "text")}
        other_keys |= {k for k, v in rest.items() if v > 0}
        zero = r["frac_reward_zero_std"] * tasks
        if abs(zero - round(zero)) > 1e-6:
            sys.exit(f"第 {r['step']} 步零方差组的比例 × 题数不是整数：{zero}")
        data["step"].append(r["step"])
        data["reward"].append(r["reward"])
        data["zero"].append(round(zero))
        data["done"].append(ends.get("done", 0.0))
        data["text"].append(ends.get("text", 0.0))
        data["other"].append(sum(rest.values()))
        data["kl"].append(r.get("kl", 0.0))
        data["entropy"].append(r["entropy"])
        data["turns"].append(r["episode/num_turns"])
    order = list(ENDING_NAMES["zh"])   # 按评测协议列 8 种收尾的次序排，协议外的排最后
    return data, sorted(other_keys, key=lambda k: (order.index(k) if k in order else len(order), k))


class Panel:
    """一个小图：标题、说明、纵轴刻度和网格线、横轴刻度。数据由调用的人往 self.out 里加。"""

    def __init__(self, out, th, x, y, w, n, title, sub, yticks, ylabels):
        self.out, self.th, self.n = out, th, n
        self.left = x + Y_LABEL_W
        self.right = x + w - END_LABEL_W
        self.top = y + PANEL_HEAD
        self.bottom = self.top + PLOT_H
        self.band = (self.right - self.left) / n
        self.ymax = yticks[-1]
        out.append(f'<text x="{x:.1f}" y="{y + 14:.1f}" class="pt">{esc(title)}</text>')
        if sub:
            out.append(f'<text x="{x:.1f}" y="{y + 32:.1f}" class="ps">{esc(sub)}</text>')
        for v, lab in zip(yticks, ylabels):
            yy = round(self.ypos(v)) + 0.5
            color = th["axis"] if v == 0 else th["grid"]
            out.append(f'<line x1="{self.left:.1f}" x2="{self.right:.1f}" y1="{yy}" y2="{yy}" '
                       f'stroke="{color}" stroke-width="1"/>')
            out.append(f'<text x="{self.left - 7:.1f}" y="{yy + 3.8:.1f}" class="tk" '
                       f'text-anchor="end">{esc(lab)}</text>')
        for s in sorted({1, *range(5, n + 1, 5), n}):
            out.append(f'<text x="{self.xpos(s - 1):.1f}" y="{self.bottom + 15:.1f}" class="tk" '
                       f'text-anchor="middle">{s}</text>')

    def xpos(self, i):
        return self.left + self.band * (i + 0.5)

    def ypos(self, v):
        return self.bottom - (v / self.ymax) * PLOT_H

    def line(self, values, color, end_fmt):
        pts = " ".join(f"{self.xpos(i):.2f},{self.ypos(v):.2f}" for i, v in enumerate(values))
        self.out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" '
                        f'stroke-linejoin="round" stroke-linecap="round"/>')
        ex, ey = self.xpos(len(values) - 1), self.ypos(values[-1])
        self.out.append(f'<circle cx="{ex:.2f}" cy="{ey:.2f}" r="4" fill="{color}" '
                        f'stroke="{self.th["surface"]}" stroke-width="2"/>')
        self.out.append(f'<text x="{ex + 9:.1f}" y="{ey + 4:.1f}" class="ev">{end_fmt(values[-1])}</text>')

    def stack(self, layers, colors, width=7.0, gap=2.0):
        """layers 是从底往上的几层，每层一串数；层与层之间留 gap 像素的底色缝，最上面那层顶端圆角。"""
        r = min(4.0, width / 2)
        for i in range(self.n):
            vals = [layer[i] for layer in layers]
            top_idx = max((k for k, v in enumerate(vals) if v > 0), default=None)
            if top_idx is None:
                continue
            x0 = self.xpos(i) - width / 2
            base = 0.0
            for k, v in enumerate(vals):
                if v <= 0:
                    continue
                y_lo, y_hi = self.ypos(base), self.ypos(base + v)
                base += v
                if k != top_idx:
                    y_hi += gap
                if y_lo - y_hi <= 0.5:
                    continue
                if k == top_idx:
                    rr = min(r, (y_lo - y_hi) / 2)
                    d = (f"M{x0:.2f},{y_lo:.2f}V{y_hi + rr:.2f}Q{x0:.2f},{y_hi:.2f} {x0 + rr:.2f},{y_hi:.2f}"
                         f"H{x0 + width - rr:.2f}Q{x0 + width:.2f},{y_hi:.2f} {x0 + width:.2f},{y_hi + rr:.2f}"
                         f"V{y_lo:.2f}Z")
                    self.out.append(f'<path d="{d}" fill="{colors[k]}"/>')
                else:
                    self.out.append(f'<rect x="{x0:.2f}" y="{y_hi:.2f}" width="{width:.2f}" '
                                    f'height="{y_lo - y_hi:.2f}" fill="{colors[k]}"/>')


def legend(out, th, x, y, items):
    """items：(颜色, 名字)。色块在名字旁边，名字用文字色，不用系列色。"""
    for color, name in items:
        out.append(f'<rect x="{x:.1f}" y="{y - 8:.1f}" width="10" height="10" rx="2" fill="{color}"/>')
        out.append(f'<text x="{x + 14:.1f}" y="{y + 1:.1f}" class="ps">{esc(name)}</text>')
        x += 14 + text_width(name, 11.5) + 14


def text_width(s, size):
    """没有字体度量，按汉字 1 个字号、其余约 0.56 个字号估宽，只用来排图例。"""
    return sum(size if ord(c) > 0x2E80 else size * 0.56 for c in s)


def render(data, other_keys, meta, lang, theme, steps_file, run):
    th, t = THEMES[theme], TEXT[lang]
    n = len(data["step"])
    fill = dict(steps=n, tasks=meta["tasks"], gens=meta["gens"], eps=meta["eps"])
    panel_w = (W - 2 * PAD - 2 * COL_GAP) / 3
    panel_h = PANEL_HEAD + PLOT_H + X_BAND
    H = PAD + HEAD + 2 * panel_h + ROW_GAP + FOOT + PAD
    s1, s2, s3 = th["series"]
    out = []

    def pos(col, row):
        return PAD + col * (panel_w + COL_GAP), PAD + HEAD + row * (panel_h + ROW_GAP)

    def ticks(vals, fixed=None):
        tk = fixed or nice_ticks(max(vals))
        return tk, [fmt_tick(v) for v in tk]

    x, y = pos(0, 0)
    tk, lab = ticks(None, [0, 0.25, 0.5, 0.75, 1])
    p = Panel(out, th, x, y, panel_w, n, t["reward"][0], t["reward"][1].format(**fill), tk, lab)
    p.line(data["reward"], s1, lambda v: f"{v:.2f}")

    x, y = pos(1, 0)
    tk = list(range(meta["tasks"] + 1))
    p = Panel(out, th, x, y, panel_w, n, t["zero"][0], t["zero"][1].format(**fill), tk, [str(v) for v in tk])
    p.stack([data["zero"]], [s1])

    x, y = pos(2, 0)
    names = ENDING_NAMES[lang]
    p = Panel(out, th, x, y, panel_w, n, t["ending"][0].format(**fill), "", [0, 0.5, 1], ["0%", "50%", "100%"])
    p.stack([data["done"], data["text"], data["other"]], [s1, s2, s3])
    legend(out, th, x, y + 32, [(s1, names["done"]), (s2, names["text"]), (s3, t["other"])])
    if other_keys:
        note = t["other_is"].format(names=t["sep"].join(names.get(k, k) for k in other_keys))
        out.append(f'<text x="{x:.1f}" y="{y + PANEL_HEAD + PLOT_H + X_BAND + 9:.1f}" class="ps">'
                   f'{esc(note)}</text>')

    x, y = pos(0, 1)
    tk, lab = ticks(data["kl"])
    p = Panel(out, th, x, y, panel_w, n, t["kl"][0], t["kl"][1], tk, lab)
    p.line(data["kl"], s1, lambda v: f"{v:.3f}")

    x, y = pos(1, 1)
    tk, lab = ticks(data["entropy"])
    p = Panel(out, th, x, y, panel_w, n, t["entropy"][0], t["entropy"][1], tk, lab)
    p.line(data["entropy"], s1, lambda v: f"{v:.3f}")

    x, y = pos(2, 1)
    tk, lab = ticks(data["turns"])
    p = Panel(out, th, x, y, panel_w, n, t["turns"][0], t["turns"][1].format(**fill), tk, lab)
    p.line(data["turns"], s1, lambda v: f"{v:.1f}")

    title = t["title"].format(run=run, model=meta["model"] or "", **fill)
    sub = t["sub"].format(**fill)
    foot = t["foot"].format(steps_file=steps_file)
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H:.0f}" viewBox="0 0 {W} {H:.0f}" '
        f'role="img" aria-labelledby="t d">',
        f'<title id="t">{esc(title)}</title>',
        f'<desc id="d">{esc(sub)}。{esc(foot)}</desc>' if lang == "zh" else
        f'<desc id="d">{esc(sub)}. {esc(foot)}</desc>',
        "<style>",
        f"text{{font-family:{FONT};fill:{th['ink2']}}}",
        f".h1{{font-size:15px;font-weight:600;fill:{th['ink']}}}",
        ".h2{font-size:12px}",
        f".pt{{font-size:13px;font-weight:600;fill:{th['ink']}}}",
        ".ps{font-size:11.5px}",
        ".tk{font-size:11px;font-variant-numeric:tabular-nums}",
        f".ev{{font-size:11px;font-variant-numeric:tabular-nums;fill:{th['ink']}}}",
        "</style>",
        f'<rect width="{W}" height="{H:.0f}" fill="{th["surface"]}"/>',
        f'<text x="{PAD}" y="{PAD + 15}" class="h1">{esc(title)}</text>',
        f'<text x="{PAD}" y="{PAD + 35}" class="h2">{esc(sub)}</text>',
    ]
    tail = [f'<text x="{PAD}" y="{H - PAD - 6:.0f}" class="h2">{esc(foot)}</text>', "</svg>"]
    return "\n".join(head + out + tail) + "\n"


def write_tsv(path, data):
    cols = ["step", "reward", "zero", "done", "text", "other", "kl", "entropy", "turns"]
    names = ["step", "reward", "zero_variance_groups", "ending_done", "ending_text", "ending_other",
             "kl", "entropy", "num_turns"]
    lines = ["\t".join(names)]
    for i in range(len(data["step"])):
        lines.append("\t".join(str(data[c][i]) for c in cols))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="画一次训练的曲线：浅色、深色两张 SVG 和一份 TSV")
    ap.add_argument("--steps", default="results/training/steps.jsonl", help="train_grpo.py 写的 steps.jsonl")
    ap.add_argument("--config", help="同一次训练的 run_config.json，默认和 --steps 在同一个目录")
    ap.add_argument("--lang", choices=["zh", "en"], default="zh", help="图上文字的语言")
    ap.add_argument("--out", help="输出目录，默认和 --steps 在同一个目录")
    ap.add_argument("--run", default="T02", help="写在标题开头的训练名，给空串就不写")
    ap.add_argument("--model", help="写在标题里的模型名；不给就从 run_config.json 的 model 取，T03 的配置里没有这一项")
    args = ap.parse_args()
    steps = Path(args.steps)
    config = Path(args.config) if args.config else steps.with_name("run_config.json")
    out = Path(args.out) if args.out else steps.parent
    rows, meta = load(steps, config)
    if args.model:
        meta["model"] = args.model
    if not meta["model"]:
        sys.exit(f"{config} 里没有模型名，用 --model 给出，比如 --model Qwen3.5-2B")
    data, other_keys = series(rows, meta["tasks"])
    run = args.run + " " if args.run else ""
    out.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        svg = render(data, other_keys, meta, args.lang, theme, args.steps, run)
        (out / f"curves-{theme}.svg").write_text(svg, encoding="utf-8")
    write_tsv(out / "curves.tsv", data)
    print(f"写好：{out / 'curves-light.svg'}、{out / 'curves-dark.svg'}、{out / 'curves.tsv'}（{len(rows)} 步）")


if __name__ == "__main__":
    main()
