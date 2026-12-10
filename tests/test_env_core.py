"""scripts/env_core.py 的单测。

在仓库根目录跑，要用装了 tau2 的环境（先 source ~/ai/setup/activate.sh tau2），只用 CPU：
    python -m pytest tests/test_env_core.py -q
    python tests/test_env_core.py                    # 不用 pytest 也能跑，逐条打印
    ENV_CORE_QUICK=1 python tests/test_env_core.py   # 只跑快的：名字以 test_slow_ 开头的记「跳过」；用 pytest 跑也一样记跳过

快的那些只用一道题，写代码时反复跑它们。慢的有两组，提交前跑一遍全的：
    test_slow_replay_*  把基线评测录下的 190 局重放一遍，涉及 36 道题，每道题 tau2 要备一次环境，约 2 秒一道；
    test_slow_rules_*   让 tau2 真的编排器把每份剧本走一遍，和 env_core 比。

期望值从哪来，分三种，都不出自 env_core 本身：
  1. 录下的局：tests/fixtures/replay_episodes.json.gz，由 scripts/make_replay_fixture.py 从 E02、E04 的
     results.json 抽出来。工具返回、结束原因、奖励都是 tau2 评测时自己记的。只含训练池的题。
  2. 剧本：人工构造的几轮调用。结束原因、用了几轮、执行了几个调用，照 tau2 源码的规则手推，写成字面的数：
       一轮里有 done，或一个调用都没有，这一局结束（run_tau2.py 的 auto 协议，评测协议）；
       和 done 同一轮的其他调用不执行（tau2 agent/llm_agent.py 的 _check_if_stop_toolcall）；
       步数与报错的上限（tau2 orchestrator/orchestrator.py 的 step、_check_termination）。
     test_slow_rules_* 再让真的编排器走同一份剧本，核对这些字面的数，也核对奖励和每一条工具返回。
     其中 8 份把题包里的两个上限换成小的数（步数 7、8，报错 3）。规则不变，查的是上限取自题包、照步数去数；
     这 8 份里有 2 份一轮写好几个调用，查的是一轮不管写几个调用，执行都只算 1 步。
     会报错的调用有三种来源：工具名不存在、参数不合法、业务规则拒绝。三种 tau2 都算进报错次数，
     数报错的剧本三种轮流用，只认其中一种的写法过不了。
  3. 「修好了的一局」的奖励 1.0：取自录下的那一局。

env_core.py 提供的接口：
    core = env_core.EpisodeCore(kit)     kit 是 tau2_bridge.task_kit(task) 给的
    core.reset()                         新建环境、摆到开局、清空这一局的记录
    core.step(calls) -> list             calls 是这一轮模型写的调用，[{"id", "name", "arguments"}]，可以是空的；
                                         返回这一轮执行出来的工具返回（tau2 的 ToolMessage），没执行就是 []
    core.done                            这一局结束了没有
    core.termination_reason              tau2 的 TerminationReason；没结束时是 None
    core.reward() -> float               结束以后才能调
    没 reset 就 step、结束以后再 step、没结束就 reward，都抛 RuntimeError。
"""

import dataclasses
import gzip
import json
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
# 让 litellm 用自带的价格表、不联网去取。run_tau2.py 也设了它；这里要赶在 env_core 第一次 import tau2 之前设。
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from loguru import logger  # noqa: E402

logger.remove()  # tau2 用 loguru 打日志，每建一次编排器打一行，测试里不看
logging.disable(logging.WARNING)

import env_core as ec  # noqa: E402
import run_tau2  # noqa: E402
import tau2_bridge as tb  # noqa: E402
from tau2.data_model.message import AssistantMessage, ToolCall  # noqa: E402
from tau2.runner.build import _build_env_kwargs, build_text_orchestrator  # noqa: E402
from tau2.runner.simulation import run_simulation  # noqa: E402

FIXTURE = os.path.join(HERE, "fixtures", "replay_episodes.json.gz")
QUICK = os.environ.get("ENV_CORE_QUICK") == "1"


try:  # 用 pytest 跑时，慢的那几条要记「跳过」，不能记「失败」：让 Skip 就是 pytest 认的那种跳过
    import pytest

    _SKIP_BASE = pytest.skip.Exception
except ImportError:  # 没装 pytest，照样能用文件末尾自带的运行器跑
    _SKIP_BASE = Exception


class Skip(_SKIP_BASE):
    """ENV_CORE_QUICK=1 时慢的测试抛它。文件末尾自带的运行器记「跳过」；pytest 把它当成自己的跳过，也记「跳过」。"""


def slow():
    if QUICK:
        raise Skip("ENV_CORE_QUICK=1，慢的不跑")


def raises(exc, fn, *args, **kwargs):
    """fn 抛出 exc 就返回 True。"""
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


# ---------- 数据 ----------

_CACHE = {}


def episodes():
    if "episodes" not in _CACHE:
        with gzip.open(FIXTURE) as f:
            _CACHE["episodes"] = json.loads(f.read())["episodes"]
    return _CACHE["episodes"]


def tasks_by_id(task_ids):
    """按题号取 tau2 的题。取过的记着，不重复取。"""
    known = _CACHE.setdefault("tasks", {})
    missing = sorted(set(task_ids) - set(known))
    if missing:
        known.update(tb.load_tasks(missing))
    return known


def kit_of(task_id):
    return tb.task_kit(tasks_by_id([task_id])[task_id])


def solved_episode():
    """规则测试用的「修好了的一局」。

    挑法是固定的：录下的局里，调 done 收尾、奖励 1.0、判分只看环境断言、没有一轮写多个调用、没有工具报错的，
    取轮数最少的那一局；轮数一样取排在前面的。它是 E04 里一道 mobile_data_issue 的题，共 12 轮。
    """
    good = [
        e
        for e in episodes()
        if e["ending"] == "done"
        and e["reward"] == 1.0
        and e["reward_basis"] == ["ENV_ASSERTION"]
        and not e["has_multi_call_turn"]
        and not any(r["error"] for t in e["turns"] for r in t["results"])
    ]
    return min(good, key=lambda e: len(e["turns"]))


def fix_turns():
    """修好了的一局去掉最后调 done 的那一轮：走完这 11 轮，故障已经修好，但这一局还没结束。"""
    return [turn["calls"] for turn in solved_episode()["turns"][:-1]]


def kit():
    return kit_of(solved_episode()["task_id"])


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


READ = call("check_status_bar")  # 只读，不改状态
DONE = call("done")
BREAK = call("toggle_airplane_mode")  # 在修好的状态上执行它，飞行模式被打开，这道题就不算修好了
DIRTY = call("toggle_data")  # 改一个开局动作不管的开关：这道题的开局动作里没有它

# 会报错、又不改状态的调用，三种来源。tau2 的环境都返回一条 error 为真的工具返回，编排器都算进报错次数。
# 三种在基线录下的局里都出现过。
BAD_NAME = call("no_such_tool")  # 工具名不存在
BAD_ARGS = call("check_status_bar", verbose=True)  # 参数不合法：工具在，多传了一个它没有的参数
# 业务规则拒绝：线路没停机，不能复机。C1001、L1002 是这道题的客户和出问题的那条线路，开局和修好以后都是 Active。
# resume_line 是改状态的工具，被拒时什么都没改；判分重放时 tau2 会把它再执行一遍，得到同一句报错。
BAD_RULE = call("resume_line", customer_id="C1001", line_id="L1002")
BADS = (BAD_NAME, BAD_ARGS, BAD_RULE)


def bad_calls(n):
    """n 个会报错的调用，三种来源轮流来。"""
    return [BADS[k % len(BADS)] for k in range(n)]


def bad_turns(n):
    """n 轮，每轮 1 个会报错的调用，三种来源轮流来。"""
    return [[c] for c in bad_calls(n)]


def with_ids(script):
    """给剧本里每个调用配一个不重复的 id。"""
    return [[dict(c, id=f"t{i}c{j}") for j, c in enumerate(turn)] for i, turn in enumerate(script)]


def term(core):
    """结束原因写成字符串，方便比：'agent_stop'、'max_steps'、'too_many_errors'；没结束是 None。"""
    reason = core.termination_reason
    return getattr(reason, "value", reason)


def play(script, core=None, the_kit=None):
    """照剧本走，这一局一结束就停。返回 (core, 每一轮的工具返回)。the_kit 不给就用 kit()。"""
    if core is None:
        core = ec.EpisodeCore(the_kit or kit())
        core.reset()
    per_turn = []
    for calls in with_ids(script):
        if core.done:
            break
        per_turn.append([(m.id, m.content, bool(m.error)) for m in core.step(calls)])
    return core, per_turn


def check(script, want_term, want_turns, want_executed, want_reward=None, the_kit=None):
    core, per_turn = play(script, the_kit=the_kit)
    assert core.done, "这份剧本走完，这一局应该已经结束"
    assert term(core) == want_term, f"结束原因应该是 {want_term}，得到 {term(core)}"
    assert len(per_turn) == want_turns, f"应该在第 {want_turns} 轮结束，实际走了 {len(per_turn)} 轮"
    executed = sum(len(r) for r in per_turn)
    assert executed == want_executed, f"应该一共执行 {want_executed} 个调用，实际 {executed} 个"
    if want_reward is not None:
        reward = core.reward()
        assert reward == want_reward, f"奖励应该是 {want_reward}，得到 {reward}"
    return core, per_turn


# ---------- 剧本：结束原因、用了几轮、执行了几个调用、奖励（None 表示这条不查奖励） ----------
# 轮数从 1 数起。fix_turns() 是 11 轮，每轮 1 个调用。

def scripts():
    fix = fix_turns()
    return {
        "修好以后调 done": (fix + [[DONE]], "agent_stop", 12, 11, 1.0),
        "修好以后只写文字": (fix + [[]], "agent_stop", 12, 11, 1.0),
        "修好以后 done 和别的调用同一轮，done 在后": (fix + [[BREAK, DONE]], "agent_stop", 12, 11, 1.0),
        "修好以后 done 和别的调用同一轮，done 在前": (fix + [[DONE, BREAK]], "agent_stop", 12, 11, 1.0),
        "修好以后又弄坏再调 done": (fix + [[BREAK], [DONE]], "agent_stop", 13, 12, 0.0),
        "第一轮就调 done": ([[DONE]], "agent_stop", 1, 0, 0.0),
        "第一轮就只写文字": ([[]], "agent_stop", 1, 0, 0.0),
        "修好以后拖到第 100 轮调 done": (fix + [[READ]] * 88 + [[DONE]], "agent_stop", 100, 99, 1.0),
        "修好以后拖到第 101 轮调 done": (fix + [[READ]] * 89 + [[DONE]], "max_steps", 101, 100, 0.0),
        "修好以后拖到第 101 轮只写文字": (fix + [[READ]] * 89 + [[]], "max_steps", 101, 100, 0.0),
        "第 101 轮还在调工具": (fix + [[READ]] * 90 + [[DONE]], "max_steps", 101, 101, 0.0),
        "修好以后报错 9 次再调 done": (fix + bad_turns(9) + [[DONE]], "agent_stop", 21, 20, 1.0),
        "修好以后报错 10 次": (fix + bad_turns(10) + [[DONE]], "too_many_errors", 21, 21, 0.0),
        "一轮里 12 个报错的调用": ([bad_calls(12), [DONE]], "too_many_errors", 1, 12, 0.0),
        "一轮里 9 个报错加 1 个正常的，再调 done": ([bad_calls(9) + [READ], [DONE]], "agent_stop", 2, 10, 0.0),
        "第 101 轮报第 10 个错": ([[READ]] * 91 + bad_turns(10) + [[DONE]], "too_many_errors", 101, 101, 0.0),
    }


def check_named(name):
    script, want_term, want_turns, want_executed, want_reward = scripts()[name]
    return check(script, want_term, want_turns, want_executed, want_reward)


# ---------- 剧本：把两个上限换成小的数 ----------
# 题包里的上限现在是 200 步、10 次报错。下面换成别的数，规则不变，期望值照同一段 tau2 源码手推。
# 每份是 (步数上限, 报错上限, 剧本, 结束原因, 用了几轮, 执行了几个调用, 奖励)。这几份都没把题修好，奖励是 0.0。
# 「每轮 3 个」「第 1 轮 5 个」那两份：一轮写几个调用，编排器都一次执行完、只算 1 步（orchestrator.py 的 step 末尾
# step_count += 1）。按调用个数数步数，前一份第 2 轮就停、后一份第 3 轮就停。期望值照源码手推，和真编排器走出来的一致，
# 慢的那组每次都再核一遍。

def small_kit(max_steps, max_errors):
    """和 kit() 同一道题，只把两个上限换掉。"""
    return dataclasses.replace(kit(), max_steps=max_steps, max_errors=max_errors)


def small_limit_scripts():
    return {
        "步数上限 7：第 4 轮调 done": (7, 10, [[READ]] * 3 + [[DONE]], "agent_stop", 4, 3, 0.0),
        "步数上限 7：第 4 轮还在调工具": (7, 10, [[READ]] * 4 + [[DONE]], "max_steps", 4, 4, 0.0),
        "步数上限 8：第 4 轮调 done": (8, 10, [[READ]] * 3 + [[DONE]], "agent_stop", 4, 3, 0.0),
        "步数上限 8：第 4 轮调工具，第 5 轮调 done": (8, 10, [[READ]] * 4 + [[DONE]], "max_steps", 5, 4, 0.0),
        "步数上限 7：每轮 3 个只读调用，第 5 轮调 done": (7, 10, [[READ] * 3] * 4 + [[DONE]], "max_steps", 4, 12, 0.0),
        "步数上限 8：第 1 轮 5 个只读调用，之后每轮 1 个，第 5 轮调 done": (8, 10, [[READ] * 5] + [[READ]] * 3 + [[DONE]], "max_steps", 5, 8, 0.0),
        "报错上限 3：报错 2 次再调 done": (200, 3, bad_turns(2) + [[DONE]], "agent_stop", 3, 2, 0.0),
        "报错上限 3：第 3 次报错": (200, 3, bad_turns(3) + [[DONE]], "too_many_errors", 3, 3, 0.0),
    }


# ---------- 用法不对要报错 ----------

def test_step_before_reset_raises():
    core = ec.EpisodeCore(kit())
    assert raises(RuntimeError, core.step, with_ids([[READ]])[0]), "没 reset 就 step，应该抛 RuntimeError"


def test_step_after_end_raises():
    core, _ = play([[DONE]])
    assert raises(RuntimeError, core.step, with_ids([[READ]])[0]), "这一局结束以后再 step，应该抛 RuntimeError"


def test_reward_before_end_raises():
    core, _ = play([[READ]])
    assert not core.done, "只走了一轮只读调用，这一局不该结束"
    assert term(core) is None, "没结束时 termination_reason 应该是 None"
    assert raises(RuntimeError, core.reward), "这一局没结束就取奖励，应该抛 RuntimeError"


# ---------- 怎么算结束 ----------

def test_done_ends_the_episode():
    check_named("修好以后调 done")
    check_named("第一轮就调 done")


def test_turn_without_calls_ends_the_episode_and_is_scored_as_usual():
    check_named("修好以后只写文字")
    check_named("第一轮就只写文字")


def test_calls_in_the_same_turn_as_done_are_not_executed():
    for name in ("修好以后 done 和别的调用同一轮，done 在后", "修好以后 done 和别的调用同一轮，done 在前"):
        _, per_turn = check_named(name)
        assert per_turn[-1] == [], f"{name}：这一轮不该有任何工具返回"


def test_a_call_that_breaks_the_fix_before_done_costs_the_reward():
    # 和上一条成对：同样两个调用，分两轮写就都执行。
    check_named("修好以后又弄坏再调 done")


def test_a_normal_turn_runs_every_call_in_order():
    core = ec.EpisodeCore(kit())
    core.reset()
    calls = with_ids([[READ, BAD_NAME, READ, BAD_ARGS, BAD_RULE]])[0]
    results = core.step(calls)
    assert [m.id for m in results] == [c["id"] for c in calls], "工具返回要和调用一一对应、顺序相同、id 相同"
    assert [bool(m.error) for m in results] == [False, True, False, True, True], \
        "第 2、4、5 个调用会报错（工具名不存在、参数不合法、业务规则拒绝），只有它们该报错"
    assert not core.done, "3 次报错不该让这一局结束"


# ---------- 步数上限 ----------

def test_done_at_turn_100_still_counts():
    check_named("修好以后拖到第 100 轮调 done")


def test_turn_101_is_cut_off_whatever_it_says():
    check_named("修好以后拖到第 101 轮调 done")
    check_named("修好以后拖到第 101 轮只写文字")


def test_calls_of_turn_101_still_run_before_the_cut():
    check_named("第 101 轮还在调工具")


# ---------- 报错上限 ----------

def test_nine_errors_do_not_end_the_episode():
    check_named("修好以后报错 9 次再调 done")
    check_named("一轮里 9 个报错加 1 个正常的，再调 done")


def test_tenth_error_ends_the_episode_with_zero_reward():
    check_named("修好以后报错 10 次")


def test_every_call_of_a_turn_runs_even_past_the_tenth_error():
    check_named("一轮里 12 个报错的调用")


def test_too_many_errors_wins_when_both_limits_hit_in_the_same_turn():
    check_named("第 101 轮报第 10 个错")


# ---------- 上限取自题包，照步数、报错数去数 ----------

def test_limits_come_from_the_kit_and_are_counted_the_same_way():
    for name, (max_steps, max_errors, script, *want) in small_limit_scripts().items():
        try:
            check(script, *want, the_kit=small_kit(max_steps, max_errors))
        except AssertionError as e:
            raise AssertionError(f"{name}：{e}") from None


# ---------- 两局之间不串 ----------

def test_reset_starts_from_the_opening_state_again():
    # 同一个对象先后走两局。上一局改过一个开关、调 done 收尾、取过奖励；reset 以后的这一局要从开局重来，奖励重新判。
    ep = solved_episode()
    core = ec.EpisodeCore(kit())
    core.reset()
    core.step(with_ids([[DIRTY]])[0])  # 上一局改过一个开关
    core.step(with_ids([[DONE]])[0])  # 接着调 done 收尾，故障没修，这一局 0 分
    assert core.reward() == 0.0, "上一局没修好就调了 done，奖励应该是 0.0"
    core.reset()
    assert not core.done and term(core) is None, "reset 以后是新的一局，还没结束"
    for k, turn in enumerate(ep["turns"]):
        got = [(m.id, m.content, bool(m.error)) for m in core.step(turn["calls"])]
        want = [(r["id"], r["content"], r["error"]) for r in turn["results"]]
        assert got == want, f"reset 以后重放录下的这一局，第 {k + 1} 轮的工具返回和录下的不一样：上一局改过的东西还留着"
    reward = core.reward()
    assert reward == ep["reward"], f"reset 以后重放录下的这一局，奖励应该是 {ep['reward']}，得到 {reward}：上一局改过的东西或取过的奖励还留着"


def test_reset_clears_the_turn_and_error_counts():
    # 上一局用掉的轮数和报错次数不带到下一局：两局各走 69 轮、各报错 9 次，单看哪一局都没到上限。
    core = ec.EpisodeCore(kit())
    core.reset()
    play([[READ]] * 60 + bad_turns(9), core)
    assert not core.done, "走了 69 轮、报错 9 次，这一局不该结束"
    core.reset()
    core, per_turn = play([[READ]] * 60 + bad_turns(9) + [[DONE]], core)
    assert term(core) == "agent_stop", f"reset 以后的这一局应该正常走到 done，得到 {term(core)}：上一局的轮数或报错次数还留着"
    assert len(per_turn) == 70, f"reset 以后的这一局应该在第 70 轮结束，实际走了 {len(per_turn)} 轮"


def test_two_episodes_of_one_task_do_not_share_state():
    ep = solved_episode()
    a = ec.EpisodeCore(kit())
    b = ec.EpisodeCore(kit())
    a.reset()
    b.reset()
    for k, turn in enumerate(ep["turns"]):
        if k == 3:
            b.step(with_ids([[DIRTY]])[0])  # 另一局在中途改了一个开关
        got = [(m.id, m.content, bool(m.error)) for m in a.step(turn["calls"])]
        want = [(r["id"], r["content"], r["error"]) for r in turn["results"]]
        assert got == want, f"同一道题的两局各走各的：第 {k + 1} 轮的工具返回被另一局影响了"
    assert a.reward() == ep["reward"], "另一局的改动不该影响这一局的奖励"
    assert not b.done, "这一局结束，另一局不该跟着结束"


# ---------- 慢：重放录下的 190 局 ----------

def replay_all():
    """把录下的每一局重放一遍，记下哪里和录下的不一样。结果记着，三条测试共用。"""
    if "replay" in _CACHE:
        return _CACHE["replay"]
    eps = episodes()
    tasks_by_id([e["task_id"] for e in eps])
    report = {"results": [], "ending": [], "reward": []}
    for i, ep in enumerate(eps):
        where = f"第 {i} 局（{ep['run']}，{ep['task_id']}，trial {ep['trial']}）"
        core = ec.EpisodeCore(kit_of(ep["task_id"]))
        core.reset()
        last = len(ep["turns"]) - 1
        for k, turn in enumerate(ep["turns"]):
            if core.done:
                report["ending"].append(f"{where}：录下的有 {last + 1} 轮，这里第 {k} 轮就结束了")
                break
            got = [(m.id, m.content, bool(m.error)) for m in core.step(turn["calls"])]
            want = [(r["id"], r["content"], r["error"]) for r in turn["results"]]
            if got != want:
                report["results"].append(f"{where} 第 {k + 1} 轮：工具返回和录下的不一样（{[c['name'] for c in turn['calls']]}）")
        else:
            if not core.done:
                report["ending"].append(f"{where}：最后一轮走完，这一局应该结束")
            elif term(core) != ep["termination_reason"]:
                report["ending"].append(f"{where}：结束原因应该是 {ep['termination_reason']}，得到 {term(core)}")
        if core.done:
            try:
                reward = core.reward()
            except Exception as e:  # noqa: BLE001  轨迹重放不出来时 tau2 的判分会抛错，记下来接着查别的局
                reward = f"{type(e).__name__}: {str(e)[:80]}"
            if reward != ep["reward"]:
                report["reward"].append(f"{where}（{ep['ending']} 收尾）：奖励应该是 {ep['reward']}，得到 {reward}")
    _CACHE["replay"] = report
    return report


def show(problems):
    return f"{len(problems)} 处，前 3 处：" + "；".join(problems[:3])


def test_slow_replay_tool_results_equal_the_recorded_ones():
    slow()
    problems = replay_all()["results"]
    assert not problems, "重放录下的局，工具返回要和录下的逐字相同。" + show(problems)


def test_slow_replay_ends_at_the_recorded_turn_with_the_recorded_reason():
    slow()
    problems = replay_all()["ending"]
    assert not problems, "重放录下的局，要在录下的那一轮结束，结束原因相同。" + show(problems)


def test_slow_replay_rewards_equal_the_recorded_ones():
    slow()
    problems = replay_all()["reward"]
    assert not problems, "重放录下的局，奖励要和录下的相同。" + show(problems)


# ---------- 慢：让 tau2 真的编排器走同一份剧本 ----------

def real_run(script, max_steps=None, max_errors=None):
    """让 tau2 真的编排器把剧本走一遍，走 run_tau2.py 的 auto 协议那条路，只是把模型的回复换成剧本里写死的。

    返回 (结束原因, 每一轮的工具返回, 奖励)。每轮的工具返回从轨迹里数：一条模型消息开一轮，后面跟着的工具消息归它。
    给了 max_steps、max_errors，就在开跑前把编排器的这两个上限换掉。
    """
    turns = iter(with_ids(script))

    def scripted(*args, **kwargs):
        calls = next(turns)
        tool_calls = [ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"]) for c in calls] or None
        return AssistantMessage(role="assistant", content=None if tool_calls else "It should work now.", tool_calls=tool_calls)

    task = kit().task
    saved = run_tau2._original_generate
    run_tau2._original_generate = scripted
    try:
        config = tb.run_config()
        orchestrator = build_text_orchestrator(config, task)
        if max_steps is not None:
            orchestrator.max_steps = max_steps
        if max_errors is not None:
            orchestrator.max_errors = max_errors
        env_kwargs = _build_env_kwargs(config, task, language_context=orchestrator.call_context.language) or None
        simulation = run_simulation(orchestrator, env_kwargs=env_kwargs)
    finally:
        run_tau2._original_generate = saved
    per_turn = []
    for m in simulation.messages:
        if m.role == "assistant":
            per_turn.append([])
        else:
            per_turn[-1].append((m.id, m.content, bool(m.error)))
    reason = getattr(simulation.termination_reason, "value", simulation.termination_reason)
    return reason, per_turn, simulation.reward_info.reward


def all_scripts():
    """两张剧本表并成一张：名字 -> (步数上限, 报错上限, 剧本, 结束原因, 用了几轮, 执行了几个调用, 奖励)。上限是 None 表示用题包里的。"""
    table = {name: (None, None, *spec) for name, spec in scripts().items()}
    table.update(small_limit_scripts())
    return table


def real_all():
    if "real" not in _CACHE:
        _CACHE["real"] = {name: real_run(spec[2], spec[0], spec[1]) for name, spec in all_scripts().items()}
    return _CACHE["real"]


def test_slow_rules_the_literal_expectations_hold_for_the_real_orchestrator():
    # 这一条不碰 env_core：核对上面两张剧本表里手推的数，本身和 tau2 真的编排器对得上。
    slow()
    for name, (_, _, _, want_term, want_turns, want_executed, want_reward) in all_scripts().items():
        reason, per_turn, reward = real_all()[name]
        got = (reason, len(per_turn), sum(len(r) for r in per_turn), reward)
        assert got == (want_term, want_turns, want_executed, want_reward), f"{name}：剧本表写的和真的编排器走出来的不一样，{got}"


def test_slow_rules_env_core_agrees_with_the_real_orchestrator():
    slow()
    for name, (max_steps, max_errors, script, *_) in all_scripts().items():
        reason, per_turn, reward = real_all()[name]
        the_kit = None if max_steps is None else small_kit(max_steps, max_errors)
        core, mine = play(script, the_kit=the_kit)
        assert term(core) == reason, f"{name}：结束原因，真的编排器是 {reason}，env_core 是 {term(core)}"
        assert mine == per_turn, f"{name}：每一轮的工具返回和真的编排器走出来的不一样"
        assert core.reward() == reward, f"{name}：奖励，真的编排器是 {reward}，env_core 是 {core.reward()}"


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Skip as e:
            skipped += 1
            print(f"skip  {name}: {e}")
        except Exception as e:  # noqa: BLE001  逐个报，不在第一个失败处停下
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:600]}")
    print(f"{len(tests) - failed - skipped}/{len(tests)} 通过，{skipped} 跳过")
    sys.exit(1 if failed else 0)
