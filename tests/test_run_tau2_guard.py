"""run_tau2.py 测试集护栏的单测。要用 tau2 的划分和命令行，只能在装了 tau2 的环境里跑：
    python -m pytest tests/test_run_tau2_guard.py -q
    python tests/test_run_tau2_guard.py

大部分条目照 run_tau2.py 的用法走一遍真的 tau2 命令行：tau2 解析参数、选好题，
开跑那一步换成「记下要跑哪些题，然后停」，所以不发请求、不跑题、不写结果。
续跑和协议记录那两条走得远一点：走到 tau2 问要不要续跑那一步，过了那一问才停。
import run_tau2 时它会核一遍 tau2 源码，换上两处协议适配、护栏和续跑前的检查。无卡模式下全部跑完约 35 秒。

跑完退出时，可能多打一段 Exception ignored in: <function _patched_del ...>，末尾是
TypeError: 'NoneType' object is not callable。这是 tau2 在 runner/batch.py 里给 asyncio 事件循环
打的补丁：解释器关闭时先清空了模块里的名字，补丁再被调用就报这一句。Python 只打印、不抛出，
不影响上面的结果，也不改退出码。
"""

import contextlib
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

from loguru import logger  # noqa: E402

import run_tau2 as rt  # noqa: E402
import tau2.runner.batch as tau2_batch  # noqa: E402
from tau2.data_model.simulation import TerminationReason  # noqa: E402
from tau2.domains.telecom.environment import get_tasks_split  # noqa: E402

logger.remove()  # tau2 的日志和这里无关，别刷屏

SPLITS = get_tasks_split()
TEST = set(SPLITS["test"])
TEST0 = SPLITS["test"][0]
TRAIN0 = SPLITS["train"][0]
OUTSIDE_BASE = next(t for t in SPLITS["full"] if t not in set(SPLITS["base"]))

T = ["--domain", "telecom"]
AGENT = ["--agent", "llm_agent_solo", "--user", "dummy_user", "--agent-llm", "hosted_vllm/qwen3.5-2b"]
# 结果目录写一个不会被建出来的路径：开跑那一步被换掉了，tau2 不建它，协议记录也就不写。
_TMP = tempfile.TemporaryDirectory(prefix="run_tau2-guard-")
SAVE = ["--save-to", os.path.join(_TMP.name, "results")]
GUARD_SAYS = "测试集的题，不跑"  # 护栏拦下时提示里的话，用来确认是护栏拦的，不是别的错


class WouldRun(Exception):
    """开跑那一步换成抛它，带着 tau2 选好的题和这次的配置。"""

    def __init__(self, tasks, config):
        super().__init__(f"会跑 {len(tasks)} 道")
        self.ids = {t.id for t in tasks}
        self.config = config


def wrapper(*argv):
    """照 python scripts/run_tau2.py <argv> 走一遍，到 tau2 开跑那一步停。

    返回 ("会跑", 题号集合, tau2 的配置) 或 ("拦下", 提示, None)。
    """

    def fake_run_tasks(config, tasks, **kwargs):
        raise WouldRun(tasks, config)

    saved = tau2_batch.run_tasks, sys.argv
    tau2_batch.run_tasks = fake_run_tasks
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rt.main(list(argv))
    except WouldRun as w:
        return "会跑", w.ids, w.config
    except SystemExit as e:
        return "拦下", str(e.code), None
    finally:
        tau2_batch.run_tasks, sys.argv = saved
    raise AssertionError(f"既没拦下，也没走到开跑那一步。输出末尾：{out.getvalue()[-300:]}")


def run(*args):
    """run 子命令，带上 solo 的代理和结果目录。"""
    return wrapper("run", *args, *AGENT, *SAVE)


def guard_refused(result):
    kind, msg, _ = result
    return kind == "拦下" and GUARD_SAYS in msg


# ---- 日常写法 ----


def test_train_split_runs_and_has_no_test_task():
    kind, ids, _ = run(*T, "--task-split-name", "train")
    assert kind == "会跑" and len(ids) == 74 and not ids & TEST


def test_default_base_split_is_refused():
    assert guard_refused(run(*T))  # 不写划分就是 base，含测试 40 道


def test_test_split_is_refused():
    assert guard_refused(run(*T, "--task-split-name", "test"))


def test_one_test_task_among_ids_is_refused():
    assert guard_refused(run(*T, "--task-split-name", "full", "--task-ids", TRAIN0, TEST0))


def test_ids_outside_base_need_the_full_split():
    kind, msg, _ = run(*T, "--task-ids", OUTSIDE_BASE)
    assert kind == "拦下" and "--task-split-name full" in msg
    kind, ids, _ = run(*T, "--task-split-name", "full", "--task-ids", OUTSIDE_BASE)
    assert kind == "会跑" and ids == {OUTSIDE_BASE}


def test_task_ids_file_runs_exactly_the_listed_tasks():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "list.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# 注释\n{TRAIN0}\n\n{OUTSIDE_BASE}\n")
        kind, ids, _ = run(*T, "--task-split-name", "full", "--task-ids-file", path)
        assert kind == "会跑" and ids == {TRAIN0, OUTSIDE_BASE}
        kind, msg, _ = run(*T, "--task-split-name", "full", "--task-ids-file", path, "--task-ids", TRAIN0)
        assert kind == "拦下" and "只能写一个" in msg


def test_allow_test_lets_the_test_split_through():
    kind, ids, _ = run(*T, "--task-split-name", "test", "--allow-test")
    assert kind == "会跑" and ids == TEST


# ---- 11-19 的回归：第一版自己读命令行，下面这些写法都绕了过去 ----


def test_split_written_twice_is_read_like_tau2():
    for split in (
        ["--task-split-name", "train", "--task-split-name", "test"],
        ["--task-split-name=train", "--task-split-name", "test"],
        ["--task-split-name", "train", "--task-split", "test"],  # 缩写写在后面
    ):
        assert guard_refused(run(*T, *split)), split


def test_task_ids_written_twice_is_read_like_tau2():
    assert guard_refused(run(*T, "--task-split-name", "full", "--task-ids", TRAIN0, "--task-ids", TEST0))


def test_domain_written_short_or_abbreviated_is_still_checked():
    for domain in (["-dtelecom"], ["--dom", "telecom"]):
        assert guard_refused(run(*domain, "--task-split-name", "test")), domain


def test_run_pass3_is_refused():
    kind, msg, _ = wrapper("run-pass3", *T, "--task-split-name", "train", *AGENT, *SAVE)
    assert kind == "拦下" and "run-pass3" in msg


def test_modes_that_run_in_other_processes_are_refused():
    for extra in (["--benchmark", "text"], ["--workers", "2"], ["--audio-native"]):
        kind, msg, _ = run(*T, "--task-split-name", "train", *extra)
        assert kind == "拦下" and "另起 python 进程" in msg, extra


def test_num_tasks_counts_only_the_tasks_that_run():
    # 第一版不看 --num-tasks，base 加 --num-tasks 1 也拦。现在只查真要跑的那几道。
    kind, payload, _ = run(*T, "--num-tasks", "1")
    if kind == "会跑":
        assert len(payload) == 1 and not payload & TEST
    else:
        assert "要跑的 1 道题里有 1 道" in payload


def test_other_telecom_task_sets_never_run_a_test_task():
    # tau2 989d3285 把 telecom_small、telecom_full 注册成不收参数的函数，选题时却传 task_split_name，
    # 一选题就 TypeError，跑不起来。哪天上游修好了，护栏照样查选出来的题。
    # 只放过这一种 TypeError：别的 TypeError，比如护栏自己出的错，照常算失败。
    for name in ("telecom_small", "telecom_full"):
        try:
            kind, payload, _ = run(*T, "--task-set-name", name)
        except TypeError as e:
            if "unexpected keyword argument 'task_split_name'" not in str(e):
                raise
            print(f"  {name}：tau2 选题就报 TypeError，跑不起来，跳过")
            continue
        assert not (kind == "会跑" and payload & TEST), name


# ---- 协议与记录 ----


def test_save_to_is_required_and_output_counts_as_save_to():
    kind, msg, _ = wrapper("run", *T, "--task-split-name", "train", *AGENT)
    assert kind == "拦下" and "--save-to" in msg
    assert wrapper("run", *T, "--task-split-name", "train", *AGENT, "--output", SAVE[1])[0] == "会跑"


def test_retries_follow_the_protocol_unless_given():
    assert run(*T, "--task-split-name", "train")[2].max_retries == 0  # auto 补 0
    assert run(*T, "--task-split-name", "train", "--max-ret", "2")[2].max_retries == 2  # 缩写也算写了
    official = wrapper("--solo-protocol", "official", "run", *T, "--task-split-name", "train", *AGENT, *SAVE)
    assert official[2].max_retries == rt.parse_run_args([])[1]  # official 不补，用 tau2 默认


# ---- 续跑与协议记录：走真的 tau2 命令行，到续跑那一问为止 ----


class _Sim:
    """已有的一局，只带续跑检查要看的两样。"""

    def __init__(self, reason, error_type=None):
        self.termination_reason = reason
        self.info = {"error_type": error_type} if error_type else {}


class Started(Exception):
    """续跑那一问之后的下一步换成抛它：走到这里，就是过了那一问、要开跑了。"""


def run_with_previous(sims, tau2_resume, *args):
    """结果目录里已有 sims 这些局时，照 run_tau2.py 的用法走一遍真的 tau2 命令行。

    换掉三处：tau2 读旧结果，换成直接给 sims；tau2 原来问要不要续跑的那一步，换成 tau2_resume；
    之后的下一步换成抛 Started，所以不跑题、不发请求。stdin 换成空的：
    要是 tau2 真去问 y/n，当场报 EOFError，不会卡住等人答。
    返回 (结局, 提示或输出, 结果目录里记下的协议，一行一个 dict)。结局是「开跑」「拦下」，或者抛出来的异常名。
    """

    def started(*args, **kwargs):
        raise Started()

    with tempfile.TemporaryDirectory(prefix="run_tau2-resume-") as d:
        save_dir = os.path.join(d, "results")
        os.makedirs(save_dir)
        open(os.path.join(save_dir, "results.json"), "w").close()  # 有这个文件，tau2 才会问要不要续跑
        saved = rt.load_previous_simulations, rt._original_try_resume, tau2_batch.create_checkpoint_fns, sys.argv, sys.stdin
        rt.load_previous_simulations = lambda path: sims
        rt._original_try_resume = tau2_resume
        tau2_batch.create_checkpoint_fns = started  # prepare_batch 里紧跟在续跑后面的一步
        sys.stdin = io.StringIO("")
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                rt.main(["run", *T, *AGENT, "--save-to", save_dir, *args])
            kind, msg = "跑完", out.getvalue()
        except Started:
            kind, msg = "开跑", out.getvalue()
        except SystemExit as e:
            kind, msg = "拦下", str(e.code)
        except Exception as e:  # noqa: BLE001  别的异常原样报名字，由各条断言判
            kind, msg = type(e).__name__, str(e)
        finally:
            rt.load_previous_simulations, rt._original_try_resume, tau2_batch.create_checkpoint_fns, sys.argv, sys.stdin = saved
            logger.remove()  # tau2 的 run_tasks 会重新挂上打日志的 handler
        path = os.path.join(save_dir, rt.PROTOCOL_NOTE)
        notes = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                notes = [json.loads(line) for line in f if line.strip()]
    return kind, msg, notes


def answered_yes(*args, **kwargs):
    """tau2 原来的续跑那一步，换成「答了 y」：原样交回结果和题，什么都不删。"""
    return kwargs["simulation_results"], set(), kwargs["tasks"]


def answered_no(*args, **kwargs):
    """tau2 原来的续跑那一步，换成「答了 n」：tau2 这时抛的就是 FileExistsError。"""
    raise FileExistsError("答了 n")


INFRA = TerminationReason.INFRASTRUCTURE_ERROR
TRAIN = ["--task-split-name", "train"]


def test_resume_reruns_only_episodes_that_could_not_reach_the_model():
    lost = [_Sim("agent_stop"), _Sim(INFRA, "APIConnectionError"), _Sim(INFRA, "Timeout")]
    kind, out, notes = run_with_previous(lost, answered_yes, *TRAIN)
    assert kind == "开跑" and "已有 2 局连不上模型" in out and len(notes) == 1  # vLLM 挂了的局：续跑重跑，这次照记协议
    kind, msg, notes = run_with_previous(lost + [_Sim(INFRA, "ContextWindowExceededError")], answered_yes, *TRAIN)
    assert kind == "拦下" and "ContextWindowExceededError" in msg and not notes  # 上下文超长：不许重跑
    kind, msg, notes = run_with_previous([_Sim(INFRA)], answered_yes, *TRAIN)
    assert kind == "拦下" and "没记类型" in msg and not notes  # 没记类型的，也不放


def test_protocol_is_recorded_only_when_the_run_starts():
    kind, _, notes = run_with_previous([], answered_no, *TRAIN)
    assert kind == "FileExistsError" and not notes  # 问要不要续跑时答了 n：不记
    kind, msg, notes = run_with_previous([], answered_yes, "--task-split-name", "test")
    assert kind == "拦下" and GUARD_SAYS in msg and not notes  # 护栏拦下：不记
    kind, _, notes = run_with_previous([], answered_yes, *TRAIN)
    assert kind == "开跑" and len(notes) == 1  # 过了那一问、开跑了：记一行
    assert notes[0]["solo_protocol"] == "auto" and notes[0]["max_retries"] == 0  # 记下实际生效的次数：auto 补的 0
    _, _, notes = run_with_previous([], answered_yes, *TRAIN, "--max-retries", "1", "--max-r", "2")
    assert notes[0]["max_retries"] == 2  # 写了几次，记 tau2 用的最后一个


# ---- 不走 tau2 命令行的小函数 ----


class _Task:
    def __init__(self, task_id):
        self.id = task_id


class _Meta:
    def __init__(self, canonical_task_id):
        self.canonical_task_id = canonical_task_id


def test_tasks_in_test_checks_the_id_and_the_canonical_id():
    test = frozenset({TEST0})
    tasks = [_Task(TRAIN0), _Task("换了语言包的题号"), _Task(TEST0)]
    assert rt.tasks_in_test(tasks, {"换了语言包的题号": _Meta(TEST0)}, test) == {"换了语言包的题号", TEST0}
    assert rt.tasks_in_test([_Task(TRAIN0)], {}, test) == set()


def test_take_task_args_removes_only_its_own_flags():
    argv = ["run", "--domain", "telecom", "--task-ids-file", "a.txt", "--allow-test", "--num-trials", "4"]
    assert rt.take_task_args(argv) == ("a.txt", True, ["run", "--domain", "telecom", "--num-trials", "4"])


def test_read_task_ids_file_skips_blank_and_comment_lines_and_refuses_repeats():
    with tempfile.TemporaryDirectory() as d:
        ok = os.path.join(d, "ok.txt")
        with open(ok, "w", encoding="utf-8") as f:
            f.write(f"# 注释\n{TRAIN0}\n\n{OUTSIDE_BASE}\n")
        ids, digest = rt.read_task_ids_file(ok)
        assert ids == [TRAIN0, OUTSIDE_BASE] and len(digest) == 64
        bad = os.path.join(d, "bad.txt")
        with open(bad, "w", encoding="utf-8") as f:
            f.write(f"{TRAIN0}\n{TRAIN0}\n")
        try:
            rt.read_task_ids_file(bad)
            raise AssertionError("重复的题号没有被拦下")
        except SystemExit:
            pass


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok    {name}")
        except Exception as e:  # noqa: BLE001  逐个报，不在第一个失败处停下
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} 通过")
    sys.exit(1 if failed else 0)
