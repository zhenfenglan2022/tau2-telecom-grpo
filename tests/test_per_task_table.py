"""scripts/per_task_table.py 的单测，都用手搭的小数据，不读机器上的运行。

期望值是手数的：哪局成、哪局不成是搭数据时定的，表里每一格数一数就知道。
表末的 pass^1 另拿 eval_report.py 的 per_task_rate 先按题求成功率、再对题平均，对一遍。

在仓库根目录跑：
    python -m pytest tests/test_per_task_table.py -q
没装 pytest 也能跑：
    python3 tests/test_per_task_table.py
"""

import contextlib
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import eval_report as er  # noqa: E402
import evalstats as st  # noqa: E402
import per_task_table as pt  # noqa: E402

A, B, C = "[mobile_data_issue]a", "[service_issue]b", "[mms_issue]c"


def raises(exc, fn, *args, **kwargs):
    """fn 抛出 exc 就返回 True。sys.exit 抛的是 SystemExit。"""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            fn(*args, **kwargs)
    except exc:
        return True
    return False


def info(**over):
    """load_run 读出来的运行信息，只留这个脚本要看的几项。每题 2 局。"""
    i = {"path": "runs/x/results.json", "num_trials": 2, "seed": 300, "git_commit": "abc", "task_order": [A, B, C]}
    i.update(over)
    return i


def ep(task, trial, reward, termination="agent_stop"):
    """load_run 读出来的一局，只留这个脚本要看的几项。"""
    return {"task_id": task, "trial": trial, "reward": reward, "termination": termination}


# 两次评测，每题 2 局。成的：奖励 1.0，或者和 1.0 差不到 1e-6；
# 不成的：0、0.5，和基础设施故障那局（没有奖励，记 None）。
BASE = [ep(A, 0, 1.0), ep(A, 1, 0.0),
        ep(B, 0, 0.5), ep(B, 1, None, "infrastructure_error"),
        ep(C, 0, 1.0), ep(C, 1, 1.0 - 1e-7)]
T02 = [ep(A, 0, 1.0), ep(A, 1, 1.0),
       ep(B, 0, 0.0), ep(B, 1, 1.0),
       ep(C, 0, 0.0), ep(C, 1, 1.0)]
BASE_WINS = {A: 1, B: 0, C: 2}  # 共 3 局成，3 / 6 = 0.500
T02_WINS = {A: 2, B: 1, C: 1}   # 共 4 局成，4 / 6 = 0.667


# ---------- 数每一格 ----------


def test_counts_each_cell():
    n, tasks, wins = pt.build_rows([("base", info(), BASE), ("t02", info(), T02)])
    assert n == 2
    assert tasks == [A, B, C]
    assert wins == {"base": BASE_WINS, "t02": T02_WINS}


def test_rows_pair_by_task_id_not_by_position():
    # 第二次的题单和局的先后都和第一次不同：表照第一次的题单排，每格按题号对上
    second = [ep(C, 1, 1.0), ep(B, 0, 1.0), ep(A, 1, 0.0), ep(C, 0, 1.0), ep(A, 0, 0.0), ep(B, 1, 0.0)]
    n, tasks, wins = pt.build_rows([("x", info(), BASE), ("y", info(task_order=[C, A, B]), second)])
    assert tasks == [A, B, C]
    assert wins["y"] == {A: 0, B: 1, C: 2}


def test_render_lines():
    runs = [("base", info(path="runs/b/results.json"), BASE),
            ("t02", info(path="runs/t/results.json", seed=301), T02)]
    lines = pt.render(*pt.build_rows(runs), runs)
    assert lines == [
        "# base\truns/b/results.json\t提交 abc\t种子 300",
        "# t02\truns/t/results.json\t提交 abc\t种子 301",
        "task_id\tcategory\tn\tbase\tt02",
        f"{A}\tmobile_data_issue\t2\t1\t2",
        f"{B}\tservice_issue\t2\t0\t1",
        f"{C}\tmms_issue\t2\t2\t1",
        "# pass^1\t\t\t0.500\t0.667",
    ]


def test_pass1_same_as_eval_report():
    # eval_report.py 的 pass^1：先按题求成功率，再对题平均。每题局数相同时，等于全部局里成的比例
    runs = [("base", info(), BASE), ("t02", info(), T02)]
    footer = pt.render(*pt.build_rows(runs), runs)[-1].split("\t")[3:]
    for (_, _, eps), shown in zip(runs, footer):
        rate = er.per_task_rate(st.success_counts(eps))
        assert shown == er.fmt(sum(rate.values()) / len(rate))


# ---------- 局对不上就停下 ----------


def test_stops_when_one_run_is_off():
    bad = {
        "同一局出现两次": (info(), [ep(A, 0, 1.0), ep(A, 0, 0.0)] + BASE[2:]),
        "第几次越界：每题 2 局，只能是 0、1": (info(), [ep(A, 0, 1.0), ep(A, 2, 0.0)] + BASE[2:]),
        "第几次是负数": (info(), [ep(A, -1, 1.0), ep(A, 1, 0.0)] + BASE[2:]),
        "第几次没记": (info(), [ep(A, None, 1.0), ep(A, 1, 0.0)] + BASE[2:]),
        "少一局": (info(), BASE[1:]),
        "题单外多出一道题": (info(), BASE + [ep("[mms_issue]d", 0, 1.0), ep("[mms_issue]d", 1, 1.0)]),
        "题单里同一道题列了两次": (info(task_order=[A, B, C, A]), BASE),
        "题单是空的": (info(task_order=[]), []),
        "没记每题局数": (info(num_trials=None), BASE),
        "每题局数是 0": (info(num_trials=0), BASE),
    }
    for why, (i, eps) in bad.items():
        assert raises(SystemExit, pt.build_rows, [("base", i, eps)]), why
    assert not raises(SystemExit, pt.build_rows, [("base", info(), BASE)])


def test_stops_when_runs_differ():
    only_ab = [e for e in T02 if e["task_id"] != C]
    one_each = [e for e in T02 if e["trial"] == 0]
    assert raises(SystemExit, pt.build_rows, [("base", info(), BASE), ("t02", info(task_order=[A, B]), only_ab)])
    assert raises(SystemExit, pt.build_rows, [("base", info(), BASE), ("t02", info(num_trials=1), one_each)])
    assert raises(SystemExit, pt.build_rows, [("x", info(), BASE), ("x", info(), T02)])
    assert raises(SystemExit, pt.build_rows, [])


def test_parse_pair():
    assert pt.parse_pair("base=runs/a") == ("base", "runs/a")
    assert pt.parse_pair("t02=runs/a=b/results.json") == ("t02", "runs/a=b/results.json")
    for text in ("base", "=runs/a", "base="):
        assert raises(Exception, pt.parse_pair, text), text


# ---------- 从命令行跑：读 results.json、配对前的核对、印出的表 ----------


def write_run(root, name, rewards, seed=300, temperature=1.0):
    """照 tau2 的 results.json 写一次评测，每题 2 局，另写一行 run_tau2.py 的协议记录。"""
    d = os.path.join(root, name)
    os.makedirs(d)
    sims = [{"task_id": t, "trial": k, "termination_reason": "agent_stop", "reward_info": {"reward": r},
             "messages": []}
            for t, rs in rewards.items() for k, r in enumerate(rs)]
    results = {
        "info": {"num_trials": 2, "max_steps": 200, "max_errors": 10, "seed": seed, "git_commit": "abc",
                 "agent_info": {"implementation": "llm_agent_solo", "llm": "m",
                                "llm_args": {"temperature": temperature}}},
        "tasks": [{"id": t} for t in rewards],
        "simulations": sims,
    }
    with open(os.path.join(d, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f)
    note = {"solo_protocol": "auto", "tool_choice": "auto", "text_turn_ends_episode": True, "max_retries": 0}
    with open(os.path.join(d, "run_tau2_protocol.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps(note) + "\n")
    return d


def run_main(*args):
    """照命令行跑一次 main()，返回 (印到屏幕上的, 印到 stderr 的)。"""
    out, err, argv = io.StringIO(), io.StringIO(), sys.argv
    sys.argv = ["per_task_table.py", *args]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            pt.main()
    finally:
        sys.argv = argv
    return out.getvalue(), err.getvalue()


def test_main_prints_table_and_keeps_seed_note_out_of_it():
    with tempfile.TemporaryDirectory() as root:
        a = write_run(root, "a", {A: [1.0, 0.0], B: [0.0, 0.0]})
        b = write_run(root, "b", {B: [1.0, 1.0], A: [1.0, 0.0]}, seed=301)
        out, err = run_main(f"base={a}", f"t02={b}/results.json")
    lines = out.splitlines()
    assert lines[0].startswith("# base\t") and lines[0].endswith("a/results.json\t提交 abc\t种子 300")
    assert lines[1].startswith("# t02\t") and lines[1].endswith("b/results.json\t提交 abc\t种子 301")
    assert lines[2:] == [
        "task_id\tcategory\tn\tbase\tt02",
        f"{A}\tmobile_data_issue\t2\t1\t1",
        f"{B}\tservice_issue\t2\t0\t2",
        "# pass^1\t\t\t0.250\t0.750",
    ]
    assert "种子不同" in err  # 种子不同照样能比，那句提醒打到 stderr


def test_main_stops_when_sampling_differs():
    with tempfile.TemporaryDirectory() as root:
        a = write_run(root, "a", {A: [1.0, 0.0], B: [0.0, 0.0]})
        b = write_run(root, "b", {A: [1.0, 0.0], B: [0.0, 0.0]}, temperature=0.0)
        assert raises(SystemExit, run_main, f"base={a}", f"t02={b}")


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
