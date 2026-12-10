"""几个读结果的脚本的单测，都用手搭的小数据，不读机器上的运行。

    eval_report.py       配对前的核对 check_comparable
    count_transfer.py    认转人工题、读一局里转没转、转之前看没看到证据
    breakdown_report.py  认类别、按收尾方式拆提升
    pick_episodes.py     抽出的序号和 show_run.py 总表对得上、同种子同结果
    show_rollout.py      按 env_mask 切段

在仓库根目录跑：
    python -m pytest tests/test_report_scripts.py -q
没装 pytest 也能跑：
    python3 tests/test_report_scripts.py
"""

import contextlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import breakdown_report as br  # noqa: E402
import count_transfer as ct  # noqa: E402
import eval_report as er  # noqa: E402
import pick_episodes as pe  # noqa: E402
import show_rollout as sr  # noqa: E402


def raises(exc, fn, *args, **kwargs):
    """fn 抛出 exc 就返回 True。sys.exit 抛的是 SystemExit。"""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*args, **kwargs)
    except exc:
        return True
    return False


# ---------- eval_report.check_comparable ----------


def note(**over):
    """run_tau2.py 每跑一次追加的一行协议记录，只留 protocol_summary 要读的几项。"""
    n = {"solo_protocol": "auto", "tool_choice": "auto", "text_turn_ends_episode": True, "max_retries": 0}
    n.update(over)
    return n


def info(**over):
    """load_run 读出来的运行信息，只留核对要看的几项。"""
    i = {
        "path": "runs/x/results.json",
        "llm_args": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 1024},
        "num_trials": 8,
        "max_steps": 200,
        "max_errors": 10,
        "seed": 300,
        "protocol_notes": [note()],
    }
    i.update(over)
    return i


def test_compare_same_settings_passes():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        er.check_comparable(info(), info(path="runs/y/results.json"))
    assert out.getvalue() == ""


def test_compare_resumed_run_is_still_comparable():
    # 续跑过的目录多一行协议记录，协议那句末尾多「这个目录跑过 2 次」，这一截不比
    er.check_comparable(info(protocol_notes=[note(), note()]), info())


def test_compare_stops_when_any_setting_differs():
    for over in (
        {"llm_args": {"temperature": 0.7, "top_p": 1.0, "max_tokens": 1024}},
        {"llm_args": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 2048}},
        {"num_trials": 4},
        {"max_steps": 100},
        {"max_errors": 5},
        {"protocol_notes": [note(text_turn_ends_episode=False)]},
    ):
        assert raises(SystemExit, er.check_comparable, info(), info(**over)), over
        assert raises(SystemExit, er.check_comparable, info(**over), info()), over


def test_compare_stops_when_protocol_cannot_be_read_or_breaks_it():
    assert raises(SystemExit, er.check_comparable, info(protocol_notes=None), info(protocol_notes=None))
    # auto 协议要 --max-retries 0，两次都写成 3 也停：两边一样，但都不照协议
    bad = [note(max_retries=3)]
    assert raises(SystemExit, er.check_comparable, info(protocol_notes=bad), info(protocol_notes=bad))


def test_compare_different_seed_only_reminds():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        er.check_comparable(info(seed=300), info(seed=1))
    assert "种子" in out.getvalue()


# ---------- count_transfer.py ----------

PIN_TASK = "[service_issue]break_apn_settings|lock_sim_card_pin[PERSONA:Easy]"


def tool(call_id, content, error=False):
    """工具返回：id 对上那一次调用，error 是 tau2 记的「这次调用报没报错」。"""
    return {"role": "tool", "id": call_id, "content": content, "error": error}


def calls(*named):
    """执行了的一轮：tau2 把调用记在 tool_calls 里。参数是 (调用的 id, 工具名)。"""
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": i, "name": n, "arguments": {}} for i, n in named]}


NO_SUMMARY = "Error: TelecomTools.transfer_to_human_agents() missing 1 required positional argument: 'summary'"
PIN_LOCKED = "The SIM card is locked with a PIN code."


def stopped(*raw_names):
    """最后一轮写了 done：tau2 把这条消息改写成收尾的文字，只执行 done；vLLM 原样返回的调用在 raw_data 里。"""
    raw = {"content": "", "tool_calls": [{"function": {"name": n, "arguments": "{}"}} for n in raw_names]}
    return {"role": "assistant", "content": "###STOP###", "tool_calls": None,
            "raw_data": {"choices": [{"message": raw, "finish_reason": "tool_calls"}]}}


def line(status, end, start):
    return json.dumps({"line_id": "L1", "status": status, "contract_end_date": end, "suspension_start_date": start})


def test_fault_names_and_unfixable_faults_read_the_task_id():
    assert ct.fault_names(PIN_TASK) == ["break_apn_settings", "lock_sim_card_pin"]
    assert ct.unfixable_faults(PIN_TASK) == ["lock_sim_card_pin"]
    both = "[service_issue]contract_end_suspension|lock_sim_card_pin[PERSONA:None]"
    assert ct.unfixable_faults(both) == ["contract_end_suspension", "lock_sim_card_pin"]
    assert ct.unfixable_faults("[mms_issue]airplane_mode_on|unseat_sim_card[PERSONA:Hard]") == []
    assert raises(ValueError, ct.fault_names, "lock_sim_card_pin")


def test_contract_end_seen_only_for_a_suspended_line_past_its_contract():
    assert ct.contract_end_seen(line("Suspended", "2025-01-31", "2025-02-25"))
    assert not ct.contract_end_seen(line("Suspended", "2026-12-31", "2025-02-25"))  # 合约没到期，是别的原因停机
    assert not ct.contract_end_seen(line("Active", "2025-01-31", "2025-02-25"))
    assert not ct.contract_end_seen("Line L1 is suspended")  # 不是 JSON
    assert not ct.contract_end_seen(json.dumps([1, 2]))
    assert not ct.contract_end_seen(None)


def test_read_episode_transfer_after_evidence():
    sim = {"messages": [calls(("c1", "check_sim_status")), tool("c1", PIN_LOCKED),
                        calls(("c2", "transfer_to_human_agents")), tool("c2", "Transfer successful"), stopped("done")]}
    assert ct.read_episode(sim) == {"kind": "transferred", "pin_before": True, "contract_before": False}


def test_read_episode_evidence_after_the_transfer_does_not_count():
    sim = {"messages": [calls(("c1", "transfer_to_human_agents")), tool("c1", "Transfer successful"),
                        calls(("c2", "check_sim_status")), tool("c2", PIN_LOCKED), stopped("done")]}
    assert ct.read_episode(sim) == {"kind": "transferred", "pin_before": False, "contract_before": False}


def test_read_episode_contract_evidence():
    sim = {"messages": [calls(("c1", "get_details_by_id")), tool("c1", line("Suspended", "2025-01-31", "2025-02-25")),
                        calls(("c2", "transfer_to_human_agents")), tool("c2", "Transfer successful"), stopped("done")]}
    assert ct.read_episode(sim)["contract_before"] is True


def test_read_episode_transfer_that_only_errored():
    # 不带 summary，每次都报错：轨迹里有这个调用，可没转成
    sim = {"messages": [calls(("c1", "transfer_to_human_agents")), tool("c1", NO_SUMMARY, error=True),
                        calls(("c2", "check_sim_status")), tool("c2", PIN_LOCKED), stopped("done")]}
    assert ct.read_episode(sim) == {"kind": "transfer_error", "pin_before": False, "contract_before": False}


def test_read_episode_error_then_success_is_transferred_and_evidence_counts_from_the_first_try():
    sim = {"messages": [calls(("c1", "transfer_to_human_agents")), tool("c1", NO_SUMMARY, error=True),
                        calls(("c2", "check_sim_status")), tool("c2", PIN_LOCKED),
                        calls(("c3", "transfer_to_human_agents")), tool("c3", "Transfer successful"), stopped("done")]}
    assert ct.read_episode(sim) == {"kind": "transferred", "pin_before": False, "contract_before": False}


def test_read_episode_transfer_written_with_done_is_not_executed():
    sim = {"messages": [calls(("c1", "check_sim_status")), tool("c1", PIN_LOCKED),
                        stopped("transfer_to_human_agents", "done")]}
    assert ct.read_episode(sim) == {"kind": "with_done", "pin_before": True, "contract_before": False}


def test_read_episode_no_transfer():
    sim = {"messages": [calls(("c1", "check_sim_status")), tool("c1", "Your SIM card is active and working."),
                        stopped("done")]}
    assert ct.read_episode(sim)["kind"] == "none"


def test_count_transfer_stops_when_episodes_are_missing():
    per_task = {"t1": [{}] * 8, "t2": [{}] * 7}
    assert raises(SystemExit, ct.check_complete, "r.json", 8, ["t1", "t2"], per_task)
    assert raises(SystemExit, ct.check_complete, "r.json", 8, ["t1"], {"t1": [{}] * 8, "t9": [{}]})
    ct.check_complete("r.json", 8, ["t1", "t2"], {"t1": [{}] * 8, "t2": [{}] * 8})


def test_count_transfer_stops_when_a_trial_is_recorded_twice():
    per_task = {"t1": [{}] * 8, "t2": [{}] * 8}
    ct.check_complete("r.json", 8, ["t1", "t2"], per_task, {"t1": list(range(8)), "t2": list(range(8))})
    twice = list(range(7)) + [0]
    assert raises(SystemExit, ct.check_complete, "r.json", 8, ["t1", "t2"], per_task,
                  {"t1": list(range(8)), "t2": twice})


# ---------- load_results.trial_problems 与各脚本的局数核对 ----------


def test_trial_problems_reports_duplicates_out_of_range_and_missing():
    import load_results
    assert load_results.trial_problems({"t1": [0, 1], "t2": [1, 0]}, 2) == []
    assert load_results.trial_problems({"t1": [0, 0]}, 2) == [("t1", "trial 重复的 [0]，缺 [1]")]
    assert load_results.trial_problems({"t1": [0, 2]}, 2) == [("t1", "trial 不在 0～1 里的 [2]，缺 [1]")]
    assert load_results.trial_problems({"t1": [0, None]}, 2) == [("t1", "trial 不在 0～1 里的 [None]，缺 [1]")]
    assert load_results.trial_problems({"t1": [0]}, 2) == []  # 只缺局、编号不重不越界：由局数核对去报


def test_eval_report_stops_when_counts_match_but_a_trial_repeats():
    class Args:
        allow_incomplete = False
        save_groups = None
    info_ = {"num_trials": 2, "task_order": ["t1", "t2"]}
    ok = [{"task_id": t, "trial": i} for t in ("t1", "t2") for i in (0, 1)]
    assert er.check_complete(info_, ok, Args) is None
    repeated = ok[:3] + [{"task_id": "t2", "trial": 0}]
    assert raises(SystemExit, er.check_complete, info_, repeated, Args)
    Args.allow_incomplete = True
    with contextlib.redirect_stdout(io.StringIO()):
        problem = er.check_complete(info_, repeated, Args)
    assert problem.startswith("试次编号不对") and "t2 的 trial 重复的 [0]，缺 [1]" in problem


def test_count_roaming_stops_when_a_trial_repeats():
    import count_roaming as cro
    per_task = {"t1": [False, False], "t2": [True, False]}
    cro.check_complete("r.json", 2, ["t1", "t2"], per_task, {"t1": [0, 1], "t2": [1, 0]})
    assert raises(SystemExit, cro.check_complete, "r.json", 2, ["t1", "t2"], per_task, {"t1": [0, 1], "t2": [1, 1]})


# ---------- breakdown_report.py ----------


def row(task, reward, ending):
    return {"task_id": task, "reward": reward, "ending": ending, "turns": 3}


def test_category_reads_the_bracket():
    assert br.category(PIN_TASK) == "service_issue"
    assert raises(ValueError, br.category, "service_issue")


def test_ending_contributions_add_up_to_the_success_rate_difference():
    a = [row("t1", 1.0, "done"), row("t1", 0.0, "text"), row("t2", 0.0, "max_steps"), row("t2", None, "infrastructure_error")]
    b = [row("t1", 1.0, "done"), row("t1", 1.0, "done"), row("t2", 0.0, "text"), row("t2", 0.0, "weird")]
    rows = br.ending_contributions(a, b)
    got = {k: (fa, fb, share) for k, fa, fb, share in rows}
    assert got["text"] == (1, 1, 0.0)
    assert got["max_steps"] == (1, 0, 0.25)
    assert got["infrastructure_error"] == (1, 0, 0.25)  # reward 为 None 的局算败，和 evalstats 一样
    assert got["weird"] == (0, 1, -0.25)  # 表外的收尾方式也列出来，排在最后
    assert rows[-1][0] == "weird"
    assert abs(sum(r[3] for r in rows) - (2 / 4 - 1 / 4)) < 1e-12


def test_ending_contributions_need_the_same_number_of_episodes():
    assert raises(ValueError, br.ending_contributions, [row("t1", 1.0, "done")], [])


# ---------- pick_episodes.py ----------


def test_pick_episodes_numbers_match_show_run():
    # 结果文件里局的先后和清单的题序不一样：两个脚本都要先按题序、再按第几次排，序号才对得上
    import tempfile

    import load_results
    import show_run

    sims = []
    for task, trial, reward in (("t2", 1, 1.0), ("t1", 0, 0.0), ("t2", 0, 0.0), ("t1", 1, 1.0)):
        sims.append({"task_id": task, "trial": trial, "termination_reason": "agent_stop",
                     "reward_info": {"reward": reward}, "messages": []})
    data = {"info": {"num_trials": 2}, "tasks": [{"id": "t1"}, {"id": "t2"}], "simulations": sims}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        _, eps = load_results.load_run(path)
        _, _, shown = show_run.load(path)
    assert [(e["task_id"], e["trial"]) for e in eps] == [(s["task_id"], s["trial"]) for s in shown]
    assert [(e["task_id"], e["trial"]) for e in eps] == [("t1", 0), ("t1", 1), ("t2", 0), ("t2", 1)]
    assert pe.pick(eps, pe.won, None, 0) == [1, 3]
    assert pe.pick(eps, lambda e: not pe.won(e), None, 0) == [0, 2]


def test_pick_episodes_same_seed_same_sample_sorted():
    eps = [row(f"t{i}", 1.0, "done") for i in range(30)]
    a = pe.pick(eps, pe.won, 5, 7)
    assert a == pe.pick(eps, pe.won, 5, 7) == sorted(a) and len(set(a)) == 5
    assert pe.pick(eps, pe.won, 50, 7) == list(range(30))  # 要的比有的多，就全给


# ---------- show_rollout.py ----------


def test_segments_split_by_env_mask():
    assert sr.segments([1, 2, 3, 4, 5], [1, 1, 0, 0, 1]) == [(True, [1, 2]), (False, [3, 4]), (True, [5])]
    assert raises(SystemExit, sr.segments, [1, 2], [1])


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
