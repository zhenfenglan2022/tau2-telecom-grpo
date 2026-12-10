#!/usr/bin/env python
"""scripts/compare_runs.py 的单测，手搭的小数据，不用显卡。跑法：python tests/test_compare_runs.py"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import compare_runs as cr  # noqa: E402


def msg(content="", calls=()):
    """一条模型回复。calls 是 (工具名, 参数, 调用 id)。"""
    return {"role": "assistant", "content": content,
            "tool_calls": [{"id": cid, "name": n, "arguments": a, "requestor": "assistant"} for n, a, cid in calls] or None}


def tool(content):
    return {"role": "tool", "content": content}


def sim(task, trial, messages, reward=1.0, seed=7):
    return {"task_id": task, "trial": trial, "seed": seed, "messages": messages, "reward_info": {"reward": reward}}


def test_same_except_call_id():
    a = sim("t1", 0, [msg("", [("f", {"x": 1}, "id-a")]), tool("ok"), msg("done")])
    b = sim("t1", 0, [msg("", [("f", {"x": 1}, "id-b")]), tool("ok"), msg("done")])
    assert cr.first_difference(cr.replies(a), cr.replies(b)) is None


def test_argument_order_does_not_matter():
    a = sim("t1", 0, [msg("", [("f", {"x": 1, "y": 2}, "i")])])
    b = sim("t1", 0, [msg("", [("f", {"y": 2, "x": 1}, "j")])])
    assert cr.first_difference(cr.replies(a), cr.replies(b)) is None


def test_first_difference_counts_from_one():
    a = sim("t1", 0, [msg("hi"), tool("r"), msg("", [("f", {"x": 1}, "i")])])
    b = sim("t1", 0, [msg("hi"), tool("r"), msg("", [("f", {"x": 2}, "i")])])
    assert cr.first_difference(cr.replies(a), cr.replies(b)) == 2


def raw(content="", calls=()):
    """vLLM 原样返回的一条回复，放进 raw_data。calls 是 (工具名, 参数的 JSON 文字)。"""
    message = {"content": content,
               "tool_calls": [{"id": "x", "type": "function", "function": {"name": n, "arguments": a}}
                              for n, a in calls] or None}
    return {"choices": [{"message": message, "finish_reason": "stop"}]}


def test_last_turn_rewritten_to_stop_is_told_apart_by_the_raw_reply():
    a = sim("t1", 0, [msg("hi"), dict(msg("###STOP###"), raw_data=raw("All set."))])
    b = sim("t1", 0, [msg("hi"), dict(msg("###STOP###"), raw_data=raw("", [("done", "{}")]))])
    assert cr.first_difference(cr.replies(a), cr.replies(b)) == 2


def test_raw_reply_argument_order_does_not_matter():
    a = sim("t1", 0, [dict(msg("", [("f", {"x": 1, "y": 2}, "i")]), raw_data=raw("", [("f", '{"x": 1, "y": 2}')]))])
    b = sim("t1", 0, [dict(msg("", [("f", {"y": 2, "x": 1}, "j")]), raw_data=raw("", [("f", '{"y": 2, "x": 1}')]))])
    assert cr.first_difference(cr.replies(a), cr.replies(b)) is None


def test_tool_messages_are_not_compared():
    a = sim("t1", 0, [msg("hi"), tool("返回一")])
    b = sim("t1", 0, [msg("hi"), tool("返回二")])
    assert cr.first_difference(cr.replies(a), cr.replies(b)) is None


def test_longer_side_differs_after_the_shorter_one():
    a = sim("t1", 0, [msg("a"), msg("b")])
    b = sim("t1", 0, [msg("a"), msg("b"), msg("c")])
    assert cr.first_difference(cr.replies(a), cr.replies(b)) == 3


def test_compare_counts():
    same = [msg("", [("f", {}, "i")]), tool("r"), msg("end")]
    sims_a = [sim("t1", 0, same, 1.0), sim("t1", 1, [msg("x")], 1.0), sim("t2", 0, [msg("y")], 0.0),
              sim("t3", 0, [msg("z")], 1.0)]
    sims_b = [sim("t1", 0, same, 1.0), sim("t1", 1, [msg("x2")], 0.0), sim("t2", 0, [msg("y")], 0.0),
              sim("t4", 0, [msg("w")], 1.0)]
    res = cr.compare(sims_a, sims_b)
    assert res["pairs"] == 3 and res["only_a"] == 1 and res["only_b"] == 1
    assert res["same"] == 2 and res["same_reward_when_same"] == 2
    assert res["first_diff"] == [1]
    assert res["reward_same"] == 2 and res["a1_b0"] == 1 and res["a0_b1"] == 0
    assert res["seed_diff"] == 0


def test_seed_difference_is_counted():
    res = cr.compare([sim("t1", 0, [msg("a")], seed=1)], [sim("t1", 0, [msg("a")], seed=2)])
    assert res["seed_diff"] == 1 and res["same"] == 1


def test_duplicate_keys_stop():
    try:
        cr.compare([sim("t1", 0, [msg("a")]), sim("t1", 0, [msg("b")])], [sim("t1", 0, [msg("a")])])
    except SystemExit:
        return
    raise AssertionError("题号和第几局重复时应该停下")


def test_load_from_directory():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "results.json"), "w", encoding="utf-8") as f:
            json.dump({"simulations": [sim("t1", 0, [msg("a")])]}, f)
        path, sims = cr.load_sims(d)
        assert path.endswith("results.json") and len(sims) == 1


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
