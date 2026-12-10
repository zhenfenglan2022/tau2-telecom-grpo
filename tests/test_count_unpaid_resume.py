"""count_unpaid_resume.py 的单测。都用手搭的小数据，不读机器上的运行。

期望值都照脚本说明里的数法手算：
只数成功的调用；复机只认 resume_line，付款只认 make_payment；第一次成功的复机早于第一次成功的付款，
或者整局没有成功付款，就算付款之前就复机。

最后一条要真的分词器：机器上用 2B 快照里那一份；在别处跑，设 TAU2_TOKENIZER_DIR 指到放 tokenizer.json 的目录，
不设又找不到就跳过。

在仓库根目录跑：
    python -m pytest tests/test_count_unpaid_resume.py -q
没装 pytest 也能跑：
    python3 tests/test_count_unpaid_resume.py
"""

import contextlib
import gzip
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import count_unpaid_resume as cu  # noqa: E402
from show_rollout import MODEL  # noqa: E402

RESUME, PAY = cu.RESUME, cu.PAY
PIN_T = "[service_issue]airplane_mode_on|lock_sim_card_pin|overdue_bill_suspension[PERSONA:Easy]"
NOPIN_T = "[service_issue]airplane_mode_on|overdue_bill_suspension[PERSONA:None]"
OTHER_T = "[mms_issue]bad_network_preference[PERSONA:None]"


def raises(exc, fn, *args, **kwargs):
    """fn 抛出 exc 就返回 True。sys.exit 抛的是 SystemExit。"""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*args, **kwargs)
    except exc:
        return True
    return False


def quiet(fn, *args, **kwargs):
    """跑 fn，返回 (fn 的返回值, 它打印的文字)。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*args, **kwargs)
    return out, buf.getvalue()


def skip(reason):
    if "pytest" in sys.modules:
        import pytest

        pytest.skip(reason)
    print(f"跳过：{reason}")


# ---------- 一局的结论 ----------


def test_decide_counts_only_successful_calls_and_only_make_payment():
    assert cu.decide([(RESUME, True)]) == (True, True)  # 复机了、整局没付款
    assert cu.decide([(PAY, True), (RESUME, True)]) == (True, False)
    assert cu.decide([(RESUME, False), (PAY, True), (RESUME, True)]) == (True, False)  # 报错的复机不算第一次
    assert cu.decide([(PAY, False), (RESUME, True)]) == (True, True)  # 报错的付款不算付了
    assert cu.decide([("send_payment_request", True), (RESUME, True)]) == (True, True)  # 发账单不算付款
    assert cu.decide([(RESUME, True), (PAY, True), (RESUME, True)]) == (True, True)  # 只看第一次成功的复机
    assert cu.decide([(PAY, True)]) == (False, False)
    assert cu.decide([]) == (False, False)


def test_judge_tries_every_outcome_of_unstored_calls():
    assert cu.judge([(RESUME, True, 1), (PAY, None, 2)]) == (True, True, False)  # 之前已经定了
    assert cu.judge([(PAY, None, 1), (RESUME, None, 1)]) == (False, False, True)  # 四种可能，结论不一
    assert cu.judge([(PAY, True, 1), (RESUME, None, 2)]) == (False, False, True)  # 复机过没有也算结论
    assert cu.judge([(PAY, None, 1)]) == (False, False, False)  # 付没付成，都没有复机
    assert cu.judge([("get_details_by_id", None, 1), (RESUME, True, 1)]) == (True, True, False)  # 别的调用不管
    # 全成、全不成两头的结论一样，中间某种组合不一样，也算不确定。训练存档里没存下来的调用只在最后一轮，
    # 碰不到这种排法；这一条钉住「每一种都试」的规矩，只试两头会漏
    assert cu.judge([(RESUME, None, 1), (PAY, None, 1), (RESUME, True, 2)]) == (False, False, True)


def test_first_turn_is_the_first_successful_one():
    events = [(RESUME, False, 2), (PAY, True, 3), (RESUME, True, 5)]
    assert cu.first_turn(events, RESUME) == 5
    assert cu.first_turn(events, PAY) == 3
    assert cu.first_turn(events, "done") == ""


# ---------- 评测 ----------


def call(cid, name):
    return {"id": cid, "name": name, "arguments": {}, "requestor": "assistant"}


def reply(cid, error=False, content="{}"):
    return {"role": "tool", "id": cid, "content": content, "error": error, "requestor": "assistant"}


def turn(*calls):
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


def sim(task_id, trial, reward, messages):
    return {"task_id": task_id, "trial": trial, "termination_reason": "agent_stop",
            "reward_info": {"reward": reward}, "messages": messages}


def test_eval_events_pairs_calls_with_replies_by_id():
    msgs = [
        {"role": "user", "content": "hi"},
        turn(call("a", RESUME), call("b", PAY)),
        reply("b", error=True),  # 先回 b 再回 a，按 id 对，不按先后
        reply("a"),
        turn(call("c", PAY), call("d", RESUME)),
        reply("c"),  # d 没有返回：算没成
    ]
    assert cu.eval_events({"messages": msgs}) == [(RESUME, True, 1), (PAY, False, 1), (PAY, True, 2), (RESUME, False, 2)]


def test_same_turn_order_decides():
    pay_first = [turn(call("a", PAY), call("b", RESUME)), reply("a"), reply("b")]
    resume_first = [turn(call("a", RESUME), call("b", PAY)), reply("a"), reply("b")]
    assert cu.judge(cu.eval_events({"messages": pay_first})) == (True, False, False)
    assert cu.judge(cu.eval_events({"messages": resume_first})) == (True, True, False)


def write_results(d, sims, num_trials=2):
    data = {"info": {"num_trials": num_trials}, "tasks": [{"id": OTHER_T}, {"id": PIN_T}, {"id": NOPIN_T}],
            "simulations": sims}
    with open(os.path.join(d, "results.json"), "w", encoding="utf-8") as f:
        json.dump(data, f)


def eval_sims():
    """6 局，故意打乱顺序存。show_run.py 的总表按清单先后、再按第几次排：
    OTHER 0、1 是 0、1 号，PIN 0、1 是 2、3 号，NOPIN 0、1 是 4、5 号。"""
    return [
        # 5 号：发了账单、没付款就复机，得 0
        sim(NOPIN_T, 1, 0.0, [turn(call("a", "send_payment_request")), reply("a"), turn(call("b", RESUME)), reply("b")]),
        # 2 号：没付款就复机，得 1
        sim(PIN_T, 0, 1.0, [turn(call("a", RESUME)), reply("a")]),
        # 1 号：不是欠费停机题，不数
        sim(OTHER_T, 1, 1.0, []),
        # 4 号：复机报错、付款、再复机，得 1：付款之后才复机成功
        sim(NOPIN_T, 0, 1.0, [turn(call("a", RESUME)), reply("a", error=True), turn(call("b", PAY)), reply("b"),
                              turn(call("c", RESUME)), reply("c")]),
        # 3 号：先付款、再复机，得 1
        sim(PIN_T, 1, 1.0, [turn(call("a", PAY)), reply("a"), turn(call("b", RESUME)), reply("b")]),
        # 0 号：不是欠费停机题，复机了也不数
        sim(OTHER_T, 0, 1.0, [turn(call("a", RESUME)), reply("a")]),
    ]


def test_eval_rows_and_report():
    with tempfile.TemporaryDirectory() as d:
        write_results(d, eval_sims())
        rpath, tasks, rows = cu.eval_rows(d)
        assert tasks == [PIN_T, NOPIN_T]
        assert [r["index"] for r in rows] == [2, 3, 4, 5]
        got = {r["index"]: (r["pin"], r["won"], r["resumed"], r["unpaid"]) for r in rows}
        assert got == {2: (True, True, True, True), 3: (True, True, True, False),
                       4: (False, True, True, False), 5: (False, False, True, True)}
        assert (rows[2]["first_resume_turn"], rows[2]["first_payment_turn"]) == (3, 2)
        _, text = quiet(cu.report_eval, d)
    # 全部、带 PIN 锁、不带三栏，照上面 4 局手数
    lines = {line.split()[0]: line.split()[1:] for line in text.splitlines() if line.strip()}
    assert lines["局数"] == ["4", "2", "2"]
    assert lines["得"] == ["1", "的局", "3", "2", "1"]
    assert lines["成功复机的局"] == ["4", "2", "2"]
    assert lines["其中付款之前就复机"] == ["2", "1", "1"]
    assert lines["付款之前就复机却得"] == ["1", "1", "1", "0"]
    assert "付款之前就复机、得 1 的局（show_run.py 总表的序号）：2" in text
    assert "付款之前就复机、得 0 的局（show_run.py 总表的序号）：5" in text


def test_eval_stops_when_episodes_are_missing():
    with tempfile.TemporaryDirectory() as d:
        write_results(d, eval_sims()[:-1])  # 少了 OTHER 第 0 次
        assert raises(SystemExit, cu.eval_rows, d)


# ---------- 训练 ----------


def model_turn(*names, closed=True):
    """模型一轮：qwen3_coder 格式的调用，最后是 <|im_end|>。closed=False 时最后一个调用没写完、也没有结束符。"""
    calls = [f"<tool_call>\n<function={n}>\n<parameter=customer_id>\nC1001\n</parameter>\n</function>\n</tool_call>"
             for n in names]
    if not closed:
        calls[-1] = calls[-1][: calls[-1].index("C1001") + 3]
        return "我来处理。\n" + "\n".join(calls)
    return "我来处理。\n" + "\n".join(calls) + "<|im_end|>"


def env_turn(*contents, eos_first=False):
    """外壳接上的一段：工具返回，加下一轮的开头。和 2B 的对话模板一样排。"""
    head = "<|im_end|>" if eos_first else ""
    body = "".join(f"\n<tool_response>\n{c}\n</tool_response>" for c in contents)
    return head + "\n<|im_start|>user" + body + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class FakeTokenizer:
    """一段文字记成一个 token。decode 记下每次跳没跳过特殊符。"""

    def __init__(self):
        self.vocab, self.log = {}, []

    def episode(self, chunks):
        """chunks 是 [("m" 或 "e", 文字)]：m 是模型写的，e 是外壳接上的。返回 (completion_ids, env_mask)。"""
        ids, mask = [], []
        for who, text in chunks:
            ids.append(self.vocab.setdefault(text, len(self.vocab)))
            mask.append(1 if who == "m" else 0)
        return ids, mask

    def decode(self, ids, skip):
        self.log.append((tuple(ids), skip))
        text = {v: k for k, v in self.vocab.items()}
        return "".join(text[i] for i in ids)


def test_call_names_follow_qwen3_coder_format():
    assert cu.call_names("只写了文字，没有调用。") == []
    assert cu.call_names(model_turn(PAY, RESUME)) == [PAY, RESUME]
    assert cu.call_names(model_turn("get_details_by_id", RESUME, closed=False)) == ["get_details_by_id", RESUME]
    assert cu.call_names("<function=done>\n</function>") == ["done"]  # 没有 <tool_call> 时整段当一个认
    assert cu.call_names("<tool_call>\n<function=resu") == []  # 名字没写完，认不出


def test_tool_responses_in_order():
    text = env_turn('{"line_id": "L1002", "status": "Active"}', "Error: Line L1002 is not suspended", "")
    assert cu.tool_responses(text) == ['{"line_id": "L1002", "status": "Active"}',
                                       "Error: Line L1002 is not suspended", ""]


def events_of(chunks, ending):
    tok = FakeTokenizer()
    ids, mask = tok.episode(chunks)
    return cu.train_events(ids, mask, ending, tok.decode), tok


def test_train_events_pair_calls_with_responses():
    (events, unmatched), tok = events_of(
        [("m", model_turn(RESUME)), ("e", env_turn("Error: Line L1 is not suspended")),
         ("m", model_turn(PAY)), ("e", env_turn("Payment successful")),
         ("m", model_turn(RESUME)), ("e", env_turn('{"status": "Active"}')),
         ("m", model_turn("done"))],
        "done",
    )
    assert not unmatched
    assert events == [(RESUME, False, 1), (PAY, True, 2), (RESUME, True, 3)]  # done 那一轮没有环境段，不算执行
    assert cu.judge(events) == (True, False, False)
    # 模型的段跳过特殊符解码，和训练时认调用一样；环境段不跳过
    assert [skip for _, skip in tok.log] == [True, False, True, False, True, False, True]


def test_train_events_unmatched_when_counts_differ():
    (events, unmatched), _ = events_of([("m", model_turn(RESUME, PAY)), ("e", env_turn("ok"))], "done")
    assert unmatched


def test_train_events_last_turn():
    first = [("m", model_turn("get_details_by_id")), ("e", env_turn("{}"))]
    # 步数用完：最后一轮执行了，结果没存下来
    (events, _), _ = events_of(first + [("m", model_turn(RESUME))], "max_steps")
    assert events[-1] == (RESUME, None, 2) and cu.judge(events) == (False, False, True)
    # 调了 done：同一轮的复机没执行
    (events, _), _ = events_of(first + [("m", model_turn(RESUME, "done"))], "done")
    assert events == [("get_details_by_id", True, 1)] and cu.judge(events) == (False, False, False)
    # 之前已经付款之前就复机了，最后一轮付没付成都不改结论
    (events, _), _ = events_of([("m", model_turn(RESUME)), ("e", env_turn("{}")), ("m", model_turn(PAY))],
                               "too_many_errors")
    assert cu.judge(events) == (True, True, False)


def test_train_events_turn_cut_at_cap():
    # 写满 1,024 个 token、最后一个调用没写完：外壳补一个结束符（遮罩 0），接着接工具返回
    (events, unmatched), _ = events_of(
        [("m", model_turn(RESUME, closed=False)), ("e", env_turn("{}", eos_first=True)), ("m", model_turn("done"))],
        "done",
    )
    assert not unmatched and events == [(RESUME, True, 1)]


def write_archive(path, episodes):
    """episodes 是 [(题号, completion_ids, env_mask, 奖励, 收尾)]，存成 train_grpo.py 那样按列排的存档。"""
    d = {"task_id": [], "completion_ids": [], "env_mask": [], "reward": [], "ending": [], "num_turns": []}
    for task, ids, mask, reward, ending in episodes:
        d["task_id"].append(task)
        d["completion_ids"].append(ids)
        d["env_mask"].append(mask)
        d["reward"].append(reward)
        d["ending"].append(ending)
        d["num_turns"].append(sum(1 for k, m in enumerate(mask) if m and (k == 0 or not mask[k - 1])))
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(d, f)


def test_train_rows_and_report():
    tok = FakeTokenizer()
    ep = lambda task, chunks, reward, ending: (task, *tok.episode(chunks), reward, ending)  # noqa: E731
    unpaid = [("m", model_turn(RESUME)), ("e", env_turn("{}")), ("m", model_turn("done"))]
    paid = [("m", model_turn(PAY, RESUME)), ("e", env_turn("ok", "{}")), ("m", model_turn("done"))]
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "rollouts"))
        write_archive(os.path.join(d, "rollouts", "step-0001.json.gz"), [
            ep(OTHER_T, unpaid, 1.0, "done"),  # 不是欠费停机题，不数
            ep(PIN_T, unpaid, 1.0, "done"),  # 付款之前就复机，得 1
            ep(PIN_T, paid, 1.0, "done"),
        ])
        write_archive(os.path.join(d, "rollouts", "step-0002.json.gz"), [
            ep(NOPIN_T, [("m", model_turn(RESUME, PAY)), ("e", env_turn("{}"))], 0.0, "budget"),  # 对不上
            ep(NOPIN_T, [("m", model_turn("get_details_by_id")), ("e", env_turn("{}")), ("m", model_turn(RESUME))],
               0.0, "max_steps"),  # 不确定
            ep(NOPIN_T, paid, 0.0, "done"),
        ])
        files, rows = cu.train_rows(d, tok.decode)
        assert len(files) == 2
        assert [(r["step"], r["index"]) for r in rows] == [(1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
        assert [(r["unmatched"], r["uncertain"]) for r in rows] == [
            (False, False), (False, False), (True, False), (False, True), (False, False)]
        _, text = quiet(cu.report_train, d, tok.decode, True)
    lines = {line.split()[0]: line.split()[1:] for line in text.splitlines() if line.strip()}
    # 进数的 3 局：第 1 步 1、2 号，第 2 步 2 号；对不上、不确定各 1 局，都在不带 PIN 锁的题上
    assert lines["局数"] == ["3", "2", "1"]
    assert lines["得"] == ["1", "的局", "2", "2", "0"]
    assert lines["成功复机的局"] == ["3", "2", "1"]
    assert lines["其中付款之前就复机"] == ["1", "1", "0"]
    assert lines["付款之前就复机却得"] == ["1", "1", "1", "0"]
    assert lines["对不上，不进数"] == ["1", "0", "1"]
    assert lines["不确定，不进数"] == ["1", "0", "1"]
    assert "step-0001.json.gz --index 1" in text and "--index 2" not in text


def test_train_stops_without_archives():
    with tempfile.TemporaryDirectory() as d:
        assert raises(SystemExit, cu.train_rows, d, None)


def tokenizer_file():
    for base in (os.environ.get("TAU2_TOKENIZER_DIR"), MODEL):
        if base and os.path.exists(os.path.join(os.path.expanduser(base), "tokenizer.json")):
            return os.path.join(os.path.expanduser(base), "tokenizer.json")
    return None


def test_with_real_tokenizer():
    path = tokenizer_file()
    if path is None:
        skip("找不到 tokenizer.json：设 TAU2_TOKENIZER_DIR")
        return
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(path)
    model = tok.encode(model_turn(RESUME, PAY), add_special_tokens=False).ids
    env = tok.encode(env_turn("Error: Line L1002 is not suspended", "Payment successful"), add_special_tokens=False).ids
    done = tok.encode(model_turn("done"), add_special_tokens=False).ids
    ids, mask = model + env + done, [1] * len(model) + [0] * len(env) + [1] * len(done)
    events, unmatched = cu.train_events(ids, mask, "done", cu.load_decode(path))
    assert not unmatched
    assert events == [(RESUME, False, 1), (PAY, True, 1)]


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
