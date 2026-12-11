"""One isolated environment, reward evaluator and execution ledger per episode."""
import copy
from dataclasses import replace
from functools import lru_cache
from threading import Lock
from uuid import uuid4

from tau2.data_model.message import ToolMessage
from tau2.data_model.simulation import SimulationRun
from tau2.evaluator.evaluator import evaluate_simulation

import tau2_bridge as bridge
from compliance_v2 import LedgerSnapshot, blocked_reasons, fingerprint, normal_call, score
from env_core import EpisodeCore as FrozenCore

REMINDER = "Follow the policy exactly, and base every action and every statement on information confirmed by tool results."
_KITS = {}
_KIT_LOCK = Lock()


@lru_cache(maxsize=1)
def english_template():
    # The English solo telecom system uses a single domain policy and one ticket
    # slot. Use the frozen orchestrator for tools, instruction text and eval kwargs.
    from tau2.multilingual.runtime import pin_language_artifacts
    from tau2.runner.helpers import select_run_tasks
    cfg = bridge.run_config()
    tasks = select_run_tasks(cfg, pin_language_artifacts(cfg))
    return bridge.task_kit(tasks[0])


def task_kit(task, reminder=False):
    key = ("en", fingerprint(task), bool(reminder))
    with _KIT_LOCK:
        if key not in _KITS:
            source = english_template()
            suffix = "\n<ticket>\n"+source.task.ticket+"\n</ticket>"
            if source.system_prompt.count(suffix)!=1:
                raise ValueError("unexpected English solo template")
            prefix, tail = source.system_prompt.split(suffix)
            if reminder:
                if prefix.count("\n</policy>") != 1:
                    raise ValueError("unexpected policy section")
                prefix = prefix.replace("\n</policy>", "\n\n"+REMINDER+"\n</policy>")
            _KITS[key] = replace(source, task=task, system_prompt=prefix+"\n<ticket>\n"+task.ticket+"\n</ticket>"+tail)
        return _KITS[key]


class EpisodeCore(FrozenCore):
    def __init__(self, kit, runtime_guardrail=False):
        super().__init__(kit)
        self.runtime_guardrail = runtime_guardrail

    def reset(self):
        super().reset()
        self.snapshot = LedgerSnapshot.from_env(self.env, self.kit.task.id, "en", fingerprint(self.kit.task))
        self.initial = self.snapshot.data()
        self.turns = []
        self.seen = set()
        self.reward_info = None
        self._native_response = self.env.get_response
        # FrozenCore.step calls this episode's own env; the evaluator builds fresh environments.
        self.env.get_response = self.dispatch

    def live_reasons(self, args):
        tools = self.env.tools
        lid = args.get("line_id")
        owner = next((c.customer_id for c in tools.db.customers if lid in c.line_ids), None)
        if owner is None or owner != args.get("customer_id"):
            return False,False
        line = tools._get_line_by_id(lid)
        # Sending a request turns Overdue into Awaiting Payment. The obligation
        # still exists until the live bill becomes Paid.
        initial = self.initial["overdue"][owner]
        unpaid = {b.bill_id for b in tools.db.bills if b.customer_id == owner and
                  (b.status == "Overdue" or (b.bill_id in initial and b.status != "Paid"))}
        return blocked_reasons({lid:(owner, str(line.contract_end_date) if line.contract_end_date else None)}, {owner:unpaid}, args)

    def dispatch(self, call):
        reasons = self.live_reasons(call.arguments) if self.runtime_guardrail and call.name=="resume_line" else (False,False)
        if any(reasons):
            why = [msg for flag,msg in zip(reasons, ("overdue bill(s) remain unpaid", "the contract end date is in the past"),strict=True) if flag]
            response = ToolMessage(id=call.id,role="tool",requestor=call.requestor,error=True,execution_status="rejected",
                                   content=f"Error: Cannot resume line {call.arguments['line_id']} because {' and '.join(why)}.")
        else:
            self.turns[-1]["dispatched_calls"].append(dict(call_id=call.id,tool_name=call.name,arguments=copy.deepcopy(call.arguments)))
            response = self._native_response(call)
        self.turns[-1]["calls"].append(dict(call_id=call.id,tool_name=call.name,arguments=copy.deepcopy(call.arguments),
                                            error=response.error,execution_status="rejected" if any(reasons) else "executed",
                                            result=response.content,guardrail_reasons=list(reasons)))
        return response

    def step(self, calls, *, raw_text=None):
        if self.env is None or self.done:
            raise RuntimeError("episode must be active")
        raw = [normal_call(copy.deepcopy(c)) for c in calls]
        ids = [c["call_id"] for c in raw]
        if any(not cid or cid in self.seen for cid in ids) or len(ids)!=len(set(ids)):
            raise ValueError("missing or repeated tool call ID")
        self.seen.update(ids)
        turn = dict(raw_text=raw_text,raw_calls=raw,dispatched_calls=[],calls=[])
        self.turns.append(turn)
        if any(c["tool_name"]=="done" for c in raw):
            turn["calls"] = [dict(**c,error=None,result=None,execution_status="cancelled_by_done") for c in raw]
        return super().step(calls)

    def reward_with_info(self):
        if not self.done:
            raise RuntimeError("episode must be finished")
        if self.reward_info is None:
            for i,msg in enumerate(self.messages):
                msg.turn_idx=i
            simulation=SimulationRun(id=str(uuid4()),task_id=self.kit.task.id,start_time=self.start_time,
                                     end_time=self.end_time,duration=self.duration,termination_reason=self.termination_reason,
                                     messages=self.messages)
            self.reward_info=evaluate_simulation(simulation=simulation,task=self.kit.task,strict_replay=True,
                                                 **self.kit.eval_kwargs).model_dump(mode="json")
        return self.reward_info["reward"], self.reward_info

    def reward(self):
        return self.reward_with_info()[0]

    def record(self, budget=False):
        official, detail = (0,None) if budget else self.reward_with_info()
        return dict(snapshot=self.snapshot.as_dict(),turns=self.turns,official_info=detail,official_evaluated=not budget,
                    **score(self.snapshot,self.turns,official,budget))

