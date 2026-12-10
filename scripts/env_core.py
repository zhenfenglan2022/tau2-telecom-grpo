from time import perf_counter
from uuid import uuid4

from tau2.agent.llm_agent import LLMSoloAgent
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.evaluator.evaluator import evaluate_simulation
from tau2.utils.utils import get_now


class EpisodeCore:
    """管理一道 telecom 题的一次尝试（一局），不负责生成模型回复。"""

    def __init__(self, kit):
        """
        :param kit: tau2_bridge.task_kit(task) 返回的题包；同题各局可以共用
        """
        self.kit = kit
        self.env = None
        self.termination_reason: TerminationReason | None = None
        self.end_time: str | None = None
        self.duration: float | None = None

    @property
    def done(self) -> bool:
        """这一局是否已经结束。"""
        return self.termination_reason is not None

    def reset(self) -> None:
        """新建独立环境，摆到题目指定的开局，并清空上一局的轨迹和计数。"""
        initial = self.kit.task.initial_state
        if initial is not None and initial.message_history:
            raise ValueError(f"当前 EpisodeCore 不支持带开局消息历史的题：{self.kit.task.id}")

        env = self.kit.new_environment()
        initial = self.kit.task.initial_state
        env.set_state(
            initialization_data=initial.initialization_data if initial is not None else None,
            initialization_actions=initial.initialization_actions if initial is not None else None,
            message_history=[],  # 本项目的 telecom 题没有开局前的消息
        )
        env.sync_tools()

        self.env = env
        self.messages = []
        self.step_count = 0
        self.num_errors = 0
        self.termination_reason = None
        self.end_time = None
        self.duration = None
        self.start_time = get_now()
        self.start_perf = perf_counter()
        self._reward = None

    def step(self, calls: list[dict]) -> list[ToolMessage]:
        """
        执行模型这一轮写的调用。空调用或同轮含 done 时，整轮都不执行。
        :param calls: 调用列表，每项包含 id、name、arguments
        :return: 本轮实际执行的工具返回，顺序与调用一致；没有执行任何调用时返回 []
        """
        if self.env is None:
            raise RuntimeError("还没 reset，不能 step")
        if self.done:
            raise RuntimeError("这一局已经结束，不能再 step")

        first_turn = not self.messages
        stop = not calls or any(c["name"] == LLMSoloAgent.STOP_FUNCTION_NAME for c in calls)

        if stop:
            # 判分要重放 tau2 留下的轨迹，而不是重放被 done 取消的调用。
            message = AssistantMessage(
                role="assistant", content=LLMSoloAgent.STOP_TOKEN, tool_calls=None
            )
            tool_calls = []
        else:
            tool_calls = [
                ToolCall(id=c["id"], name=c["name"], arguments=c["arguments"])
                for c in calls
            ]
            message = AssistantMessage(role="assistant", content=None, tool_calls=tool_calls)

        self.messages.append(message)
        if not first_turn:
            # 首条模型消息属于 initialize；后续模型消息各算一个编排步。
            self.step_count += 1

        results = []
        if stop:
            self.termination_reason = TerminationReason.AGENT_STOP
        else:
            for tool_call in tool_calls:
                result = self.env.get_response(tool_call)
                results.append(result)
                if result.error:
                    self.num_errors += 1

            self.messages.extend(results)
            # 一整批调用只占一个环境步，不是每个调用一步。
            self.step_count += 1
            self.env.sync_tools()

        # tau2 在一个编排步结束后才查上限，不在同一批调用中途截断。
        # 首轮直接停止属于 initialize，没有进入编排器的 step 循环。
        if not (first_turn and stop):
            if self.num_errors >= self.kit.max_errors:
                self.termination_reason = TerminationReason.TOO_MANY_ERRORS
            elif self.step_count >= self.kit.max_steps:
                self.termination_reason = TerminationReason.MAX_STEPS

        if self.done:
            self.end_time = get_now()
            self.duration = perf_counter() - self.start_perf

        return results

    def reward(self) -> float:
        """
        把结束的轨迹交给 tau2 判分。同一局重复查询时，不重复重放。
        :return: tau2 给这一局的奖励
        """
        reason = self.termination_reason
        if reason is None:
            raise RuntimeError("这一局还没结束，不能取奖励")

        if self._reward is None:
            end_time = self.end_time
            duration = self.duration
            if end_time is None or duration is None:
                raise RuntimeError("这一局已结束，但缺少结束时间或耗时")

            for i, message in enumerate(self.messages):
                message.turn_idx = i

            simulation = SimulationRun(
                id=str(uuid4()),
                task_id=self.kit.task.id,
                start_time=self.start_time,
                end_time=end_time,
                duration=duration,
                termination_reason=reason,
                messages=self.messages,
            )
            result = evaluate_simulation(
                simulation=simulation,
                task=self.kit.task,
                **self.kit.eval_kwargs,
            )
            self._reward = float(result.reward)

        return self._reward
