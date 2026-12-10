import argparse
import gzip
import json
from collections.abc import Iterator
from pathlib import Path

from tokenizers import Tokenizer


_MODEL = (
    Path.home()
    / "ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots"
    / "15852e8c16360a2fea060d615a32b45270f8a8fc"
)
_FIELDS = ("prompt_ids", "completion_ids", "env_mask", "logprobs", "ending")
_TURN_LIMIT = 1024
# 模型一轮可以停在这两个 token 上：模型仓没有 generation_config.json，vLLM 用 config.json 里的
# text_config.eos_token_id（<|endoftext|>）补一份，再并上分词器的结束符 <|im_end|>；TRL 认的结束符也是这两个。
# 外壳补的结束符和工具模板的边界只用 <|im_end|>。
_STOPS = ("<|im_end|>", "<|endoftext|>")
_AFTER_END = "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_TOOL_OPEN = "\n<|im_start|>user\n<tool_response>\n"
_TOOL_CLOSE = "\n</tool_response>"


def segments(mask: list[int]) -> Iterator[tuple[int, int, int]]:
    """按连续相同的遮罩值切段，给出 (起点, 终点, 值)，区间左闭右开。"""
    start = 0
    for stop in range(1, len(mask) + 1):
        if stop == len(mask) or mask[stop] != mask[start]:
            yield start, stop, mask[start]
            start = stop


def first_stop(ids: list[int], stops: dict[int, str], start: int) -> int:
    """从 start 起第一个停止符的位置；找不到就抛 ValueError，和 list.index 一样。"""
    for pos in range(start, len(ids)):
        if ids[pos] in stops:
            return pos
    raise ValueError


def preview(tokenizer: Tokenizer, ids: list[int], mask: list[int]) -> None:
    """显示第 0 局前四段的实际边界，保留特殊 token 和换行。"""
    for index, (start, stop, bit) in enumerate(segments(mask)):
        if index == 4:
            break
        text = tokenizer.decode(ids[start:stop], skip_special_tokens=False)
        print(f"第 {index} 段 mask={bit} [{start}, {stop})")
        print(f"  开头 {text[:60]!r}")
        print(f"  结尾 {text[-60:]!r}")


def expected_segments(
    tokenizer: Tokenizer,
    ids: list[int],
    ending: str,
    eos: int,
    after_end: list[int],
    stops: dict[int, str],
) -> Iterator[tuple[int, int, int]]:
    """
    只根据 token 和收尾方式还原每一段的归属，不读实际遮罩。
    模型一轮停在 stops 里任何一个上都算写完；外壳补的结束符和工具段的边界只认 eos。
    :return: (起点, 终点, 应有的遮罩值)；轨迹本身不合规时抛出 ValueError
    """
    size = len(ids)
    if not ids and ending != "budget":
        raise ValueError("completion_ids[0:0] 为空，却不是开局预算不足")

    start = 0
    while start < size:
        try:
            model_end = first_stop(ids, stops, start)
        except ValueError:
            # 写满而没有结束符时，rollout 不再接工具返回。
            # 写满又解析出调用、执行完这一局就结束的，收尾是 done 或 too_many_errors。
            if size - start != _TURN_LIMIT or ending not in {
                "length", "max_steps", "infrastructure_error", "done", "too_many_errors",
            }:
                raise ValueError(
                    f"completion_ids[{start}:{size}] 模型轮没有结束符，"
                    f"长度为 {size - start}，ending={ending!r}"
                )
            yield start, size, 1
            return

        stop = model_end + 1
        before_eos = model_end - start  # 不含结束符的 token 数

        if before_eos == _TURN_LIMIT and stop < size and ids[model_end] == eos:
            # 模型已写满，EOS 是外壳补的；后面必须能验出完整工具段。
            yield start, model_end, 1
            yield model_end, stop, 0
        elif stop - start <= _TURN_LIMIT:
            # 普通轮：EOS 是模型自己写的，也占一个生成名额。
            yield start, stop, 1
        else:
            raise ValueError(f"completion_ids[{start}:{stop}] 模型一轮超过 {_TURN_LIMIT} 个 token")

        if stop == size:
            if ending == "budget":
                raise ValueError(f"completion_ids[{model_end}:{stop}] budget 局不应停在模型结束符")
            if ending == "length":
                raise ValueError(f"completion_ids[{model_end}:{stop}] length 局末轮却有结束符")
            return

        # 一个工具消息组只包一层 user。组内可以有多个 tool_response，
        # 因此不能遇到第一个 </tool_response> 就断定工具段结束。
        search_from = stop
        while True:
            try:
                tool_end = ids.index(eos, search_from)
            except ValueError:
                raise ValueError(
                    f"completion_ids[{stop}:{size}] 找不到工具消息的完整结束边界"
                ) from None

            tool_text = tokenizer.decode(ids[stop:tool_end], skip_special_tokens=False)
            if not tool_text.startswith(_TOOL_OPEN):
                raise ValueError(f"completion_ids[{stop}:{tool_end}] 工具消息开头不合模板")

            marker_start = tool_end + 1
            next_start = marker_start + len(after_end)
            has_close = tool_text.endswith(_TOOL_CLOSE)
            has_marker = ids[marker_start:next_start] == after_end

            if has_close and has_marker:
                break
            if has_close:
                raise ValueError(
                    f"completion_ids[{marker_start}:{min(next_start, size)}] "
                    "工具消息后缺少完整的下一轮标记"
                )
            if has_marker:
                raise ValueError(
                    f"completion_ids[{stop}:{tool_end}] 工具消息缺少 </tool_response> 结尾"
                )

            # 两边都不是模板边界：这个 EOS 可能只是工具正文的内容。
            search_from = marker_start

        yield stop, next_start, 0
        if next_start == size and ending != "budget":
            raise ValueError(
                f"completion_ids[{stop}:{next_start}] 以工具段收尾，但 ending={ending!r}"
            )
        start = next_start


def check_episode(
    tokenizer: Tokenizer,
    prompt: list[int],
    ids: list[int],
    mask: list[int],
    logprobs: list[float | None],
    ending: str,
    eos: int,
    after_end: list[int],
    stops: dict[int, str],
) -> tuple[list[str], list[str], int]:
    """核对一局。位置从 0 数；结构不可靠时，不继续按错误的位置对齐。
    :return: (遮罩错, 告警, mask=1 且 log 概率恰好为 0.0 的位置数)。
             告警是模型停在 eos 以外的停止符上的轮，遮罩没错，单列
    """
    errors = []
    odd_stops = []
    if prompt[-len(after_end):] != after_end:
        start = max(0, len(prompt) - len(after_end))
        errors.append(f"prompt_ids[{start}:{len(prompt)}] 开局提示未以完整轮次标记结尾")

    lengths = (len(ids), len(mask), len(logprobs))
    if len(set(lengths)) != 1:
        errors.append(
            f"位置 {min(lengths)} 起无法对齐：completion_ids、env_mask、logprobs "
            f"长度分别为 {lengths}"
        )
        return errors, odd_stops, 0

    for pos, bit in enumerate(mask):
        if type(bit) is not int or bit not in (0, 1):
            errors.append(f"completion_ids[{pos}:{pos + 1}] 遮罩不是整数 0 或 1：{bit!r}")
    if any(type(bit) is not int or bit not in (0, 1) for bit in mask):
        return errors, odd_stops, 0

    model_zero = 0
    for pos, (bit, prob) in enumerate(zip(mask, logprobs)):
        where = f"completion_ids[{pos}:{pos + 1}]"
        if prob is None:
            errors.append(f"{where} log 概率为 null，不能核对")
        elif bit == 0 and prob != 0.0:
            errors.append(f"{where} mask=0，但 log 概率为 {prob!r}")
        elif bit == 1 and prob == 0.0:
            model_zero += 1
        elif bit == 1 and not prob <= 0.0:
            errors.append(f"{where} mask=1，但 log 概率不是非正数：{prob!r}")

    try:
        for start, stop, expected in expected_segments(tokenizer, ids, ending, eos, after_end, stops):
            if expected and ids[stop - 1] != eos and ids[stop - 1] in stops:
                odd_stops.append(
                    f"completion_ids[{stop - 1}:{stop}] 模型这一轮停在 {stops[ids[stop - 1]]} 上，不是 <|im_end|>"
                )
            for lo, hi, actual in segments(mask[start:stop]):
                if actual != expected:
                    owner = "模型回复（含结束符）" if expected else "工具返回和模板标记"
                    errors.append(
                        f"completion_ids[{start + lo}:{start + hi}] 属于{owner}，"
                        f"应为 {expected}，实际为 {actual}"
                    )
    except ValueError as error:
        errors.append(str(error))

    return errors, odd_stops, model_zero


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="要核对的采样 JSON 文件；训练存的 .json.gz 也行")
    parser.add_argument("--preview", action="store_true", help="额外显示第 0 局前四段")
    parser.add_argument(
        "--tokenizer", type=Path, default=_MODEL / "tokenizer.json",
        help="tokenizer.json 或它所在的目录，默认用机器上模型快照里的",
    )
    args = parser.parse_args()

    tokenizer_path = args.tokenizer.expanduser()
    if tokenizer_path.is_dir():
        tokenizer_path = tokenizer_path / "tokenizer.json"
    if not tokenizer_path.is_file():
        parser.error(f"找不到分词器 {tokenizer_path}，用 --tokenizer 指过去")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    stops = {}  # 模型一轮可以停在哪些 token 上：编号 → 名字
    for name in _STOPS:
        token = tokenizer.token_to_id(name)
        if token is None:
            parser.error(f"分词器里找不到 {name}")
        stops[token] = name
    eos = tokenizer.token_to_id("<|im_end|>")
    after_end = tokenizer.encode(_AFTER_END, add_special_tokens=False).ids

    sample = args.sample.expanduser()
    opener = gzip.open if sample.suffix == ".gz" else open
    with opener(sample, "rt", encoding="utf-8") as source:
        data = json.load(source)

    missing = [name for name in _FIELDS if name not in data]
    if missing:
        parser.error(f"采样文件缺字段：{', '.join(missing)}")
    counts = {name: len(data[name]) for name in _FIELDS}
    if len(set(counts.values())) != 1:
        parser.error(f"各字段的局数不一致：{counts}")

    total = counts["completion_ids"]
    bad = 0
    odd_total = 0
    model_zero_total = 0
    for index in range(total):
        prompt, ids, mask, logprobs, ending = (data[name][index] for name in _FIELDS)
        if args.preview and index == 0 and len(ids) == len(mask):
            preview(tokenizer, ids, mask)

        errors, odd_stops, model_zero = check_episode(
            tokenizer, prompt, ids, mask, logprobs, ending, eos, after_end, stops
        )
        model_zero_total += model_zero
        if errors:
            bad += 1
            for error in errors:
                print(f"第 {index} 局：{error}")
        odd_total += len(odd_stops)
        for note in odd_stops:
            print(f"第 {index} 局（告警）：{note}")

    print(f"通过等长和二值检查的局中，mask=1 且 log 概率恰好为 0.0 的位置有 {model_zero_total} 个")
    if odd_total:
        print(
            f"另有 {odd_total} 轮模型停在 <|im_end|> 以外的停止符上，见上面的告警。遮罩没错，不算进下面有问题的局；"
            "但这种轮后面接着走的，下一轮的上文和评测时不一样：评测按模板把这一轮收成 <|im_end|>"
        )
    print(f"{total} 局里 {bad} 局有问题")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
