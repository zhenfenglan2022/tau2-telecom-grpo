#!/usr/bin/env python
"""冒烟检查：对本机 vLLM 服务发三次请求，再把整段对话按模型的模板渲染出来。

先照 scripts/reproduce_eval.sh 里的参数起好 vLLM 服务，再在项目根目录、tau2 环境里跑：
    python scripts/hello_tools.py 2>&1 | tee logs/hello_tools.txt
可选：多给一个零参数工具：
    python scripts/hello_tools.py --zero-arg 2>&1 | tee logs/hello_tools_zero_arg.txt
"""

import argparse
import json
import os
import sys

from openai import APIConnectionError, OpenAI

DEFAULT_MODEL_DIR = os.path.expanduser(
    "~/ai/cache/hf/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"
)

# OpenAI 格式的工具说明：名字、用途、参数的 JSON Schema。
LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "get_customer_by_phone",
        "description": "Finds a customer by their phone number.",
        "parameters": {
            "type": "object",
            "properties": {
                "phone_number": {"type": "string", "description": "The customer's phone number."},
            },
            "required": ["phone_number"],
        },
    },
}

# 可选：一个没有参数的工具。
STATUS_BAR_TOOL = {
    "type": "function",
    "function": {
        "name": "check_status_bar",
        "description": "Shows the icons currently visible in the phone's status bar.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

USER_MESSAGE = {"role": "user", "content": "My phone number is 555-123-2002. What is my customer ID?"}

# 第 3 次请求里，假装工具查到了这条记录。
TOOL_RESULT = {"customer_id": "C1001", "full_name": "John Smith"}


def header(n, title):
    print(f"\n===== {n}. {title} =====")


def show(response):
    """打印一次回复里后面几课要用到的字段。"""
    choice = response.choices[0]
    message = choice.message
    print(f"finish_reason  {choice.finish_reason}")
    print(f"content        {message.content!r}")
    if message.tool_calls:
        for call in message.tool_calls:
            arguments = call.function.arguments
            print(f"tool_call      id={call.id}  name={call.function.name}")
            print(f"  arguments    {arguments!r}，类型 {type(arguments).__name__}")
    else:
        print("tool_calls     无")
    usage = response.usage
    print(f"usage          提示 {usage.prompt_tokens} 个 token，生成 {usage.completion_tokens} 个")


def for_template(message):
    """把 assistant 消息里的工具参数从 JSON 字符串转成字典。

    OpenAI 接口规定 arguments 是 JSON 字符串；Qwen 的模板要用 |items 逐个取参数，只认字典。
    """
    if "tool_calls" not in message:
        return message
    calls = []
    for call in message["tool_calls"]:
        function = dict(call["function"], arguments=json.loads(call["function"]["arguments"]))
        calls.append(dict(call, function=function))
    return dict(message, tool_calls=calls)


def main():
    parser = argparse.ArgumentParser(description="冒烟检查：第一次工具调用")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--model", default="qwen3.5-2b", help="服务端 --served-model-name 的值")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="本地快照，渲染模板用")
    parser.add_argument("--zero-arg", action="store_true", help="可选：多给一个零参数工具")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")  # 本机服务不验密钥，随便填
    try:
        client.models.list()
    except APIConnectionError:
        print(f"连不上 {args.base_url}。先起好 vLLM 服务，再用 curl localhost:8000/v1/models 确认。")
        sys.exit(1)

    common = dict(model=args.model, temperature=0, max_tokens=256)

    header(1, "普通对话")
    r1 = client.chat.completions.create(
        messages=[{"role": "user", "content": "Introduce yourself in one sentence."}], **common
    )
    show(r1)

    header(2, "给一个工具")
    r2 = client.chat.completions.create(messages=[USER_MESSAGE], tools=[LOOKUP_TOOL], **common)
    show(r2)
    reply = r2.choices[0].message
    if not reply.tool_calls:
        print("没有结构化的 tool_calls，第 3 次没法接着发。")
        print("看上面 content 里有没有 <tool_call> 文字：有，就回 7.4 核对 --enable-auto-tool-choice 和 --tool-call-parser。")
        sys.exit(1)

    header(3, "把工具结果喂回去")
    # assistant 消息原样带着 tool_calls；每个调用配一条 tool 消息，tool_call_id 对上。
    assistant_message = {
        "role": "assistant",
        "content": reply.content or "",
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in reply.tool_calls
        ],
    }
    tool_messages = [
        {"role": "tool", "tool_call_id": call.id, "content": json.dumps(TOOL_RESULT)}
        for call in reply.tool_calls
    ]
    messages = [USER_MESSAGE, assistant_message, *tool_messages]
    r3 = client.chat.completions.create(messages=messages, tools=[LOOKUP_TOOL], **common)
    show(r3)

    header(4, "模型真正看到的整段文字")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    history = [USER_MESSAGE, for_template(assistant_message), *tool_messages]

    # 先核对：本地渲染出的第 3 次请求，token 数应和服务端记的提示 token 数一样。
    prompt = tokenizer.apply_chat_template(
        history, tools=[LOOKUP_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    n_local = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    n_server = r3.usage.prompt_tokens
    verdict = "一致" if n_local == n_server else "不一致，记下来，训练时拼接 token 要对照"
    print(f"第 3 次请求的提示：本地渲染 {n_local} 个 token，服务端 {n_server} 个，{verdict}")

    # 再把最终回复接上，渲染整段对话。
    final_message = {"role": "assistant", "content": r3.choices[0].message.content or ""}
    full_text = tokenizer.apply_chat_template(
        history + [final_message], tools=[LOOKUP_TOOL], tokenize=False, enable_thinking=False
    )
    print("----- 渲染开始 -----")
    print(full_text)
    print("----- 渲染结束 -----")

    if args.zero_arg:
        header(5, "可选：零参数工具")
        r5 = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": "What does my status bar show?"}],
            tools=[STATUS_BAR_TOOL],
            temperature=0,
            max_tokens=1024,
        )
        show(r5)


if __name__ == "__main__":
    main()
