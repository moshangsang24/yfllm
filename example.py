import asyncio

from yfllm import API, Message


def print_response(title, resp):
    print(f"\n[{title}]")
    if resp.error:
        print("error:", resp.error)
    else:
        print("content:", resp.content)
        print("model:", resp.model)
        print("tokens:", resp.total_tokens)


def print_response_list(title, responses):
    print(f"\n[{title}]")
    for i, resp in enumerate(responses, start=1):
        if resp.error:
            print(f"{i}. error: {resp.error}")
        else:
            print(f"{i}. {resp.content}")


def example_single_call(api: API):
    """示例 1：单次同步调用（返回 Response）。"""
    resp = api.call(msg="机器学习用英语怎么说？")
    print_response("示例1-单次同步 call", resp)


def example_multi_turn(api: API):
    """示例 2：Message 多轮对话。"""
    history = Message(system_prompt="你是一个翻译助手。")
    history.add_user("苹果英文是什么？")
    r1 = api.call(messages=history)
    print_response("示例2-多轮第1轮", r1)

    history.add_assistant(r1.content or "")
    history.add_user("那香蕉呢？")
    r2 = api.call(messages=history)
    print_response("示例2-多轮第2轮", r2)


def example_call_multi(api: API):
    """示例 3：同步串行批量调用。"""
    questions = [
        "什么是机器学习？",
        "什么是深度学习？",
        "什么是强化学习？",
    ]
    results = api.call_multi(msg_list=questions, system_prompt="你是一个简洁的科普助手。")
    print_response_list("示例3-call_multi 串行批量", results)


def example_call_async_sync_wrapper(api: API):
    """示例 4：call_async（同步外观，内部并发）。"""
    msg1 = Message(system_prompt="你是一个翻译助手。").add_user("你好，翻译成英文")
    msg2 = Message(system_prompt="你是一个翻译助手。").add_user("今天天气不错，翻译成英文")
    results = api.call_async(messages_list=[msg1, msg2])
    print_response_list("示例4-call_async 同步外观并发", results)


async def example_acall_async(api: API):
    """示例 5：原生异步入口 acall_async（需要 await）。"""
    questions = ["请用一句话解释 Transformer", "请用一句话解释 RAG"]
    results = await api.acall_async(msg_list=questions, system_prompt="你是一个技术助手。")
    print_response_list("示例5-acall_async 原生异步", results)


def main():
    api = API(config_path="config.yaml", model_name="llm-deepv32")

    example_single_call(api)
    example_multi_turn(api)
    example_call_multi(api)
    example_call_async_sync_wrapper(api)

    # 需要原生协程时用这个
    asyncio.run(example_acall_async(api))

    print("\n[token usage]")
    print(api.get_token_usage())


if __name__ == "__main__":
    main()










