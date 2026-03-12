# yfllm 使用说明

`yfllm` 提供了一个轻量、无状态的聊天接口封装，主要包含三个类：

- `Message`：构建对话历史
- `Response`：统一解析模型返回
- `API`：发送单次/批量/异步请求

设计原则：`API` 不自动维护历史，历史由调用方显式传入（更灵活，便于业务控制）。

---

## 1. 安装与导入

```python
from yfllm import API, Message, Response
```

---

## 2. 配置文件格式

你可以通过 `config.yaml`（或任意 yaml 路径）管理多模型配置：

```yaml
llm-deepv32:
  key: "sk-xxxxxx"
  url: "https://api.deepseek.com/v1/chat/completions"
  model: "deepseek-v3-2-251201"
```

初始化时通过 `model_name` 选择对应配置：

```python
api = API(config_path="config.yaml", model_name="llm-deepv32")
```

也可以在初始化时通过 `token`、`url` 直接覆盖配置文件中的值。

---

## 3. 核心类说明

### 3.1 `Message`：对话历史容器

用于构建 OpenAI 风格消息列表（`List[Dict[str, str]]`）。

常用方法：

- `add_system(content)`
- `add_user(content)`
- `add_assistant(content)`
- `reset(system_prompt=None)`
- `to_list()`

示例：

```python
msg = Message(system_prompt="你是一个翻译助手。")
msg.add_user("机器学习用英语怎么说")
```

---

### 3.2 `Response`：统一返回对象

现在所有底层调用都统一返回 `Response` 对象（包括错误场景）。

常用字段：

- `content`：模型文本内容（成功时）
- `error`：错误信息（失败时）
- `model`
- `finish_reason`
- `total_tokens` / `prompt_tokens` / `completion_tokens`
- `msg`：原始响应字典

推荐判断方式：

```python
resp = api.call(msg="你好")
if resp.error:
    print("调用失败：", resp.error)
else:
    print(resp.content)
```

---

### 3.3 `API`：请求入口（无状态）

#### 初始化参数（常用）

- `config_path`：配置文件路径，默认 `./config/config.yml`
- `model_name`：配置中的模型别名（必传）
- `token` / `url` / `headers`：可选覆盖配置
- `default_system_prompt`：默认系统提示词
- `max_retry`：重试次数
- `request_timeout`：超时秒数
- `count_token`：是否累计 token 统计

---

## 4. 调用方式

### 4.1 `post(...)`：简单同步文本调用

- 入参：`msg` 或 `messages`（二选一）
- 返回：`str`（文本或错误字符串）

```python
text = api.post(msg="你好，请用一句话介绍机器学习")
print(text)
```

---

### 4.2 `call(...)`：同步底层调用（推荐）

- 入参：`msg` 或 `messages`（二选一）
- 返回：`Response`

```python
resp = api.call(msg="机器学习用英语怎么说")
print("error:", resp.error)
print("content:", resp.content)
```

使用 `Message` 多轮：

```python
history = Message(system_prompt="你是翻译助手。")
history.add_user("苹果英文是什么？")
r1 = api.call(messages=history)
history.add_assistant(r1.content or "")

history.add_user("香蕉呢？")
r2 = api.call(messages=history)
print(r2.content)
```

---

### 4.3 `call_multi(...)`：同步串行批量调用

- 参数形式与 `call` 对应的批量版
- `msg_list` 与 `messages_list` 二选一
- 返回：`List[Response]`

```python
results = api.call_multi(msg_list=[
    "什么是机器学习？",
    "什么是深度学习？"
])

for r in results:
    print(r.error, r.content)
```

---

### 4.4 `call_async(...)`：同步外观的并发批量调用

你可以直接这样写（不需要手动 `await`）：

```python
message_list = [msg, msg]
results = api.call_async(messages_list=message_list)
for r in results:
    print(r.error, r.content)
```

说明：`call_async` 是同步包装器，内部自动跑异步并发逻辑。

---

### 4.5 `acall_async(...)`：原生异步接口

如果你本身就在协程中，推荐使用这个：

```python
import asyncio

async def main():
    api = API(config_path="config.yaml", model_name="llm-deepv32")
    resps = await api.acall_async(msg_list=["你好", "请解释 Transformer"])
    for r in resps:
        print(r.error, r.content)

asyncio.run(main())
```

---

## 5. token 统计

调用后可读取累计 token：

```python
usage = api.get_token_usage()
print(usage)
# {"total_tokens": ..., "prompt_tokens": ..., "completion_tokens": ...}
```

---

## 6. 常见注意事项

- `call` / `call_multi` / `call_async` / `acall_async`：都返回 `Response`（或 `Response` 列表）
- `post` 只返回文本字符串，适合快速调用
- `msg` 和 `messages`（以及对应批量参数）必须二选一
- 传 `Message` 对象时请用命名参数：`messages=msg`
