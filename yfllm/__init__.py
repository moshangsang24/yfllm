import yaml
import requests
import json
import time
import asyncio
import aiohttp
import os
import logging
from typing import List, Optional, Dict, Any, Union

# 配置简单的 logger，防止未定义错误
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Message:
    """
    轻量对话消息容器，便于手动构造多轮对话。
    提供链式添加与转换为 OpenAI 风格的消息列表。
    """

    def __init__(self, system_prompt: Optional[str] = None, history: Optional[List[Dict[str, str]]] = None):
        self.messages: List[Dict[str, str]] = []
        if system_prompt:
            self.add_system(system_prompt)
        if history:
            # 直接追加已有历史（需确保格式正确）
            self.messages.extend(list(history))

    def reset(self, system_prompt: Optional[str] = None):
        """重置消息，可指定新的 system prompt。"""
        self.messages = []
        if system_prompt:
            self.add_system(system_prompt)
        return self

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        return self

    def add_system(self, content: str):
        return self.add("system", content)

    def add_user(self, content: str):
        return self.add("user", content)

    def add_assistant(self, content: str):
        return self.add("assistant", content)

    def extend(self, messages: List[Dict[str, str]]):
        self.messages.extend(list(messages))
        return self

    def replace(self, messages: List[Dict[str, str]]):
        """用外部提供的消息列表完全覆盖当前消息。"""
        self.messages = list(messages)
        return self

    def to_list(self) -> List[Dict[str, str]]:
        return list(self.messages)

class Response(object):
    def __init__(self, msg: dict):
        self.msg = msg
        
        # init state
        self.finish_reason = None
        self.message = None
        self.content = None
        self.role = None
        
        self.token_usage = {}
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        
        self.model = None
        self.error = None
        
        if self.msg:
            self.parse()
        
    def parse(self):
        self.error = self.msg.get('error', None)
        self.model = self.msg.get('model', None)
        
        # Usage
        self.token_usage = self.msg.get('usage', {}) or {}
        self.total_tokens = self.token_usage.get('total_tokens', 0)
        self.prompt_tokens = self.token_usage.get('prompt_tokens', 0)
        self.completion_tokens = self.token_usage.get('completion_tokens', 0)
        
        # Choices
        choices = self.msg.get('choices', [])
        if choices and len(choices) > 0:
            first_choice = choices[0]
            self.finish_reason = first_choice.get('finish_reason', None)
            self.message = first_choice.get('message', {})
            if self.message:
                self.content = self.message.get('content', None)
                self.role = self.message.get('role', None)

    def __repr__(self):
        return f"<Response model={self.model} content={self.content[:20] if self.content else 'None'}... tokens={self.total_tokens}>"
            
  
        
        
        


class API(object):
    """
    轻量封装的聊天接口（无状态）。
    - 不维护内部历史；每次调用仅发送当前消息或显式传入的 Message / 消息列表。
    - 历史记录由外部（如 Message 类）管理。
    """

    def __init__(
        self,
        config_path: str = './config/config.yml',
        *,
        model_name,
        token: Optional[str] = None,
        url: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        count_token: bool = True,
        default_system_prompt: str = "You are a helpful assistant.",
        max_retry: int = 3,
        request_timeout: int = 3000,
    ):
        """
        - model/token/url 可直接传入覆盖配置文件。
        - default_system_prompt 作为默认 system 消息（当未提供 messages 时使用）。
        """
        self.model_name = model_name
        config = self.load_config(config_path, self.model_name) 

        self.token = token or config.get('key')
        self.model = config.get('model',None)
        if self.model is None:
            raise ValueError(f"Model {self.model_name} not found in config file")
        # print(self.model)
        self.url = url or config.get('url')
        self.headers = headers or {
            "Content-Type": "application/json",
            "Authorization": "Bearer {}".format(self.token)
        }

        self.count_token = count_token
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.max_retry = max_retry
        self.request_timeout = request_timeout
        self.default_system_prompt = default_system_prompt
        logger.info('init API (Stateless)')

    def load_config(self, file_path: str, model_name: str):
        try:
            with open(file_path, 'r') as file:
                config = yaml.safe_load(file)
            if model_name not in config:
                return {}
            return config[model_name]
        except Exception as e:
            logger.warning(f"Config load failed: {e}")
            return {}

    # ===== 请求构造与解析 =====
    def _build_messages(
        self,
        msg: Optional[str],
        system_prompt: Optional[str],
        messages: Optional[List[Dict[str, str]]],
    ) -> List[Dict[str, str]]:
        """
        组合消息列表：
        1. 优先使用显式传入的 messages (List 或 Message 对象)。
        2. 否则构造单轮对话 (System + User)。
        """
        if messages is not None:
            if isinstance(messages, Message):
                return messages.to_list()
            return list(messages)

        # 单轮构造：system + user
        base_prompt = system_prompt or self.default_system_prompt
        working_history = [{"role": "system", "content": base_prompt}]
        if msg is not None:
            working_history.append({"role": "user", "content": msg})
        return working_history

    def _apply_usage(self, ans: Dict[str, Any]):
        """
        累加 tokens 统计。
        """
        if self.count_token and 'usage' in ans and ans['usage'] is not None:
            self.total_tokens += ans['usage'].get('total_tokens', 0)
            self.prompt_tokens += ans['usage'].get('prompt_tokens', 0)
            self.completion_tokens += ans['usage'].get('completion_tokens', 0)


    def post(
        self,
        msg: str = None,
        system_prompt: Optional[str] = None,
        *,
        messages: Optional[List[Dict[str, str]]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ):
        """
        同步调用，返回模型回复文本。
        - msg: 单条用户消息（简单场景）。
        - messages: 完整消息列表（复杂/多轮场景），若提供则忽略 msg。
        - extra_params: temperature / top_p / max_tokens / stream 等。
        """
        
        ans = self.call(
            msg=msg,
            system_prompt=system_prompt,
            messages=messages,
            extra_params=extra_params,
        )
        if ans.error:
            return ans.error

        return ans.content if ans.content is not None else f"Error: Unexpected API response format: {ans.msg}"

    
    async def _call_async_impl(self,
        msg_list: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        *,
        messages_list: Optional[List[Union[Message, List[Dict[str, str]]]]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> List[Response]:
        """
        异步并发多调用。
        - msg_list 与 messages_list 二选一，且必须提供其中一个。
        - system_prompt 与 extra_params 对所有请求复用同一份。
        """
        if not self.url:
            return [Response({'error': 'API url 未配置'})]

        if (msg_list is None and messages_list is None) or (msg_list is not None and messages_list is not None):
            raise ValueError("Must provide either 'msg_list' or 'messages_list', but not both.")

        async def _call_one(
            session: aiohttp.ClientSession,
            msg: Optional[str] = None,
            messages: Optional[Union[Message, List[Dict[str, str]]]] = None,
        ) -> Response:
            params = dict(extra_params) if extra_params else {}
            message_payload = self._build_messages(msg, system_prompt, messages)
            data = {
                "model": self.model,
                "messages": message_payload,
                "stream": params.pop("stream", False),
            }
            data.update(params)

            last_error: Optional[str] = None
            for _ in range(self.max_retry):
                try:
                    async with session.post(self.url, data=json.dumps(data), headers=self.headers) as response:
                        ans = await response.json()
                    self._apply_usage(ans)
                    return Response(ans)
                except Exception as e:
                    last_error = str(e)
                    await asyncio.sleep(0.5)

            return Response({'error': last_error or "Exceeded max retries"})

        timeout = aiohttp.ClientTimeout(total=self.request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            tasks = []
            if messages_list is not None:
                tasks = [_call_one(session=session, messages=messages) for messages in messages_list]
            else:
                tasks = [_call_one(session=session, msg=msg) for msg in (msg_list or [])]

            return await asyncio.gather(*tasks)

    async def acall_async(
        self,
        msg_list: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        *,
        messages_list: Optional[List[Union[Message, List[Dict[str, str]]]]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> List[Response]:
        """
        原生异步入口：需要在协程中使用 `await api.acall_async(...)`。
        """
        return await self._call_async_impl(
            msg_list=msg_list,
            system_prompt=system_prompt,
            messages_list=messages_list,
            extra_params=extra_params,
        )

    def call_async(
        self,
        msg_list: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        *,
        messages_list: Optional[List[Union[Message, List[Dict[str, str]]]]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> List[Response]:
        """
        同步入口：可直接调用，不需要手动写 asyncio.run。
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self._call_async_impl(
                    msg_list=msg_list,
                    system_prompt=system_prompt,
                    messages_list=messages_list,
                    extra_params=extra_params,
                )
            )

        # 已在事件循环内时，退化为同步串行，避免嵌套事件循环报错。
        return self.call_multi(
            msg_list=msg_list,
            system_prompt=system_prompt,
            messages_list=messages_list,
            extra_params=extra_params,
        )

    
    def call_multi(
        self,
        msg_list: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        *,
        messages_list: Optional[List[Union[Message, List[Dict[str, str]]]]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> List[Response]:
        """
        同步串行多调用。
        - msg_list 与 messages_list 二选一，且必须提供其中一个。
        - system_prompt 与 extra_params 对所有请求复用同一份。
        """
        if (msg_list is None and messages_list is None) or (msg_list is not None and messages_list is not None):
            raise ValueError("Must provide either 'msg_list' or 'messages_list', but not both.")

        results: List[Response] = []

        if messages_list is not None:
            for messages in messages_list:
                results.append(
                    self.call(
                        system_prompt=system_prompt,
                        messages=messages,
                        extra_params=extra_params,
                    )
                )
            return results

        for msg in msg_list or []:
            results.append(
                self.call(
                    msg=msg,
                    system_prompt=system_prompt,
                    extra_params=extra_params,
                )
            )
        return results

    def call(
        self,
        msg: Optional[str] = None,
        system_prompt: Optional[str] = None,
        *,
        messages: Optional[List[Dict[str, str]]] = None,
        extra_params: Optional[Dict[str, Any]] = None,
    ) -> Response:
        """
        低级接口，返回 Response 对象。
        """
        if not self.url:
            return Response({'error': 'API url 未配置'})
        
        # 检查 msg 和 messages，确保二者选其一
        if (msg is None and messages is None) or (msg is not None and messages is not None):
            raise ValueError("Must provide either 'msg' or 'messages', but not both.")

        # 处理 Message 类实例
        if isinstance(messages, Message):
            messages = messages.to_list()

        message_payload = self._build_messages(msg, system_prompt, messages)
        params = dict(extra_params) if extra_params else {}

        data = {
            "model": self.model,
            "messages": message_payload,
            "stream": params.pop("stream", False),
        }
        # 合并其余额外参数
        data.update(params)
        
        # logger.info(data)

        try:
            r = requests.post(self.url, headers=self.headers, data=json.dumps(data), timeout=self.request_timeout)
        except Exception as e:
            return Response({'error': str(e)})

        try:
            ans = r.json()
            # logger.info(ans)
            self._apply_usage(ans)
            return Response(ans)
        except Exception as e:
            return Response({'error': str(e)})
        

    # async def post_async(
    #     self,
    #     msg: str = None,
    #     system_prompt: Optional[str] = None,
    #     *,
    #     messages: Optional[List[Dict[str, str]]] = None,
    #     extra_params: Optional[Dict[str, Any]] = None,
    #     session: Optional[aiohttp.ClientSession] = None,
    # ) -> str:
    #     """
    #     异步调用。
    #     """
    #     params = dict(extra_params) if extra_params else {}
    #     message_payload = self._build_messages(msg, system_prompt, messages)

    #     data = {
    #         "model": self.model,
    #         "messages": message_payload,
    #         "stream": params.pop("stream", False),
    #     }
    #     data.update(params)

    #     ans: Dict[str, Any] = {}
    #     for _ in range(self.max_retry):
    #         try:
    #             close_session = False
    #             client = session
    #             if client is None:
    #                 client = aiohttp.ClientSession()
    #                 close_session = True

    #             async with client.post(self.url, data=json.dumps(data), headers=self.headers, timeout=self.request_timeout) as response:
    #                 ans = await response.json()

    #             if close_session:
    #                 await client.close()

    #             self._apply_usage(ans)
    #             return self.parse(ans)
    #         except Exception:
    #             await asyncio.sleep(0.5)
    #             continue

    #     return self.parse(ans) if ans else "Error: Exceeded max retries"

    # def create_task(self, ques_list, system_prompt=None, **kwargs):
    #     """
    #     创建异步任务列表，kwargs 透传给 post_async。
    #     """
    #     ans = []
    #     for ques in ques_list:
    #         task = asyncio.ensure_future(self.post_async(msg=ques, system_prompt=system_prompt, **kwargs))
    #         ans.append(task)
    #     return ans

    # def call_async(self, ques_list: list, system_prompt=None, **kwargs) -> List[str]:
    #     """
    #     阻塞方式执行一组异步请求，返回结果列表。
    #     """
    #     loop = asyncio.get_event_loop()
    #     tasks = self.create_task(ques_list, system_prompt, **kwargs)
    #     res = loop.run_until_complete(asyncio.gather(*tasks))
    #     return res


    def get_token_usage(self):
        return {
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens
        }

