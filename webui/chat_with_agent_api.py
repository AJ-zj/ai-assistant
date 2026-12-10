"""HTTP client used by the Gradio chat interface."""

import json
from contextlib import ExitStack
from pathlib import Path

import requests

chat_with_agent_url = "http://127.0.0.1:6605/chat/agent_chat"


def _prompt_parts(prompt):
    if isinstance(prompt, dict):
        query = (prompt.get("text") or "").strip()
        entries = prompt.get("files") or []
    elif isinstance(prompt, list):
        query = next(
            (item["text"].strip() for item in prompt if isinstance(item, dict) and item.get("text")),
            "",
        )
        entries = prompt
    else:
        return str(prompt).strip() if prompt is not None else "", []
    paths = []
    for entry in entries:
        path = entry.get("path") if isinstance(entry, dict) else entry
        if path:
            paths.append(Path(path))
    return query, paths


def _error_message(response):
    try:
        body = response.json()
        return body.get("error") or body.get("msg") or body.get("detail") or response.reason
    except ValueError:
        return response.reason


def chat_with_agent(
    prompt, history, system_prompt, history_len, temperature, max_tokens, stream, session_id
):
    query, attachments = _prompt_parts(prompt)
    if not query:
        if not attachments:
            yield "请输入问题内容或上传文档"
            return
        query = "请总结文档的主要内容。"

    payload = {
        "query": query,
        "sys_prompt": system_prompt,
        "history_len": max(0, int(history_len)),
        "history": [item for item in (history or []) if isinstance(item, (dict, str))],
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "session_id": session_id,
        "stream_protocol": "legacy",
        "stream": bool(stream),
    }
    try:
        with ExitStack() as stack:
            files = [
                ("files", (path.name, stack.enter_context(path.open("rb"))))
                for path in attachments
            ]
            response = stack.enter_context(
                requests.post(
                    chat_with_agent_url,
                    json=payload if not files else None,
                    data={"request": json.dumps(payload, ensure_ascii=False)} if files else None,
                    files=files or None,
                    stream=stream,
                    timeout=(5, 60),
                )
            )
            if not response.ok:
                yield f"请求失败（{response.status_code}）：{_error_message(response)}"
                return
            if not stream:
                yield response.json()["answer"]
                return
            full_answer = ""
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    delta = json.loads(line).get("answer", "")
                except ValueError:
                    continue
                if delta:
                    full_answer += delta
                    yield full_answer
    except requests.exceptions.Timeout:
        yield "请求服务器超时，请稍后重试。"
    except requests.exceptions.RequestException:
        yield "无法连接聊天服务，请检查服务是否已启动。"
    except OSError:
        yield "读取附件失败，请重新上传。"
