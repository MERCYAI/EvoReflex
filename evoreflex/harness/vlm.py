"""System 2 VLM client (Qwen3.5-9B served by vLLM, OpenAI-compatible API)."""

from __future__ import annotations

import base64
import io
import json
import re
import os

import numpy as np


def _img_to_data_url(img: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _parse_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for m in reversed(list(re.finditer(r"\{[^{}]*\}|\[[^\[\]]*\]", text, re.S))):  # last JSON object wins
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    raise ValueError(f"no JSON in VLM output: {text[:200]}")


class VLMClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8100/v1", model: str = "Qwen3.5-9B", temperature: float = 0.0,
                 api_key_env: str | None = None, reasoning_effort: str | None = None, max_tokens: int = 512):
        """Any OpenAI-compatible endpoint. Local vLLM needs no key; for a hosted API set api_key_env
        (e.g. VLM_API_KEY, exported from ~/.evoreflex_secrets) - the key is read from the environment only."""
        from openai import OpenAI

        api_key = os.environ.get(api_key_env, "") if api_key_env else "EMPTY"
        if api_key_env and not api_key:
            raise RuntimeError(f"environment variable {api_key_env} is not set")
        self.local = api_key_env is None
        self.reasoning_effort = reasoning_effort  # hosted reasoning models (e.g. gpt-6-astra): keep it low at runtime
        self.max_tokens = max_tokens
        self.client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=390.0)
        self.model = model
        self.temperature = temperature
        self.calls = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self.last_response_metadata: dict = {}

    def _create(self, **kwargs):
        spec = os.environ.get("EVOREFLEX_V42_BUDGET")
        if not spec:
            return self.client.chat.completions.create(**kwargs)
        from evoreflex.evolve.v42.budget import guarded_create
        return guarded_create(self.client.chat.completions.create, json.loads(spec), **kwargs)

    def _ask(self, prompt: str, images: list[np.ndarray]) -> str:
        self.calls += 1
        self.last_response_metadata = {}
        content = [{"type": "image_url", "image_url": {"url": _img_to_data_url(im)}} for im in images]
        content.append({"type": "text", "text": prompt})
        resp = self._create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            temperature=self.temperature,
            max_completion_tokens=self.max_tokens, stream=False,
            # Qwen3.5 thinks by default: slow (~8 s) and the reasoning can crowd out the JSON answer
            extra_body=({"chat_template_kwargs": {"enable_thinking": False}} if self.local
                        else ({"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else None)),
        )
        self._count(resp)
        return resp.choices[0].message.content or ""

    def _count(self, resp) -> None:
        u = getattr(resp, "usage", None)
        details = getattr(u, "completion_tokens_details", None)
        choices = getattr(resp, "choices", [])
        self.last_response_metadata = {
            "call_index": self.calls,
            "requested_model": self.model,
            "requested_max_tokens": getattr(self, "max_tokens", None),
            "returned_model": getattr(resp, "model", None),
            "response_id": getattr(resp, "id", None),
            "finish_reason": getattr(choices[0], "finish_reason", None) if choices else None,
            "requested_reasoning_effort": self.reasoning_effort,
            "prompt_tokens": getattr(u, "prompt_tokens", None),
            "completion_tokens": getattr(u, "completion_tokens", None),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
        }
        if u is not None:
            self.usage["prompt_tokens"] += u.prompt_tokens or 0
            self.usage["completion_tokens"] += u.completion_tokens or 0

    def chat(self, messages: list[dict]) -> str:
        """One turn of a multi-turn conversation (OpenAI chat format, images as data URLs)."""
        self.calls += 1
        self.last_response_metadata = {}
        resp = self._create(
            model=self.model, messages=messages, max_completion_tokens=self.max_tokens, stream=False,
            extra_body=({"chat_template_kwargs": {"enable_thinking": False}} if self.local
                        else ({"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else None)),
        )
        self._count(resp)
        return resp.choices[0].message.content or ""

    @staticmethod
    def user_turn(text: str, images: list[np.ndarray]) -> dict:
        content = [{"type": "image_url", "image_url": {"url": _img_to_data_url(im)}} for im in images]
        content.append({"type": "text", "text": text})
        return {"role": "user", "content": content}

    def decompose(self, prompt_tmpl: str, instruction: str, image: np.ndarray) -> list[str]:
        """Split a long-horizon instruction into short subtask instructions."""
        out = _parse_json(self._ask(prompt_tmpl.format(instruction=instruction), [image]))
        subtasks = out["subtasks"] if isinstance(out, dict) else out
        return [str(s) for s in subtasks] or [instruction]

    def check(self, prompt_tmpl: str, subtask: str, image: np.ndarray, wrist: np.ndarray, prev_image: np.ndarray | None = None) -> dict:
        """Progress check from observations only: {done, stuck, dropped, failure_mode, object}.
        If the prompt uses {has_prev}, the previous check's scene image is sent first."""
        images = [prev_image, image, wrist] if (prev_image is not None and "{has_prev}" in prompt_tmpl) else [image, wrist]
        prompt = prompt_tmpl.format(subtask=subtask, has_prev="" ) if "{has_prev}" in prompt_tmpl else prompt_tmpl.format(subtask=subtask)
        if "{has_prev}" in prompt_tmpl and prev_image is None:
            prompt = prompt.replace("Image 1 is the scene camera at the previous check, image 2", "Image 1").replace("image 3 the wrist camera", "image 2 the wrist camera")
        out = _parse_json(self._ask(prompt, images))
        return {
            "done": bool(out.get("done", False)),
            "stuck": bool(out.get("stuck", False)),
            "dropped": bool(out.get("dropped", False)),
            "failure_mode": out.get("failure_mode"),
            "object": out.get("object"),
        }

    def rephrase(self, prompt_tmpl: str, subtask: str) -> str:
        return self._ask(prompt_tmpl.format(subtask=subtask), []).strip().strip('"') or subtask
