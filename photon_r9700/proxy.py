#!/usr/bin/env python3
"""
photon_r9700/proxy.py
Async OpenAI-compatible HTTP proxy (aiohttp) for PHOTON v2 & v0.2 Cognitive Proxy:
  - Drop-in /v1/chat/completions (streaming SSE & non-streaming JSON)
  - v0.1 modes: 1-GPU single-card, 2-GPU FP8 Looped TP=2, 2-GPU DP=2 least-inflight load balancer
  - v0.2 Adaptive 2-GPU Cognitive Mode:
      * Dual-Phase Temperature Annealing (High-Temp Thinking -> Low-Temp Answering + Prefix Cache)
      * Scout (GPU 0, T=1) x Thinker (GPU 1, Looped T=3) 2-Pass Multi-Hop via LRU Hopfield Cache
      * 2-GPU Parallel Map-Reduce for global summaries & exact counts
  - Per-request override headers:
      X-Photon-Bypass: 1
      X-Photon-Mode: auto | fast | anneal | scout_thinker | mapreduce
      X-Photon-Think-Temp: <float>
      X-Photon-Answer-Temp: <float>
      X-Photon-Think-Budget: <int>
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from typing import Any, Dict, List, Optional

from aiohttp import ClientSession, ClientTimeout, web

from . import __version__
from .chunker import PhotonV2Chunker
from .cognitive import dual_phase_anneal_call, dual_phase_anneal_stream, mapreduce_2gpu, scout_thinker_2pass


def _replace_message_text(
    messages: List[Dict[str, Any]],
    target_idx: int,
    target_part_idx: int,
    new_text: str,
) -> List[Dict[str, Any]]:
    """Return a shallow-copied messages list with target user message text replaced (string or list-of-parts)."""
    out = list(messages)
    if target_idx < 0 or target_idx >= len(out):
        return out
    new_m = dict(out[target_idx])
    if target_part_idx >= 0 and isinstance(new_m.get("content"), list):
        new_parts = list(new_m["content"])
        if target_part_idx < len(new_parts) and isinstance(new_parts[target_part_idx], dict):
            np_d = dict(new_parts[target_part_idx])
            np_d["text"] = new_text
            new_parts[target_part_idx] = np_d
            new_m["content"] = new_parts
        else:
            new_m["content"] = new_text
    else:
        new_m["content"] = new_text
    out[target_idx] = new_m
    return out


def _canonicalize_agent_messages(messages: List[Any]) -> List[Any]:
    """
    YASAKANI v0.7.3/v0.7.4 coding-agent prefix-cache canonicalization:
      1. Strips empty/whitespace-only `reasoning_content` on historical assistant turns so clients
         (OpenCode / Claude Code / omp) omitting `<think></think>` never oscillate prefix tokens.
      2. Canonicalizes `tool_calls[].function.arguments` (dict or pretty-printed JSON -> compact JSON)
         so client-side JSON re-serialization across 17+ turns preserves exact prefix-cache bytes.
    """
    if not isinstance(messages, list):
        return messages
    out: List[Any] = []
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        nm = dict(m)
        if nm.get("role") == "assistant" and "reasoning_content" in nm:
            rc = nm.get("reasoning_content")
            if rc is None or (isinstance(rc, str) and not rc.strip()):
                del nm["reasoning_content"]
        tcs = nm.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            new_tcs = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    new_tcs.append(tc)
                    continue
                ntc = dict(tc)
                fn = ntc.get("function")
                if isinstance(fn, dict) and "arguments" in fn:
                    nfn = dict(fn)
                    raw_args = nfn["arguments"]
                    if isinstance(raw_args, (dict, list)):
                        nfn["arguments"] = json.dumps(raw_args, ensure_ascii=False, separators=(",", ":"))
                    elif isinstance(raw_args, str):
                        s_arg = raw_args.strip()
                        if s_arg.startswith(("{", "[")):
                            try:
                                parsed = json.loads(s_arg)
                                nfn["arguments"] = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
                            except Exception:
                                pass
                    ntc["function"] = nfn
                new_tcs.append(ntc)
            nm["tool_calls"] = new_tcs
        out.append(nm)
    return out


def _has_non_text_media(m: Dict[str, Any]) -> bool:
    c = m.get("content")
    if isinstance(c, list):
        for part in c:
            if isinstance(part, dict) and part.get("type") not in (None, "text"):
                return True
    return False


def _format_agent_turn_for_archive(m: Dict[str, Any], turn_no: int, extract_fn) -> str:
    role = m.get("role", "user")
    txt = extract_fn(m).strip()
    parts: List[str] = []
    if txt:
        parts.append(f"[Turn {max(turn_no, 1)}] {role}: {txt}")
    tcs = m.get("tool_calls")
    if isinstance(tcs, list):
        for tc in tcs:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                fn_name = fn.get("name", "tool")
                fn_args = str(fn.get("arguments", ""))[:240]
                parts.append(f"[Turn {max(turn_no, 1)}] assistant_tool_call({fn_name}): {fn_args}")
    if role == "tool":
        tc_id = m.get("tool_call_id", "")
        if txt:
            parts[-1] = f"[Turn {max(turn_no, 1)}] tool({tc_id}): {txt}"
    return "\n".join(parts)


class BackendState:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.inflight = 0
        self.total_reqs = 0
        self.total_ms = 0.0


class PhotonProxyApp:
    def __init__(
        self,
        backends: List[str],
        chunker: PhotonV2Chunker,
        api_key: str = "",
        bypass_threshold: int = 2048,
        workers: int = 4,
        scout_url: Optional[str] = None,
        thinker_url: Optional[str] = None,
        cognitive_mode: str = "off",
        think_temp: float = 0.75,
        answer_temp: float = 0.0,
        think_budget: int = 320,
        force_model: str = "",
        header_first: bool = False,
    ):
        self.backends = [BackendState(u) for u in backends]
        self.chunker = chunker
        self.api_key = api_key
        self.bypass_threshold = bypass_threshold
        self.force_model = force_model.strip()
        self.header_first = header_first
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.session: Optional[ClientSession] = None
        self._rr = 0

        self.scout_url = (scout_url or backends[0]).rstrip("/")
        self.thinker_url = (thinker_url or backends[-1]).rstrip("/")
        self.cognitive_mode = cognitive_mode
        self.think_temp = think_temp
        self.answer_temp = answer_temp
        self.think_budget = think_budget

        self.stats = {
            "requests": 0,
            "compressed_requests": 0,
            "bypass_requests": 0,
            "cache_hits": 0,
            "client_disconnects": 0,
            "routes": {},
            "total_orig_tokens": 0,
            "total_comp_tokens": 0,
            "total_preprocess_ms": 0.0,
        }

    def pick_backend(self) -> BackendState:
        best = None
        n = len(self.backends)
        for i in range(n):
            b = self.backends[(self._rr + i) % n]
            if best is None or b.inflight < best.inflight:
                best = b
        self._rr = (self._rr + 1) % n
        assert best is not None
        return best

    def _build_headers(self, request: web.Request) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        auth = request.headers.get("Authorization")
        if auth:
            h["Authorization"] = auth
        elif self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    async def on_startup(self, app: web.Application):
        self.session = ClientSession(timeout=ClientTimeout(total=1800))

    async def on_cleanup(self, app: web.Application):
        if self.session is not None:
            await self.session.close()
        self.executor.shutdown(wait=False)

    async def handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({
            "status": "ok",
            "version": __version__,
            "chunker_backend": self.chunker.backend,
            "cognitive_mode": self.cognitive_mode,
            "header_first": self.header_first,
            "scout_url": self.scout_url,
            "thinker_url": self.thinker_url,
            "backends": [b.url for b in self.backends],
        })

    async def handle_stats(self, request: web.Request) -> web.Response:
        s = dict(self.stats)
        orig = max(s["total_orig_tokens"], 1)
        s["avg_kv_reduction_pct"] = round((1.0 - s["total_comp_tokens"] / orig) * 100.0, 2) if s["compressed_requests"] else 0.0
        s["backends"] = [
            {
                "url": b.url,
                "inflight": b.inflight,
                "total_reqs": b.total_reqs,
                "avg_ms": round(b.total_ms / max(b.total_reqs, 1), 1),
            }
            for b in self.backends
        ]
        return web.json_response(s)

    async def handle_models(self, request: web.Request) -> web.Response:
        assert self.session is not None
        b = self.backends[0]
        async with self.session.get(f"{b.url}/v1/models", headers=self._build_headers(request)) as resp:
            body = await resp.read()
            if resp.status == 200:
                try:
                    data = json.loads(body.decode("utf-8"))
                    if isinstance(data, dict) and isinstance(data.get("data"), list):
                        for item in data["data"]:
                            if isinstance(item, dict):
                                item["max_model_len"] = 1048576
                                if "context_length" in item:
                                    item["context_length"] = 1048576
                    return web.json_response(data, status=200)
                except Exception:
                    pass
            return web.Response(status=resp.status, body=body, content_type=resp.content_type)

    async def handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        payload = await request.json()
        bypass_hdr = request.headers.get("X-Photon-Bypass", "0") in ("1", "true", "yes")
        mode_hdr = (request.headers.get("X-Photon-Mode") or self.cognitive_mode).lower().strip()
        arena_mode = (request.headers.get("X-Photon-Arena-Mode") or "auto").lower().strip()
        hf_hdr = request.headers.get("X-Photon-Header-First")
        eff_header_first = (hf_hdr.lower() in ("1", "true", "yes")) if hf_hdr is not None else self.header_first
        think_temp = float(request.headers.get("X-Photon-Think-Temp", self.think_temp))
        answer_temp = float(request.headers.get("X-Photon-Answer-Temp", self.answer_temp))
        tb_hdr = request.headers.get("X-Photon-Think-Budget")
        think_budget = int(tb_hdr) if tb_hdr is not None else None

        messages = _canonicalize_agent_messages(payload.get("messages", []))
        payload["messages"] = messages
        is_stream = bool(payload.get("stream", False))
        if self.force_model:
            payload["model"] = self.force_model
        model = payload.get("model", "qwen4-35b-a3b")
        max_tokens = int(payload.get("max_tokens", 256))
        seed = payload.get("seed", None)

        # Locate longest user text message (supports both string and OpenAI list-of-parts content)
        target_idx = -1
        target_part_idx = -1
        target_len = 0
        orig_text = ""
        if isinstance(messages, list):
            for idx, m in enumerate(messages):
                if not isinstance(m, dict) or m.get("role") != "user":
                    continue
                c = m.get("content")
                if isinstance(c, str):
                    ln = len(c)
                    if ln > target_len:
                        target_len = ln
                        target_idx = idx
                        target_part_idx = -1
                        orig_text = c
                elif isinstance(c, list):
                    for pidx, part in enumerate(c):
                        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                            ln = len(part["text"])
                            if ln > target_len:
                                target_len = ln
                                target_idx = idx
                                target_part_idx = pidx
                                orig_text = part["text"]

        def _extract_msg_text(m: Dict[str, Any]) -> str:
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                parts = []
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        parts.append(part["text"])
                return "\n".join(parts)
            return ""

        def _has_structured_media_or_tools(msgs: List[Any]) -> bool:
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                if m.get("tool_calls") or m.get("role") == "tool":
                    return True
                c = m.get("content")
                if isinstance(c, list):
                    for part in c:
                        if isinstance(part, dict) and part.get("type") not in (None, "text"):
                            return True
            return False

        pstats: Optional[Dict[str, Any]] = None
        comp_text = orig_text
        is_multiturn_compressed = False
        mt_system_msgs: List[Dict[str, Any]] = []
        mt_preserved_tail: List[Dict[str, Any]] = []
        if not bypass_hdr and target_idx >= 0 and target_len >= 4096:
            loop = asyncio.get_running_loop()
            comp_text, pstats = await loop.run_in_executor(
                self.executor,
                self.chunker.compress_prompt,
                orig_text,
                self.bypass_threshold,
                36,
                arena_mode,
                eff_header_first,
            )
        elif not bypass_hdr and isinstance(messages, list) and len(messages) >= 5 and not _has_structured_media_or_tools(messages):
            mt_system_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer")]
            conv_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") not in ("system", "developer")]
            if len(conv_msgs) >= 3 and conv_msgs[-1].get("role") == "user":
                total_conv_chars = sum(len(_extract_msg_text(m)) for m in conv_msgs)
                if total_conv_chars >= 12000:
                    last_user_text = _extract_msg_text(conv_msgs[-1]).strip()
                    hist_lines: List[str] = []
                    turn_no = 0
                    for m in conv_msgs[:-1]:
                        role = m.get("role", "user")
                        if role == "user":
                            turn_no += 1
                        txt = _extract_msg_text(m).strip()
                        if txt:
                            hist_lines.append(f"[Turn {max(turn_no, 1)}] {role}: {txt}")
                    mt_prompt = "以下はこれまでの会話履歴です。\n\n" + "\n".join(hist_lines) + "\n\n" + last_user_text
                    loop = asyncio.get_running_loop()
                    comp_text, pstats = await loop.run_in_executor(
                        self.executor,
                        self.chunker.compress_prompt,
                        mt_prompt,
                        self.bypass_threshold,
                        36,
                        arena_mode,
                        eff_header_first,
                    )
                    if pstats is not None and not pstats.get("bypass", False):
                        is_multiturn_compressed = True
                        orig_text = mt_prompt
        elif (
            not bypass_hdr
            and isinstance(messages, list)
            and len(messages) >= 12
            and _has_structured_media_or_tools(messages)
            and not any(isinstance(m, dict) and _has_non_text_media(m) for m in messages)
        ):
            # YASAKANI v0.7.4 coding-agent prefix compression: keep active trailing tool-call turns intact
            # while compressing older historical text+tool turns when the prefix alone >= 24,000 chars.
            mt_system_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer")]
            conv_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") not in ("system", "developer")]
            split_idx = max(0, len(conv_msgs) - 6)
            while split_idx > 0 and conv_msgs[split_idx].get("role") == "tool":
                split_idx -= 1
            if split_idx > 0 and conv_msgs[split_idx - 1].get("tool_calls"):
                split_idx -= 1
            if split_idx >= 6:
                prefix_msgs = conv_msgs[:split_idx]
                tail_msgs = conv_msgs[split_idx:]
                prefix_chars = sum(len(_format_agent_turn_for_archive(m, 1, _extract_msg_text)) for m in prefix_msgs)
                if prefix_chars >= 24000:
                    tail_query = "\n".join(
                        _extract_msg_text(m).strip() for m in tail_msgs if _extract_msg_text(m).strip()
                    )[-1200:] or "Continue the current coding task."
                    hist_lines = []
                    turn_no = 0
                    for m in prefix_msgs:
                        if m.get("role") == "user":
                            turn_no += 1
                        line = _format_agent_turn_for_archive(m, turn_no, _extract_msg_text)
                        if line:
                            hist_lines.append(line)
                    mt_prompt = "以下はこれまでのエージェント作業・会話履歴です。\n\n" + "\n".join(hist_lines) + "\n\n" + tail_query
                    loop = asyncio.get_running_loop()
                    comp_text, pstats = await loop.run_in_executor(
                        self.executor,
                        self.chunker.compress_prompt,
                        mt_prompt,
                        self.bypass_threshold,
                        36,
                        arena_mode,
                        eff_header_first,
                    )
                    if pstats is not None and not pstats.get("bypass", False):
                        is_multiturn_compressed = True
                        mt_preserved_tail = [
                            {"role": "assistant", "content": "了解しました。ここまでの作業履歴とツール実行結果を踏まえて続けます。"},
                            *tail_msgs,
                        ]
                        orig_text = mt_prompt

        self.stats["requests"] += 1
        is_compressed = pstats is not None and not pstats.get("bypass", False)
        if is_compressed:
            self.stats["compressed_requests"] += 1
            if pstats.get("cache_hit"):
                self.stats["cache_hits"] += 1
            self.stats["total_orig_tokens"] += int(pstats.get("orig_tokens", 0))
            self.stats["total_comp_tokens"] += int(pstats.get("comp_tokens", 0))
            self.stats["total_preprocess_ms"] += float(pstats.get("total_ms", 0.0))
        else:
            self.stats["bypass_requests"] += 1

        # Determine effective cognitive route (supports live SSE streaming for Dual-Phase Annealing!)
        eff_route = "direct"
        if not bypass_hdr and mode_hdr not in ("off", "fast", "direct"):
            if mode_hdr == "auto":
                if not is_compressed:
                    eff_route = "anneal"
                else:
                    rec = pstats.get("recommended_route", "fast_anneal")
                    if rec == "mapreduce":
                        eff_route = "mapreduce"
                    elif rec == "scout_thinker":
                        eff_route = "scout_thinker"
                    else:
                        eff_route = "anneal"
            else:
                eff_route = mode_hdr

        self.stats["routes"][eff_route] = self.stats["routes"].get(eff_route, 0) + 1
        up_headers = self._build_headers(request)

        # Strip private internal list `_l0_chunks` before serializing stats
        pub_pstats = {k: v for k, v in (pstats or {}).items() if not k.startswith("_")}
        orig_tokens = int(pub_pstats.get("orig_tokens", 0)) if is_compressed else 0
        comp_tokens = int(pub_pstats.get("comp_tokens", 0)) if is_compressed else 0

        def _patch_usage(obj: Any) -> bool:
            if not (is_compressed and orig_tokens > 0 and isinstance(obj, dict)):
                return False
            usage = obj.get("usage")
            if not isinstance(usage, dict):
                return False
            up_pt = int(usage.get("prompt_tokens") or 0)
            eff_pt = orig_tokens + max(0, up_pt - comp_tokens)
            usage["prompt_tokens"] = eff_pt
            usage["photon_comp_tokens"] = comp_tokens
            usage["photon_upstream_prompt_tokens"] = up_pt
            if isinstance(usage.get("completion_tokens"), int):
                usage["total_tokens"] = eff_pt + usage["completion_tokens"]
            return True

        # Build effective message list & normalized target index (handles single-turn, list-of-parts, and multi-turn)
        if is_compressed:
            if is_multiturn_compressed:
                eff_messages = mt_system_msgs + [{"role": "user", "content": comp_text}] + mt_preserved_tail
                base_cog_messages = mt_system_msgs + [{"role": "user", "content": orig_text}] + mt_preserved_tail
                eff_target_idx = len(mt_system_msgs)
            elif target_idx >= 0:
                eff_messages = _replace_message_text(messages, target_idx, target_part_idx, comp_text)
                base_cog_messages = _replace_message_text(messages, target_idx, target_part_idx, orig_text)
                eff_target_idx = target_idx
            else:
                eff_messages = list(messages)
                base_cog_messages = list(messages)
                eff_target_idx = target_idx
        else:
            eff_messages = list(messages)
            base_cog_messages = list(messages)
            eff_target_idx = target_idx

        # --- v0.2 Cognitive Paths ---
        if eff_route in ("anneal", "fast_anneal", "scout_thinker", "mapreduce"):
            # Adaptive think_budget when caller did not specify X-Photon-Think-Budget
            eff_tb = think_budget
            if eff_tb is None:
                if max_tokens <= 220:
                    eff_tb = 256
                else:
                    eff_tb = max(self.think_budget, 640)

            # Live SSE Streaming for Dual-Phase Temperature Annealing!
            if is_stream:
                target_backend = self.thinker_url if (request.headers.get("X-Photon-Use-Thinker") == "1" or eff_route == "scout_thinker") else self.scout_url
                resp_headers = {
                    "X-Photon-Route": f"{eff_route}_stream",
                    "X-Photon-MultiTurn": "1" if is_multiturn_compressed else "0",
                    "X-Photon-Preprocess-Ms": str(pub_pstats.get("total_ms", 0.0)),
                    "X-Photon-Cache-Hit": "1" if pub_pstats.get("cache_hit") else "0",
                    "X-Photon-Think-Temp": str(think_temp),
                    "X-Photon-Answer-Temp": str(answer_temp),
                }
                return await dual_phase_anneal_stream(
                    request=request,
                    session=self.session,
                    backend_url=target_backend,
                    headers=up_headers,
                    resp_headers=resp_headers,
                    model=model,
                    messages=eff_messages,
                    max_tokens=max_tokens,
                    think_temp=think_temp,
                    answer_temp=answer_temp,
                    think_budget=eff_tb,
                    reasoning_effort="low",
                    seed=seed,
                    usage_patcher=_patch_usage if (is_compressed and orig_tokens > 0) else None,
                )
            try:
                if eff_route == "mapreduce" and is_compressed and eff_target_idx >= 0:
                    data = await mapreduce_2gpu(
                        session=self.session,
                        scout_url=self.scout_url,
                        thinker_url=self.thinker_url,
                        headers=up_headers,
                        chunker=self.chunker,
                        executor=self.executor,
                        model=model,
                        orig_messages=base_cog_messages,
                        orig_prompt=orig_text,
                        max_tokens=max_tokens,
                        think_temp=think_temp,
                        answer_temp=answer_temp,
                        think_budget=eff_tb,
                        seed=seed,
                    )
                elif eff_route == "scout_thinker" and is_compressed and eff_target_idx >= 0:
                    data = await scout_thinker_2pass(
                        session=self.session,
                        scout_url=self.scout_url,
                        thinker_url=self.thinker_url,
                        headers=up_headers,
                        chunker=self.chunker,
                        executor=self.executor,
                        model=model,
                        orig_messages=base_cog_messages,
                        target_idx=eff_target_idx,
                        orig_prompt=orig_text,
                        comp_text_1=comp_text,
                        pstats_1=pstats,
                        max_tokens=max_tokens,
                        think_temp=think_temp,
                        answer_temp=answer_temp,
                        think_budget=eff_tb,
                        seed=seed,
                    )
                else:
                    # Dual-Phase Temperature Annealing on Scout (or Thinker if header requests it)
                    target_backend = self.thinker_url if request.headers.get("X-Photon-Use-Thinker") == "1" else self.scout_url
                    data = await dual_phase_anneal_call(
                        session=self.session,
                        backend_url=target_backend,
                        headers=up_headers,
                        model=model,
                        messages=eff_messages,
                        max_tokens=max_tokens,
                        think_temp=think_temp,
                        answer_temp=answer_temp,
                        think_budget=eff_tb,
                        reasoning_effort="low",
                        seed=seed,
                    )
                    data.setdefault("cognitive_trace", {"route": "fast_anneal", "backend": target_backend})

                _patch_usage(data)
                data["photon_stats"] = {
                    **(pub_pstats or {"bypass": True, "total_ms": 0.0, "cache_hit": False, "kv_reduction_pct": 0.0}),
                    "effective_route": eff_route,
                }
                resp_headers = {
                    "X-Photon-Route": eff_route,
                    "X-Photon-MultiTurn": "1" if is_multiturn_compressed else "0",
                    "X-Photon-Preprocess-Ms": str(pub_pstats.get("total_ms", 0.0)),
                    "X-Photon-Cache-Hit": "1" if pub_pstats.get("cache_hit") else "0",
                    "X-Photon-KV-Compression-X": str(pub_pstats.get("kv_compression_x", 1.0)),
                    "X-Photon-KV-Reduction-Pct": str(pub_pstats.get("kv_reduction_pct", 0.0)),
                    "X-Photon-Think-Temp": str(think_temp),
                    "X-Photon-Answer-Temp": str(answer_temp),
                }
                return web.json_response(data, status=200, headers=resp_headers)
            except Exception as e:
                return web.json_response({"error": {"message": f"cognitive error ({eff_route}): {e}"}}, status=500)

        # --- v0.1 Standard Direct / DP=2 Load-Balanced Path ---
        if is_compressed:
            payload["messages"] = eff_messages

        backend = self.pick_backend()
        backend.inflight += 1
        t0 = time.perf_counter()
        resp_headers = {
            "X-Photon-Route": "direct",
            "X-Photon-Backend": backend.url,
            "X-Photon-MultiTurn": "1" if is_multiturn_compressed else "0",
            "X-Photon-Compression-Ratio": str(pub_pstats.get("compression_ratio", 1.0)),
            "X-Photon-KV-Compression-X": str(pub_pstats.get("kv_compression_x", 1.0)),
            "X-Photon-KV-Reduction-Pct": str(pub_pstats.get("kv_reduction_pct", 0.0)),
            "X-Photon-Preprocess-Ms": str(pub_pstats.get("total_ms", 0.0)),
            "X-Photon-Cache-Hit": "1" if pub_pstats.get("cache_hit") else "0",
            "X-Photon-Orig-Tokens": str(pub_pstats.get("orig_tokens", 0)),
            "X-Photon-Comp-Tokens": str(pub_pstats.get("comp_tokens", 0)),
        }

        try:
            async with self.session.post(
                f"{backend.url}/v1/chat/completions",
                json=payload,
                headers=up_headers,
            ) as upstream:
                if is_stream:
                    sresp = web.StreamResponse(
                        status=upstream.status,
                        headers={**resp_headers, "Content-Type": upstream.headers.get("Content-Type", "text/event-stream")},
                    )
                    await sresp.prepare(request)
                    if is_compressed and orig_tokens > 0:
                        buf = b""
                        async for chunk in upstream.content.iter_any():
                            buf += chunk
                            while b"\n" in buf:
                                line, buf = buf.split(b"\n", 1)
                                eol = b"\r\n" if line.endswith(b"\r") else b"\n"
                                raw_line = line[:-1] if eol == b"\r\n" else line
                                if raw_line.startswith(b"data:") and b'"usage"' in raw_line:
                                    payload_bytes = raw_line[5:].strip()
                                    if payload_bytes and payload_bytes != b"[DONE]":
                                        try:
                                            obj = json.loads(payload_bytes.decode("utf-8"))
                                            if _patch_usage(obj):
                                                raw_line = b"data: " + json.dumps(obj, separators=(",", ":")).encode("utf-8")
                                        except Exception:
                                            pass
                                await sresp.write(raw_line + eol)
                        if buf:
                            await sresp.write(buf)
                    else:
                        async for chunk in upstream.content.iter_any():
                            await sresp.write(chunk)
                    await sresp.write_eof()
                    return sresp
                else:
                    raw = await upstream.read()
                    if upstream.status == 200:
                        try:
                            data = json.loads(raw.decode("utf-8"))
                            _patch_usage(data)
                            data["photon_stats"] = {
                                **(pub_pstats or {"bypass": True, "total_ms": 0.0, "cache_hit": False, "kv_reduction_pct": 0.0}),
                                "upstream_backend": backend.url,
                                "effective_route": "direct",
                            }
                            return web.json_response(data, status=200, headers=resp_headers)
                        except Exception:
                            pass
                    return web.Response(status=upstream.status, body=raw, content_type=upstream.content_type, headers=resp_headers)
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            self.stats["client_disconnects"] += 1
            raise
        finally:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            backend.inflight -= 1
            backend.total_reqs += 1
            backend.total_ms += dt_ms

    async def handle_anthropic_messages(self, request: web.Request) -> web.StreamResponse:
        """
        Anthropic `/v1/messages` proxy route (Claude Code / OpenCode compatibility):
        Canonicalizes `tool_use` inputs for prefix-cache stability, optionally compresses oversized
        user text blocks (>= 4096 chars), and forwards JSON or SSE streams to Radiance `/v1/messages`.
        """
        assert self.session is not None
        payload = await request.json()
        bypass_hdr = request.headers.get("X-Photon-Bypass", "0") in ("1", "true", "yes")
        arena_mode = (request.headers.get("X-Photon-Arena-Mode") or "auto").lower().strip()
        hf_hdr = request.headers.get("X-Photon-Header-First")
        eff_header_first = (hf_hdr.lower() in ("1", "true", "yes")) if hf_hdr is not None else self.header_first
        is_stream = bool(payload.get("stream", False))
        if self.force_model:
            payload["model"] = self.force_model

        msgs = payload.get("messages", [])
        target_i, target_pi, target_len, orig_text = -1, -1, 0, ""
        if isinstance(msgs, list):
            norm_msgs = []
            for idx, m in enumerate(msgs):
                if not isinstance(m, dict):
                    norm_msgs.append(m)
                    continue
                nm = dict(m)
                c = nm.get("content")
                if isinstance(c, str) and nm.get("role") == "user":
                    if len(c) > target_len:
                        target_i, target_pi, target_len, orig_text = idx, -1, len(c), c
                elif isinstance(c, list):
                    new_blocks = []
                    for pidx, blk in enumerate(c):
                        if not isinstance(blk, dict):
                            new_blocks.append(blk)
                            continue
                        nb = dict(blk)
                        if nb.get("type") == "tool_use" and isinstance(nb.get("input"), dict):
                            nb["input"] = json.loads(json.dumps(nb["input"], ensure_ascii=False, separators=(",", ":")))
                        elif nm.get("role") == "user" and nb.get("type") == "text" and isinstance(nb.get("text"), str):
                            if len(nb["text"]) > target_len:
                                target_i, target_pi, target_len, orig_text = idx, pidx, len(nb["text"]), nb["text"]
                        new_blocks.append(nb)
                    nm["content"] = new_blocks
                norm_msgs.append(nm)
            payload["messages"] = norm_msgs

        pstats: Optional[Dict[str, Any]] = None
        if not bypass_hdr and target_i >= 0 and target_len >= 4096:
            loop = asyncio.get_running_loop()
            comp_text, pstats = await loop.run_in_executor(
                self.executor,
                self.chunker.compress_prompt,
                orig_text,
                self.bypass_threshold,
                36,
                arena_mode,
                eff_header_first,
            )
            if pstats is not None and not pstats.get("bypass", False):
                payload["messages"] = _replace_message_text(payload["messages"], target_i, target_pi, comp_text)

        is_comp = pstats is not None and not pstats.get("bypass", False)
        self.stats["requests"] += 1
        if is_comp:
            self.stats["compressed_requests"] += 1
            if pstats.get("cache_hit"):
                self.stats["cache_hits"] += 1
            self.stats["total_orig_tokens"] += int(pstats.get("orig_tokens", 0))
            self.stats["total_comp_tokens"] += int(pstats.get("comp_tokens", 0))
            self.stats["total_preprocess_ms"] += float(pstats.get("total_ms", 0.0))
        else:
            self.stats["bypass_requests"] += 1

        up_headers = self._build_headers(request)
        if "x-api-key" in request.headers and "Authorization" not in up_headers:
            up_headers["x-api-key"] = request.headers["x-api-key"]
        if "anthropic-version" in request.headers:
            up_headers["anthropic-version"] = request.headers["anthropic-version"]

        backend = self.pick_backend()
        backend.inflight += 1
        t0 = time.perf_counter()
        resp_headers = {
            "X-Photon-Route": "anthropic_direct",
            "X-Photon-Backend": backend.url,
            "X-Photon-Cache-Hit": "1" if (pstats and pstats.get("cache_hit")) else "0",
        }
        try:
            async with self.session.post(f"{backend.url}/v1/messages", json=payload, headers=up_headers) as upstream:
                if is_stream:
                    sresp = web.StreamResponse(
                        status=upstream.status,
                        headers={**resp_headers, "Content-Type": upstream.headers.get("Content-Type", "text/event-stream")},
                    )
                    await sresp.prepare(request)
                    async for chunk in upstream.content.iter_any():
                        await sresp.write(chunk)
                    await sresp.write_eof()
                    return sresp
                raw = await upstream.read()
                return web.Response(status=upstream.status, body=raw, content_type=upstream.content_type, headers=resp_headers)
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            self.stats["client_disconnects"] += 1
            raise
        finally:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            backend.inflight -= 1
            backend.total_reqs += 1
            backend.total_ms += dt_ms


def create_app(args) -> web.Application:
    api_key = os.environ.get("RADIANCE_API_KEY", "")
    if not api_key:
        key_file = os.environ.get("RADIANCE_KEY_FILE", "")
        if key_file and os.path.exists(key_file):
            with open(key_file, "r", encoding="utf-8") as kf:
                api_key = json.load(kf).get("api_key", "")
    chunker = PhotonV2Chunker(
        backend=args.backend,
        tokenizer_path=args.tokenizer,
        embed_path=args.embed,
        device=args.device,
        cache_max_docs=args.cache_docs,
        enable_bridge_hop=not args.no_bridge_hop,
    )
    print(
        f"[photon-proxy] Chunker ready: backend={chunker.backend} dim={chunker.dim} "
        f"cognitive={args.cognitive_mode} think_T={args.think_temp} ans_T={args.answer_temp} load={chunker.load_s:.2f}s",
        flush=True,
    )
    backends = [u.strip() for u in args.backends.split(",") if u.strip()]
    proxy = PhotonProxyApp(
        backends=backends,
        chunker=chunker,
        api_key=api_key,
        bypass_threshold=args.bypass_threshold,
        workers=args.workers,
        scout_url=args.scout_url or None,
        thinker_url=args.thinker_url or None,
        cognitive_mode=args.cognitive_mode,
        think_temp=args.think_temp,
        answer_temp=args.answer_temp,
        think_budget=args.think_budget,
        force_model=args.force_model,
        header_first=args.header_first,
    )
    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.on_startup.append(proxy.on_startup)
    app.on_cleanup.append(proxy.on_cleanup)
    app.router.add_get("/health", proxy.handle_health)
    app.router.add_get("/photon/stats", proxy.handle_stats)
    app.router.add_get("/v1/models", proxy.handle_models)
    app.router.add_post("/v1/chat/completions", proxy.handle_chat_completions)
    app.router.add_post("/v1/messages", proxy.handle_anthropic_messages)
    return app


def main():
    ap = argparse.ArgumentParser(description="PHOTON v2 / v0.2 Cognitive OpenAI-compatible async proxy for R9700")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--backends", default="http://127.0.0.1:8187")
    ap.add_argument("--backend", default="cpu_256", choices=["cpu_256", "gpu_256", "gpu_2048"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tokenizer", default=os.environ.get("PHOTON_TOKENIZER", "/path/to/model/tokenizer.json"))
    ap.add_argument("--embed", default=os.environ.get("PHOTON_EMBED", "/path/to/model/embed_tokens.bf16"))
    ap.add_argument("--bypass-threshold", type=int, default=2048)
    ap.add_argument("--cache-docs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-bridge-hop", action="store_true")
    ap.add_argument("--header-first", action="store_true", help="Place user query focus ahead of Hopfield skeleton (PHOTON Rebuilt alpha1.4)")
    # v0.2 Cognitive Proxy options
    ap.add_argument("--scout-url", default="")
    ap.add_argument("--thinker-url", default="")
    ap.add_argument("--cognitive-mode", default="off", choices=["off", "auto", "anneal", "scout_thinker", "mapreduce"])
    ap.add_argument("--think-temp", type=float, default=0.75)
    ap.add_argument("--answer-temp", type=float, default=0.0)
    ap.add_argument("--think-budget", type=int, default=512)
    ap.add_argument("--force-model", default="", help="Rewrite upstream model ID (for omp/client compatibility)")
    args = ap.parse_args()
    app = create_app(args)
    web.run_app(app, host=args.host, port=args.port, print=lambda s: print(f"[photon-proxy] {s}", flush=True))


if __name__ == "__main__":
    main()
