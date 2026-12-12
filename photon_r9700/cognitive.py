#!/usr/bin/env python3
"""
photon_r9700/cognitive.py (v0.2.1)
Adaptive 2-GPU Cognitive Orchestrator + Exact-Boundary Dual-Phase Temperature Annealing:
  1. Exact SSE `</think>` Cutoff in Phase 1 (both streaming & non-streaming):
     - Runs Phase 1 at high temperature (0.75, top_p=0.95, top_k=40) via SSE stream.
     - The exact instant Radiance switches from `delta.reasoning_content` to `delta.content`
       (meaning Qwen4's special `</think>` token closed), Phase 1 aborts immediately (zero
       wasted Phase 1 answer tokens and zero duplicate SSE text!).
     - Phase 2 continues via `continue_final_message="content"` + raw `reasoning_content`
       at low temperature (0.0, top_k=1) hitting Radiance's KV prefix cache!
  2. Prefix-Cache-Preserving Concise Discipline when caller `max_tokens <= 220`
     (prevents Qwen4 post-think wide Markdown tables from exhausting tight token budgets).
  3. Scout (GPU 0, T=1) x Thinker (GPU 1, Looped T=3) with Prefix-Cache Early-Exit.
  4. Query-Aware 8-Section 2-GPU Parallel Map-Reduce with answer-first concise Reduce.
"""
import asyncio
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from aiohttp import ClientSession, web

from .chunker import PhotonV2Chunker

_CONCISE_SYS = (
    "Be concise and direct: output the exact requested facts/answers immediately in short "
    "plain bullets or sentences without preamble or wide Markdown tables."
)


def _with_concise_guard(messages: List[Dict[str, Any]], max_tokens: int) -> List[Dict[str, Any]]:
    """
    Applied BEFORE Phase 1 so Phase 1 and Phase 2 share 100% identical prompt prefix
    (zero prefix-cache loss!). Only active when caller asks for a compact reply (<= 220 tok).
    """
    if max_tokens > 220:
        return list(messages)
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system" and isinstance(out[0].get("content"), str):
        if _CONCISE_SYS not in out[0]["content"]:
            out[0]["content"] = out[0]["content"].rstrip() + "\n" + _CONCISE_SYS
    else:
        out.insert(0, {"role": "system", "content": _CONCISE_SYS})
    return out


async def _post_chat(
    session: ClientSession,
    backend_url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
) -> Tuple[Dict[str, Any], float]:
    t0 = time.perf_counter()
    async with session.post(f"{backend_url.rstrip('/')}/v1/chat/completions", json=payload, headers=headers) as resp:
        raw = await resp.read()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status != 200:
            raise RuntimeError(f"Upstream {backend_url} HTTP {resp.status}: {raw.decode('utf-8', errors='ignore')[:300]}")
        return json.loads(raw.decode("utf-8")), dt_ms


async def _stream_phase1_think(
    session: ClientSession,
    backend_url: str,
    headers: Dict[str, str],
    p1_payload: Dict[str, Any],
    forward_sresp: Optional[web.StreamResponse] = None,
) -> Tuple[str, str, int, float, float]:
    """
    Streams Phase 1 (High-Temp Thinking) and aborts the exact instant `delta.content` begins
    (meaning Qwen4's special `</think>` delimiter just closed).
    Returns: (thought_raw, direct_content_if_no_think, think_chunks, wall_ms, ttft_ms)
    """
    payload = dict(p1_payload)
    payload["stream"] = True
    t0 = time.perf_counter()
    ttft_ms = 0.0
    thought_parts: List[str] = []
    direct_parts: List[str] = []
    aborted_on_content = False

    async with session.post(f"{backend_url.rstrip('/')}/v1/chat/completions", json=payload, headers=headers) as up1:
        if up1.status != 200:
            raw = await up1.read()
            raise RuntimeError(f"Upstream {backend_url} Phase1 HTTP {up1.status}: {raw.decode('utf-8', errors='ignore')[:300]}")
        buf = b""
        async for chunk in up1.content.iter_any():
            buf += chunk
            while b"\n" in buf:
                line_b, buf = buf.split(b"\n", 1)
                line = line_b.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except Exception:
                    continue
                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content")
                ct = delta.get("content")
                if ttft_ms == 0.0 and (rc or ct):
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                if rc:
                    thought_parts.append(rc)
                    if forward_sresp is not None:
                        if choices[0].get("finish_reason") is not None:
                            choices[0]["finish_reason"] = None
                        await forward_sresp.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                if ct:
                    if thought_parts:
                        # Exact `</think>` boundary reached! Abort Phase 1 immediately (zero wasted tokens, zero duplicate text!)
                        aborted_on_content = True
                        break
                    else:
                        direct_parts.append(ct)
                        if forward_sresp is not None:
                            await forward_sresp.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
            if aborted_on_content:
                break

    wall_ms = (time.perf_counter() - t0) * 1000.0
    return "".join(thought_parts), "".join(direct_parts), len(thought_parts), wall_ms, ttft_ms


async def dual_phase_anneal_call(
    session: ClientSession,
    backend_url: str,
    headers: Dict[str, str],
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 256,
    think_temp: float = 0.75,
    think_top_p: float = 0.95,
    think_top_k: int = 40,
    think_budget: int = 256,
    answer_temp: float = 0.0,
    answer_top_p: float = 1.0,
    answer_top_k: int = 1,
    reasoning_effort: str = "low",
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Non-streaming Dual-Phase Temperature Annealing with exact `</think>` SSE abort."""
    guarded_msgs = _with_concise_guard(messages, max_tokens)

    p1_payload: Dict[str, Any] = {
        "model": model,
        "messages": guarded_msgs,
        "reasoning_effort": reasoning_effort,
        "thinking_token_budget": think_budget,
        "temperature": think_temp,
        "top_p": think_top_p,
        "top_k": think_top_k,
        "max_tokens": think_budget + 32,
    }
    if seed is not None:
        p1_payload["seed"] = seed

    thought_raw, direct_content, thk_chunks, t1_ms, t1_ttft_ms = await _stream_phase1_think(
        session, backend_url, headers, p1_payload, forward_sresp=None
    )

    if not thought_raw.strip() and direct_content.strip():
        return {
            "id": f"photon-direct-{int(time.time()*1000)}",
            "object": "chat.completion",
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": direct_content.strip()}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": len(direct_content.split()), "total_tokens": 0},
            "anneal_stats": {
                "mode": "direct_fallback",
                "backend": backend_url,
                "think_temp": think_temp,
                "answer_temp": answer_temp,
                "think_wall_ms": round(t1_ms, 1),
                "think_prompt_ms": round(t1_ttft_ms, 1),
                "think_tokens": 0,
                "answer_wall_ms": 0.0,
                "answer_prompt_ms": 0.0,
                "answer_tokens": 0,
            },
        }

    # Phase 2: Low-Temperature Answering (hits Radiance KV prefix cache on context + <think>thought</think>!)
    p2_msgs = list(guarded_msgs) + [
        {"role": "assistant", "reasoning_content": thought_raw, "content": ""}
    ]
    p2_payload: Dict[str, Any] = {
        "model": model,
        "messages": p2_msgs,
        "continue_final_message": "content",
        "reasoning_effort": reasoning_effort,
        "temperature": answer_temp,
        "top_p": answer_top_p,
        "top_k": answer_top_k,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        p2_payload["seed"] = seed

    d2, t2_ms = await _post_chat(session, backend_url, headers, p2_payload)
    msg2 = d2["choices"][0]["message"]
    msg2["reasoning_content"] = thought_raw.strip()
    tm2 = d2.get("timings", {})
    u2 = d2.get("usage", {})

    prompt_tok = int(u2.get("prompt_tokens", 0))
    ans_tok = int(u2.get("completion_tokens", 0))
    comp_tok = thk_chunks + ans_tok
    d2["usage"] = {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "total_tokens": prompt_tok + comp_tok,
        "think_tokens": thk_chunks,
        "answer_tokens": ans_tok,
    }
    d2["anneal_stats"] = {
        "mode": "dual_phase_anneal",
        "backend": backend_url,
        "think_temp": think_temp,
        "answer_temp": answer_temp,
        "think_budget": think_budget,
        "think_wall_ms": round(t1_ms, 1),
        "think_prompt_ms": round(t1_ttft_ms, 1),
        "think_tokens": thk_chunks,
        "answer_wall_ms": round(t2_ms, 1),
        "answer_prompt_ms": round(tm2.get("prompt_ms", 0.0), 1),
        "answer_tokens": u2.get("completion_tokens", 0),
        "answer_decode_tps": round(tm2.get("predicted_per_second", 0.0), 1),
    }
    return d2


async def dual_phase_anneal_stream(
    request: web.Request,
    session: ClientSession,
    backend_url: str,
    headers: Dict[str, str],
    resp_headers: Dict[str, str],
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 256,
    think_temp: float = 0.75,
    think_top_p: float = 0.95,
    think_top_k: int = 40,
    think_budget: int = 256,
    answer_temp: float = 0.0,
    answer_top_p: float = 1.0,
    answer_top_k: int = 1,
    reasoning_effort: str = "low",
    seed: Optional[int] = None,
    usage_patcher: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> web.StreamResponse:
    """
    Live SSE Streaming Dual-Phase Temperature Annealing:
      - Streams ONLY `delta.reasoning_content` during Phase 1 (temp=0.75)
      - Aborts Phase 1 the exact instant `delta.content` begins (zero duplicate text!)
      - Seamlessly streams Phase 2 `delta.content` at temp=0.0 over the same SSE connection!
    """
    guarded_msgs = _with_concise_guard(messages, max_tokens)
    sresp = web.StreamResponse(
        status=200,
        headers={
            **resp_headers,
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
        },
    )
    await sresp.prepare(request)

    p1_payload: Dict[str, Any] = {
        "model": model,
        "messages": guarded_msgs,
        "reasoning_effort": reasoning_effort,
        "thinking_token_budget": think_budget,
        "temperature": think_temp,
        "top_p": think_top_p,
        "top_k": think_top_k,
        "max_tokens": think_budget + 32,
    }
    if seed is not None:
        p1_payload["seed"] = seed

    thought_raw, direct_content, _, _, _ = await _stream_phase1_think(
        session, backend_url, headers, p1_payload, forward_sresp=sresp
    )

    if not thought_raw.strip() and direct_content.strip():
        await sresp.write(b"data: [DONE]\n\n")
        await sresp.write_eof()
        return sresp

    p2_msgs = list(guarded_msgs) + [
        {"role": "assistant", "reasoning_content": thought_raw, "content": ""}
    ]
    p2_payload: Dict[str, Any] = {
        "model": model,
        "messages": p2_msgs,
        "continue_final_message": "content",
        "reasoning_effort": reasoning_effort,
        "temperature": answer_temp,
        "top_p": answer_top_p,
        "top_k": answer_top_k,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if seed is not None:
        p2_payload["seed"] = seed

    async with session.post(f"{backend_url.rstrip('/')}/v1/chat/completions", json=p2_payload, headers=headers) as up2:
        if usage_patcher is not None:
            buf = b""
            async for chunk in up2.content.iter_any():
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
                                if usage_patcher(obj):
                                    raw_line = b"data: " + json.dumps(obj, separators=(",", ":")).encode("utf-8")
                            except Exception:
                                pass
                    await sresp.write(raw_line + eol)
            if buf:
                await sresp.write(buf)
        else:
            async for chunk in up2.content.iter_any():
                await sresp.write(chunk)

    await sresp.write_eof()
    return sresp


async def scout_thinker_2pass(
    session: ClientSession,
    scout_url: str,
    thinker_url: str,
    headers: Dict[str, str],
    chunker: PhotonV2Chunker,
    executor,
    model: str,
    orig_messages: List[Dict[str, Any]],
    target_idx: int,
    orig_prompt: str,
    comp_text_1: str,
    pstats_1: Dict[str, Any],
    max_tokens: int,
    think_temp: float = 0.75,
    answer_temp: float = 0.0,
    think_budget: int = 256,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    t_all = time.perf_counter()

    scout_prompt = (
        comp_text_1
        + "\n\n[SCOUT EVIDENCE CHECK]\n"
        "Inspect the excerpts above and the user's question.\n"
        "- If ALL specific records/codes/facts needed to answer completely are already present above, output ONLY: SUFFICIENT\n"
        "- If ANY referenced ID, ticket, entity, or fact is mentioned or needed but its details are missing from the excerpts, "
        "output ONLY: SEARCH: <up to 6 concise keywords/IDs separated by spaces>"
    )
    scout_msgs = list(orig_messages)
    scout_m = dict(orig_messages[target_idx])
    scout_m["content"] = scout_prompt
    scout_msgs[target_idx] = scout_m

    scout_payload: Dict[str, Any] = {
        "model": model,
        "messages": scout_msgs,
        "reasoning_effort": "none",
        "temperature": 0.1,
        "top_k": 5,
        "max_tokens": 48,
    }
    if seed is not None:
        scout_payload["seed"] = seed

    d_scout, scout_ms = await _post_chat(session, scout_url, headers, scout_payload)
    scout_text = (d_scout["choices"][0]["message"].get("content") or "").strip()

    final_context = comp_text_1
    hop2_stats = None
    search_terms = ""
    if "SUFFICIENT" not in scout_text.upper():
        m = re.search(r"SEARCH\s*:\s*(.+)", scout_text, re.I)
        search_terms = (m.group(1) if m else scout_text).strip()[:240]
        if len(search_terms) >= 3:
            loop = asyncio.get_running_loop()
            prior_l0 = pstats_1.get("_l0_chunks")
            final_context, hop2_stats = await loop.run_in_executor(
                executor,
                chunker.compress_with_extra_query,
                orig_prompt,
                search_terms,
                prior_l0,
            )

    conflict = float(pstats_1.get("conflict_score", 0.0))
    escalate_thinker = (hop2_stats is not None) or (conflict >= 0.72)
    final_backend = thinker_url if escalate_thinker else scout_url

    ans_msgs = list(orig_messages)
    ans_m = dict(orig_messages[target_idx])
    ans_m["content"] = final_context
    ans_msgs[target_idx] = ans_m

    resp = await dual_phase_anneal_call(
        session=session,
        backend_url=final_backend,
        headers=headers,
        model=model,
        messages=ans_msgs,
        max_tokens=max_tokens,
        think_temp=think_temp,
        answer_temp=answer_temp,
        think_budget=think_budget,
        reasoning_effort="low",
        seed=seed,
    )

    resp["cognitive_trace"] = {
        "route": "scout_thinker_2pass" if escalate_thinker else "scout_early_exit",
        "scout_backend": scout_url,
        "final_backend": final_backend,
        "escalated_to_thinker": escalate_thinker,
        "conflict_score": conflict,
        "scout_ms": round(scout_ms, 1),
        "scout_verdict": scout_text[:160],
        "second_hop_triggered": hop2_stats is not None,
        "second_hop_terms": search_terms,
        "second_hop_ms": hop2_stats["total_ms"] if hop2_stats else 0.0,
        "second_hop_cache_hit": hop2_stats["cache_hit"] if hop2_stats else False,
        "final_comp_tokens": hop2_stats["comp_tokens"] if hop2_stats else pstats_1.get("comp_tokens", 0),
        "total_cognitive_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
    }
    return resp


async def mapreduce_2gpu(
    session: ClientSession,
    scout_url: str,
    thinker_url: str,
    headers: Dict[str, str],
    chunker: PhotonV2Chunker,
    executor,
    model: str,
    orig_messages: List[Dict[str, Any]],
    orig_prompt: str,
    max_tokens: int,
    think_temp: float = 0.75,
    answer_temp: float = 0.0,
    think_budget: int = 256,
    n_sections: int = 8,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    t_all = time.perf_counter()
    loop = asyncio.get_running_loop()
    sections, q_text, mr_meta = await loop.run_in_executor(
        executor,
        chunker.build_mapreduce_sections,
        orig_prompt,
        n_sections,
        2400,
    )

    backends = [scout_url, thinker_url] if thinker_url and thinker_url != scout_url else [scout_url]

    async def map_one(sec: Dict[str, Any]) -> Tuple[int, str, float, str]:
        b_url = backends[0] if (len(backends) == 1 or (sec["index"] % 3 != 0)) else backends[1]
        mp = (
            f"Section {sec['index']}/{sec['total']} ({sec['pct_range']} of full document):\n"
            f"{sec['text']}\n\n"
            f"Target Question: {q_text}\n"
            "Extract ONLY the exact facts, distinct zones/subsystems, exact matching event count (integer), and key patterns observed in THIS section relevant to the Target Question. Be ultra-concise (<= 65 words)."
        )
        pl: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": mp}],
            "reasoning_effort": "none",
            "temperature": 0.0,
            "top_k": 1,
            "max_tokens": 120,
        }
        if seed is not None:
            pl["seed"] = seed
        d, dt = await _post_chat(session, b_url, headers, pl)
        txt = (d["choices"][0]["message"].get("content") or "").strip()
        return sec["index"], txt, dt, b_url

    t_map0 = time.perf_counter()
    map_results = await asyncio.gather(*(map_one(s) for s in sections))
    map_wall_ms = (time.perf_counter() - t_map0) * 1000.0
    map_results.sort(key=lambda x: x[0])

    digest_lines = [
        f"[Section {idx}/{len(sections)} ({sections[idx-1]['pct_range']})]: {txt}"
        for idx, txt, _, _ in map_results
    ]
    reduce_prompt = (
        "Below are structured summaries extracted from EVERY section (0% to 100%) of a long document in chronological order.\n\n"
        + "\n\n".join(digest_lines)
        + f"\n\nFinal Question: {q_text}\n"
        "Instructions: State the final answer (or exact summed integer total across all sections) FIRST in 1-2 direct sentences, "
        "followed by brief key points if helpful. Do NOT output wide Markdown tables unless explicitly requested."
    )
    sys_msgs = [
        dict(m) for m in orig_messages
        if isinstance(m, dict) and m.get("role") in ("system", "developer")
    ]
    red_msgs = sys_msgs + [{"role": "user", "content": reduce_prompt}]
    resp = await dual_phase_anneal_call(
        session=session,
        backend_url=scout_url,
        headers=headers,
        model=model,
        messages=red_msgs,
        max_tokens=max_tokens,
        think_temp=think_temp,
        answer_temp=answer_temp,
        think_budget=think_budget,
        reasoning_effort="low",
        seed=seed,
    )

    resp["cognitive_trace"] = {
        "route": "mapreduce_2gpu",
        "n_sections": len(sections),
        "prep_ms": mr_meta["prep_ms"],
        "cache_hit": mr_meta["cache_hit"],
        "total_map_tokens": mr_meta["total_map_tokens"],
        "map_wall_ms": round(map_wall_ms, 1),
        "reduce_backend": scout_url,
        "total_cognitive_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
    }
    return resp
