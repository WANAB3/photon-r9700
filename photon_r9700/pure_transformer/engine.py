#!/usr/bin/env python3
"""
Plan B: Fair Same-Engine Pure Full-Attention Transformer PHOTON v2 Proof
Model: Qwen/Qwen2.5-3B-Instruct (BF16, ROCm SDPA on 1x R9700 GPU 0, uniform YaRN 64K config)
Modes:
  B0: Baseline uncompressed BF16 chunked prefill + full DynamicCache
  B1: PHOTON v1 Fixed-Chunk L2/L3 KV Pyramid + Calibrated Rank-32 Bottleneck (RecGen)
  B2: PHOTON v2 Early-Layer Vertical Prefill + Modern Hopfield Dynamic Chunking
      + Global Modern Hopfield Attractor Energy + Domain-Agnostic Query-Adaptive Router
      + 0-RAM Exact Recompute Restore
"""
import argparse, gc, json, math, os, re, sys, time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from pathlib import Path
_BENCH_DIR = str(Path(__file__).resolve().parents[2] / "benchmarks")
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
import eval_suite_hard as esh

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]{2,}")


def _extract_query_text(prompt: str, max_chars: int = 1200) -> str:
    tail = prompt[-max_chars:].strip()
    parts = [p.strip() for p in re.split(r"\n\s*\n", tail) if p.strip()]
    if len(parts) >= 2 and len(parts[-1]) >= 24:
        return parts[-1]
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    if lines:
        return "\n".join(lines[-3:])
    return tail


def sync():
    torch.cuda.synchronize()


def vram_mib() -> float:
    return torch.cuda.memory_allocated() / (1024 ** 2)


def peak_vram_mib() -> float:
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def kv_cache_mib(cache: DynamicCache) -> float:
    tot = 0
    for layer in cache.layers:
        if layer.keys is not None:
            tot += layer.keys.numel() * layer.keys.element_size()
        if layer.values is not None:
            tot += layer.values.numel() * layer.values.element_size()
    return tot / (1024 ** 2)


def make_chunk_causal_mask(q_len: int, past_len: int, device: torch.device) -> Optional[torch.Tensor]:
    if q_len == 1 or past_len == 0:
        return None
    kv_len = past_len + q_len
    mask = torch.ones((q_len, kv_len), dtype=torch.bool, device=device)
    tri = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=device))
    mask[:, past_len:] = tri
    return mask.unsqueeze(0).unsqueeze(0)


def format_chat(tokenizer, prompt: str) -> torch.Tensor:
    msgs = [
        {"role": "system", "content": "You are a precise technical assistant. Answer directly and accurately based on the provided text."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    return ids


def make_synth_prompt(tokenizer, target_tokens: int, seed: int = 42) -> Tuple[str, torch.Tensor]:
    lines = ["System telemetry archive:\n"]
    zones = ["ap-northeast-1", "us-west-2", "eu-central-1", "ap-southeast-1"]
    subs = ["nvme", "roce", "gpu", "thermal"]
    n_lines = max(20, target_tokens // 24)
    for i in range(n_lines):
        z = zones[i % 4]
        s = subs[(i // 4) % 4]
        lines.append(
            f"[2026-10-{(i%28)+1:02d}T{(i%24):02d}:{(i*7)%60:02d}:00Z] node-{i%64:02d} zone={z} sub={s} "
            f"lat_ms={10 + (i*13)%90} bw_gbps={120 + (i*17)%80} status=OK seq={10000+i}\n"
        )
    q_line = "\nQuestion: Summarize the monitored zones and subsystems in 3 concise sentences."
    prompt = "".join(lines) + q_line
    ids = format_chat(tokenizer, prompt)
    if ids.shape[1] > target_tokens:
        tail = ids[:, -64:]
        head = ids[:, : target_tokens - 64]
        ids = torch.cat([head, tail], dim=1)
    return prompt, ids


@torch.inference_mode()
def greedy_decode_from_logits(
    model,
    first_logits: torch.Tensor,
    cache: DynamicCache,
    start_pos: int,
    max_new_tokens: int,
    eos_ids: set,
) -> Tuple[List[int], float, float]:
    device = first_logits.device
    next_tok = int(torch.argmax(first_logits[:, -1, :], dim=-1).item())
    out = [next_tok]
    if max_new_tokens <= 1 or next_tok in eos_ids:
        return out, 1e-6, 0.0

    sync()
    t0 = time.perf_counter()
    pos = start_pos
    for _ in range(max_new_tokens - 1):
        inp = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        pos_ids = torch.tensor([[pos]], dtype=torch.long, device=device)
        h = model.model.embed_tokens(inp)
        pe = model.model.rotary_emb(h, pos_ids)
        for layer in model.model.layers:
            h = layer(h, attention_mask=None, position_ids=pos_ids, cache=cache, use_cache=True, position_embeddings=pe)
        h = model.model.norm(h)
        logits = model.lm_head(h)
        next_tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        out.append(next_tok)
        pos += 1
        if next_tok in eos_ids:
            break
    sync()
    dt = max(time.perf_counter() - t0, 1e-6)
    gen_steps = max(len(out) - 1, 1)
    return out, dt, gen_steps / dt


# ==============================================================================
# B0: Baseline Uncompressed BF16 Chunked Prefill
# ==============================================================================
@torch.inference_mode()
def run_b0(model, input_ids: torch.Tensor, max_new_tokens: int, eos_ids: set, chunk_size: int = 4096) -> Dict[str, Any]:
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    N = input_ids.shape[1]
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cache = DynamicCache()
    sync()
    t0 = time.perf_counter()
    last_h = None
    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        chunk = input_ids[:, s:e]
        q_len = e - s
        past_len = cache.get_seq_length()
        pos_ids = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
        h = model.model.embed_tokens(chunk)
        pe = model.model.rotary_emb(h, pos_ids)
        mask = make_chunk_causal_mask(q_len, past_len, device)
        for layer in model.model.layers:
            h = layer(h, attention_mask=mask, position_ids=pos_ids, cache=cache, use_cache=True, position_embeddings=pe)
        last_h = h[:, -1:, :]
    logits = model.lm_head(model.model.norm(last_h))
    sync()
    ttft = time.perf_counter() - t0

    out_ids, dec_s, dec_tps = greedy_decode_from_logits(model, logits, cache, N, max_new_tokens, eos_ids)
    kv_mib = kv_cache_mib(cache)
    peak = peak_vram_mib()
    kv_len = cache.get_seq_length()
    del cache, logits, last_h
    torch.cuda.empty_cache()
    return {
        "input_tokens": N,
        "effective_kv_tokens": kv_len,
        "ttft_s": ttft,
        "prefill_tps": N / max(ttft, 1e-6),
        "decode_tps": dec_tps,
        "decode_tokens": len(out_ids),
        "kv_mib": kv_mib,
        "peak_vram_mib": peak,
        "out_ids": out_ids,
    }


# ==============================================================================
# B1: PHOTON v1 Fixed-Chunk L2/L3 KV Pyramid + Calibrated Bottleneck
# ==============================================================================
class PhotonV1Compressor(nn.Module):
    def __init__(self, num_layers: int, n_kv: int, head_dim: int, block: int = 16, rank: int = 32):
        super().__init__()
        self.num_layers = num_layers
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.d_kv = n_kv * head_dim
        self.block = block
        self.k_down = nn.Parameter(torch.randn(num_layers, self.d_kv, rank) * 0.02)
        self.k_up = nn.Parameter(torch.zeros(num_layers, rank, self.d_kv))
        self.v_down = nn.Parameter(torch.randn(num_layers, self.d_kv, rank) * 0.02)
        self.v_up = nn.Parameter(torch.zeros(num_layers, rank, self.d_kv))
        self.k_score = nn.Parameter(torch.zeros(num_layers, block))
        self.v_score = nn.Parameter(torch.zeros(num_layers, block))
        self.rec_proj = nn.Parameter(torch.randn(num_layers, rank, rank) * 0.02 + torch.eye(rank).unsqueeze(0))

    def compress_blocks(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, block: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = block or self.block
        M = k.shape[2]
        nb = M // B
        kf = k[0].transpose(0, 1).reshape(nb, B, self.d_kv)
        vf = v[0].transpose(0, 1).reshape(nb, B, self.d_kv)
        if B == self.block:
            wk = torch.softmax(self.k_score[layer_idx], dim=0).view(1, B, 1)
            wv = torch.softmax(self.v_score[layer_idx], dim=0).view(1, B, 1)
        else:
            wk = torch.full((1, B, 1), 1.0 / B, device=k.device, dtype=k.dtype)
            wv = wk
        km = (kf * wk.to(kf.dtype)).sum(dim=1)
        vm = (vf * wv.to(vf.dtype)).sum(dim=1)
        zk = km @ self.k_down[layer_idx].to(km.dtype)
        zv = vm @ self.v_down[layer_idx].to(vm.dtype)
        kc = km + zk @ self.k_up[layer_idx].to(km.dtype)
        vc = vm + zv @ self.v_up[layer_idx].to(vm.dtype)
        kc = kc.reshape(nb, self.n_kv, self.head_dim).transpose(0, 1).unsqueeze(0)
        vc = vc.reshape(nb, self.n_kv, self.head_dim).transpose(0, 1).unsqueeze(0)
        return kc, vc, zk


def calibrate_b1(model, tokenizer, device: torch.device, steps: int = 80) -> Tuple[PhotonV1Compressor, Dict[str, float]]:
    cfg = model.config
    comp = PhotonV1Compressor(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(comp.parameters(), lr=3e-3, weight_decay=1e-4)

    cal_texts = [
        "Distributed cluster monitoring notes: Storage nodes aggregate telemetry streams every 30 seconds across regional zones. " * 22,
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1\n" * 10,
        "Hierarchical memory compression reduces KV bandwidth by folding older spans into coarse latent slots while keeping recent local context exact. " * 20,
        "In 2026, inference engines increasingly combine RoPE-preserving block compression with adaptive retrieval to handle million-token prompts smoothly. " * 20,
    ]
    cal_batches = [tokenizer(t, return_tensors="pt", truncation=True, max_length=384).input_ids.to(device) for t in cal_texts]

    teachers = []
    with torch.no_grad():
        for ids in cal_batches:
            N = ids.shape[1]
            pref = ids[:, :256]
            suff = ids[:, 256:]
            c_t = DynamicCache()
            pos_p = torch.arange(0, 256, device=device).unsqueeze(0)
            h = model.model.embed_tokens(pref)
            pe = model.model.rotary_emb(h, pos_p)
            for layer in model.model.layers:
                h = layer(h, attention_mask=None, position_ids=pos_p, cache=c_t, use_cache=True, position_embeddings=pe)
            pref_kv = [(layer.keys.detach().clone(), layer.values.detach().clone()) for layer in c_t.layers]
            pos_s = torch.arange(256, N, device=device).unsqueeze(0)
            hs = model.model.embed_tokens(suff)
            pes = model.model.rotary_emb(hs, pos_s)
            mask = make_chunk_causal_mask(suff.shape[1], 256, device)
            for layer in model.model.layers:
                hs = layer(hs, attention_mask=mask, position_ids=pos_s, cache=c_t, use_cache=True, position_embeddings=pes)
            t_logits = model.lm_head(model.model.norm(hs)).detach().float()
            topv, topi = torch.topk(t_logits, k=32, dim=-1)
            teachers.append((suff, pref_kv, topv, topi, N))
            del c_t

    t0 = time.perf_counter()
    kl_start, kl_end, rec_end = 0.0, 0.0, 0.0
    for step in range(steps):
        suff, pref_kv, topv, topi, N = teachers[step % len(teachers)]
        opt.zero_grad()
        c_s = DynamicCache()
        rec_loss = 0.0
        for li in range(cfg.num_hidden_layers):
            k_full, v_full = pref_kv[li]
            k_mid = k_full[:, :, 8:248, :].float()
            v_mid = v_full[:, :, 8:248, :].float()
            kc, vc, zk = comp.compress_blocks(k_mid, v_mid, li, block=16)
            zk_rec = zk @ comp.rec_proj[li]
            rec_loss = rec_loss + (1.0 - F.cosine_similarity(zk, zk_rec, dim=-1).mean())
            k_new = torch.cat([k_full[:, :, :8, :], kc.to(k_full.dtype), k_full[:, :, 248:256, :]], dim=2)
            v_new = torch.cat([v_full[:, :, :8, :], vc.to(v_full.dtype), v_full[:, :, 248:256, :]], dim=2)
            c_s.update(k_new, v_new, li)
        rec_loss = rec_loss / cfg.num_hidden_layers

        pos_s = torch.arange(256, N, device=device).unsqueeze(0)
        hs = model.model.embed_tokens(suff)
        pes = model.model.rotary_emb(hs, pos_s)
        past_len = c_s.get_seq_length()
        mask = make_chunk_causal_mask(suff.shape[1], past_len, device)
        for layer in model.model.layers:
            hs = layer(hs, attention_mask=mask, position_ids=pos_s, cache=c_s, use_cache=True, position_embeddings=pes)
        s_logits = model.lm_head(model.model.norm(hs)).float()
        s_logp = F.log_softmax(s_logits, dim=-1).gather(-1, topi)
        t_p = F.softmax(topv, dim=-1)
        kl = F.kl_div(s_logp, t_p, reduction="batchmean")
        loss = kl + 0.1 * rec_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(comp.parameters(), 1.0)
        opt.step()
        if step == 0:
            kl_start = float(kl.item())
        kl_end = float(kl.item())
        rec_end = float(rec_loss.item())
        del c_s
    sync()
    dt = time.perf_counter() - t0
    comp.eval()
    return comp, {"cal_time_s": round(dt, 2), "kl_start": round(kl_start, 4), "kl_end": round(kl_end, 4), "rec_end": round(rec_end, 4)}


@torch.inference_mode()
def run_b1(
    model,
    comp: PhotonV1Compressor,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_ids: set,
    chunk_size: int = 4096,
    keep_sink: int = 8,
    local_window: int = 128,
    l2_keep_blocks: int = 64,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    N = input_ids.shape[1]
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    n_layers = model.config.num_hidden_layers
    sink_k: List[Optional[torch.Tensor]] = [None] * n_layers
    sink_v: List[Optional[torch.Tensor]] = [None] * n_layers
    l3_k: List[Optional[torch.Tensor]] = [None] * n_layers
    l3_v: List[Optional[torch.Tensor]] = [None] * n_layers
    l2_k: List[Optional[torch.Tensor]] = [None] * n_layers
    l2_v: List[Optional[torch.Tensor]] = [None] * n_layers
    loc_k: List[Optional[torch.Tensor]] = [None] * n_layers
    loc_v: List[Optional[torch.Tensor]] = [None] * n_layers

    def build_cache() -> DynamicCache:
        c = DynamicCache()
        for li in range(n_layers):
            ks = [x for x in (sink_k[li], l3_k[li], l2_k[li], loc_k[li]) if x is not None and x.shape[2] > 0]
            vs = [x for x in (sink_v[li], l3_v[li], l2_v[li], loc_v[li]) if x is not None and x.shape[2] > 0]
            if ks:
                c.update(torch.cat(ks, dim=2), torch.cat(vs, dim=2), li)
        return c

    sync()
    t0 = time.perf_counter()
    last_h = None
    for s in range(0, N, chunk_size):
        e = min(s + chunk_size, N)
        chunk = input_ids[:, s:e]
        q_len = e - s
        pos_ids = torch.arange(s, e, device=device, dtype=torch.long).unsqueeze(0)
        h = model.model.embed_tokens(chunk)
        pe = model.model.rotary_emb(h, pos_ids)

        cache = build_cache()
        past_len = cache.get_seq_length()
        mask = make_chunk_causal_mask(q_len, past_len, device)
        for li, layer in enumerate(model.model.layers):
            h = layer(h, attention_mask=mask, position_ids=pos_ids, cache=cache, use_cache=True, position_embeddings=pe)
            new_k = cache.layers[li].keys[:, :, past_len:, :]
            new_v = cache.layers[li].values[:, :, past_len:, :]
            if sink_k[li] is None:
                take = min(keep_sink, new_k.shape[2])
                sink_k[li] = new_k[:, :, :take, :]
                sink_v[li] = new_v[:, :, :take, :]
                rem_k = new_k[:, :, take:, :]
                rem_v = new_v[:, :, take:, :]
            else:
                rem_k, rem_v = new_k, new_v
            if loc_k[li] is None:
                loc_k[li], loc_v[li] = rem_k, rem_v
            else:
                loc_k[li] = torch.cat([loc_k[li], rem_k], dim=2)
                loc_v[li] = torch.cat([loc_v[li], rem_v], dim=2)

            excess = loc_k[li].shape[2] - local_window
            if excess >= 16:
                evict_n = (excess // 16) * 16
                ek = loc_k[li][:, :, :evict_n, :]
                ev = loc_v[li][:, :, :evict_n, :]
                loc_k[li] = loc_k[li][:, :, evict_n:, :]
                loc_v[li] = loc_v[li][:, :, evict_n:, :]
                kc, vc, _ = comp.compress_blocks(ek.float(), ev.float(), li, block=16)
                kc, vc = kc.to(ek.dtype), vc.to(ev.dtype)
                if l2_k[li] is None:
                    l2_k[li], l2_v[li] = kc, vc
                else:
                    l2_k[li] = torch.cat([l2_k[li], kc], dim=2)
                    l2_v[li] = torch.cat([l2_v[li], vc], dim=2)

                l2_excess = l2_k[li].shape[2] - l2_keep_blocks
                if l2_excess >= 4:
                    fold_n = (l2_excess // 4) * 4
                    fk = l2_k[li][:, :, :fold_n, :]
                    fv = l2_v[li][:, :, :fold_n, :]
                    l2_k[li] = l2_k[li][:, :, fold_n:, :]
                    l2_v[li] = l2_v[li][:, :, fold_n:, :]
                    kc3, vc3, _ = comp.compress_blocks(fk.float(), fv.float(), li, block=4)
                    kc3, vc3 = kc3.to(fk.dtype), vc3.to(fv.dtype)
                    if l3_k[li] is None:
                        l3_k[li], l3_v[li] = kc3, vc3
                    else:
                        l3_k[li] = torch.cat([l3_k[li], kc3], dim=2)
                        l3_v[li] = torch.cat([l3_v[li], vc3], dim=2)
        last_h = h[:, -1:, :]
        del cache

    final_cache = build_cache()
    logits = model.lm_head(model.model.norm(last_h))
    sync()
    ttft = time.perf_counter() - t0

    out_ids, dec_s, dec_tps = greedy_decode_from_logits(model, logits, final_cache, N, max_new_tokens, eos_ids)
    kv_mib = kv_cache_mib(final_cache)
    kv_len = final_cache.get_seq_length()
    peak = peak_vram_mib()
    del final_cache, sink_k, sink_v, l3_k, l3_v, l2_k, l2_v, loc_k, loc_v, logits, last_h
    torch.cuda.empty_cache()
    return {
        "input_tokens": N,
        "effective_kv_tokens": kv_len,
        "ttft_s": ttft,
        "prefill_tps": N / max(ttft, 1e-6),
        "decode_tps": dec_tps,
        "decode_tokens": len(out_ids),
        "kv_mib": kv_mib,
        "peak_vram_mib": peak,
        "out_ids": out_ids,
    }


# ==============================================================================
# B2: PHOTON v2 (Early-Layer Vertical Prefill + Global Modern Hopfield Dynamic
#     Chunking + Domain-Agnostic Query-Adaptive Router + 0-RAM Exact Recompute)
# ==============================================================================
def hopfield_dynamic_chunk(
    h_mid: torch.Tensor,
    c_min: int = 8,
    c_max: int = 24,
    win: int = 16,
    beta: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, np.ndarray]:
    """
    Domain-agnostic Modern Hopfield Energy dynamic segmentation + Global Modern Hopfield Attractor Energy.
    Returns (starts, ends, combined_energy [L], chunk_global_hopfield_energy [C]).
    """
    L = h_mid.shape[0]
    u = F.normalize(h_mid.float(), dim=-1)
    d = torch.zeros(L, device=u.device, dtype=torch.float32)
    if L > 1:
        d[1:] = 1.0 - (u[1:] * u[:-1]).sum(dim=-1)

    half = win // 2
    u_pad = F.pad(u.unsqueeze(0).transpose(1, 2), (half, half), mode="replicate").transpose(1, 2).squeeze(0)
    E_loc = torch.empty(L, device=u.device, dtype=torch.float32)
    step = 8192
    for s in range(0, L, step):
        e = min(s + step, L)
        uw = u_pad[s : e + win].unfold(0, win + 1, 1)
        sim = torch.einsum("ld,ldw->lw", u[s:e], uw)
        E_loc[s:e] = -(1.0 / beta) * torch.logsumexp(beta * sim, dim=-1)

    # Global Modern Hopfield Attractors over the document (K_mem=64, 2 Ramsauer update steps)
    k_mem = min(64, max(4, L // 16))
    # Coarsen into stride-8 reference states for fast attractor refinement
    ref_idx = torch.linspace(0, L - 1, min(4096, L), device=u.device).long()
    U_ref = u[ref_idx]
    mem_idx = torch.linspace(0, U_ref.shape[0] - 1, k_mem, device=u.device).long()
    M = U_ref[mem_idx].clone()
    for _ in range(2):
        attn = torch.softmax(beta * (M @ U_ref.T), dim=-1)
        M = F.normalize(attn @ U_ref, dim=-1)
    E_glob = torch.empty(L, device=u.device, dtype=torch.float32)
    for s in range(0, L, 16384):
        e = min(s + 16384, L)
        E_glob[s:e] = -(1.0 / beta) * torch.logsumexp(beta * (u[s:e] @ M.T), dim=-1)

    d_z = (d - d.mean()) / (d.std() + 1e-6)
    el_z = (E_loc - E_loc.mean()) / (E_loc.std() + 1e-6)
    eg_z = (E_glob - E_glob.mean()) / (E_glob.std() + 1e-6)
    bscore = (0.45 * d_z + 0.35 * el_z + 0.20 * eg_z).cpu().numpy()
    e_comb = 0.5 * el_z + 0.5 * eg_z
    eg_np = E_glob.cpu().numpy()

    thresh = float(np.percentile(bscore, 76))
    starts, ends = [], []
    cur = 0
    while cur < L:
        nxt = min(cur + c_max, L)
        if cur + c_min < nxt:
            seg = bscore[cur + c_min : nxt]
            hits = np.nonzero(seg >= thresh)[0]
            if len(hits) > 0:
                nxt = cur + c_min + int(hits[0])
        starts.append(cur)
        ends.append(nxt)
        cur = nxt

    starts_arr = np.array(starts, dtype=np.int64)
    ends_arr = np.array(ends, dtype=np.int64)
    C = len(starts_arr)
    chunk_hop_e = np.empty(C, dtype=np.float32)
    for ci in range(C):
        chunk_hop_e[ci] = float(eg_np[starts_arr[ci]:ends_arr[ci]].max())
    return starts_arr, ends_arr, e_comb, chunk_hop_e


def query_adaptive_route_b2(
    tokenizer,
    raw_prompt: str,
    input_ids_1d: torch.Tensor,
    h_early: torch.Tensor,
    chunk_h: torch.Tensor,
    chunk_hop_e: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    mid_s: int,
    mid_e: int,
    max_restore_tokens: int = 2400,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    100% Domain-Agnostic Query-Adaptive Hierarchical Router (matching Plan A architecture):
      1. Clean trailing query extraction + case-insensitive lexical IDF over middle text
      2. Global Modern Hopfield Attractor Energy anomaly prior
      3. Multi-probe dense cosine similarity in early-layer hidden space
      4. Entropy-adaptive budget + +-2 chunk neighbor context + 12 uniform global coverage anchors
    """
    N = input_ids_1d.shape[0]
    C = len(starts)
    L_mid = mid_e - mid_s
    if C == 0:
        return [], {"entropy": 0.0, "k_selected_chunks": 0, "num_chunks": 0}

    q_text = _extract_query_text(raw_prompt)
    q_tok_len = max(12, min(160, len(tokenizer.encode(q_text, add_special_tokens=False))))
    # Chat template adds ~5 assistant header tokens at the very end
    q_end = max(mid_e + 4, N - 5)
    q_start = max(mid_e, q_end - q_tok_len)
    q_h = h_early[q_start:q_end].float()

    # 1. Multi-probe dense semantic similarity on GPU
    ch_norm = F.normalize(chunk_h.float(), dim=-1)
    probes = [F.normalize(q_h.mean(dim=0, keepdim=True), dim=-1)]
    Lq = q_h.shape[0]
    for ps in range(0, Lq, 6):
        pe = min(ps + 12, Lq)
        if pe - ps >= 3:
            probes.append(F.normalize(q_h[ps:pe].mean(dim=0, keepdim=True), dim=-1))
    P = torch.cat(probes, dim=0)
    dense_mat = P @ ch_norm.T
    dense_score = (0.55 * dense_mat.max(dim=0).values + 0.45 * dense_mat[0]).cpu().numpy()
    dense_z = (dense_score - dense_score.mean()) / (dense_score.std() + 1e-6)

    # 2. Global Hopfield Energy z-score
    hop_z = (chunk_hop_e - chunk_hop_e.mean()) / (chunk_hop_e.std() + 1e-6)

    # 3. Case-insensitive lexical IDF over decoded mid span (domain-agnostic, immune to BPE space/case splits)
    q_words = list(dict.fromkeys(_WORD_RE.findall(q_text.lower())))
    q_terms_set = set(q_words)
    for w in q_words:
        if "-" in w or "_" in w:
            for p in re.split(r"[-_]", w):
                if len(p) >= 3:
                    q_terms_set.add(p)
    q_terms = sorted(q_terms_set)

    mid_text = tokenizer.decode(input_ids_1d[mid_s:mid_e].cpu().tolist(), skip_special_tokens=False).lower()
    mid_len_chars = max(len(mid_text), 1)
    chunk_end_chars = (ends.astype(np.float64) / max(L_mid, 1)) * mid_len_chars

    lex_score = np.zeros(C, dtype=np.float32)
    rare_term_hits: List[Tuple[float, np.ndarray]] = []
    for term in q_terms:
        cnt = mid_text.count(term)
        if cnt == 0 or cnt > max(200, int(0.15 * C)):
            continue
        pos_list = []
        si = 0
        while True:
            idx = mid_text.find(term, si)
            if idx == -1:
                break
            pos_list.append(idx)
            si = idx + len(term)
            if len(pos_list) >= 512:
                break
        idf = math.log((C + 2.0) / (cnt + 1.0))
        if idf < 1.2:
            continue
        c_hits = np.unique(np.clip(np.searchsorted(chunk_end_chars, pos_list, side="right"), 0, C - 1))
        lex_score[c_hits] += float(idf * idf)
        if cnt <= 32 and idf >= 2.8:
            rare_term_hits.append((idf, c_hits))

    if C >= 5:
        kernel = np.array([0.25, 0.6, 1.0, 0.6, 0.25], dtype=np.float32)
        lex_smooth = np.convolve(lex_score, kernel, mode="same")
    else:
        lex_smooth = lex_score
    lex_z = (
        (lex_smooth - lex_smooth.mean()) / (lex_smooth.std() + 1e-6)
        if lex_smooth.std() > 1e-6
        else np.zeros_like(lex_smooth)
    )

    combined = 0.55 * lex_z + 0.30 * hop_z + 0.15 * dense_z

    # 4. Entropy-adaptive budget
    top_n = min(64, C)
    top_vals = np.sort(combined)[-top_n:]
    probs = np.exp(top_vals - top_vals.max())
    probs /= probs.sum() + 1e-9
    entropy = float(-(probs * np.log(probs + 1e-9)).sum() / max(math.log(top_n), 1e-6))

    selected = set()
    # Priority A: rare query term exact occurrences (+-2 chunks around each hit for full line integrity!)
    rare_term_hits.sort(key=lambda x: -x[0])
    for idf, c_hits in rare_term_hits:
        hit_ord = c_hits[np.argsort(-combined[c_hits])][:8]
        for ci in hit_ord:
            for dci in (-2, -1, 0, 1, 2):
                nc = int(ci) + dci
                if 0 <= nc < C:
                    selected.add(nc)

    # Priority B: Top Global Hopfield Energy anomalies
    hop_order = np.argsort(-chunk_hop_e)
    hop_peaks = []
    for ci in hop_order:
        if len(hop_peaks) >= 8:
            break
        c_int = int(ci)
        if all(abs(c_int - p) > 2 for p in hop_peaks):
            hop_peaks.append(c_int)
            for dci in (-2, -1, 0, 1, 2):
                nc = c_int + dci
                if 0 <= nc < C:
                    selected.add(nc)

    # Priority C: Top combined peaks (entropy-adaptive)
    k_peaks = int(round(12 + 12 * entropy))
    comb_order = np.argsort(-combined)
    peaks = []
    for ci in comb_order:
        if len(peaks) >= k_peaks:
            break
        c_int = int(ci)
        if all(abs(c_int - p) > 2 for p in peaks):
            peaks.append(c_int)
            for dci in (-2, -1, 0, 1, 2):
                nc = c_int + dci
                if 0 <= nc < C:
                    selected.add(nc)

    # Uniform global coverage anchors for summarization
    anchors = set(int(x) for x in np.linspace(0, C - 1, min(16, C), dtype=int))
    selected.update(anchors)

    sel_list = sorted(selected)
    tot_tok = sum(int(ends[c] - starts[c]) for c in sel_list)
    if tot_tok > max_restore_tokens:
        ranked = sorted(sel_list, key=lambda c: (1 if c in anchors else 0, float(combined[c])), reverse=True)
        kept = []
        acc = 0
        for c in ranked:
            ln = int(ends[c] - starts[c])
            if acc + ln <= max_restore_tokens:
                kept.append(c)
                acc += ln
        sel_list = sorted(kept)

    return sel_list, {"entropy": round(entropy, 3), "k_selected_chunks": len(sel_list), "num_chunks": C}


@torch.inference_mode()
def run_b2(
    model,
    tokenizer,
    raw_prompt: str,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_ids: set,
    l_enc: int = 4,
    early_chunk: int = 4096,
    early_overlap: int = 64,
    keep_sink: int = 16,
    query_tail: int = 192,
    bench_recompute: bool = False,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    N = input_ids.shape[1]

    if N <= 1024:
        res = run_b0(model, input_ids, max_new_tokens, eos_ids)
        res["mode_note"] = "short_bypass"
        return res

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    n_layers = model.config.num_hidden_layers
    n_kv = model.config.num_key_value_heads
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    hidden = model.config.hidden_size
    dtype = next(model.parameters()).dtype

    sync()
    t0 = time.perf_counter()

    # 1. Early-Layer (0..l_enc-1) O(N) chunked pass capturing h_early and exact-RoPE early K/V
    h_early = torch.empty((N, hidden), device=device, dtype=dtype)
    early_k = [torch.empty((1, n_kv, N, head_dim), device=device, dtype=dtype) for _ in range(l_enc)]
    early_v = [torch.empty((1, n_kv, N, head_dim), device=device, dtype=dtype) for _ in range(l_enc)]

    step_sz = early_chunk - early_overlap
    s = 0
    while s < N:
        win_s = max(0, s - early_overlap) if s > 0 else 0
        win_e = min(N, s + step_sz if s > 0 else early_chunk)
        keep_off = s - win_s
        chunk = input_ids[:, win_s:win_e]
        pos_ids = torch.arange(win_s, win_e, device=device, dtype=torch.long).unsqueeze(0)
        h = model.model.embed_tokens(chunk)
        pe = model.model.rotary_emb(h, pos_ids)
        c_tmp = DynamicCache()
        for li in range(l_enc):
            h = model.model.layers[li](h, attention_mask=None, position_ids=pos_ids, cache=c_tmp, use_cache=True, position_embeddings=pe)
            early_k[li][:, :, s:win_e, :] = c_tmp.layers[li].keys[:, :, keep_off:, :]
            early_v[li][:, :, s:win_e, :] = c_tmp.layers[li].values[:, :, keep_off:, :]
        h_early[s:win_e] = h[0, keep_off:, :]
        del c_tmp
        s = win_e

    # 2. Modern Hopfield Dynamic Chunking + Global Attractor Energy
    mid_s = keep_sink
    mid_e = max(mid_s + 16, N - query_tail)
    starts, ends, energy, chunk_hop_e = hopfield_dynamic_chunk(h_early[mid_s:mid_e], c_min=8, c_max=24)
    C = len(starts)

    L_mid = mid_e - mid_s
    tok_chunk_idx = torch.empty(L_mid, device=device, dtype=torch.long)
    anchor_pos = torch.empty(C, device=device, dtype=torch.long)
    weights = torch.empty(L_mid, device=device, dtype=torch.float32)
    e_cpu = energy.cpu().numpy()
    for ci in range(C):
        cs, ce = int(starts[ci]), int(ends[ci])
        tok_chunk_idx[cs:ce] = ci
        seg_e = energy[cs:ce]
        weights[cs:ce] = torch.softmax(2.0 * (seg_e - seg_e.max()), dim=0)
        anchor_pos[ci] = mid_s + cs + int(np.argmax(e_cpu[cs:ce]))

    h_mid_w = h_early[mid_s:mid_e].float() * weights.unsqueeze(-1)
    chunk_h = torch.zeros((C, hidden), device=device, dtype=torch.float32)
    chunk_h.index_add_(0, tok_chunk_idx, h_mid_w)
    chunk_h_bf16 = chunk_h.to(dtype)

    # 3. Domain-Agnostic Query-Adaptive Router
    max_rest = min(2600, max(640, int(0.18 * L_mid)))
    routed_chunks, route_meta = query_adaptive_route_b2(
        tokenizer, raw_prompt, input_ids[0], h_early, chunk_h, chunk_hop_e,
        starts, ends, mid_s, mid_e, max_restore_tokens=max_rest,
    )
    routed_set = set(routed_chunks)

    # 4. Chronological mixed-resolution assembly
    h_parts = [h_early[:mid_s]]
    pos_parts = [torch.arange(0, mid_s, device=device, dtype=torch.long)]

    ek_chunks, ev_chunks = [], []
    w_kv = weights.view(1, 1, L_mid, 1)
    for li in range(l_enc):
        km = early_k[li][:, :, mid_s:mid_e, :].float() * w_kv
        vm = early_v[li][:, :, mid_s:mid_e, :].float() * w_kv
        kc = torch.zeros((1, n_kv, C, head_dim), device=device, dtype=torch.float32)
        vc = torch.zeros((1, n_kv, C, head_dim), device=device, dtype=torch.float32)
        kc.index_add_(2, tok_chunk_idx, km)
        vc.index_add_(2, tok_chunk_idx, vm)
        ek_chunks.append(kc.to(dtype))
        ev_chunks.append(vc.to(dtype))

    ek_parts = [[early_k[li][:, :, :mid_s, :]] for li in range(l_enc)]
    ev_parts = [[early_v[li][:, :, :mid_s, :]] for li in range(l_enc)]

    ci = 0
    while ci < C:
        is_r = ci in routed_set
        cj = ci + 1
        while cj < C and (cj in routed_set) == is_r:
            cj += 1
        if is_r:
            gs, ge = mid_s + int(starts[ci]), mid_s + int(ends[cj - 1])
            h_parts.append(h_early[gs:ge])
            pos_parts.append(torch.arange(gs, ge, device=device, dtype=torch.long))
            for li in range(l_enc):
                ek_parts[li].append(early_k[li][:, :, gs:ge, :])
                ev_parts[li].append(early_v[li][:, :, gs:ge, :])
        else:
            h_parts.append(chunk_h_bf16[ci:cj])
            pos_parts.append(anchor_pos[ci:cj])
            for li in range(l_enc):
                ek_parts[li].append(ek_chunks[li][:, :, ci:cj, :])
                ev_parts[li].append(ev_chunks[li][:, :, ci:cj, :])
        ci = cj

    h_parts.append(h_early[mid_e:N])
    pos_parts.append(torch.arange(mid_e, N, device=device, dtype=torch.long))
    for li in range(l_enc):
        ek_parts[li].append(early_k[li][:, :, mid_e:N, :])
        ev_parts[li].append(early_v[li][:, :, mid_e:N, :])

    H_mixed = torch.cat(h_parts, dim=0).unsqueeze(0)
    P_mixed = torch.cat(pos_parts, dim=0).unsqueeze(0)
    M_eff = H_mixed.shape[1]

    cache = DynamicCache()
    for li in range(l_enc):
        cache.update(torch.cat(ek_parts[li], dim=2), torch.cat(ev_parts[li], dim=2), li)
    del early_k, early_v, ek_chunks, ev_chunks, ek_parts, ev_parts, h_early, chunk_h, chunk_h_bf16, h_parts, pos_parts

    # 5. Heavy layers 4..35 run ONLY on H_mixed!
    heavy_chunk = 4096
    last_h = None
    for hs in range(0, M_eff, heavy_chunk):
        he = min(hs + heavy_chunk, M_eff)
        hc = H_mixed[:, hs:he, :]
        pc = P_mixed[:, hs:he]
        q_len = he - hs
        past_len = hs
        pe = model.model.rotary_emb(hc, pc)
        mask = make_chunk_causal_mask(q_len, past_len, device)
        for li in range(l_enc, n_layers):
            hc = model.model.layers[li](hc, attention_mask=mask, position_ids=pc, cache=cache, use_cache=True, position_embeddings=pe)
        last_h = hc[:, -1:, :]

    logits = model.lm_head(model.model.norm(last_h))
    sync()
    ttft = time.perf_counter() - t0

    recompute_ms = None
    if bench_recompute:
        sync()
        tr0 = time.perf_counter()
        rs = min(mid_s, max(0, N // 2 - 256))
        re_end = min(N, rs + 512)
        r_ids = input_ids[:, rs:re_end]
        r_pos = torch.arange(rs, re_end, device=device, dtype=torch.long).unsqueeze(0)
        rh = model.model.embed_tokens(r_ids)
        rpe = model.model.rotary_emb(rh, r_pos)
        c_rec = DynamicCache()
        for layer in model.model.layers:
            rh = layer(rh, attention_mask=None, position_ids=r_pos, cache=c_rec, use_cache=True, position_embeddings=rpe)
        sync()
        recompute_ms = (time.perf_counter() - tr0) * 1000.0
        del c_rec, rh

    out_ids, dec_s, dec_tps = greedy_decode_from_logits(model, logits, cache, N, max_new_tokens, eos_ids)
    kv_mib = kv_cache_mib(cache)
    kv_len = cache.get_seq_length()
    peak = peak_vram_mib()
    del cache, H_mixed, P_mixed, logits, last_h
    torch.cuda.empty_cache()

    res = {
        "input_tokens": N,
        "effective_kv_tokens": kv_len,
        "compression_ratio": round(kv_len / max(N, 1), 4),
        "ttft_s": ttft,
        "prefill_tps": N / max(ttft, 1e-6),
        "decode_tps": dec_tps,
        "decode_tokens": len(out_ids),
        "kv_mib": kv_mib,
        "peak_vram_mib": peak,
        "route_meta": route_meta,
        "out_ids": out_ids,
    }
    if recompute_ms is not None:
        res["zero_ram_recompute_512tok_ms"] = round(recompute_ms, 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/tmp/photon_deep/qwen25_3b")
    ap.add_argument("--out", default="/tmp/photon_deep/results_plan_b.json")
    ap.add_argument("--sweep-lengths", default="1024,4096,16384,32768,65536")
    ap.add_argument("--quality-lengths", default="16K,56K")
    ap.add_argument("--cal-steps", type=int, default=80)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    print(f"[Plan B] Loading {args.model_dir} (BF16, SDPA, uniform YaRN 2x -> 64K) on {torch.cuda.get_device_name(0)}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    cfg = AutoConfig.from_pretrained(args.model_dir)
    cfg.rope_parameters = {"rope_type": "yarn", "rope_theta": float(getattr(cfg, "rope_theta", 1000000.0) or 1000000.0), "factor": 2.0, "original_max_position_embeddings": 32768}
    cfg.max_position_embeddings = 65536
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, config=cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()

    eos_ids = {tokenizer.eos_token_id}
    if hasattr(model.generation_config, "eos_token_id") and model.generation_config.eos_token_id is not None:
        eg = model.generation_config.eos_token_id
        if isinstance(eg, list):
            eos_ids.update(eg)
        else:
            eos_ids.add(int(eg))
    print(f"[Plan B] Loaded! Model VRAM={vram_mib():.1f} MiB, eos={eos_ids}", flush=True)

    print(f"[Plan B] Calibrating B1 PHOTON v1 compressor ({args.cal_steps} steps)...", flush=True)
    comp_b1, cal_info = calibrate_b1(model, tokenizer, device, steps=args.cal_steps)
    print(f"[Plan B] B1 calibration done: {cal_info}", flush=True)

    results: Dict[str, Any] = {"model": args.model_dir, "yarn_64k": True, "b1_calibration": cal_info, "sweep": {}, "quality": {}}

    w_prompt, w_ids = make_synth_prompt(tokenizer, 1024, seed=1)
    _ = run_b0(model, w_ids, 8, eos_ids)
    _ = run_b1(model, comp_b1, w_ids, 8, eos_ids)
    _ = run_b2(model, tokenizer, w_prompt, w_ids, 8, eos_ids)

    sweep_lens = [int(x) for x in args.sweep_lengths.split(",") if x.strip()]
    for L in sweep_lens:
        print(f"\n[Plan B Sweep] Length={L} tokens...", flush=True)
        pr, ids = make_synth_prompt(tokenizer, L, seed=100 + L)
        r0 = run_b0(model, ids, 96, eos_ids)
        r1 = run_b1(model, comp_b1, ids, 96, eos_ids)
        r2 = run_b2(model, tokenizer, pr, ids, 96, eos_ids, bench_recompute=(L == 65536))
        for r in (r0, r1, r2):
            r.pop("out_ids", None)
        kv_red_b1 = (1.0 - r1["kv_mib"] / max(r0["kv_mib"], 1e-6)) * 100.0
        kv_red_b2 = (1.0 - r2["kv_mib"] / max(r0["kv_mib"], 1e-6)) * 100.0
        print(
            f"  B0: TTFT={r0['ttft_s']:6.2f}s  pf={r0['prefill_tps']:7.0f} t/s  dec={r0['decode_tps']:5.1f} t/s  KV={r0['kv_mib']:6.1f} MiB",
            flush=True,
        )
        print(
            f"  B1: TTFT={r1['ttft_s']:6.2f}s  pf={r1['prefill_tps']:7.0f} t/s  dec={r1['decode_tps']:5.1f} t/s  KV={r1['kv_mib']:6.1f} MiB (-{kv_red_b1:.1f}%)",
            flush=True,
        )
        print(
            f"  B2: TTFT={r2['ttft_s']:6.2f}s  pf={r2['prefill_tps']:7.0f} t/s  dec={r2['decode_tps']:5.1f} t/s  KV={r2['kv_mib']:6.1f} MiB (-{kv_red_b2:.1f}%)  ratio={r2.get('compression_ratio')}",
            flush=True,
        )
        results["sweep"][str(L)] = {"B0": r0, "B1": r1, "B2": r2}

    q_lens = [x.strip() for x in args.quality_lengths.split(",") if x.strip()]
    tasks = esh.build_tasks(q_lens)
    for mode in ("B0", "B1", "B2"):
        print(f"\n[Plan B Quality] Running {len(tasks)} tasks for {mode}...", flush=True)
        rows = []
        for t in tasks:
            ids = format_chat(tokenizer, t["prompt"])
            if mode == "B0":
                r = run_b0(model, ids, t["max_tokens"], eos_ids)
            elif mode == "B1":
                r = run_b1(model, comp_b1, ids, t["max_tokens"], eos_ids)
            else:
                r = run_b2(model, tokenizer, t["prompt"], ids, t["max_tokens"], eos_ids)
            text = tokenizer.decode(r.pop("out_ids"), skip_special_tokens=True).strip()
            sc = esh.score_answer(t, text)
            row = {
                "id": t["id"],
                "category": t["category"],
                "length": t["length"],
                "score": sc,
                "metrics": r,
                "answer_preview": text[:240],
            }
            rows.append(row)
            status = "PASS" if sc["pass"] else "FAIL"
            print(
                f"  [{mode}] {t['id']:20s} {status:4s} ({sc['detail']}) | tok={r['input_tokens']:5d}->{r['effective_kv_tokens']:5d} TTFT={r['ttft_s']:5.2f}s dec={r['decode_tps']:5.1f} KV={r['kv_mib']:6.1f}MiB",
                flush=True,
            )
        summ = esh.summarize_results(rows)
        print(f"  [{mode}] SUMMARY: {summ}", flush=True)
        results["quality"][mode] = {"summary": summ, "rows": rows}

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[Plan B] Saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
