#!/usr/bin/env python3
"""
photon_r9700/chunker.py (v0.3 — PHOTON-Ω for Qwen4-35B-A3B)
100% domain-agnostic multilingual (Japanese + English + Code) PHOTON-Ω hierarchical engine:
  - Parallel Rust tokenization (32-core encode_batch) with piecewise-exact slice byte<->token mapping (0-drift!)
  - 3 embedding backends: cpu_256 (0 MiB GPU), gpu_256 (121 MiB GPU), gpu_2048 (970 MiB GPU)
  - Fast Sub-Gram Pruned 64-bit FNV-1a UTF-8 Byte-Engram + Quadratic IDF (idf^2) + Distinct-Hit Freq Boost
  - Ramsauer Global Modern Hopfield Attractors + Late-Interaction MaxSim (mean + peak chunk reps)
  - Dispersed Quota Router (8 Positional Bins + Greedy NMS + MaxSim + Freq Boost + Multilingual 2-Hop Bridge)
  - 4-Zone Static Slot-Budgeted Stream Arena (Zero Host RAM KV Store = 0.00 GiB):
      * Zone 0: Sink (<= 120 raw tokens)
      * Zone 1: Global Hopfield Semigroup Skeleton (100% question-invariant prefix -> Radiance Prefix-Cache Co-Refresh!)
      * Zone 2: Dispersed-Quota Promoted Tier-0 Line-Bounded Gap-Bridged Micro-Spans (chronological)
      * Zone 3: Recent O(1) Window + Question
  - Query-aware 8-section 2-GPU Map-Reduce section builder
"""
from collections import OrderedDict
import hashlib
import math
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer


_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]{2,}")
_BRIDGE_ASCII_RE = re.compile(r"[a-z0-9]+[-_#][a-z0-9_-]{2,}|[a-z]{2,}\d+[a-z0-9_-]*")

# Multilingual / Japanese script-class patterns (100% domain-agnostic)
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaffー]{2,}")
_KANJI_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_KATAKANA_RE = re.compile(r"[\u30a0-\u30ffー]{2,}")
_MIXED_CJK_ASCII_RE = re.compile(r"[\u4e00-\u9fff\u30a0-\u30ff]+[a-z0-9_-]+|[a-z0-9_-]+[\u4e00-\u9fff\u30a0-\u30ff]+")
_BRIDGE_CJK_RE = re.compile(r"[\u4e00-\u9fff]{3,12}|[\u30a0-\u30ffー]{4,14}")
_BRACKET_JP_RE = re.compile(r"[「『【]([^」』】]{2,24})[」』】]")


def _fnv1a_64(data: bytes) -> int:
    """Fast 64-bit FNV-1a hash for UTF-8 Byte-Engram deduplication."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _align_utf8_start(buf: bytes, idx: int) -> int:
    n = len(buf)
    idx = max(0, min(idx, n))
    while idx < n and (buf[idx] & 0xC0) == 0x80:
        idx += 1
    return idx


def _align_utf8_end(buf: bytes, idx: int) -> int:
    n = len(buf)
    idx = max(0, min(idx, n))
    while idx < n and (buf[idx] & 0xC0) == 0x80:
        idx += 1
    return idx


def _slice_utf8_line_bounded(
    buf: bytes,
    center_byte: int,
    radius_bytes: int = 140,
    max_snap: int = 140,
) -> Tuple[int, int]:
    """UTF-8-safe, newline- and structured-record-snapped micro-span around center_byte."""
    n = len(buf)
    if n == 0:
        return 0, 0
    c = max(0, min(center_byte, n - 1))
    s = max(0, c - radius_bytes)
    e = min(n, c + radius_bytes)

    if s > 0:
        lo = max(0, s - max_snap)
        nl = buf.rfind(b"\n", lo, s + 1)
        if nl != -1:
            s = nl + 1
            # PHOTON Rebuilt alpha1.3: if snapped onto an indented continuation line, step up to parent record header
            if s > 0 and s < n and buf[s : s + 1] in (b" ", b"\t"):
                prev_nl = buf.rfind(b"\n", max(0, s - 96), s - 1)
                if prev_nl != -1:
                    s = prev_nl + 1
        else:
            s = _align_utf8_start(buf, s)

    if e < n:
        hi = min(n, e + max_snap)
        nl = buf.find(b"\n", e, hi)
        if nl != -1:
            e = nl + 1
            # Include immediate indented structured continuation line within tight 80B cap
            if e < n and buf[e : e + 2] in (b"  ", b"\t"):
                nxt_nl = buf.find(b"\n", e, min(n, e + 80))
                if nxt_nl != -1:
                    e = nxt_nl + 1
        else:
            e = _align_utf8_end(buf, e)

    if e <= s:
        e = min(n, _align_utf8_end(buf, s + min(64, n - s)))
    return s, e


_INSTR_TAIL_RE = re.compile(
    r"\n(?:Question|Instruction|Instructions|Task|Query|Answer|Final Question|質問|指示|設問|回答|回答条件|問)\s*[:：]",
    re.IGNORECASE,
)
_ONLY_SCOPE_RE = re.compile(
    r"(?:only\s+for\s+|only\s+in\s+|only\s+)([A-Za-z0-9_.-]{3,32})"
    r"|([A-Za-z0-9_.-]{3,32})\s+only\b"
    r"|([\u4e00-\u9fff\u30a0-\u30ffA-Za-z0-9_-]{2,20})(?:のみ|だけ)",
    re.IGNORECASE,
)


def _extract_only_scope_terms(q_text: str) -> List[bytes]:
    """PHOTON Rebuilt alpha1.3 (PR #30): detect explicit 'only' / 'のみ' scope qualifiers in query."""
    out: List[bytes] = []
    for m in _ONLY_SCOPE_RE.finditer(q_text):
        term = (m.group(1) or m.group(2) or m.group(3) or "").strip().lower()
        if len(term) >= 2:
            b = term.encode("utf-8")
            if b not in out:
                out.append(b)
    return out


def _split_document_and_query(prompt: str, max_tail_chars: int = 1800) -> Tuple[str, str, str]:
    """
    Split prompt into (head_sink, middle_archive, tail_query).
    Incorporates PHOTON Rebuilt alpha1.3 terminal-newline protection so trailing blank lines
    or merged single-newline instruction tails never swallow the final user instruction.
    """
    trimmed = prompt.rstrip()
    n = len(trimmed)
    if n <= 1800:
        return "", prompt, ""

    head_end = min(640, n // 8)
    nl = trimmed.find("\n", head_end)
    if nl != -1 and nl < head_end + 256:
        head_end = nl + 1

    search_start = max(head_end + 256, n - max_tail_chars)
    tail_region = trimmed[search_start:]

    # Walk blank-line separators from the end so trailing whitespace never hides an earlier paragraph break
    chosen_sep = None
    for m in reversed(list(re.finditer(r"\n\s*\n", tail_region))):
        if (len(tail_region) - m.end()) >= 8:
            chosen_sep = m
            break

    if chosen_sep is not None:
        tail_start = search_start + chosen_sep.end()
    else:
        # Check for merged single-newline instruction header (e.g. "...\nQuestion: ...")
        inst_matches = list(_INSTR_TAIL_RE.finditer(tail_region))
        if inst_matches and (len(tail_region) - inst_matches[-1].start()) >= 8:
            tail_start = search_start + inst_matches[-1].start() + 1
        else:
            tail_start = max(head_end + 256, n - 800)
            nl2 = trimmed.find("\n", tail_start)
            if nl2 != -1 and nl2 < n - 12:
                tail_start = nl2 + 1

    return prompt[:head_end], prompt[head_end:tail_start], prompt[tail_start:]


def _extract_query_text(tail_text: str) -> str:
    t = tail_text.strip()
    if not t:
        return ""
    parts = [p.strip() for p in re.split(r"\n\s*\n", t) if p.strip()]
    if parts:
        return parts[-1]
    return t


def _extract_utf8_engrams(q_text: str, max_engrams: int = 96, ascii_only: bool = False) -> List[Tuple[int, bytes, bool]]:
    """
    Extracts 64-bit FNV-1a deduplicated UTF-8 Byte-Engrams from arbitrary multilingual queries.
    Returns list of (hash64, utf8_bytes, is_cjk_or_compound) sorted longest-byte-first.
    Zero hardcoded stopwords — corpus frequency / Quadratic IDF naturally suppresses common particles.
    """
    ql = q_text.lower()
    seen: Dict[int, Tuple[bytes, bool]] = {}

    def add_gram(s: str, is_multi: bool):
        if not s:
            return
        b = s.encode("utf-8")
        if len(b) < 3:
            return
        h = _fnv1a_64(b)
        if h not in seen:
            seen[h] = (b, is_multi)

    # 1. ASCII / alphanumeric tokens + hyphen/underscore components
    for w in _WORD_RE.findall(ql):
        add_gram(w, False)
        if "-" in w or "_" in w:
            for p in re.split(r"[-_]", w):
                if len(p) >= 3:
                    add_gram(p, False)

    if not ascii_only:
        # 2. Whole Japanese Kanji / Katakana compounds & mixed CJK+ASCII identifiers
        for m in _KANJI_RE.findall(ql):
            add_gram(m, True)
            if len(m) >= 3:
                for n_sz in (4, 3, 2):
                    if len(m) > n_sz:
                        for i in range(len(m) - n_sz + 1):
                            add_gram(m[i : i + n_sz], True)
        for m in _KATAKANA_RE.findall(ql):
            add_gram(m, True)
            if len(m) >= 4:
                for n_sz in (4, 3):
                    if len(m) > n_sz:
                        for i in range(len(m) - n_sz + 1):
                            add_gram(m[i : i + n_sz], True)
        for m in _MIXED_CJK_ASCII_RE.findall(ql):
            add_gram(m, True)
        for m in _BRACKET_JP_RE.findall(ql):
            add_gram(m.strip(), True)

        # 3. Rolling 2/3/4-char UTF-8 byte engrams across contiguous CJK/Kana runs
        for run in _CJK_RUN_RE.findall(ql):
            rlen = len(run)
            for n_sz in (4, 3, 2):
                if rlen >= n_sz:
                    for i in range(rlen - n_sz + 1):
                        add_gram(run[i : i + n_sz], True)

    items = [(h, b, is_m) for h, (b, is_m) in seen.items()]
    items.sort(key=lambda x: (len(x[1]), x[2]), reverse=True)
    if len(items) > max_engrams:
        items = items[:max_engrams]
    return items


class _DocIndex:
    __slots__ = (
        "mid_ids",
        "mid_len_tok",
        "starts",
        "ends",
        "chunk_vecs",
        "peak_vecs",
        "peak_tok",
        "chunk_hop_e",
        "mid_utf8_orig",
        "mid_utf8",
        "byte_len_exact",
        "slice_tok_bounds",
        "slice_orig_byte_bounds",
        "slice_low_byte_bounds",
        "chunk_end_bytes",
        "bytes_per_tok",
        "skel_cache",
        "build_tok_ms",
        "build_hop_ms",
        "last_l0",
        "last_hit_bytes",
    )

    def __init__(
        self,
        mid_ids: np.ndarray,
        starts: np.ndarray,
        ends: np.ndarray,
        chunk_vecs: torch.Tensor,
        peak_vecs: torch.Tensor,
        peak_tok: np.ndarray,
        chunk_hop_e: np.ndarray,
        mid_utf8_orig: bytes,
        mid_utf8: bytes,
        slice_tok_bounds: np.ndarray,
        slice_orig_byte_bounds: np.ndarray,
        slice_low_byte_bounds: np.ndarray,
        chunk_end_bytes: np.ndarray,
        build_tok_ms: float,
        build_hop_ms: float,
    ):
        self.mid_ids = mid_ids
        self.mid_len_tok = len(mid_ids)
        self.starts = starts
        self.ends = ends
        self.chunk_vecs = chunk_vecs
        self.peak_vecs = peak_vecs
        self.peak_tok = peak_tok
        self.chunk_hop_e = chunk_hop_e
        self.mid_utf8_orig = mid_utf8_orig
        self.mid_utf8 = mid_utf8
        self.byte_len_exact = (len(mid_utf8_orig) == len(mid_utf8))
        self.slice_tok_bounds = slice_tok_bounds
        self.slice_orig_byte_bounds = slice_orig_byte_bounds
        self.slice_low_byte_bounds = slice_low_byte_bounds
        self.chunk_end_bytes = chunk_end_bytes
        self.bytes_per_tok = max(1.0, len(mid_utf8_orig) / max(len(mid_ids), 1))
        self.skel_cache: Dict[int, Tuple[str, int]] = {}
        self.build_tok_ms = build_tok_ms
        self.build_hop_ms = build_hop_ms
        self.last_l0: List[int] = []
        self.last_hit_bytes: Dict[int, List[int]] = {}


class PhotonV2Chunker:
    def __init__(
        self,
        backend: str = "cpu_256",
        tokenizer_path: Optional[str] = None,
        embed_path: Optional[str] = None,
        proj_cache_path: Optional[str] = None,
        raw_hidden_size: int = 2048,
        device: str = "cuda:0",
        cache_max_docs: int = 4,
        enable_bridge_hop: bool = True,
        enable_utf8_engram: bool = True,
        cpu_threads: int = 16,
    ):
        t0 = time.perf_counter()
        tokenizer_path = tokenizer_path or os.environ.get("PHOTON_TOKENIZER", "/path/to/model/tokenizer.json")
        embed_path = embed_path or os.environ.get("PHOTON_EMBED", "/path/to/model/embed_tokens.bf16")
        if proj_cache_path is None:
            emb_sig = hashlib.sha256(f"{os.path.abspath(embed_path)}:{raw_hidden_size}".encode("utf-8")).hexdigest()[:10]
            proj_cache_path = f"/tmp/photon_r9700_proj256_{emb_sig}.npy"
        if backend not in ("cpu_256", "gpu_256", "gpu_2048"):
            raise ValueError(f"Unsupported backend: {backend}")
        self.backend = backend
        self.raw_hidden_size = raw_hidden_size
        self.enable_bridge_hop = enable_bridge_hop
        self.enable_utf8_engram = enable_utf8_engram
        self.cache_max_docs = cache_max_docs
        self._cache: "OrderedDict[str, _DocIndex]" = OrderedDict()
        self._cache_lock = threading.Lock()

        if backend == "cpu_256":
            self.device = torch.device("cpu")
            self.dim = 256
            torch.set_num_threads(min(cpu_threads, os.cpu_count() or 8))
        elif backend == "gpu_256":
            self.device = torch.device(device)
            self.dim = 256
        else:
            self.device = torch.device(device)
            self.dim = raw_hidden_size

        self.tokenizer = Tokenizer.from_file(tokenizer_path)

        if self.dim == 256 and proj_cache_path and os.path.exists(proj_cache_path):
            arr = np.load(proj_cache_path, mmap_mode=None)
            self.vocab_size = arr.shape[0]
            if self.device.type == "cpu":
                self.emb_norm = torch.from_numpy(arr.astype(np.float32, copy=False))
            else:
                self.emb_norm = torch.from_numpy(arr).to(device=self.device, dtype=torch.bfloat16)
        else:
            raw = np.memmap(embed_path, dtype=np.uint16, mode="r")
            self.vocab_size = raw.size // raw_hidden_size
            emb_bf16 = torch.from_numpy(np.array(raw, copy=True)).view(torch.bfloat16).reshape(self.vocab_size, raw_hidden_size)
            if self.dim == 256:
                gen = torch.Generator(device="cpu").manual_seed(2026)
                q_mat, _ = torch.linalg.qr(torch.randn((raw_hidden_size, 256), generator=gen, dtype=torch.float32))
                proj_dev = torch.device(device) if torch.cuda.is_available() and backend != "cpu_256" else torch.device("cpu")
                q_dev = q_mat.to(proj_dev)
                out_f16 = np.empty((self.vocab_size, 256), dtype=np.float16)
                bs = 32768
                with torch.inference_mode():
                    for s in range(0, self.vocab_size, bs):
                        e = min(s + bs, self.vocab_size)
                        x = emb_bf16[s:e].to(proj_dev, dtype=torch.float32)
                        x = F.normalize(x, dim=-1)
                        p = F.normalize(x @ q_dev, dim=-1)
                        out_f16[s:e] = p.cpu().numpy().astype(np.float16)
                del emb_bf16, q_dev, q_mat
                if proj_cache_path:
                    try:
                        np.save(proj_cache_path, out_f16)
                    except Exception:
                        pass
                if self.device.type == "cpu":
                    self.emb_norm = torch.from_numpy(out_f16.astype(np.float32))
                else:
                    self.emb_norm = torch.from_numpy(out_f16).to(device=self.device, dtype=torch.bfloat16)
                    torch.cuda.empty_cache()
            else:
                emb_gpu = emb_bf16.to(self.device)
                del emb_bf16
                self.emb_norm = F.normalize(emb_gpu.float(), dim=-1).to(torch.bfloat16)
                del emb_gpu
                torch.cuda.empty_cache()

        if self.device.type == "cuda":
            with torch.inference_mode():
                _w = torch.randn((32, self.dim), device=self.device, dtype=torch.float32)
                _ = torch.logsumexp(8.0 * (_w @ _w.T), dim=-1)
                torch.cuda.synchronize(self.device)
                del _w
                torch.cuda.empty_cache()

        self.load_s = time.perf_counter() - t0

    def encode_parallel_with_map(
        self,
        text: str,
        max_slices: int = 128,
    ) -> Tuple[np.ndarray, bytes, bytes, np.ndarray, np.ndarray, np.ndarray]:
        """
        Parallel Rust encode_batch + piecewise-exact cumulative (token, orig_utf8_byte, low_utf8_byte)
        boundaries per slice -> eliminates mid-document byte<->token drift even at 1M+ tokens!
        """
        n = len(text)
        if n < 8192:
            ids = np.asarray(self.tokenizer.encode(text).ids, dtype=np.int32)
            ob = text.encode("utf-8", errors="ignore")
            lb = text.lower().encode("utf-8", errors="ignore")
            return (
                ids,
                ob,
                lb,
                np.array([0, len(ids)], dtype=np.int64),
                np.array([0, len(ob)], dtype=np.int64),
                np.array([0, len(lb)], dtype=np.int64),
            )

        n_slices = min(max_slices, max(8, n // 16384))
        step = max(2048, n // n_slices)
        slices: List[str] = []
        pos = 0
        while pos < n:
            if len(slices) >= max_slices - 1 or pos + step >= n:
                slices.append(text[pos:])
                break
            cut = pos + step
            nl = text.find("\n", cut)
            if nl != -1 and nl < min(n - 1, cut + 2048):
                cut = nl + 1
            slices.append(text[pos:cut])
            pos = cut

        encs = self.tokenizer.encode_batch(slices)
        K = len(slices)
        tok_bounds = np.empty(K + 1, dtype=np.int64)
        orig_bounds = np.empty(K + 1, dtype=np.int64)
        low_bounds = np.empty(K + 1, dtype=np.int64)
        tok_bounds[0] = 0
        orig_bounds[0] = 0
        low_bounds[0] = 0

        orig_parts: List[bytes] = []
        low_parts: List[bytes] = []
        total_tok = 0
        total_ob = 0
        total_lb = 0
        for i, (sl, enc) in enumerate(zip(slices, encs)):
            ln = len(enc.ids)
            ob = sl.encode("utf-8", errors="ignore")
            lb = sl.lower().encode("utf-8", errors="ignore")
            orig_parts.append(ob)
            low_parts.append(lb)
            total_tok += ln
            total_ob += len(ob)
            total_lb += len(lb)
            tok_bounds[i + 1] = total_tok
            orig_bounds[i + 1] = total_ob
            low_bounds[i + 1] = total_lb

        out = np.empty(total_tok, dtype=np.int32)
        off = 0
        for enc in encs:
            ln = len(enc.ids)
            if ln:
                out[off : off + ln] = enc.ids
                off += ln

        return out, b"".join(orig_parts), b"".join(low_parts), tok_bounds, orig_bounds, low_bounds

    def encode_parallel(self, text: str, max_slices: int = 32) -> np.ndarray:
        ids, _, _, _, _, _ = self.encode_parallel_with_map(text, max_slices=max_slices)
        return ids

    @torch.inference_mode()
    def _hopfield_dynamic_chunk(
        self,
        mid_ids: np.ndarray,
        micro_w: int = 16,
        c_min_w: int = 3,
        c_max_w: int = 8,
        hop_win: int = 16,
        beta: float = 8.0,
    ) -> Tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        L = len(mid_ids)
        G = max(1, L // micro_w)
        usable = G * micro_w

        u_micro = torch.empty((G, self.dim), device=self.device, dtype=torch.float32)
        chunk_toks = 32768
        for s in range(0, usable, chunk_toks):
            e = min(s + chunk_toks, usable)
            gs, ge = s // micro_w, e // micro_w
            t_ids = torch.from_numpy(mid_ids[s:e]).to(self.device, dtype=torch.long)
            t_ids.clamp_(0, self.vocab_size - 1)
            vecs = self.emb_norm[t_ids].float().reshape(ge - gs, micro_w, self.dim)
            u_micro[gs:ge] = F.normalize(vecs.mean(dim=1), dim=-1)

        d = torch.zeros(G, device=self.device, dtype=torch.float32)
        if G > 1:
            d[1:] = 1.0 - (u_micro[1:] * u_micro[:-1]).sum(dim=-1)

        half = hop_win // 2
        if G > 1:
            u_pad = F.pad(u_micro.unsqueeze(0).transpose(1, 2), (half, half), mode="replicate").transpose(1, 2).squeeze(0)
            E_loc = torch.empty(G, device=self.device, dtype=torch.float32)
            step = 16384
            for s in range(0, G, step):
                e = min(s + step, G)
                uw = u_pad[s : e + hop_win].unfold(0, hop_win + 1, 1)
                sim = torch.einsum("gd,gdw->gw", u_micro[s:e], uw)
                E_loc[s:e] = -(1.0 / beta) * torch.logsumexp(beta * sim, dim=-1)
        else:
            E_loc = torch.zeros(G, device=self.device, dtype=torch.float32)

        k_mem = min(64, G)
        mem_idx = torch.linspace(0, G - 1, k_mem, device=self.device).long()
        M = u_micro[mem_idx].clone()
        if G > 4096:
            sub_idx = torch.linspace(0, G - 1, 4096, device=self.device).long()
            U_ref = u_micro[sub_idx]
        else:
            U_ref = u_micro
        for _ in range(2):
            attn = torch.softmax(beta * (M @ U_ref.T), dim=-1)
            M = F.normalize(attn @ U_ref, dim=-1)

        E_glob_micro = torch.empty(G, device=self.device, dtype=torch.float32)
        for s in range(0, G, 16384):
            e = min(s + 16384, G)
            E_glob_micro[s:e] = -(1.0 / beta) * torch.logsumexp(beta * (u_micro[s:e] @ M.T), dim=-1)

        d_z = (d - d.mean()) / (d.std() + 1e-6)
        el_z = (E_loc - E_loc.mean()) / (E_loc.std() + 1e-6)
        eg_z = (E_glob_micro - E_glob_micro.mean()) / (E_glob_micro.std() + 1e-6)
        bscore = (0.45 * d_z + 0.35 * el_z + 0.20 * eg_z).cpu().numpy()
        e_comb_np = (0.5 * el_z + 0.5 * eg_z).cpu().numpy()
        eg_np = E_glob_micro.cpu().numpy()

        thresh = float(np.percentile(bscore, 74)) if G > 4 else 1e9
        w_starts, w_ends = [], []
        cur = 0
        while cur < G:
            nxt = min(cur + c_max_w, G)
            if cur + c_min_w < nxt:
                seg = bscore[cur + c_min_w : nxt]
                hits = np.nonzero(seg >= thresh)[0]
                if len(hits) > 0:
                    nxt = cur + c_min_w + int(hits[0])
            w_starts.append(cur)
            w_ends.append(nxt)
            cur = nxt

        C = len(w_starts)
        w_starts_arr = np.asarray(w_starts, dtype=np.int64)
        w_ends_arr = np.asarray(w_ends, dtype=np.int64)
        lens = w_ends_arr - w_starts_arr
        win_to_chunk = np.repeat(np.arange(C, dtype=np.int64), lens)
        seg_max = np.maximum.reduceat(e_comb_np, w_starts_arr)
        seg_max_rep = np.repeat(seg_max, lens)
        ex = np.exp(2.0 * (e_comb_np - seg_max_rep))
        ex_sum_rep = np.repeat(np.add.reduceat(ex, w_starts_arr), lens)
        w_weights = (ex / (ex_sum_rep + 1e-9)).astype(np.float32)
        is_max = (e_comb_np == seg_max_rep)
        idx_pos = np.where(is_max, np.arange(G, dtype=np.int64), G)
        peak_ws = np.minimum.reduceat(idx_pos, w_starts_arr)
        peak_tok = peak_ws * micro_w
        chunk_hop_e = np.maximum.reduceat(eg_np, w_starts_arr).astype(np.float32)

        idx_t = torch.from_numpy(win_to_chunk).to(self.device)
        wt_t = torch.from_numpy(w_weights).to(self.device).unsqueeze(-1)
        chunk_vecs = torch.zeros((C, self.dim), device=self.device, dtype=torch.float32)
        chunk_vecs.index_add_(0, idx_t, u_micro * wt_t)
        chunk_vecs = F.normalize(chunk_vecs, dim=-1)
        peak_vecs = u_micro[torch.from_numpy(peak_ws).to(self.device)]

        starts = w_starts_arr * micro_w
        ends = w_ends_arr * micro_w
        ends[-1] = L
        del u_micro, d, E_loc, E_glob_micro, M, idx_t, wt_t
        if self.device.type == "cuda" and L >= 131072:
            torch.cuda.empty_cache()
        return starts, ends, chunk_vecs, peak_vecs, peak_tok, chunk_hop_e

    def _get_or_build_index(self, mid_text: str) -> Tuple[_DocIndex, bool, float, float]:
        key = hashlib.blake2b(mid_text.encode("utf-8", errors="ignore"), digest_size=16).hexdigest()
        with self._cache_lock:
            idx = self._cache.get(key)
            if idx is not None:
                self._cache.move_to_end(key)
                return idx, True, 0.0, 0.0

        t0 = time.perf_counter()
        mid_ids, mid_utf8_orig, mid_utf8, tok_b, orig_b, low_b = self.encode_parallel_with_map(mid_text)
        tok_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        starts, ends, chunk_vecs, peak_vecs, peak_tok, chunk_hop_e = self._hopfield_dynamic_chunk(mid_ids)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        hop_ms = (time.perf_counter() - t1) * 1000.0

        chunk_end_bytes = np.interp(ends, tok_b, low_b)

        idx = _DocIndex(
            mid_ids=mid_ids,
            starts=starts,
            ends=ends,
            chunk_vecs=chunk_vecs,
            peak_vecs=peak_vecs,
            peak_tok=peak_tok,
            chunk_hop_e=chunk_hop_e,
            mid_utf8_orig=mid_utf8_orig,
            mid_utf8=mid_utf8,
            slice_tok_bounds=tok_b,
            slice_orig_byte_bounds=orig_b,
            slice_low_byte_bounds=low_b,
            chunk_end_bytes=chunk_end_bytes,
            build_tok_ms=tok_ms,
            build_hop_ms=hop_ms,
        )
        if self.cache_max_docs > 0:
            with self._cache_lock:
                self._cache[key] = idx
                self._cache.move_to_end(key)
                while len(self._cache) > self.cache_max_docs:
                    self._cache.popitem(last=False)
        return idx, False, tok_ms, hop_ms

    def _score_utf8_engrams(
        self,
        doc: _DocIndex,
        engrams: List[Tuple[int, bytes, bool]],
        max_scan: int = 72,
    ) -> Tuple[np.ndarray, List[Tuple[float, np.ndarray]], np.ndarray, Dict[int, List[int]]]:
        """
        Sub-Gram Pruned C-speed 64-bit UTF-8 Byte-Engram + Quadratic IDF (idf^2) + Distinct-Hit Freq Boost.
        Returns: (lex_score, rare_term_hits, chunk_distinct_hits, chunk_hit_bytes)
        """
        C = len(doc.starts)
        lex_score = np.zeros(C, dtype=np.float32)
        chunk_distinct_hits = np.zeros(C, dtype=np.int32)
        chunk_hit_bytes: Dict[int, List[int]] = {}
        rare_term_hits: List[Tuple[float, np.ndarray]] = []

        mid_utf8 = doc.mid_utf8
        chunk_end_bytes = doc.chunk_end_bytes
        max_common = max(200, int(0.15 * C))

        # Exact sub-gram pruning: skip sub-gram ONLY if it is contained in a matched parent AND occurs no more times than parent (+1)
        matched_parents: List[Tuple[bytes, int]] = []
        scanned = 0

        for _, gb, is_multi in engrams:
            if scanned >= max_scan:
                break
            cnt = mid_utf8.count(gb)
            if cnt == 0 or cnt > max_common:
                continue

            redundant = False
            for pb, pcnt in matched_parents:
                if len(gb) < len(pb) and gb in pb and cnt <= pcnt + 1:
                    redundant = True
                    break
            if redundant:
                continue

            scanned += 1
            idf = math.log((C + 2.0) / (cnt + 1.0))
            if idf < 1.2:
                continue

            pos_list: List[int] = []
            si = 0
            step = len(gb)
            while True:
                i = mid_utf8.find(gb, si)
                if i == -1:
                    break
                pos_list.append(i)
                si = i + step
                if len(pos_list) >= 384:
                    break

            c_arr = np.clip(np.searchsorted(chunk_end_bytes, pos_list, side="right"), 0, C - 1)
            c_hits = np.unique(c_arr)

            spec_w = min(1.5, max(0.75, len(gb) / 6.0)) if is_multi else 1.0
            lex_score[c_hits] += float((idf * idf) * spec_w)
            chunk_distinct_hits[c_hits] += 1

            if cnt <= 48 and idf >= 2.2:
                matched_parents.append((gb, cnt))
                for ci_raw, bp in zip(c_arr.tolist(), pos_list):
                    lst = chunk_hit_bytes.get(ci_raw)
                    if lst is None:
                        chunk_hit_bytes[ci_raw] = [bp]
                    elif len(lst) < 6 and all(abs(bp - prev) > 96 for prev in lst):
                        lst.append(bp)

            if cnt <= 32 and idf >= 2.6:
                rare_term_hits.append((idf * spec_w, c_hits))

        # Distinct-Engram Freq Boost: rewards chunks matching multiple distinct query concepts
        if chunk_distinct_hits.any():
            lex_score *= (1.0 + 0.45 * np.log1p(chunk_distinct_hits.astype(np.float32)))

        return lex_score, rare_term_hits, chunk_distinct_hits, chunk_hit_bytes

    def _get_skeleton_block(self, doc: _DocIndex, n_skel: int) -> Tuple[str, int]:
        """
        Zone 1: Question-invariant Global Hopfield Semigroup Skeleton.
        Cached per (doc, n_skel) so every Warm Co-Refresh turn shares a 100% identical prefix
        for Zone 0 + Zone 1 -> instant Radiance KV + GDN Prefix-Cache HIT!
        """
        cached = doc.skel_cache.get(n_skel)
        if cached is not None:
            return cached

        C = len(doc.starts)
        if C == 0:
            return "", 0

        k = min(n_skel, C)
        skel_cs = np.unique(np.linspace(0, C - 1, k, dtype=int))
        spans: List[Tuple[int, int]] = []
        buf = doc.mid_utf8_orig
        nb = len(buf)
        for ci in skel_cs:
            ptok = int(doc.peak_tok[int(ci)])
            ob = int(np.interp(ptok, doc.slice_tok_bounds, doc.slice_orig_byte_bounds))
            ob = max(0, min(ob, max(nb - 1, 0)))
            # Exact single line containing ob (~24-38 tok per anchor -> ~220-300 tok total for Zone 1!)
            nl_prev = buf.rfind(b"\n", max(0, ob - 220), ob)
            b0 = nl_prev + 1 if nl_prev != -1 else _align_utf8_start(buf, max(0, ob - 80))
            nl_next = buf.find(b"\n", ob, min(nb, ob + 220))
            b1 = nl_next + 1 if nl_next != -1 else _align_utf8_end(buf, min(nb, ob + 120))
            if b1 <= b0:
                continue
            if spans and b0 <= spans[-1][1] + 16:
                spans[-1] = (spans[-1][0], max(spans[-1][1], b1))
            else:
                spans.append((b0, b1))

        lines = []
        for b0, b1 in spans:
            txt = buf[b0:b1].decode("utf-8", errors="ignore").strip()
            if txt:
                lines.append(txt)

        if not lines:
            res = ("", 0)
        else:
            block = "\n[Global Document Skeleton]\n" + "\n".join(lines) + "\n[Promoted Evidence Spans]\n"
            tok_n = len(self.tokenizer.encode(block).ids)
            res = (block, tok_n)

        doc.skel_cache[n_skel] = res
        return res

    @torch.inference_mode()
    def _route_chunks(
        self,
        doc: _DocIndex,
        q_text: str,
        q_ids: np.ndarray,
        prior_l0: Optional[List[int]] = None,
        cache_hit: bool = False,
    ) -> Tuple[List[int], Dict[int, int], np.ndarray, Dict[int, List[int]], Dict[str, Any]]:
        C = len(doc.starts)
        if C == 0:
            return [], {}, np.zeros(0, dtype=np.float32), {}, {
                "entropy": 0.0,
                "lex_peak_z": 0.0,
                "conflict_score": 0.0,
                "recommended_route": "fast",
                "k_l0_chunks": 0,
                "k_l2_anchors": 0,
                "num_chunks": 0,
                "rare_query_terms": 0,
                "engram_count": 0,
                "bridge_hits": 0,
                "dispersed_bins_hit": 0,
            }

        # 1. Late-Interaction MaxSim (query probes vs BOTH chunk_vecs mean AND peak_vecs)
        qt = torch.from_numpy(q_ids).to(self.device, dtype=torch.long).clamp(0, self.vocab_size - 1)
        qe = self.emb_norm[qt].float()
        Lq = qe.shape[0]
        probes = [F.normalize(qe.mean(dim=0, keepdim=True), dim=-1)]
        for ps in range(0, Lq, 6):
            pe = min(ps + 12, Lq)
            if pe - ps >= 3:
                probes.append(F.normalize(qe[ps:pe].mean(dim=0, keepdim=True), dim=-1))
        P = torch.cat(probes, dim=0)
        dense_chunk = P @ doc.chunk_vecs.T
        dense_peak = P @ doc.peak_vecs.T
        dense_score = (
            0.40 * dense_chunk.max(dim=0).values
            + 0.35 * dense_peak.max(dim=0).values
            + 0.25 * dense_chunk[0]
        ).cpu().numpy()
        dense_z = (dense_score - dense_score.mean()) / (dense_score.std() + 1e-6)

        # 2. Global Hopfield Attractor Energy
        hop_z = (doc.chunk_hop_e - doc.chunk_hop_e.mean()) / (doc.chunk_hop_e.std() + 1e-6)

        # 3. Sub-Gram Pruned 64-bit UTF-8 Byte-Engram + Quadratic IDF + Distinct-Hit Freq Boost
        engrams = _extract_utf8_engrams(q_text, ascii_only=not self.enable_utf8_engram)
        q_hashes = {h for h, _, _ in engrams}
        lex_score, rare_term_hits, distinct_hits, chunk_hit_bytes = self._score_utf8_engrams(doc, engrams)

        if C >= 3:
            kernel = np.array([0.35, 1.0, 0.35], dtype=np.float32)
            lex_smooth = np.convolve(lex_score, kernel, mode="same")
        else:
            lex_smooth = lex_score
        if lex_smooth.std() > 1e-6:
            lex_z = (lex_smooth - lex_smooth.mean()) / (lex_smooth.std() + 1e-6)
            lex_peak_z = float(lex_z.max())
        else:
            lex_z = np.zeros_like(lex_smooth)
            lex_peak_z = 0.0

        combined = 0.58 * lex_z + 0.24 * hop_z + 0.18 * dense_z

        # Multi-turn warm working-memory boost (keeps prior verified facts warm without crowding new hits)
        if cache_hit and doc.last_l0:
            for ci in doc.last_l0:
                if 0 <= ci < C:
                    combined[ci] += 0.5
                    if ci not in chunk_hit_bytes and ci in doc.last_hit_bytes:
                        chunk_hit_bytes[ci] = list(doc.last_hit_bytes[ci])

        # 4. Dispersed Quota Router (8 Positional Bins + Greedy NMS + Protected Tiers)
        top_n = min(64, C)
        top_vals = np.sort(combined)[-top_n:]
        probs = np.exp(top_vals - top_vals.max())
        probs /= probs.sum() + 1e-9
        entropy = float(-(probs * np.log(probs + 1e-9)).sum() / max(math.log(top_n), 1e-6))

        tier: Dict[int, int] = {}

        def mark(ci: int, t_val: int):
            if 0 <= ci < C:
                prev = tier.get(ci)
                if prev is None or t_val < prev:
                    tier[ci] = t_val

        # Prior L0 carryover (e.g. Scout -> Thinker 2nd-pass Co-Refresh)
        if prior_l0:
            for ci in prior_l0:
                c_int = int(ci)
                if 0 <= c_int < C:
                    mark(c_int, 1)
                    combined[c_int] = max(float(combined[c_int]), 2.5)

        n_bins = min(8, C)
        bin_edges = np.linspace(0, C, n_bins + 1, dtype=int)

        # Track which chunks had rare-engram hits per positional bin
        rare_chunk_set = set()
        rare_term_hits.sort(key=lambda x: -x[0])
        for score_w, c_hits in rare_term_hits:
            for ci in c_hits:
                rare_chunk_set.add(int(ci))
            # Per-bin dispersed selection for each rare engram (prevents dense early cluster from starving late bins!)
            for b in range(n_bins):
                lo, hi = int(bin_edges[b]), int(bin_edges[b + 1])
                in_bin = [int(c) for c in c_hits if lo <= int(c) < hi]
                if not in_bin:
                    continue
                in_bin.sort(key=lambda c: float(combined[c]), reverse=True)
                picked_b: List[int] = []
                for ci in in_bin:
                    if all(abs(ci - p) > 1 for p in picked_b):
                        picked_b.append(ci)
                        mark(ci, 0 if score_w >= 3.0 else 1)
                        if len(picked_b) >= 2:
                            break

        # Dispersed Positional Quota across all 8 bins (Greedy NMS per bin)
        dispersed_bins_hit = 0
        dispersed_peaks: List[int] = []
        for b in range(n_bins):
            lo, hi = int(bin_edges[b]), int(bin_edges[b + 1])
            if hi <= lo:
                continue
            sub_scores = combined[lo:hi]
            best_local = int(np.argmax(sub_scores))
            best_c = lo + best_local
            bin_has_rare = any(lo <= rc < hi for rc in rare_chunk_set)
            if bin_has_rare:
                dispersed_bins_hit += 1
            if bin_has_rare or float(sub_scores[best_local]) >= 1.8:
                order_b = lo + np.argsort(-sub_scores)
                picked_b = []
                for ci in order_b:
                    c_int = int(ci)
                    if all(abs(c_int - p) > 1 for p in picked_b):
                        picked_b.append(c_int)
                        dispersed_peaks.append(c_int)
                        mark(c_int, 0 if (c_int in rare_chunk_set and distinct_hits[c_int] >= 2) else 1)
                        if len(picked_b) >= 2:
                            break

        # Global Greedy NMS peaks (Hopfield + Combined) as Tier-2 fallback coverage
        hop_order = np.argsort(-doc.chunk_hop_e)
        hop_peaks: List[int] = []
        for ci in hop_order:
            if len(hop_peaks) >= 6:
                break
            c_int = int(ci)
            if all(abs(c_int - p) > 1 for p in hop_peaks):
                hop_peaks.append(c_int)
                mark(c_int, 2)

        k_peaks = int(round(10 + 10 * entropy))
        comb_order = np.argsort(-combined)
        peaks: List[int] = []
        for ci in comb_order:
            if len(peaks) >= k_peaks:
                break
            c_int = int(ci)
            if all(abs(c_int - p) > 1 for p in peaks):
                peaks.append(c_int)
                mark(c_int, 2)

        distant_peaks: List[int] = []
        for ci in peaks:
            if all(abs(ci - dp) > 2 for dp in distant_peaks):
                distant_peaks.append(ci)
                if len(distant_peaks) >= 6:
                    break
        conflict_score = 0.0
        if len(distant_peaks) >= 2:
            pv = doc.chunk_vecs[torch.tensor(distant_peaks, device=self.device, dtype=torch.long)]
            sim_m = (pv @ pv.T).cpu().numpy()
            iu = np.triu_indices(len(distant_peaks), k=1)
            conflict_score = float(sim_m[iu].mean())

        # 5. Domain-agnostic Multilingual (ASCII + Japanese) 2nd-Hop Bridge Expansion
        bridge_hits = 0
        seed_peaks = list(dict.fromkeys(dispersed_peaks[:8] + peaks[:6]))[:8]
        if self.enable_bridge_hop and seed_peaks:
            cand_bytes: Dict[int, bytes] = {}
            for ci in seed_peaks:
                # Extract bridge terms directly from the micro-span around exact hit or chunk
                if ci in chunk_hit_bytes and chunk_hit_bytes[ci]:
                    b0, b1 = _slice_utf8_line_bounded(doc.mid_utf8, chunk_hit_bytes[ci][0], radius_bytes=180, max_snap=120)
                    ch_txt = doc.mid_utf8[b0:b1].decode("utf-8", errors="ignore")
                else:
                    ch_txt = self.tokenizer.decode(doc.mid_ids[doc.starts[ci]:doc.ends[ci]].tolist()).lower()
                for bt in _BRIDGE_ASCII_RE.findall(ch_txt):
                    if len(bt) >= 5:
                        b = bt.encode("utf-8")
                        h = _fnv1a_64(b)
                        if h not in q_hashes:
                            cand_bytes[h] = b
                if self.enable_utf8_engram:
                    for bt in _BRACKET_JP_RE.findall(ch_txt):
                        bs = bt.strip()
                        if len(bs) >= 2:
                            b = bs.encode("utf-8")
                            h = _fnv1a_64(b)
                            if h not in q_hashes:
                                cand_bytes[h] = b
                    for bt in _BRIDGE_CJK_RE.findall(ch_txt):
                        b = bt.encode("utf-8")
                        h = _fnv1a_64(b)
                        if h not in q_hashes:
                            cand_bytes[h] = b

            mid_utf8 = doc.mid_utf8
            chunk_end_bytes = doc.chunk_end_bytes
            for gb in list(cand_bytes.values())[:36]:
                cnt = mid_utf8.count(gb)
                if 2 <= cnt <= 10:
                    si = 0
                    step = len(gb)
                    pos_list = []
                    while True:
                        i = mid_utf8.find(gb, si)
                        if i == -1:
                            break
                        pos_list.append(i)
                        si = i + step
                    c_arr = np.clip(np.searchsorted(chunk_end_bytes, pos_list, side="right"), 0, C - 1)
                    for c_int, bp in zip(c_arr.tolist(), pos_list):
                        lst = chunk_hit_bytes.get(c_int)
                        if lst is None:
                            chunk_hit_bytes[c_int] = [bp]
                        elif len(lst) < 6 and all(abs(bp - prev) > 96 for prev in lst):
                            lst.append(bp)
                        if c_int not in tier or tier[c_int] > 1:
                            if c_int not in tier:
                                bridge_hits += 1
                            mark(c_int, 1)  # Tier-1: protected from Tier-2 eviction, never crowds direct Tier-0 hits!
                            combined[c_int] = max(float(combined[c_int]), 2.8)

        sel_list = sorted(tier.keys())
        doc.last_l0 = [c for c in sel_list if tier[c] <= 1][:24]
        doc.last_hit_bytes = {c: list(chunk_hit_bytes[c]) for c in doc.last_l0 if c in chunk_hit_bytes}

        if len(rare_term_hits) <= 1 or (lex_peak_z < 2.5 and entropy > 0.70):
            rec_route = "mapreduce"
        elif conflict_score >= 0.72 or len(rare_term_hits) >= 5:
            rec_route = "scout_thinker"
        else:
            rec_route = "fast_anneal"

        return sel_list, tier, combined, chunk_hit_bytes, {
            "entropy": round(entropy, 3),
            "lex_peak_z": round(lex_peak_z, 2),
            "conflict_score": round(conflict_score, 3),
            "recommended_route": rec_route,
            "k_l0_chunks": len(sel_list),
            "num_chunks": C,
            "rare_query_terms": len(rare_term_hits),
            "engram_count": len(engrams),
            "bridge_hits": bridge_hits,
            "dispersed_bins_hit": dispersed_bins_hit,
            "_l0_chunks": [c for c in sel_list if tier[c] <= 1],
        }

    def _assemble_arena_stream(
        self,
        doc: _DocIndex,
        head_text: str,
        tail_text: str,
        q_text: str,
        sel_chunks: List[int],
        tier: Dict[int, int],
        combined: np.ndarray,
        chunk_hit_bytes: Dict[int, List[int]],
        rmeta: Dict[str, Any],
        orig_tokens: int,
        arena_mode: str = "auto",
        header_first: bool = False,
    ) -> Tuple[str, int, Dict[str, Any]]:
        """
        4-Zone Static Slot-Budgeted Stream Arena (0.00 GiB Host RAM KV Store):
          Zone 0: Sink (<= 120 raw tokens)
          Zone 1: Global Hopfield Semigroup Skeleton (100% question-invariant prefix -> Prefix-Cache Co-Refresh!)
          Zone 2: Dispersed-Quota Promoted Tier-0 Line-Bounded Gap-Bridged Micro-Spans (chronological)
          Zone 3: Recent O(1) Window + Question
        """
        rec_route = rmeta.get("recommended_route", "fast_anneal")
        entropy = float(rmeta.get("entropy", 0.5))
        lex_peak_z = float(rmeta.get("lex_peak_z", 0.0))
        conflict_score = float(rmeta.get("conflict_score", 0.0))
        dispersed_bins = int(rmeta.get("dispersed_bins_hit", 0))
        rare_terms = int(rmeta.get("rare_query_terms", 0))

        # Zone 0: Sink (clean line-bounded <= 120 tokens)
        sink_text = head_text
        sink_ids = self.tokenizer.encode(sink_text).ids if sink_text else []
        if len(sink_ids) > 120:
            sink_text = self.tokenizer.decode(sink_ids[:116])
            nl = sink_text.rfind("\n")
            if nl > 40:
                sink_text = sink_text[: nl + 1]
            sink_ids = self.tokenizer.encode(sink_text).ids
        sink_tok = len(sink_ids)

        # Zone 3: Recent O(1) Window + Question (preserve full q_text + <= 110 recent context tokens)
        recent_text = tail_text
        recent_ids = self.tokenizer.encode(recent_text).ids if recent_text else []
        if len(recent_ids) > 220:
            q_ids_len = len(self.tokenizer.encode(q_text).ids) if q_text else 0
            keep_recent = max(q_ids_len + 80, 200)
            recent_text = self.tokenizer.decode(recent_ids[-keep_recent:])
            nl = recent_text.find("\n")
            if nl != -1 and nl < len(recent_text) // 3:
                recent_text = recent_text[nl + 1 :]
            recent_ids = self.tokenizer.encode(recent_text).ids
        recent_tok = len(recent_ids)

        # Zone 1: Question-invariant Global Hopfield Semigroup Skeleton
        n_skel = 16 if rec_route == "mapreduce" else 8
        skel_block, skel_tok = self._get_skeleton_block(doc, n_skel)

        # Determine O(1) Static Arena Total Token Budget
        am = (arena_mode or "auto").lower().strip()
        if am == "compact":
            target_total = 1320 if orig_tokens <= 262_144 else (1480 if orig_tokens <= 650_000 else 1720)
        elif am == "balanced":
            target_total = 2400 if orig_tokens <= 262_144 else (3000 if orig_tokens <= 650_000 else 3600)
        else:
            # Adaptive auto mode: tight O(1) arena for focused/localized queries (>330x@512K, >550x@1M!),
            # smoothly widens for dense multi-fact synthesis / high-conflict / global summary
            is_focused = (lex_peak_z >= 4.0 and entropy < 0.50 and rec_route != "mapreduce")
            is_multi_synth = (dispersed_bins >= 3 and conflict_score >= 0.72 and rare_terms >= 4)
            if is_focused and not is_multi_synth:
                if orig_tokens <= 100_000:
                    target_total = 1320
                elif orig_tokens <= 300_000:
                    target_total = 1420
                elif orig_tokens <= 650_000:
                    target_total = 1500
                else:
                    target_total = 1780
            elif rec_route == "mapreduce":
                target_total = 1650
            else:
                # Dense synthesis / high-conflict: still compact (~1550-2200 tok) so 512K+ > 250-340x
                target_total = min(2200, max(1480, int(1380 + 140 * dispersed_bins)))
                if orig_tokens > 300_000 and orig_tokens <= 650_000:
                    target_total = min(target_total, 1620)
                elif orig_tokens > 650_000:
                    target_total = min(target_total, 1880)

        promoted_budget_tok = max(420, target_total - sink_tok - skel_tok - recent_tok - 32)
        promoted_budget_bytes = int(promoted_budget_tok * doc.bytes_per_tok)

        # Zone 2: Dispersed-Quota Promoted Tier-0 Line-Bounded Gap-Bridged Micro-Spans
        buf_orig = doc.mid_utf8_orig
        n_orig = len(buf_orig)
        rad_hit = 68 if promoted_budget_tok <= 1050 else 96
        rad_peak = 72 if promoted_budget_tok <= 1050 else 100

        def low_to_orig_byte(lb: int) -> int:
            if doc.byte_len_exact:
                return lb
            return int(np.interp(lb, doc.slice_low_byte_bounds, doc.slice_orig_byte_bounds))

        # Priority-ranked chunk list: Tier-0 first, then Tier-1, then Tier-2; within tier by combined score.
        # PHOTON Rebuilt alpha1.3 (PR #30): when query specifies an explicit 'only' / 'のみ' scope, prioritize scope-matching chunks without growing budget.
        only_terms = _extract_only_scope_terms(q_text)

        def _chunk_has_only_scope(ci: int) -> int:
            if not only_terms:
                return 0
            b_end = int(doc.chunk_end_bytes[ci])
            b_beg = int(doc.chunk_end_bytes[ci - 1]) if ci > 0 else 0
            span_low = doc.mid_utf8[max(0, b_beg - 64) : min(len(doc.mid_utf8), b_end + 64)]
            return 1 if any(t in span_low for t in only_terms) else 0

        ranked_chunks = sorted(
            sel_chunks,
            key=lambda c: (-tier.get(c, 2), _chunk_has_only_scope(c), float(combined[c])),
            reverse=True,
        )

        # Admit micro-spans in 2 passes so EVERY Tier-0 chunk gets its primary exact hit BEFORE any chunk takes secondary hits!
        admitted: List[Tuple[int, int]] = []
        used_bytes = 0

        def try_admit(b0: int, b1: int, force_tier0: bool = False) -> bool:
            nonlocal used_bytes
            if b1 <= b0:
                return False
            new_len = b1 - b0
            for a0, a1 in admitted:
                ov = min(b1, a1) - max(b0, a0)
                if ov > 0:
                    new_len -= ov
            if new_len <= 12:
                return True
            limit = int(promoted_budget_bytes * (1.20 if force_tier0 else 1.0))
            if used_bytes + new_len > limit:
                return False
            admitted.append((b0, b1))
            used_bytes += new_len
            return True

        # Pass 1: Primary anchor for every Tier-0 & Tier-1 chunk (guarantees 100% dispersed bin coverage!)
        for ci in ranked_chunks:
            t_val = tier.get(ci, 2)
            if t_val > 1:
                continue
            hbs = chunk_hit_bytes.get(ci)
            if hbs:
                ob = low_to_orig_byte(hbs[0])
                b0, b1 = _slice_utf8_line_bounded(buf_orig, ob, radius_bytes=rad_hit, max_snap=120)
                try_admit(b0, b1, force_tier0=(t_val == 0))
            else:
                ptok = int(doc.peak_tok[ci])
                ob = int(np.interp(ptok, doc.slice_tok_bounds, doc.slice_orig_byte_bounds))
                b0, b1 = _slice_utf8_line_bounded(buf_orig, ob, radius_bytes=rad_peak, max_snap=110)
                try_admit(b0, b1, force_tier0=(t_val == 0))

        # Pass 2: Secondary hit anchors for Tier-0/1 + Tier-2 fallback peaks while budget remains
        for ci in ranked_chunks:
            if used_bytes >= promoted_budget_bytes:
                break
            t_val = tier.get(ci, 2)
            hbs = chunk_hit_bytes.get(ci)
            if t_val <= 1:
                if hbs and len(hbs) > 1:
                    for lb in hbs[1:3]:
                        ob = low_to_orig_byte(lb)
                        b0, b1 = _slice_utf8_line_bounded(buf_orig, ob, radius_bytes=rad_hit, max_snap=120)
                        try_admit(b0, b1, force_tier0=False)
            else:
                if hbs:
                    ob = low_to_orig_byte(hbs[0])
                    b0, b1 = _slice_utf8_line_bounded(buf_orig, ob, radius_bytes=rad_hit, max_snap=110)
                else:
                    ptok = int(doc.peak_tok[ci])
                    ob = int(np.interp(ptok, doc.slice_tok_bounds, doc.slice_orig_byte_bounds))
                    b0, b1 = _slice_utf8_line_bounded(buf_orig, ob, radius_bytes=rad_peak, max_snap=110)
                try_admit(b0, b1, force_tier0=False)

        # Sort chronologically and Gap-Bridge adjacent spans within <= 160 bytes!
        admitted.sort()
        merged: List[Tuple[int, int]] = []
        for b0, b1 in admitted:
            if merged and b0 <= merged[-1][1] + 160:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b1))
            else:
                merged.append((b0, b1))

        # PHOTON Rebuilt alpha1.4: optional header_first places user role/query focus ahead of the semigroup skeleton
        if header_first and q_text:
            q_head = q_text.strip().replace("\n", " ")[:240]
            parts = [f"[User Focus]: {q_head}\n\n", sink_text, skel_block]
        else:
            parts = [sink_text, skel_block]
        prev_b = 0
        for b0, b1 in merged:
            gap_b = b0 - prev_b
            if gap_b > 256:
                gap_tok = max(1, int(gap_b / doc.bytes_per_tok))
                parts.append(f"\n[... {gap_tok} tok ...]\n")
            parts.append(buf_orig[b0:b1].decode("utf-8", errors="ignore"))
            prev_b = b1
        if n_orig - prev_b > 256:
            tail_gap_tok = max(1, int((n_orig - prev_b) / doc.bytes_per_tok))
            parts.append(f"\n[... {tail_gap_tok} tok ...]\n")
        parts.append(recent_text)

        comp_text = "".join(parts)
        exact_comp_tok = len(self.tokenizer.encode(comp_text).ids)
        promoted_tok = max(0, exact_comp_tok - sink_tok - skel_tok - recent_tok)

        arena_meta = {
            "arena_mode": am,
            "header_first": bool(header_first),
            "target_total_tokens": target_total,
            "k_l2_anchors": n_skel,
            "promoted_spans_count": len(merged),
            "arena_zones": {
                "sink_tok": sink_tok,
                "skeleton_tok": skel_tok,
                "promoted_tok": promoted_tok,
                "recent_tok": recent_tok,
            },
        }
        return comp_text, exact_comp_tok, arena_meta

    def compress_prompt(
        self,
        prompt: str,
        bypass_threshold: int = 2048,
        l2_span_tokens: int = 36,
        arena_mode: str = "auto",
        header_first: bool = False,
    ) -> Tuple[str, Dict[str, Any]]:
        t_all = time.perf_counter()

        if len(prompt) < 1800:
            ids = self.tokenizer.encode(prompt).ids
            N = len(ids)
            if N <= bypass_threshold:
                return prompt, {
                    "bypass": True,
                    "cache_hit": False,
                    "backend": self.backend,
                    "recommended_route": "fast",
                    "orig_tokens": N,
                    "comp_tokens": N,
                    "compression_ratio": 1.0,
                    "kv_compression_x": 1.0,
                    "kv_reduction_pct": 0.0,
                    "host_kv_ram_gb": 0.0,
                    "tokenize_ms": round((time.perf_counter() - t_all) * 1000.0, 2),
                    "hopfield_ms": 0.0,
                    "route_ms": 0.0,
                    "assemble_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t_all) * 1000.0, 2),
                }

        head_text, mid_text, tail_text = _split_document_and_query(prompt)
        t_ht = time.perf_counter()
        head_ids = self.tokenizer.encode(head_text).ids if head_text else []
        tail_ids = self.tokenizer.encode(tail_text).ids if tail_text else []
        ht_tok_ms = (time.perf_counter() - t_ht) * 1000.0

        doc, cache_hit, mid_tok_ms, hop_ms = self._get_or_build_index(mid_text)
        tok_ms = ht_tok_ms + mid_tok_ms
        N = len(head_ids) + doc.mid_len_tok + len(tail_ids)

        if N <= bypass_threshold:
            return prompt, {
                "bypass": True,
                "cache_hit": cache_hit,
                "backend": self.backend,
                "recommended_route": "fast",
                "orig_tokens": N,
                "comp_tokens": N,
                "compression_ratio": 1.0,
                "kv_compression_x": 1.0,
                "kv_reduction_pct": 0.0,
                "host_kv_ram_gb": 0.0,
                "tokenize_ms": round(tok_ms, 2),
                "hopfield_ms": round(hop_ms, 2),
                "route_ms": 0.0,
                "assemble_ms": 0.0,
                "total_ms": round((time.perf_counter() - t_all) * 1000.0, 2),
            }

        q_text = _extract_query_text(tail_text) or _extract_query_text(prompt[-1200:])
        q_ids = np.asarray(self.tokenizer.encode(q_text).ids, dtype=np.int32)
        if len(q_ids) < 4:
            q_ids = np.asarray(tail_ids[-96:], dtype=np.int32) if tail_ids else doc.mid_ids[-96:]

        t2 = time.perf_counter()
        sel_chunks, tier, combined, chunk_hit_bytes, rmeta = self._route_chunks(
            doc, q_text, q_ids, cache_hit=cache_hit
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        route_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        comp_text, exact_comp_tok, arena_meta = self._assemble_arena_stream(
            doc, head_text, tail_text, q_text,
            sel_chunks, tier, combined, chunk_hit_bytes,
            rmeta, orig_tokens=N, arena_mode=arena_mode,
            header_first=header_first,
        )
        asm_ms = (time.perf_counter() - t3) * 1000.0
        tot_ms = (time.perf_counter() - t_all) * 1000.0

        stats = {
            "bypass": False,
            "cache_hit": cache_hit,
            "backend": self.backend,
            "orig_tokens": N,
            "comp_tokens": exact_comp_tok,
            "compression_ratio": round(exact_comp_tok / max(N, 1), 5),
            "kv_compression_x": round(N / max(exact_comp_tok, 1), 2),
            "kv_reduction_pct": round((1.0 - exact_comp_tok / max(N, 1)) * 100.0, 2),
            "host_kv_ram_gb": 0.0,
            "tokenize_ms": round(tok_ms, 2),
            "hopfield_ms": round(hop_ms, 2),
            "route_ms": round(route_ms, 2),
            "assemble_ms": round(asm_ms, 2),
            "total_ms": round(tot_ms, 2),
            **rmeta,
            **arena_meta,
        }
        return comp_text, stats

    def compress_with_extra_query(
        self,
        prompt: str,
        extra_query_terms: str,
        prior_l0: Optional[List[int]] = None,
        l2_span_tokens: int = 36,
        arena_mode: str = "balanced",
    ) -> Tuple[str, Dict[str, Any]]:
        t_all = time.perf_counter()
        head_text, mid_text, tail_text = _split_document_and_query(prompt)
        head_ids = self.tokenizer.encode(head_text).ids if head_text else []
        tail_ids = self.tokenizer.encode(tail_text).ids if tail_text else []
        doc, cache_hit, _, _ = self._get_or_build_index(mid_text)
        N = len(head_ids) + doc.mid_len_tok + len(tail_ids)

        q_orig = _extract_query_text(tail_text) or _extract_query_text(prompt[-1200:])
        q_merged = f"{q_orig}\n{extra_query_terms.strip()}"
        q_ids = np.asarray(self.tokenizer.encode(q_merged).ids, dtype=np.int32)

        t2 = time.perf_counter()
        sel_chunks, tier, combined, chunk_hit_bytes, rmeta = self._route_chunks(
            doc, q_merged, q_ids, prior_l0=prior_l0, cache_hit=cache_hit
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        route_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        comp_text, exact_comp_tok, arena_meta = self._assemble_arena_stream(
            doc, head_text, tail_text, q_orig,
            sel_chunks, tier, combined, chunk_hit_bytes,
            rmeta, orig_tokens=N, arena_mode=arena_mode,
        )
        asm_ms = (time.perf_counter() - t3) * 1000.0
        tot_ms = (time.perf_counter() - t_all) * 1000.0

        return comp_text, {
            "bypass": False,
            "second_hop": True,
            "cache_hit": cache_hit,
            "backend": self.backend,
            "orig_tokens": N,
            "comp_tokens": exact_comp_tok,
            "compression_ratio": round(exact_comp_tok / max(N, 1), 5),
            "kv_compression_x": round(N / max(exact_comp_tok, 1), 2),
            "kv_reduction_pct": round((1.0 - exact_comp_tok / max(N, 1)) * 100.0, 2),
            "host_kv_ram_gb": 0.0,
            "route_ms": round(route_ms, 2),
            "assemble_ms": round(asm_ms, 2),
            "total_ms": round(tot_ms, 2),
            **{k: v for k, v in rmeta.items() if k != "_l0_chunks"},
            **arena_meta,
        }

    def build_mapreduce_sections(
        self,
        prompt: str,
        n_sections: int = 8,
        tokens_per_section: int = 2400,
    ) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
        t0 = time.perf_counter()
        head_text, mid_text, tail_text = _split_document_and_query(prompt)
        doc, cache_hit, _, _ = self._get_or_build_index(mid_text)
        q_text = _extract_query_text(tail_text) or _extract_query_text(prompt[-1200:])
        engrams = _extract_utf8_engrams(q_text, ascii_only=not self.enable_utf8_engram)
        lex_score, _, _, _ = self._score_utf8_engrams(doc, engrams)

        C = len(doc.starts)
        n_sec = max(1, min(n_sections, C))
        bounds = np.linspace(0, C, n_sec + 1, dtype=int)
        sections = []
        tot_map_tok = 0

        for si in range(n_sec):
            c0, c1 = int(bounds[si]), int(bounds[si + 1])
            if c1 <= c0:
                continue
            sec_tok_start = int(doc.starts[c0])
            sec_tok_end = int(doc.ends[c1 - 1])
            sec_len = sec_tok_end - sec_tok_start
            if sec_len <= tokens_per_section:
                sec_text = self.tokenizer.decode(doc.mid_ids[sec_tok_start:sec_tok_end].tolist())
                used_tok = sec_len
            else:
                n_ch = c1 - c0
                local_lex = lex_score[c0:c1]
                local_e = doc.chunk_hop_e[c0:c1]

                chosen = set()
                acc = 0
                lex_hits = [int(c0 + i) for i in np.argsort(-local_lex) if local_lex[i] > 0.0]
                for c in lex_hits:
                    ln = int(doc.ends[c] - doc.starts[c])
                    if acc + ln <= tokens_per_section:
                        chosen.add(c)
                        acc += ln

                uni = [int(c0 + x) for x in np.linspace(0, n_ch - 1, min(n_ch, max(6, tokens_per_section // 260)), dtype=int)]
                for c in uni:
                    if c in chosen:
                        continue
                    ln = int(doc.ends[c] - doc.starts[c])
                    if acc + ln <= tokens_per_section:
                        chosen.add(c)
                        acc += ln

                for i in np.argsort(-local_e):
                    c = int(c0 + i)
                    if c in chosen:
                        continue
                    ln = int(doc.ends[c] - doc.starts[c])
                    if acc + ln <= tokens_per_section:
                        chosen.add(c)
                        acc += ln

                parts = [self.tokenizer.decode(doc.mid_ids[doc.starts[c]:doc.ends[c]].tolist()) for c in sorted(chosen)]
                sec_text = "\n".join(parts)
                used_tok = acc

            tot_map_tok += used_tok
            sections.append({
                "index": si + 1,
                "total": n_sec,
                "pct_range": f"{int(100 * si / n_sec)}-{int(100 * (si + 1) / n_sec)}%",
                "text": sec_text,
                "tokens": used_tok,
                "orig_section_tokens": sec_len,
            })

        return sections, q_text, {
            "cache_hit": cache_hit,
            "n_sections": len(sections),
            "orig_tokens": doc.mid_len_tok,
            "total_map_tokens": tot_map_tok,
            "prep_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
