#!/usr/bin/env python3
"""
Apples-to-apples 10-metric benchmark mirroring YASAKANI v0.7.2 PR #72:
  - prefill 8K / 32K / 64K / 128K (cold random-word filler, exact prompt_tokens / ttft_s)
  - decode plain M=1 (when run with --mode nospec)
  - decode DFlash2 general text
  - decode after 8K / 128K prefill
  - decode writing code (DFlash2)
  - decode editing a 140-line file (DFlash2 + prompt copies)

Usage:
  RADIANCE_API_KEY=... python3 benchmarks/bench_vs_yasakani.py \
    --endpoint http://127.0.0.1:8187/v1 \
    --model qwen4-35b-a3b-w4nl \
    --mode full --runs 3 \
    --out benchmarks/results_vs_yasakani_1gpu_w4nl.json
"""
import argparse
import http.client
import json
import os
from pathlib import Path
import random
import statistics
import time
import urllib.parse


def _load_api_key(cli_key: str) -> str:
    if cli_key:
        return cli_key
    env_key = os.environ.get("RADIANCE_API_KEY", "")
    if env_key:
        return env_key
    kf = os.environ.get("RADIANCE_KEY_FILE", "")
    if kf and os.path.exists(kf):
        with open(kf, "r", encoding="utf-8") as fh:
            return json.load(fh).get("api_key", "")
    return ""


_PARA = (
    "In distributed systems the tension between consistency, availability, and "
    "partition tolerance shapes almost every design decision. A service that "
    "prioritizes strong consistency may reject writes during a network split, "
    "while an available-first design accepts them and reconciles later. Caches, "
    "replication logs, quorums, and vector clocks are the everyday tools used to "
    "navigate these trade-offs, and the right choice depends on the workload, the "
    "cost of a stale read, and how users perceive latency. "
)
_WORDS = _PARA.split()
_MEAN_WORD_CHARS = sum(len(w) for w in _WORDS) / len(_WORDS) + 1


def make_cold_filler(target_tokens: int, seed: str) -> str:
    approx_chars = int(target_tokens * 5.45)
    rng = random.Random(seed)
    k = int(approx_chars / _MEAN_WORD_CHARS) + 32
    text = " ".join(rng.choices(_WORDS, k=k))
    while len(text) < approx_chars:
        text += " " + " ".join(rng.choices(_WORDS, k=512))
    return text[:approx_chars]


FILE_140_LINES = """\
#!/usr/bin/env python3
\"\"\"Async task queue worker and retry scheduler for local telemetry pipelines.\"\"\"
import asyncio
import dataclasses
import hashlib
import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger("telemetry.worker")


@dataclasses.dataclass
class JobSpec:
    job_id: str
    kind: str
    payload: Dict[str, Any]
    priority: int = 5
    max_retries: int = 3
    attempts: int = 0
    created_at: float = dataclasses.field(default_factory=time.time)
    last_error: Optional[str] = None

    def fingerprint(self) -> str:
        raw = json.dumps({"kind": self.kind, "payload": self.payload}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def can_retry(self) -> bool:
        return self.attempts < self.max_retries


@dataclasses.dataclass
class WorkerStats:
    submitted: int = 0
    completed: int = 0
    failed: int = 0
    retried: int = 0
    deduplicated: int = 0
    total_runtime_ms: float = 0.0

    def avg_runtime_ms(self) -> float:
        return self.total_runtime_ms / max(self.completed, 1)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "submitted": self.submitted,
            "completed": self.completed,
            "failed": self.failed,
            "retried": self.retried,
            "deduplicated": self.deduplicated,
            "avg_runtime_ms": round(self.avg_runtime_ms(), 2),
        }


class RetryPolicy:
    def __init__(self, base_delay_s: float = 0.25, max_delay_s: float = 8.0, factor: float = 2.0):
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self.factor = factor

    def compute_delay(self, attempt: int) -> float:
        delay = self.base_delay_s * (self.factor ** max(0, attempt - 1))
        return min(delay, self.max_delay_s)


class JobJournal:
    def __init__(self, path: Path, max_entries: int = 5000):
        self.path = path
        self.max_entries = max_entries
        self._recent: deque[Dict[str, Any]] = deque(maxlen=max_entries)

    def record(self, job: JobSpec, status: str, elapsed_ms: float) -> None:
        entry = {
            "ts": round(time.time(), 3),
            "job_id": job.job_id,
            "kind": job.kind,
            "status": status,
            "attempts": job.attempts,
            "elapsed_ms": round(elapsed_ms, 2),
            "error": job.last_error,
        }
        self._recent.append(entry)

    def flush(self) -> int:
        if not self._recent:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for item in self._recent:
                fh.write(json.dumps(item, ensure_ascii=False) + "\\n")
        count = len(self._recent)
        self._recent.clear()
        return count


class TelemetryWorkerPool:
    def __init__(
        self,
        concurrency: int = 4,
        retry_policy: Optional[RetryPolicy] = None,
        journal_path: Optional[Path] = None,
    ):
        self.concurrency = max(1, concurrency)
        self.retry_policy = retry_policy or RetryPolicy()
        self.journal = JobJournal(journal_path) if journal_path else None
        self.stats = WorkerStats()
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Coroutine[Any, Any, Any]]] = {}
        self._queue: asyncio.PriorityQueue[Tuple[int, float, JobSpec]] = asyncio.PriorityQueue()
        self._seen_fingerprints: set[str] = set()
        self._stopping = False

    def register(self, kind: str, fn: Callable[[Dict[str, Any]], Coroutine[Any, Any, Any]]) -> None:
        self._handlers[kind] = fn

    async def submit(self, job: JobSpec, deduplicate: bool = True) -> bool:
        fp = job.fingerprint()
        if deduplicate and fp in self._seen_fingerprints:
            self.stats.deduplicated += 1
            return False
        self._seen_fingerprints.add(fp)
        self.stats.submitted += 1
        await self._queue.put((job.priority, job.created_at, job))
        return True

    async def _run_single(self, job: JobSpec) -> None:
        handler = self._handlers.get(job.kind)
        if handler is None:
            job.last_error = f"unknown job kind: {job.kind}"
            self.stats.failed += 1
            return
        t0 = time.perf_counter()
        job.attempts += 1
        try:
            await handler(job.payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.stats.completed += 1
            self.stats.total_runtime_ms += elapsed_ms
            if self.journal:
                self.journal.record(job, "ok", elapsed_ms)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            job.last_error = str(exc)
            if job.can_retry():
                self.stats.retried += 1
                delay = self.retry_policy.compute_delay(job.attempts)
                await asyncio.sleep(delay)
                await self._queue.put((job.priority, time.time(), job))
            else:
                self.stats.failed += 1
                if self.journal:
                    self.journal.record(job, "failed", elapsed_ms)
"""


def stream_call(endpoint: str, api_key: str, model: str, messages: list, max_tokens: int, temp: float = 0.0, timeout_s: float = 180.0):
    base = endpoint.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    u = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout_s)
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.perf_counter()
    try:
        conn.request("POST", u.path.rstrip("/") + "/chat/completions", body=payload, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")[:300]
            return {"ok": False, "status": resp.status, "error": err}
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        t_first = None
        t_last = None
        usage = None
        chunks = 0
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            try:
                ev = json.loads(ds)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            ch = (ev.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            txt = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
            if txt:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                chunks += 1
        t_end = t_last or time.perf_counter()
        ttft_s = (t_first - t0) if t_first else (t_end - t0)
        gen_s = max(t_end - t_first, 1e-6) if t_first else max(t_end - t0, 1e-6)
        pt = (usage or {}).get("prompt_tokens", 0)
        ct = (usage or {}).get("completion_tokens", 0)
        pp_tps = pt / max(ttft_s, 1e-6) if pt else 0.0
        dec_tps = max(ct - 1, 1) / gen_s if ct > 1 else (ct / gen_s)
        return {
            "ok": True,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "ttft_ms": round(ttft_s * 1000.0, 1),
            "pp_tps": round(pp_tps, 1),
            "decode_tps": round(dec_tps, 1),
            "chunks": chunks,
            "tok_per_chunk": round(ct / max(chunks, 1), 2),
            "photon_headers": {k: v for k, v in hdrs.items() if k.startswith("x-photon-")},
        }
    finally:
        conn.close()


def run_suite(endpoint: str, api_key: str, model: str, mode: str, runs: int = 3):
    out = {"endpoint": endpoint, "model": model, "mode": mode, "metrics": {}}

    def measure(name, make_msgs, max_tokens, n_runs=runs):
        w = stream_call(endpoint, api_key, model, make_msgs("warmup"), max_tokens)
        if not w.get("ok"):
            print(f"  [{name:22s}] ERROR: {w}", flush=True)
            out["metrics"][name] = {"ok": False, "error": w}
            return
        res = [stream_call(endpoint, api_key, model, make_msgs(f"run-{i}"), max_tokens) for i in range(n_runs)]
        ok_res = [r for r in res if r.get("ok")]
        if not ok_res:
            out["metrics"][name] = {"ok": False, "runs": res}
            return
        pt_med = int(statistics.median(r["prompt_tokens"] for r in ok_res))
        ct_med = int(statistics.median(r["completion_tokens"] for r in ok_res))
        ttft_med = round(statistics.median(r["ttft_ms"] for r in ok_res), 1)
        pp_med = round(statistics.median(r["pp_tps"] for r in ok_res), 1)
        dec_med = round(statistics.median(r["decode_tps"] for r in ok_res), 1)
        tpc_med = round(statistics.median(r["tok_per_chunk"] for r in ok_res), 2)
        print(
            f"  [{name:22s}] pt={pt_med:>7,d} | ct={ct_med:>4d} | TTFT={ttft_med:>7.1f}ms | PP={pp_med:>9.1f} t/s | DEC={dec_med:>6.1f} t/s (tok/upd={tpc_med})",
            flush=True,
        )
        out["metrics"][name] = {
            "ok": True,
            "prompt_tokens_med": pt_med,
            "completion_tokens_med": ct_med,
            "ttft_ms_med": ttft_med,
            "pp_tps_med": pp_med,
            "decode_tps_med": dec_med,
            "tok_per_chunk_med": tpc_med,
            "runs": ok_res,
        }

    if mode == "nospec":
        measure(
            "decode_plain_m1",
            lambda s: [{"role": "user", "content": f"[{s}] Explain in clear, detailed prose how modern NVMe SSD wear-leveling, garbage collection, over-provisioning, and write amplification interact under mixed database workloads."}],
            max_tokens=256,
        )
        return out

    for depth in (8192, 32768, 65536, 131072):
        tag = f"prefill_{depth // 1024}K"
        measure(
            tag,
            lambda s, d=depth: [{"role": "user", "content": f"[salt:{s}] Read the context and reply with one word: ack.\n\n{make_cold_filler(d, f'{d}-{s}')}\n\nReply with one word: ack."}],
            max_tokens=16,
        )

    measure(
        "decode_general",
        lambda s: [{"role": "user", "content": f"[{s}] Write a clear, thorough technical explanation of how Raft consensus handles leader election, log replication, network partitions, and cluster membership changes."}],
        max_tokens=256,
    )
    measure(
        "decode_post_8K",
        lambda s: [{"role": "user", "content": f"[salt:{s}] After reading the following background notes, write a 250-word technical essay on how replication logs, quorums, and vector clocks trade off latency against consistency.\n\n{make_cold_filler(8192, f'post8k-{s}')}\n\nNow write the 250-word technical essay."}],
        max_tokens=256,
    )
    measure(
        "decode_post_128K",
        lambda s: [{"role": "user", "content": f"[salt:{s}] After reading the following background notes, write a 250-word technical essay on how replication logs, quorums, and vector clocks trade off latency against consistency.\n\n{make_cold_filler(131072, f'post128k-{s}')}\n\nNow write the 250-word technical essay."}],
        max_tokens=256,
    )
    measure(
        "decode_code",
        lambda s: [{"role": "user", "content": f"[{s}] Write a complete, clean, production-quality Python implementation of a thread-safe LRU cache with per-entry TTL expiration, background cleanup, and hit/miss metrics. Output only Python code."}],
        max_tokens=384,
    )
    measure(
        "decode_edit_140",
        lambda s: [{"role": "user", "content": f"[{s}] Update the following 140-line Python file with two small changes: (1) rename `TelemetryWorkerPool` to `AsyncTelemetryPool`, and (2) add a `clear_dedup_cache(self) -> int` method right after `register()`. Keep every other line identical and output the entire updated file inside a python code block.\n\n```python\n{FILE_140_LINES}\n```"}],
        max_tokens=1400,
    )
    return out


def main():
    ap = argparse.ArgumentParser(description="10-metric benchmark mirroring YASAKANI v0.7.2 PR #72")
    ap.add_argument("--endpoint", required=True, help="e.g. http://127.0.0.1:8187 or http://127.0.0.1:8187/v1")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="full", choices=["full", "nospec"])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    api_key = _load_api_key(args.api_key)
    res = run_suite(args.endpoint, api_key, args.model, args.mode, args.runs)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
