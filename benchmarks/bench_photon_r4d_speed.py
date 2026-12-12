#!/usr/bin/env python3
"""
Gate 3C: Full 10-metric speed benchmark + 64K/128K/240K scaling for PHOTON-R4D directly on Radiance.

Usage:
  RADIANCE_BIN=/path/to/radiance \
  RADIANCE_HOME=/path/to/radiance_home \
  python3 benchmarks/bench_photon_r4d_speed.py \
    --config configs/1gpu_maxquality_w4nl.yaml \
    --model qwen4-35b-a3b-w4nl \
    --out benchmarks/results_photon_r4d_speed.json
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


def _port_in_use(host_url: str) -> bool:
    u = urllib.parse.urlparse(host_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 8187
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def stop_proc(proc: subprocess.Popen | None):
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    time.sleep(1.0)


def start_server(args, tag: str, env_extra: dict):
    if _port_in_use(args.host):
        raise RuntimeError(f"Target endpoint {args.host} is already in use; refusing to disturb running server.")
    env = os.environ.copy()
    dist_dir = str(ROOT / "native" / "dist")
    base_home = args.radiance_home
    rad_home = base_home if dist_dir in base_home.split(":") else f"{dist_dir}:{base_home}"
    ld_parts = [f"{dist_dir}/kernels", f"{base_home.split(':')[-1]}/kernels"]
    if env.get("ROCM_LIB_PATH"):
        ld_parts.append(env["ROCM_LIB_PATH"])
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env.update({
        "HIP_VISIBLE_DEVICES": args.devices,
        "RADIANCE_API_KEY": args.api_key,
        "RADIANCE_HOME": rad_home,
        "LD_LIBRARY_PATH": ":".join(ld_parts),
    })
    for k in list(env.keys()):
        if k.startswith("RADIANCE_PHOTON_"):
            del env[k]
    env.update(env_extra)
    log_path = f"/tmp/rad_speed_{tag}.log"
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        [args.radiance_bin, "--config", args.config],
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    for _ in range(args.startup_timeout):
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"Server {tag} exited early! Check {log_path}")
        try:
            req = urllib.request.Request(
                f"{args.host.rstrip('/')}/health",
                headers={"Authorization": f"Bearer {args.api_key}"},
            )
            with urllib.request.urlopen(req, timeout=2) as r:
                if r.status == 200:
                    time.sleep(0.5)
                    return proc, log_f, log_path
        except Exception:
            time.sleep(1.0)
    stop_proc(proc)
    log_f.close()
    raise RuntimeError(f"Server {tag} timed out after {args.startup_timeout}s")


def chat(host: str, api_key: str, model: str, prompt: str, max_tokens: int = 128, timeout: int = 600):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{host.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    text = (data["choices"][0]["message"].get("content") or "").strip()
    u = data.get("usage", {})
    tm = data.get("timings", {})
    return {
        "text": text[:160],
        "prompt_tokens": u.get("prompt_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
        "prefill_tps": round(tm.get("prompt_per_second", 0.0), 1),
        "decode_tps": round(tm.get("predicted_per_second", 0.0), 1),
        "wall_s": round(dt, 2),
    }


def make_long_niah(n_paras: int, needle: str = "AURORA-9042"):
    pos = n_paras // 3
    parts = ["Archive telemetry log. Locate the unique [MASTER-CODE] entry and answer concisely.\n"]
    for i in range(n_paras):
        if i == pos:
            parts.append(f"\n[MASTER-CODE] The verified master code for this archive is {needle}.\n")
        parts.append(
            f"Entry {i:05d}: Sensor node N{(i*13)%97:02d} in sector {(i*7)%19:02d} measured "
            f"flux={(100 + (i*29)%899)} mW, temp={(22 + (i*5)%18)}.{(i%10)}C, "
            f"crc=0x{((i+1)*2654435761 & 0xFFFFFFFF):08x}, nominal operation verified.\n"
        )
    parts.append(
        "\nQuestion: First state the exact [MASTER-CODE], then write a 120-word technical summary "
        "of how sensor telemetry monitoring ensures hardware reliability."
    )
    return "".join(parts), needle


def run_yasakani_10metric(args, tag: str):
    out_json = f"/tmp/yasakani_10m_{tag}.json"
    script = str(ROOT / "benchmarks" / "bench_vs_yasakani.py")
    env = os.environ.copy()
    env["RADIANCE_API_KEY"] = args.api_key
    cmd = [
        sys.executable,
        script,
        "--endpoint",
        f"{args.host.rstrip('/')}/v1",
        "--model",
        args.model,
        "--mode",
        "full",
        "--runs",
        str(args.runs_10m),
        "--out",
        out_json,
    ]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    data = None
    if p.returncode == 0 and os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    return p.returncode, p.stdout, p.stderr, data


def main():
    ap = argparse.ArgumentParser(description="PHOTON-R4D Gate 3C (10-metric + 64K/128K/240K scaling)")
    ap.add_argument("--host", default="http://127.0.0.1:8187")
    ap.add_argument("--api-key", default=os.environ.get("RADIANCE_API_KEY", "photon-bench"))
    ap.add_argument("--model", default=os.environ.get("PHOTON_BENCH_MODEL", "qwen4-35b-a3b-w4nl"))
    ap.add_argument("--radiance-bin", default=os.environ.get("RADIANCE_BIN", "radiance"))
    ap.add_argument("--radiance-home", default=os.environ.get("RADIANCE_HOME", "/path/to/radiance_home"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "1gpu_maxquality_w4nl.yaml"))
    ap.add_argument("--devices", default="0")
    ap.add_argument("--startup-timeout", type=int, default=240)
    ap.add_argument("--runs-10m", type=int, default=1)
    ap.add_argument("--out", default="/tmp/results_photon_r4d_speed.json")
    args = ap.parse_args()

    start_ts = time.strftime("%Y-%m-%d %H:%M:%S")
    results = {"start_ts": start_ts, "model": args.model, "coarse_block_size": 64, "runs": {}}

    configs = [
        ("M3_photon_u8",  {"RADIANCE_PHOTON_KV": "1", "RADIANCE_PHOTON_SINK": "128", "RADIANCE_PHOTON_RECENT": "512", "RADIANCE_PHOTON_UNFOLD": "8",  "RADIANCE_PHOTON_BG": "1", "RADIANCE_PHOTON_CUMULANT": "1"}),
        ("M3_photon_u22", {"RADIANCE_PHOTON_KV": "1", "RADIANCE_PHOTON_SINK": "128", "RADIANCE_PHOTON_RECENT": "512", "RADIANCE_PHOTON_UNFOLD": "22", "RADIANCE_PHOTON_BG": "1", "RADIANCE_PHOTON_CUMULANT": "1"}),
        ("M0_stock",      {"RADIANCE_PHOTON_KV": "0"}),
    ]

    for tag, env_extra in configs:
        print(f"\n================ GATE 3C: {tag} ================", flush=True)
        proc, log_f, log_path = start_server(args, tag, env_extra)
        entry = {"env": env_extra, "vram": [], "scaling": {}}
        try:
            with open(log_path, "r", encoding="utf-8", errors="ignore") as lf:
                for line in lf:
                    if any(k in line for k in ("kv_attn", "kv_photon", "kv_qsa_bkey", "vram split", "kv cache")):
                        entry["vram"].append(line.strip())

            if tag in ("M3_photon_u8", "M3_photon_u22"):
                print(f"  Running 10-metric benchmark for {tag}...", flush=True)
                rc, so, se, d10 = run_yasakani_10metric(args, tag)
                entry["bench_10m_rc"] = rc
                if d10 is not None:
                    entry["ten_metric"] = d10
                if rc != 0:
                    print(f"  [WARN] bench_vs_yasakani rc={rc}: {se[-400:]}", flush=True)
                else:
                    print(so[-2000:], flush=True)

            for label, n_paras, needle in [
                ("64k",  1250, "SIRIUS-6401"),
                ("128k", 2500, "VEGA-1284"),
                ("240k", 4650, "POLARIS-2409"),
            ]:
                prompt, ndl = make_long_niah(n_paras, needle)
                r = chat(args.host, args.api_key, args.model, prompt, max_tokens=160, timeout=600)
                hit = ndl in r["text"]
                entry["scaling"][label] = {**r, "needle_hit": hit}
                print(
                    f"  [SCALE {label:>4}] p_tok={r['prompt_tokens']:>6} prefill={r['prefill_tps']:>7.1f} t/s | "
                    f"dec={r['decode_tps']:>5.1f} t/s ({r['completion_tokens']} tok) | needle={'PASS' if hit else 'FAIL'} | wall={r['wall_s']}s",
                    flush=True,
                )
        finally:
            stop_proc(proc)
            log_f.close()
        results["runs"][tag] = entry

    bus = subprocess.check_output(
        f'journalctl -k --since "{start_ts}" 2>/dev/null | grep -iEc "amdgpu.*(fault|error|reset|hang|wedged)" || true',
        shell=True,
    ).decode().strip()
    results["new_bus_err"] = int(bus or "0")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nGATE 3C COMPLETE | NEW_BUS_ERR={results['new_bus_err']} | Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
