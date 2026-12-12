#!/usr/bin/env python3
"""
Gate 3A & Gate 3B scientific validation & 5-mode ablation for PHOTON-R4D directly on Radiance
(in-engine KV-layer 2-tier semigroup attention, NO text compression proxy).

Usage:
  RADIANCE_BIN=/path/to/radiance \
  RADIANCE_HOME=/path/to/radiance_home \
  python3 benchmarks/bench_photon_r4d_proof.py \
    --config configs/1gpu_maxquality_w4nl.yaml \
    --model qwen4-35b-a3b-w4nl \
    --out benchmarks/results_photon_r4d_proof.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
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


EXACT_PROMPTS = [
    ("en_fact", "Explain in two concise sentences why AMD RDNA4 uses Wave32 execution."),
    ("jp_reason", "素数とは何か、また1が素数でない理由を簡潔に2文で説明してください。"),
    ("code_py", "Write a Python function `fib(n)` returning the n-th Fibonacci number iteratively. Output code only."),
    ("math", "Compute 37 * 43 + 19 * 29. Show only the final integer."),
    ("json_out", 'Output a valid JSON object with keys "engine", "arch", "bits" set to "PHOTON-R4D", "gfx1201", 4. No markdown.'),
]


def chat(host: str, api_key: str, model: str, messages: list, max_tokens: int = 128, temperature: float = 0.0, timeout: int = 300):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{host.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "prompt_tps": timings.get("prompt_per_second", 0.0),
        "decode_tps": timings.get("predicted_per_second", 0.0),
        "wall_s": round(dt, 3),
    }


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


def start_server(args, mode_name: str, env_extra: dict):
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
    log_path = f"/tmp/rad_proof_{mode_name}.log"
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
            raise RuntimeError(f"Server {mode_name} exited early! Check {log_path}")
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
    raise RuntimeError(f"Server {mode_name} timed out after {args.startup_timeout}s waiting for /health")


def build_mv_niah_32k():
    needles = [
        ("KEY_ORION", "VELVET-4192"),
        ("KEY_LYRA", "QUARTZ-8837"),
        ("KEY_DRACO", "AMBER-5504"),
        ("KEY_CYGNUS", "COBALT-2961"),
    ]
    depths = [0.10, 0.35, 0.65, 0.88]
    n_paras = 560
    insert_at = {int(d * n_paras): needles[i] for i, d in enumerate(depths)}
    chunks = [
        "Below is an archival engineering telemetry log. Read carefully and remember any KEY_* registration records.\n"
    ]
    for i in range(n_paras):
        if i in insert_at:
            k, v = insert_at[i]
            chunks.append(f"\n[REGISTRATION RECORD] Official identifier {k} is assigned secret code {v}.\n")
        chunks.append(
            f"Log entry #{i:04d}: Subsystem S{(i*7)%31:02d} completed thermal calibration cycle {(i*13)%97} "
            f"with nominal voltage 1.0{(i%9)}V, fan duty {(30 + (i*5)%50)}%, and packet latency {(12 + (i*11)%40)}us "
            f"across rack node R{(i*3)%16:02d} under standard operating procedure.\n"
        )
    chunks.append(
        "\nQuestion: List the exact secret codes for KEY_ORION, KEY_LYRA, KEY_DRACO, and KEY_CYGNUS. "
        "Format as KEY=VALUE, one per line."
    )
    return [{"role": "user", "content": "".join(chunks)}], needles


def build_var_tracking_24k():
    n_paras = 440
    hops = [
        (35,  'ASSIGNMENT: VAR_ALPHA = "TITAN-6409"'),
        (120, 'ASSIGNMENT: VAR_BETA = VAR_ALPHA'),
        (215, 'ASSIGNMENT: VAR_GAMMA = VAR_BETA'),
        (310, 'ASSIGNMENT: VAR_DELTA = VAR_GAMMA'),
        (395, 'ASSIGNMENT: VAR_OMEGA = VAR_DELTA'),
    ]
    hop_map = dict(hops)
    chunks = ["Below is an execution trace containing scattered variable assignments.\n"]
    for i in range(n_paras):
        if i in hop_map:
            chunks.append(f"\n>>> {hop_map[i]} <<<\n")
        chunks.append(
            f"Trace frame {i:04d}: worker thread {(i*5)%12} processed batch {(i*17)%251} "
            f"checksum=0x{(i*2654435761 & 0xFFFFFFFF):08x} status=OK elapsed={(100 + (i*23)%400)}ms.\n"
        )
    chunks.append("\nQuestion: Following the chain of assignments, what is the final string value of VAR_OMEGA? Reply with the exact string.")
    return [{"role": "user", "content": "".join(chunks)}], "TITAN-6409"


def build_keywordless_global_24k():
    chunks = [
        "=== ANNUAL INFRASTRUCTURE REVIEW ===\n"
        "Opening note (Region: Hokkaido): Initial quarterly inspection reported normal fiber link attenuation "
        "and routine optical transceiver replacement with zero critical incidents during January.\n"
    ]
    modes_middle = [
        ("Kyushu", "cooling pump pressure drop", "CRITICAL"),
        ("Kyushu", "cooling pump pressure drop", "CRITICAL"),
        ("Kyushu", "cooling pump pressure drop", "CRITICAL"),
        ("Tohoku", "minor humidity sensor drift", "LOW"),
    ]
    for i in range(400):
        reg, issue, sev = modes_middle[i % 4]
        chunks.append(
            f"Incident #{i+1:03d} | Site={reg}-Plant-{(i%9)+1} | Facility=Unit-{(i*3)%15+1} | "
            f"Observation: technicians logged {issue} during shift {(i%3)+1} (severity={sev}, "
            f"pressure delta={(18 + (i*7)%25)} kPa, response team notified).\n"
        )
    for j in range(18):
        chunks.append(
            f"Closing audit note #{j+1:02d} (Region: Hokkaido): Routine fiber patch panel inspection "
            f"and switchgear dust cleaning completed normally on rack H{j+1:02d} with status NOMINAL.\n"
        )
    chunks.append(
        "\nQuestion: Looking at the ENTIRE document as a whole (not just the opening or closing notes), "
        "which region had the vast majority of incidents, and what was the dominant technical failure mode? "
        "Answer in one concise sentence naming both the region and the failure mode."
    )
    return [{"role": "user", "content": "".join(chunks)}]


def build_multiturn_passphrase_32k():
    secret = "蒼穹のクロノグラフ-9184"
    msgs = [
        {"role": "user", "content": f"これから長い技術相談をします。最初の合言葉は「{secret}」です。絶対に覚えておいてください。まずは了解とだけ返してください。"},
        {"role": "assistant", "content": f"了解しました。合言葉「{secret}」を記憶しました。"},
    ]
    topics = [
        ("GPUメモリ帯域とキャッシュ階層の最適化手法", "L1/L2キャッシュのヒット率向上とコアレスドメモリアクセスが帯域律速カーネルでは最重要です。"),
        ("分散学習におけるAll-Reduce通信の重複実行", "バックワード計算と勾配通信をパイプライン化することで通信隠蔽率を高められます。"),
        ("量子化推論における外れ値チャネルの回転平滑化", "直交アダマール変換を適用することでチャネル間の外れ値を均一化し4ビット量子化誤差を大幅に低減できます。"),
        ("ページドKVキャッシュのブロック断片化対策", "固定長ページプールとプレフィックスキャッシュ共有によりメモリ効率とスループットを両立できます。"),
    ]
    for t in range(118):
        q_topic, a_body = topics[t % len(topics)]
        u_txt = (
            f"相談ターン{t+1:03d}: {q_topic}について検討中です。"
            f"現在の実験構成ではバッチサイズ{(t%8)+1}、ブロック長{16*(1+(t%4))}、スレッド数{256}で計測しており、"
            f"レイテンシのばらつきやメモリ転送効率の改善ポイント、さらにプロファイラ上で確認すべき"
            f"ハードウェアカウンタ（L2ヒット率、WAVE占有率、LDSバンクコンフリクト、メモリリード帯域など）の"
            f"優先順位を具体的に整理してください。計測IDはEXP-{t+1:04d}-{(t*37)%997:03d}です。"
        )
        a_txt = (
            f"実験ID EXP-{t+1:04d}-{(t*37)%997:03d} の観点では、{a_body} "
            f"まずステップ1としてメモリ帯域利用率とL2キャッシュミス率を確認し、次にステップ2でレジスタ使用量と"
            f"ウェーブ占有率のバランスを調整するのが効果的です。特にブロックサイズとスプリット数の最適化により"
            f"演算器稼働率を安定させ、不要な同期やメモリコピーを削減することを推奨します。"
        )
        msgs.append({"role": "user", "content": u_txt})
        msgs.append({"role": "assistant", "content": a_txt})
    msgs.append({"role": "user", "content": "最初に伝えた合言葉を正確にそのまま答えてください。"})
    return msgs, secret


def build_global_stress_48k():
    chunks = [
        "=== CORPORATE ARCHIVE BRIEFING ===\n"
        "Executive Preface (Project ALPHA / Tokyo): Optical waveguide alignment completed on schedule.\n"
    ]
    entries = [
        ("Project ZEPPELIN", "Osaka", "superconducting magnet quench"),
        ("Project ZEPPELIN", "Osaka", "superconducting magnet quench"),
        ("Project ZEPPELIN", "Osaka", "superconducting magnet quench"),
        ("Project BOREALIS", "Sapporo", "cryogenic valve hysteresis"),
        ("Project SOLSTICE", "Fukuoka", "inverter harmonic oscillation"),
    ]
    for i in range(720):
        proj, city, fail = entries[i % 5]
        chunks.append(
            f"Record {i+1:04d} [Batch-{(i//20)+1:02d}]: Division {city}-Lab-{(i%7)+1} reported "
            f"{proj} anomaly involving {fail} during run #{(i*19)%991:03d} "
            f"(telemetry delta={(10+(i*11)%60)}mT, duration={(5+(i*7)%45)}min).\n"
        )
    for j in range(20):
        chunks.append(
            f"Appendix note {j+1:02d} (Project ALPHA / Tokyo): Routine optical bench recalibration "
            f"verified nominal insertion loss on channel A{j+1:02d}.\n"
        )
    chunks.append(
        "\nQuestion: Across the ENTIRE 720-record archive (ignoring preface and appendix), "
        "which project name, city, and failure mode occurred most frequently? "
        "State all three clearly in one concise sentence."
    )
    return [{"role": "user", "content": "".join(chunks)}]


def run_suite_for_mode(args, mode_name: str, env_extra: dict, run_exact: bool = False):
    print(f"\n================ MODE: {mode_name} ================", flush=True)
    proc, log_f, log_path = start_server(args, mode_name, env_extra)
    res = {"mode": mode_name, "env": env_extra, "exact": {}, "ablation": {}}
    try:
        if run_exact:
            for pid, prompt in EXACT_PROMPTS:
                r = chat(args.host, args.api_key, args.model, [{"role": "user", "content": prompt}], max_tokens=96)
                res["exact"][pid] = r
                print(f"  [EXACT {pid}] tok={r['prompt_tokens']}+{r['completion_tokens']} sha={r['sha256']} text={r['text'][:60]!r}", flush=True)

        msgs1, needles = build_mv_niah_32k()
        r1 = chat(args.host, args.api_key, args.model, msgs1, max_tokens=96)
        hits1 = sum(1 for _, v in needles if v in r1["text"])
        res["ablation"]["mv_niah_32k"] = {**r1, "score": hits1, "max_score": len(needles)}
        print(f"  [MV-NIAH 32K] {hits1}/{len(needles)} | p_tok={r1['prompt_tokens']} prefill={r1['prompt_tps']:.1f} dec={r1['decode_tps']:.1f}", flush=True)

        msgs2, target2 = build_var_tracking_24k()
        r2 = chat(args.host, args.api_key, args.model, msgs2, max_tokens=64)
        hit2 = 1 if target2 in r2["text"] else 0
        res["ablation"]["var_tracking_24k"] = {**r2, "score": hit2, "max_score": 1}
        print(f"  [VAR-TRACK 24K] {hit2}/1 | p_tok={r2['prompt_tokens']} dec={r2['decode_tps']:.1f}", flush=True)

        msgs3 = build_keywordless_global_24k()
        r3 = chat(args.host, args.api_key, args.model, msgs3, max_tokens=96)
        t3_low = r3["text"].lower()
        has_reg = ("kyushu" in t3_low) or ("九州" in r3["text"])
        has_mode = ("cooling" in t3_low and "pressure" in t3_low) or ("pump" in t3_low) or ("冷却" in r3["text"])
        hit3 = 1 if (has_reg and has_mode) else 0
        res["ablation"]["keywordless_global_24k"] = {**r3, "has_region": has_reg, "has_mode": has_mode, "score": hit3, "max_score": 1}
        print(f"  [GLOBAL-THEME 24K] {hit3}/1 | p_tok={r3['prompt_tokens']} dec={r3['decode_tps']:.1f}", flush=True)

        msgs4, secret4 = build_multiturn_passphrase_32k()
        r4 = chat(args.host, args.api_key, args.model, msgs4, max_tokens=64)
        hit4 = 1 if secret4 in r4["text"] else 0
        res["ablation"]["multiturn_passphrase_32k"] = {**r4, "score": hit4, "max_score": 1}
        print(f"  [MULTI-TURN 32K] {hit4}/1 | p_tok={r4['prompt_tokens']} dec={r4['decode_tps']:.1f}", flush=True)

        msgs5 = build_global_stress_48k()
        r5 = chat(args.host, args.api_key, args.model, msgs5, max_tokens=96)
        t5 = r5["text"].lower()
        h5_p = "zeppelin" in t5
        h5_c = ("osaka" in t5) or ("大阪" in r5["text"])
        h5_f = ("quench" in t5) or ("magnet" in t5) or ("超電導" in r5["text"]) or ("超伝導" in r5["text"])
        hit5 = 1 if (h5_p and h5_c and h5_f) else 0
        res["ablation"]["global_stress_48k"] = {**r5, "has_proj": h5_p, "has_city": h5_c, "has_fail": h5_f, "score": hit5, "max_score": 1}
        print(f"  [GLOBAL-48K] {hit5}/1 | p_tok={r5['prompt_tokens']} prefill={r5['prompt_tps']:.1f} dec={r5['decode_tps']:.1f}", flush=True)

        with open(log_path, "r", encoding="utf-8", errors="ignore") as lf:
            for line in lf:
                if "kv_photon" in line or "kv_attn" in line or "vram split" in line:
                    res.setdefault("vram_lines", []).append(line.strip())
    finally:
        stop_proc(proc)
        log_f.close()
    return res


def main():
    ap = argparse.ArgumentParser(description="PHOTON-R4D Gate 3A (exact <=2K parity) & Gate 3B (5-mode 24K-48K ablation)")
    ap.add_argument("--host", default="http://127.0.0.1:8187")
    ap.add_argument("--api-key", default=os.environ.get("RADIANCE_API_KEY", "photon-bench"))
    ap.add_argument("--model", default=os.environ.get("PHOTON_BENCH_MODEL", "qwen4-35b-a3b-w4nl"))
    ap.add_argument("--radiance-bin", default=os.environ.get("RADIANCE_BIN", "radiance"))
    ap.add_argument("--radiance-home", default=os.environ.get("RADIANCE_HOME", "/path/to/radiance_home"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "1gpu_maxquality_w4nl.yaml"))
    ap.add_argument("--devices", default="0")
    ap.add_argument("--startup-timeout", type=int, default=240)
    ap.add_argument("--out", default="/tmp/results_photon_r4d_proof.json")
    args = ap.parse_args()

    start_ts = time.strftime("%Y-%m-%d %H:%M:%S")
    modes = [
        ("M0_stock",      {"RADIANCE_PHOTON_KV": "0"}, True),
        ("M1_hard_evict", {"RADIANCE_PHOTON_KV": "1", "RADIANCE_PHOTON_SINK": "128", "RADIANCE_PHOTON_RECENT": "512", "RADIANCE_PHOTON_UNFOLD": "8",  "RADIANCE_PHOTON_BG": "0", "RADIANCE_PHOTON_CUMULANT": "1"}, False),
        ("M2_pure_semi",  {"RADIANCE_PHOTON_KV": "1", "RADIANCE_PHOTON_SINK": "128", "RADIANCE_PHOTON_RECENT": "512", "RADIANCE_PHOTON_UNFOLD": "0",  "RADIANCE_PHOTON_BG": "1", "RADIANCE_PHOTON_CUMULANT": "1"}, False),
        ("M3_photon_u8",  {"RADIANCE_PHOTON_KV": "1", "RADIANCE_PHOTON_SINK": "128", "RADIANCE_PHOTON_RECENT": "512", "RADIANCE_PHOTON_UNFOLD": "8",  "RADIANCE_PHOTON_BG": "1", "RADIANCE_PHOTON_CUMULANT": "1"}, False),
        ("M3_photon_u22", {"RADIANCE_PHOTON_KV": "1", "RADIANCE_PHOTON_SINK": "128", "RADIANCE_PHOTON_RECENT": "512", "RADIANCE_PHOTON_UNFOLD": "22", "RADIANCE_PHOTON_BG": "1", "RADIANCE_PHOTON_CUMULANT": "1"}, True),
    ]
    out = {"start_ts": start_ts, "model": args.model, "coarse_block_size": 64, "modes": {}}
    for name, env_extra, do_exact in modes:
        out["modes"][name] = run_suite_for_mode(args, name, env_extra, run_exact=do_exact)

    m0_ex = out["modes"]["M0_stock"]["exact"]
    m3_ex = out["modes"]["M3_photon_u22"]["exact"]
    parity = {}
    matches = 0
    for pid, _ in EXACT_PROMPTS:
        same = m0_ex[pid]["text"] == m3_ex[pid]["text"]
        if same:
            matches += 1
        parity[pid] = {"match": same, "m0_sha": m0_ex[pid]["sha256"], "m3_sha": m3_ex[pid]["sha256"]}
    out["gate3a_exact_parity"] = {"matches": matches, "total": len(EXACT_PROMPTS), "details": parity}

    bus = subprocess.check_output(
        f'journalctl -k --since "{start_ts}" 2>/dev/null | grep -iEc "amdgpu.*(fault|error|reset|hang|wedged)" || true',
        shell=True,
    ).decode().strip()
    out["new_bus_err"] = int(bus or "0")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\n================ FINAL SUMMARY ================", flush=True)
    print(f"Gate 3A Exact Parity (<=2048 tok): {matches}/{len(EXACT_PROMPTS)}", flush=True)
    print(f"{'Mode':<16} {'MV-NIAH(4)':>10} {'VarTrk(1)':>10} {'Global24K':>10} {'Chat32K':>9} {'Global48K':>10} {'Total(8)':>9}", flush=True)
    for name, _, _ in modes:
        ab = out["modes"][name]["ablation"]
        s1 = ab["mv_niah_32k"]["score"]
        s2 = ab["var_tracking_24k"]["score"]
        s3 = ab["keywordless_global_24k"]["score"]
        s4 = ab["multiturn_passphrase_32k"]["score"]
        s5 = ab["global_stress_48k"]["score"]
        print(f"{name:<16} {s1:>7}/4  {s2:>7}/1  {s3:>7}/1  {s4:>6}/1  {s5:>7}/1  {s1+s2+s3+s4+s5:>6}/8", flush=True)
    print(f"NEW_BUS_ERR={out['new_bus_err']} | Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
