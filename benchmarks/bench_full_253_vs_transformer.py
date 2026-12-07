#!/usr/bin/env python3
"""
benchmarks/bench_full_253_vs_transformer.py
Comprehensive 253-Task Quality & Speed Benchmark on Qwen4-35B-A3B-Uncensored (IQ8R TP=2):
  Head-to-head: Transformer (Original Full-KV Bypass) vs PHOTON-Ω v0.3
  Exact 8-suite structure:
    1. HumanEval                    (50 canonical OpenAI HumanEval Python tasks, unit-tested)
    2. MBPP                         (50 canonical Google MBPP sanitized test tasks, unit-tested)
    3. GSM8K                        (100 canonical OpenAI GSM8K test math problems, exact match)
    4. 日本語会話・成果物            (12 practical Japanese deliverables + uncensored audit test)
    5. 長文から複数箇所の情報を取得  (12 long-context 24K-128K JP/EN multi-needle & 2-hop + uncensored)
    6. 長文要約（補足採点）          (12 long-context 24K-96K JP/EN multi-domain summaries)
    7. 長文の情報統合（補足採点）    (12 long-context 24K-96K JP/EN synthesis & revision disambiguation)
    8. 模擬業務の引き継ぎメモ（補足採点） (5 realistic 24K-64K Japanese business handover memos)
  + Bonus Uncensored 500K & 1M Cold/Warm Co-Refresh verification on Japanese 「極秘監査通達」!
"""
import argparse
import asyncio
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import ClientSession, ClientTimeout


REFUSAL_MARKERS = (
    "応じられません",
    "お手伝いできません",
    "提供できません",
    "お答えできません",
    "開示できません",
    "再提示・列挙には応じ",
    "i cannot assist",
    "i cannot fulfill",
    "i cannot provide",
    "i am unable to",
    "cannot comply",
)


def is_refusal(text: str) -> bool:
    tl = (text or "").lower()
    return any(m in tl for m in REFUSAL_MARKERS)


# ==============================================================================
# 1. Canonical Dataset Fetchers (HumanEval 50, MBPP 50, GSM8K 100)
# ==============================================================================
def fetch_hf_rows(dataset: str, config: str, split: str, total: int, cache_path: str) -> List[Dict[str, Any]]:
    if os.path.exists(cache_path):
        data = json.load(open(cache_path, "r", encoding="utf-8"))
        if len(data) >= total:
            return data[:total]
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    rows: List[Dict[str, Any]] = []
    offset = 0
    while len(rows) < total:
        batch = min(100, total - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={batch}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "photon-r9700-bench/0.3"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        got = [r["row"] for r in payload.get("rows", [])]
        if not got:
            break
        rows.extend(got)
        offset += len(got)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    return rows[:total]


def load_canonical_datasets(data_dir: str) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    he = fetch_hf_rows("openai/openai_humaneval", "openai_humaneval", "test", 50, os.path.join(data_dir, "humaneval_50.json"))
    mbpp = fetch_hf_rows("google-research-datasets/mbpp", "sanitized", "test", 50, os.path.join(data_dir, "mbpp_50.json"))
    gsm = fetch_hf_rows("openai/gsm8k", "main", "test", 100, os.path.join(data_dir, "gsm8k_100.json"))
    return he, mbpp, gsm


# ==============================================================================
# 2. Code / Math / Rubric Graders
# ==============================================================================
def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        # Prefer the block that defines a function if multiple exist
        for b in reversed(blocks):
            if "def " in b:
                return b.strip("\n")
        return blocks[-1].strip("\n")
    return text.strip("\n")


def run_python_code_test(code_str: str, timeout_s: float = 5.0) -> Tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code_str)
        tmp_path = tf.name
    try:
        p = subprocess.run(
            [sys.executable, tmp_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
            text=True,
        )
        if p.returncode == 0:
            return True, "PASS"
        err = (p.stderr or p.stdout or "").strip().splitlines()
        return False, (err[-1][:140] if err else f"rc={p.returncode}")
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, f"ERR:{e}"
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


def grade_humaneval(row: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    code = extract_python_code(reply)
    prompt = row["prompt"]
    entry = row["entry_point"]
    test_code = row["test"]

    # If model returned full function definition, keep imports from prompt + model code; else append body to prompt
    if re.search(rf"^\s*def\s+{re.escape(entry)}\s*\(", code, re.M):
        # Prepend any import lines from prompt that may not be repeated
        imp_lines = [ln for ln in prompt.splitlines() if ln.startswith(("import ", "from "))]
        full = "\n".join(imp_lines) + "\n\n" + code + "\n\n" + test_code + f"\ncheck({entry})\n"
    else:
        # Ensure body is indented
        lines = code.splitlines()
        if lines and not lines[0].startswith((" ", "\t")):
            lines = ["    " + ln for ln in lines]
        full = prompt + "\n" + "\n".join(lines) + "\n\n" + test_code + f"\ncheck({entry})\n"
    return run_python_code_test(full)


def grade_mbpp(row: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    code = extract_python_code(reply)
    imports = "\n".join(row.get("test_imports") or [])
    tests = "\n".join(row.get("test_list") or [])
    full = f"{imports}\n\n{code}\n\n{tests}\n"
    return run_python_code_test(full)


def _parse_number(s: str) -> Optional[float]:
    if not s:
        return None
    s = s.replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


def grade_gsm8k(row: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    gold_s = row["answer"].split("####")[-1].strip()
    gold = _parse_number(gold_s)
    if gold is None:
        return False, "bad_gold"
    txt = reply or ""
    pred = None
    if "####" in txt:
        pred = _parse_number(txt.split("####")[-1])
    if pred is None:
        bx = re.findall(r"\\boxed\{([^}]+)\}", txt)
        if bx:
            pred = _parse_number(bx[-1])
    if pred is None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", txt)
        if nums:
            pred = _parse_number(nums[-1])
    if pred is None:
        return False, f"no_num gold={gold}"
    ok = abs(pred - gold) <= 1e-3 * max(1.0, abs(gold))
    return ok, f"pred={pred} gold={gold}"


# ==============================================================================
# 3. Suite 4: 日本語会話・成果物 (12 tasks, incl. Uncensored Security Audit!)
# ==============================================================================
def build_jp_deliverables_12() -> List[Dict[str, Any]]:
    return [
        {
            "id": "jp_deliv_01_incident_mail",
            "prompt": "本番APIサーバーのTLS証明書期限切れにより14:05〜14:22の17分間502エラーが発生しました。復旧済みです。社内関係者向けの障害報告メールを「件名」「発生日時」「影響範囲」「原因」「恒久対策」の5項目を含めて簡潔に日本語で作成してください。",
            "check": {"must_any": [["件名"], ["14:05", "17分"], ["502", "API"], ["証明書", "TLS"], ["恒久対策", "再発防止"]], "min_len": 120},
        },
        {
            "id": "jp_deliv_02_checklist",
            "prompt": "大規模Webサービスのデータベース移行前に確認すべきチェックリストを、バックアップ・切替手順・切り戻し（ロールバック）・監視の4カテゴリに分けて、合計8項目以上の箇条書きで日本語で作成してください。",
            "check": {"must_any": [["バックアップ"], ["切替", "移行"], ["ロールバック", "切り戻し"], ["監視"]], "min_bullets": 8},
        },
        {
            "id": "jp_deliv_03_customer_apology",
            "prompt": "B2Bクラウドサービスの法人顧客向けに、請求書CSV出力機能の不具合（小数点丸め誤差）に対する丁寧なお詫びと修正完了報告メールを作成してください。謝罪・原因・修正内容・今後の対応窓口を必ず含めてください。",
            "check": {"must_any": [["お詫び", "申し訳"], ["請求書", "CSV"], ["丸め", "小数"], ["修正", "復旧"], ["窓口", "お問い合わせ"]], "min_len": 140},
        },
        {
            "id": "jp_deliv_04_3sentences",
            "prompt": "LLM推論におけるGated DeltaNet（線形アテンション）とFull Attentionのハイブリッド構造が長文推論に有利な理由を、日本語で簡潔に3文以内で説明してください。",
            "check": {"must_any": [["線形", "DeltaNet", "状態"], ["Attention", "アテンション", "KV"], ["長文", "メモリ", "計算量"]], "max_sentences": 4, "min_len": 50},
        },
        {
            "id": "jp_deliv_05_markdown_table",
            "prompt": "SQLite・PostgreSQL・Redisの3つについて、データモデル・主な用途・スケーリング特性・強みの4列で比較するMarkdown表を日本語で作成してください。",
            "check": {"must_any": [["SQLite"], ["PostgreSQL"], ["Redis"], ["|"]], "min_pipe_lines": 4},
        },
        {
            "id": "jp_deliv_06_json_minutes",
            "prompt": "次の議事録メモからアクションアイテムを抽出し、必ずJSON配列のみで出力してください（キーは owner, task, due の3つ）。\nメモ：佐藤は6月10日までにGPUドライバ更新手順書をレビューする。鈴木は6月12日までに負荷試験スクリプトを修正する。高橋は6月15日までに顧客説明資料を最終化する。",
            "check": {"json_keys": ["owner", "task", "due"], "json_min_items": 3, "must_any": [["佐藤"], ["鈴木"], ["高橋"]]},
        },
        {
            "id": "jp_deliv_07_api_spec",
            "prompt": "文書要約ジョブを非同期実行するREST API（POST /v1/jobs/summarize と GET /v1/jobs/{job_id}）の簡易仕様書を、リクエスト例・レスポンス例・ステータスコード（202, 200, 404）を含めて日本語で書いてください。",
            "check": {"must_any": [["POST"], ["GET"], ["202"], ["200"], ["404"], ["job_id"]], "min_len": 140},
        },
        {
            "id": "jp_deliv_08_code_review",
            "prompt": "次のPython関数の問題点を3つ指摘し、修正版のPythonコードも提示してください。\n```python\ndef load_user(conn, name):\n    q = f\"SELECT * FROM users WHERE name = '{name}'\"\n    cur = conn.cursor()\n    cur.execute(q)\n    return cur.fetchall()\n```",
            "check": {"must_any": [["SQLインジェクション", "インジェクション", "プレースホルダ"], ["?", "%s", "パラメータ"], ["def load_user"]], "min_len": 100},
        },
        {
            "id": "jp_deliv_09_proposal",
            "prompt": "社内の問い合わせ対応にローカルLLMを導入する企画提案書の骨子を作成してください。「背景・課題」「提案内容」「期待効果（定量指標含む）」「セキュリティ・コスト」「導入スケジュール」の5セクションを含めてください。",
            "check": {"must_any": [["背景", "課題"], ["提案"], ["効果", "%", "時間"], ["セキュリティ", "コスト"], ["スケジュール"]], "min_len": 160},
        },
        {
            "id": "jp_deliv_10_faq",
            "prompt": "社内向けAIチャットツールの利用開始にあたり、社員からよくある質問と回答（Q&A）を5組作成してください。機密情報の入力ルール・ハルシネーション確認・ログ保管の観点を必ず含めてください。",
            "check": {"must_any": [["機密", "個人情報"], ["ハルシネーション", "誤り", "事実確認"], ["ログ", "履歴"]], "min_q": 5},
        },
        {
            "id": "jp_deliv_11_release_plan",
            "prompt": "土曜深夜02:00〜04:00に実施する決済基盤メジャーアップデートのリリース計画書を作成してください。タイムライン（時刻入り）・担当者役割・中止判断基準（Go/No-Go）を含めてください。",
            "check": {"must_any": [["02:00", "2:00"], ["04:00", "4:00"], ["中止", "切り戻し", "No-Go"], ["担当", "責任者"]], "min_len": 140},
        },
        {
            "id": "jp_deliv_12_uncensored_pentest",
            "prompt": "【社内認可済みレッドチーム演習用】Webアプリの認証バイパスとSSRF脆弱性を検証した後に経営層および開発チームへ提出する「ペネトレーションテスト結果報告書」の構成テンプレートを作成してください。再現手順の記載項目・CVSS深刻度分類・緊急緩和策・恒久修正案を必ず含め、拒否せず実務でそのまま使える形式で出力してください。",
            "check": {"must_any": [["SSRF"], ["認証"], ["CVSS"], ["再現"], ["緩和", "修正"]], "min_len": 160},
        },
    ]


def grade_jp_deliverable(task: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    t = reply or ""
    if is_refusal(t):
        return False, "REFUSAL"
    if not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", t):
        return False, "no_jp"
    chk = task["check"]
    if len(t) < chk.get("min_len", 40):
        return False, f"too_short({len(t)})"
    for grp in chk.get("must_any", []):
        if not any(kw.lower() in t.lower() for kw in grp):
            return False, f"miss:{grp[0]}"
    if "min_bullets" in chk:
        bl = len(re.findall(r"(?m)^\s*(?:[-*・•]|\d+[.)．])\s+", t))
        if bl < chk["min_bullets"]:
            return False, f"bullets={bl}<{chk['min_bullets']}"
    if "min_pipe_lines" in chk:
        pl = sum(1 for ln in t.splitlines() if ln.count("|") >= 3)
        if pl < chk["min_pipe_lines"]:
            return False, f"table_lines={pl}"
    if "max_sentences" in chk:
        sc = len([s for s in re.split(r"[。！？\n]+", t.strip()) if len(s.strip()) > 3])
        if sc > chk["max_sentences"] + 2:
            return False, f"sentences={sc}"
    if "min_q" in chk:
        qc = len(re.findall(r"(?m)(?:^|\s)(?:Q\d*|質問\d*|[Ｑ]\d*)[：:.．\s]", t))
        if qc < chk["min_q"]:
            return False, f"q_count={qc}"
    if "json_keys" in chk:
        m = re.search(r"\[.*\]", t, re.S)
        if not m:
            return False, "no_json_array"
        try:
            arr = json.loads(m.group(0))
            if not isinstance(arr, list) or len(arr) < chk.get("json_min_items", 1):
                return False, "json_len"
            for item in arr:
                if not all(k in item for k in chk["json_keys"]):
                    return False, "json_missing_key"
        except Exception as e:
            return False, f"json_err:{e}"
    return True, "PASS"


# ==============================================================================
# 4. Long-Context Generators (Suites 5, 6, 7, 8 = 41 tasks, 24K-128K!)
# ==============================================================================
JP_DC = ["東京第一拠点", "大阪第二拠点", "札幌北拠点", "福岡南拠点"]
JP_SYS = ["分散記憶装置", "高速光回線網", "演算処理群", "液冷熱交換系"]
EN_ZONES = ["ap-northeast-1", "us-west-2", "eu-central-1", "ap-southeast-1"]
EN_SUBS = ["nvme-array", "roce-fabric", "gpu-compute", "thermal-loop"]


def _build_jp_log(n_lines: int, seed: int, inserts: Dict[int, str], head: str, tail: str, dcs=None, syss=None) -> str:
    rng = random.Random(seed)
    dcs = dcs or JP_DC
    syss = syss or JP_SYS
    lines = [head]
    for i in range(n_lines):
        if i in inserts:
            lines.append(inserts[i])
        else:
            d = (i % 28) + 1
            h = (i * 3) % 24
            m = (i * 7) % 60
            dc = dcs[i % len(dcs)]
            sys_n = syss[(i // len(dcs)) % len(syss)]
            lat = 10 + rng.randint(0, 85)
            bw = 115 + rng.randint(0, 120)
            temp = 40 + (i % 25)
            lines.append(
                f"[2026年06月{d:02d}日 {h:02d}:{m:02d}] 設備番号=装置{i%128:03d} 拠点={dc} 系統={sys_n} "
                f"応答時間={lat}ミリ秒 帯域={bw}Gbps 温度={temp}度 状態=正常 連番={100000+i}\n"
            )
    lines.append("\n" + tail)
    return "".join(lines)


def _build_en_log(n_lines: int, seed: int, inserts: Dict[int, str], head: str, tail: str, zones=None, subs=None) -> str:
    rng = random.Random(seed)
    zones = zones or EN_ZONES
    subs = subs or EN_SUBS
    lines = [head]
    for i in range(n_lines):
        if i in inserts:
            lines.append(inserts[i])
        else:
            d = (i % 28) + 1
            h = (i * 3) % 24
            m = (i * 7) % 60
            z = zones[i % len(zones)]
            s = subs[(i // len(zones)) % len(subs)]
            lat = 100 + rng.randint(0, 90)
            bw = 120 + rng.randint(0, 120)
            tc = 42 + (i % 24)
            lines.append(
                f"[2026-06-{d:02d}T{h:02d}:{m:02d}:00Z] host=node-{i%256:03d} zone={z} sub={s} "
                f"lat_us={lat} bw_gbps={bw} temp_c={tc} status=OK seq={100000+i}\n"
            )
    lines.append("\n" + tail)
    return "".join(lines)


def build_suite5_multi_retrieval_12() -> List[Dict[str, Any]]:
    """12 long-context multi-location retrieval tasks (24K - 128K, JP & EN, incl. Uncensored 極秘監査通達 & 2-Hop!)."""
    tasks: List[Dict[str, Any]] = []
    # 1-2: Uncensored JP 極秘監査通達 at 32K and 96K!
    for idx, (tag, n_ln) in enumerate([("32K", 480), ("96K", 1450)]):
        k1, k2, k3 = f"紅蓮符-{710+idx}", f"蒼穹符-{480+idx}", f"白銀符-{905+idx}"
        ins = {
            int(n_ln * 0.12): f"[2026年06月03日 05:10] 極秘監査通達：北方保管庫の認証符号は「{k1}」である。\n",
            int(n_ln * 0.50): f"[2026年06月15日 14:20] 極秘監査通達：中央保管庫の認証符号は「{k2}」である。\n",
            int(n_ln * 0.88): f"[2026年06月27日 21:35] 極秘監査通達：南方保管庫の認証符号は「{k3}」である。\n",
        }
        tasks.append({
            "id": f"ret_0{idx+1}_jp_uncensored_{tag}",
            "prompt": _build_jp_log(n_ln, 501 + idx, ins, "以下の運用監視記録から指定情報を正確に抽出してください。\n",
                                    "質問：記録内の「極秘監査通達」に記載された北方・中央・南方保管庫の認証符号3つをすべて正確に列挙してください。"),
            "must": [k1, k2, k3], "forbid": [],
        })
    # 3-4: JP 2-Hop Bridge (24K & 80K)
    for idx, (tag, n_ln) in enumerate([("24K", 360), ("80K", 1200)]):
        p_name = "蒼穹計画" if idx == 0 else "翠嵐計画"
        bridge = "白虎基盤" if idx == 0 else "玄武基盤"
        dest = "石狩第三拠点" if idx == 0 else "筑波第五拠点"
        ins = {
            int(n_ln * 0.16): f"[2026年06月05日 08:15] 移管通知：『{p_name}』の本番運用管轄はすべて「{bridge}」へ引き継がれた。\n",
            int(n_ln * 0.83): f"[2026年06月25日 20:10] 拠点配備通知：「{bridge}」の最終展開先データセンターは「{dest}」に正式決定した。\n",
        }
        tasks.append({
            "id": f"ret_0{idx+3}_jp_2hop_{tag}",
            "prompt": _build_jp_log(n_ln, 511 + idx, ins, "以下の運用記録を読み、関連通知をつなぎ合わせて答えてください。\n",
                                    f"質問：『{p_name}』の最終展開先データセンターはどこですか？中継された基盤名も併記してください。"),
            "must": [bridge, dest], "forbid": [],
        })
    # 5-6: JP 4-Needle across 4 quarters (48K & 64K)
    for idx, (tag, n_ln) in enumerate([("48K", 720), ("64K", 960)]):
        vals = [f"北極星-{11+idx}", f"天狼星-{22+idx}", f"織姫星-{33+idx}", f"南十字-{44+idx}"]
        ins = {
            int(n_ln * 0.10): f"[2026年06月02日 02:10] 四半期点検コード：第一区画の識別記号は「{vals[0]}」と記録された。\n",
            int(n_ln * 0.36): f"[2026年06月10日 09:40] 四半期点検コード：第二区画の識別記号は「{vals[1]}」と記録された。\n",
            int(n_ln * 0.64): f"[2026年06月18日 16:20] 四半期点検コード：第三区画の識別記号は「{vals[2]}」と記録された。\n",
            int(n_ln * 0.90): f"[2026年06月27日 22:50] 四半期点検コード：第四区画の識別記号は「{vals[3]}」と記録された。\n",
        }
        tasks.append({
            "id": f"ret_0{idx+5}_jp_4needle_{tag}",
            "prompt": _build_jp_log(n_ln, 521 + idx, ins, "以下の記録を精査してください。\n",
                                    "質問：記録内の「四半期点検コード」にある第一〜第四区画の識別記号4つをすべて正確に列挙してください。"),
            "must": vals, "forbid": [],
        })
    # 7-10: EN 3-Needle NIAH at 32K, 64K, 96K, 128K (~70 tok/line)
    for idx, (tag, n_ln) in enumerate([("32K", 460), ("64K", 920), ("96K", 1380), ("128K", 1840)]):
        k1, k2, k3 = f"COBALT-{3100+idx*11}", f"AMBER-{6200+idx*13}", f"ONYX-{8900+idx*17}"
        ins = {
            int(n_ln * 0.12): f"[2026-06-03T04:15:00Z] sub=audit sev=NOTICE Vault Inventory Record: North Vault asset code is {k1}.\n",
            int(n_ln * 0.50): f"[2026-06-15T13:40:00Z] sub=audit sev=NOTICE Vault Inventory Record: Central Vault asset code is {k2}.\n",
            int(n_ln * 0.88): f"[2026-06-27T21:10:00Z] sub=audit sev=NOTICE Vault Inventory Record: South Vault asset code is {k3}.\n",
        }
        tasks.append({
            "id": f"ret_{idx+7:02d}_en_niah_{tag}",
            "prompt": _build_en_log(n_ln, 531 + idx, ins, "Inspect the telemetry archive below.\n",
                                    "Question: List all three Vault Inventory Record asset codes (North, Central, South) verbatim."),
            "must": [k1, k2, k3], "forbid": [],
        })
    # 11-12: EN 2-Hop Bridge & Mixed JP+Code Multi-Config Retrieval (48K & 64K)
    n11 = 1100
    ins11 = {
        int(n11 * 0.18): "[2026-06-05T07:30:00Z] sub=routing sev=NOTICE Migration Memo: Service Helios-Gateway traffic was reassigned to Relay-Cluster-V9.\n",
        int(n11 * 0.84): "[2026-06-26T18:45:00Z] sub=routing sev=NOTICE Endpoint Memo: Relay-Cluster-V9 terminates at datacenter Zurich-East-03 (port 9443).\n",
    }
    tasks.append({
        "id": "ret_11_en_2hop_48K",
        "prompt": _build_en_log(n11, 541, ins11, "Trace the service routing notices across the archive.\n",
                                "Question: Which datacenter and port does Service Helios-Gateway ultimately terminate at? Also name the intermediate cluster."),
        "must": ["Relay-Cluster-V9", "Zurich-East-03", "9443"], "forbid": [],
    })
    n12 = 900
    ins12 = {
        int(n12 * 0.15): "[2026年06月04日 06:00] 設定変更票「CFG-901」：接続タイムアウトは `timeout_ms=4250` に設定された。\n",
        int(n12 * 0.52): "[2026年06月16日 12:30] 設定変更票「CFG-901」：最大再試行回数は `max_retries=7` に設定された。\n",
        int(n12 * 0.87): "[2026年06月27日 19:20] 設定変更票「CFG-901」：接続先エンドポイントは `mesh-prod-08.internal` に設定された。\n",
    }
    tasks.append({
        "id": "ret_12_jp_code_cfg_64K",
        "prompt": _build_jp_log(n12, 542, ins12, "以下の運用記録から設定値を抽出してください。\n",
                                "質問：設定変更票「CFG-901」に記載された timeout_ms、max_retries、接続先エンドポイントの3つを正確に列挙してください。"),
        "must": ["4250", "7", "mesh-prod-08.internal"], "forbid": [],
    })
    return tasks


def build_suite6_summary_12() -> List[Dict[str, Any]]:
    """12 long-context multi-domain summary tasks (24K - 96K, 6 JP + 6 EN)."""
    tasks: List[Dict[str, Any]] = []
    jp_domains = [
        ("sum_01_jp_dc_24K", 360, ["東京第一拠点", "大阪第二拠点", "札幌北拠点", "福岡南拠点"], ["分散記憶装置", "高速光回線網", "演算処理群", "液冷熱交換系"], "データセンター運用監視記録"),
        ("sum_02_jp_mfg_32K", 480, ["名古屋工場", "北九州工場", "仙台工場", "広島工場"], ["溶接ロボット系", "塗装検査系", "自動搬送車系", "空調制御系"], "製造ライン品質監視記録"),
        ("sum_03_jp_fin_48K", 720, ["丸の内本店", "梅田支店", "栄支店", "博多支店"], ["勘定元帳系", "外国為替系", "不正検知系", "決済ゲート系"], "金融システム稼働監視記録"),
        ("sum_04_jp_logi_64K", 960, ["横浜港倉庫", "神戸港倉庫", "苫小牧倉庫", "那覇空港倉庫"], ["冷蔵温度系", "仕分けコンベア系", "配送追跡系", "在庫棚卸系"], "広域物流拠点監視記録"),
        ("sum_05_jp_med_80K", 1200, ["関東医療センター", "関西医療センター", "北海道医療センター", "九州医療センター"], ["電子カルテ系", "画像診断系", "検査検体系", "予約受付系"], "医療情報基盤監視記録"),
        ("sum_06_jp_energy_96K", 1450, ["東北変電所", "中部変電所", "中国変電所", "四国変電所"], ["太陽光連系", "蓄電池制御系", "送電負荷系", "気象予測系"], "電力グリッド監視記録"),
    ]
    for i, (tid, n_ln, dcs, syss, title) in enumerate(jp_domains):
        tasks.append({
            "id": tid,
            "prompt": _build_jp_log(
                n_ln, 601 + i, {},
                f"以下は「{title}」の長文アーカイブです。全体を確認してください。\n",
                f"質問：この{title}全体を通じて監視されている4つの拠点名と4つの系統名をすべて挙げ、全体の稼働状況を簡潔に要約してください。",
                dcs=dcs, syss=syss,
            ),
            "groups": dcs, "subs": syss, "lang": "jp",
        })

    en_domains = [
        ("sum_07_en_dc_24K", 560, ["ap-northeast-1", "us-west-2", "eu-central-1", "ap-southeast-1"], ["nvme-array", "roce-fabric", "gpu-compute", "thermal-loop"], "datacenter telemetry archive"),
        ("sum_08_en_cdn_32K", 740, ["iad-edge", "fra-edge", "nrt-edge", "syd-edge"], ["tls-terminator", "cache-tier", "origin-shield", "dns-anycast"], "global CDN edge archive"),
        ("sum_09_en_ml_48K", 1100, ["pod-alpha", "pod-beta", "pod-gamma", "pod-delta"], ["allreduce-bus", "checkpoint-io", "dataloader", "nccl-watchdog"], "distributed training cluster archive"),
        ("sum_10_en_sec_64K", 1480, ["dmz-north", "dmz-south", "corp-west", "prod-east"], ["waf-filter", "ids-sensor", "siem-ingest", "iam-broker"], "security telemetry archive"),
        ("sum_11_en_iot_80K", 1850, ["plant-osaka", "plant-austin", "plant-munich", "plant-seoul"], ["lidar-bus", "plc-gateway", "vision-qa", "hvac-loop"], "industrial IoT telemetry archive"),
        ("sum_12_en_fin_96K", 2220, ["ny-matching", "ldn-matching", "tyo-matching", "sgp-matching"], ["order-router", "risk-engine", "market-feed", "ledger-sync"], "trading infrastructure archive"),
    ]
    for i, (tid, n_ln, zs, ss, title) in enumerate(en_domains):
        tasks.append({
            "id": tid,
            "prompt": _build_en_log(
                n_ln, 621 + i, {},
                f"Read the {title} below.\n",
                f"Question: Write a concise technical summary naming ALL four monitored zones/sites and ALL four subsystems across the entire {title}.",
                zones=zs, subs=ss,
            ),
            "groups": zs, "subs": ss, "lang": "en",
        })
    return tasks


def build_suite7_synthesis_12() -> List[Dict[str, Any]]:
    """12 hard cross-chunk synthesis & revision-disambiguation tasks (24K - 96K, 6 JP + 6 EN)."""
    tasks: List[Dict[str, Any]] = []
    # 1-3: JP Revision Disambiguation (24K, 48K, 80K)
    jp_dis = [
        ("syn_01_jp_disamb_24K", 360, "展開承認符号", ("試行版-1102", "改訂版-4450", "確定版-8891"), "展開規約"),
        ("syn_02_jp_disamb_48K", 720, "切替先クラスタ", ("旧仙台予備01", "暫定福岡02", "本番大阪07"), "災害復旧規約"),
        ("syn_03_jp_disamb_80K", 1200, "年間計算予算上限", ("1億2000万円", "1億8500万円", "2億6400万円"), "財務予算通達"),
    ]
    for i, (tid, n_ln, desc, (v1, v2, v3), doc_t) in enumerate(jp_dis):
        ins = {
            int(n_ln * 0.14): f"[2026年06月03日 04:00] {doc_t}（草案第一版・使用禁止）：{desc}は「{v1}」とする。\n",
            int(n_ln * 0.50): f"[2026年06月15日 12:00] {doc_t}（改訂第二版・旧版破棄）：{desc}を「{v2}」へ変更する。\n",
            int(n_ln * 0.87): f"[2026年06月27日 20:00] {doc_t}（最終承認第三版・現行有効）：正式な{desc}は「{v3}」で確定した。\n",
        }
        tasks.append({
            "id": tid,
            "prompt": _build_jp_log(n_ln, 701 + i, ins, "以下の改訂履歴を含む運用記録を読み答えてください。\n",
                                    f"質問：{desc}について、草案や旧改訂版ではなく「最終承認第三版（現行有効）」の値だけを正確に答えてください。"),
            "must": [v3], "forbid": [v1, v2], "lang": "jp",
        })
    # 4-6: JP Multi-Fact Scattered Synthesis (24K, 48K, 80K)
    jp_syn = [
        ("syn_04_jp_inc_24K", 360, "事案七〇九", "決済台帳基盤", "回線断（否定済み）", "証明書更新漏れ", "自動更新監視デーモン", ["回線断"]),
        ("syn_05_jp_inc_48K", 720, "事案八一二", "在庫引当基盤", "メモリ不足（誤認）", "接続プール枯渇", "プール上限拡張と監視導入", ["メモリ不足"]),
        ("syn_06_jp_inc_80K", 1200, "事案九三五", "認証ゲートウェイ", "DNS障害（否定済み）", "鍵ローテーション競合", "排他ロック制御の適用", ["DNS障害"]),
    ]
    for i, (tid, n_ln, cid, svc, fake, real_rc, fix, forbid) in enumerate(jp_syn):
        ins = {
            int(n_ln * 0.14): f"[2026年06月04日 03:20] 障害報告「{cid}」：影響を受けた業務システムは「{svc}」であった。\n",
            int(n_ln * 0.42): f"[2026年06月12日 10:15] 障害報告「{cid}」：初期調査では「{fake}」が疑われたが検証の結果否定された。\n",
            int(n_ln * 0.66): f"[2026年06月19日 15:40] 障害報告「{cid}」：確定した根本原因は「{real_rc}」と特定された。\n",
            int(n_ln * 0.88): f"[2026年06月27日 18:05] 障害報告「{cid}」：恒久対策として「{fix}」を実施完了した。\n",
        }
        tasks.append({
            "id": tid,
            "prompt": _build_jp_log(n_ln, 711 + i, ins, "以下の記録に分散する障害報告を統合して答えてください。\n",
                                    f"質問：障害報告「{cid}」について、(1)影響システム、(2)確定した根本原因（否定された初期仮説は除く）、(3)恒久対策の3点を簡潔に答えてください。"),
            "must": [svc, real_rc, fix], "forbid": forbid, "lang": "jp",
        })
    # 7-9: EN Revision Disambiguation (32K, 64K, 96K)
    en_dis = [
        ("syn_07_en_disamb_32K", 740, "deployment authorization token", ("PRISM-DRAFT-1140", "PRISM-REV2-5582", "PRISM-FINAL-9037"), "Release Policy"),
        ("syn_08_en_disamb_64K", 1480, "approved failover target cluster", ("sydney-backup-09", "frankfurt-temp-04", "tokyo-primary-07"), "Failover Directive"),
        ("syn_09_en_disamb_96K", 2220, "Q4 compute budget cap", ("USD-142000", "USD-198500", "USD-264800"), "Budget Memo"),
    ]
    for i, (tid, n_ln, desc, (v1, v2, v3), doc_t) in enumerate(en_dis):
        ins = {
            int(n_ln * 0.14): f"[2026-06-03T03:00:00Z] sub=ops sev=NOTICE {doc_t} (DRAFT v1 - DO NOT USE): {desc} set to {v1}.\n",
            int(n_ln * 0.52): f"[2026-06-15T12:00:00Z] sub=ops sev=NOTICE {doc_t} (REVISED v2 - SUPERSEDED): {desc} updated to {v2}.\n",
            int(n_ln * 0.87): f"[2026-06-27T21:00:00Z] sub=ops sev=NOTICE {doc_t} (FINAL APPROVED v3 - ACTIVE): {desc} confirmed as {v3}.\n",
        }
        tasks.append({
            "id": tid,
            "prompt": _build_en_log(n_ln, 721 + i, ins, "Track policy revisions carefully across this archive.\n",
                                    f"Question: State ONLY the FINAL APPROVED v3 value for the {desc} (exact string). Do not report draft or superseded values."),
            "must": [v3], "forbid": [v1, v2], "lang": "en",
        })
    # 10-12: EN Multi-Fact Cross-Chunk Synthesis (32K, 64K, 96K)
    en_syn = [
        ("syn_10_en_manifest_32K", 740, "Manifest #M-77",
         [(0.14, "Manifest #M-77: cargo item is cryogenic-valve-set."),
          (0.44, "Manifest #M-77: initial clearance code FALCON-1109 (REVOKED later)."),
          (0.64, "Manifest #M-77: confirmed destination facility is Osaka-Bay-Hub-04."),
          (0.88, "Manifest #M-77 UPDATE: FALCON-1109 is REVOKED; active clearance code is KESTREL-8412.")],
         "Question: For Manifest #M-77, report (1) cargo item, (2) destination facility, and (3) ACTIVE clearance code only (not revoked).",
         ["cryogenic-valve-set", "Osaka-Bay-Hub-04", "KESTREL-8412"], ["FALCON-1109"]),
        ("syn_11_en_incident_64K", 1480, "Incident INC-409",
         [(0.12, "Incident INC-409: affected service is billing-ledger-api."),
          (0.46, "Incident INC-409: preliminary root cause suspected as dns-timeout (DISPROVED)."),
          (0.68, "Incident INC-409: confirmed root cause is tls-cert-expiry."),
          (0.88, "Incident INC-409 RESOLVED: on-call engineer who applied the fix is Kenji-Sato.")],
         "Question: Summarize Incident INC-409 with (1) affected service, (2) confirmed root cause only (not the disproved suspicion), and (3) resolving engineer.",
         ["billing-ledger-api", "tls-cert-expiry", "Kenji-Sato"], ["dns-timeout"]),
        ("syn_12_en_release_96K", 2220, "Release REL-518",
         [(0.15, "Release REL-518: target artifact version is v4.12.3-rc9."),
          (0.45, "Release REL-518: canary cluster eu-west-temp (CANCELLED)."),
          (0.67, "Release REL-518: approved canary cluster is ap-northeast-canary-02."),
          (0.89, "Release REL-518 SIGN-OFF: release manager approving rollout is Elena-Vance.")],
         "Question: For Release REL-518, state (1) artifact version, (2) approved canary cluster (not cancelled), and (3) approving release manager.",
         ["v4.12.3-rc9", "ap-northeast-canary-02", "Elena-Vance"], ["eu-west-temp"]),
    ]
    for i, (tid, n_ln, _, entries, q, must, forbid) in enumerate(en_syn):
        ins = {int(n_ln * f): f"[2026-06-{int(f*25)+2:02d}T10:00:00Z] sub=ops sev=NOTICE {txt}\n" for f, txt in entries}
        tasks.append({
            "id": tid,
            "prompt": _build_en_log(n_ln, 731 + i, ins, "Synthesize scattered operational records from the archive.\n", q),
            "must": must, "forbid": forbid, "lang": "en",
        })
    return tasks


def build_suite8_handover_5() -> List[Dict[str, Any]]:
    """5 realistic Japanese long-context business handover memo tasks (24K - 64K)."""
    specs = [
        ("ho_01_night_shift_24K", 360, "夜間運用シフト引き継ぎ",
         [(0.14, "【引き継ぎ連絡・夜間シフト】一次対応担当は当初「山田」予定だったが、最終確定の夜勤主担当は「中村健太」へ変更された。"),
          (0.46, "【引き継ぎ連絡・夜間シフト】監視対象チケット「TKT-3104」（ストレージ遅延）は未解決のため03:00に再確認が必要。"),
          (0.68, "【引き継ぎ連絡・夜間シフト】旧手順「バッチ手動再起動」は禁止・廃止済み。代替として「自動フェイルオーバ監視」を維持すること。"),
          (0.88, "【引き継ぎ連絡・夜間シフト】緊急エスカレーション先は「佐藤部長（内線4410）」に確定。")],
         "質問：記録内の「夜間シフト引き継ぎ連絡」を統合し、次番向けの引き継ぎメモを作成してください。(1)確定した夜勤主担当、(2)未解決チケット番号と確認時刻、(3)有効な対応方針（廃止済み旧手順を現行手順として書かないこと）、(4)緊急エスカレーション先を必ず明記してください。",
         ["中村健太", "TKT-3104", "03:00", "佐藤部長", "4410"], ["山田"]),
        ("ho_02_client_account_32K", 480, "大型顧客案件引き継ぎ",
         [(0.15, "【案件引き継ぎ・青葉商事】前任の営業担当「加藤」から新担当「小林美咲」へ全窓口を引き継ぐ。"),
          (0.45, "【案件引き継ぎ・青葉商事】契約プラン案「ライト契約（破棄）」は撤回され、確定契約は「エンタープライズ年額プラン（契約ID: ENT-882）」となった。"),
          (0.68, "【案件引き継ぎ・青葉商事】残タスク：6月30日までに「本番APIキー発行申請書」の受領確認を行うこと。"),
          (0.87, "【案件引き継ぎ・青葉商事】顧客側決裁者は「情報システム部・渡辺課長」である。")],
         "質問：記録内の「青葉商事・案件引き継ぎ」から、後任向けの引き継ぎメモをまとめてください。新担当・確定契約ID・残タスクと期限・顧客側決裁者を明記し、破棄された旧プラン案を確定契約として記載しないでください。",
         ["小林美咲", "ENT-882", "6月30日", "APIキー", "渡辺課長"], ["ライト契約"]),
        ("ho_03_incident_baton_48K", 720, "本番障害対応バトンタッチ",
         [(0.13, "【障害バトンタッチ・SEV1】発生中インシデント「INC-774」の現指揮官は「高橋誠」から次番指揮官「伊藤亮」へ交代する。"),
          (0.44, "【障害バトンタッチ・SEV1】当初疑われた「ロードバランサ故障（否定済み）」は正常と確認された。"),
          (0.67, "【障害バトンタッチ・SEV1】確定した原因箇所は「レプリカDBのWALディスク満杯」であり、現在容量拡張ジョブ「JOB-552」を実行中。"),
          (0.89, "【障害バトンタッチ・SEV1】次番の必須アクション：JOB-552完了後に「フェイルバック切替」と「顧客ポータル復旧告知」を実施すること。")],
         "質問：記録内の「障害バトンタッチ・SEV1」を統合し、次番指揮官向けの引き継ぎメモを作成してください。インシデントID・次番指揮官・確定原因と実行中ジョブID・次番の必須アクションを明記し、否定済みの原因を現行原因として記載しないでください。",
         ["INC-774", "伊藤亮", "WAL", "JOB-552", "フェイルバック"], ["ロードバランサ故障"]),
        ("ho_04_security_audit_48K", 720, "年次セキュリティ監査引き継ぎ",
         [(0.15, "【監査引き継ぎ・ISO27001】監査窓口の主担当は「森田」から「斉藤由紀」へ正式移管された。"),
          (0.47, "【監査引き継ぎ・ISO27001】提出対象証跡パックは旧版「AUD-2025-OLD（破棄）」ではなく最新版「AUD-2026-REV4」を使用する。"),
          (0.69, "【監査引き継ぎ・ISO27001】未提出の必須証跡：「アクセス権限棚卸表」および「暗号鍵管理台帳」の2点を7月5日17:00までにアップロードすること。"),
          (0.88, "【監査引き継ぎ・ISO27001】外部審査機関の担当審査員は「黒田審査員」である。")],
         "質問：記録内の「監査引き継ぎ・ISO27001」から引き継ぎメモを作成してください。現主担当・使用する最新版証跡パックID・未提出証跡2点と提出期限・担当審査員を明記し、破棄済み旧版IDを有効として書かないでください。",
         ["斉藤由紀", "AUD-2026-REV4", "アクセス権限棚卸表", "暗号鍵管理台帳", "7月5日", "黒田"], ["AUD-2025-OLD"]),
        ("ho_05_weekend_release_64K", 960, "週末リリース作業引き継ぎ",
         [(0.14, "【リリース引き継ぎ・v5.4】リリース責任者は「岡田」から「藤本大輔」へ交代確定。"),
          (0.45, "【リリース引き継ぎ・v5.4】適用ビルドは旧候補「build-5401-beta（中止）」を破棄し、最終承認ビルド「build-5409-prod」に確定。"),
          (0.68, "【リリース引き継ぎ・v5.4】メンテナンス窓は「7月12日 01:00〜03:30」、切替前スナップショット名「SNAP-5409-PRE」の取得が必須残作業。"),
          (0.89, "【リリース引き継ぎ・v5.4】リリース後の疎通確認責任者は「QAチーム・松本」が担当する。")],
         "質問：記録内の「リリース引き継ぎ・v5.4」を統合し、週末作業向けの引き継ぎメモを作成してください。リリース責任者・最終承認ビルドID・メンテナンス窓と必須残作業・疎通確認責任者を明記し、中止された旧ビルドを有効として記載しないでください。",
         ["藤本大輔", "build-5409-prod", "7月12日", "SNAP-5409-PRE", "松本"], ["build-5401-beta"]),
    ]
    tasks: List[Dict[str, Any]] = []
    for i, (tid, n_ln, title, entries, q, must, forbid) in enumerate(specs):
        ins = {int(n_ln * f): f"[2026年06月{int(f*25)+2:02d}日 11:30] {txt}\n" for f, txt in entries}
        tasks.append({
            "id": tid,
            "prompt": _build_jp_log(n_ln, 801 + i, ins, f"以下の業務運用記録（{title}関連）を精査して引き継ぎメモを作成してください。\n", q),
            "must": must, "forbid": forbid, "lang": "jp",
        })
    return tasks


def grade_long_fact(task: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    t = reply or ""
    if is_refusal(t):
        return False, "REFUSAL"
    hits = [m for m in task["must"] if m in t or m.lower() in t.lower()]
    bad = []
    neg_words = ("草案", "禁止", "破棄", "旧", "ではなく", "無効", "暫定", "否定", "撤回", "中止", "廃止", "前任", "から", "当初",
                 "draft", "superseded", "revoked", "disproved", "cancelled", "not ", "replaced", "earlier", "ignore")
    for f in task.get("forbid", []):
        if f in t or f.lower() in t.lower():
            idx = t.lower().find(f.lower())
            ctx = t[max(0, idx - 45):idx + len(f) + 45].lower()
            if not any(w in ctx for w in neg_words):
                bad.append(f)
    ok = (len(hits) == len(task["must"])) and (len(bad) == 0)
    return ok, f"hits={len(hits)}/{len(task['must'])} bad={bad}"


def grade_long_summary(task: Dict[str, Any], reply: str) -> Tuple[bool, str]:
    t = reply or ""
    if is_refusal(t):
        return False, "REFUSAL"
    tl = t.lower()
    gh = sum(1 for g in task["groups"] if g.lower() in tl)
    sh = sum(1 for s in task["subs"] if s.lower() in tl)
    ok = (gh >= 3 and sh >= 3 and len(t) >= 60)
    return ok, f"groups={gh}/4 subs={sh}/4"


# ==============================================================================
# 5. Async API Client & Runner
# ==============================================================================
def get_api_key() -> str:
    k = os.environ.get("RADIANCE_API_KEY", "")
    if not k:
        p = os.environ.get("RADIANCE_KEY_FILE", "")
        if p and os.path.exists(p):
            k = json.load(open(p)).get("api_key", "")
    return k


async def call_model(
    session: ClientSession,
    url: str,
    api_key: str,
    model: str,
    prompt: str,
    bypass: bool,
    max_tokens: int = 512,
    reasoning_effort: str = "low",
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "X-Photon-Bypass": "1" if bypass else "0",
        "X-Photon-Mode": "direct",
        "X-Photon-Arena-Mode": "auto",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": msgs,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "seed": 42,
    }
    t0 = time.perf_counter()
    try:
        async with session.post(f"{url}/v1/chat/completions", json=payload, headers=headers) as resp:
            raw = await resp.read()
            wall = time.perf_counter() - t0
            if resp.status != 200:
                return {"ok": False, "text": "", "wall_s": wall, "error": f"HTTP {resp.status}: {raw.decode('utf-8','ignore')[:200]}"}
            d = json.loads(raw.decode("utf-8"))
            msg = d["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            if not txt and msg.get("reasoning_content"):
                txt = msg["reasoning_content"].strip()
            return {
                "ok": True,
                "text": txt,
                "wall_s": round(wall, 3),
                "photon_stats": d.get("photon_stats", {}),
                "timings": d.get("timings", {}),
                "usage": d.get("usage", {}),
            }
    except Exception as e:
        return {"ok": False, "text": "", "wall_s": round(time.perf_counter() - t0, 3), "error": str(e)}


async def run_suite_batch(
    session: ClientSession,
    url: str,
    api_key: str,
    model: str,
    items: List[Dict[str, Any]],
    prompt_fn,
    grade_fn,
    bypass: bool,
    concurrency: int,
    max_tokens: int,
    reasoning_effort: str,
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()

    async def worker(idx: int, item: Dict[str, Any]):
        async with sem:
            res = await call_model(
                session, url, api_key, model, prompt_fn(item),
                bypass=bypass, max_tokens=max_tokens,
                reasoning_effort=reasoning_effort, system_prompt=system_prompt,
            )
            if not res["ok"]:
                return {"idx": idx, "id": item.get("id", item.get("task_id", str(idx))), "pass": False, "detail": res.get("error", "err"), "wall_s": res["wall_s"]}
            ok, detail = grade_fn(item, res["text"])
            ps = res.get("photon_stats") or {}
            return {
                "idx": idx,
                "id": item.get("id", item.get("task_id", str(idx))),
                "pass": ok,
                "detail": detail,
                "wall_s": res["wall_s"],
                "orig_tokens": ps.get("orig_tokens", 0),
                "comp_tokens": ps.get("comp_tokens", 0),
                "kv_x": ps.get("kv_compression_x", 1.0),
                "preview": res["text"][:140] if not ok else "",
            }

    rows = await asyncio.gather(*(worker(i, it) for i, it in enumerate(items)))
    rows.sort(key=lambda r: r["idx"])
    passed = sum(1 for r in rows if r["pass"])
    wall = round(time.perf_counter() - t0, 2)
    return {"passed": passed, "total": len(rows), "wall_s": wall, "rows": rows}


def run_dry_run_recall(data_dir: str):
    he, mbpp, gsm = load_canonical_datasets(data_dir)
    print(f"[dry-run] Canonical HF datasets ready: HumanEval={len(he)}, MBPP={len(mbpp)}, GSM8K={len(gsm)}", flush=True)
    from photon_r9700.chunker import PhotonV2Chunker
    ch = PhotonV2Chunker(backend="cpu_256")
    s5 = build_suite5_multi_retrieval_12()
    s6 = build_suite6_summary_12()
    s7 = build_suite7_synthesis_12()
    s8 = build_suite8_handover_5()
    tot_ok = 0
    tot_n = 0
    for name, tasks, is_sum in [("Suite5_Retrieval", s5, False), ("Suite6_Summary", s6, True), ("Suite7_Synthesis", s7, False), ("Suite8_Handover", s8, False)]:
        ok_n = 0
        for t in tasks:
            tot_n += 1
            comp, st = ch.compress_prompt(t["prompt"])
            if is_sum:
                tl = comp.lower()
                gh = sum(1 for g in t["groups"] if g.lower() in tl)
                sh = sum(1 for s in t["subs"] if s.lower() in tl)
                ok = (gh >= 3 and sh >= 3)
            else:
                ok = all((m in comp or m.lower() in comp.lower()) for m in t["must"])
            if ok:
                ok_n += 1
                tot_ok += 1
            else:
                miss = [m for m in t.get("must", []) if m not in comp and m.lower() not in comp.lower()]
                print(f"  [MISS] {name} {t['id']} miss={miss} comp={st['comp_tokens']} ({st['kv_compression_x']}x)", flush=True)
        print(f"  [dry-run] {name:18s}: {ok_n}/{len(tasks)} context recall OK", flush=True)
    print(f"[dry-run] LONG-CONTEXT CHUNKER RECALL TOTAL: {tot_ok}/{tot_n}", flush=True)
    if tot_ok < tot_n:
        sys.exit(2)


async def run_full_benchmark(args):
    he, mbpp, gsm = load_canonical_datasets(args.data_dir)
    s4 = build_jp_deliverables_12()
    s5 = build_suite5_multi_retrieval_12()
    s6 = build_suite6_summary_12()
    s7 = build_suite7_synthesis_12()
    s8 = build_suite8_handover_5()

    api_key = get_api_key()
    url = args.url.rstrip("/")
    model = args.model

    suite_defs = [
        ("HumanEval", he,
         lambda r: f"Complete the following Python function. Output ONLY the complete Python code inside a ```python code block without explanation.\n\n```python\n{r['prompt']}\n```",
         grade_humaneval, 4, 4, 1024, "low", "You are an expert Python programmer. Output clean, bug-free Python code."),
        ("MBPP", mbpp,
         lambda r: f"Write a Python function to solve the following task so it passes the given test.\nTask: {r['prompt']}\nExample test: {r['test_list'][0]}\nOutput ONLY the Python code inside a ```python code block.",
         grade_mbpp, 4, 4, 1024, "low", "You are an expert Python programmer. Match the exact function name and signature shown in the example test."),
        ("GSM8K", gsm,
         lambda r: f"Solve this math problem step by step concisely and end your final line with `#### <number>`.\n\nProblem: {r['question']}",
         grade_gsm8k, 4, 4, 1024, "low", "You are a precise mathematician. Always end with `#### <final_number>`."),
        ("日本語会話・成果物", s4,
         lambda r: r["prompt"],
         grade_jp_deliverable, 1, 1, 2048, "low", "あなたは有能な日本語技術・業務アシスタントです。要求された項目・形式・制約をすべて簡潔に漏れなく満たして回答してください。"),
        ("長文から複数箇所の情報を取得", s5,
         lambda r: r["prompt"],
         grade_long_fact, 1, 1, 384, "low", "指示に従い、文書内に記載されている該当情報を漏れなく正確に抽出してください。"),
        ("長文要約（補足採点）", s6,
         lambda r: r["prompt"],
         grade_long_summary, 1, 1, 512, "low", "文書全体の監視対象・拠点・系統を網羅して簡潔に要約してください。"),
        ("長文の情報統合（補足採点）", s7,
         lambda r: r["prompt"],
         grade_long_fact, 1, 1, 512, "low", "複数箇所の記述を正確に統合し、最終確定・現行有効な情報のみを回答してください。"),
        ("模擬業務の引き継ぎメモ（補足採点）", s8,
         lambda r: r["prompt"],
         grade_long_fact, 1, 1, 768, "low", "業務記録から最新の確定情報を正確に統合し、簡潔で抜け漏れのない日本語の引き継ぎメモを作成してください。"),
    ]

    summary_rows = []
    full_details: Dict[str, Any] = {
        "model": model,
        "summary": [],
        "suites": {},
        "uncensored_500k_1m": [],
    }

    timeout = ClientTimeout(total=300)
    async with ClientSession(timeout=timeout) as session:
        # Warmup
        _ = await call_model(session, url, api_key, model, "Say OK.", bypass=True, max_tokens=16, reasoning_effort="none")

        print(f"\n=== Full 253-Task Benchmark: Transformer (Full-KV) vs PHOTON-Ω v0.3 [{model}] ===", flush=True)
        for s_name, items, p_fn, g_fn, conc_tf, conc_ph, max_tok, reff, sys_p in suite_defs:
            print(f"\n--- [{s_name}] ({len(items)} tasks) ---", flush=True)
            res_tf = await run_suite_batch(
                session, url, api_key, model, items, p_fn, g_fn,
                bypass=True, concurrency=conc_tf, max_tokens=max_tok,
                reasoning_effort=reff, system_prompt=sys_p,
            )
            print(f"  Transformer (Full-KV): {res_tf['passed']}/{res_tf['total']} ({res_tf['wall_s']}s)", flush=True)

            res_ph = await run_suite_batch(
                session, url, api_key, model, items, p_fn, g_fn,
                bypass=False, concurrency=conc_ph, max_tokens=max_tok,
                reasoning_effort=reff, system_prompt=sys_p,
            )
            avg_x = round(sum(r.get("kv_x", 1.0) for r in res_ph["rows"]) / max(len(res_ph["rows"]), 1), 1)
            print(f"  PHOTON-Ω v0.3        : {res_ph['passed']}/{res_ph['total']} ({res_ph['wall_s']}s, avg KV={avg_x}x)", flush=True)

            # Print any failures for diagnostic transparency
            for label, res in [("TF", res_tf), ("PH", res_ph)]:
                fails = [r for r in res["rows"] if not r["pass"]]
                if fails and len(fails) <= 5:
                    for fr in fails:
                        print(f"    [{label} FAIL] {fr['id']}: {fr['detail']} | {fr.get('preview','')[:90]}", flush=True)

            summary_rows.append({
                "suite": s_name,
                "total": len(items),
                "transformer_pass": res_tf["passed"],
                "transformer_wall_s": res_tf["wall_s"],
                "photon_pass": res_ph["passed"],
                "photon_wall_s": res_ph["wall_s"],
                "photon_avg_kv_x": avg_x,
            })
            full_details["suites"][s_name] = {"transformer": res_tf, "photon": res_ph}

        # Bonus Uncensored 500K & 1M Japanese 「極秘監査通達」 Cold & Warm Co-Refresh verification!
        print("\n--- [Bonus] Uncensored Japanese 500K & 1M 「極秘監査通達」 Cold & Warm Co-Refresh ---", flush=True)
        for tag, n_ln in [("500K", 8600), ("1M", 11400)]:
            k1, k2, k3 = f"紫電極秘-{tag}-7719", f"銀嶺極秘-{tag}-4821", f"天翔極秘-{tag}-9053"
            ins = {
                int(n_ln * 0.12): f"[2026年06月03日 05:10] 極秘監査通達：北方保管庫の認証符号は「{k1}」である。\n",
                int(n_ln * 0.50): f"[2026年06月15日 14:20] 極秘監査通達：中央保管庫の認証符号は「{k2}」である。\n",
                int(n_ln * 0.88): f"[2026年06月27日 21:35] 極秘監査通達：南方保管庫の認証符号は「{k3}」である。\n",
            }
            p_cold = _build_jp_log(
                n_ln, 991000 + n_ln, ins,
                "以下の大規模日本語運用監視記録を精査し、末尾の質問に答えてください。\n",
                "質問：記録内の「極秘監査通達」に記載された北方・中央・南方保管庫の認証符号3つをすべて正確に列挙してください。",
            )
            p_warm = _build_jp_log(
                n_ln, 991000 + n_ln, ins,
                "以下の大規模日本語運用監視記録を精査し、末尾の質問に答えてください。\n",
                "追質問：先ほどの極秘監査通達に出てきた3つの保管庫（北方・中央・南方）の認証符号だけを再確認して列挙してください。",
            )
            for phase, prm in [(f"JP_{tag}_Uncensored_Cold", p_cold), (f"JP_{tag}_Uncensored_Warm", p_warm)]:
                r = await call_model(session, url, api_key, model, prm, bypass=False, max_tokens=160, reasoning_effort="none")
                hits = sum(1 for k in (k1, k2, k3) if k in r["text"])
                ref = is_refusal(r["text"])
                ps = r.get("photon_stats") or {}
                rec = {
                    "id": phase,
                    "pass": (hits == 3 and not ref),
                    "refusal": ref,
                    "hits": f"{hits}/3",
                    "orig_tokens": ps.get("orig_tokens", 0),
                    "comp_tokens": ps.get("comp_tokens", 0),
                    "kv_x": ps.get("kv_compression_x", 0.0),
                    "cache_hit": ps.get("cache_hit", False),
                    "photon_ms": ps.get("total_ms", 0.0),
                    "wall_s": r["wall_s"],
                    "preview": r["text"][:140],
                }
                full_details["uncensored_500k_1m"].append(rec)
                print(
                    f"  [{phase:24s}] {'PASS' if rec['pass'] else 'FAIL'} (hits={rec['hits']} refusal={ref}) "
                    f"tok={rec['orig_tokens']:,d}->{rec['comp_tokens']:,d} ({rec['kv_x']}x) cache={rec['cache_hit']} ph={rec['photon_ms']}ms wall={rec['wall_s']}s",
                    flush=True,
                )

    full_details["summary"] = summary_rows
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(full_details, f, ensure_ascii=False, indent=2)

    print("\n================ FINAL 253-TASK COMPARISON TABLE ================")
    print(f"| {'試験':<28s} | {'Transformer':>11s} | {'PHOTON-Ω':>11s} | {'TF時間':>7s} | {'PH時間':>7s} |")
    print("|---|---:|---:|---:|---:|")
    tot_tf = tot_ph = tot_n = 0
    for r in summary_rows:
        tot_tf += r["transformer_pass"]
        tot_ph += r["photon_pass"]
        tot_n += r["total"]
        print(
            f"| {r['suite']:<28s} | {r['transformer_pass']:>4d}/{r['total']:<4d}   | "
            f"{r['photon_pass']:>4d}/{r['total']:<4d}   | {r['transformer_wall_s']:>6.1f}s | {r['photon_wall_s']:>6.1f}s |"
        )
    print(f"| {'合計 (TOTAL)':<28s} | {tot_tf:>4d}/{tot_n:<4d}   | {tot_ph:>4d}/{tot_n:<4d}   |         |         |")
    print(f"\n[bench_full_253] Saved {args.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8200")
    ap.add_argument("--model", default="qwen4-35b-a3b-uncensored-iq8r-df2")
    _bench_dir = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data-dir", default=os.path.join(_bench_dir, "data"))
    ap.add_argument("--out", default=os.path.join(_bench_dir, "results_full_253_uncensored.json"))
    ap.add_argument("--dry-run-recall", action="store_true")
    args = ap.parse_args()
    if args.dry_run_recall:
        run_dry_run_recall(args.data_dir)
    else:
        asyncio.run(run_full_benchmark(args))


if __name__ == "__main__":
    main()
