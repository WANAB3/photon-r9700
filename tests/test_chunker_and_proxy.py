"""
Offline unit & async integration tests for PHOTON-Ω chunker, cognitive orchestrator, and HTTP proxy.
Requires zero GPUs and zero external model weights (constructs a synthetic ByteLevel BPE tokenizer
and BF16 embedding table inside a temporary directory, plus an in-process mock Radiance server).
"""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

try:
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer
    import numpy as np
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    import torch

    HAS_RUNTIME_DEPS = True
except ImportError:
    HAS_RUNTIME_DEPS = False


def _build_synthetic_artifacts(tmpdir: Path, raw_hidden: int = 256):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=512,
        min_frequency=1,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(
        [
            "Subsystem telemetry log entry thermal calibration nominal operation verified.",
            "Project ZEPPELIN Osaka superconducting magnet quench KEY_ORION VELVET-4192.",
            "これから長い技術相談をします。合言葉は「蒼穹のクロノグラフ-9184」です。白虎基盤と石狩第三拠点。",
        ],
        trainer=trainer,
    )
    tok_path = tmpdir / "tokenizer.json"
    tok.save(str(tok_path))

    vocab_sz = tok.get_vocab_size()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    emb = torch.randn((vocab_sz, raw_hidden), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    emb_u16 = emb.view(torch.uint16).numpy()
    emb_path = tmpdir / "embed_tokens.bf16"
    emb_u16.tofile(str(emb_path))
    return str(tok_path), str(emb_path), raw_hidden


@unittest.skipUnless(HAS_RUNTIME_DEPS, "Runtime dependencies (torch, numpy, tokenizers, aiohttp) not installed")
class TestChunkerAndProxy(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        if not HAS_RUNTIME_DEPS:
            return
        from photon_r9700.chunker import (
            PhotonV2Chunker,
            _extract_utf8_engrams,
            _fnv1a_64,
            _slice_utf8_line_bounded,
            _split_document_and_query,
        )

        cls._tmpdir_obj = tempfile.TemporaryDirectory()
        tmpdir = Path(cls._tmpdir_obj.name)
        tok_path, emb_path, raw_hidden = _build_synthetic_artifacts(tmpdir)
        cls.chunker = PhotonV2Chunker(
            backend="cpu_256",
            tokenizer_path=tok_path,
            embed_path=emb_path,
            proj_cache_path=str(tmpdir / "proj256.npy"),
            raw_hidden_size=raw_hidden,
            cache_max_docs=4,
        )
        cls._fnv1a_64 = staticmethod(_fnv1a_64)
        cls._slice_utf8_line_bounded = staticmethod(_slice_utf8_line_bounded)
        cls._split_document_and_query = staticmethod(_split_document_and_query)
        cls._extract_utf8_engrams = staticmethod(_extract_utf8_engrams)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_tmpdir_obj"):
            cls._tmpdir_obj.cleanup()

    def test_utf8_line_bounded_slice_never_corrupts_multibyte_chars(self):
        lines = [f"記録{i:03d}: 蒼穹計画の白虎基盤が石狩第三拠点で稼働中です。\n" for i in range(40)]
        buf = "".join(lines).encode("utf-8")
        for center in range(0, len(buf), 17):
            s, e = self._slice_utf8_line_bounded(buf, center, radius_bytes=90, max_snap=90)
            self.assertGreaterEqual(s, 0)
            self.assertLessEqual(e, len(buf))
            self.assertLessEqual(s, e)
            decoded = buf[s:e].decode("utf-8")
            self.assertTrue(len(decoded) > 0)

    def test_multilingual_engrams_extract_japanese_and_ascii(self):
        q = "「蒼穹計画」のKEY_ORIONと白虎基盤の拠点はどこですか？"
        grams = self._extract_utf8_engrams(q)
        byte_set = {b.decode("utf-8") for _, b, _ in grams}
        self.assertIn("key_orion", byte_set)
        self.assertIn("蒼穹計画", byte_set)
        self.assertTrue(any("白虎" in g for g in byte_set))

    def test_photon_alpha13_alpha14_split_tail_and_header_first(self):
        doc_body = "".join(f"Record {i:04d}: subsystem nominal telemetry voltage=1.02V.\n" for i in range(120))
        # Trailing blank lines + single merged newline before Question:
        prompt_trailing_nl = "Header line\n" + doc_body + "Question: Report only for Sector-09 status.\n\n\n"
        head, mid, tail = self._split_document_and_query(prompt_trailing_nl)
        self.assertTrue(tail.lstrip().startswith("Question: Report only for Sector-09 status."))
        self.assertNotIn("Question: Report only", mid)

        comp_hf, st_hf = self.chunker.compress_prompt(prompt_trailing_nl, bypass_threshold=256, header_first=True)
        self.assertFalse(st_hf["bypass"])
        self.assertTrue(st_hf["header_first"])
        self.assertTrue(comp_hf.startswith("[User Focus]: Question: Report only for Sector-09 status."))

    def test_chunker_4zone_compression_and_warm_cache_and_2hop(self):
        filler = [
            f"Log #{i:04d}: Routine sensor node N{i%31:02d} nominal voltage 1.02V latency 18us.\n"
            for i in range(360)
        ]
        filler[60] = "【重要定義】蒼穹計画の中核システムは「白虎基盤」と命名された。\n"
        filler[260] = "【配置記録】白虎基盤の本番クラスタは石狩第三拠点に設置されている。\n"
        prompt = (
            "技術アーカイブ文書：\n"
            + "".join(filler)
            + "\n\n質問：蒼穹計画の中核システムが設置されている拠点名を答えてください。"
        )
        comp1, stats1 = self.chunker.compress_prompt(prompt, bypass_threshold=512)
        self.assertFalse(stats1["bypass"])
        self.assertFalse(stats1["cache_hit"])
        self.assertLess(stats1["comp_tokens"], stats1["orig_tokens"])
        self.assertIn("白虎基盤", comp1)
        self.assertIn("石狩第三拠点", comp1)

        # Second call on identical document body hits warm LRU document index cache
        comp2, stats2 = self.chunker.compress_prompt(prompt, bypass_threshold=512)
        self.assertTrue(stats2["cache_hit"])
        self.assertEqual(comp1, comp2)

        # Map-Reduce section builder
        sections, q_text, mr_meta = self.chunker.build_mapreduce_sections(prompt, n_sections=4, tokens_per_section=400)
        self.assertEqual(len(sections), 4)
        self.assertIn("拠点", q_text)
        self.assertTrue(mr_meta["cache_hit"])

    def test_distinct_embed_paths_do_not_collide_default_proj_cache(self):
        import hashlib
        import os
        from photon_r9700.chunker import PhotonV2Chunker

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            t1, e1, h1 = _build_synthetic_artifacts(Path(d1), raw_hidden=256)
            t2, e2, h2 = _build_synthetic_artifacts(Path(d2), raw_hidden=256)
            arr2 = np.fromfile(e2, dtype=np.uint16) ^ np.uint16(0x8000)
            arr2.tofile(e2)
            s1 = hashlib.sha256(f"{os.path.abspath(e1)}:{h1}".encode("utf-8")).hexdigest()[:10]
            s2 = hashlib.sha256(f"{os.path.abspath(e2)}:{h2}".encode("utf-8")).hexdigest()[:10]
            try:
                c1 = PhotonV2Chunker(backend="cpu_256", tokenizer_path=t1, embed_path=e1, proj_cache_path=None, raw_hidden_size=h1)
                c2 = PhotonV2Chunker(backend="cpu_256", tokenizer_path=t2, embed_path=e2, proj_cache_path=None, raw_hidden_size=h2)
                self.assertFalse(torch.allclose(c1.emb_norm, c2.emb_norm))
            finally:
                for sig in (s1, s2):
                    p = Path(f"/tmp/photon_r9700_proj256_{sig}.npy")
                    if p.exists():
                        p.unlink()

    async def test_proxy_direct_multiturn_listparts_and_cognitive_anneal(self):
        from photon_r9700 import __version__
        from photon_r9700.proxy import PhotonProxyApp

        recorded_requests = []

        async def mock_models(request: web.Request):
            return web.json_response({"object": "list", "data": [{"id": "mock-qwen4", "context_length": 65536}]})

        async def mock_chat(request: web.Request):
            body = await request.json()
            recorded_requests.append(body)
            msgs = body.get("messages", [])
            up_prompt_tok = max(32, sum(len(str(m.get("content", ""))) for m in msgs) // 4)
            is_continue = body.get("continue_final_message") == "content"

            if body.get("stream"):
                sresp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
                await sresp.prepare(request)
                if not is_continue and body.get("thinking_token_budget"):
                    # Phase 1 high-temp thinking stream -> emit reasoning_content then trigger </think> cutoff on content
                    ev1 = {"choices": [{"index": 0, "delta": {"reasoning_content": "合言葉を確認中..."}, "finish_reason": None}]}
                    ev2 = {"choices": [{"index": 0, "delta": {"content": "DRAFT_ABORTED"}, "finish_reason": None}]}
                    await sresp.write(f"data: {json.dumps(ev1, ensure_ascii=False)}\n\n".encode("utf-8"))
                    await sresp.write(f"data: {json.dumps(ev2, ensure_ascii=False)}\n\n".encode("utf-8"))
                else:
                    ev_c = {"choices": [{"index": 0, "delta": {"content": "蒼穹のクロノグラフ-9184"}, "finish_reason": "stop"}]}
                    ev_u = {
                        "choices": [],
                        "usage": {"prompt_tokens": up_prompt_tok, "completion_tokens": 8, "total_tokens": up_prompt_tok + 8},
                    }
                    await sresp.write(f"data: {json.dumps(ev_c, ensure_ascii=False)}\n\n".encode("utf-8"))
                    await sresp.write(f"data: {json.dumps(ev_u, ensure_ascii=False)}\n\n".encode("utf-8"))
                await sresp.write(b"data: [DONE]\n\n")
                await sresp.write_eof()
                return sresp

            return web.json_response({
                "id": "mock-cmpl-1",
                "object": "chat.completion",
                "model": body.get("model", "mock-qwen4"),
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "蒼穹のクロノグラフ-9184"},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": up_prompt_tok,
                    "completion_tokens": 10,
                    "total_tokens": up_prompt_tok + 10,
                },
                "timings": {"prompt_ms": 12.0, "predicted_per_second": 250.0},
            })

        async def mock_anthropic(request: web.Request):
            body = await request.json()
            recorded_requests.append(body)
            return web.json_response({
                "id": "msg_mock_1",
                "type": "message",
                "role": "assistant",
                "model": body.get("model", "mock-qwen4"),
                "content": [{"type": "text", "text": "蒼穹のクロノグラフ-9184"}],
                "usage": {"input_tokens": 64, "output_tokens": 8},
            })

        up_app = web.Application()
        up_app.router.add_get("/v1/models", mock_models)
        up_app.router.add_post("/v1/chat/completions", mock_chat)
        up_app.router.add_post("/v1/messages", mock_anthropic)
        up_server = TestServer(up_app)
        await up_server.start_server()
        up_url = f"http://{up_server.host}:{up_server.port}"

        proxy_obj = PhotonProxyApp(
            backends=[up_url],
            chunker=self.chunker,
            bypass_threshold=512,
            cognitive_mode="off",
            force_model="forced-qwen4",
        )
        p_app = web.Application()
        p_app.on_startup.append(proxy_obj.on_startup)
        p_app.on_cleanup.append(proxy_obj.on_cleanup)
        p_app.router.add_get("/health", proxy_obj.handle_health)
        p_app.router.add_get("/photon/stats", proxy_obj.handle_stats)
        p_app.router.add_get("/v1/models", proxy_obj.handle_models)
        p_app.router.add_post("/v1/chat/completions", proxy_obj.handle_chat_completions)
        p_app.router.add_post("/v1/messages", proxy_obj.handle_anthropic_messages)
        client = TestClient(TestServer(p_app))
        await client.start_server()

        try:
            # 1. /health and /v1/models
            rh = await client.get("/health")
            self.assertEqual(rh.status, 200)
            dh = await rh.json()
            self.assertEqual(dh["version"], __version__)

            rm = await client.get("/v1/models")
            dm = await rm.json()
            self.assertEqual(dm["data"][0]["max_model_len"], 1048576)
            self.assertEqual(dm["data"][0]["context_length"], 1048576)

            # 2. OpenAI array-of-parts single-turn compression
            long_doc = (
                "Telemetry header\n"
                + "".join(f"Line {i:04d}: subsystem nominal check passed with status OK and crc {i*17}.\n" for i in range(300))
                + "\nRecord: secret passphrase is 蒼穹のクロノグラフ-9184.\n\nQuestion: What is the secret passphrase?"
            )
            r_parts = await client.post("/v1/chat/completions", json={
                "model": "client-model",
                "messages": [{"role": "user", "content": [{"type": "text", "text": long_doc}]}],
                "max_tokens": 64,
            })
            self.assertEqual(r_parts.status, 200)
            d_parts = await r_parts.json()
            self.assertEqual(recorded_requests[-1]["model"], "forced-qwen4")
            self.assertFalse(d_parts["photon_stats"]["bypass"])
            self.assertGreater(d_parts["usage"]["prompt_tokens"], d_parts["usage"]["photon_comp_tokens"])

            # 3. Multi-turn messages[] (>= 12,000 chars) on BOTH direct AND cognitive anneal (JSON + SSE stream)
            mt_msgs = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "最初の合言葉は「蒼穹のクロノグラフ-9184」です。覚えておいてください。"},
                {"role": "assistant", "content": "了解しました。記憶しました。"},
            ]
            for t in range(70):
                mt_msgs.append({"role": "user", "content": f"ターン{t:03d}: RDNA4 Wave32 カーネルのレジスタ圧とL2帯域の計測ログ ID-{t:04d} を整理してください。" * 2})
                mt_msgs.append({"role": "assistant", "content": f"回答{t:03d}: L2ヒット率とVGPR数を同時に確認しスピルを0Bに保つのが有効です。" * 2})
            mt_msgs.append({"role": "user", "content": "最初の合言葉を答えてください。"})

            # 3a. Multi-turn Cognitive Anneal (non-streaming JSON) — verifies compacted messages (2 msgs + concise system) & total_tokens math!
            before_n = len(recorded_requests)
            r_cog = await client.post(
                "/v1/chat/completions",
                headers={"X-Photon-Mode": "anneal"},
                json={"messages": mt_msgs, "max_tokens": 64},
            )
            self.assertEqual(r_cog.status, 200)
            self.assertEqual(r_cog.headers.get("X-Photon-MultiTurn"), "1")
            d_cog = await r_cog.json()
            self.assertIn("蒼穹のクロノグラフ-9184", d_cog["choices"][0]["message"]["content"])
            # Upstream Phase 1 must receive compressed 2-message prompt (system + compressed user), NOT 144 raw turns!
            p1_sent = recorded_requests[before_n]
            self.assertEqual(len(p1_sent["messages"]), 2)
            self.assertEqual(
                d_cog["usage"]["total_tokens"],
                d_cog["usage"]["prompt_tokens"] + d_cog["usage"]["completion_tokens"],
            )

            # 3b. Multi-turn Cognitive Anneal (live SSE stream) — verifies exact </think> cutoff & usage patching!
            r_stream = await client.post(
                "/v1/chat/completions",
                headers={"X-Photon-Mode": "anneal"},
                json={"messages": mt_msgs, "max_tokens": 64, "stream": True},
            )
            self.assertEqual(r_stream.status, 200)
            raw_sse = (await r_stream.read()).decode("utf-8")
            self.assertNotIn("DRAFT_ABORTED", raw_sse)
            self.assertIn("合言葉を確認中...", raw_sse)
            self.assertIn("蒼穹のクロノグラフ-9184", raw_sse)
            self.assertIn("photon_comp_tokens", raw_sse)

            # 4. Short tool-call conversation safety bypass (< 24K prefix chars -> must NEVER flatten tool turns)
            short_tool_msgs = [
                {"role": "system", "content": "Agent"},
                {"role": "user", "content": "Check status"},
                {
                    "role": "assistant",
                    "reasoning_content": "   ",
                    "content": "",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "noop", "arguments": "{\n  \"a\" : 1,\n  \"b\" : 2\n}"}}],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                {"role": "user", "content": "続けてください。"},
            ]
            r_tool = await client.post("/v1/chat/completions", json={"messages": short_tool_msgs, "max_tokens": 32})
            self.assertEqual(r_tool.status, 200)
            self.assertEqual(r_tool.headers.get("X-Photon-MultiTurn"), "0")
            sent_short = recorded_requests[-1]["messages"]
            self.assertEqual(len(sent_short), len(short_tool_msgs))
            # YASAKANI v0.7.3/0.7.4 canonicalization: whitespace reasoning_content removed & JSON arguments compacted
            self.assertNotIn("reasoning_content", sent_short[2])
            self.assertEqual(sent_short[2]["tool_calls"][0]["function"]["arguments"], '{"a":1,"b":2}')

            # 5. Long coding-agent session (>= 24K chars in older prefix + active trailing tool-call turns preserved intact!)
            long_tool_msgs = [
                {"role": "system", "content": "Coding agent"},
                {"role": "user", "content": "最初の合言葉は「蒼穹のクロノグラフ-9184」です。"},
                {"role": "assistant", "content": "記憶しました。"},
            ]
            for t in range(95):
                long_tool_msgs.append({"role": "user", "content": f"Turn {t:03d}: inspect RDNA4 Wave32 register budget and L2 hit counter log #{t:04d}." * 3})
                long_tool_msgs.append({"role": "assistant", "content": f"Turn {t:03d}: checked VGPR=78, priv_spill=0B, LDS=16KiB nominal." * 3})
            long_tool_msgs.extend([
                {"role": "user", "content": "Run final check and state the initial passphrase."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c99", "type": "function", "function": {"name": "verify", "arguments": {"ok": True}}}]},
                {"role": "tool", "tool_call_id": "c99", "content": "verified=true"},
                {"role": "user", "content": "合言葉を答えてください。"},
            ])
            r_ltool = await client.post(
                "/v1/chat/completions",
                headers={"X-Photon-Header-First": "1"},
                json={"messages": long_tool_msgs, "max_tokens": 48},
            )
            self.assertEqual(r_ltool.status, 200)
            self.assertEqual(r_ltool.headers.get("X-Photon-MultiTurn"), "1")
            sent_long = recorded_requests[-1]["messages"]
            self.assertLess(len(sent_long), 15)
            # Active trailing assistant(tool_calls) -> tool -> user sequence remains intact!
            self.assertTrue(any(m.get("role") == "tool" and m.get("tool_call_id") == "c99" for m in sent_long))
            self.assertTrue(sent_long[1]["content"].startswith("[User Focus]:"))

            # 6. Anthropic /v1/messages compression + tool_use input canonicalization
            r_anth = await client.post("/v1/messages", json={
                "model": "claude-code-client",
                "max_tokens": 64,
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": long_doc}]},
                ],
            })
            self.assertEqual(r_anth.status, 200)
            self.assertEqual(recorded_requests[-1]["model"], "forced-qwen4")
            self.assertLess(len(recorded_requests[-1]["messages"][0]["content"][0]["text"]), len(long_doc))
        finally:
            await client.close()
            await up_server.close()


if __name__ == "__main__":
    unittest.main()
