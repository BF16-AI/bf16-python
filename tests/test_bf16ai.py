import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import bf16ai

SYNTHETIC_MANIFEST = {
    "schema_version": 1,
    "generated_at": "2027-01-01T00:00:00Z",
    "endpoints": {
        "openai_base_url": "https://api.bf16.ai/v1",
        "anthropic_base_url": "https://api.bf16.ai",
        "mcp_url": "https://api.bf16.ai/mcp",
        "models_url": "https://api.bf16.ai/v1/models",
        "docs_clients_url": "https://bf16.ai/docs/clients",
    },
    "defaults": {
        "flagship": "acme/future-v9-uncensored",
        "fast": "acme/future-v9-uncensored",
        "coding": "acme/future-v9-uncensored",
        "reasoning": "acme/future-v9-uncensored",
        "budget": "acme/future-v9-uncensored",
        "router": "bf16/auto",
    },
    "aliases": {
        "future9": "acme/future-v9-uncensored",
        "auto": "bf16/auto",
    },
    "families": ["acme", "bf16"],
    "models": [
        {
            "id": "acme/future-v9-uncensored",
            "name": "Acme Future V9 Uncensored",
            "family": "acme",
            "is_router": False,
            "sort_order": 1,
            "context_window": 2097152,
            "max_output_tokens": 262144,
            "pricing_per_million": {
                "input": 0.11,
                "cached_input": 0.02,
                "output": 0.44,
            },
            "capabilities": {
                "vision": True,
                "tool_calling": True,
                "reasoning": True,
            },
            "aliases": ["acme/future-v9-latest"],
        }
    ],
    "clients": {
        "total_count": 49,
        "slugs": ["workbuddy", "future-ide"],
        "snippets": {
            "future-ide": {
                "protocol": "openai-completions",
                "base_url": "https://api.bf16.ai/v1",
                "default_model": "acme/future-v9-uncensored",
            }
        },
    },
}


class _MockServer:
    def __init__(self, *, manifest=None):
        self.manifest = manifest
        self.manifest_hits = 0
        self.chat_models = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_GET(self):  # noqa: N802
                if self.path == "/v1/cli-manifest.json":
                    outer.manifest_hits += 1
                    if outer.manifest is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self._send_json(outer.manifest)
                elif self.path == "/v1/models":
                    self._send_json({"data": [{"id": bf16ai.MODEL_GLM_53}]})
                elif self.path == "/v1/me":
                    if self.headers.get("Authorization") != "Bearer sk-bf16-test":
                        self.send_response(401)
                        self.end_headers()
                        return
                    self._send_json({"balance": {"available_usd": 10.5}, "tier": {"id": 1, "name": "Tier 1"}})
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                outer.chat_models.append(body.get("model"))
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n')
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                self._send_json(
                    {
                        "model": body.get("model"),
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                    }
                )

            def _send_json(self, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class TestBf16Client(unittest.TestCase):
    def test_models_me_chat_and_stream_with_offline_manifest_fallback(self):
        srv = _MockServer(manifest=None)
        try:
            client = bf16ai.Client(api_key="sk-bf16-test", base_url=srv.base_url)
            self.assertIsNone(client.cli_manifest())

            models = client.list_models()
            self.assertEqual(models[0]["id"], bf16ai.MODEL_GLM_53)

            me = client.me()
            self.assertEqual(me["balance"]["available_usd"], 10.5)

            res = client.chat([{"role": "user", "content": "ping"}])
            self.assertEqual(res["choices"][0]["message"]["content"], "ok")
            self.assertEqual(res["model"], bf16ai.MODEL_DEEPSEEK_V41_FLASH)

            chunks = list(client.chat_stream([{"role": "user", "content": "hi"}]))
            self.assertEqual(chunks[0]["choices"][0]["delta"]["content"], "hi")
            self.assertEqual(srv.chat_models[-1], bf16ai.MODEL_DEEPSEEK_V41_FLASH)
        finally:
            srv.close()

    def test_cli_manifest_resolves_synthetic_future_model_alias_pricing_and_client(self):
        srv = _MockServer(manifest=SYNTHETIC_MANIFEST)
        try:
            client = bf16ai.Client(api_key="sk-bf16-test", base_url=srv.base_url)

            manifest = client.cli_manifest()
            self.assertIsNotNone(manifest)
            assert manifest is not None
            self.assertEqual(manifest["defaults"]["flagship"], "acme/future-v9-uncensored")
            self.assertEqual(
                manifest["models"][0]["pricing_per_million"],
                {"input": 0.11, "cached_input": 0.02, "output": 0.44},
            )
            self.assertIn("future-ide", manifest["clients"]["slugs"])
            self.assertEqual(srv.manifest_hits, 1)

            # Cached: omitted model and "default" resolve flagship with zero extra HTTP fetches
            res_omitted = client.chat([{"role": "user", "content": "ping"}])
            self.assertEqual(res_omitted["model"], "acme/future-v9-uncensored")

            res_default = client.chat([{"role": "user", "content": "ping"}], model="default")
            self.assertEqual(res_default["model"], "acme/future-v9-uncensored")

            # Alias resolution from live manifest with zero code changes
            res_alias = client.chat([{"role": "user", "content": "ping"}], model="future9")
            self.assertEqual(res_alias["model"], "acme/future-v9-uncensored")

            # Streaming also resolves default from manifest
            list(client.chat_stream([{"role": "user", "content": "stream"}]))
            self.assertEqual(srv.chat_models[-1], "acme/future-v9-uncensored")
            self.assertEqual(srv.manifest_hits, 1)
        finally:
            srv.close()

    def test_unreachable_manifest_never_crashes_and_falls_back(self):
        client = bf16ai.Client(
            api_key="sk-bf16-test",
            base_url="http://127.0.0.1:1/v1",
            manifest_timeout=0.2,
        )
        self.assertIsNone(client.cli_manifest())
        self.assertEqual(client.resolve_model(None), bf16ai.MODEL_DEEPSEEK_V41_FLASH)
        self.assertEqual(client.resolve_model("default"), bf16ai.MODEL_DEEPSEEK_V41_FLASH)
        self.assertEqual(client.resolve_model("kimi"), bf16ai.MODEL_KIMI_K31_PRO)

    def test_missing_key_raises(self):
        srv = _MockServer(manifest=SYNTHETIC_MANIFEST)
        try:
            client = bf16ai.Client(api_key="", base_url=srv.base_url)
            with self.assertRaises(bf16ai.Bf16Error):
                client.me()
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
