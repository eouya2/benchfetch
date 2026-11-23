import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from benchrun.provider import ChatClient, ProviderError, normalize_base_url


class BaseURLTests(unittest.TestCase):
    def test_preserves_gateway_and_port(self):
        self.assertEqual(
            normalize_base_url("https://example.test:8443/gateway/v1///"),
            "https://example.test:8443/gateway/v1",
        )

    def test_rejects_invalid_or_ambiguous_urls(self):
        for url in (
            "//example.test/v1", "ftp://example.test", "http:///v1", "https://host:bad",
            "https://user:secret@host", "https://@host", "https://host?", "https://host#",
            "https://host/v1?x=1", "https://host\\v1", "https://bad host",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                normalize_base_url(url)


class ChatClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_payload_and_normalized_response(self):
        payload = {"model": "m", "messages": [{"role": "user", "content": "Q"}], "max_tokens": 80}
        url = "https://example.test:8443/gateway/v1/chat/completions"
        requests = []

        def handler(request):
            requests.append(request)
            self.assertEqual(str(request.url), url)
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.headers["authorization"], "Bearer test-key")
            self.assertEqual(json.loads(request.content), payload)
            return httpx.Response(200, json={
                "choices": [{
                    "finish_reason": "length",
                    "message": {
                        "content": "prefix<think>inline</think>answer<think>unfinished",
                        "reasoning_content": "separate",
                    },
                }],
                "usage": {
                    "prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens_details": {"reasoning_tokens": 5},
                },
            })

        async with ChatClient(
            "https://example.test:8443/gateway/v1/", api_key="test-key",
            transport=httpx.MockTransport(handler),
        ) as client:
            self.assertEqual(client.url, url)
            result = await client.generate(payload)
            await client.generate(payload)
        self.assertEqual(len(requests), 2)
        self.assertEqual(result.text, "prefixanswer")
        self.assertEqual(result.reasoning, "separate\ninlineunfinished")
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(result.usage, {
            "prompt_tokens": 15, "completion_tokens": 10, "total_tokens": 25,
            "cached_prompt_tokens": 0, "reasoning_tokens": 5,
        })
        self.assertEqual(result.attempts, 1)

    async def test_fatal_401_never_retries_or_echoes_secrets(self):
        calls = 0

        def handler(request):
            nonlocal calls
            calls += 1
            return httpx.Response(401, text="private response")

        async with ChatClient(
            "https://example.test", api_key="secret-key", transport=httpx.MockTransport(handler)
        ) as client:
            with self.assertRaises(ProviderError) as caught:
                await client.generate({})
        self.assertTrue(caught.exception.fatal)
        self.assertEqual(caught.exception.attempts, 1)
        self.assertEqual(calls, 1)
        self.assertNotIn("private response", str(caught.exception))
        self.assertNotIn("secret-key", str(caught.exception))

    async def test_transport_and_status_retries_honor_retry_after(self):
        calls = 0

        def handler(request):
            nonlocal calls
            calls += 1
            self.assertNotIn("authorization", request.headers)
            if calls == 1:
                raise httpx.ReadTimeout("private transport error")
            if calls == 2:
                return httpx.Response(429, headers={"Retry-After": "2"})
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

        with patch("benchrun.provider.asyncio.sleep", new_callable=AsyncMock) as sleep:
            async with ChatClient("https://example.test", transport=httpx.MockTransport(handler)) as client:
                result = await client.generate({})
        self.assertEqual(result.text, "OK")
        self.assertEqual(result.attempts, 3)
        self.assertEqual(calls, 3)
        self.assertEqual([call.args for call in sleep.await_args_list], [(0.5,), (2.0,)])

    async def test_exhausted_retryable_errors_are_nonfatal(self):
        for status in (None, 408, 429, 503):
            calls = 0

            def handler(request):
                nonlocal calls
                calls += 1
                if status is None:
                    raise httpx.ConnectError("private transport error")
                return httpx.Response(status)

            with self.subTest(status=status), patch("benchrun.provider.asyncio.sleep", new_callable=AsyncMock):
                async with ChatClient(
                    "https://example.test", max_attempts=2, transport=httpx.MockTransport(handler)
                ) as client:
                    with self.assertRaises(ProviderError) as caught:
                        await client.generate({})
                self.assertFalse(caught.exception.fatal)
                self.assertEqual(caught.exception.attempts, 2)
                self.assertEqual(calls, 2)
                self.assertNotIn("private transport error", str(caught.exception))

    async def test_malformed_success_is_nonfatal_without_retry(self):
        for body in (b"private invalid JSON", b'{"choices":[]}', b'{"choices":[{"message":{"content":3}}]}'):
            with self.subTest(body=body):
                transport = httpx.MockTransport(lambda _: httpx.Response(200, content=body))
                async with ChatClient("https://example.test", transport=transport) as client:
                    with self.assertRaises(ProviderError) as caught:
                        await client.generate({})
                self.assertEqual(caught.exception.kind, "malformed_response")
                self.assertFalse(caught.exception.fatal)
                self.assertEqual(caught.exception.attempts, 1)
                self.assertNotIn("private invalid JSON", str(caught.exception))

    async def test_refusal_is_an_empty_completion(self):
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={
            "choices": [{"finish_reason": "content_filter", "message": {"content": None, "refusal": "No"}}],
        }))
        async with ChatClient("https://example.test", transport=transport) as client:
            result = await client.generate({})
        self.assertEqual(result.text, "")
        self.assertEqual(result.finish_reason, "content_filter")
        self.assertEqual(result.usage, {})

    async def test_cancellation_propagates(self):
        def handler(request):
            raise asyncio.CancelledError

        async with ChatClient("https://example.test", transport=httpx.MockTransport(handler)) as client:
            with self.assertRaises(asyncio.CancelledError):
                await client.generate({})
