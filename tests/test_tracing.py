import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import Request

from qdrant_client.context_headers import (
    async_headers,
    async_rest_headers_middleware,
    get_context_headers,
    headers,
    rest_headers_middleware,
)


class TestContextHeaders:
    def test_default_is_empty(self):
        assert get_context_headers() == {}

    def test_sync_headers_sets_and_resets(self):
        assert get_context_headers() == {}
        with headers({"x-tracing-id": "trace-1"}):
            assert get_context_headers() == {"x-tracing-id": "trace-1"}
        assert get_context_headers() == {}

    def test_multiple_headers(self):
        with headers({"x-tracing-id": "trace-1", "x-request-id": "req-1"}):
            h = get_context_headers()
            assert h["x-tracing-id"] == "trace-1"
            assert h["x-request-id"] == "req-1"
        assert get_context_headers() == {}

    def test_nested_sync_headers(self):
        with headers({"x-tracing-id": "outer"}):
            assert get_context_headers() == {"x-tracing-id": "outer"}
            with headers({"x-tracing-id": "inner"}):
                assert get_context_headers()["x-tracing-id"] == "inner"
            assert get_context_headers()["x-tracing-id"] == "outer"
        assert get_context_headers() == {}

    def test_nested_headers_merge(self):
        with headers({"x-tracing-id": "trace-1"}):
            with headers({"x-request-id": "req-1"}):
                h = get_context_headers()
                assert h["x-tracing-id"] == "trace-1"
                assert h["x-request-id"] == "req-1"
            assert get_context_headers() == {"x-tracing-id": "trace-1"}

    def test_nested_headers_case_insensitive_override(self):
        with headers({"X-Tracing-Id": "outer", "X-Keep": "1"}):
            with headers({"x-tracing-id": "inner"}):
                assert get_context_headers() == {"x-tracing-id": "inner", "X-Keep": "1"}
            assert get_context_headers() == {"X-Tracing-Id": "outer", "X-Keep": "1"}
        assert get_context_headers() == {}

    def test_single_call_case_variant_headers_deduplicated(self):
        with headers({"X-Tracing-Id": "first", "x-tracing-id": "second"}):
            assert get_context_headers() == {"x-tracing-id": "second"}
        assert get_context_headers() == {}

    def test_sync_headers_resets_on_exception(self):
        with pytest.raises(RuntimeError):
            with headers({"x-tracing-id": "error-trace"}):
                assert get_context_headers()["x-tracing-id"] == "error-trace"
                raise RuntimeError("test")
        assert get_context_headers() == {}

    @pytest.mark.asyncio
    async def test_async_headers_sets_and_resets(self):
        assert get_context_headers() == {}
        async with async_headers({"x-tracing-id": "async-trace-1"}):
            assert get_context_headers()["x-tracing-id"] == "async-trace-1"
        assert get_context_headers() == {}

    @pytest.mark.asyncio
    async def test_nested_async_headers(self):
        async with async_headers({"x-tracing-id": "outer"}):
            assert get_context_headers()["x-tracing-id"] == "outer"
            async with async_headers({"x-tracing-id": "inner"}):
                assert get_context_headers()["x-tracing-id"] == "inner"
            assert get_context_headers()["x-tracing-id"] == "outer"
        assert get_context_headers() == {}

    @pytest.mark.asyncio
    async def test_nested_async_headers_case_insensitive_override(self):
        async with async_headers({"X-Tracing-Id": "outer", "X-Keep": "1"}):
            async with async_headers({"x-tracing-id": "inner"}):
                assert get_context_headers() == {"x-tracing-id": "inner", "X-Keep": "1"}
            assert get_context_headers() == {"X-Tracing-Id": "outer", "X-Keep": "1"}
        assert get_context_headers() == {}

    @pytest.mark.asyncio
    async def test_async_headers_resets_on_exception(self):
        with pytest.raises(RuntimeError):
            async with async_headers({"x-tracing-id": "error-trace"}):
                assert get_context_headers()["x-tracing-id"] == "error-trace"
                raise RuntimeError("test")
        assert get_context_headers() == {}

    @pytest.mark.asyncio
    async def test_async_tasks_get_isolated_context(self):
        results = {}

        async def task(name: str, trace_id: str):
            async with async_headers({"x-tracing-id": trace_id}):
                await asyncio.sleep(0.01)
                results[name] = get_context_headers()["x-tracing-id"]

        await asyncio.gather(
            task("a", "trace-a"),
            task("b", "trace-b"),
        )
        assert results["a"] == "trace-a"
        assert results["b"] == "trace-b"
        assert get_context_headers() == {}


class TestHttpMiddleware:
    def test_sync_middleware_adds_headers(self):
        request = Request("GET", "http://localhost:6333/collections")
        call_next = MagicMock(return_value="response")

        # Without context - no extra headers
        result = rest_headers_middleware(request, call_next)
        assert "x-tracing-id" not in request.headers
        assert result == "response"

        # With context - headers added
        request2 = Request("GET", "http://localhost:6333/collections")
        with headers({"x-tracing-id": "test-123", "x-request-id": "req-456"}):
            rest_headers_middleware(request2, call_next)
            assert request2.headers["x-tracing-id"] == "test-123"
            assert request2.headers["x-request-id"] == "req-456"

    @pytest.mark.asyncio
    async def test_async_middleware_adds_headers(self):
        request = Request("GET", "http://localhost:6333/collections")
        call_next = AsyncMock(return_value="response")

        # Without context - no extra headers
        await async_rest_headers_middleware(request, call_next)
        assert "x-tracing-id" not in request.headers

        # With context - headers added
        request2 = Request("GET", "http://localhost:6333/collections")
        async with async_headers({"x-tracing-id": "async-123"}):
            await async_rest_headers_middleware(request2, call_next)
            assert request2.headers["x-tracing-id"] == "async-123"


class TestGrpcInterceptor:
    def test_sync_grpc_context_headers(self):
        from qdrant_client.connection import header_adder_interceptor

        interceptor = header_adder_interceptor(new_metadata=[("api-key", "test")])
        intercept_fn = interceptor._fn

        class FakeCallDetails:
            method = "/qdrant.Points/Search"
            timeout = 5
            metadata = None
            credentials = None

        details = FakeCallDetails()

        # Without context headers
        new_details, _, _ = intercept_fn(details, iter(["request"]), False, False)
        metadata_dict = dict(new_details.metadata)
        assert "x-tracing-id" not in metadata_dict
        assert metadata_dict["api-key"] == "test"

        # With context headers
        with headers({"x-tracing-id": "grpc-trace-123", "x-custom": "value"}):
            new_details, _, _ = intercept_fn(details, iter(["request"]), False, False)
            metadata_dict = dict(new_details.metadata)
            assert metadata_dict["x-tracing-id"] == "grpc-trace-123"
            assert metadata_dict["x-custom"] == "value"

        # After context - no extra headers
        new_details, _, _ = intercept_fn(details, iter(["request"]), False, False)
        metadata_dict = dict(new_details.metadata)
        assert "x-tracing-id" not in metadata_dict

    @pytest.mark.asyncio
    async def test_async_grpc_context_headers(self):
        from qdrant_client.connection import header_adder_async_interceptor

        interceptor = header_adder_async_interceptor(new_metadata=[("api-key", "test")])
        intercept_fn = interceptor._fn

        class FakeCallDetails:
            method = "/qdrant.Points/Search"
            timeout = 5
            metadata = None
            credentials = None

            def _replace(self, **kwargs):
                import copy

                new = copy.copy(self)
                for k, v in kwargs.items():
                    setattr(new, k, v)
                return new

        details = FakeCallDetails()

        # Without context headers
        new_details, _, _ = await intercept_fn(details, iter(["request"]), False, False)
        metadata_dict = dict(new_details.metadata)
        assert "x-tracing-id" not in metadata_dict

        # With context headers
        async with async_headers({"x-tracing-id": "async-grpc-trace"}):
            new_details, _, _ = await intercept_fn(details, iter(["request"]), False, False)
            metadata_dict = dict(new_details.metadata)
            assert metadata_dict["x-tracing-id"] == "async-grpc-trace"

        # After context - no extra headers
        new_details, _, _ = await intercept_fn(details, iter(["request"]), False, False)
        metadata_dict = dict(new_details.metadata)
        assert "x-tracing-id" not in metadata_dict

    def test_sync_grpc_context_headers_override_existing_metadata(self):
        from qdrant_client.connection import header_adder_interceptor

        interceptor = header_adder_interceptor(
            new_metadata=[
                ("api-key", "default-key"),
                ("X-Tenant", "default-tenant"),
                ("X-Static", "keep"),
            ]
        )
        intercept_fn = interceptor._fn

        class FakeCallDetails:
            method = "/qdrant.Points/Search"
            timeout = 5
            metadata = (
                ("x-multi", "one"),
                ("x-multi", "two"),
                ("x-call-header", "from-call"),
                ("custom-bin", b"\x01\x02"),
            )
            credentials = None

        details = FakeCallDetails()

        with (
            headers(
                {
                    "API-Key": "scoped-key",
                    "x-tenant": "tenant-b",
                    "X-Call-Header": "from-context",
                    "X-Tracing-Id": "outer-trace",
                }
            ),
            headers({"x-tracing-id": "inner-trace"}),
        ):
            new_details, _, _ = intercept_fn(details, iter(["request"]), False, False)

        assert new_details.metadata == [
            ("x-multi", "one"),
            ("x-multi", "two"),
            ("custom-bin", b"\x01\x02"),
            ("x-static", "keep"),
            ("api-key", "scoped-key"),
            ("x-tenant", "tenant-b"),
            ("x-call-header", "from-context"),
            ("x-tracing-id", "inner-trace"),
        ]

    def test_sync_grpc_auth_token_provider_overrides_authorization(self):
        from qdrant_client.connection import header_adder_interceptor

        interceptor = header_adder_interceptor(
            new_metadata=[("Authorization", "Bearer static-token"), ("x-keep", "1")],
            auth_token_provider=lambda: "dynamic-token",
        )
        intercept_fn = interceptor._fn

        class FakeCallDetails:
            method = "/qdrant.Points/Search"
            timeout = 5
            metadata = None
            credentials = None

        details = FakeCallDetails()

        # auth_token_provider replaces static Authorization header instead of duplicating it
        new_details, _, _ = intercept_fn(details, iter(["request"]), False, False)
        assert new_details.metadata == [
            ("x-keep", "1"),
            ("authorization", "Bearer dynamic-token"),
        ]

        # auth_token_provider also wins over context Authorization (matching REST BearerAuth)
        with headers({"Authorization": "Bearer context-token", "x-tracing-id": "trace-1"}):
            new_details, _, _ = intercept_fn(details, iter(["request"]), False, False)
        assert new_details.metadata == [
            ("x-keep", "1"),
            ("x-tracing-id", "trace-1"),
            ("authorization", "Bearer dynamic-token"),
        ]

    @pytest.mark.asyncio
    async def test_async_grpc_context_headers_override_existing_metadata(self):
        import grpc

        from qdrant_client.connection import header_adder_async_interceptor

        interceptor = header_adder_async_interceptor(
            new_metadata=[
                ("api-key", "default-key"),
                ("X-Tenant", "default-tenant"),
                ("X-Static", "keep"),
            ]
        )
        intercept_fn = interceptor._fn

        details = grpc.aio.ClientCallDetails(
            method=b"/qdrant.Points/Search",
            timeout=5,
            metadata=grpc.aio.Metadata(
                ("x-multi", "one"),
                ("x-multi", "two"),
                ("x-call-header", "from-call"),
                ("custom-bin", b"\x01\x02"),
            ),
            credentials=None,
            wait_for_ready=None,
        )

        async with (
            async_headers(
                {
                    "API-Key": "scoped-key",
                    "x-tenant": "tenant-b",
                    "X-Call-Header": "from-context",
                    "X-Tracing-Id": "outer-trace",
                }
            ),
            async_headers({"x-tracing-id": "inner-trace"}),
        ):
            new_details, _, _ = await intercept_fn(details, iter(["request"]), False, False)

        assert new_details.metadata == [
            ("x-multi", "one"),
            ("x-multi", "two"),
            ("custom-bin", b"\x01\x02"),
            ("x-static", "keep"),
            ("api-key", "scoped-key"),
            ("x-tenant", "tenant-b"),
            ("x-call-header", "from-context"),
            ("x-tracing-id", "inner-trace"),
        ]

    @pytest.mark.asyncio
    async def test_async_grpc_auth_token_provider_overrides_authorization(self):
        import grpc

        from qdrant_client.connection import header_adder_async_interceptor

        async def get_token() -> str:
            return "async-dynamic-token"

        interceptor = header_adder_async_interceptor(
            new_metadata=[("Authorization", "Bearer static-token"), ("x-keep", "1")],
            auth_token_provider=get_token,
        )
        intercept_fn = interceptor._fn

        details = grpc.aio.ClientCallDetails(
            method=b"/qdrant.Points/Search",
            timeout=5,
            metadata=None,
            credentials=None,
            wait_for_ready=None,
        )

        # auth_token_provider replaces static Authorization header instead of duplicating it
        new_details, _, _ = await intercept_fn(details, iter(["request"]), False, False)
        assert new_details.metadata == [
            ("x-keep", "1"),
            ("authorization", "Bearer async-dynamic-token"),
        ]

        # auth_token_provider also wins over context Authorization (matching REST BearerAuth)
        async with async_headers(
            {"Authorization": "Bearer context-token", "x-tracing-id": "trace-1"}
        ):
            new_details, _, _ = await intercept_fn(details, iter(["request"]), False, False)
        assert new_details.metadata == [
            ("x-keep", "1"),
            ("x-tracing-id", "trace-1"),
            ("authorization", "Bearer async-dynamic-token"),
        ]
