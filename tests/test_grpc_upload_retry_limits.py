from unittest.mock import Mock

import pytest

from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.uploader import grpc_uploader


class UnexpectedUploadAttempt(BaseException):
    """Stop an unbounded regression probe without waiting for a timeout."""


def upload(client: Mock, max_retries: int) -> bool:
    return grpc_uploader.upload_batch_grpc(
        client,
        "retry-limits",
        ([1], [[0.5]], None),
        max_retries=max_retries,
        shard_key_selector=None,
        update_filter=None,
    )


@pytest.mark.parametrize("retry_after", [0, 3])
@pytest.mark.parametrize("max_retries", [0, 2])
def test_persistent_rate_limits_stop_at_the_retry_limit(
    monkeypatch: pytest.MonkeyPatch, retry_after: int, max_retries: int
) -> None:
    error = ResourceExhaustedResponse("rate limited", retry_after)
    client = Mock()
    client.Upsert.side_effect = [error] * (max_retries + 1) + [
        UnexpectedUploadAttempt()
    ]
    sleep = Mock()
    monkeypatch.setattr(grpc_uploader, "sleep", sleep)
    monkeypatch.setattr(grpc_uploader, "show_warning", Mock())

    with pytest.raises(ResourceExhaustedResponse) as caught:
        upload(client, max_retries)

    assert caught.value is error
    assert client.Upsert.call_count == max_retries + 1
    assert sleep.call_count == max_retries
    assert all(call.args == (retry_after,) for call in sleep.call_args_list)


def test_rate_limit_retry_can_succeed_within_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = Mock()
    client.Upsert.side_effect = [ResourceExhaustedResponse("rate limited", 0), None]
    sleep = Mock()
    monkeypatch.setattr(grpc_uploader, "sleep", sleep)
    monkeypatch.setattr(grpc_uploader, "show_warning", Mock())

    assert upload(client, max_retries=1) is True
    assert client.Upsert.call_count == 2
    sleep.assert_called_once_with(0)


def test_zero_retries_still_propagates_other_upload_errors() -> None:
    error = RuntimeError("upload failed")
    client = Mock()
    client.Upsert.side_effect = error

    with pytest.raises(RuntimeError) as caught:
        upload(client, max_retries=0)

    assert caught.value is error
    client.Upsert.assert_called_once()
