from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Any

import pytest

import qdrant_client.embed.embedder as embedder_module
from qdrant_client.embed.embedder import Embedder


@pytest.mark.parametrize(
    "method_name, constructor_attr, support_attr",
    [
        ("get_or_init_model", "TextEmbedding", "is_supported_text_model"),
        ("get_or_init_sparse_model", "SparseTextEmbedding", "is_supported_sparse_model"),
        (
            "get_or_init_late_interaction_model",
            "LateInteractionTextEmbedding",
            "is_supported_late_interaction_text_model",
        ),
        (
            "get_or_init_late_interaction_multimodal_model",
            "LateInteractionMultimodalEmbedding",
            "is_supported_late_interaction_multimodal_model",
        ),
        ("get_or_init_image_model", "ImageEmbedding", "is_supported_image_model"),
    ],
)
def test_concurrent_same_model_initializes_once(
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
    constructor_attr: str,
    support_attr: str,
) -> None:
    embedder = Embedder()
    num_threads = 8
    first_entered = threading.Event()
    second_entered = threading.Event()
    all_contenders_arrived = threading.Event()
    release_first = threading.Event()
    init_calls = 0
    init_lock = threading.Lock()
    acquire_attempts = 0
    attempts_lock = threading.Lock()
    original_get_init_lock = embedder._get_init_lock

    class _TrackingLock:
        def __init__(self, lock: threading.Lock) -> None:
            self._lock = lock

        def __enter__(self) -> None:
            nonlocal acquire_attempts
            with attempts_lock:
                acquire_attempts += 1
                if acquire_attempts == num_threads:
                    all_contenders_arrived.set()
            self._lock.acquire()

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
            self._lock.release()

    def tracked_get_init_lock(kind: str, model_name: str) -> Any:
        return _TrackingLock(original_get_init_lock(kind, model_name))

    def fake_constructor(model_name: str, **options: Any) -> object:
        nonlocal init_calls
        with init_lock:
            init_calls += 1
            call_num = init_calls
        if call_num == 1:
            first_entered.set()
            # Keep the first initialization pending until every contender has reached the lock.
            release_first.wait(timeout=2.0)
        else:
            second_entered.set()
        return {"model_name": model_name, "options": options}

    monkeypatch.setattr(embedder, "_get_init_lock", tracked_get_init_lock)
    monkeypatch.setattr(embedder_module.FastEmbedMisc, support_attr, staticmethod(lambda _: True))
    monkeypatch.setattr(embedder_module, constructor_attr, fake_constructor)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        first = pool.submit(getattr(embedder, method_name), "fake-model")
        assert first_entered.wait(timeout=2.0)

        contenders = [
            pool.submit(getattr(embedder, method_name), "fake-model")
            for _ in range(num_threads - 1)
        ]
        # Fail if contenders never arrive at the lock instead of assuming elapsed time means contention.
        assert all_contenders_arrived.wait(timeout=2.0)
        assert not second_entered.is_set()
        release_first.set()

        results = [first.result(timeout=2.0), *(f.result(timeout=2.0) for f in contenders)]

    assert init_calls == 1
    assert len({id(model) for model in results}) == 1


def test_concurrent_different_models_do_not_block_each_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = Embedder()
    both_entered = threading.Barrier(2, timeout=2.0)

    def fake_constructor(model_name: str, **options: Any) -> object:
        # Passes only if both distinct model constructors run concurrently.
        both_entered.wait()
        return {"model_name": model_name}

    monkeypatch.setattr(
        embedder_module.FastEmbedMisc,
        "is_supported_text_model",
        staticmethod(lambda _: True),
    )
    monkeypatch.setattr(embedder_module, "TextEmbedding", fake_constructor)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(embedder.get_or_init_model, ["model-a", "model-b"]))

    assert len({id(model) for model in results}) == 2


def test_failed_model_init_releases_lock_and_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = Embedder()
    attempts = 0

    def flaky_constructor(model_name: str, **options: Any) -> object:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient download failure")
        return {"model_name": model_name}

    monkeypatch.setattr(
        embedder_module.FastEmbedMisc,
        "is_supported_text_model",
        staticmethod(lambda _: True),
    )
    monkeypatch.setattr(embedder_module, "TextEmbedding", flaky_constructor)

    with pytest.raises(RuntimeError, match="transient download failure"):
        embedder.get_or_init_model("fake-model")

    first_ok = embedder.get_or_init_model("fake-model")
    second_ok = embedder.get_or_init_model("fake-model")

    assert attempts == 2
    assert first_ok is second_ok
