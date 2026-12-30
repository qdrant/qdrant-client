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
    barrier = threading.Barrier(num_threads)
    init_calls = 0
    init_lock = threading.Lock()

    def fake_constructor(model_name: str, **options: Any) -> object:
        nonlocal init_calls
        with init_lock:
            init_calls += 1
        return {"model_name": model_name, "options": options}

    monkeypatch.setattr(embedder_module.FastEmbedMisc, support_attr, staticmethod(lambda _: True))
    monkeypatch.setattr(embedder_module, constructor_attr, fake_constructor)

    def load(_: int) -> Any:
        barrier.wait(timeout=5.0)
        return getattr(embedder, method_name)("fake-model")

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        results = list(pool.map(load, range(num_threads)))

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
