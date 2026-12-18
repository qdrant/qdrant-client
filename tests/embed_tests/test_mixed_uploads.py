from collections.abc import Iterator
from typing import Any

import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client.embed.embedder import Embedder
from qdrant_client.fastembed_common import FastEmbedMisc


@pytest.fixture
def embedding_model(monkeypatch: pytest.MonkeyPatch) -> str:
    model_name = "test-embedding-model"

    def embed(self: Embedder, *, texts: list[str], **kwargs: Any) -> Iterator[list[float]]:
        for text in texts:
            assert text == "document"
            yield [0.0, 1.0]

    monkeypatch.setattr(FastEmbedMisc, "import_fastembed", lambda: None)
    monkeypatch.setattr(Embedder, "is_supported_text_model", lambda self, name: name == model_name)
    monkeypatch.setattr(Embedder, "embed", embed)
    return model_name


@pytest.mark.parametrize("client_class", [QdrantClient, AsyncQdrantClient])
@pytest.mark.parametrize("as_points", [True, False])
@pytest.mark.parametrize("document_first", [True, False])
@pytest.mark.asyncio
async def test_upload_mixed_vector_types(
    client_class: type[QdrantClient] | type[AsyncQdrantClient],
    as_points: bool,
    document_first: bool,
    embedding_model: str,
) -> None:
    client = client_class(":memory:")
    collection = "mixed"
    vector_config = {"v": models.VectorParams(size=2, distance=models.Distance.DOT)}
    document = models.Document(text="document", model=embedding_model)
    vectors: list[models.VectorStruct] = [{"v": [1.0, 0.0]}, {"v": document}, {"v": [0.5, 0.5]}]
    if document_first:
        vectors[0], vectors[1] = vectors[1], vectors[0]
    ids = [5, 7, 11]

    if isinstance(client, AsyncQdrantClient):
        await client.create_collection(collection, vectors_config=vector_config)
    else:
        client.create_collection(collection, vectors_config=vector_config)
    if as_points:
        points = (models.PointStruct(id=id_, vector=vector) for id_, vector in zip(ids, vectors))
        client.upload_points(collection, points, batch_size=1)
    else:
        client.upload_collection(collection, iter(vectors), ids=iter(ids), batch_size=1)

    if isinstance(client, AsyncQdrantClient):
        records = await client.retrieve(collection, ids, with_vectors=True)
        await client.close()
    else:
        records = client.retrieve(collection, ids, with_vectors=True)
        client.close()

    expected_vectors = [{"v": [1.0, 0.0]}, {"v": [0.0, 1.0]}, {"v": [0.5, 0.5]}]
    if document_first:
        expected_vectors[0], expected_vectors[1] = expected_vectors[1], expected_vectors[0]
    assert [record.vector for record in records] == expected_vectors
    assert vectors[0 if document_first else 1] == {"v": document}
