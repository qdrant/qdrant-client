import time
from concurrent import futures

import grpc
import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client import grpc as qdrant_grpc
from qdrant_client.grpc import collections_service_pb2_grpc, points_service_pb2_grpc

SERVER_DELAY = 1.5  # longer than the client-level timeout, shorter than the per-call one
CLIENT_TIMEOUT = 1
CALL_TIMEOUT = 10


def _update_response(*_args):
    time.sleep(SERVER_DELAY)
    return qdrant_grpc.PointsOperationResponse(
        result=qdrant_grpc.UpdateResult(operation_id=1, status=qdrant_grpc.UpdateStatus.Completed)
    )


class SlowPoints(points_service_pb2_grpc.PointsServicer):
    CreateFieldIndex = DeleteFieldIndex = CreateVectorName = DeleteVectorName = (
        lambda self, request, context: _update_response()
    )


class SlowCollections(collections_service_pb2_grpc.CollectionsServicer):
    def Create(self, request, context):
        time.sleep(SERVER_DELAY)
        return qdrant_grpc.CollectionOperationResponse(result=True)


@pytest.fixture(scope="module")
def grpc_port():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    points_service_pb2_grpc.add_PointsServicer_to_server(SlowPoints(), server)
    collections_service_pb2_grpc.add_CollectionsServicer_to_server(SlowCollections(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    yield port
    server.stop(0)


CALLS = {
    "create_collection": lambda c: c.create_collection(
        "c",
        vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT),
        timeout=CALL_TIMEOUT,
    ),
    "create_payload_index": lambda c: c.create_payload_index(
        "c", "f", models.PayloadSchemaType.KEYWORD, timeout=CALL_TIMEOUT
    ),
    "delete_payload_index": lambda c: c.delete_payload_index("c", "f", timeout=CALL_TIMEOUT),
    "create_vector_name": lambda c: c.create_vector_name(
        "c",
        "v",
        models.DenseVectorNameConfig(
            dense=models.DenseVectorConfig(size=2, distance=models.Distance.DOT)
        ),
        timeout=CALL_TIMEOUT,
    ),
    "delete_vector_name": lambda c: c.delete_vector_name("c", "v", timeout=CALL_TIMEOUT),
}


def _client_kwargs(port):
    return {
        "host": "127.0.0.1",
        "grpc_port": port,
        "prefer_grpc": True,
        "timeout": CLIENT_TIMEOUT,
        "check_compatibility": False,
    }


@pytest.mark.parametrize("method", list(CALLS))
def test_call_timeout_is_grpc_deadline(grpc_port, method):
    client = QdrantClient(**_client_kwargs(grpc_port))
    try:
        result = CALLS[method](client)
    finally:
        client.close()
    assert result is True or result.status == models.UpdateStatus.COMPLETED


@pytest.mark.asyncio
@pytest.mark.parametrize("method", list(CALLS))
async def test_async_call_timeout_is_grpc_deadline(grpc_port, method):
    client = AsyncQdrantClient(**_client_kwargs(grpc_port))
    try:
        result = await CALLS[method](client)
    finally:
        await client.close()
    assert result is True or result.status == models.UpdateStatus.COMPLETED
