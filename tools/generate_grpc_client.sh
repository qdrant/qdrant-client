#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEMP_ENV=$(mktemp -d)
VENV_DIR="$TEMP_ENV/grpc_generator_venv"
QDRANT_PATH=$(mktemp -d)

trap "rm -rf \"$TEMP_ENV\"; rm -rf \"$QDRANT_PATH\"" EXIT

if [[ "$(python --version 2>&1 | awk '{print $2}')" == "3.11.4" ]]; then
    PYTHON_BIN="python"
elif [[ "$(python3 --version 2>&1 | awk '{print $2}')" == "3.11.4" ]]; then
    PYTHON_BIN="python3"
elif [[ "$(python3.11 --version 2>&1 | awk '{print $2}')" == "3.11.4" ]]; then
    PYTHON_BIN="python3.11"
fi

if [[ -z "$PYTHON_BIN" ]]; then
    echo "Error: No suitable Python 3.11.4 installation found among {python, python3, python3.11}" >&2
    exit 1
fi

"$PYTHON_BIN" -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip
pip install "grpcio==1.62.0"  # as of 1.63.0 grpc complaining that our minimal supported version 1.49.1 is too old
pip install "grpcio-tools==1.62.0"  # as of 1.63.0 grpc complaining that our minimal supported version 1.49.1 is too old
pip install "mypy-protobuf==3.3.0"  # ^3.3.0

cd "$QDRANT_PATH"
git clone --sparse --filter=blob:none --depth=1 -b dev git@github.com:qdrant/qdrant.git
cd qdrant
git sparse-checkout add lib/api/src/grpc/proto
PROTO_DIR="$(pwd)/lib/api/src/grpc/proto"

cd "$PROJECT_ROOT"
CLIENT_DIR="qdrant_client/proto"
cp "$PROTO_DIR"/*.proto "$CLIENT_DIR/"

rm -f $CLIENT_DIR/collections_internal_service.proto
rm -f $CLIENT_DIR/points_internal_service.proto
rm -f $CLIENT_DIR/qdrant_internal_service.proto
rm -f $CLIENT_DIR/shard_snapshots_service.proto
rm -f $CLIENT_DIR/telemetry_internal.proto
rm -f $CLIENT_DIR/raft_service.proto
rm -f $CLIENT_DIR/health_check.proto
rm -f $CLIENT_DIR/storage_read_service.proto
rm -f $CLIENT_DIR/indexing_service.proto
rm -f $CLIENT_DIR/indexing_task_service.proto
rm -f $CLIENT_DIR/quota_internal.proto

# Clean qdrant.proto references to those removed files
cat $CLIENT_DIR/qdrant.proto \
 | grep -v 'collections_internal_service.proto' \
 | grep -v 'points_internal_service.proto' \
 | grep -v 'qdrant_internal_service.proto' \
 | grep -v 'shard_snapshots_service.proto' \
 | grep -v 'raft_service.proto' \
 | grep -v 'health_check.proto' \
 | grep -v 'indexing_service.proto' \
 | grep -v 'indexing_task_service.proto' \
 | grep -v 'storage_read_service.proto' \
 | grep -v 'quota_internal.proto' \
  > $CLIENT_DIR/qdrant_tmp.proto
mv "$CLIENT_DIR/qdrant_tmp.proto" "$CLIENT_DIR/qdrant.proto"

"$VENV_DIR/bin/python" -m grpc_tools.protoc \
  --proto_path=qdrant_client/proto/ \
  -I ./qdrant_client/grpc \
  ./qdrant_client/proto/*.proto \
  --python_out=./qdrant_client/grpc \
  --grpc_python_out=./qdrant_client/grpc \
  --mypy_out=./qdrant_client/grpc

# maybe I'll remove this crutch when google makes normal imports for issue from 2016
# https://github.com/protocolbuffers/protobuf/issues/1491
# -i.bak and -E work with both GNU and BSD (macOS) sed
sed -i.bak -E 's/^import ([[:alnum:]_]*)_pb2/from . import \1_pb2/g' ./qdrant_client/grpc/*.py
rm -f ./qdrant_client/grpc/*.py.bak

deactivate
