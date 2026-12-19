import datetime

from google.protobuf.message import Message
from google.protobuf.timestamp_pb2 import Timestamp

from qdrant_client import grpc as grpc
from qdrant_client.conversions.conversion import payload_to_grpc, json_to_value
from qdrant_client.grpc import SparseIndices

point_id = grpc.PointId(num=1)
point_id_1 = grpc.PointId(num=2)
point_id_2 = grpc.PointId(uuid="f9bcf279-5e66-40f7-856b-3a9d9b6617ee")

has_id = grpc.HasIdCondition(
    has_id=[
        point_id,
        point_id_1,
        point_id_2,
    ]
)
has_vector = grpc.HasVectorCondition(has_vector="vector")

is_empty = grpc.IsEmptyCondition(key="my.field")
is_null = grpc.IsNullCondition(key="my.field")

match_keyword = grpc.Match(keyword="hello")
match_integer = grpc.Match(integer=42)
match_bool = grpc.Match(boolean=True)
match_text = grpc.Match(text="hello")
match_keywords = grpc.Match(keywords=grpc.RepeatedStrings(strings=["hello", "world"]))
match_integers = grpc.Match(integers=grpc.RepeatedIntegers(integers=[1, 2, 3]))

match_except_keywords = grpc.Match(
    except_keywords=grpc.RepeatedStrings(strings=["hello", "world"])
)
match_except_integers = grpc.Match(except_integers=grpc.RepeatedIntegers(integers=[1, 2, 3]))
match_phrase = grpc.Match(phrase="hello")
match_text_any = grpc.Match(text_any="hello what's up")
match_prefix = grpc.Match(prefix="hel")
match_substring = grpc.Match(substring="ell")

field_condition_match = grpc.FieldCondition(key="match_field", match=match_keyword)

field_condition_match_keywords = grpc.FieldCondition(key="match_field", match=match_keywords)
field_condition_match_integers = grpc.FieldCondition(key="match_field", match=match_integers)

field_condition_match_except_keywords = grpc.FieldCondition(
    key="match_field", match=match_except_keywords
)
field_condition_match_except_integers = grpc.FieldCondition(
    key="match_field", match=match_except_integers
)
field_condition_match_phrase = grpc.FieldCondition(key="match_field", match=match_phrase)
field_condition_match_text_any = grpc.FieldCondition(key="match_field", match=match_text_any)
field_condition_match_prefix = grpc.FieldCondition(key="match_field", match=match_prefix)
field_condition_match_substring = grpc.FieldCondition(key="match_field", match=match_substring)

range_ = grpc.Range(
    lt=1.0,
    lte=2.0,
    gt=3.0,
    gte=4.0,
)

timestamp = Timestamp(seconds=12345678, nanos=123456000)

datetime_range = grpc.DatetimeRange(
    lt=timestamp,
    lte=timestamp,
    gt=timestamp,
    gte=timestamp,
)

field_condition_range = grpc.FieldCondition(key="match_field", range=range_)
field_condition_datetime_range = grpc.FieldCondition(
    key="match_field", datetime_range=datetime_range
)

geo_point = grpc.GeoPoint(lon=12.123, lat=78.212)

geo_radius = grpc.GeoRadius(center=geo_point, radius=10.0)

geo_polygon = grpc.GeoPolygon(
    exterior=grpc.GeoLineString(points=[geo_point]),
    interiors=[grpc.GeoLineString(points=[grpc.GeoPoint(lon=12.12, lat=14.14)])],
)
geo_polygon_2 = grpc.GeoPolygon(exterior=grpc.GeoLineString(points=[geo_point]))


field_condition_geo_radius = grpc.FieldCondition(key="match_field", geo_radius=geo_radius)
field_condition_geo_polygon = grpc.FieldCondition(key="geo_polygon", geo_polygon=geo_polygon)

geo_bounding_box = grpc.GeoBoundingBox(top_left=geo_point, bottom_right=geo_point)

field_condition_geo_bounding_box = grpc.FieldCondition(
    key="match_field", geo_bounding_box=geo_bounding_box
)

values_count = grpc.ValuesCount(
    lt=1,
    gt=2,
    gte=3,
    lte=4,
)

field_condition_values_count = grpc.FieldCondition(key="match_field", values_count=values_count)
field_condition_is_empty = grpc.FieldCondition(key="is_empty_field", is_empty=True)
field_condition_is_empty_false = grpc.FieldCondition(key="is_empty_field", is_empty=False)
field_condition_is_null = grpc.FieldCondition(key="is_null_field", is_null=True)

condition_has_id = grpc.Condition(has_id=has_id)
condition_has_vector = grpc.Condition(has_vector=has_vector)
condition_is_empty = grpc.Condition(is_empty=is_empty)
condition_is_null = grpc.Condition(is_null=is_null)

condition_field_match = grpc.Condition(field=field_condition_match)
condition_range = grpc.Condition(field=field_condition_range)
condition_geo_radius = grpc.Condition(field=field_condition_geo_radius)
condition_geo_bounding_box = grpc.Condition(field=field_condition_geo_bounding_box)
condition_geo_polygon = grpc.Condition(field=field_condition_geo_polygon)
condition_values_count = grpc.Condition(field=field_condition_values_count)
condition_field_is_empty = grpc.Condition(field=field_condition_is_empty)
condition_field_is_empty_false = grpc.Condition(field=field_condition_is_empty_false)
condition_field_is_null = grpc.Condition(field=field_condition_is_null)

condition_keywords = grpc.Condition(field=field_condition_match_keywords)
condition_integers = grpc.Condition(field=field_condition_match_integers)

condition_except_keywords = grpc.Condition(field=field_condition_match_except_keywords)
condition_except_integers = grpc.Condition(field=field_condition_match_except_integers)

condition_phrase = grpc.Condition(field=field_condition_match_phrase)
condition_text_any = grpc.Condition(field=field_condition_match_text_any)
condition_prefix = grpc.Condition(field=field_condition_match_prefix)
condition_substring = grpc.Condition(field=field_condition_match_substring)

nested = grpc.NestedCondition(
    key="a.b.c", filter=grpc.Filter(must=[grpc.Condition(field=field_condition_range)])
)

condition_nested = grpc.Condition(nested=nested)
slice_condition = grpc.SliceCondition(total=16, index=3)
condition_slice = grpc.Condition(slice=slice_condition)

filter_nested = grpc.Filter(must=[condition_nested])

filter_ = grpc.Filter(
    must=[
        condition_has_id,
        condition_has_vector,
        condition_is_empty,
        condition_is_null,
        condition_keywords,
        condition_integers,
        condition_except_keywords,
        condition_except_integers,
        condition_phrase,
        condition_text_any,
        condition_prefix,
        condition_substring,
        condition_slice,
    ],
    should=[
        condition_field_match,
        condition_nested,
        condition_field_is_empty,
        condition_field_is_null,
    ],
    must_not=[
        grpc.Condition(filter=grpc.Filter(must=[grpc.Condition(field=field_condition_range)]))
    ],
    min_should=grpc.MinShould(
        conditions=[
            condition_has_id,
            condition_has_vector,
            condition_is_empty,
            condition_except_keywords,
            condition_except_integers,
            condition_field_is_empty,
            condition_field_is_empty_false,
            condition_field_is_null,
        ],
        min_count=3,
    ),
)

vector_param = grpc.VectorParams(
    size=100,
    distance=grpc.Distance.Dot,
)

vector_param_1 = grpc.VectorParams(
    size=100,
    distance=grpc.Distance.Euclid,
)

vector_param_2 = grpc.VectorParams(
    size=100,
    distance=grpc.Distance.Manhattan,
)

vector_param_with_hnsw = grpc.VectorParams(
    size=100,
    distance=grpc.Distance.Cosine,
    hnsw_config=grpc.HnswConfigDiff(
        ef_construct=1000,
    ),
    on_disk=True,
    datatype=grpc.Datatype.Float32,
)

vector_param_with_multivector = grpc.VectorParams(
    size=100,
    distance=grpc.Distance.Cosine,
    hnsw_config=grpc.HnswConfigDiff(
        ef_construct=1000,
    ),
    on_disk=True,
    datatype=grpc.Datatype.Float16,
    multivector_config=grpc.MultiVectorConfig(comparator=grpc.MultiVectorComparator.MaxSim),
)

vector_param_with_memory = grpc.VectorParams(
    size=100,
    distance=grpc.Distance.Cosine,
    memory=grpc.Memory.Cached,
    datatype=grpc.Datatype.Turbo4,
)

vector_param_turbo8 = grpc.VectorParams(
    size=100,
    distance=grpc.Distance.Dot,
    datatype=grpc.Datatype.Turbo8,
)

vector_param_turbo16 = grpc.VectorParams(
    size=100,
    distance=grpc.Distance.Euclid,
    datatype=grpc.Datatype.Turbo16,
)

product_quantizations = [
    grpc.QuantizationConfig(product=grpc.ProductQuantization(compression=ratio, always_ram=False))
    for ratio in [
        grpc.CompressionRatio.x4,
        grpc.CompressionRatio.x8,
        grpc.CompressionRatio.x16,
        grpc.CompressionRatio.x32,
        grpc.CompressionRatio.x64,
    ]
]

scalar_quantization = grpc.ScalarQuantization(
    type=grpc.QuantizationType.Int8,
    quantile=0.99,
    always_ram=True,
)

scalar_quantization_memory = grpc.ScalarQuantization(
    type=grpc.QuantizationType.Int8,
    quantile=0.95,
    memory=grpc.Memory.Pinned,
)

binary_quantization = grpc.BinaryQuantization(
    always_ram=True,
)
binary_quantization_w_encodings_0 = grpc.BinaryQuantization(
    always_ram=True,
    encoding=grpc.BinaryQuantizationEncoding.OneBit,
    query_encoding=grpc.BinaryQuantizationQueryEncoding(
        setting=grpc.BinaryQuantizationQueryEncoding.Setting.Default
    ),
)
binary_quantization_w_encodings_1 = grpc.BinaryQuantization(
    always_ram=True,
    encoding=grpc.BinaryQuantizationEncoding.TwoBits,
    query_encoding=grpc.BinaryQuantizationQueryEncoding(
        setting=grpc.BinaryQuantizationQueryEncoding.Setting.Binary
    ),
)
binary_quantization_w_encodings_2 = grpc.BinaryQuantization(
    always_ram=True,
    encoding=grpc.BinaryQuantizationEncoding.OneAndHalfBits,
    query_encoding=grpc.BinaryQuantizationQueryEncoding(
        setting=grpc.BinaryQuantizationQueryEncoding.Setting.Scalar4Bits
    ),
)
binary_quantization_w_encodings_3 = grpc.BinaryQuantization(
    always_ram=True,
    query_encoding=grpc.BinaryQuantizationQueryEncoding(
        setting=grpc.BinaryQuantizationQueryEncoding.Setting.Scalar8Bits
    ),
)
binary_quantization_memory = grpc.BinaryQuantization(
    encoding=grpc.BinaryQuantizationEncoding.OneBit,
    memory=grpc.Memory.Pinned,
)

turbo_quantization = grpc.TurboQuantization(
    always_ram=True,
    bits=grpc.TurboQuantBitSize.Bits2,
)

turbo_quantization_minimal = grpc.TurboQuantization(
    always_ram=False,
)

turbo_quantization_bits1 = grpc.TurboQuantization(
    bits=grpc.TurboQuantBitSize.Bits1,
)

turbo_quantization_bits1_5 = grpc.TurboQuantization(
    bits=grpc.TurboQuantBitSize.Bits1_5,
)

turbo_quantization_bits4 = grpc.TurboQuantization(
    bits=grpc.TurboQuantBitSize.Bits4,
)

turbo_quantization_bits8 = grpc.TurboQuantization(
    bits=grpc.TurboQuantBitSize.Bits8,
)

turbo_quantization_memory = grpc.TurboQuantization(
    bits=grpc.TurboQuantBitSize.Bits2,
    memory=grpc.Memory.Pinned,
)

vector_param_with_quant = grpc.VectorParams(
    size=100,
    distance=grpc.Distance.Cosine,
    quantization_config=grpc.QuantizationConfig(scalar=scalar_quantization),
    datatype=grpc.Datatype.Uint8,
)

single_vector_config = grpc.VectorsConfig(params=vector_param)

multiple_vector_config = grpc.VectorsConfig(
    params_map=grpc.VectorParamsMap(map={"text_vector": vector_param})
)

sparse_vector_config = grpc.SparseVectorConfig(
    map={"sparse": grpc.SparseVectorParams(index=grpc.SparseIndexConfig(full_scan_threshold=1212))}
)
collection_params = grpc.CollectionParams(
    vectors_config=single_vector_config,
    shard_number=10,
    on_disk_payload=True,
    sharding_method=grpc.ShardingMethod.Custom,
)

collection_params_2 = grpc.CollectionParams(
    vectors_config=multiple_vector_config,
    replication_factor=2,
    write_consistency_factor=1,
    read_fan_out_factor=2,
    read_fan_out_delay_ms=100,
    sparse_vectors_config=sparse_vector_config,
)

payload_storage_params_cold = grpc.PayloadStorageParams(memory=grpc.Memory.Cold)
payload_storage_params_cached = grpc.PayloadStorageParams(memory=grpc.Memory.Cached)
payload_storage_params_pinned = grpc.PayloadStorageParams(memory=grpc.Memory.Pinned)

collection_params_3 = grpc.CollectionParams(
    vectors_config=single_vector_config,
    payload=payload_storage_params_cached,
    sparse_vectors_config=sparse_vector_config,
)

id_tracker_params_cold = grpc.IdTrackerParams(memory=grpc.Memory.Cold)
id_tracker_params_cached = grpc.IdTrackerParams(memory=grpc.Memory.Cached)
id_tracker_params_pinned = grpc.IdTrackerParams(memory=grpc.Memory.Pinned)

collection_params_4 = grpc.CollectionParams(
    vectors_config=single_vector_config,
    payload=payload_storage_params_pinned,
    id_tracker=id_tracker_params_cold,
)

hnsw_config = grpc.HnswConfigDiff(
    indexing_algorithm=grpc.IndexingAlgorithmHnsw,
    indexing_effort=grpc.IndexingEffortXHigh,
    m=16,
    ef_construct=100,
    full_scan_threshold=10000,
    max_indexing_threads=0,
    on_disk=False,
    inline_storage=True,
)

hnsw_config_2 = grpc.HnswConfigDiff(
    indexing_algorithm=grpc.IndexingAlgorithmAuto,
    indexing_effort=grpc.IndexingEffortLow,
    m=16,
    ef_construct=100,
    full_scan_threshold=10000,
    max_indexing_threads=2,
    on_disk=True,
    payload_m=32,
)

hnsw_config_3 = grpc.HnswConfigDiff(
    m=32,
    ef_construct=256,
    memory=grpc.Memory.Cached,
)

optimizer_config = grpc.OptimizersConfigDiff(
    deleted_threshold=0.2,
    vacuum_min_vector_number=10000,
    default_segment_number=5,
    max_segment_size=200000,
    memmap_threshold=50000,
    indexing_threshold=10000,
    flush_interval_sec=10,
    # max_optimization_threads=grpc.MaxOptimizationThreads(value=2),
    prevent_unoptimized=True,
)

optimizer_config_half = grpc.OptimizersConfigDiff(
    deleted_threshold=0.2,
    vacuum_min_vector_number=10000,
    default_segment_number=5,
    flush_interval_sec=1,
    max_segment_size=200000,
)

wal_config = grpc.WalConfigDiff(wal_capacity_mb=32, wal_segments_ahead=2)
wal_config_retain_closed = grpc.WalConfigDiff(
    wal_capacity_mb=32, wal_segments_ahead=2, wal_retain_closed=4
)
strict_mode_config = grpc.StrictModeConfig(
    enabled=True,
    max_query_limit=100,
    max_timeout=10,
    unindexed_filtering_retrieve=False,
    unindexed_filtering_update=False,
    require_tenant_filter=True,
    search_max_hnsw_ef=256,
    search_allow_exact=False,
    search_max_oversampling=10,
    upsert_max_batchsize=64,
    search_max_batchsize=128,
    max_collection_vector_size_bytes=1024 * 1024 * 1024,
    # read_rate_limit=model.read_rate_limit, test empty field
    write_rate_limit=2000,
    max_collection_payload_size_bytes=10 * 1024 * 1024 * 1024,
    max_points_count=1000000,
    filter_max_conditions=100,
    condition_max_size=5,
    multivector_config=grpc.StrictModeMultivectorConfig(
        multivector_config={
            "colbert": grpc.StrictModeMultivector(
                max_vectors=32,
            )
        }
    ),
    sparse_config=grpc.StrictModeSparseConfig(
        sparse_config={
            "bm25": grpc.StrictModeSparse(
                max_length=256,
            )
        }
    ),
    max_payload_index_count=32,
    max_resident_memory_percent=80,
)

strict_mode_config_empty = grpc.StrictModeConfig(
    enabled=True,
    max_query_limit=100,
)

metadata = {"collection-setting": grpc.Value(integer_value=3)}

collection_config = grpc.CollectionConfig(
    params=collection_params,
    hnsw_config=hnsw_config,
    optimizer_config=optimizer_config,
    wal_config=wal_config,
    strict_mode_config=strict_mode_config,
)

collection_config_w_metadata = grpc.CollectionConfig(
    params=collection_params,
    hnsw_config=hnsw_config,
    optimizer_config=optimizer_config_half,
    wal_config=wal_config,
    strict_mode_config=strict_mode_config,
    metadata=metadata,
    rescoring_strategy=grpc.RescoringBySegment,
)

payload_value = {
    "int": 1,
    "float": 0.23,
    "keyword": "hello world",
    "bool": True,
    "null": None,
    "dict": {"a": 1, "b": "bbb"},
    "list": [1, 2, 3, 5, 6],
    "list_with_dict": [{}, {}, {}, []],
    "empty_list": [],
}

payload = payload_to_grpc({"payload": payload_value})

single_dense_vector = grpc.Vectors(
    vector=grpc.Vector(dense=grpc.DenseVector(data=[1.0, 2.0, 3.0]))
)
single_sparse_vector = grpc.Vectors(
    vectors=grpc.NamedVectors(
        vectors={
            "sparse": grpc.Vector(
                sparse=grpc.SparseVector(values=[1.0, 2.0, 3.0], indices=[1, 2, 3])
            )
        }
    )
)
single_multidense_vector = grpc.Vectors(
    vector=grpc.Vector(
        multi_dense=grpc.MultiDenseVector(
            vectors=[
                grpc.DenseVector(data=[1.0, 2.0, 3.0, 4.0]),
                grpc.DenseVector(data=[13.0, 14.0, 15.0, 16.0]),
            ]
        )
    )
)
document_with_options = grpc.Document(
    text="random text", model="bert", options=payload_to_grpc({"a": 2, "b": [1, 2], "c": "useful"})
)
document_without_options = grpc.Document(text="random text", model="bert")
image_with_options = grpc.Image(
    image=json_to_value("path_to_image"),
    model="resnet",
    options=payload_to_grpc({"a": 2, "b": [1, 2], "c": "useful"}),
)
image_without_options = grpc.Image(image=json_to_value("path_to_image"), model="resnet")
inference_object_with_options = grpc.InferenceObject(
    object=json_to_value("path_to_image"),
    model="bert",
    options=payload_to_grpc({"a": 2, "b": [1, 2], "c": "useful"}),
)
inference_object_without_options = grpc.InferenceObject(object=json_to_value("text"), model="bert")
order_value_int = grpc.OrderValue(int=42)
order_value_float = grpc.OrderValue(float=42.0)
single_vector_output = grpc.VectorsOutput(
    vector=grpc.VectorOutput(dense=grpc.DenseVector(data=[100.0, 200.0, 300.0, 400.0]))
)
multi_vector_output = grpc.VectorsOutput(
    vector=grpc.VectorOutput(
        multi_dense=grpc.MultiDenseVector(
            vectors=[
                grpc.DenseVector(data=[1.0, 4.0, 77.0]),
                grpc.DenseVector(data=[12.0, 25.0, 44.0]),
            ]
        )
    )
)
named_vectors_output = grpc.VectorsOutput(
    vectors=grpc.NamedVectorsOutput(
        vectors={
            "sparse": grpc.VectorOutput(
                sparse=grpc.SparseVector(values=[10.0, 20.0, 30.0], indices=[11, 22, 33])
            ),
            "dense": grpc.VectorOutput(dense=grpc.DenseVector(data=[7.0, 8.0])),
            "multi": multi_vector_output.vector,
        }
    )
)

scored_point = grpc.ScoredPoint(
    id=point_id,
    payload=payload,
    score=0.99,
    vectors=single_vector_output,
    version=12,
    prefetch=[
        grpc.PrefetchResult(),
        grpc.PrefetchResult(
            score=0.0,
            prefetch=[
                grpc.PrefetchResult(unscored=grpc.PrefetchResultUnscored()),
                grpc.PrefetchResult(score=0.75),
            ],
        ),
    ],
)
scored_point_order_value_int = grpc.ScoredPoint(
    id=point_id,
    payload=payload,
    score=0.99,
    vectors=single_vector_output,
    version=12,
    order_value=order_value_int,
)
scored_point_order_value_float = grpc.ScoredPoint(
    id=point_id,
    # payload=payload,
    # score=0.99,
    vectors=named_vectors_output,
    # version=12,
    # order_value=order_value_float,
)
scored_point_multivector = grpc.ScoredPoint(
    id=point_id,
    payload=payload,
    score=0.99,
    vectors=multi_vector_output,
    version=12,
    order_value=order_value_float,
)
scored_point_shard_key_order_value_falsy_value = grpc.ScoredPoint(
    id=point_id,
    payload=payload,
    score=0.99,
    vectors=single_vector_output,
    version=12,
    shard_key=grpc.ShardKey(number=0),
    order_value=grpc.OrderValue(int=0),
)
retrieved_point_shard_key_order_value_falsy_value = grpc.RetrievedPoint(
    id=point_id,
    payload=payload,
    vectors=single_vector_output,
    shard_key=grpc.ShardKey(number=0),
    order_value=grpc.OrderValue(int=0),
)
retrieved_point = grpc.RetrievedPoint(
    id=point_id,
    payload=payload,
    vectors=single_vector_output,
)
retrieved_point_order_value_int = grpc.RetrievedPoint(
    id=point_id,
    payload=payload,
    vectors=single_vector_output,
    order_value=order_value_int,
)
retrieved_point_order_value_float = grpc.RetrievedPoint(
    id=point_id,
    # payload=payload,
    vectors=named_vectors_output,
    # order_value=order_value_float,
)
retrieved_point_multivector = grpc.RetrievedPoint(
    id=point_id,
    payload=payload,
    vectors=multi_vector_output,
    order_value=order_value_float,
)
create_alias = grpc.CreateAlias(collection_name="col1", alias_name="col2")

quantization_search_params = grpc.QuantizationSearchParams(
    ignore=False,
    rescore=True,
    oversampling=10,
)

search_params = grpc.SearchParams(
    hnsw_ef=128,
)

search_params_2 = grpc.SearchParams(
    exact=True, indexed_only=True, acorn=grpc.AcornSearchParams(enable=True, max_selectivity=2.0)
)

search_params_3 = grpc.SearchParams(
    exact=True, quantization=quantization_search_params, acorn=grpc.AcornSearchParams(enable=True)
)

search_params_4 = grpc.SearchParams(idf=grpc.IdfParams())
search_params_5 = grpc.SearchParams(idf=grpc.IdfParams(corpus=filter_nested))
search_params_6 = grpc.SearchParams(max_sparse_dims=16)

rename_alias = grpc.RenameAlias(old_alias_name="col2", new_alias_name="col3")

collection_status = grpc.CollectionStatus.Yellow
collection_status_green = grpc.CollectionStatus.Green
collection_status_error = grpc.CollectionStatus.Red
collection_status_grey = grpc.CollectionStatus.Grey

optimizer_status = grpc.OptimizerStatus(ok=True)
optimizer_status_error = grpc.OptimizerStatus(ok=False, error="Error!")

payload_schema_keyword = grpc.PayloadSchemaInfo(data_type=grpc.PayloadSchemaType.Keyword, points=0)
payload_schema_integer = grpc.PayloadSchemaInfo(data_type=grpc.PayloadSchemaType.Integer, points=0)
payload_schema_float = grpc.PayloadSchemaInfo(data_type=grpc.PayloadSchemaType.Float, points=0)
payload_schema_geo = grpc.PayloadSchemaInfo(data_type=grpc.PayloadSchemaType.Geo, points=0)
payload_schema_text = grpc.PayloadSchemaInfo(data_type=grpc.PayloadSchemaType.Text, points=0)
payload_schema_bool = grpc.PayloadSchemaInfo(data_type=grpc.PayloadSchemaType.Bool, points=0)
payload_schema_datetime = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Datetime, points=0
)
payload_schema_uuid = grpc.PayloadSchemaInfo(data_type=grpc.PayloadSchemaType.Uuid, points=0)

text_index_params_1 = grpc.TextIndexParams(
    tokenizer=grpc.TokenizerType.Prefix,
    lowercase=True,
    min_token_len=2,
    max_token_len=10,
    ascii_folding=False,
)

text_index_params_2 = grpc.TextIndexParams(
    tokenizer=grpc.TokenizerType.Whitespace,
    lowercase=False,
    max_token_len=10,
    ascii_folding=True,
)

text_index_params_3 = grpc.TextIndexParams(
    tokenizer=grpc.TokenizerType.Word,
    lowercase=True,
    min_token_len=2,
)

text_index_params_4 = grpc.TextIndexParams(tokenizer=grpc.TokenizerType.Multilingual)

text_index_params_5 = grpc.TextIndexParams(
    phrase_matching=True,
    on_disk=True,
    stemmer=grpc.StemmingAlgorithm(snowball=grpc.SnowballParams(language="english")),
)

text_index_params_6 = grpc.TextIndexParams(phrase_matching=False, on_disk=False, enable_hnsw=True)

text_index_params_7 = grpc.TextIndexParams(
    phrase_matching=True,
    memory=grpc.Memory.Cached,
    stemmer=grpc.StemmingAlgorithm(disabled=grpc.DisabledStemmer()),
)

text_index_params_8 = grpc.TextIndexParams(
    tokenizer=grpc.TokenizerType.Code,
    scoring=grpc.TextScoringParams(type=grpc.TextScoringType.Bm25),
)

text_index_params_9 = grpc.TextIndexParams(tokenizer=grpc.TokenizerType.Word, nested="offers")

integer_index_params_0 = grpc.IntegerIndexParams(lookup=False, range=False)
integer_index_params_1 = grpc.IntegerIndexParams(
    lookup=True, range=True, on_disk=True, is_principal=True, enable_hnsw=True
)
integer_index_params_2 = grpc.IntegerIndexParams()
integer_index_params_3 = grpc.IntegerIndexParams(memory=grpc.Memory.Pinned, enable_hnsw=False)
integer_index_params_4 = grpc.IntegerIndexParams(lookup=True, range=True, nested="offers")

keyword_index_params_0 = grpc.KeywordIndexParams()
keyword_index_params_1 = grpc.KeywordIndexParams(is_tenant=True, on_disk=True, enable_hnsw=True)
keyword_index_params_2 = grpc.KeywordIndexParams(
    is_tenant=False,
    prefix=grpc.KeywordPrefixParams(),
    memory=grpc.Memory.Cached,
)
keyword_index_params_3 = grpc.KeywordIndexParams(nested="offers")

float_index_params_0 = grpc.FloatIndexParams()
float_index_params_1 = grpc.FloatIndexParams(on_disk=True, is_principal=True, enable_hnsw=True)
float_index_params_2 = grpc.FloatIndexParams(memory=grpc.Memory.Pinned)
float_index_params_3 = grpc.FloatIndexParams(nested="offers")

bool_index_params = grpc.BoolIndexParams()
bool_index_params_1 = grpc.BoolIndexParams(on_disk=True, enable_hnsw=True)
bool_index_params_2 = grpc.BoolIndexParams(memory=grpc.Memory.Cached)
bool_index_params_3 = grpc.BoolIndexParams(nested="offers")

geo_index_params_0 = grpc.GeoIndexParams()
geo_index_params_1 = grpc.GeoIndexParams(on_disk=True, enable_hnsw=True)
geo_index_params_2 = grpc.GeoIndexParams(memory=grpc.Memory.Cached)
geo_index_params_3 = grpc.GeoIndexParams(nested="offers")

datetime_index_params_0 = grpc.DatetimeIndexParams()
datetime_index_params_1 = grpc.DatetimeIndexParams(
    on_disk=True, is_principal=True, enable_hnsw=True
)
datetime_index_params_2 = grpc.DatetimeIndexParams(memory=grpc.Memory.Cached)
datetime_index_params_3 = grpc.DatetimeIndexParams(nested="offers")

uuid_index_params_0 = grpc.UuidIndexParams()
uuid_index_params_1 = grpc.UuidIndexParams(on_disk=True, is_tenant=True, enable_hnsw=True)
uuid_index_params_2 = grpc.UuidIndexParams(memory=grpc.Memory.Cached)
uuid_index_params_3 = grpc.UuidIndexParams(nested="offers")

payload_schema_text_prefix = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Text,
    params=grpc.PayloadIndexParams(text_index_params=text_index_params_1),
    points=0,
)
payload_schema_text_whitespace = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Text,
    params=grpc.PayloadIndexParams(text_index_params=text_index_params_2),
    points=0,
)
payload_schema_text_word = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Text,
    params=grpc.PayloadIndexParams(text_index_params=text_index_params_3),
    points=0,
)

payload_schema_text_multilingual = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Text,
    params=grpc.PayloadIndexParams(text_index_params=text_index_params_4),
    points=0,
)


payload_schema_integer_no_disk_not_principal = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Integer,
    params=grpc.PayloadIndexParams(integer_index_params=integer_index_params_0),
    points=0,
)

payload_schema_integer_on_disk_is_principal = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Integer,
    params=grpc.PayloadIndexParams(integer_index_params=integer_index_params_1),
    points=0,
)

payload_schema_integer_default = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Integer,
    params=grpc.PayloadIndexParams(integer_index_params=integer_index_params_2),
    points=0,
)

payload_schema_keyword_no_disk_not_tenant = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Keyword,
    params=grpc.PayloadIndexParams(keyword_index_params=keyword_index_params_0),
    points=0,
)

payload_schema_keyword_on_disk_is_tenant = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Keyword,
    params=grpc.PayloadIndexParams(keyword_index_params=keyword_index_params_1),
    points=0,
)

payload_schema_float_no_disk_not_principal = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Float,
    params=grpc.PayloadIndexParams(float_index_params=float_index_params_0),
    points=0,
)

payload_schema_float_on_disk_is_principal = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Float,
    params=grpc.PayloadIndexParams(float_index_params=float_index_params_1),
    points=0,
)

payload_schema_bool_w_params = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Bool,
    params=grpc.PayloadIndexParams(bool_index_params=bool_index_params),
    points=0,
)

payload_schema_bool_w_params_on_disk = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Bool,
    params=grpc.PayloadIndexParams(bool_index_params=bool_index_params_1),
    points=0,
)

payload_schema_geo_w_params_no_disk = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Geo,
    params=grpc.PayloadIndexParams(geo_index_params=geo_index_params_0),
    points=0,
)
payload_schema_geo_w_params_on_disk = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Geo,
    params=grpc.PayloadIndexParams(geo_index_params=geo_index_params_1),
    points=0,
)

payload_schema_datetime_no_disk_not_principal = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Datetime,
    params=grpc.PayloadIndexParams(datetime_index_params=datetime_index_params_0),
    points=0,
)
payload_schema_datetime_on_disk_is_principal = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Datetime,
    params=grpc.PayloadIndexParams(datetime_index_params=datetime_index_params_1),
    points=0,
)

payload_schema_uuid_no_disk_not_tenant = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Uuid,
    params=grpc.PayloadIndexParams(uuid_index_params=uuid_index_params_0),
    points=0,
)
payload_schema_uuid_on_disk_is_tenant = grpc.PayloadSchemaInfo(
    data_type=grpc.PayloadSchemaType.Uuid,
    params=grpc.PayloadIndexParams(uuid_index_params=uuid_index_params_1),
    points=0,
)

update_queue_info = grpc.UpdateQueueInfo(length=42)
update_queue_info_deferred = grpc.UpdateQueueInfo(length=42, deferred_points=7)

collection_info_grey = grpc.CollectionInfo(
    status=collection_status_grey,
    optimizer_status=optimizer_status_error,
    # vectors_count=100000,
    points_count=100000,
    segments_count=6,
    config=collection_config,
    payload_schema={},
)

collection_warning = grpc.CollectionWarning(message="Collection is in a degraded state")

collection_info_with_warnings = grpc.CollectionInfo(
    status=collection_status_grey,
    optimizer_status=optimizer_status_error,
    points_count=100000,
    indexed_vectors_count=99999,
    segments_count=6,
    config=collection_config,
    payload_schema={},
    warnings=[
        collection_warning,
        grpc.CollectionWarning(message="Payload index is missing"),
    ],
    update_queue=update_queue_info_deferred,
)

# `indexed_vectors_count` is an optional field: an explicit 0 must survive the round trip
# distinctly from the field being unset (as in `collection_info_grey` above).
collection_info_zero_indexed_vectors = grpc.CollectionInfo(
    status=collection_status_green,
    optimizer_status=optimizer_status,
    points_count=100000,
    indexed_vectors_count=0,
    segments_count=6,
    config=collection_config,
    payload_schema={},
)

collection_info_ok = grpc.CollectionInfo(
    status=collection_status_green,
    optimizer_status=optimizer_status,
    points_count=100000,
    segments_count=6,
    config=collection_config,
    payload_schema={
        "keyword_field": payload_schema_keyword,
        "integer_field": payload_schema_integer,
        "float_field": payload_schema_float,
        "bool_field": payload_schema_bool,
        "geo_field": payload_schema_geo,
        "datetime_field": payload_schema_datetime,
        "uuid_field": payload_schema_uuid,
        "text_field": payload_schema_text,
        "text_field_prefix": payload_schema_text_prefix,
        "text_field_whitespace": payload_schema_text_whitespace,
        "text_field_word": payload_schema_text_word,
        "text_field_multilingual": payload_schema_text_multilingual,
        "integer_no_disk_not_principal": payload_schema_integer_no_disk_not_principal,
        "integer_on_disk_is_principal": payload_schema_integer_on_disk_is_principal,
        "integer_default": payload_schema_integer_default,
        "keyword_no_disk_not_tenant": payload_schema_keyword_no_disk_not_tenant,
        "keyword_on_disk_is_tenant": payload_schema_keyword_on_disk_is_tenant,
        "float_no_disk_not_principal": payload_schema_float_no_disk_not_principal,
        "float_on_disk_is_principal": payload_schema_float_on_disk_is_principal,
        "bool_w_params": payload_schema_bool_w_params,
        "bool_w_params_on_disk": payload_schema_bool_w_params_on_disk,
        "geo_w_params_no_disk": payload_schema_geo_w_params_no_disk,
        "geo_w_params_on_disk": payload_schema_geo_w_params_on_disk,
        "datetime_no_disk_not_principal": payload_schema_datetime_no_disk_not_principal,
        "datetime_on_disk_is_principal": payload_schema_datetime_on_disk_is_principal,
        "uuid_no_disk_not_tenant": payload_schema_uuid_no_disk_not_tenant,
        "uuid_on_disk_is_tenant": payload_schema_uuid_on_disk_is_tenant,
    },
)

collection_info = grpc.CollectionInfo(
    status=collection_status,
    optimizer_status=optimizer_status_error,
    points_count=100000,
    segments_count=6,
    config=collection_config,
    payload_schema={
        "keyword_field": payload_schema_keyword,
        "integer_field": payload_schema_integer,
        "float_field": payload_schema_float,
        "bool_field": payload_schema_bool,
        "geo_field": payload_schema_geo,
        "datetime_field": payload_schema_datetime,
        "uuid_field": payload_schema_uuid,
        "text_field": payload_schema_text,
        "text_field_prefix": payload_schema_text_prefix,
        "text_field_whitespace": payload_schema_text_whitespace,
        "text_field_word": payload_schema_text_word,
        "text_field_multilingual": payload_schema_text_multilingual,
        "integer_no_disk_not_principal": payload_schema_integer_no_disk_not_principal,
        "integer_on_disk_is_principal": payload_schema_integer_on_disk_is_principal,
        "keyword_no_disk_not_tenant": payload_schema_keyword_no_disk_not_tenant,
        "keyword_on_disk_is_tenant": payload_schema_keyword_on_disk_is_tenant,
        "float_no_disk_not_principal": payload_schema_float_no_disk_not_principal,
        "float_on_disk_is_principal": payload_schema_float_on_disk_is_principal,
        "bool_w_params": payload_schema_bool_w_params,
        "geo_w_params_no_disk": payload_schema_geo_w_params_no_disk,
        "geo_w_params_on_disk": payload_schema_geo_w_params_on_disk,
        "datetime_no_disk_not_principal": payload_schema_datetime_no_disk_not_principal,
        "datetime_on_disk_is_principal": payload_schema_datetime_on_disk_is_principal,
        "uuid_no_disk_not_tenant": payload_schema_uuid_no_disk_not_tenant,
        "uuid_on_disk_is_tenant": payload_schema_uuid_on_disk_is_tenant,
    },
    update_queue=grpc.UpdateQueueInfo(length=42),
)

# `points_count` is `optional` in the proto: the server omits it when the count is
# not available, which must not be reported as an empty collection.
collection_info_no_points_count = grpc.CollectionInfo(
    status=collection_status,
    optimizer_status=optimizer_status_error,
    segments_count=6,
    config=collection_config,
)

# `created_at` is absent for collections created before the server started recording it
collection_info_created_at = grpc.CollectionInfo(
    status=collection_status_green,
    optimizer_status=optimizer_status,
    points_count=100000,
    segments_count=6,
    config=collection_config,
    payload_schema={},
    created_at=timestamp,
)

collection_info_red = grpc.CollectionInfo(
    status=collection_status_error,
    optimizer_status=optimizer_status_error,
    points_count=100000,
    segments_count=6,
    config=collection_config,
    payload_schema={
        "keyword_field": payload_schema_keyword,
        "integer_field": payload_schema_integer,
        "float_field": payload_schema_float,
        "bool_field": payload_schema_bool,
        "geo_field": payload_schema_geo,
        "datetime_field": payload_schema_datetime,
        "uuid_field": payload_schema_uuid,
        "text_field": payload_schema_text,
        "text_field_prefix": payload_schema_text_prefix,
        "text_field_whitespace": payload_schema_text_whitespace,
        "text_field_word": payload_schema_text_word,
        "text_field_multilingual": payload_schema_text_multilingual,
        "integer_no_disk_not_principal": payload_schema_integer_no_disk_not_principal,
        "integer_on_disk_is_principal": payload_schema_integer_on_disk_is_principal,
        "keyword_no_disk_not_tenant": payload_schema_keyword_no_disk_not_tenant,
        "keyword_on_disk_is_tenant": payload_schema_keyword_on_disk_is_tenant,
        "float_no_disk_not_principal": payload_schema_float_no_disk_not_principal,
        "float_on_disk_is_principal": payload_schema_float_on_disk_is_principal,
        "bool_w_params": payload_schema_bool_w_params,
        "geo_w_params_no_disk": payload_schema_geo_w_params_no_disk,
        "geo_w_params_on_disk": payload_schema_geo_w_params_on_disk,
        "datetime_no_disk_not_principal": payload_schema_datetime_no_disk_not_principal,
        "datetime_on_disk_is_principal": payload_schema_datetime_on_disk_is_principal,
        "uuid_no_disk_not_tenant": payload_schema_uuid_no_disk_not_tenant,
        "uuid_on_disk_is_tenant": payload_schema_uuid_on_disk_is_tenant,
    },
)
quantization_config = grpc.QuantizationConfig(
    scalar=scalar_quantization,
)
scalar_quantization_config_memory = grpc.QuantizationConfig(
    scalar=scalar_quantization_memory,
)
product_quantization_config_memory = grpc.QuantizationConfig(
    product=grpc.ProductQuantization(
        compression=grpc.CompressionRatio.x8,
        memory=grpc.Memory.Cached,
    ),
)

binary_quantization_config = grpc.QuantizationConfig(
    binary=binary_quantization,
)
binary_quantization_config_0 = grpc.QuantizationConfig(
    binary=binary_quantization_w_encodings_0,
)
binary_quantization_config_1 = grpc.QuantizationConfig(
    binary=binary_quantization_w_encodings_1,
)
binary_quantization_config_2 = grpc.QuantizationConfig(
    binary=binary_quantization_w_encodings_2,
)
binary_quantization_config_3 = grpc.QuantizationConfig(
    binary=binary_quantization_w_encodings_3,
)
binary_quantization_config_memory = grpc.QuantizationConfig(
    binary=binary_quantization_memory,
)

turbo_quantization_config = grpc.QuantizationConfig(
    turboquant=turbo_quantization,
)

turbo_quantization_config_minimal = grpc.QuantizationConfig(
    turboquant=turbo_quantization_minimal,
)

turbo_quantization_config_bits1 = grpc.QuantizationConfig(
    turboquant=turbo_quantization_bits1,
)

turbo_quantization_config_bits1_5 = grpc.QuantizationConfig(
    turboquant=turbo_quantization_bits1_5,
)

turbo_quantization_config_bits4 = grpc.QuantizationConfig(
    turboquant=turbo_quantization_bits4,
)

turbo_quantization_config_bits8 = grpc.QuantizationConfig(
    turboquant=turbo_quantization_bits8,
)

turbo_quantization_config_memory = grpc.QuantizationConfig(
    turboquant=turbo_quantization_memory,
)

sparse_vector_params = grpc.SparseVectorParams(
    index=grpc.SparseIndexConfig(
        full_scan_threshold=1000,
        on_disk=True,
    ),
    modifier=grpc.Modifier.Idf,
)

sparse_vector_params_none_modifier = grpc.SparseVectorParams(
    index=grpc.SparseIndexConfig(
        full_scan_threshold=1000,
        on_disk=True,
    ),
    modifier=getattr(grpc.Modifier, "None"),
)

sparse_vector_params_empty = grpc.SparseVectorParams()

sparse_vector_params_datatype = grpc.SparseVectorParams(
    index=grpc.SparseIndexConfig(
        full_scan_threshold=1000,
        on_disk=True,
        datatype=grpc.Datatype.Float16,
    ),
    modifier=grpc.Modifier.Idf,
)

sparse_vector_params_memory_turbo = grpc.SparseVectorParams(
    index=grpc.SparseIndexConfig(
        full_scan_threshold=500,
        memory=grpc.Memory.Cached,
        datatype=grpc.Datatype.Turbo4,
    ),
    modifier=grpc.Modifier.Idf,
)

sparse_vector_config = grpc.SparseVectorConfig(
    map={
        "sparse": sparse_vector_params,
        "sparse_float16": sparse_vector_params_datatype,
        "sparse_none": sparse_vector_params_none_modifier,
    }
)

update_status = grpc.UpdateStatus.Acknowledged

update_result = grpc.UpdateResult(operation_id=201, status=update_status)

update_status_completed = grpc.UpdateStatus.Completed
update_status_wait_timeout = grpc.UpdateStatus.WaitTimeout

update_result_completed = grpc.UpdateResult(operation_id=201, status=update_status_completed)
update_result_wait_timeout = grpc.UpdateResult(operation_id=201, status=update_status_wait_timeout)
# `operation_id` is `optional` in the proto: the server omits it, e.g. when a
# delete-by-filter matches nothing or when an update is clock-rejected.
update_result_no_operation_id = grpc.UpdateResult(status=update_status_completed)

delete_alias = grpc.DeleteAlias(alias_name="col3")

point_struct = grpc.PointStruct(
    id=point_id_1,
    vectors=grpc.Vectors(vector=grpc.Vector(dense=grpc.DenseVector(data=[1.0, 2.0, -1.0, -0.2]))),
    payload=payload_to_grpc({"my_payload": payload_value}),
)

point_struct_doc = grpc.PointStruct(
    id=point_id_1,
    vectors=grpc.Vectors(vector=grpc.Vector(document=document_with_options)),
    payload=payload_to_grpc({"my_payload": payload_value}),
)

point_struct_image = grpc.PointStruct(
    id=point_id_1,
    vectors=grpc.Vectors(vector=grpc.Vector(image=image_with_options)),
    payload=payload_to_grpc({"my_payload": payload_value}),
)

point_struct_obj = grpc.PointStruct(
    id=point_id_1,
    vectors=grpc.Vectors(vector=grpc.Vector(object=inference_object_with_options)),
    payload=payload_to_grpc({"my_payload": payload_value}),
)

many_vectors = grpc.Vectors(
    vectors=grpc.NamedVectors(
        vectors={
            "image": grpc.Vector(dense=grpc.DenseVector(data=[1.0, 2.0, -1.0, -0.2])),
            "text": grpc.Vector(dense=grpc.DenseVector(data=[1.0, 2.0, -1.0, -0.2])),
            "sparse": grpc.Vector(
                sparse=grpc.SparseVector(values=[1.0, 2.0, -1.0, -0.2], indices=[1, 2, 3])
            ),
            "multi": grpc.Vector(
                multi_dense=grpc.MultiDenseVector(
                    vectors=[
                        grpc.DenseVector(data=[1.0, 2.0, 3.0, 4.0]),
                        grpc.DenseVector(data=[-1.0, -2.0, -3.0, -4.0]),
                    ]
                )
            ),
            "doc_raw": grpc.Vector(document=document_with_options),
            "image_raw": grpc.Vector(image=image_with_options),
            "obj_raw": grpc.Vector(object=inference_object_with_options),
        }
    )
)

point_struct_many = grpc.PointStruct(
    id=point_id_1,
    vectors=many_vectors,
    payload=payload_to_grpc({"my_payload": payload_value}),
)

collection_description = grpc.CollectionDescription(name="my_col")

quantization_config_diff_disabled = grpc.QuantizationConfigDiff(disabled=grpc.Disabled())

quantization_config_diff_scalar = grpc.QuantizationConfigDiff(scalar=scalar_quantization)

quantization_config_diff_product = grpc.QuantizationConfigDiff(
    product=product_quantizations[0].product
)

quantization_config_diff_turbo = grpc.QuantizationConfigDiff(
    turboquant=turbo_quantization,
)

quantization_config_diff_binary = grpc.QuantizationConfigDiff(
    binary=binary_quantization,
)

update_collection = grpc.UpdateCollection(
    collection_name="my_col3",
    optimizers_config=optimizer_config,
    hnsw_config=hnsw_config,
    quantization_config=quantization_config_diff_disabled,
    rescoring_strategy=grpc.RescoringByShard,
)

collections_params_diff = grpc.CollectionParamsDiff(
    replication_factor=2,
    write_consistency_factor=2,
    on_disk_payload=True,
    read_fan_out_delay_ms=50,
)

collections_params_diff_2 = grpc.CollectionParamsDiff(
    read_fan_out_factor=3,
    payload=payload_storage_params_cold,
)

collections_params_diff_3 = grpc.CollectionParamsDiff(
    id_tracker=id_tracker_params_cached,
)

vector_params_diff = grpc.VectorParamsDiff(
    hnsw_config=hnsw_config,
    quantization_config=quantization_config_diff_product,
    on_disk=True,
)

vector_params_diff_2 = grpc.VectorParamsDiff(
    hnsw_config=hnsw_config_3,
    memory=grpc.Memory.Cached,
)

memory_cold = grpc.Memory.Cold
memory_cached = grpc.Memory.Cached
memory_pinned = grpc.Memory.Pinned

vector_config_diff_map = grpc.VectorsConfigDiff(
    params_map=grpc.VectorParamsDiffMap(
        map={
            "image": vector_params_diff,
        }
    )
)

vector_config_diff = grpc.VectorsConfigDiff(
    params=vector_params_diff,
)

update_collection_2 = grpc.UpdateCollection(
    collection_name="my_col3",
    optimizers_config=optimizer_config,
    hnsw_config=hnsw_config,
    quantization_config=quantization_config_diff_scalar,
    vectors_config=vector_config_diff,
)

update_collection_3 = grpc.UpdateCollection(
    collection_name="my_col3",
    optimizers_config=optimizer_config,
    hnsw_config=hnsw_config,
    quantization_config=quantization_config_diff_product,
    params=collections_params_diff,
    vectors_config=vector_config_diff_map,
    metadata={"new_metadata": grpc.Value(integer_value=2)},
)

update_collection_4 = grpc.UpdateCollection(
    collection_name="my_col3",
    sparse_vectors_config=sparse_vector_config,
    strict_mode_config=strict_mode_config,
)

points_ids_list = grpc.PointsIdsList(ids=[point_id, point_id_2, point_id_2])

points_selector_list = grpc.PointsSelector(points=points_ids_list)
points_selector_filter = grpc.PointsSelector(filter=filter_)

alias_description = grpc.AliasDescription(collection_name="my_col4", alias_name="col4")
alias_operations_create = grpc.AliasOperations(create_alias=create_alias)
alias_operations_rename = grpc.AliasOperations(rename_alias=rename_alias)
alias_operations_delete = grpc.AliasOperations(delete_alias=delete_alias)

with_payload_bool = grpc.WithPayloadSelector(enable=True)
with_payload_include = grpc.WithPayloadSelector(
    include=grpc.PayloadIncludeSelector(fields=["color", "price"])
)
with_payload_exclude = grpc.WithPayloadSelector(
    exclude=grpc.PayloadExcludeSelector(fields=["color", "price"])
)

count_result = grpc.CountResult(count=5)

timestamp = Timestamp()
timestamp.FromDatetime(datetime.datetime.now())

snapshot_description = grpc.SnapshotDescription(
    name="my_snapshot", creation_time=timestamp, size=100500
)
snapshot_description_checksum = grpc.SnapshotDescription(
    name="my_snapshot",
    creation_time=timestamp,
    size=100500,
    checksum="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
)

vector_config = grpc.VectorsConfig(
    params_map=grpc.VectorParamsMap(
        map={
            "image": vector_param,
            "text": grpc.VectorParams(
                size=123,
                distance=grpc.Distance.Cosine,
            ),
        }
    )
)


shard_key_selector = grpc.ShardKeySelector(
    shard_keys=[
        grpc.ShardKey(number=123),
    ]
)

shard_key_selector_2 = grpc.ShardKeySelector(
    shard_keys=[
        grpc.ShardKey(number=123),
        grpc.ShardKey(keyword="abc"),
    ]
)

shard_key_selector_3 = grpc.ShardKeySelector(
    shard_keys=[
        grpc.ShardKey(number=123),
    ],
    fallback=grpc.ShardKey(keyword="abc"),
)

lookup_location_1 = grpc.LookupLocation(
    collection_name="collection-123",
)

lookup_location_2 = grpc.LookupLocation(
    collection_name="collection-123",
    vector_name="vector-123",
)

lookup_location_3 = grpc.LookupLocation(
    collection_name="collection-123",
    vector_name="vector-123",
    shard_key_selector=shard_key_selector_2,
)

lookup_location_4 = grpc.LookupLocation(
    collection_name="collection-123",
    shard_key_selector=shard_key_selector_3,
)

query_points = grpc.QueryPoints(
    with_prefetch_scores=grpc.WithPrefetchScoresSelector(enable=False),
    collection_name="collection-123",
    prefetch=[grpc.PrefetchQuery(using="cba")],
    query=grpc.Query(nearest=grpc.VectorInput(dense=grpc.DenseVector(data=[0.1, 0.2, 0.3]))),
    lookup_from=lookup_location_1,
    filter=filter_,
    limit=100,
    with_payload=with_payload_bool,
    params=search_params,
    score_threshold=0.123,
    offset=10,
    using="abc",
    with_vectors=grpc.WithVectorsSelector(include=grpc.VectorsSelector(names=["abc", "def"])),
    shard_key_selector=shard_key_selector_3,
)

recommend_strategy = grpc.RecommendStrategy.BestScore
recommend_strategy2 = grpc.RecommendStrategy.AverageVector
recommend_strategy3 = grpc.RecommendStrategy.SumScores
read_consistency = grpc.ReadConsistency(
    factor=1,
)

read_consistency_0 = grpc.ReadConsistency(
    type=grpc.ReadConsistencyType.Majority,
)

read_consistency_1 = grpc.ReadConsistency(
    type=grpc.ReadConsistencyType.All,
)

read_consistency_2 = grpc.ReadConsistency(
    type=grpc.ReadConsistencyType.Quorum,
)

ordering_0 = grpc.WriteOrdering(
    type=grpc.WriteOrderingType.Weak,
)

ordering_1 = grpc.WriteOrdering(
    type=grpc.WriteOrderingType.Medium,
)

ordering_2 = grpc.WriteOrdering(
    type=grpc.WriteOrderingType.Strong,
)

point_vector_1 = grpc.PointVectors(
    id=point_id_1,
    vectors=single_dense_vector,
)

point_vector_2 = grpc.PointVectors(
    id=point_id_2,
    vectors=many_vectors,
)

point_vector_3 = grpc.PointVectors(id=point_id_1, vectors=single_sparse_vector)

point_vector_4 = grpc.PointVectors(id=point_id_1, vectors=single_multidense_vector)

group_id_1 = grpc.GroupId(unsigned_value=123)
group_id_2 = grpc.GroupId(integer_value=-456)
group_id_3 = grpc.GroupId(string_value="abc")

groups = [
    grpc.PointGroup(id=group_id_1, hits=[scored_point]),
    grpc.PointGroup(id=group_id_2, hits=[scored_point]),
    grpc.PointGroup(
        id=group_id_3,
        hits=[
            scored_point,
            scored_point,
            scored_point,
        ],
    ),
]

group_result = grpc.GroupsResult(groups=groups)

with_lookup = grpc.WithLookup(
    collection="lalala",
    with_vectors=grpc.WithVectorsSelector(enable=True),
    with_payload=with_payload_include,
)

upsert_operation = grpc.PointsUpdateOperation(
    upsert=grpc.PointsUpdateOperation.PointStructList(
        points=[point_struct],
    ),
)

upsert_operation_with_update_mode_insert_only = grpc.PointsUpdateOperation(
    upsert=grpc.PointsUpdateOperation.PointStructList(
        points=[point_struct],
        update_mode=grpc.InsertOnly,
    ),
)

upsert_operation_with_update_mode_upsert = grpc.PointsUpdateOperation(
    upsert=grpc.PointsUpdateOperation.PointStructList(
        points=[point_struct],
        update_mode=grpc.Upsert,
    ),
)

upsert_operation_with_update_mode_update_only = grpc.PointsUpdateOperation(
    upsert=grpc.PointsUpdateOperation.PointStructList(
        points=[point_struct],
        update_mode=grpc.UpdateOnly,
    ),
)

delete_operation_1 = grpc.PointsUpdateOperation(
    delete_points=grpc.PointsUpdateOperation.DeletePoints(points=points_selector_list),
)

delete_operation_2 = grpc.PointsUpdateOperation(
    delete_points=grpc.PointsUpdateOperation.DeletePoints(points=points_selector_filter),
)

set_payload_operation_1 = grpc.PointsUpdateOperation(
    set_payload=grpc.PointsUpdateOperation.SetPayload(
        payload=payload_to_grpc({"my_payload": payload_value}),
        points_selector=points_selector_list,
    ),
)

set_payload_operation_2 = grpc.PointsUpdateOperation(
    set_payload=grpc.PointsUpdateOperation.SetPayload(
        payload=payload_to_grpc({"my_payload": payload_value}),
        points_selector=points_selector_filter,
    ),
)

overwrite_payload_operation_1 = grpc.PointsUpdateOperation(
    overwrite_payload=grpc.PointsUpdateOperation.OverwritePayload(
        payload=payload_to_grpc({"my_payload": payload_value}),
        points_selector=points_selector_list,
    ),
)

overwrite_payload_operation_2 = grpc.PointsUpdateOperation(
    overwrite_payload=grpc.PointsUpdateOperation.OverwritePayload(
        payload=payload_to_grpc({"my_payload": payload_value}),
        points_selector=points_selector_filter,
    ),
)

delete_payload_operation_1 = grpc.PointsUpdateOperation(
    delete_payload=grpc.PointsUpdateOperation.DeletePayload(
        keys=["my_payload", "my_payload2"],
        points_selector=points_selector_list,
    ),
)

delete_payload_operation_2 = grpc.PointsUpdateOperation(
    delete_payload=grpc.PointsUpdateOperation.DeletePayload(
        keys=["my_payload", "my_payload2"],
        points_selector=points_selector_filter,
    ),
)

clear_payload_operation_1 = grpc.PointsUpdateOperation(
    clear_payload=grpc.PointsUpdateOperation.ClearPayload(points=points_selector_list),
)

clear_payload_operation_2 = grpc.PointsUpdateOperation(
    clear_payload=grpc.PointsUpdateOperation.ClearPayload(points=points_selector_filter),
)

update_vectors_operation = grpc.PointsUpdateOperation(
    update_vectors=grpc.PointsUpdateOperation.UpdateVectors(
        points=[point_vector_1, point_vector_2]
    ),
)

delete_vectors_operation = grpc.PointsUpdateOperation(
    delete_vectors=grpc.PointsUpdateOperation.DeleteVectors(
        points_selector=points_selector_list,
        vectors=grpc.VectorsSelector(names=["image", "text"]),
    ),
)

delete_vectors_operation_2 = grpc.PointsUpdateOperation(
    delete_vectors=grpc.PointsUpdateOperation.DeleteVectors(
        points_selector=points_selector_filter,
        vectors=grpc.VectorsSelector(names=["image", "text"]),
    ),
)

upsert_operation_with_shard_key = grpc.PointsUpdateOperation(
    upsert=grpc.PointsUpdateOperation.PointStructList(
        points=[point_struct],
        shard_key_selector=shard_key_selector_3,
    ),
)

delete_operation_with_shard_key = grpc.PointsUpdateOperation(
    delete_points=grpc.PointsUpdateOperation.DeletePoints(
        points=points_selector_list,
        shard_key_selector=shard_key_selector,
    ),
)

set_payload_operation_with_shard_key = grpc.PointsUpdateOperation(
    set_payload=grpc.PointsUpdateOperation.SetPayload(
        payload=payload_to_grpc({"my_payload": payload_value}),
        points_selector=points_selector_filter,
        shard_key_selector=shard_key_selector_2,
    ),
)

overwrite_payload_operation_with_shard_key = grpc.PointsUpdateOperation(
    overwrite_payload=grpc.PointsUpdateOperation.OverwritePayload(
        payload=payload_to_grpc({"my_payload": payload_value}),
        points_selector=points_selector_list,
        shard_key_selector=shard_key_selector_3,
    ),
)

delete_payload_operation_with_shard_key = grpc.PointsUpdateOperation(
    delete_payload=grpc.PointsUpdateOperation.DeletePayload(
        keys=["my_payload", "my_payload2"],
        points_selector=points_selector_list,
        shard_key_selector=shard_key_selector,
    ),
)

clear_payload_operation_with_shard_key = grpc.PointsUpdateOperation(
    clear_payload=grpc.PointsUpdateOperation.ClearPayload(
        points=points_selector_filter,
        shard_key_selector=shard_key_selector_2,
    ),
)

update_vectors_operation_with_shard_key = grpc.PointsUpdateOperation(
    update_vectors=grpc.PointsUpdateOperation.UpdateVectors(
        points=[point_vector_1, point_vector_2],
        shard_key_selector=shard_key_selector_3,
    ),
)

delete_vectors_operation_with_shard_key = grpc.PointsUpdateOperation(
    delete_vectors=grpc.PointsUpdateOperation.DeleteVectors(
        points_selector=points_selector_filter,
        vectors=grpc.VectorsSelector(names=["image", "text"]),
        shard_key_selector=shard_key_selector,
    ),
)

sharding_method_1 = grpc.Auto
sharding_method_2 = grpc.Custom

float_start_from = grpc.StartFrom(
    float=1.0,
)

integer_start_from = grpc.StartFrom(
    integer=1,
)

timestamp_start_from = grpc.StartFrom(
    timestamp=timestamp,
)

datetime_start_from = grpc.StartFrom(
    datetime=datetime.datetime.now().isoformat(),
)

direction_asc = grpc.Asc
direction_desc = grpc.Desc

order_by = grpc.OrderBy(
    key="my_field",
    direction=direction_asc,
    start_from=float_start_from,
)

dense_vector = grpc.DenseVector(data=[1.0, 2.0, 3.0, 4.0])
dense_vector_2 = grpc.DenseVector(data=[5.0, 6.0, 7.0, 8.0])
sparse_vector = grpc.SparseVector(values=[1.0, 2.0, 3.0, 4.0], indices=[1, 2, 3, 4])
multi_dense_vector = grpc.MultiDenseVector(vectors=[dense_vector, dense_vector_2])
vector_input_id = grpc.VectorInput(id=point_id_2)
vector_input_dense = grpc.VectorInput(dense=dense_vector)
vector_input_dense_2 = grpc.VectorInput(dense=dense_vector_2)
vector_input_sparse = grpc.VectorInput(sparse=sparse_vector)
vector_input_multi = grpc.VectorInput(multi_dense=multi_dense_vector)
vector_input_doc_with_options = grpc.VectorInput(document=document_with_options)
vector_input_doc_without_options = grpc.VectorInput(document=document_without_options)
vector_input_image_with_options = grpc.VectorInput(image=image_with_options)
vector_input_image_without_options = grpc.VectorInput(image=image_without_options)
vector_input_inference_with_options = grpc.VectorInput(object=inference_object_with_options)
vector_input_inference_without_options = grpc.VectorInput(object=inference_object_without_options)

recommend_input = grpc.RecommendInput(
    positive=[
        vector_input_dense,
    ],
    negative=[vector_input_dense_2],
)
recommend_input_raw = grpc.RecommendInput(
    positive=[
        vector_input_doc_with_options,
        vector_input_doc_without_options,
    ],
    negative=[
        vector_input_image_with_options,
        vector_input_image_without_options,
        vector_input_inference_with_options,
        vector_input_inference_without_options,
    ],
)
recommend_input_strategy = grpc.RecommendInput(
    positive=[vector_input_id],
    strategy=recommend_strategy,
)

context_input_pair = grpc.ContextInputPair(
    positive=vector_input_dense, negative=vector_input_multi
)
context_input = grpc.ContextInput(pairs=[context_input_pair])
discover_input = grpc.DiscoverInput(target=vector_input_dense, context=context_input)

formula_defaults = payload_to_grpc(
    {
        "some_string": "some_value",
        "some_number": 42.666,
        "some_boolean": True,
        "some_array": [1, 2, 3],
        "some_object": {"key": "value"},
        "some_null": None,
    }
)

decay_params_expression = grpc.DecayParamsExpression(
    x=grpc.Expression(variable="x"),
    target=grpc.Expression(constant=0.0),
    scale=0.9,
    midpoint=0.5,
)

decay_params_expression_optionals = grpc.DecayParamsExpression(
    x=grpc.Expression(variable="some var"),
)

expression = grpc.Expression(
    sum=grpc.SumExpression(
        sum=[
            grpc.Expression(mult=grpc.MultExpression(mult=[grpc.Expression(constant=0.1)])),
            grpc.Expression(variable="some_variable"),
            grpc.Expression(condition=grpc.Condition(field=field_condition_match)),
            grpc.Expression(geo_distance=grpc.GeoDistance(origin=geo_point, to="my_field")),
            grpc.Expression(datetime="2011-05-02"),
            grpc.Expression(datetime_key="some_datetime_variable"),
            grpc.Expression(neg=grpc.Expression(constant=1.0)),
            grpc.Expression(abs=grpc.Expression(variable="my_variable")),
            grpc.Expression(sqrt=grpc.Expression(constant=4.0)),
            grpc.Expression(
                pow=grpc.PowExpression(
                    base=grpc.Expression(constant=2.0), exponent=grpc.Expression(constant=3.0)
                )
            ),
            grpc.Expression(exp=grpc.Expression(constant=1.0)),
            grpc.Expression(log10=grpc.Expression(constant=100.0)),
            grpc.Expression(ln=grpc.Expression(constant=2.718)),
            grpc.Expression(acosh=grpc.Expression(constant=2.0)),
            grpc.Expression(
                max=grpc.MaxExpression(
                    max=[grpc.Expression(variable="$score"), grpc.Expression(constant=0.5)]
                )
            ),
            grpc.Expression(
                min=grpc.MinExpression(
                    min=[grpc.Expression(constant=1.0), grpc.Expression(variable="$score")]
                )
            ),
            grpc.Expression(
                div=grpc.DivExpression(
                    left=grpc.Expression(constant=10.0),
                    right=grpc.Expression(constant=2.0),
                )
            ),
            grpc.Expression(
                div=grpc.DivExpression(
                    left=grpc.Expression(constant=10.0),
                    right=grpc.Expression(constant=2.0),
                    by_zero_default=0.0,
                )
            ),
            grpc.Expression(exp_decay=decay_params_expression),
            grpc.Expression(gauss_decay=decay_params_expression),
            grpc.Expression(lin_decay=decay_params_expression_optionals),
        ]
    )
)

formula = grpc.Formula(defaults=formula_defaults, expression=expression)

mmr = grpc.Mmr(diversity=0.6, candidates_limit=100)
mmr_default = grpc.Mmr()

query_nearest = grpc.Query(nearest=vector_input_sparse)
query_recommend = grpc.Query(recommend=recommend_input)
query_recommend_id = grpc.Query(recommend=recommend_input_strategy)
query_recommend_raw = grpc.Query(recommend=recommend_input_raw)
query_discover = grpc.Query(discover=discover_input)
query_context = grpc.Query(context=context_input)
query_order_by = grpc.Query(order_by=order_by)
query_fusion = grpc.Query(fusion=grpc.Fusion.RRF)
query_fusion_dbsf = grpc.Query(fusion=grpc.Fusion.DBSF)
query_sample = grpc.Query(sample=grpc.Sample.Random)
query_formula = grpc.Query(formula=formula)
query_nearest_with_mmr = grpc.Query(
    nearest_with_mmr=grpc.NearestInputWithMmr(nearest=vector_input_dense, mmr=mmr)
)
query_nearest_with_mmr_default = grpc.Query(
    nearest_with_mmr=grpc.NearestInputWithMmr(nearest=vector_input_dense, mmr=mmr_default)
)
query_rrf = grpc.Query(rrf=grpc.Rrf(k=3, weights=[1.0, 2.0, 3.0]))
query_rrf_default = grpc.Query(rrf=grpc.Rrf())
query_rrf_explicit_none = grpc.Query(rrf=grpc.Rrf(k=None))


naive_feedback_strategy_params = grpc.NaiveFeedbackStrategy(a=1.5, b=2.5, c=3.5)
feedback_strategy = grpc.FeedbackStrategy(naive=naive_feedback_strategy_params)
feedback_item = grpc.FeedbackItem(example=vector_input_dense, score=0.95)
feedback_item_2 = grpc.FeedbackItem(example=vector_input_dense_2, score=0.1)
relevance_feedback_input = grpc.RelevanceFeedbackInput(
    target=vector_input_dense,
    feedback=[feedback_item, feedback_item_2],
    strategy=feedback_strategy,
)
query_relevance_feedback = grpc.Query(relevance_feedback=relevance_feedback_input)

bm25_params = grpc.Bm25Params(k=1.5, b=0.5)
bm25_params_k = grpc.Bm25Params(k=2.0)
bm25_params_default = grpc.Bm25Params()
text_query = grpc.TextQuery(query="hello world")
text_query_bm25 = grpc.TextQuery(query="hello world", bm25=bm25_params)
text_query_bm25_default = grpc.TextQuery(query="hello world", bm25=bm25_params_default)
query_text = grpc.Query(text=text_query)
query_text_bm25 = grpc.Query(text=text_query_bm25)
query_text_bm25_default = grpc.Query(text=text_query_bm25_default)

update_mode_upsert = grpc.Upsert
update_mode_insert_only = grpc.InsertOnly
update_mode_update_only = grpc.UpdateOnly

deep_prefetch_query = grpc.PrefetchQuery(query=query_recommend)
prefetch_query = grpc.PrefetchQuery(
    prefetch=[deep_prefetch_query],
    filter=filter_,
    query=query_fusion_dbsf,
)
prefetch_random_sample = grpc.PrefetchQuery(
    prefetch=[deep_prefetch_query], filter=filter_, query=query_sample
)
prefetch_full_query = grpc.PrefetchQuery(
    prefetch=[prefetch_query],
    query=query_fusion,
    filter=filter_,
    params=search_params_2,
    score_threshold=0.123,
    limit=100,
    lookup_from=lookup_location_1,
)
prefetch_many = grpc.PrefetchQuery(
    prefetch=[prefetch_query, prefetch_full_query, prefetch_random_sample],
)

facet_string_hit = grpc.FacetHit(
    value=grpc.FacetValue(string_value="abc"),
    count=123,
)

facet_integer_hit = grpc.FacetHit(
    value=grpc.FacetValue(integer_value=123),
    count=123,
)

facet_bool_hit = grpc.FacetHit(
    value=grpc.FacetValue(bool_value=True),
    count=123,
)

health_check_reply = grpc.HealthCheckReply(
    title="qdrant - vector search engine",
    version="1.10.0",
    commit="851f03bbf6644116da56f6bc7b0baa04274e8057",
)

search_matrix_pairs = grpc.SearchMatrixPairs(
    pairs=[
        grpc.SearchMatrixPair(
            a=point_id_1,
            b=point_id_2,
            score=0.99,
        )
    ]
)

search_matrix_offsets = grpc.SearchMatrixOffsets(
    offsets_row=[0, 1],
    offsets_col=[0, 1],
    scores=[0.99, 0.98],
    ids=[point_id_1, point_id_2],
)

replica_state_active = grpc.ReplicaState.Active
replica_state_dead = grpc.ReplicaState.Dead
replica_state_partial = grpc.ReplicaState.Partial
replica_state_initializing = grpc.ReplicaState.Initializing
replica_state_listener = grpc.ReplicaState.Listener
replica_state_partial_snapshot = grpc.ReplicaState.PartialSnapshot
replica_state_recovery = grpc.ReplicaState.Recovery
replica_state_resharding = grpc.ReplicaState.Resharding
replica_state_resharding_scale_down = grpc.ReplicaState.ReshardingScaleDown
replica_state_active_read = grpc.ReplicaState.ActiveRead
replica_state_manual_recovery = grpc.ReplicaState.ManualRecovery


move_shard = grpc.MoveShard(shard_id=1, from_peer_id=2, to_peer_id=3)
move_shard_snapshot = grpc.MoveShard(
    shard_id=1, from_peer_id=2, to_peer_id=3, method=grpc.ShardTransferMethod.Snapshot
)
move_shard_stream_records = grpc.MoveShard(
    shard_id=1, from_peer_id=2, to_peer_id=3, method=grpc.ShardTransferMethod.StreamRecords
)
move_shard_wal_delta = grpc.MoveShard(
    shard_id=1, from_peer_id=2, to_peer_id=3, method=grpc.ShardTransferMethod.WalDelta
)
move_shard_resharding_stream_records = grpc.MoveShard(
    shard_id=1,
    from_peer_id=2,
    to_peer_id=3,
    method=grpc.ShardTransferMethod.ReshardingStreamRecords,
)
replicate_shard = grpc.ReplicateShard(shard_id=1, from_peer_id=2, to_peer_id=3)
replicate_shard_transfer_method = grpc.ReplicateShard(
    shard_id=1, from_peer_id=2, to_peer_id=3, method=grpc.ShardTransferMethod.Snapshot
)
abort_shard_transfer = grpc.AbortShardTransfer(shard_id=1, from_peer_id=2, to_peer_id=3)
restart_transfer = grpc.RestartTransfer(shard_id=1, from_peer_id=2, to_peer_id=3)
restart_transfer_transfer_method = grpc.RestartTransfer(
    shard_id=1,
    from_peer_id=2,
    to_peer_id=3,
    method=grpc.ShardTransferMethod.ReshardingStreamRecords,
)
replicate_points = grpc.ReplicatePoints(
    from_shard_key=grpc.ShardKey(number=1),
    to_shard_key=grpc.ShardKey(keyword="fish"),
)
replicate_points_filter = grpc.ReplicatePoints(
    from_shard_key=grpc.ShardKey(keyword="dog"),
    to_shard_key=grpc.ShardKey(number=2),
    filter=grpc.Filter(
        must=[
            condition_has_id,
        ]
    ),
)
replica = grpc.Replica(shard_id=2, peer_id=101010)
create_shard_key = grpc.CreateShardKey(shard_key=grpc.ShardKey(keyword="cats"))
create_shard_key_filled = grpc.CreateShardKey(
    shard_key=grpc.ShardKey(number=42),
    shards_number=2,
    replication_factor=3,
    placement=[5],
    initial_state=grpc.ReplicaState.PartialSnapshot,
)
delete_shard_key = grpc.DeleteShardKey(shard_key=grpc.ShardKey(number=73))

resharding_down = grpc.ReshardingDirection.Down
resharding_up = grpc.ReshardingDirection.Up

resharding_info = grpc.ReshardingInfo(
    shard_id=2,
    peer_id=3,
    shard_key=grpc.ShardKey(keyword="fish"),
    direction=resharding_down,
)
resharding_info_no_shard_key = grpc.ReshardingInfo(
    shard_id=4,
    peer_id=5,
    direction=resharding_up,
)
shard_transfer_info = grpc.ShardTransferInfo(
    shard_id=1, to_shard_id=2, to=3, sync=True, **{"from": 5}
)
shard_transfer_info_no_to_shard_id = grpc.ShardTransferInfo(
    shard_id=3, to=2, sync=False, **{"from": 33}
)

remote_shard_info = grpc.RemoteShardInfo(
    shard_id=1, peer_id=2, state=grpc.ReplicaState.ActiveRead, shard_key=grpc.ShardKey(number=42)
)
remote_shard_info_no_shard_key = grpc.RemoteShardInfo(
    shard_id=11, peer_id=22, state=grpc.ReplicaState.ActiveRead
)

shard_generation = grpc.ShardGeneration(id="7c3b2e6c-1f0a-4c55-9d7e-2b1a5f0c8e41", start=10)
shard_history = grpc.ShardHistory(
    version=42,
    generations=[
        grpc.ShardGeneration(id="0a9d6f1e-4b2c-4e8a-b3f5-6c7d8e9f0a1b"),
        shard_generation,
    ],
)

local_shard_info = grpc.LocalShardInfo(
    shard_id=1,
    points_count=999,
    state=grpc.ReplicaState.Partial,
    shard_key=grpc.ShardKey(keyword="sheep"),
    history=shard_history,
)
local_shard_info_no_shard_key = grpc.LocalShardInfo(
    shard_id=0, points_count=1000, state=grpc.ReplicaState.Active
)

collection_cluster_info = grpc.CollectionClusterInfoResponse(
    peer_id=32,
    shard_count=10,
    local_shards=[local_shard_info, local_shard_info_no_shard_key],
    remote_shards=[remote_shard_info, remote_shard_info_no_shard_key],
    shard_transfers=[shard_transfer_info, shard_transfer_info_no_to_shard_id],
    resharding_operations=[resharding_info, resharding_info_no_shard_key],
)

fixtures = {
    "CollectionConfig": [collection_config, collection_config_w_metadata],
    "ScoredPoint": [
        scored_point,
        scored_point_order_value_int,
        scored_point_order_value_float,
        scored_point_multivector,
        scored_point_shard_key_order_value_falsy_value,
    ],
    "CreateAlias": [create_alias],
    "GeoBoundingBox": [geo_bounding_box],
    "SearchParams": [
        search_params,
        search_params_2,
        search_params_3,
        search_params_4,
        search_params_5,
        search_params_6,
    ],
    "HasIdCondition": [has_id],
    "RenameAlias": [rename_alias],
    "ValuesCount": [values_count],
    "Filter": [filter_nested, filter_],
    "CollectionInfo": [
        collection_info,
        collection_info_no_points_count,
        collection_info_ok,
        collection_info_red,
        collection_info_grey,
        collection_info_with_warnings,
        collection_info_zero_indexed_vectors,
        collection_info_created_at,
    ],
    "CollectionWarning": [collection_warning],
    "FieldCondition": [
        field_condition_match,
        field_condition_range,
        field_condition_datetime_range,
        field_condition_geo_radius,
        field_condition_geo_bounding_box,
        field_condition_values_count,
    ],
    "Range": [range_],
    "DatetimeRange": [datetime_range],
    "GeoRadius": [geo_radius],
    "IsEmptyCondition": [is_empty],
    "IsNullCondition": [is_null],
    "DeleteAlias": [delete_alias],
    "PointStruct": [
        point_struct,
        point_struct_many,
        point_struct_doc,
        point_struct_image,
        point_struct_obj,
    ],
    "CollectionDescription": [collection_description],
    "GeoPoint": [geo_point],
    "GeoPolygon": [geo_polygon, geo_polygon_2],
    "WalConfigDiff": [wal_config, wal_config_retain_closed],
    "HnswConfigDiff": [hnsw_config, hnsw_config_2, hnsw_config_3],
    "UpdateCollection": [
        update_collection,
        update_collection_2,
        update_collection_3,
        update_collection_4,
    ],
    "Condition": [
        condition_field_match,
        condition_range,
        condition_geo_radius,
        condition_geo_polygon,
        condition_geo_bounding_box,
        condition_values_count,
        condition_prefix,
        condition_substring,
        condition_slice,
    ],
    "SliceCondition": [slice_condition],
    "PointsSelector": [points_selector_list, points_selector_filter],
    "AliasDescription": [alias_description],
    "AliasOperations": [
        alias_operations_create,
        alias_operations_rename,
        alias_operations_delete,
    ],
    "Match": [
        match_keyword,
        match_integer,
        match_bool,
        match_text,
        match_keywords,
        match_integers,
        match_except_keywords,
        match_except_integers,
        match_phrase,
        match_text_any,
        match_prefix,
        match_substring,
    ],
    "WithPayloadSelector": [
        with_payload_bool,
        with_payload_include,
        with_payload_exclude,
    ],
    "RetrievedPoint": [
        retrieved_point,
        retrieved_point_order_value_int,
        retrieved_point_order_value_float,
        retrieved_point_multivector,
        retrieved_point_shard_key_order_value_falsy_value,
    ],
    "CountResult": [count_result],
    "SnapshotDescription": [snapshot_description, snapshot_description_checksum],
    "VectorParams": [
        vector_param,
        vector_param_with_hnsw,
        vector_param_with_quant,
        vector_param_1,
        vector_param_2,
        vector_param_with_multivector,
        vector_param_with_memory,
        vector_param_turbo8,
        vector_param_turbo16,
    ],
    "VectorsConfig": [single_vector_config, vector_config],
    "QueryPoints": [query_points],
    "RecommendStrategy": [recommend_strategy, recommend_strategy2, recommend_strategy3],
    "TextIndexParams": [
        text_index_params_1,
        text_index_params_2,
        text_index_params_3,
        text_index_params_4,
        text_index_params_5,
        text_index_params_6,
        text_index_params_7,
        text_index_params_8,
        text_index_params_9,
    ],
    "TextScoringParams": [grpc.TextScoringParams(type=grpc.TextScoringType.Bm25)],
    "IntegerIndexParams": [
        integer_index_params_0,
        integer_index_params_1,
        integer_index_params_3,
        integer_index_params_4,
    ],
    "KeywordIndexParams": [
        keyword_index_params_0,
        keyword_index_params_1,
        keyword_index_params_2,
        keyword_index_params_3,
    ],
    "FloatIndexParams": [
        float_index_params_0,
        float_index_params_1,
        float_index_params_2,
        float_index_params_3,
    ],
    "BoolIndexParams": [
        bool_index_params,
        bool_index_params_1,
        bool_index_params_2,
        bool_index_params_3,
    ],
    "GeoIndexParams": [
        geo_index_params_0,
        geo_index_params_1,
        geo_index_params_2,
        geo_index_params_3,
    ],
    "DatetimeIndexParams": [
        datetime_index_params_0,
        datetime_index_params_1,
        datetime_index_params_2,
        datetime_index_params_3,
    ],
    "UuidIndexParams": [
        uuid_index_params_0,
        uuid_index_params_1,
        uuid_index_params_2,
        uuid_index_params_3,
    ],
    "CollectionParams": [
        collection_params,
        collection_params_2,
        collection_params_3,
        collection_params_4,
    ],
    "CollectionParamsDiff": [
        collections_params_diff,
        collections_params_diff_2,
        collections_params_diff_3,
    ],
    "PayloadStorageParams": [
        payload_storage_params_cold,
        payload_storage_params_cached,
        payload_storage_params_pinned,
    ],
    "IdTrackerParams": [
        id_tracker_params_cold,
        id_tracker_params_cached,
        id_tracker_params_pinned,
    ],
    "Memory": [memory_cold, memory_cached, memory_pinned],
    "IdfParams": [grpc.IdfParams(), grpc.IdfParams(corpus=filter_nested)],
    "LookupLocation": [
        lookup_location_1,
        lookup_location_2,
        lookup_location_3,
        lookup_location_4,
    ],
    "ReadConsistency": [
        read_consistency,
        read_consistency_0,
        read_consistency_1,
        read_consistency_2,
    ],
    "WriteOrdering": [ordering_0, ordering_1, ordering_2],
    "QuantizationConfig": [
        quantization_config,
        binary_quantization_config,
        binary_quantization_config_0,
        binary_quantization_config_1,
        binary_quantization_config_2,
        binary_quantization_config_3,
        turbo_quantization_config,
        turbo_quantization_config_minimal,
        turbo_quantization_config_bits1,
        turbo_quantization_config_bits1_5,
        turbo_quantization_config_bits4,
        turbo_quantization_config_bits8,
        scalar_quantization_config_memory,
        product_quantization_config_memory,
        binary_quantization_config_memory,
        turbo_quantization_config_memory,
    ]
    + product_quantizations,
    "QuantizationConfigDiff": [
        quantization_config_diff_disabled,
        quantization_config_diff_scalar,
        quantization_config_diff_product,
        quantization_config_diff_turbo,
        quantization_config_diff_binary,
    ],
    "QuantizationSearchParams": [quantization_search_params],
    "PointVectors": [
        point_vector_1,
        point_vector_2,
        point_vector_3,
        point_vector_4,
    ],
    "GroupId": [group_id_1, group_id_2, group_id_3],
    "GroupsResult": [group_result],
    "WithLookup": [with_lookup],
    "PointsUpdateOperation": [
        upsert_operation,
        upsert_operation_with_update_mode_insert_only,
        upsert_operation_with_update_mode_upsert,
        upsert_operation_with_update_mode_update_only,
        delete_operation_1,
        delete_operation_2,
        set_payload_operation_1,
        set_payload_operation_2,
        overwrite_payload_operation_1,
        overwrite_payload_operation_2,
        delete_payload_operation_1,
        delete_payload_operation_2,
        clear_payload_operation_1,
        clear_payload_operation_2,
        update_vectors_operation,
        delete_vectors_operation,
        delete_vectors_operation_2,
        upsert_operation_with_shard_key,
        delete_operation_with_shard_key,
        set_payload_operation_with_shard_key,
        overwrite_payload_operation_with_shard_key,
        delete_payload_operation_with_shard_key,
        clear_payload_operation_with_shard_key,
        update_vectors_operation_with_shard_key,
        delete_vectors_operation_with_shard_key,
    ],
    "SparseVectorParams": [
        sparse_vector_params,
        sparse_vector_params_datatype,
        sparse_vector_params_empty,
        sparse_vector_params_memory_turbo,
    ],
    "VectorParamsDiff": [vector_params_diff, vector_params_diff_2],
    "SparseVectorConfig": [sparse_vector_config],
    "ShardKeySelector": [shard_key_selector, shard_key_selector_2],
    "ShardingMethod": [sharding_method_1, sharding_method_2],
    "StartFrom": [float_start_from, integer_start_from, datetime_start_from, timestamp_start_from],
    "Direction": [direction_asc, direction_desc],
    "OrderBy": [order_by],
    "OrderValue": [order_value_int, order_value_float],
    "Query": [
        query_nearest,
        query_recommend,
        query_recommend_raw,
        query_discover,
        query_context,
        query_order_by,
        query_fusion,
        query_recommend_id,
        query_formula,
        query_nearest_with_mmr,
        query_nearest_with_mmr_default,
        grpc.Query(dbsf=grpc.Dbsf(weights=[0.5, 2.0])),
        grpc.Query(dbsf=grpc.Dbsf()),
        query_rrf,
        query_rrf_default,
        query_rrf_explicit_none,
        query_relevance_feedback,
        query_text,
        query_text_bm25,
        query_text_bm25_default,
    ],
    "TextQuery": [text_query, text_query_bm25, text_query_bm25_default],
    "Bm25Params": [bm25_params, bm25_params_k, bm25_params_default],
    "FacetValueHit": [facet_string_hit, facet_integer_hit, facet_bool_hit],
    "PrefetchQuery": [deep_prefetch_query, prefetch_query, prefetch_full_query, prefetch_many],
    "HealthCheckReply": [health_check_reply],
    "SearchMatrixPairs": [search_matrix_pairs],
    "SearchMatrixOffsets": [search_matrix_offsets],
    "StrictModeConfig": [strict_mode_config, strict_mode_config_empty],
    "UpdateQueueInfo": [update_queue_info, update_queue_info_deferred],
    "UpdateResult": [
        update_result,
        update_result_completed,
        update_result_wait_timeout,
        update_result_no_operation_id,
    ],
    "UpdateMode": [update_mode_upsert, update_mode_insert_only, update_mode_update_only],
    "ReplicaState": [
        replica_state_active,
        replica_state_dead,
        replica_state_partial,
        replica_state_initializing,
        replica_state_listener,
        replica_state_partial_snapshot,
        replica_state_recovery,
        replica_state_resharding,
        replica_state_resharding_scale_down,
        replica_state_active_read,
        replica_state_manual_recovery,
    ],
    "ClusterOperations": [  # general cluster operations to test RestToGrpc
        move_shard,
        move_shard_snapshot,
        move_shard_stream_records,
        move_shard_wal_delta,
        move_shard_resharding_stream_records,
        replicate_shard,
        replicate_shard_transfer_method,
        abort_shard_transfer,
        restart_transfer,
        restart_transfer_transfer_method,
        replicate_points,
        replicate_points_filter,
        replica,
        create_shard_key,
        create_shard_key_filled,
        delete_shard_key,
    ],
    "MoveShard": [
        move_shard,
        move_shard_snapshot,
        move_shard_stream_records,
        move_shard_wal_delta,
        move_shard_resharding_stream_records,
    ],
    "ReplicateShard": [replicate_shard, replicate_shard_transfer_method],
    "AbortShardTransfer": [abort_shard_transfer],
    "RestartTransfer": [restart_transfer, restart_transfer_transfer_method],
    "ReplicatePoints": [replicate_points, replicate_points_filter],
    "Replica": [replica],
    "CreateShardKey": [create_shard_key, create_shard_key_filled],
    "DeleteShardKey": [delete_shard_key],
    "ReshardingDirection": [resharding_down, resharding_up],
    "ReshardingInfo": [resharding_info_no_shard_key, resharding_info],
    "ShardTransferInfo": [shard_transfer_info, shard_transfer_info_no_to_shard_id],
    "RemoteShardInfo": [remote_shard_info, remote_shard_info_no_shard_key],
    "LocalShardInfo": [local_shard_info, local_shard_info_no_shard_key],
    "ShardHistory": [shard_history],
    "ShardGeneration": [shard_generation],
    "CollectionClusterInfo": [collection_cluster_info],
    "RescoringStrategy": [grpc.RescoringAuto, grpc.RescoringBySegment, grpc.RescoringByShard],
    "IndexingAlgorithm": [grpc.IndexingAlgorithmAuto, grpc.IndexingAlgorithmHnsw],
    "IndexingEffort": [
        grpc.IndexingEffortLow,
        grpc.IndexingEffortMedium,
        grpc.IndexingEffortHigh,
        grpc.IndexingEffortXHigh,
    ],
}


def get_grpc_fixture(model_name: str) -> list[Message]:
    if model_name not in fixtures:
        raise RuntimeError(f"Model {model_name} not found in fixtures")
    return fixtures[model_name]
