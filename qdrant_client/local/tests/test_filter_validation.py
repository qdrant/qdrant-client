import pytest

from qdrant_client.http import models
from qdrant_client.local.payload_filters import validate_filter


def test_validate_filter_rejects_boolean_slice_and_min_count() -> None:
    bad_slice = models.SliceCondition.model_construct(
        slice=models.Slice.model_construct(total=True, index=False)
    )
    with pytest.raises(ValueError, match="Slice total"):
        validate_filter(models.Filter(must=[bad_slice]))

    bad_min_should = models.MinShould.model_construct(conditions=[], min_count=True)
    with pytest.raises(ValueError, match="min_count"):
        validate_filter(models.Filter(min_should=bad_min_should))
