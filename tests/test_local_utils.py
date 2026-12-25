import pytest

from qdrant_client.local.utils import normalize_point_id


def test_normalize_point_id_rejects_bool():
    assert normalize_point_id(1, validate=True) == 1
    assert normalize_point_id(0, validate=True) == 0
    for bad in (True, False):
        with pytest.raises(TypeError, match="bool"):
            normalize_point_id(bad, validate=True)
        with pytest.raises(TypeError, match="bool"):
            normalize_point_id(bad, validate=False)
