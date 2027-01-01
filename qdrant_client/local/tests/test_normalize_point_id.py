import pytest

from qdrant_client.local.utils import normalize_point_id


@pytest.mark.parametrize("bad_id", [True, False])
def test_normalize_point_id_rejects_booleans(bad_id: bool) -> None:
    with pytest.raises(TypeError, match="Incompatible point id type"):
        normalize_point_id(bad_id, validate=True)
