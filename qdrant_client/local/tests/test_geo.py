import pytest

from qdrant_client.local.geo import geo_distance, in_ring


def test_in_ring_empty_ring_returns_false() -> None:
    assert in_ring((0.0, 0.0), [], ignore_boundary=True) is False
    assert in_ring((0.0, 0.0), [], ignore_boundary=False) is False


def test_geo_distance_antipodal_and_same_point() -> None:
    assert geo_distance(0.0, 0.0, 0.0, 0.0) == 0.0
    antipodal = geo_distance(0.0, 90.0, 180.0, -90.0)
    assert antipodal == pytest.approx(20_015_114.4, rel=1e-4)
