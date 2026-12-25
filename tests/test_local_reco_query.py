import numpy as np
import pytest

from qdrant_client.http import models
from qdrant_client.local.distances import RecoQuery


def test_reco_query_mismatched_vector_lengths():
    rq = RecoQuery(
        positive=[[1.0, 2.0], [1.0]],
        negative=[[0.5, 0.5, 0.5], [0.1]],
        strategy=models.RecommendStrategy.BEST_SCORE,
    )
    assert len(rq.positive) == 2
    assert len(rq.negative) == 2


def test_reco_query_rejects_nan_in_variable_length_vectors():
    with pytest.raises(ValueError, match="Positive vectors must not contain NaN"):
        RecoQuery(
            positive=[[1.0, 2.0], [np.nan]],
            strategy=models.RecommendStrategy.AVERAGE_VECTOR,
        )
    with pytest.raises(ValueError, match="Negative vectors must not contain NaN"):
        RecoQuery(
            negative=[[np.nan, 2.0], [1.0]],
            strategy=models.RecommendStrategy.AVERAGE_VECTOR,
        )
