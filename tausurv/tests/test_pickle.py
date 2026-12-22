from __future__ import annotations

import copy
import pickle
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tausurv.core import (
    LogRankSurvivalForest,
    LogRankSurvivalTree,
    fit_gradient_forest,
    fit_log_rank_forest,
    fit_log_rank_tree,
)
from tausurv.trees.random_survival_forest import RandomSurvivalForest
from tausurv.trees.survival_tree import SurvivalTree

Data = tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint8]]
Duplicate = Callable[[Any], Any]

TIMES = np.linspace(0.1, 5.0, 8)


@pytest.fixture
def data() -> Data:
    rng = np.random.default_rng(0)
    X = np.asfortranarray(rng.normal(size=(200, 4)))
    event_time = rng.exponential(np.where(X[:, 0] > 0, 1.0, 5.0))
    event_indicator = (rng.random(200) < 0.7).astype(np.uint8)
    return X, event_time, event_indicator


@pytest.fixture(params=range(pickle.HIGHEST_PROTOCOL + 1))
def round_trip(request: pytest.FixtureRequest) -> Duplicate:
    return lambda model: pickle.loads(pickle.dumps(model, protocol=request.param))


def test_pickled_core_tree_predicts_the_same(data: Data, round_trip: Duplicate) -> None:
    X, _, _ = data
    tree = fit_log_rank_tree(*data, seed=0)

    restored = round_trip(tree)

    np.testing.assert_array_equal(
        restored.predict_cumulative_hazard(X, TIMES),
        tree.predict_cumulative_hazard(X, TIMES),
    )


def test_pickled_core_forest_predicts_the_same(
    data: Data, round_trip: Duplicate
) -> None:
    X, _, _ = data
    forest = fit_log_rank_forest(*data, n_trees=10, seed=0)

    restored = round_trip(forest)

    np.testing.assert_array_equal(
        restored.predict_cumulative_hazard(X, TIMES),
        forest.predict_cumulative_hazard(X, TIMES),
    )
    np.testing.assert_array_equal(restored.forest_weights(X), forest.forest_weights(X))


def test_pickled_gradient_forest_gives_the_same_weights(
    data: Data, round_trip: Duplicate
) -> None:
    X, event_time, _ = data
    forest = fit_gradient_forest(X, event_time, n_trees=10, seed=0)

    restored = round_trip(forest)

    np.testing.assert_array_equal(restored.forest_weights(X), forest.forest_weights(X))


@pytest.mark.parametrize(
    "model",
    [SurvivalTree(seed=0), RandomSurvivalForest(n_estimators=10, seed=0)],
    ids=["tree", "forest"],
)
@pytest.mark.parametrize(
    "duplicate",
    [lambda model: pickle.loads(pickle.dumps(model)), copy.deepcopy],
    ids=["pickle", "deepcopy"],
)
def test_duplicated_model_predicts_the_same(
    data: Data, model: SurvivalTree | RandomSurvivalForest, duplicate: Duplicate
) -> None:
    X, _, _ = data
    model.fit(*data)

    restored = duplicate(model)

    np.testing.assert_array_equal(restored.times_, model.times_)
    np.testing.assert_array_equal(
        restored.predict_survival_function(X), model.predict_survival_function(X)
    )


@pytest.mark.parametrize(
    ("state", "message"),
    [
        (b"", "empty"),
        (b"\xff", "format version 255"),
        (b"\x01", "corrupted"),
    ],
)
def test_unreadable_state_is_rejected(state: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        LogRankSurvivalTree(state)


# One tree splitting x <= 0.5 with three uncensored subjects per leaf, event times
# 1, 2, 3 and 7, 8, 9. If this test fails, the fields of the fitted model changed:
# raise FORMAT_VERSION in the Rust bindings and record new bytes.
FOREST_STATE_V1 = bytes.fromhex(
    "010103010001010000000000000000e03f00010203000000000000f03f00000000000000"
    "40000000000000084003555555555555d53faaaaaaaaaaaaea3f555555555555fd3f0000"
    "00000000000000030000000000001c400000000000002040000000000000224003555555"
    "555555d53faaaaaaaaaaaaea3f555555555555fd3f000000000000000000020101010106"
    "0600000001010101020303"
)


def test_stored_state_still_loads_with_the_same_values() -> None:
    forest = LogRankSurvivalForest(FOREST_STATE_V1)
    X = np.asfortranarray([[0.0], [1.0]])

    np.testing.assert_allclose(
        forest.predict_cumulative_hazard(X, np.array([2.0, 8.0])),
        [[1 / 3 + 1 / 2, 1 / 3 + 1 / 2 + 1], [0.0, 1 / 3 + 1 / 2]],
    )
    np.testing.assert_allclose(
        forest.forest_weights(X),
        [[1 / 3, 1 / 3, 1 / 3, 0, 0, 0], [0, 0, 0, 1 / 3, 1 / 3, 1 / 3]],
    )
