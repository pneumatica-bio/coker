import numpy as np
import pytest

from coker import VectorSpace, function


DIAGONAL = np.diag([1.0, 2.0, 3.0])
VALUES = np.array([0.25, -0.5])


@pytest.mark.parametrize(
    ("implementation", "values", "expected"),
    [
        pytest.param(
            lambda x: DIAGONAL @ x,
            [4.0, -2.0, 0.5],
            [4.0, -4.0, 1.5],
            id="diagonal",
        ),
        pytest.param(
            lambda x: DIAGONAL @ x + np.array([4.0, 5.0, 6.0]),
            [4.0, -2.0, 0.5],
            [8.0, 1.0, 7.5],
            id="affine-diagonal",
        ),
        pytest.param(lambda x: (x * x) * x, [2.0, -3.0, 0.5], [8.0, -27.0, 0.125], id="cubic"),
        pytest.param(lambda x: 3.0 / x, [1.0, 2.0], [3.0, 1.5], id="left-literal-division"),
        pytest.param(
            lambda x: np.arctan2(x, np.full(2, 2.0)),
            VALUES,
            np.arctan2(VALUES, 2.0),
            id="right-literal-generic",
        ),
        pytest.param(lambda x: np.sin(x), VALUES, np.sin(VALUES), id="unary-generic"),
        pytest.param(
            lambda x: np.sin(x) * x + 2.0,
            VALUES,
            np.sin(VALUES) * VALUES + 2.0,
            id="generic-then-bilinear",
        ),
        pytest.param(
            lambda x: np.sin(x * x),
            VALUES,
            np.sin(VALUES * VALUES),
            id="bilinear-then-generic",
        ),
    ],
)
def test_canonical_layers_execute_analytic_result(coker_backend, implementation, values, expected):
    model = function([VectorSpace("x", len(values))], implementation, backend="coker")
    np.testing.assert_allclose(
        coker_backend.lower(model)(np.asarray(values)), expected, rtol=1e-5, atol=1e-8
    )
