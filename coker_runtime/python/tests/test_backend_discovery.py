from coker import Scalar, function


def test_registered_backend_lowers_and_executes_through_consumer_lookup(coker_backend):
    model = function([Scalar("x")], lambda x: x + 1.0, backend="coker")
    lowered = coker_backend.lower(model)
    assert lowered.execute([2.0]) == (3.0,)
    assert lowered(2.0) == 3.0
