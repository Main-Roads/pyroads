import pyroads


def test_backend_is_rust():
    assert pyroads.backend() == "rust"
    assert pyroads.__backend__ == "rust"
