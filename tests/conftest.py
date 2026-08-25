import pytest

from kvbridge import build_stub_models


@pytest.fixture(scope="session")
def tiny_models():
    return build_stub_models(seed=0)
