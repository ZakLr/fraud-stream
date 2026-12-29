import pytest

from fraudstream.pipeline import build_frame, fit
from fraudstream.config import V1_SPLIT
from fraudstream.simulate import simulate


@pytest.fixture(scope="session")
def records():
    return simulate(n_customers=200, days=120)


@pytest.fixture(scope="session")
def frame(records):
    return build_frame(records)


@pytest.fixture(scope="session")
def champion(frame):
    return fit(frame, V1_SPLIT, "v1-test")
