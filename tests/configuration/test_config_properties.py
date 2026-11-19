import requests

from configuration.service import ServiceConfig


def test_http_session_is_built_lazily_and_cached():
    config = ServiceConfig()

    assert config._http_session is None

    first  = config.http_session
    second = config.http_session

    assert isinstance(first, requests.Session)
    assert first is second
    assert first.headers["Content-Type"] == "application/json"


def test_http_session_mounts_pooled_adapters():
    config  = ServiceConfig()
    session = config.http_session

    assert session.get_adapter("http://localhost") is not None
    assert session.get_adapter("https://localhost") is not None
