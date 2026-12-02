"""Steer a model (v0.4.9 P1 and on), offline: the `pairs` view, drawn from /pairs."""

from __future__ import annotations

import html

import pytest
from starlette.testclient import TestClient

from clarity_chat import web
from clarity_chat.session import Session
from tests.fakes import FakeBackend
from tests.test_web import AUTH, ORIGIN, PORT, SAME, SECRET


@pytest.fixture
def page(fetched_root, tiny_tokenizer):
    backend = FakeBackend([" Hello!"], tokenizer=tiny_tokenizer)
    session = Session(fetched_root, backend=backend, tokenizer_loader=lambda r, v: tiny_tokenizer)
    with TestClient(web.make_app(session, SECRET.encode(), port=PORT), base_url=ORIGIN) as client:
        yield client, fetched_root


def pairs_view(client, **params) -> str:
    response = client.get("/view/pairs", params=params, headers={**AUTH, **SAME})
    assert response.status_code == 200, response.text
    return html.unescape(response.text)


def test_the_view_is_headed_steer_a_model_with_no_chat_open(page):
    client, _ = page
    assert "Steer a model" in pairs_view(client)
