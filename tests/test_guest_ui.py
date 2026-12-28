"""Exercise actual Streamlit reruns against the local FastAPI app, without network calls."""

import json
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from conftest import FakeAnalyzer, FakeCompletion
from eval.run import build_plan
from weather_risk.api.main import create_app
from weather_risk.db import Database
from weather_risk.settings import Settings


def test_guest_entry_and_exit(monkeypatch):
    ui = Path(__file__).resolve().parents[1] / "ui"
    monkeypatch.syspath_prepend(str(ui))
    settings = Settings(_env_file=None, guest_mode=True, scheduler_enabled=False, demo_admin_email="",
                        jwt_secret_file=None)
    plan = build_plan({"intent": "compare", "hubs": ["miami", "houston"], "hazards": ["hurricane", "flood"]})
    explanation = json.dumps({"summary": "Houston has greater flood exposure.", "reasoning": ["Flood drives the gap."],
                              "suggested_follow_ups": ["What about Miami?"]})
    model = FakeCompletion(plan.model_dump_json(), explanation)
    app = create_app(settings, db=Database("sqlite+aiosqlite:///:memory:"),
                     analyzer=FakeAnalyzer(), completion=model)
    with TestClient(app) as client:
        def relay(method, url, headers, timeout, **kwargs):
            return client.request(method, httpx.URL(url).path, headers=headers, **kwargs)

        monkeypatch.setattr(httpx, "request", relay)
        at = AppTest.from_file(str(ui / "streamlit_app.py"), default_timeout=12).run()
        assert not at.exception
        next(b for b in at.button if b.label == "Try it as a guest").click().run()
        assert not at.exception
        assert at.session_state["role"] == "guest"
        assert "alerts" not in at.session_state["pages"]
        assert at.chat_input
        assert not any(btn.label == "Log in" for btn in at.button)
        at.switch_page("app_pages/chat.py").run()
        at.pills(key="suggestion").select(":material/flood: Miami vs Houston").run()
        assert not at.exception
        answer = at.session_state["messages"][-1]["answer"]
        assert answer["intent"] == "compare" and len(answer["table"]) == 2
        assert answer["meta"]["explanation_source"] == "llm"
        assert answer["suggested_follow_ups"] == ["What about Miami?"]
        assert len(model.calls) == 2
        assert at.session_state["remaining"] == 9
        at.run()
        assert at.session_state["remaining"] == 9
        assert len(model.calls) == 2
        next(b for b in at.button if b.label == "New chat").click().run()
        assert not at.session_state["messages"]
        assert at.session_state["conversation_id"] is None
        next(b for b in at.button if b.label == "Exit guest mode").click().run()
        assert not at.exception
        assert "token" not in at.session_state
        assert any(btn.label == "Log in" for btn in at.button)
