"""API routes and auth with a fake Analyzer and a fake LLM (no network, no keys)."""

import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import respx
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from conftest import SYNTHETIC_SCORES, FakeAnalyzer, FakeCompletion
from eval.run import build_plan, load_cases
from weather_risk.api.auth import User, issue_token
from weather_risk.api.main import create_app
from weather_risk.db import Database
from weather_risk.examples import SUGGESTIONS
from weather_risk.settings import Settings

HOOK = "https://hooks.example.com/weather"
SETTINGS = Settings(jwt_secret="test-secret-that-is-at-least-32-bytes-long", groq_api_key="x",
                    scheduler_enabled=False, alert_threshold=5.0, alert_trigger_secret="cron-secret",
                    demo_admin_email="admin@example.co.il", demo_admin_password="12345678",
                    jwt_secret_file=None)
ADMIN = ("admin@example.co.il", "12345678")
ANA = ("ana@example.co.il", "ana-password-1")
BEN = ("ben@example.co.il", "ben-password-1")

PLAN = json.dumps({"intent": "rank", "hubs": None, "region": "midwest", "hazards": ["winter"], "metric": None,
                   "top_k": 3, "time_preset": None, "year": None, "start_date": None, "end_date": None,
                   "weight_overrides": None, "interpretation_notes": [], "clarification_question": None,
                   "out_of_scope_reason": None, "exclude_hubs": None})
EXPLANATION = json.dumps({"summary": "Minneapolis–St Paul ranks first (90).", "reasoning": ["Winter drives it."],
                          "suggested_follow_ups": []})


class FakeTranscription:
    def __init__(self, text: str = "Why is Dallas high?", error: Exception | None = None):
        self.text, self.error, self.calls = text, error, []

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(text=f"  {self.text} ")


async def public_dns(host: str, port: int) -> list[str]:
    return ["93.184.215.14"]  # offline: every webhook host resolves to a public address


@pytest.fixture
def make_client():
    def factory(*outcomes, settings=SETTINGS, transcription=None, analyzer=None):
        app = create_app(settings, db=Database("sqlite+aiosqlite:///:memory:"),
                         analyzer=analyzer or FakeAnalyzer(), completion=FakeCompletion(*outcomes),
                         transcription=transcription or FakeTranscription(), resolve=public_dns)
        return TestClient(app)
    return factory


def login(client, email, password):
    return client.post("/auth/login", json={"email": email, "password": password})


def bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def auth(client, user=ANA) -> dict:
    """Log in (signing up first if needed) and return the Authorization header."""
    response = login(client, *user)
    if response.status_code == 401 and user != ADMIN:
        response = client.post("/auth/signup", json={"email": user[0], "password": user[1]})
    assert response.status_code in (200, 201), response.text
    return bearer(response.json()["token"])


# -- auth: login -------------------------------------------------------------------

def test_demo_admin_can_log_in(make_client):
    with make_client() as client:
        body = login(client, *ADMIN).json()
    assert (body["email"], body["role"]) == ("admin@example.co.il", "admin") and body["token"]


def test_wrong_password_and_unknown_email_get_the_same_answer(make_client):
    with make_client() as client:
        wrong = login(client, "admin@example.co.il", "123456789")
        unknown = login(client, "nobody@example.co.il", "12345678")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["detail"] == unknown.json()["detail"] == "Invalid email or password."


def test_login_normalizes_the_email(make_client):
    with make_client() as client:
        assert login(client, "  ADMIN@Example.co.IL ", "12345678").status_code == 200


# -- auth: sign-up ------------------------------------------------------------------

def test_signup_creates_an_analyst_and_logs_in(make_client):
    with make_client() as client:
        response = client.post("/auth/signup", json={"email": " Ana@EXAMPLE.co.il ", "password": ANA[1]})
        assert response.status_code == 201
        assert (response.json()["email"], response.json()["role"]) == ("ana@example.co.il", "analyst")
        assert login(client, "ana@example.co.il", ANA[1]).json()["role"] == "analyst"
        assert login(client, "ana@example.co.il", "wrong-password").status_code == 401


@pytest.mark.parametrize("email", ["ana@example.co.il.attacker.com", "ana@gmail.com", "ana@sub.example.co.il",
                                   "ana@example.co.il@evil.com", "ana"])
def test_signup_is_only_for_the_configured_domain(make_client, email):
    with make_client() as client:
        response = client.post("/auth/signup", json={"email": email, "password": "long-enough-1"})
        assert response.status_code == 422
        assert login(client, email, "long-enough-1").status_code == 401  # nothing was created


def test_signup_cannot_create_or_take_over_an_admin(make_client):
    with make_client() as client:
        with_role = client.post("/auth/signup", json={"email": "eve@example.co.il", "password": "long-enough-1",
                                                      "role": "admin"})
        assert with_role.status_code == 422  # no "role" field: sign-up always creates an analyst
        assert login(client, "eve@example.co.il", "long-enough-1").status_code == 401
        takeover = client.post("/auth/signup", json={"email": "admin@example.co.il", "password": "attacker-pass"})
        assert takeover.status_code == 409
        assert login(client, *ADMIN).json()["role"] == "admin"  # the admin's password did not change
        eve = client.post("/auth/signup", json={"email": "eve@example.co.il", "password": "long-enough-1"}).json()
        assert eve["role"] == "analyst"
        assert client.post("/alerts/run", headers=bearer(eve["token"])).status_code == 403


def test_duplicate_signup_and_short_password_are_rejected(make_client):
    with make_client() as client:
        assert client.post("/auth/signup", json={"email": ANA[0], "password": ANA[1]}).status_code == 201
        assert client.post("/auth/signup", json={"email": ANA[0].upper(), "password": ANA[1]}).status_code == 409
        assert client.post("/auth/signup", json={"email": BEN[0], "password": "1234567"}).status_code == 422


def file_app(tmp_path, settings=SETTINGS):
    """An app that opens (and disposes) its own SQLite file, as in production."""
    url = f"sqlite+aiosqlite:///{tmp_path / 'app.db'}"
    return TestClient(create_app(settings.model_copy(update={"database_url": url}), analyzer=FakeAnalyzer(),
                                 completion=FakeCompletion(), resolve=public_dns))


def test_passwords_are_stored_hashed(tmp_path):
    with file_app(tmp_path) as client:
        client.post("/auth/signup", json={"email": ANA[0], "password": ANA[1]})
    with sqlite3.connect(tmp_path / "app.db") as conn:
        stored = dict(conn.execute("SELECT email, password_hash FROM users"))
    for email, password in (ADMIN, ANA):
        assert stored[email].startswith("scrypt$") and password not in stored[email]


def test_demo_admin_password_follows_the_setting(tmp_path):
    with file_app(tmp_path) as client:  # first start: created with 12345678
        assert login(client, *ADMIN).status_code == 200
    rotated = SETTINGS.model_copy(update={"demo_admin_password": "a-new-long-password"})
    with file_app(tmp_path, rotated) as client:  # restart with DEMO_ADMIN_PASSWORD changed
        assert login(client, *ADMIN).status_code == 401
        assert login(client, ADMIN[0], "a-new-long-password").json()["role"] == "admin"


# -- auth: tokens and protected routes -------------------------------------------------

PUBLIC = {"/auth/login", "/auth/signup", "/auth/guest", "/health", "/openapi.json", "/docs",
          "/docs/oauth2-redirect", "/redoc"}


GUEST_SETTINGS = SETTINGS.model_copy(update={"guest_mode": True, "guest_ui_secret": "trusted-ui"})


def guest(client, address="192.0.2.8"):
    response = client.post("/auth/guest", headers={"X-Guest-Ip": address, "X-Guest-UI": "trusted-ui"})
    assert response.status_code == 200
    assert response.json()["role"] == "guest"
    return bearer(response.json()["token"])


def test_guest_is_opt_in_and_can_be_disabled(make_client):
    with make_client(settings=GUEST_SETTINGS.model_copy()) as client:
        assert client.get("/health").json()["guest_mode"]
        headers = guest(client)
        client.app.state.settings.guest_mode = False
        assert client.post("/auth/guest").status_code == 404
        assert client.get("/hubs", headers=headers).status_code == 401
    with make_client() as client:
        assert not client.get("/health").json()["guest_mode"]
        assert client.post("/auth/guest").status_code == 404


def test_guest_permissions_are_explicit(make_client):
    analyzer = FakeAnalyzer()
    analyzer.yearly_indicators = AsyncMock(return_value={})
    with make_client(settings=GUEST_SETTINGS, analyzer=analyzer) as client:
        headers = guest(client)
        allowed = {"/hubs", "/scoring/config", "/analytics/exposure", "/analytics/yearly", "/analytics/hubs/{hub_id}"}
        for route in client.app.routes:
            if not isinstance(route, APIRoute) or route.path in PUBLIC:
                continue
            path = route.path.replace("{conversation_id}", "x").replace("{hub_id}", "dallas")
            for method in route.methods:
                if (method, path) == ("POST", "/chat"):
                    continue
                expected = 200 if method == "GET" and route.path in allowed else 403
                assert client.request(method, path, headers=headers).status_code == expected, path


def test_guest_chat_is_temporary_and_private(make_client):
    with make_client(PLAN, EXPLANATION, PLAN, EXPLANATION, PLAN, EXPLANATION, settings=GUEST_SETTINGS) as client:
        first, second = guest(client), guest(client)
        question = "Rank Midwest hubs for winter"
        reply = client.post("/chat", json={"message": question}, headers=first)
        assert reply.status_code == 200
        body = {"message": "Why?", "conversation_id": reply.json()["conversation_id"]}
        assert body["conversation_id"]
        assert client.post("/chat", json=body, headers=second).status_code == 404
        assert client.post("/chat", json=body, headers=first).status_code == 200
        assert question in str(client.app.state.agent.completion.calls[2]["messages"])
        assert client.post("/chat", json={"message": "New chat"}, headers=second).status_code == 200
        assert question not in str(client.app.state.agent.completion.calls[4]["messages"])
        assert client.get("/conversations", headers=auth(client)).json() == []


@pytest.mark.parametrize("question", SUGGESTIONS.values())
def test_suggestions_make_identical_model_calls_for_guests_and_accounts(make_client, question):
    turn = next(c["turns"][0] for c in load_cases() if c["turns"][0]["question"] == question)
    plan = build_plan(turn["expect_plan"]).model_dump_json()
    explanation = json.dumps({"summary": "Here are the results.", "reasoning": ["See the breakdown."],
                              "suggested_follow_ups": ["What drives the result?"]})
    with make_client(plan, explanation, plan, explanation, settings=GUEST_SETTINGS) as client:
        body = {"message": question}
        account_reply = client.post("/chat", json=body, headers=auth(client))
        guest_reply = client.post("/chat", json=body, headers=guest(client))
        assert account_reply.status_code == guest_reply.status_code == 200
        calls = client.app.state.agent.completion.calls
        assert len(calls) == 4
        assert calls[:2] == calls[2:]  # same planner and explainer inputs, models and schemas
        assert calls[2]["messages"][-1]["content"] == question
        assert guest_reply.json()["meta"]["explanation_source"] == "llm"
        assert guest_reply.json()["suggested_follow_ups"] == account_reply.json()["suggested_follow_ups"]
        assert guest_reply.headers["X-Guest-Remaining"] == "9"


def test_guest_limits_survive_new_sessions_and_do_not_affect_accounts(make_client):
    settings = GUEST_SETTINGS.model_copy(update={"guest_daily_per_visitor": 1, "guest_daily_total": 2})
    with make_client(PLAN, EXPLANATION, PLAN, EXPLANATION, PLAN, EXPLANATION, settings=settings) as client:
        def send(headers):
            return client.post("/chat", json={"message": "Rank the Midwest"}, headers=headers)

        assert send(guest(client)).headers["X-Guest-Remaining"] == "0"
        blocked = send(guest(client))
        assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) > 0
        assert send(guest(client, "192.0.2.9")).status_code == 200
        assert send(guest(client, "192.0.2.10")).status_code == 429
        assert send(auth(client)).status_code == 200


def test_only_trusted_ui_can_pass_a_guest_address(make_client):
    settings = GUEST_SETTINGS.model_copy(update={"guest_daily_per_visitor": 1})
    with make_client(PLAN, EXPLANATION, settings=settings) as client:
        for ip, status in [("192.0.2.3", 200), ("192.0.2.4", 429)]:
            response = client.post("/auth/guest", headers={"X-Guest-Ip": ip, "X-Guest-UI": "wrong"})
            result = client.post("/chat", headers=bearer(response.json()["token"]), json={"message": "Rank"})
            assert result.status_code == status


def test_guest_errors_do_not_expose_provider_details(make_client):
    with make_client(Exception("private provider info"), Exception("private provider info"),
                     settings=GUEST_SETTINGS) as client:
        response = client.post("/chat", headers=guest(client), json={"message": "Rank"})
        assert response.status_code == 503
        assert "private provider info" not in response.text


def test_every_business_endpoint_needs_a_token(make_client):
    with make_client() as client:
        routes = [r for r in client.app.routes if isinstance(r, APIRoute) and r.path not in PUBLIC]
        assert len(routes) >= 12
        for route in routes:
            path = route.path.replace("{conversation_id}", "x").replace("{hub_id}", "dallas")
            for method in route.methods:
                assert client.request(method, path).status_code == 401, f"{method} {path}"
                assert client.request(method, path, headers=bearer("not-a-token")).status_code == 401


def test_role_comes_from_the_database_not_the_token(make_client):
    with make_client() as client:
        auth(client, ANA)  # Ana exists as an analyst
        forged = issue_token(User(email=ANA[0], role="admin"), SETTINGS)  # validly signed, claims admin
        assert client.post("/alerts/run", headers=bearer(forged)).status_code == 403
        ghost = issue_token(User(email="ghost@example.co.il", role="admin"), SETTINGS)
        assert client.get("/hubs", headers=bearer(ghost)).status_code == 401  # no such account


# -- chat and conversation history ------------------------------------------------

def test_chat_returns_full_answer_contract(make_client):
    with make_client(PLAN, EXPLANATION) as client:
        answer = client.post("/chat", json={"message": "Midwest winter?"}, headers=auth(client)).json()
    assert answer["table"][0]["hub"] == "Minneapolis–St Paul"
    for key in ("assumptions", "sources", "time_windows"):
        assert answer[key], key
    assert answer["uncertainty"]["level"] in ("low", "medium", "high") and answer["conversation_id"]


def test_conversation_history_can_be_listed_and_reopened(make_client):
    with make_client(PLAN, EXPLANATION, PLAN, EXPLANATION) as client:
        headers = auth(client)
        first = client.post("/chat", json={"message": "Midwest winter?"}, headers=headers).json()
        client.post("/chat", json={"message": "again?", "conversation_id": first["conversation_id"]}, headers=headers)
        listed = client.get("/conversations", headers=headers).json()
        opened = client.get(f"/conversations/{first['conversation_id']}", headers=headers).json()
    assert [(c["title"], c["turns"]) for c in listed] == [("Midwest winter?", 2)]
    assert [t["user_text"] for t in opened["turns"]] == ["Midwest winter?", "again?"]
    assert opened["turns"][0]["answer"]["table"][0]["hub"] == "Minneapolis–St Paul"


def test_users_cannot_read_or_continue_another_users_conversation(make_client):
    with make_client(PLAN, EXPLANATION) as client:
        cid = client.post("/chat", json={"message": "Midwest winter?"}, headers=auth(client, ANA)).json()[
            "conversation_id"]
        ben, admin = auth(client, BEN), auth(client, ADMIN)
        for intruder in (ben, admin):  # even an admin only sees their own history
            assert client.get(f"/conversations/{cid}", headers=intruder).status_code == 404
            assert client.post("/chat", json={"message": "x", "conversation_id": cid},
                               headers=intruder).status_code == 404
            assert client.get("/conversations", headers=intruder).json() == []
        assert client.get("/conversations/does-not-exist", headers=ben).status_code == 404
        assert client.get(f"/conversations/{cid}", headers=auth(client, ANA)).status_code == 200


# -- analytics: same numbers as chat --------------------------------------------------

def test_analytics_exposure_matches_the_scoring(make_client):
    with make_client() as client:
        body = client.get("/analytics/exposure", headers=auth(client)).json()
    assert body["window"] == {"start": "2021-01-01", "end": "2025-12-31"}
    top = body["hubs"][0]
    assert top["hub"] == "Houston" and top["overall"] == pytest.approx(37.0)  # synthetic: (80+75+10+10+10)/5
    assert top["families"]["flood"]["score"] == 75


def test_analytics_never_scores_a_hub_with_incomplete_weather(make_client):
    with make_client(analyzer=FakeAnalyzer(incomplete={"houston"})) as client:
        hubs = {h["hub_id"]: h for h in client.get("/analytics/exposure", headers=auth(client)).json()["hubs"]}
    assert hubs["houston"]["overall"] is None and hubs["houston"]["weather_complete"] is False
    assert hubs["houston"]["families"]["flood"]["score"] is None  # flood uses observed weather
    assert hubs["dallas"]["overall"] == pytest.approx(36.0) and hubs["dallas"]["weather_complete"] is True


def test_analytics_hub_is_deterministic(make_client):
    with make_client() as client:  # FakeCompletion() has no outcomes: any LLM call would fail
        answer = client.get("/analytics/hubs/dallas", headers=auth(client)).json()
        assert client.get("/analytics/hubs/boston", headers=auth(client)).status_code == 404
    assert answer["meta"]["explanation_source"] == "template"
    assert answer["table"][0]["hazard"].startswith("Severe storm")


def test_health(make_client):
    with make_client() as client:
        body = client.get("/health").json()
    assert body["status"] == "ok" and body["hubs"] == 10 and body["llm_configured"]
    assert body["exposure_window"]["start"] == "2021-01-01"
    assert body["voice"] is True


# -- alerts (bonus): each user's own webhook ---------------------------------------------

def test_any_user_configures_their_own_webhook(make_client):
    with make_client() as client:
        ana, ben = auth(client, ANA), auth(client, BEN)
        assert client.get("/alerts/settings", headers=ana).json() == {
            "webhook_url": None, "enabled": False, "threshold": 5.0, "updated_at": None}
        bad = client.put("/alerts/settings", headers=ana, json={"webhook_url": "ftp://x", "enabled": True,
                                                                "threshold": 5})
        assert bad.status_code == 422
        saved = client.put("/alerts/settings", headers=ana,
                           json={"webhook_url": "https://hook.eu1.make.com/abc", "enabled": True,
                                 "threshold": 2.5}).json()
        assert (saved["webhook_url"], saved["enabled"], saved["threshold"]) == (
            "https://hook.eu1.make.com/abc", True, 2.5)
        assert client.get("/alerts/settings", headers=ben).json()["webhook_url"] is None  # Ben's are separate
        assert client.put("/alerts/settings", headers=ana, json={"webhook_url": None, "enabled": True,
                                                                 "threshold": 0}).status_code == 422


def test_alert_run_needs_admin_or_the_trigger_secret(make_client):
    with make_client() as client:
        assert client.post("/alerts/run", headers=auth(client)).status_code == 403
        assert client.post("/alerts/run", headers={"X-Alert-Secret": "wrong"}).status_code == 401
        assert client.post("/alerts/run", headers={"X-Alert-Secret": "cron-secret"}).status_code == 200
        assert client.post("/alerts/run", headers=auth(client, ADMIN)).status_code == 200


def test_score_change_reaches_the_users_webhook_and_feed(make_client, monkeypatch):
    with respx.mock(assert_all_called=False) as router, make_client() as client:
        hook = router.post(HOOK).respond(200)
        ana, admin = auth(client, ANA), auth(client, ADMIN)
        client.put("/alerts/settings", headers=ana, json={"webhook_url": HOOK, "enabled": True, "threshold": 5})
        client.post("/alerts/run", headers=admin)  # Ana's baseline
        # Miami winter 10 → 60: overall (85+60+10+10+10)/5 = 35.0 → (85+60+60+10+10)/5 = 45.0
        monkeypatch.setitem(SYNTHETIC_SCORES, "miami", {"hurricane": 85, "flood": 60, "winter": 60})
        result = client.post("/alerts/run", headers=admin).json()
        feed = client.get("/alerts", headers=ana).json()
        admin_feed = client.get("/alerts", headers=admin).json()
    assert [(u["user"], u["changes"], u["delivery"]) for u in result["users"]] == [("ana@example.co.il", 1, "sent")]
    assert hook.call_count == 1
    assert [(a["hub"], a["old_score"], a["new_score"], a["delta"]) for a in feed["alerts"]] == [
        ("Miami", 35.0, 45.0, 10.0)]
    assert feed["last_check"] and feed["delivering"] and admin_feed["alerts"] == []


def test_test_webhook_uses_the_users_saved_url(make_client):
    with respx.mock() as router, make_client() as client:
        hook = router.post(HOOK).respond(500)
        ana = auth(client)
        assert client.post("/alerts/test", headers=ana).json() == {"ok": False, "delivery": "no webhook URL set"}
        client.put("/alerts/settings", headers=ana, json={"webhook_url": HOOK, "enabled": False, "threshold": 5})
        body = client.post("/alerts/test", headers=ana).json()
    assert body == {"ok": False, "delivery": "failed: HTTP 500"} and hook.call_count == 1


# -- voice (bonus) ---------------------------------------------------------------------

def test_transcribe_returns_text(make_client):
    fake = FakeTranscription()
    with make_client(transcription=fake) as client:
        response = client.post("/transcribe", headers=auth(client),
                               files={"audio": ("question.wav", b"RIFF....WAVE", "audio/wav")})
    assert response.json() == {"text": "Why is Dallas high?"}
    assert fake.calls[0]["model"] == SETTINGS.transcribe_model and fake.calls[0]["file"][0] == "question.wav"


def test_transcribe_errors_are_clear(make_client):
    with make_client(transcription=FakeTranscription(error=RuntimeError("boom"))) as client:
        headers = auth(client)
        assert client.post("/transcribe", headers=headers,
                           files={"audio": ("q.wav", b"", "audio/wav")}).status_code == 400
        failed = client.post("/transcribe", headers=headers, files={"audio": ("q.wav", b"abc", "audio/wav")})
    assert failed.status_code == 502 and "RuntimeError" in failed.json()["detail"]
    no_key = SETTINGS.model_copy(update={"groq_api_key": None})
    with make_client(settings=no_key) as client:
        assert client.get("/health").json()["voice"] is False
        assert client.post("/transcribe", headers=auth(client),
                           files={"audio": ("q.wav", b"abc", "audio/wav")}).status_code == 503


# -- clean checkout and startup ------------------------------------------------------------

def test_app_starts_on_a_clean_checkout(tmp_path):
    """The default SQLite path's directory does not exist on a fresh clone; startup must create it."""
    path = tmp_path / "clone" / "data" / "app.db"
    settings = SETTINGS.model_copy(update={"database_url": f"sqlite+aiosqlite:///{path}"})
    with TestClient(create_app(settings, analyzer=FakeAnalyzer())) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert login(client, *ADMIN).status_code == 200  # demo admin seeded on first start
    assert path.is_file()


@pytest.mark.filterwarnings("ignore:The HMAC key is")  # the test forges with a weak key on purpose
def test_weak_jwt_secret_is_replaced_with_a_random_one(make_client):
    with make_client(settings=SETTINGS.model_copy(update={"jwt_secret": "change-me"})) as client:
        token = login(client, *ADMIN).json()["token"]
        assert client.app.state.settings.jwt_secret != "change-me"
        weak = issue_token(User(email=ADMIN[0], role="admin"), SETTINGS.model_copy(update={"jwt_secret": "change-me"}))
        assert client.get("/hubs", headers=bearer(weak)).status_code == 401  # can't forge with the weak secret
        assert client.get("/hubs", headers=bearer(token)).status_code == 200


def test_generated_jwt_secret_is_persisted_across_restarts(tmp_path):
    """Without JWT_SECRET the generated secret is saved, so a restart does not log everyone out."""
    secret_file = tmp_path / "data" / ".jwt_secret"
    settings = SETTINGS.model_copy(update={"jwt_secret": None, "jwt_secret_file": secret_file})
    with TestClient(create_app(settings, analyzer=FakeAnalyzer(), db=Database("sqlite+aiosqlite:///:memory:"))) as c:
        first = c.app.state.settings.jwt_secret
    assert secret_file.read_text().strip() == first and len(first.encode()) >= 32
    with TestClient(create_app(settings, analyzer=FakeAnalyzer(), db=Database("sqlite+aiosqlite:///:memory:"))) as c:
        assert c.app.state.settings.jwt_secret == first


def test_concurrent_starts_share_one_generated_secret(tmp_path):
    """Several API processes on one machine must sign tokens with the same saved secret."""
    from concurrent.futures import ThreadPoolExecutor

    from weather_risk.api.auth import generated_jwt_secret
    path = tmp_path / "data" / ".jwt_secret"
    with ThreadPoolExecutor(8) as pool:
        secrets_seen = set(pool.map(lambda _: generated_jwt_secret(path), range(16)))
    assert secrets_seen == {path.read_text().strip()}
    assert path.stat().st_mode & 0o777 == 0o600


def test_signup_domain_is_configurable(make_client):
    settings = SETTINGS.model_copy(update={"signup_domain": "@My-Home.dev"})
    with make_client(settings=settings) as client:
        assert client.get("/health").json()["signup_domain"] == "my-home.dev"
        assert client.post("/auth/signup", json={"email": "me@my-home.dev", "password": "long-enough-1"}).status_code == 201
        refused = client.post("/auth/signup", json={"email": "ana@example.co.il", "password": "long-enough-1"})
        assert refused.status_code == 422 and "@my-home.dev" in refused.json()["detail"]


def test_chat_status_code_reflects_an_llm_outage(make_client):
    """Bug 08: monitoring sees 503 when every provider is down; the body is still an AgentAnswer."""
    with make_client(*[RuntimeError("503 Service Unavailable")] * 6) as client:
        token = login(client, *ADMIN).json()["token"]
        response = client.post("/chat", json={"message": "Rank all hubs"}, headers=bearer(token))
    assert response.status_code == 503 and response.headers["retry-after"]
    assert response.json()["intent"] == "error"


def test_chat_returns_422_for_a_plan_that_fails_validation_twice(make_client):
    with make_client("not json", "still not json") as client:
        token = login(client, *ADMIN).json()["token"]
        response = client.post("/chat", json={"message": "???"}, headers=bearer(token))
    assert response.status_code == 422 and response.json()["intent"] == "error"


def test_scoring_config_is_served_from_the_yaml(make_client):
    """The 'How scoring works' page reads the live config, so it can't drift from config/scoring.yaml."""
    with make_client() as client:
        assert client.get("/scoring/config").status_code == 401
        token = login(client, *ADMIN).json()["token"]
        body = client.get("/scoring/config", headers=bearer(token)).json()
    winter = body["families"]["winter"]
    assert winter["lens_weights"] == {"observed": 0.75, "modeled": 0.25}
    assert winter["observed"][0] == {"id": "snow_days", "label": "Days with snowfall ≥ 2.5 cm (1 in)",
                                     "variable": "snowfall_cm", "op": "ge", "threshold": 2.5, "full_score_at": 15}
    assert body["family_weights"] == {"winter": 1, "hurricane": 1, "flood": 1, "severe_storm": 1, "heat": 1}
    assert body["coverage"] == {"min_pct": 99, "max_gap_days": 3}
    assert body["robustness_scenarios"] == 2 * (5 + 2)  # each family and lens weight, up and down


# -- behind a reverse proxy that serves the API under a path prefix (e.g. /api) -------------

def test_docs_work_behind_a_path_prefix_proxy():
    # The proxy forwards /api/* to the backend with the prefix stripped. Without root_path the docs page
    # asks the browser for "/openapi.json", which on the public domain is the UI, not the spec.
    settings = SETTINGS.model_copy(update={"root_path": "/api"})
    app = create_app(settings, db=Database("sqlite+aiosqlite:///:memory:"), analyzer=FakeAnalyzer(),
                     completion=FakeCompletion(), resolve=public_dns)
    with TestClient(app) as client:
        docs = client.get("/docs").text
        spec = client.get("/openapi.json").json()
        assert client.get("/health").status_code == 200  # prefix already stripped by the proxy
    assert "url: '/api/openapi.json'" in docs
    assert spec["openapi"].startswith("3.") and spec["servers"] == [{"url": "/api"}]  # "Try it out" → /api/…


def test_no_prefix_by_default(make_client):
    with make_client() as client:
        assert "url: '/openapi.json'" in client.get("/docs").text
