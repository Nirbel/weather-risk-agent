"""Weather Risk Intelligence Agent — Streamlit UI (talks to the FastAPI backend over HTTP).

    uv run python scripts/run.py        (starts API + UI together)
"""

import streamlit as st

import api_client

st.set_page_config(page_title="Weather risk agent", page_icon=":material/thunderstorm:", layout="wide")
st.session_state.setdefault("messages", [])
st.session_state.setdefault("conversation_id", None)


def _start_session(response) -> None:
    if response is None:
        return
    if response.status_code in (200, 201):
        body = response.json()
        st.session_state.update(token=body["token"], email=body.get("email"), role=body["role"],
                                messages=[], conversation_id=None, open_chat=body["role"] == "guest")
        st.rerun()
    detail = response.json().get("detail", response.text)
    st.error(detail if isinstance(detail, str) else "Check the email and password.", icon=":material/block:")


def login_page() -> None:
    domain = health.get("signup_domain", "example.co.il")
    with st.container(horizontal_alignment="center"), st.container(width=514):
        st.title("Weather risk agent", anchor=False)
        st.write("Compare weather risks across 10 U.S. logistics hubs and explore how each score is calculated.")
        if expired:
            st.info("Your session expired. Start a new session to continue.")
        if health.get("guest_mode"):
            with st.container(border=True):
                if st.button("Try it as a guest", type="primary", icon=":material/chat:", width="stretch"):
                    enter_guest()
                st.caption(f"Ask up to {health['guest_daily_limit']} questions a day in English or Hebrew. "
                           "Guest chats are temporary.")
        account_form(domain)


def account_form(domain: str) -> None:
    with st.container():
        log_in, sign_up = st.tabs(["Log in", "Sign up"])
        with log_in, st.form("login"):
            email = st.text_input("Email", placeholder=f"you@{domain}")
            password = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", icon=":material/login:", width="stretch") and email and password:
                _start_session(api_client.request("POST", "/auth/login", json={"email": email, "password": password}))
        with sign_up, st.form("signup"):
            st.caption(f"Open to @{domain} addresses. New accounts get the analyst role.")
            email = st.text_input("Work email", placeholder=f"you@{domain}", key="signup_email")
            password = st.text_input("Password", type="password", key="signup_password",
                                     help="At least 8 characters.")
            if st.form_submit_button("Create account", icon=":material/person_add:", type="primary") \
                    and email and password:
                _start_session(api_client.request("POST", "/auth/signup",
                                                  json={"email": email, "password": password}))


def enter_guest() -> None:
    _start_session(api_client.request("POST", "/auth/guest"))


if not api_client.token():
    # Resolve /chat on the very first visit, before Streamlit can redirect to "Page not found".
    response = api_client.request("GET", "/health")
    health = response.json() if response is not None and response.is_success else {}
    expired = st.session_state.pop("session_expired", False)
    landing = st.Page(login_page, title="Log in", default=True)
    direct = st.Page(enter_guest, title="Chat", url_path="chat")
    page = st.navigation([landing, direct], position="hidden")
    if page.url_path == "chat" and health.get("guest_mode") and not expired:
        enter_guest()
    login_page()
    st.stop()

home = st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True)
chat = st.Page("app_pages/chat.py", title="Chat", icon=":material/chat:")
analytics = st.Page("app_pages/analytics.py", title="Analytics", icon=":material/bar_chart:")
scoring = st.Page("app_pages/scoring.py", title="How scoring works", icon=":material/calculate:")
guest = st.session_state.role == "guest"
pages = {"home": home, "chat": chat, "analytics": analytics, "scoring": scoring}
if not guest:
    pages["alerts"] = st.Page("app_pages/alerts.py", title="Alerts", icon=":material/notifications:")
st.session_state.pages = pages
page = st.navigation(list(pages.values()), position="top")
if st.session_state.pop("open_chat", False) and page.url_path != chat.url_path:
    st.switch_page(chat)


def leave() -> None:
    st.session_state.clear()
    st.switch_page(home)


with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
    if guest:
        st.badge("Guest", icon=":material/person_outline:")
        if (remaining := st.session_state.get("remaining")) is not None:
            st.caption(f"{remaining} question{'s' if remaining != 1 else ''} left today")
        if st.button("Exit guest mode", icon=":material/logout:", type="tertiary"):
            leave()
    else:
        with st.popover(st.session_state.email, icon=":material/account_circle:", type="tertiary"):
            st.caption(f"Role: {st.session_state.role}")
            if st.button("Log out", icon=":material/logout:"):
                leave()

page.run()
