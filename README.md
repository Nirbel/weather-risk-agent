# Weather Risk Intelligence Agent

A chat agent that ranks, compares and explains how exposed 10 US logistics hubs are to weather disruption,
so analysts can choose which hubs to invest in.

- **Numbers come from code, not the LLM.** The LLM turns a question into a schema-validated query plan and
  explains the computed result. A grounding check rejects any number or ranking claim it gets wrong.
- **Every answer states** its assumptions, uncertainty, data sources and time window.
- **Real public data, fetched on demand:** Open-Meteo ERA5 daily weather (previous 5 completed years) and
  the FEMA National Risk Index. Incomplete data is never ranked as if it were complete.
- **Ask in English or Hebrew.** A Hebrew question gets a Hebrew answer. You can also ask by voice.
- **Score-change alerts** to your own webhook (Slack, n8n, Zapier or any JSON endpoint).
- **A transparent score:** the *How scoring works* page shows every formula, threshold and weight, with a
  worked example for any hub.

**Live demo:** [Open the guest chat](https://weather-risk.duckdns.org/chat)

**Docs:** [Architecture](docs/ARCHITECTURE.md) (components, repo structure, storage) ·
[Design decisions](docs/DECISIONS.md) (why each choice was made) ·
[Build log](docs/AI_SESSION.md) (how it was built with Claude Code)

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs Python 3.14 for you)
and a free LLM key from [Groq](https://console.groq.com/keys) (primary) and/or
[Google AI Studio](https://aistudio.google.com/apikey) (Gemini, the fallback).

```bash
git clone https://github.com/Nirbel/weather-risk-agent.git
```

```bash
cd weather-risk-agent
```

```bash
uv sync
```

```bash
cp .env.example .env
```

Open `.env` and set `GROQ_API_KEY` and/or `GEMINI_API_KEY`. Everything else is optional. Then start the
API and the UI together (Ctrl-C stops both):

```bash
uv run python scripts/run.py
```

| What | Where |
|---|---|
| UI (Home · Chat · Analytics · How scoring works · Alerts) | http://localhost:8501 |
| API and interactive docs | http://localhost:8000/docs |

**Log in** with the default admin **`admin@example.co.il`** / **`12345678`**, or use *Sign up* with any
`@example.co.il` address (new accounts are analysts). Set `SIGNUP_DOMAIN` to use your own domain.

**How the score works:** the *How scoring works* page explains the strategy, the formulas and every
threshold (read live from `config/scoring.yaml`), with a step-by-step worked example for any hub.

**First answer:** data is fetched when a question needs it and then cached in `data/app.db` (created
automatically). A cold cache takes about 3 minutes on Open-Meteo's free tier. The alert scheduler starts
that download 30 seconds after startup, so it is usually done by the time you ask.

## Try these

- Which hubs in the Midwest are most exposed to winter disruption? → *Why is Minneapolis first?*
- Compare Miami and Houston in terms of hurricane and flood exposure. → *Add Dallas to the comparison.*
- What percentage of days in Denver last year had snowfall? → *And the year before?*
- Why is the Dallas hub's weather disruption risk high?
- Rank all hubs, but weight hurricane risk twice as much.

Each answer has *Assumptions, sources and time window* and *How this was computed* (the query plan and the
score breakdown). The Analytics page charts the same numbers.

## Accounts

| Who | How | Can |
|---|---|---|
| Admin | `admin@example.co.il` / `12345678` (created on first start) | Everything, plus *Check now* on the Alerts page |
| Analyst | *Sign up* with an `@example.co.il` email (password ≥ 8 characters) | Chat, Analytics, their own alerts |
| Guest (opt-in) | *Try it as a guest* or the UI's `/chat` link | Temporary text chat, Analytics and How scoring works |

- Passwords are stored as salted scrypt hashes.
- Each user sees only their own conversations.
- Sign-up cannot create an admin.
- **Before you expose the app to others,** set `DEMO_ADMIN_PASSWORD` in `.env`; changing it and restarting
  rotates the password.

### Guest preview

Set `GUEST_MODE=true` on the backend and restart. The default is off. With
`python scripts/run.py`, try the button at [Home](http://localhost:8501/) or
open [Chat](http://localhost:8501/chat) directly. The direct link starts a session
without spending a question. Exit guest mode to return to sign-in.

- Guest tokens expire in one hour. Recent follow-up context (up to three questions and
  query plans) lives in memory on a single API worker until expiry. A refresh starts a
  new session. Guest messages never enter the conversation database. Suggested questions,
  typed prompts and follow-ups all use the same LLM planner, Python calculations, grounded
  explanations and provider fallback as signed-in chats.
  Use one API worker or sticky routing for follow-ups.
- The server blocks guest access to saved chats, transcription, alerts, webhooks and admin tasks.
- `GUEST_DAILY_PER_VISITOR` (10) and `GUEST_DAILY_TOTAL` (100) count submitted chat requests,
  including failed model calls. SQLite stores pseudonymous usage counts by UTC day.
  Limits reset at midnight UTC. Visitors sharing an IP may share a quota.
- `scripts/run.py` generates a private relay key. For Compose or separate services, set
  the same random `GUEST_UI_SECRET` on the UI and API, separate from the JWT secret.
  Without it the API counts the UI server as one visitor. Behind a proxy, check that
  Streamlit sees the client address. The global cap applies regardless of the address.
- For a public deployment, set a private demo admin password or disable that account
  on a fresh database. Guest limits do not apply to signed-in accounts.

## Alerts and voice

- **Score-change alerts.** On the **Alerts** page each user sets their own webhook: URL, on/off, threshold,
  *Save*, *Test webhook*.
  - The webhook is generic: any endpoint that accepts a JSON `POST`, such as a Make, Zapier or n8n
    scenario, a Slack or Teams workflow, or your own service.
  - A daily check compares each hub's overall exposure score with the last value you were told about, and
    posts changes of at least your threshold.
  - Scores cover 5 completed years, so they move only when the window rolls over (January), FEMA publishes
    a new NRI release, or the scoring config changes. Alerts are rare by design.
  - Internal addresses (localhost, private networks) are refused unless `ALLOW_PRIVATE_WEBHOOKS=true`, for
    example for a self-hosted n8n on your LAN.
  - An external cron can trigger a check when `ALERT_TRIGGER_SECRET` is set in `.env`:

    ```bash
    curl -X POST localhost:8000/alerts/run -H "X-Alert-Secret: $ALERT_TRIGGER_SECRET"
    ```

- **Voice.** With `GROQ_API_KEY` set, the chat box shows a microphone. The recording is transcribed by Groq
  Whisper and asked like a typed question.

## Test and evaluate

```bash
uv run pytest
```

Unit and integration tests; every external call is mocked or replayed (no keys, no network).

```bash
uv run python -m eval.run
```

28 eval cases, **offline**: recorded real API responses, expected plans, deterministic explanations.
Fast and reproducible; no keys or network.

```bash
uv run python -m eval.run --online
```

**Online, end to end:** real LLM → real Open-Meteo and FEMA APIs (fresh download, about 4 minutes) →
deterministic computation → real LLM explanation → validation.

- Live data changes, so no score is hard-coded. Each answer is checked against what the code computes in
  the same run:
  - plan validity, intent, hubs, hazards and time period;
  - numbers and ranking;
  - numeric grounding;
  - follow-up context;
  - assumptions, sources and uncertainty.
- It then injects failures (LLM down, all LLMs down, Open-Meteo down, FEMA NRI down) and checks that the
  answer degrades gracefully.
- Turns are paced for the Groq free tier, so a full run takes 15–20 minutes. If every LLM provider is
  rate-limited or out of quota, a case cools down and retries once, then counts as *inconclusive*
  (provider capacity, not the agent); re-run those cases later with `--only`.
- Add `--cache data/eval.db` to keep the downloaded data between runs, or `--only B1,X3` for a subset.
- **LLM budget:** a full online run uses about 200K LLM tokens. That is the Groq free tier's daily limit, so on
  free keys run it about once a day (Gemini covers the overflow while its daily quota lasts), or run subsets.

```bash
uv run python -m eval.run --live
```

The real LLM on the recorded data (plan accuracy with stable numbers).

Reports are written to `eval/reports/`.

## Run on a server with Docker Compose (optional)

`docker-compose.yml` runs two services from one image:

- `backend`: FastAPI on port 8000. It reads `.env` and keeps the cache in the `app-data` volume.
- `frontend`: Streamlit on port 8501. It talks to the backend over the compose network and starts once the
  backend is healthy.

```bash
cp .env.example .env
```

```bash
docker compose up -d --build
```

Then open `http://<server>:8501`. Change the published ports with `UI_PORT` / `API_PORT`, for example
`UI_PORT=80 docker compose up -d`.

### Share preview for the public chat

The hosted demo includes [deploy/chat-preview.conf](deploy/chat-preview.conf) inside its
HTTPS nginx server block. It adds Open Graph tags to the initial HTML for `/chat` before
Streamlit loads. It requires nginx's HTTP substitution module and Streamlit on port 8501.
For a different host, update the public URLs in the snippet.

Install the PNG under `/var/www/weather-risk/social/` and the snippet under
`/etc/nginx/snippets/weather-risk-chat-preview.conf`. Include that file once in the
HTTPS server block, run `nginx -t`, then reload nginx. When replacing the PNG, update
the filename with the first eight characters of its SHA-256 digest in both locations in
the snippet. Run `WEATHER_PREVIEW_LIVE=1 uv run pytest -q tests/test_chat_preview.py`
to compare the public HTML and image with the checked-in files.

## Ask from the terminal

```bash
uv run python -m weather_risk.agent "Why is the Dallas hub's weather disruption risk high?"
```

```bash
uv run python -m weather_risk.warm
```

`weather_risk.warm` fills the cache ahead of time and prints the exposure table. Add `--replay` to use the
recorded data with no network.

## Configuration

| File / variable | What it controls |
|---|---|
| `config/hubs.yaml` | The 10 hubs: location, county FIPS, Census region (validated at startup) |
| `config/scoring.yaml` | Thresholds, anchors, weights, the coverage rule, stat definitions (validated at startup) |
| `GROQ_API_KEY` / `GEMINI_API_KEY` | LLM keys (at least one) |
| `LLM_MODEL` / `LLM_FALLBACK_MODEL` | Default `groq/openai/gpt-oss-20b` → `gemini/gemini-3.8-flash` |
| `SIGNUP_DOMAIN` | The only email domain that may sign up, default `example.co.il` |
| `DEMO_ADMIN_EMAIL` / `DEMO_ADMIN_PASSWORD` | The admin account created on first start, default `admin@example.co.il` / `12345678` |
| `JWT_SECRET` | Signs login tokens; empty → a generated one, saved in `data/.jwt_secret` so logins survive restarts |
| `ALERT_THRESHOLD` / `ALERT_CHECK_HOURS` | Default alert threshold (5 points) and check interval (24 h) |
| `ALLOW_PRIVATE_WEBHOOKS` | `true` lets users target private or loopback hosts (default `false`) |
| `ALERT_TRIGGER_SECRET` | Lets an external cron call `POST /alerts/run` with header `X-Alert-Secret` |
| `DATABASE_URL` | Default `sqlite+aiosqlite:///data/app.db` (the folder is created automatically) |
| `OPEN_METEO_CALLS_PER_MINUTE` | Open-Meteo calls per minute, per API process (default 400; with N processes use ~400 / N) |
| `ROOT_PATH` | Public path prefix when a reverse proxy serves the API under a sub-path, e.g. `/api` (then the docs are at `/api/docs`) |

## Data and licenses

- Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), ERA5 reanalysis. The free tier
  is non-commercial; production use needs Open-Meteo's paid plan.
- [FEMA National Risk Index](https://hazards.fema.gov/nri/) (US public domain).
