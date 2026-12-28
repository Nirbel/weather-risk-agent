"""Short-lived follow-up context for anonymous chats. No account or conversation rows."""

import asyncio
import time
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from fastapi import HTTPException

from weather_risk.agent.schemas import AgentAnswer
from weather_risk.agent.service import HISTORY_TURNS, Agent, ConversationAccessError
from weather_risk.api.auth import Guest


class GuestChats:
    def __init__(self, agent: Agent):
        self.agent = agent
        self.recent: dict[str, tuple[str, list[dict]]] = {}

    async def ask(self, guest: Guest, message: str, conversation_id: str | None) -> tuple[AgentAnswer, int]:
        previous = self.recent.get(guest.session_id)
        if conversation_id and (not previous or previous[0] != conversation_id):
            raise ConversationAccessError(conversation_id)
        settings = self.agent.settings
        now = datetime.now(UTC)
        remaining = await self.agent.db.take_guest_question(
            guest.visitor, now.date(), settings.guest_daily_per_visitor, settings.guest_daily_total)
        if remaining is None:
            midnight = datetime.combine(now.date() + timedelta(days=1), datetime.min.time(), tzinfo=UTC)
            raise HTTPException(429, "Guest limit reached. Try again after 00:00 UTC or sign in.",
                                headers={"Retry-After": str(max(1, int((midnight - now).total_seconds()))),
                                         "X-Guest-Remaining": "0"})

        history = previous[1] if conversation_id else []
        cid = conversation_id or uuid4().hex
        answer = await self.agent.respond(message, history, cid, time.perf_counter())
        # Only retain the recent questions and plans that the follow-up planner needs.
        if previous is None:
            asyncio.get_running_loop().call_later(max(0, guest.expires - time.time()),
                                                  self.recent.pop, guest.session_id, None)
        self.recent[guest.session_id] = (cid, [*history, {"user_text": message,
                                                         "plan": answer.query_plan}][-HISTORY_TURNS:])
        # Provider diagnostics can contain internal configuration. Keep them off the public API.
        for step in ("planner", "explainer"):
            meta = answer.meta.get(step)
            if meta:
                meta.pop("provider_errors", None)
                meta.pop("validation_errors", None)
        if answer.intent == "error":
            answer.reasoning = []
            answer.uncertainty.reasons = [answer.answer]
        return answer, remaining
