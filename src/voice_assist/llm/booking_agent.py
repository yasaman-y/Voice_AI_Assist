import json
from datetime import date

from openai import APIStatusError, AsyncOpenAI

from voice_assist.config.gemini_models import gemini_chat_candidates
from voice_assist.config.settings import Settings
from voice_assist.crm.base import CrmClient
from voice_assist.crm.models import Customer, Reservation
from voice_assist.llm.prompts import SYSTEM_PROMPT_FA
from voice_assist.llm.token_usage import chat_total_tokens
from voice_assist.llm.tools import BOOKING_TOOLS_OPENAI


class BookingAgent:
    def __init__(
        self,
        settings: Settings,
        crm: CrmClient,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._settings = settings
        self._crm = crm
        self._client = client
        if self._client is None:
            from voice_assist.providers.clients import build_llm_client

            self._client = build_llm_client(settings)
        self._history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT_FA}]
        self.last_turn_tokens = 0
        self._caller_phone: str | None = None
        self._context_notes: set[str] = set()

    @property
    def history(self) -> list[dict]:
        return self._history

    @property
    def caller_phone(self) -> str | None:
        return self._caller_phone

    async def set_caller_phone(self, phone: str) -> None:
        self._caller_phone = phone

    async def add_context_note(self, note: str) -> None:
        if note in self._context_notes:
            return
        self._context_notes.add(note)
        self._history.append({"role": "system", "content": note})

    async def run_tool(self, name: str, arguments: dict) -> str:
        if name == "lookup_customer":
            customer = await self._crm.find_customer_by_phone(arguments["phone"])
            return json.dumps(customer.model_dump() if customer else None, ensure_ascii=False)

        if name == "list_availability":
            slots = await self._crm.list_availability(
                arguments["service_id"],
                date.fromisoformat(arguments["from_date"]),
                date.fromisoformat(arguments["to_date"]),
            )
            return json.dumps(slots, ensure_ascii=False)

        if name == "create_reservation":
            slot = arguments["slot_datetime"]
            slot_date = date.fromisoformat(slot.split("T")[0])
            slot_time = slot.split("T")[1][:5]
            phone = arguments["customer_phone"]
            if arguments.get("customer_name"):
                await self._crm.upsert_customer(
                    Customer(phone=phone, name=arguments.get("customer_name"))
                )
            reservation = Reservation(
                customer_phone=phone,
                service_id=arguments["service_id"],
                slot_date=slot_date,
                slot_time=slot_time,
                idempotency_key=arguments["idempotency_key"],
            )
            created = await self._crm.create_reservation(reservation)
            return json.dumps(created.model_dump(mode="json"), ensure_ascii=False)

        if name == "get_order_status":
            order = await self._crm.get_order(arguments["order_id"])
            return json.dumps(order.model_dump() if order else None, ensure_ascii=False)

        if name == "handoff_to_human":
            return json.dumps({"status": "queued", "reason": arguments["reason"]}, ensure_ascii=False)

        return json.dumps({"error": f"unknown tool {name}"})

    async def _chat_completion(self, **kwargs):
        if self._settings.llm_provider != "gemini":
            kwargs.setdefault("model", self._settings.resolved_llm_model())
            return await self._client.chat.completions.create(**kwargs)

        models = gemini_chat_candidates(self._settings.gemini_model)
        last_exc: Exception | None = None
        for model in models:
            try:
                return await self._client.chat.completions.create(model=model, **kwargs)
            except APIStatusError as exc:
                if exc.status_code == 404 and model != models[-1]:
                    last_exc = exc
                    continue
                raise
        if last_exc:
            raise last_exc
        return await self._client.chat.completions.create(model=models[0], **kwargs)

    async def reply(self, user_text: str, *, max_tool_rounds: int = 5) -> str:
        self._history.append({"role": "user", "content": user_text})
        self.last_turn_tokens = 0

        for _ in range(max_tool_rounds):
            response = await self._chat_completion(
                messages=self._history,
                tools=BOOKING_TOOLS_OPENAI,
                tool_choice="auto",
            )
            self.last_turn_tokens += chat_total_tokens(response)
            message = response.choices[0].message
            assistant_entry: dict = {"role": "assistant", "content": message.content or ""}
            if message.tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in message.tool_calls
                ]
            self._history.append(assistant_entry)

            if not message.tool_calls:
                return (message.content or "").strip()

            for tc in message.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = await self.run_tool(tc.function.name, args)
                self._history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )

        return "متأسفم، برای تکمیل درخواست به اپراتور انسانی وصل می‌شوم."