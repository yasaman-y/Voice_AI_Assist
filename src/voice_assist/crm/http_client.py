from datetime import date

import httpx

from voice_assist.config.settings import Settings
from voice_assist.crm.base import CrmClient
from voice_assist.crm.models import Customer, Order, Reservation


class HttpCrmClient(CrmClient):
    """Template REST adapter — map endpoints to your booking platform."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        headers = {}
        if settings.crm_api_key:
            headers["Authorization"] = f"Bearer {settings.crm_api_key}"
        self._client = client or httpx.AsyncClient(
            base_url=settings.crm_base_url.rstrip("/"),
            headers=headers,
            timeout=settings.crm_timeout_seconds,
        )

    async def find_customer_by_phone(self, phone: str) -> Customer | None:
        r = await self._client.get("/customers", params={"phone": phone})
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return Customer.model_validate(r.json())

    async def upsert_customer(self, customer: Customer) -> Customer:
        r = await self._client.post("/customers", json=customer.model_dump(exclude_none=True))
        r.raise_for_status()
        return Customer.model_validate(r.json())

    async def list_availability(self, service_id: str, from_date: date, to_date: date) -> list[str]:
        r = await self._client.get(
            "/availability",
            params={
                "service_id": service_id,
                "from": from_date.isoformat(),
                "to": to_date.isoformat(),
            },
        )
        r.raise_for_status()
        data = r.json()
        return list(data.get("slots", []))

    async def create_reservation(self, reservation: Reservation) -> Reservation:
        payload = reservation.model_dump(mode="json", exclude_none=True)
        headers = {}
        if reservation.idempotency_key:
            headers["Idempotency-Key"] = reservation.idempotency_key
        r = await self._client.post("/reservations", json=payload, headers=headers)
        r.raise_for_status()
        return Reservation.model_validate(r.json())

    async def get_order(self, order_id: str) -> Order | None:
        r = await self._client.get(f"/orders/{order_id}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return Order.model_validate(r.json())