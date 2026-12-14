from datetime import date, datetime, timezone
from uuid import uuid4

from voice_assist.crm.base import CrmClient
from voice_assist.crm.models import Customer, Order, Reservation, ReservationStatus


class MockCrmClient(CrmClient):
    """In-memory CRM for notebooks and tests."""

    def __init__(self) -> None:
        self._customers: dict[str, Customer] = {}
        self._reservations: dict[str, Reservation] = {}
        self._orders: dict[str, Order] = {
            "ORD-1001": Order(
                id="ORD-1001",
                customer_phone="+989121234567",
                status="paid",
                total_amount=1_250_000,
            ),
        }
        self._idempotency: dict[str, str] = {}

    async def find_customer_by_phone(self, phone: str) -> Customer | None:
        return self._customers.get(phone)

    async def upsert_customer(self, customer: Customer) -> Customer:
        cid = customer.id or str(uuid4())
        stored = customer.model_copy(update={"id": cid})
        self._customers[customer.phone] = stored
        return stored

    async def list_availability(self, service_id: str, from_date: date, to_date: date) -> list[str]:
        del service_id, to_date
        return [f"{from_date.isoformat()}T10:00", f"{from_date.isoformat()}T14:00", f"{from_date.isoformat()}T18:00"]

    async def create_reservation(self, reservation: Reservation) -> Reservation:
        if reservation.idempotency_key:
            existing_id = self._idempotency.get(reservation.idempotency_key)
            if existing_id and existing_id in self._reservations:
                return self._reservations[existing_id]

        rid = reservation.id or str(uuid4())
        stored = reservation.model_copy(
            update={
                "id": rid,
                "status": ReservationStatus.confirmed,
                "created_at": datetime.now(timezone.utc),
            }
        )
        self._reservations[rid] = stored
        if reservation.idempotency_key:
            self._idempotency[reservation.idempotency_key] = rid
        return stored

    async def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)