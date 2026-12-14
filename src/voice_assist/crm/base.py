from abc import ABC, abstractmethod
from datetime import date

from voice_assist.crm.models import Customer, Order, Reservation


class CrmClient(ABC):
    @abstractmethod
    async def find_customer_by_phone(self, phone: str) -> Customer | None: ...

    @abstractmethod
    async def upsert_customer(self, customer: Customer) -> Customer: ...

    @abstractmethod
    async def list_availability(self, service_id: str, from_date: date, to_date: date) -> list[str]:
        """Return ISO-like slot labels, e.g. '2025-12-20T14:00'."""
        ...

    @abstractmethod
    async def create_reservation(self, reservation: Reservation) -> Reservation: ...

    @abstractmethod
    async def get_order(self, order_id: str) -> Order | None: ...