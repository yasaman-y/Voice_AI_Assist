from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, Field


class ReservationStatus(str, Enum):
    pending = "pending"
    confirmed = "confirmed"
    cancelled = "cancelled"


class Customer(BaseModel):
    id: str | None = None
    phone: str
    name: str | None = None
    email: str | None = None


class Reservation(BaseModel):
    id: str | None = None
    customer_phone: str
    service_id: str
    slot_date: date
    slot_time: str
    status: ReservationStatus = ReservationStatus.pending
    idempotency_key: str | None = None
    created_at: datetime | None = None


class Order(BaseModel):
    id: str
    customer_phone: str
    status: str
    total_amount: float | None = None