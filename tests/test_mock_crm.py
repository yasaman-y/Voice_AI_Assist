import pytest
from datetime import date

from voice_assist.crm.mock_client import MockCrmClient
from voice_assist.crm.models import Customer, Reservation


@pytest.mark.asyncio
async def test_idempotent_reservation():
    crm = MockCrmClient()
    await crm.upsert_customer(Customer(phone="+989121234567", name="Ali"))
    res = Reservation(
        customer_phone="+989121234567",
        service_id="svc_tour",
        slot_date=date(2025, 12, 20),
        slot_time="14:00",
        idempotency_key="call-123",
    )
    first = await crm.create_reservation(res)
    second = await crm.create_reservation(res)
    assert first.id == second.id