BOOKING_TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "lookup_customer",
            "description": "Find customer by phone number",
            "parameters": {
                "type": "object",
                "properties": {"phone": {"type": "string"}},
                "required": ["phone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_availability",
            "description": "List open booking slots for a service between two dates",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_id": {"type": "string"},
                    "from_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "to_date": {"type": "string", "description": "YYYY-MM-DD"},
                },
                "required": ["service_id", "from_date", "to_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_reservation",
            "description": "Create a confirmed reservation after user confirmed details",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_phone": {"type": "string"},
                    "customer_name": {"type": "string"},
                    "service_id": {"type": "string"},
                    "slot_datetime": {"type": "string", "description": "ISO slot e.g. 2025-12-20T14:00"},
                    "idempotency_key": {"type": "string"},
                },
                "required": ["customer_phone", "service_id", "slot_datetime", "idempotency_key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Get order status by order id",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "handoff_to_human",
            "description": "Transfer to human agent; provide short reason",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]