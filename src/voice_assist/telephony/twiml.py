from xml.sax.saxutils import escape


def twiml_response(inner_xml: str) -> str:
    return f'<?xml version="1.0" encoding="UTF-8"?><Response>{inner_xml}</Response>'


def play_or_say(text: str, *, language: str = "fa-IR") -> str:
    safe = escape(text)
    return f'<Say language="{escape(language)}">{safe}</Say>'


def gather_speech(action_url: str) -> str:
    return (
        f'<Gather input="speech" language="fa-IR" speechTimeout="auto" action="{escape(action_url)}" method="POST">'
        f'<Say language="fa-IR">در حال گوش دادن هستم.</Say>'
        f"</Gather>"
    )