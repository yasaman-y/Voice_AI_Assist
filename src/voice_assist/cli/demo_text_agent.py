import asyncio

from voice_assist.agent.factory import ApplicationFactory
from voice_assist.config.settings import get_settings


async def main() -> None:
    settings = get_settings()
    if not settings.has_llm_credentials():
        print("Set API key for LLM_PROVIDER in .env to run the demo.")
        return

    assistant = ApplicationFactory(settings).build_voice_assistant()
    session_id = "demo"
    print("متن را بنویسید (خروج: quit)\n")
    while True:
        user = input("شما: ").strip()
        if user.lower() in {"quit", "exit", "q"}:
            break
        reply = await assistant.handle_text(user, session_id=session_id)
        print(f"دستیار: {reply.assistant_text}\n")


if __name__ == "__main__":
    asyncio.run(main())