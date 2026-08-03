import asyncio

from .chat import run_chat_turn
from .logging_config import configure_logging
from .sessions import sessions


async def _repl() -> None:
    session_id = "cli-session"
    print("RAG chat CLI. Type 'exit' to quit.")
    while True:
        message = input("> ").strip()
        if message.lower() in {"exit", "quit"}:
            break
        if not message:
            continue
        history = sessions.get_history(session_id)
        result = await run_chat_turn(history, message)
        sessions.save_history(session_id, result["history"])
        print(result["answer"])


def main() -> None:
    configure_logging()
    asyncio.run(_repl())


if __name__ == "__main__":
    main()
