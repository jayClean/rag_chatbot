import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from slowapi.errors import RateLimitExceeded

from .auth import verify_api_key
from .chat import run_chat_turn
from .config import settings
from .logging_config import configure_logging
from .rate_limit import limiter, rate_limit_exceeded_handler
from .sessions import sessions

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging()
    yield


app = FastAPI(title="RAG MCP Client", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tool_calls: list[str]


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
@limiter.limit(f"{settings.rate_limit_per_minute}/minute")
async def chat(request: Request, body: ChatRequest, _: str = Depends(verify_api_key)):
    session_id = body.session_id or str(uuid.uuid4())
    logger.info("chat request received", extra={"session_id": session_id})
    history = sessions.get_history(session_id)
    result = await run_chat_turn(history, body.message)
    sessions.save_history(session_id, result["history"])
    logger.info("chat request completed", extra={"session_id": session_id, "status": "ok"})
    return ChatResponse(session_id=session_id, answer=result["answer"], tool_calls=result["tool_calls"])
