from fastapi import Header, HTTPException

from .config import settings


async def verify_api_key(x_api_key: str = Header(...)) -> str:
    if x_api_key not in settings.client_api_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key
