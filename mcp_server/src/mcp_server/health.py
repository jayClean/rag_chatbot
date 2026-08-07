from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route


async def _health(request):
    return JSONResponse({"status": "ok"})


health_app = Starlette(routes=[Route("/health", _health)])
