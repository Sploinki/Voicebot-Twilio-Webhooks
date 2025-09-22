import uvicorn
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config.settings import settings
from routes.home import router as home_router
from routes.initiate_call import router as call_router
from routes.voice_bot import router as voice_router

logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.DEBUG,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = FastAPI(title="Twilio Voice Bot (WS + Sessions)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.debug else [settings.public_base_url],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(home_router, prefix="", tags=["home"])
app.include_router(call_router, prefix="/api", tags=["call"])
app.include_router(voice_router, prefix="/ws", tags=["voice"])

# Helpful for uvicorn: uvicorn application:app --reload --port 8000

if __name__ == "__main__":

    uvicorn.run(
        "application:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
    )
