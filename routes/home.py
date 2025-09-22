from fastapi import APIRouter

router = APIRouter()


# Simple health check endpoint
@router.get("/")
def home() -> str:
    return "Voice Bot is alive."
