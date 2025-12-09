from fastapi import APIRouter

router = APIRouter()
from . import recommend
router.include_router(recommend.router)
