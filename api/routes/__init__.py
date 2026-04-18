from fastapi import APIRouter

from .compliance import router as compliance_router
from .makeathon import makeathon_router

router = APIRouter()
router.include_router(compliance_router)
router.include_router(makeathon_router)

__all__ = ["router"]
