import asyncio

from fastapi import APIRouter
from loguru import logger

from .crud import db
from .tasks import retry_failed_zaps, wait_for_paid_invoices
from .views import zapviz_generic_router
from .views_api import zapviz_api_router


zapviz_ext = APIRouter(prefix="/zapviz", tags=["zapviz"])
zapviz_ext.include_router(zapviz_generic_router)
zapviz_ext.include_router(zapviz_api_router)

zapviz_static_files = [
    {
        "path": "/zapviz/static",
        "name": "zapviz_static",
    }
]

scheduled_tasks: list[asyncio.Task] = []


def zapviz_stop():
    for task in scheduled_tasks:
        try:
            task.cancel()
        except Exception as exc:
            logger.warning(exc)


def zapviz_start():
    try:
        from lnbits.tasks import create_permanent_unique_task

        paid_invoices = create_permanent_unique_task(
            "ext_zapviz_paid_invoices",
            wait_for_paid_invoices,
        )
        retries = create_permanent_unique_task(
            "ext_zapviz_retries",
            retry_failed_zaps,
        )
    except ImportError:
        from lnbits.tasks import create_permanent_task

        paid_invoices = create_permanent_task(wait_for_paid_invoices)
        retries = create_permanent_task(retry_failed_zaps)

    scheduled_tasks.extend([paid_invoices, retries])


__all__ = [
    "db",
    "zapviz_ext",
    "zapviz_start",
    "zapviz_static_files",
    "zapviz_stop",
]
