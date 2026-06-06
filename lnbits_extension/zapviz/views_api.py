import json
import time
from http import HTTPStatus

from fastapi import APIRouter, Depends, HTTPException
from lnbits.core.models import WalletTypeInfo
from lnbits.decorators import require_admin_key, require_invoice_key

from .crud import (
    create_pending_zap,
    get_or_create_settings,
    get_sent_zap,
    list_sent_zaps,
    mark_zap_failed,
    update_settings,
)
from .models import SentZap, UpdateZapvizSettings, ZapvizSettings, ZapvizTestRequest
from .tasks import send_zap_to_visual, test_visual_connection


zapviz_api_router = APIRouter()


@zapviz_api_router.get(
    "/api/v1/settings",
    response_model=ZapvizSettings,
)
async def api_get_settings(
    key_info: WalletTypeInfo = Depends(require_admin_key),
) -> ZapvizSettings:
    return await get_or_create_settings(key_info.wallet.id)


@zapviz_api_router.put(
    "/api/v1/settings",
    response_model=ZapvizSettings,
)
async def api_update_settings(
    data: UpdateZapvizSettings,
    key_info: WalletTypeInfo = Depends(require_admin_key),
) -> ZapvizSettings:
    return await update_settings(key_info.wallet.id, data)


@zapviz_api_router.get(
    "/api/v1/zaps",
    response_model=list[SentZap],
)
async def api_list_zaps(
    limit: int = 20,
    key_info: WalletTypeInfo = Depends(require_invoice_key),
) -> list[SentZap]:
    return await list_sent_zaps(key_info.wallet.id, limit)


@zapviz_api_router.post(
    "/api/v1/test",
    status_code=HTTPStatus.ACCEPTED,
    response_model=SentZap,
)
async def api_send_test_zap(
    data: ZapvizTestRequest,
    key_info: WalletTypeInfo = Depends(require_admin_key),
) -> SentZap:
    settings = await get_or_create_settings(key_info.wallet.id)
    if not settings.enabled:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="ZapViz settings are disabled",
        )

    payment_hash = f"test-{int(time.time())}"
    zap = await create_pending_zap(
        payment_hash=payment_hash,
        wallet=key_info.wallet.id,
        sats=data.sats,
        memo=data.memo[:150],
    )
    try:
        await send_zap_to_visual(settings, zap)
    except Exception as exc:
        await mark_zap_failed(payment_hash, str(exc))

    refreshed = await get_sent_zap(payment_hash)
    if not refreshed:
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            detail="ZapViz test zap was not stored",
        )
    return refreshed


@zapviz_api_router.get("/api/v1/connection")
async def api_test_connection(
    key_info: WalletTypeInfo = Depends(require_admin_key),
) -> dict:
    settings = await get_or_create_settings(key_info.wallet.id)
    result = await test_visual_connection(settings)
    return {
        "visual_api_url": settings.visual_api_url,
        **result,
    }


@zapviz_api_router.get("/api/v1/example")
async def api_example_contract() -> dict:
    return {
        "endpoint": "POST <visual_api_url>/api/zaps",
        "headers": {"Authorization": "Bearer <visual_api_secret>"},
        "payload": {
            "payment_hash": "abc123",
            "sats": 100,
            "memo": "neon tiger cathedral",
            "paid_at": int(time.time()),
            "sender": "lnbits:zapviz",
        },
        "response": json.loads('{"status":"queued"}'),
    }
