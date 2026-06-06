import asyncio
import json
import time
from typing import Any

import httpx
from lnbits.core.models import Payment
from lnbits.tasks import register_invoice_listener
from loguru import logger

from .crud import (
    create_pending_zap,
    get_sent_zap,
    get_settings,
    list_retryable_zaps,
    mark_zap_failed,
    mark_zap_sent,
)
from .models import SentZap, ZapvizSettings


COMMENT_KEYS = ("comment", "lnurlp_comment", "prompt", "message")


async def wait_for_paid_invoices() -> None:
    invoice_queue: asyncio.Queue = asyncio.Queue()
    register_invoice_listener(invoice_queue, "ext_zapviz")

    while True:
        payment = await invoice_queue.get()
        try:
            await on_invoice_paid(payment)
        except Exception:
            logger.exception("ZapViz: paid invoice handling failed")


async def retry_failed_zaps() -> None:
    while True:
        try:
            for zap in await list_retryable_zaps(limit=20):
                settings = await get_settings(zap.wallet)
                if settings and settings.enabled:
                    await send_zap_to_visual(settings, zap)
        except Exception:
            logger.exception("ZapViz: retry loop failed")
        await asyncio.sleep(15)


async def on_invoice_paid(payment: Payment) -> None:
    wallet_id = getattr(payment, "wallet_id", None) or getattr(payment, "wallet", None)
    if not wallet_id:
        return

    settings = await get_settings(wallet_id)
    if not settings or not settings.enabled:
        return

    extra = payment_extra(payment)
    if extra.get("tag") != "zapviz" and not settings.accept_untagged:
        return

    payment_hash = payment_hash_for(payment)
    if not payment_hash or await get_sent_zap(payment_hash):
        return

    sats = normalize_to_sats(getattr(payment, "amount", 0), settings.amount_unit)
    if sats < settings.min_sats:
        logger.info("ZapViz: skip payment below minimum: {} sats", sats)
        return

    memo = prompt_for(payment, extra)
    zap = await create_pending_zap(
        payment_hash=payment_hash,
        wallet=wallet_id,
        sats=sats,
        memo=memo[:150],
    )
    await send_zap_to_visual(settings, zap)


async def send_zap_to_visual(settings: ZapvizSettings, zap: SentZap) -> None:
    if not settings.visual_api_url or not settings.visual_api_secret:
        await mark_zap_failed(zap.payment_hash, "ZapViz visual API is not configured")
        return

    payload = {
        "payment_hash": zap.payment_hash,
        "sats": zap.sats,
        "memo": zap.memo,
        "paid_at": int(time.time()),
        "sender": "lnbits:zapviz",
    }

    try:
        async with httpx.AsyncClient(timeout=8) as client:
            response = await client.post(
                f"{settings.visual_api_url.rstrip('/')}/api/zaps",
                headers={"Authorization": f"Bearer {settings.visual_api_secret}"},
                json=payload,
            )
            response.raise_for_status()
        body = response.json()
        await mark_zap_sent(
            zap.payment_hash,
            visual_status=str(body.get("status", "accepted")),
            response_json=json.dumps(body, ensure_ascii=True),
        )
        logger.info("ZapViz: forwarded payment {}", zap.payment_hash)
    except Exception as exc:
        await mark_zap_failed(zap.payment_hash, str(exc))
        logger.warning("ZapViz: forward failed for {}: {}", zap.payment_hash, exc)


async def test_visual_connection(settings: ZapvizSettings) -> dict[str, Any]:
    """Check Visual Server reachability for the LNbits settings UI."""
    if not settings.visual_api_url:
        return {"ok": False, "error": "Visual API URL is not configured"}
    if not settings.visual_api_secret:
        return {"ok": False, "error": "Visual API secret is not configured"}
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            base_url = settings.visual_api_url.rstrip("/")
            health_response = await client.get(f"{base_url}/api/health")
            health_response.raise_for_status()
            auth_response = await client.get(
                f"{base_url}/api/zaps?limit=1",
                headers={"Authorization": f"Bearer {settings.visual_api_secret}"},
            )
            auth_response.raise_for_status()
        return {"ok": True, "health": health_response.json()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def payment_extra(payment: Payment) -> dict[str, Any]:
    extra = getattr(payment, "extra", None)
    return extra if isinstance(extra, dict) else {}


def payment_hash_for(payment: Payment) -> str:
    return str(
        getattr(payment, "payment_hash", None)
        or getattr(payment, "checking_id", None)
        or ""
    )


def prompt_for(payment: Payment, extra: dict[str, Any]) -> str:
    for key in COMMENT_KEYS:
        value = extra.get(key)
        if value:
            return str(value).strip()
    return str(getattr(payment, "memo", "") or "surprise me").strip()


def normalize_to_sats(amount: int | str, amount_unit: str) -> int:
    raw = int(amount or 0)
    if amount_unit == "sat":
        return raw
    return raw // 1000
