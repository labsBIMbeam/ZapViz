from datetime import datetime, timedelta, timezone

from lnbits.db import Database

from .models import SentZap, UpdateZapvizSettings, ZapvizSettings


db = Database("ext_zapviz")


async def get_settings(wallet_id: str) -> ZapvizSettings | None:
    return await db.fetchone(
        "SELECT * FROM zapviz.settings WHERE wallet = :wallet",
        {"wallet": wallet_id},
        ZapvizSettings,
    )


async def get_or_create_settings(wallet_id: str) -> ZapvizSettings:
    settings = await get_settings(wallet_id)
    if settings:
        return settings
    settings = ZapvizSettings(wallet=wallet_id)
    await db.insert("zapviz.settings", settings)
    return settings


async def update_settings(wallet_id: str, data: UpdateZapvizSettings) -> ZapvizSettings:
    await get_or_create_settings(wallet_id)
    await db.execute(
        """
        UPDATE zapviz.settings
        SET visual_api_url = :visual_api_url,
            visual_api_secret = :visual_api_secret,
            min_sats = :min_sats,
            amount_unit = :amount_unit,
            accept_untagged = :accept_untagged,
            enabled = :enabled,
            updated_at = CURRENT_TIMESTAMP
        WHERE wallet = :wallet
        """,
        {
            "wallet": wallet_id,
            "visual_api_url": str(data.visual_api_url).rstrip("/"),
            "visual_api_secret": data.visual_api_secret,
            "min_sats": data.min_sats,
            "amount_unit": data.amount_unit,
            "accept_untagged": data.accept_untagged,
            "enabled": data.enabled,
        },
    )
    updated = await get_settings(wallet_id)
    assert updated, "ZapViz settings update failed"
    return updated


async def list_enabled_settings() -> list[ZapvizSettings]:
    return await db.fetchall(
        "SELECT * FROM zapviz.settings WHERE enabled = true",
        model=ZapvizSettings,
    )


async def get_sent_zap(payment_hash: str) -> SentZap | None:
    return await db.fetchone(
        "SELECT * FROM zapviz.sent_zaps WHERE payment_hash = :payment_hash",
        {"payment_hash": payment_hash},
        SentZap,
    )


async def list_sent_zaps(wallet_id: str, limit: int = 20) -> list[SentZap]:
    return await db.fetchall(
        """
        SELECT * FROM zapviz.sent_zaps
        WHERE wallet = :wallet
        ORDER BY created_at DESC
        LIMIT :limit
        """,
        {"wallet": wallet_id, "limit": max(1, min(limit, 100))},
        SentZap,
    )


async def list_retryable_zaps(limit: int = 20) -> list[SentZap]:
    return await db.fetchall(
        """
        SELECT * FROM zapviz.sent_zaps
        WHERE status = 'failed'
          AND attempts < 8
          AND (next_retry_at IS NULL OR next_retry_at <= :now)
        ORDER BY updated_at ASC
        LIMIT :limit
        """,
        {
            "limit": max(1, min(limit, 100)),
            "now": datetime.now(timezone.utc),
        },
        SentZap,
    )


async def create_pending_zap(
    *,
    payment_hash: str,
    wallet: str,
    sats: int,
    memo: str,
) -> SentZap:
    existing = await get_sent_zap(payment_hash)
    if existing:
        return existing
    zap = SentZap(
        payment_hash=payment_hash,
        wallet=wallet,
        sats=sats,
        memo=memo,
        status="pending",
    )
    await db.insert("zapviz.sent_zaps", zap)
    return zap


async def mark_zap_sent(
    payment_hash: str,
    *,
    visual_status: str,
    response_json: str,
) -> None:
    await db.execute(
        """
        UPDATE zapviz.sent_zaps
        SET status = 'sent',
            visual_status = :visual_status,
            response_json = :response_json,
            error = NULL,
            next_retry_at = NULL,
            attempts = attempts + 1,
            updated_at = CURRENT_TIMESTAMP
        WHERE payment_hash = :payment_hash
        """,
        {
            "payment_hash": payment_hash,
            "visual_status": visual_status,
            "response_json": response_json,
        },
    )


async def mark_zap_failed(payment_hash: str, error: str) -> None:
    current = await get_sent_zap(payment_hash)
    attempts = current.attempts if current else 0
    delay_seconds = min(300, 5 * (2 ** min(attempts, 6)))
    next_retry_at = datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)
    await db.execute(
        """
        UPDATE zapviz.sent_zaps
        SET status = 'failed',
            error = :error,
            next_retry_at = :next_retry_at,
            attempts = attempts + 1,
            updated_at = CURRENT_TIMESTAMP
        WHERE payment_hash = :payment_hash
        """,
        {
            "payment_hash": payment_hash,
            "error": error[:500],
            "next_retry_at": next_retry_at,
        },
    )
