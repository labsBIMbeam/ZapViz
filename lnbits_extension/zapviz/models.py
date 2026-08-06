from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


AmountUnit = Literal["msat", "sat"]


class ZapvizSettings(BaseModel):
    wallet: str
    visual_api_url: str = ""
    visual_api_secret: str = ""
    min_sats: int = 100
    amount_unit: AmountUnit = "msat"
    accept_untagged: bool = False
    enabled: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class UpdateZapvizSettings(BaseModel):
    visual_api_url: HttpUrl | str = ""
    visual_api_secret: str = ""
    min_sats: int = 100
    amount_unit: AmountUnit = "msat"
    accept_untagged: bool = False
    enabled: bool = False


class SentZap(BaseModel):
    payment_hash: str
    wallet: str
    sats: int
    memo: str
    status: str
    visual_status: str | None = None
    response_json: str | None = None
    error: str | None = None
    attempts: int = 0
    next_retry_at: datetime | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ZapvizTestRequest(BaseModel):
    memo: str = "neon tiger cathedral"
    sats: int = 100


class ZapvizConnectionTest(BaseModel):
    ok: bool
    visual_api_url: str
    error: str | None = None
    health: dict | None = None
