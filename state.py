"""ZapViz application state — in-memory queue and stats."""

from dataclasses import dataclass, field


@dataclass
class Prompt:
    """A queued prompt from a Lightning payment."""

    text: str
    sats: int
    payment_hash: str
    timestamp: float


@dataclass
class AppState:
    """Global application state."""

    state: str = "idle"  # idle | generating | streaming
    style: str = "bitcoin"
    queue: list[Prompt] = field(default_factory=list)
    current: Prompt | None = None
    current_start: float | None = None
    preview_url: str | None = None
    stats_total_sats: int = 0
    stats_total_zaps: int = 0


app_state = AppState()
