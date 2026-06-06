# LNbits Integration Requirements

This document defines the contract between the LNbits extension and ZapViz.

## Status

Use a custom LNbits extension that calls ZapViz directly.

Do not rely only on the built-in LNURLp webhook for production. LNURLp supports comments and a
Webhook URL, but the built-in webhook configuration is too weak for our needs because ZapViz expects
authenticated, normalized, idempotent events.

The current party path is:

- LNbits ZapViz extension listens for paid invoices.
- Extension writes an outbox row first.
- Extension calls Visual Server `POST /api/zaps`.
- Failed sends retry with backoff.
- Visual Server legacy polling is disabled by default (`LNBITS_POLL_ENABLED=false`).

Relevant LNbits docs:

- LNbits extensions can define their own API endpoints, database tables, migrations, and frontend
  templates: <https://docs.lnbits.com/dev/building-extensions>
- Extensions can register invoice listeners and filter paid invoices by `payment.extra`: <https://docs.lnbits.com/dev/building-extensions#listening-for-payments>
- Background tasks should be wrapped, non-blocking, and filter payments by tag: <https://docs.lnbits.com/dev/tasks>
- LNbits payment objects include `payment_hash`, `memo`, `extra`, `status`, and amount fields:
  <https://docs.lnbits.com/guide/concepts#payments>
- LNURLp Pay Links can request a payer comment and call a webhook URL when paid:
  <https://github.com/lnbits/lnurlp#usage>
- LNbits webhook data should be verified server-side if consumed directly:
  <https://docs.lnbits.com/guide/core/payments#webhooks>

## Architecture

```mermaid
sequenceDiagram
    participant Wallet as Lightning Wallet
    participant LNbits as LNbits + ZapViz Extension
    participant Visual as ZapViz Visual Server
    participant Stream as Stream Backend
    participant UI as Laptop Renderer

    Wallet->>LNbits: Pay LNURLp / invoice with comment
    LNbits->>LNbits: Invoice listener receives paid payment
    LNbits->>LNbits: Validate tag, amount, comment, idempotency
    LNbits->>Visual: POST /api/zaps
    Visual->>Visual: Insert zap_events row first
    Visual->>Stream: Send seed image + prompt
    Visual->>UI: WS /ws/show event
    UI->>Stream: Display /stream and /frame
```

## ZapViz API Contract

Endpoint:

```http
POST /api/zaps
Authorization: Bearer <VISUAL_API_SECRET>
Content-Type: application/json
```

Payload:

```json
{
  "payment_hash": "ln-payment-hash",
  "sats": 1000,
  "memo": "neon tiger cathedral",
  "paid_at": 1770000000,
  "sender": "optional"
}
```

Response:

```json
{
  "status": "queued",
  "event": {
    "payment_hash": "ln-payment-hash",
    "status": "PENDING"
  },
  "renderer_clients": 1
}
```

Rules:

- `payment_hash` is required and is the idempotency key.
- `sats` must be normalized to whole satoshis by the LNbits extension before calling ZapViz.
- `memo` is the visual prompt. Prefer the LNURLp payer comment. Fall back to payment memo only if
  no comment exists.
- ZapViz returns `202 Accepted`; generation happens asynchronously.
- Re-sending the same `payment_hash` must be safe. ZapViz returns `duplicate` if already queued.

Health endpoint for operators and the LNbits settings UI:

```http
GET /api/health
```

It returns stream readiness, queue counts, renderer clients, and backend settings.

## LNbits Extension Requirements

The extension should provide:

- Owner settings:
  `wallet_id`, `min_sats`, `visual_api_url`, `visual_api_secret`, `lnurlp_id` or internal link id.
- A public payment flow:
  QR/LNURLp-style payment page or integration with LNURLp Pay Links.
- Prompt/comment input:
  Required or strongly encouraged, max 150 characters.
- Invoice metadata:
  Add `extra.tag = "zapviz"` and any local event/order id to invoices the extension creates.
- Invoice listener:
  Register a listener with `register_invoice_listener`, filter by `payment.extra.tag == "zapviz"`,
  then call ZapViz.
- Idempotency storage:
  Store `payment_hash`, prompt, sats, sent status, response body, retry count, and last error in
  the extension DB.
- Retry behavior:
  If ZapViz is offline, retry with backoff. Never block the LNbits invoice listener for long work.
- Healthcheck:
  The admin UI should expose a connection test against Visual Server `/api/health`.

## Amount Handling

Normalize inside the LNbits extension.

LNbits documentation is not perfectly consistent across views: invoice creation uses satoshis, while
some payment model docs describe `amount` as millisatoshis. To keep ZapViz stable, the extension must
always send:

```json
{ "sats": 1000 }
```

Do not send `amount` unless it is only informational.

Recommended normalization:

- If the extension receives a typed payment model with a helper/property for sats, use that.
- If raw `amount` is known to be millisatoshis in that listener context, divide by `1000`.
- If raw `amount` is known to be satoshis, pass it through.
- Add a test fixture for both cases so we do not trigger 1000x visual pricing bugs.

## Minimal Extension Flow

Pseudo-code:

```python
import asyncio
import httpx
from lnbits.tasks import register_invoice_listener


async def wait_for_paid_invoices():
    invoice_queue = asyncio.Queue()
    register_invoice_listener(invoice_queue, "ext_zapviz")

    while True:
        payment = await invoice_queue.get()
        try:
            await handle_paid_invoice(payment)
        except Exception:
            logger.exception("zapviz invoice handling failed")


async def handle_paid_invoice(payment):
    if payment.extra.get("tag") != "zapviz":
        return

    payment_hash = payment.payment_hash
    prompt = payment.extra.get("comment") or payment.memo or "surprise me"
    sats = normalize_to_sats(payment.amount)

    if await already_sent(payment_hash):
        return

    payload = {
        "payment_hash": payment_hash,
        "sats": sats,
        "memo": prompt[:150],
        "paid_at": payment.time,
    }

    async with httpx.AsyncClient(timeout=5) as client:
        response = await client.post(
            f"{settings.visual_api_url}/api/zaps",
            headers={"Authorization": f"Bearer {settings.visual_api_secret}"},
            json=payload,
        )
        response.raise_for_status()

    await mark_sent(payment_hash, response.json())
```

Register the task in the extension start hook:

```python
from lnbits.tasks import create_permanent_task


def zapviz_start():
    create_permanent_task(wait_for_paid_invoices)
```

## Local Test Plan

1. Start ZapViz Visual Server.
2. Start current StreamDiffusion server or mock it.
3. Send a manual event:

```bash
curl -X POST http://localhost:5001/api/zaps \
  -H "Authorization: Bearer changeme" \
  -H "Content-Type: application/json" \
  -d '{"payment_hash":"test-1","sats":100,"memo":"neon tiger cathedral"}'
```

4. Inspect ZapViz state:

```bash
curl http://localhost:5001/api/health
curl http://localhost:5001/api/show/state
curl -H "Authorization: Bearer changeme" http://localhost:5001/api/zaps
curl -H "Authorization: Bearer changeme" http://localhost:5001/api/media_jobs
```

5. In LNbits dev mode, use FakeWallet for instant payment tests.
6. Verify these cases:
   `new paid zap`, `duplicate payment_hash`, `below minimum`, `empty comment fallback`,
   `ZapViz offline then retry`, `amount normalization`.

## What ZapViz Already Provides

- `POST /api/zaps`: authenticated event ingest.
- `GET /api/health`: operator/LNbits connection check.
- SQLite persistence before visual processing.
- Idempotency by `payment_hash`.
- Async processing into the current stream server.
- `GET /api/show/state` and `WS /ws/show` for renderer/laptop updates.

## Open Questions for dni

- Will the extension create its own invoices, or wrap/configure LNURLp Pay Links?
- Where exactly does the payer comment land in the paid payment object for the selected flow:
  `memo`, `extra.comment`, or another field?
- In the chosen listener context, is `payment.amount` sats or millisats?
- Should the extension expose a simple admin page for `VISUAL_API_URL`, `VISUAL_API_SECRET`, and
  `MIN_SATS`, or should those be instance-level env settings?
