# ZapViz Extension for LNbits

Forwards paid LNbits invoices to a ZapViz Visual Server.

## Install

Copy this folder to the LNbits extensions directory as `zapviz`.

```bash
cp -r lnbits_extension/zapviz /path/to/lnbits/extensions/zapviz
```

Restart LNbits or reload extensions. Activate `ZapViz` for the wallet/user.

## Recommended Setup

Use a dedicated LNbits wallet for ZapViz. If you use the existing LNURLp extension for the QR code,
enable `accept_untagged` in this extension's settings so all paid invoices on that dedicated wallet
are forwarded to ZapViz.

If invoices are created directly by this extension later, keep `accept_untagged` disabled and tag
invoices with `extra.tag = "zapviz"`.

Do not also enable ZapViz Visual Server legacy polling against the same wallet. The party-safe path is
LNbits extension -> Visual Server `/api/zaps`. Legacy polling is only a fallback for local testing.

## Configure

Use the extension UI or API:

```bash
curl -X PUT https://lnbits.example.com/zapviz/api/v1/settings \
  -H "X-Api-Key: <WALLET_ADMIN_KEY>" \
  -H "Content-Type: application/json" \
  -d '{
    "visual_api_url": "https://visual.example.com",
    "visual_api_secret": "change-me",
    "min_sats": 100,
    "amount_unit": "msat",
    "accept_untagged": true,
    "enabled": true
  }'
```

## Contract

The extension sends:

```http
POST /api/zaps
Authorization: Bearer <visual_api_secret>
Content-Type: application/json
```

```json
{
  "payment_hash": "abc123",
  "sats": 100,
  "memo": "neon tiger cathedral",
  "paid_at": 1770000000,
  "sender": "lnbits"
}
```

ZapViz should return `202 Accepted`.

Healthcheck used by the extension UI:

```http
GET <visual_api_url>/api/health
```

The connection test should show `ok` before enabling the extension for a live wallet.

## Notes

- `payment_hash` is stored locally for idempotency.
- Failed sends are retried by a background task with exponential backoff.
- `amount_unit` defaults to `msat` because LNbits core payment models document `amount` as
  millisatoshis. If dni confirms the listener receives sats in his version, set it to `sat`.
