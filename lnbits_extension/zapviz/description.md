# ZapViz

Forward paid Lightning prompts from LNbits to a ZapViz Visual Server.

The extension listens for paid invoices, normalizes amount and prompt data, and calls ZapViz
`POST /api/zaps` with idempotent payment events.
