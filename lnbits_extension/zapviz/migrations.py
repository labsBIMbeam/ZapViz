async def m001_initial(db):
    await db.execute(
        f"""
        CREATE TABLE zapviz.settings (
            wallet TEXT PRIMARY KEY,
            visual_api_url TEXT NOT NULL DEFAULT '',
            visual_api_secret TEXT NOT NULL DEFAULT '',
            min_sats INT NOT NULL DEFAULT 100,
            amount_unit TEXT NOT NULL DEFAULT 'msat',
            accept_untagged BOOLEAN NOT NULL DEFAULT false,
            enabled BOOLEAN NOT NULL DEFAULT false,
            created_at TIMESTAMP NOT NULL DEFAULT {db.timestamp_now},
            updated_at TIMESTAMP NOT NULL DEFAULT {db.timestamp_now}
        );
        """
    )
    await db.execute(
        f"""
        CREATE TABLE zapviz.sent_zaps (
            payment_hash TEXT PRIMARY KEY,
            wallet TEXT NOT NULL,
            sats {db.big_int} NOT NULL,
            memo TEXT NOT NULL,
            status TEXT NOT NULL,
            visual_status TEXT,
            response_json TEXT,
            error TEXT,
            attempts INT NOT NULL DEFAULT 0,
            next_retry_at TIMESTAMP,
            created_at TIMESTAMP NOT NULL DEFAULT {db.timestamp_now},
            updated_at TIMESTAMP NOT NULL DEFAULT {db.timestamp_now}
        );
        """
    )


async def m002_retry_backoff(db):
    try:
        await db.execute("ALTER TABLE zapviz.sent_zaps ADD COLUMN next_retry_at TIMESTAMP;")
    except Exception:
        pass
