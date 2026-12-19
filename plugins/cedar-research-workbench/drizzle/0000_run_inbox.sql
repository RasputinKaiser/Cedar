CREATE TABLE IF NOT EXISTS run_receipts (id TEXT PRIMARY KEY, finished_at TEXT NOT NULL, payload TEXT NOT NULL);
--> statement-breakpoint
CREATE INDEX IF NOT EXISTS receipts_recent ON run_receipts (finished_at DESC, id DESC);
