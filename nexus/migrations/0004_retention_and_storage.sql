-- Bound retained payload bytes and support incremental, auditable retention.
ALTER TABLE service_state ADD COLUMN live_payload_bytes INTEGER NOT NULL DEFAULT 0 CHECK(live_payload_bytes >= 0);
ALTER TABLE service_state ADD COLUMN payload_limit_bytes INTEGER NOT NULL DEFAULT 157286400 CHECK(payload_limit_bytes > 0);
UPDATE service_state SET live_payload_bytes=coalesce((SELECT sum(length(CAST(payload_json AS BLOB))) FROM batches WHERE payload_json IS NOT NULL),0) WHERE singleton=1;
CREATE INDEX batches_retention ON batches(status,received_at,seq);
CREATE TABLE maintenance_events(event_id TEXT PRIMARY KEY, operator_id TEXT NOT NULL REFERENCES installations(installation_id), action TEXT NOT NULL CHECK(action IN ('pause','resume','purge_expired')), affected INTEGER NOT NULL CHECK(affected >= 0), created_at TEXT NOT NULL);
DROP TRIGGER on_receive;
CREATE TRIGGER on_receive AFTER INSERT ON batches BEGIN
 INSERT INTO changes(batch_seq,action,changed_at) VALUES(NEW.seq,'receive',NEW.received_at);
 INSERT INTO daily_quota(installation_id,utc_day,accepted_batches,used_bytes,request_attempts) VALUES(NEW.installation_id,substr(NEW.received_at,1,10),1,NEW.payload_bytes,0)
 ON CONFLICT(installation_id,utc_day) DO UPDATE SET accepted_batches=accepted_batches+1,used_bytes=used_bytes+NEW.payload_bytes;
 UPDATE service_state SET live_payload_bytes=live_payload_bytes+length(CAST(NEW.payload_json AS BLOB)) WHERE singleton=1;
END;
CREATE TRIGGER on_payload_removed AFTER UPDATE OF payload_json ON batches WHEN OLD.payload_json IS NOT NULL AND NEW.payload_json IS NULL BEGIN
 UPDATE service_state SET live_payload_bytes=live_payload_bytes-length(CAST(OLD.payload_json AS BLOB)) WHERE singleton=1;
END;
