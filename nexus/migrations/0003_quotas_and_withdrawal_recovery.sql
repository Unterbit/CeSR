-- Additive migration. Existing receipts remain valid. Withdrawal-only tokens
-- can query/retry an already-recorded request but cannot ingest data.
ALTER TABLE installations ADD COLUMN withdrawal_only INTEGER NOT NULL DEFAULT 0 CHECK(withdrawal_only IN (0,1));
ALTER TABLE batches ADD COLUMN payload_bytes INTEGER NOT NULL DEFAULT 0 CHECK(payload_bytes >= 0);
UPDATE batches SET payload_bytes=length(CAST(payload_json AS BLOB)) WHERE payload_json IS NOT NULL;
ALTER TABLE daily_quota ADD COLUMN used_bytes INTEGER NOT NULL DEFAULT 0 CHECK(used_bytes >= 0);
ALTER TABLE daily_quota ADD COLUMN request_attempts INTEGER NOT NULL DEFAULT 0 CHECK(request_attempts >= 0);
UPDATE daily_quota SET used_bytes=coalesce((SELECT sum(b.payload_bytes) FROM batches b WHERE b.installation_id=daily_quota.installation_id AND substr(b.received_at,1,10)=daily_quota.utc_day),0);
DROP TRIGGER on_receive;
CREATE TRIGGER on_receive AFTER INSERT ON batches BEGIN
 INSERT INTO changes(batch_seq,action,changed_at) VALUES(NEW.seq,'receive',NEW.received_at);
 INSERT INTO daily_quota(installation_id,utc_day,accepted_batches,used_bytes,request_attempts) VALUES(NEW.installation_id,substr(NEW.received_at,1,10),1,NEW.payload_bytes,0)
 ON CONFLICT(installation_id,utc_day) DO UPDATE SET accepted_batches=accepted_batches+1,used_bytes=used_bytes+NEW.payload_bytes;
END;
