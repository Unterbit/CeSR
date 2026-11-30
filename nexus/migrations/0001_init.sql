PRAGMA foreign_keys=ON;
CREATE TABLE installations (installation_id TEXT PRIMARY KEY, token_hash TEXT NOT NULL UNIQUE, role TEXT NOT NULL CHECK(role IN ('contributor','forge_reader','operator')), tier TEXT NOT NULL CHECK(tier IN ('public_dev','academic','operator')), active INTEGER NOT NULL CHECK(active IN (0,1)), expires_at TEXT, created_at TEXT NOT NULL);
CREATE TABLE batches (seq INTEGER PRIMARY KEY AUTOINCREMENT, installation_id TEXT NOT NULL REFERENCES installations(installation_id), batch_id TEXT NOT NULL, task_token TEXT NOT NULL, run_token TEXT NOT NULL, receipt_id TEXT NOT NULL UNIQUE, digest TEXT NOT NULL, schema_version INTEGER NOT NULL, status TEXT NOT NULL CHECK(status IN ('quarantined','accepted','rejected','withdrawn')), source_tier TEXT NOT NULL, trial_count INTEGER NOT NULL CHECK(trial_count BETWEEN 1 AND 8), payload_json TEXT, received_at TEXT NOT NULL, UNIQUE(installation_id,batch_id));
CREATE INDEX batches_owner_task ON batches(installation_id,task_token,seq);
CREATE INDEX batches_state_seq ON batches(status,seq);
CREATE TABLE changes (change_seq INTEGER PRIMARY KEY AUTOINCREMENT, batch_seq INTEGER, action TEXT NOT NULL CHECK(action IN ('receive','accept','reject','withdraw')), changed_at TEXT NOT NULL);
CREATE TABLE withdrawals (installation_id TEXT NOT NULL REFERENCES installations(installation_id), request_id TEXT NOT NULL, scope_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, PRIMARY KEY(installation_id,request_id));
CREATE TABLE tombstones (installation_id TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('task','run','batch','all')), token TEXT NOT NULL, PRIMARY KEY(installation_id,kind,token));
CREATE TABLE daily_quota (installation_id TEXT NOT NULL, utc_day TEXT NOT NULL, accepted_batches INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(installation_id,utc_day));
CREATE TABLE service_state (singleton INTEGER PRIMARY KEY CHECK(singleton=1), privacy_epoch INTEGER NOT NULL DEFAULT 0, eligibility_epoch INTEGER NOT NULL DEFAULT 0, accepting INTEGER NOT NULL DEFAULT 1);
INSERT INTO service_state VALUES (1,0,0,1);
CREATE TRIGGER on_receive AFTER INSERT ON batches BEGIN
 INSERT INTO changes(batch_seq,action,changed_at) VALUES(NEW.seq,'receive',NEW.received_at);
 INSERT INTO daily_quota(installation_id,utc_day,accepted_batches) VALUES(NEW.installation_id,substr(NEW.received_at,1,10),1) ON CONFLICT(installation_id,utc_day) DO UPDATE SET accepted_batches=accepted_batches+1;
END;
CREATE TRIGGER on_status_change AFTER UPDATE OF status ON batches WHEN OLD.status != NEW.status BEGIN
 INSERT INTO changes(batch_seq,action,changed_at) VALUES(NEW.seq,CASE NEW.status WHEN 'accepted' THEN 'accept' WHEN 'rejected' THEN 'reject' WHEN 'withdrawn' THEN 'withdraw' ELSE 'reject' END, strftime('%Y-%m-%dT%H:%M:%fZ','now'));
 UPDATE service_state SET eligibility_epoch=eligibility_epoch+1, privacy_epoch=privacy_epoch+CASE WHEN NEW.status='withdrawn' THEN 1 ELSE 0 END WHERE singleton=1;
END;
