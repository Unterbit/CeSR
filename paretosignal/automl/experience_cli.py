"""Inspect or back up a private CeSR experience database.

Example: python -m paretosignal.automl.experience_cli inspect /path/to/experience.sqlite3
"""
import argparse
import json
from pathlib import Path
from .experience import ExperienceStore


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    inspect=sub.add_parser('inspect',help='Show counts and run SQLite integrity check')
    inspect.add_argument('database',type=Path)
    backup=sub.add_parser('backup',help='Create a consistent private SQLite backup')
    backup.add_argument('database',type=Path)
    backup.add_argument('destination',type=Path)
    migrate=sub.add_parser('import-legacy',help='Import validated training-CV JSONL records without modifying the source')
    migrate.add_argument('database',type=Path)
    migrate.add_argument('source',type=Path)
    purge=sub.add_parser('purge',help='Delete ledger experience after explicit confirmation; model bundles are retained')
    purge.add_argument('database',type=Path)
    purge.add_argument('--yes',action='store_true',required=True)
    upgrade=sub.add_parser('migrate',help='Upgrade an older local database after making an integrity-checked backup')
    upgrade.add_argument('database',type=Path)
    recover=sub.add_parser('recover-run',help='Mark a dead local run interrupted after checking its process identity')
    recover.add_argument('database',type=Path)
    recover.add_argument('run_id')
    args=p.parse_args(argv)
    store=ExperienceStore(args.database,read_only=args.command not in {'import-legacy','recover-run','migrate','purge'})
    try:
        if args.command=='inspect':
            print(json.dumps({'counts':store.stats(),'integrity':store.db.execute('PRAGMA integrity_check').fetchone()[0]},indent=2))
        elif args.command=='backup':
            store.backup(args.destination)
            print('Backup created.')
        elif args.command=='import-legacy':
            print(json.dumps(store.import_legacy(args.source),indent=2))
        elif args.command=='purge':
            if (args.database.parent.parent / 'datasets').is_dir():
                raise ValueError('Clear Studio experience from the Studio interface to invalidate reviewed snapshots.')
            import shutil
            checkpoint_dir = args.database.absolute().with_name(args.database.name + '.checkpoints')
            if checkpoint_dir.is_symlink():
                raise ValueError('Unsafe checkpoint path; experience was not cleared.')
            store.purge()
            if checkpoint_dir.is_dir():
                shutil.rmtree(checkpoint_dir)
            print('Experience records and private checkpoints cleared; model bundles were not deleted.')
        elif args.command=='recover-run':
            store.recover_run(args.run_id)
            print('Interrupted run recovered.')
        else:
            print(json.dumps({'schema_version':store.db.execute('PRAGMA user_version').fetchone()[0], 'integrity':store.db.execute('PRAGMA integrity_check').fetchone()[0]}))
    finally:
        store.close()

if __name__=='__main__':
    main()
