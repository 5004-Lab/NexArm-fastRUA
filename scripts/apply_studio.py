"""Inspect or apply an offline studio update. Never contacts or restarts hardware."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile


def digest(path):
    return sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def replace(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path=Path(temp)/destination.name
        shutil.copy2(source,path)
        if destination.is_file():
            shutil.copymode(destination,path)
        path.replace(destination)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path)
    parser.add_argument('--apply',action='store_true',help='Back up changed files and install. Default is check only.')
    args=parser.parse_args()
    source=Path(__file__).resolve().parents[1]
    root=args.repo.resolve()
    if not (root/'nexarm_fastrua/__init__.py').is_file() or root==source:
        raise SystemExit('Specify an existing NexArm-fastRUA checkout outside the update kit')
    manifest=json.loads((source.parent/'update.json').read_bytes())
    paths=[]
    conflicts=[]
    for name,hashes in manifest['files'].items():
        src=source/name
        dst=root/name
        if (not name.startswith(('scripts/','nexarm_fastrua/')) and name!='pyproject.toml'
                or '..' in Path(name).parts or not dst.resolve().is_relative_to(root)
                or dst.is_symlink() or not src.resolve().is_relative_to(source)
                or digest(src)!=hashes['new'] or not src.is_file() or dst.exists() and not dst.is_file()):
            raise SystemExit('Unexpected update path or content: '+name)
        before=digest(dst)
        if before==hashes['new']:
            continue
        if before!=hashes['base']:
            conflicts.append(name)
        else:
            paths.append((name,before))
    if conflicts:
        raise SystemExit('Review local differences before updating. No files changed.\n'+'\n'.join(conflicts))
    print('Revision',manifest['revision'],'files to update',len(paths))
    if not paths or not args.apply:
        return
    backup=root/'.runs/studio-backup'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if not backup.resolve().is_relative_to(root):
        raise SystemExit('Invalid backup path')
    backup.mkdir(parents=True)
    print('Backup',backup)
    for name,before in paths:
        if before:
            (backup/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/name,backup/name)
    (backup/'changes.json').write_text(json.dumps(dict(paths),indent=2),encoding='utf-8')
    applied=[]
    try:
        for name,before in paths:
            if digest(root/name)!=before:
                raise RuntimeError('Concurrent edit: '+name)
            replace(source/name,root/name)
            applied.append((name,before))
            if digest(root/name)!=manifest['files'][name]['new']:
                raise RuntimeError('Install checksum mismatch: '+name)
    except BaseException:
        for name,before in reversed(applied):
            if digest(root/name)==manifest['files'][name]['new']:
                if before:
                    replace(backup/name,root/name)
                else:
                    (root/name).unlink()
        raise
    print('Installed files only. Services have not been restarted.')


if __name__=='__main__':
    main()
