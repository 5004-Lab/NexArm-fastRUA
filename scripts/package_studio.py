"""Build an offline source and update kit for existing NexArm installations."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)


def revision(ref):
    return git('rev-parse','--verify',ref+'^{commit}').decode().strip()


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',default='22de398f0f74d0b13ebd730a065ea69251acc1bd')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    base=revision(args.base)
    version=revision('HEAD')
    git('merge-base','--is-ancestor',base,version)
    files=git('diff','--name-only','-z',base,version).decode().strip('\0').split('\0')
    tracked=set(git('ls-tree','-r','--name-only','-z',base).decode().split('\0'))
    names=[name for name in files if name.startswith(('nexarm_fastrua/','scripts/')) or name=='pyproject.toml']
    manifest={'base':base,'revision':version,'files':{}}
    for name in names:
        manifest['files'][name]={'base':sha256(git('show',base+':'+name)) if name in tracked else None,
                                 'new':sha256(git('show',version+':'+name))}
    args.output.mkdir(exist_ok=True,parents=True)
    kit=args.output/('NexArm-studio-'+version[:10]+'.zip')
    with tempfile.TemporaryDirectory() as d:
        work=Path(d)
        git('archive','--format=zip','--output',str(work/'source.zip'),version)
        git('bundle','create',str(work/'studio.bundle'),base+'..HEAD')
        with ZipFile(kit,'w',ZIP_DEFLATED) as out, ZipFile(work/'source.zip') as source:
            for name in source.namelist():
                if not name.endswith('/'):
                    out.writestr('source/'+name,source.read(name))
            guide=source.read('docs/TASK_STUDIO.md').replace(b'](WELDING.md)',b'](source/docs/WELDING.md)')
            guide=guide.replace(b'](WELD_SKILLS.md)',b'](source/docs/WELD_SKILLS.md)')
            out.writestr('README.md',guide)
            out.writestr('update.json',json.dumps(manifest,indent=2))
            out.write(work/'studio.bundle','studio.bundle')
    digest=sha256(kit.read_bytes())
    kit.with_suffix('.zip.sha256').write_text(digest+'  '+kit.name+'\n',encoding='ascii')
    print(kit,digest)


if __name__=='__main__':
    main()
