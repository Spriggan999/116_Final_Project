"""Restore only development feeds from persistent compressed stores, with atomic frame writes."""
from pathlib import Path
import os, shutil, subprocess
uid=os.getuid()
jobs=[(Path('/var/tmp/realism-94445/learnprior/yawstore/yaw-dev'),Path(f'/dev/shm/learnprior-{uid}/feeds/yaw-dev'))]
jobs += [(Path('/var/tmp/vit-94445/s3store')/name,Path('/dev/shm/s3/feeds')/name) for name in ('s3-dev','s3-forest-dev','s3-warehouse-dev')]
for source,dest in jobs:
    restored=0
    for src in sorted(source.iterdir()):
        if not src.is_dir(): continue
        n,h,w,*_=map(int,(src/'shape.txt').read_text().split())
        expected=n*h*w
        out=dest/src.name
        out.mkdir(parents=True,exist_ok=True)
        frame=out/'frames.g8'
        if frame.exists() and frame.stat().st_size==expected:
            restored+=1
            continue
        assert shutil.disk_usage('/dev/shm').free > expected+8*1024**3, 'RAM filesystem floor reached'
        for name in ('config.json','frame_times.f64','gt.f64','imu.f64','shape.txt'):
            shutil.copy2(src/name,out/name)
        tmp=out/'frames.g8.restore.tmp'
        subprocess.run(['zstd','-q','-d','-f',str(src/'frames.g8.zst'),'-o',str(tmp)],check=True)
        assert tmp.stat().st_size==expected,(src,tmp.stat().st_size,expected)
        tmp.replace(frame)
        restored+=1
    link=Path(f'/tmp/learned-{uid}/feeds')/source.name
    if link.is_symlink():
        assert link.resolve(strict=False)==dest,'unexpected existing symlink'
    elif link.exists():
        raise RuntimeError(f'refusing to replace existing directory {link}')
    else:
        link.symlink_to(dest)
    print(f'{source.name}: {restored} feeds restored; frame sizes validated',flush=True)
