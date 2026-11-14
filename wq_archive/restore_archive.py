#!/usr/bin/env python3
"""Restore WQ archived artifacts with SHA-256 verification. Never deletes originals."""
import argparse, hashlib, json, os
from pathlib import Path
from urllib.parse import quote
import requests

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,default=Path(__file__).with_name('asset_manifest.json'))
    ap.add_argument('--list',action='store_true')
    ap.add_argument('--family')
    ap.add_argument('--asset',help='Optional exact asset filename, for a bounded restore test')
    ap.add_argument('--destination',type=Path,default=Path('restored_wq_archive'))
    ap.add_argument('--verify-only',action='store_true')
    args=ap.parse_args();m=json.loads(args.manifest.read_text());dest=args.destination.resolve()
    if args.list:
        for g in m['releases']:print(g['family'],len(g['entries']),sum(x['bytes'] for x in g['entries']))
        return
    if not args.family:ap.error('--family or --list is required')
    groups=[g for g in m['releases'] if g['family']==args.family]
    if not groups:ap.error('Unknown family')
    session=requests.Session();session.headers['User-Agent']='WQ-archive-restore'
    token=os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    if token:session.headers['Authorization']='Bearer '+token
    for group in groups:
        for row in group['entries']:
            if args.asset and row['asset']!=args.asset:continue
            path=(dest/row['restore_path']).resolve()
            if path!=dest and dest not in path.parents:raise RuntimeError('Unsafe restore path')
            if path.exists():
                if path.stat().st_size!=row['bytes'] or digest(path)!=row['sha256']:raise RuntimeError('Existing file differs; use an empty destination: '+str(path))
                print('VERIFIED_EXISTING',path);continue
            if args.verify_only:raise RuntimeError('Missing file: '+str(path))
            if not row.get('url'):raise RuntimeError('Asset upload is pending; no verified download URL: '+row['asset'])
            url=row.get('url') or 'https://github.com/'+m['repository']+'/releases/download/'+quote(group['tag'],safe='')+'/'+quote(row['asset'],safe='')
            path.parent.mkdir(parents=True,exist_ok=True);part=path.with_name(path.name+'.download-part')
            if part.exists():raise RuntimeError('Partial download already exists: '+str(part))
            h=hashlib.sha256();size=0
            with session.get(url,stream=True,timeout=(30,180)) as response:
                response.raise_for_status()
                with part.open('xb') as f:
                    for chunk in response.iter_content(1024*1024):
                        if chunk:f.write(chunk);h.update(chunk);size+=len(chunk)
                    f.flush();os.fsync(f.fileno())
            if size!=row['bytes'] or h.hexdigest()!=row['sha256']:raise RuntimeError('Downloaded file failed SHA-256 verification: '+str(part))
            part.replace(path);print('RESTORED_VERIFIED',path)

if __name__=='__main__':main()
