import json, pathlib, subprocess, sys, time
root=pathlib.Path('/root/autodl-tmp/rankup_project')
plan=json.loads((root/'release_upload_staging/plan.json').read_text())
repo='qingW439/Semi-Supervised-Regression'
order=['emobank-rankup-3d','emobank-ssr-rcus-3d','rankup-reproduction','emobank-strong-supervised','m1/avrrc-oof']
log=root/'release_upload_staging/progress.jsonl'
def gh(*args,timeout=120):
    p=subprocess.run(['gh',*args],capture_output=True,text=True,timeout=timeout)
    if p.returncode: raise RuntimeError('gh '+ ' '.join(args[:4]) +' failed: '+p.stderr[-700:])
    return p.stdout
def record(obj):
    with log.open('a') as f: f.write(json.dumps(obj)+'\n')
    print(json.dumps(obj),flush=True)
def release(tag):
    entries=json.loads(gh('api',f'repos/{repo}/releases?per_page=100'))
    return next((r for r in entries if r['tag_name']==tag),None)
for branch in order:
    x=next(x for x in plan if x['branch']==branch)
    tag=x['tag']
    head=subprocess.check_output(['git','-C',str(root/x['repo_dir']),'rev-parse','HEAD'],text=True).strip()
    assert subprocess.run(['git','-C',str(root/x['repo_dir']),'merge-base','--is-ancestor',x['commit'],head]).returncode==0,(branch,head,x['commit'])
    rel=release(tag)
    if rel is None:
        notes=root/'release_upload_staging'/f'{tag}.md'
        notes.write_text(f'Checkpoint backup for `{branch}` at commit `{head}`.\n\nSource paths, sizes, and SHA-256 digests are recorded in `repro_records/branch_assets/weights.jsonl` on that branch. Asset names begin with the first 16 SHA-256 characters. Experiment validity limitations are documented in that branch.\n')
        gh('release','create',tag,'-R',repo,'--target',head,'--draft','--title',f'Weights: {branch} (2026-11-04)','--notes-file',str(notes))
        for _ in range(12):
            rel=release(tag)
            if rel is not None: break
            time.sleep(2)
        assert rel is not None
        record({'event':'created_draft','branch':branch,'tag':tag,'url':rel['html_url']})
    assert rel['target_commitish'] in (head,x['commit'],branch),rel['target_commitish']
    assets={a['name']:a for a in rel['assets']}
    for item in x['assets']:
        name=item['asset']
        existing=assets.get(name)
        if existing and existing['size']==item['bytes'] and existing.get('digest') in (None,'','sha256:'+item['sha256']):
            record({'event':'verified_existing','branch':branch,'asset':name})
            continue
        path=pathlib.Path(x['stage'])/name
        assert path.stat().st_size==item['bytes']
        for attempt in range(1,4):
            try:
                gh('release','upload',tag,str(path),'--clobber','-R',repo,timeout=1800)
                break
            except Exception as e:
                record({'event':'upload_retry','branch':branch,'asset':name,'attempt':attempt,'error':str(e)[-300:]})
                if attempt==3: raise
                time.sleep(20*attempt)
        rel=release(tag)
        assets={a['name']:a for a in rel['assets']}
        got=assets.get(name)
        assert got and got['size']==item['bytes'],(name,got)
        assert got.get('digest') in (None,'','sha256:'+item['sha256']),(name,got.get('digest'))
        record({'event':'uploaded','branch':branch,'asset':name,'bytes':item['bytes'],'url':got['browser_download_url']})
    assert len([a for a in x['assets'] if a['asset'] in assets])==len(x['assets'])
    if rel['draft']:
        gh('api','--method','PATCH',f'repos/{repo}/releases/{rel["id"]}','-F','draft=false')
    rel=release(tag)
    assert rel and not rel['draft']
    record({'event':'published','branch':branch,'tag':tag,'url':rel['html_url'],'assets':len(x['assets'])})
print('ALL_RELEASES_COMPLETE',flush=True)
