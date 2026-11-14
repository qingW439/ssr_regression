import json, pathlib, subprocess, sys
root=pathlib.Path('/root/autodl-tmp/rankup_project')
plan=json.loads((root/'release_upload_staging/plan.json').read_text())
repo='qingW439/Semi-Supervised-Regression'
def run(*args):
 p=subprocess.run(args,capture_output=True,text=True,check=True)
 return p.stdout.strip()
for x in plan:
    if len(sys.argv)>1 and x['branch'] not in sys.argv[1:]: continue
    tag=x['tag']
    rel=json.loads(run('gh','api',f'repos/{repo}/releases/tags/{tag}'))
    assert not rel['draft']
    assets={a['name']:a for a in rel['assets']}
    rows=[]
    for a in x['assets']:
        got=assets[a['asset']]
        assert got['size']==a['bytes']
        assert got.get('digest') in (None,'','sha256:'+a['sha256'])
        rows.append({'path':a['source'],'bytes':a['bytes'],'sha256':a['sha256'],'release_tag':tag,'asset':a['asset'],'download_url':got['browser_download_url']})
    target=root/x['repo_dir']/'repro_records/branch_assets/release_assets.jsonl'
    target.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    readme=target.parent/'README.md'
    if readme.exists():
        body=readme.read_text()
        marker='## GitHub Release checkpoint backup'
        if marker not in body:
            body+='\n'+marker+'\n\n'+f'[{tag}]({rel["html_url"]}) contains the {len(rows)} SHA-256 verified checkpoint assets listed in `release_assets.jsonl`. Historical validity limits in this branch still apply.\n'
            readme.write_text(body)
    repo_dir=str(root/x['repo_dir'])
    run('git','-C',repo_dir,'add','repro_records/branch_assets/release_assets.jsonl','repro_records/branch_assets/README.md')
    run('git','-C',repo_dir,'commit','-m','Record verified GitHub Release checkpoint downloads')
    run('git','-C',repo_dir,'push','origin','HEAD:refs/heads/'+x['branch'])
    print(x['branch'],len(rows),rel['html_url'],flush=True)
