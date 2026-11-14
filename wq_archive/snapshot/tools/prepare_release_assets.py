import json, os, pathlib
root=pathlib.Path('/root/autodl-tmp/rankup_project')
sets=[('rankup-reproduction','Semi-Supervised-Regression-rankup-repro'),('emobank-rankup-3d','Semi-Supervised-Regression-rank3d'),('emobank-ssr-rcus-3d','Semi-Supervised-Regression-rcus3d'),('emobank-strong-supervised','Semi-Supervised-Regression-strong-supervised'),('m1/avrrc-oof','Semi-Supervised-Regression-avrrc')]
out=[]
for branch,repo in sets:
    manifest=root/repo/'repro_records/branch_assets/weights.jsonl'
    slug=branch.replace('/','-')
    stage=root/'release_upload_staging'/slug
    stage.mkdir(parents=True,exist_ok=True)
    entries=[]
    for line in manifest.read_text().splitlines():
        obj=json.loads(line)
        source=(root/obj['path']).resolve(strict=True)
        assert source.is_relative_to(root)
        assert source.stat().st_size==obj['bytes']
        name=obj['sha256'][:16]+'__'+source.parent.name+'__'+source.name
        assert len(name.encode())<240
        link=stage/name
        if not link.exists(): os.link(source,link)
        assert os.path.samefile(source,link)
        entries.append({'asset':name,'source':obj['path'],'bytes':obj['bytes'],'sha256':obj['sha256']})
    assert len({x['asset'] for x in entries})==len(entries)
    out.append({'branch':branch,'repo_dir':repo,'tag':'weights-'+slug+'-20261104','commit':os.popen('git -C '+str(root/repo)+' rev-parse HEAD').read().strip(),'stage':str(stage),'assets':entries})
plan=root/'release_upload_staging'/'plan.json'
plan.write_text(json.dumps(out,indent=2)+'\n')
for x in out: print(x['branch'],x['commit'][:8],x['tag'],len(x['assets']),sum(a['bytes'] for a in x['assets']))
print('TOTAL',sum(len(x['assets']) for x in out),sum(a['bytes'] for x in out for a in x['assets']))
