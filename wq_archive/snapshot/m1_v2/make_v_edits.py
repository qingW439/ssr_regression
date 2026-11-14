#!/usr/bin/env python3
"""Controlled V edits from the training U pool (high-precision rules).

Only copula+adjective or a/an/the+adjective+noun patterns. One expression per
pair. Direction is defined on adjective valence; A/D are not annotated.
"""
import argparse, random, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project'); DATA = ROOT/'data/emobank_processed'; A = ROOT/'m1_v2_assets'

PAIRS = [
    ('good','bad'), ('great','terrible'), ('happy','sad'), ('beautiful','ugly'),
    ('nice','awful'), ('wonderful','horrible'), ('interesting','boring'),
    ('exciting','dull'), ('easy','difficult'), ('safe','dangerous'),
    ('strong','weak'), ('kind','cruel'), ('friendly','hostile'),
    ('honest','dishonest'), ('useful','useless'), ('healthy','sick'),
    ('excellent','poor'), ('amazing','awful'), ('lovely','horrible'),
    ('pleasant','unpleasant'), ('satisfied','dissatisfied'),
    ('optimistic','pessimistic'), ('calm','angry'), ('brave','cowardly'),
    ('smart','stupid'), ('successful','unsuccessful'), ('hopeful','hopeless'),
    ('proud','ashamed'), ('grateful','ungrateful'), ('comfortable','uncomfortable'),
    ('clean','dirty'), ('fresh','stale'), ('delicious','disgusting'),
    ('funny','boring'), ('impressive','disappointing'),
    ('encouraging','discouraging'), ('supportive','unsupportive'),
    ('caring','uncaring'), ('generous','selfish'), ('patient','impatient'),
    ('polite','rude'), ('responsible','irresponsible'), ('rich','poor'),
    ('peaceful','violent'), ('joyful','sorrowful'),
    ('delightful','awful'), ('fantastic','terrible'), ('superb','awful'),
    ('cheerful','gloomy'),
]
PAIR = {}
for p, n in PAIRS:
    PAIR[p] = (n, +1)
    PAIR[n] = (p, -1)

SAFE_ATTR = {'good','bad','great','terrible','beautiful','ugly','happy','sad','nice','awful',
             'wonderful','horrible','interesting','boring','exciting','dull','easy','difficult',
             'safe','dangerous','friendly','hostile','honest','dishonest','useful','useless',
             'excellent','poor','amazing','lovely','pleasant','unpleasant',
             'impressive','disappointing','delicious','disgusting','funny'}
STOPNOUN = {'of','to','and','in','for','with','that','this','it','is','was','are','were','a','an',
            'the','but','or','as','at','on','by','from','not','no','so','if','then','than','too',
            'very','more','most','less','least','such','own','same','other','another','about',
            'into','over','after','before','under','between','through','during','without','within',
            'against','among','around','because','while','when','where','which','who','whom',
            'whose','what','how','why','all','any','each','every','some','many','much','few',
            'little'}
BLOCK = ('great deal', 'good and', 'good or', 'bad and', 'bad mistake', 'good mistake',
         'kind of', 'sort of', 'great help', 'great bridge', "didn't seem was")
AMBIG_ATTR = {'great','poor','rich','strong','weak','bright','dark','cold','warm'}

ADJ = sorted(PAIR, key=len, reverse=True)
ADJ_RE = '|'.join(re.escape(x) for x in ADJ)
COP = r"is|are|was|were|feels|felt|seems|seemed|looks|looked|becomes|became"
PAT = re.compile(rf"\b(?P<cop>{COP})\s+(?P<not>not\s+)?(?P<adj>{ADJ_RE})\b", re.I)
ATTR = re.compile(rf"\b(?P<art>a|an|the)\s+(?P<adj>{ADJ_RE})\s+(?P<noun>[a-z][A-Za-z'-]*)", re.I)


def cap(orig, new):
    if orig.isupper(): return new.upper()
    if orig[0].isupper(): return new[0].upper() + new[1:]
    return new


def options(text):
    lowtext = text.lower()
    if any(b in lowtext for b in BLOCK):
        return []
    out = []; seen = set()
    for m in PAT.finditer(text):
        adj = m.group('adj'); low = adj.lower(); repl, pol = PAIR[low]
        s, e = m.start('adj'), m.end('adj'); seen.add((s, e))
        # skip if the adjective is part of a proper name
        after = text[e:e+20].lstrip()
        if after and after[0].isupper():
            continue
        has_not = m.group('not') is not None
        prefix = text[max(0, m.start('cop')):s].lower()
        if not has_not and re.search(r"\b(not|never|no|n't)\b", prefix):
            continue
        tail = text[e:e+15].lstrip()
        negation_ok = (not tail) or (not tail[0].isalnum())
        if has_not:
            if not negation_ok:
                continue
            out.append(dict(kind='negation_removed', s=s, e=e, adj=adj, repl=repl, pol=pol,
                            direction=(+1 if pol == +1 else -1), span_o=text[m.start('not'):e],
                            span_e=adj, remove_not=(m.start('not'), m.end('not'))))
        else:
            out.append(dict(kind='explicit', s=s, e=e, adj=adj, repl=repl, pol=pol,
                            direction=(-1 if pol == +1 else +1), span_o=adj,
                            span_e=cap(adj, repl), remove_not=None))
            if negation_ok and pol == +1:
                out.append(dict(kind='negation_inserted', s=s, e=e, adj=adj, repl=repl, pol=pol,
                                direction=-1, span_o=adj, span_e='not ' + adj, remove_not=None))
            if negation_ok and pol == -1:
                # litotes: "bad" -> "not bad" is a clean upward edit in natural English
                out.append(dict(kind='negation_litotes', s=s, e=e, adj=adj, repl=repl, pol=pol,
                                direction=+1, span_o=adj, span_e='not ' + adj, remove_not=None))
            if re.search(r"\b(although|though)\b", text, re.I):
                out.append(dict(kind='concession', s=s, e=e, adj=adj, repl=repl, pol=pol,
                                direction=(-1 if pol == +1 else +1), span_o=adj,
                                span_e=cap(adj, repl), remove_not=None))
    for m in ATTR.finditer(text):
        s, e = m.start('adj'), m.end('adj')
        if (s, e) in seen: continue
        adj = m.group('adj'); low = adj.lower()
        if low not in SAFE_ATTR or low in AMBIG_ATTR: continue
        noun = m.group('noun')
        if noun.lower() in STOPNOUN or len(noun) < 2 or noun[0].isupper(): continue
        prefix = text[max(0, m.start('art')-25):m.start('art')].lower()
        if re.search(r"\b(not|never|no|n't)\b", prefix):
            continue
        repl, pol = PAIR[low]
        art = m.group('art').lower()
        if (art == 'a' and repl[0].lower() in 'aeiou') or (art == 'an' and repl[0].lower() not in 'aeiou'):
            continue
        out.append(dict(kind='attributive', s=s, e=e, adj=adj, repl=repl, pol=pol,
                        direction=(-1 if pol == +1 else +1), span_o=adj,
                        span_e=cap(adj, repl), remove_not=None))
    return out


def apply(text, o):
    if o['kind'] == 'negation_removed':
        ns, ne = o['remove_not']
        return text[:ns] + text[ne:]
    if o['kind'] == 'negation_inserted':
        return text[:o['s']] + 'not ' + text[o['s']:]
    return text[:o['s']] + o['span_e'] + text[o['e']:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--out', type=Path, default=A/'v_edits_first100.csv')
    a = ap.parse_args()
    rng = random.Random(20261114)
    u_ids = np.load(A/'u_ids.npy', allow_pickle=True)
    u = pd.read_parquet(DATA/'lb500_s0/train_ulb.parquet').set_index('id')
    dev = pd.read_parquet(DATA/'dev_gold.parquet')
    banned = set(dev['text'])
    for s in (0,1,2):
        banned |= set(pd.read_parquet(DATA/f'lb500_s{s}/train_lb.parquet')['text'])
    rows = []
    for uid in u_ids:
        t = u.at[uid, 'text']
        if t in banned or not (20 <= len(t) <= 350):
            continue
        if len(re.findall(r'[.!?]', t)) > 3:
            continue
        os_ = options(t)
        if not os_:
            continue
        o = rng.choice(os_)
        edited = apply(t, o)
        if edited == t:
            continue
        rows.append(dict(source_id=uid, original=t, edited=edited,
                         span_original=o['span_o'], span_edited=o['span_e'],
                         direction=o['direction'], edit_type=o['kind'],
                         method=o['kind'] + '_rule', split='train_ulb_s0', source_seed=0))
    print('candidates', len(rows),
          'up', sum(r['direction'] == 1 for r in rows),
          'down', sum(r['direction'] == -1 for r in rows))
    up = [r for r in rows if r['direction'] == 1]
    dn = [r for r in rows if r['direction'] == -1]
    rng.shuffle(up); rng.shuffle(dn)
    nup = a.n//2; ndn = a.n - nup
    sel = []; seen = set()
    for pool, k in ((up, nup), (dn, ndn)):
        cnt = 0
        for r in pool:
            if r['source_id'] in seen: continue
            seen.add(r['source_id']); sel.append(r); cnt += 1
            if cnt >= k: break
    for r in up + dn:
        if len(sel) >= a.n: break
        if r['source_id'] in seen: continue
        seen.add(r['source_id']); sel.append(r)
    rng.shuffle(sel)
    df = pd.DataFrame(sel[:a.n])
    df['review_side'] = [rng.randint(0,1) for _ in range(len(df))]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print('wrote', a.out, len(df))
    print('types', df.edit_type.value_counts().to_dict(), 'dirs', df.direction.value_counts().to_dict())
    for _, r in df.head(12).iterrows():
        print('---', r.edit_type, r.direction)
        print('O:', r.original[:240])
        print('E:', r.edited[:240])


if __name__ == '__main__':
    main()
