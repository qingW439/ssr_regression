# ARCHIVED VERBATIM from /tmp on 2026-12-12.
# It was executed on 2026-12-02 to produce data/emobank_protocol_v2_clean.
# Paths below predate the 01-06 relocation; do not rerun against current data.
import csv
import hashlib
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
src = A / 'data/emobank_source/EmoBank/corpus/emobank.csv'
dst = A / 'data/emobank_source/EmoBank/corpus/train_only.csv'
rows = []
with open(src, newline='', encoding='utf-8') as f:
    r = csv.DictReader(f)
    fields = r.fieldnames
    for row in r:
        if row['split'].strip().lower() == 'train':
            rows.append(row)
with open(dst, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
h = hashlib.sha256(dst.read_bytes()).hexdigest()
print(len(rows), h)
