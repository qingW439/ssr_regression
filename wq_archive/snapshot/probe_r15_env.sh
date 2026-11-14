#!/bin/bash
set -e
echo "--- pretrained ---"
ls -1 /root/autodl-tmp/rankup_project/pretrained
echo "--- python packages ---"
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
mods=["gensim","sklearn","sentence_transformers","peft","datasets","nltk","spacy","textaugment","nlpaug","sacremoses","marian","fairseq","transformers","torch"]
for m in mods:
    try:
        mod=__import__(m); print(m, getattr(mod,"__version__","ok"))
    except Exception as e:
        print(m, "MISSING", type(e).__name__)
PY
