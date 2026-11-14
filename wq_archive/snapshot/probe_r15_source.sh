#!/bin/bash
set -e
echo "--- source tree ---"
find /root/autodl-tmp/rankup_project/data/emobank_source/EmoBank -maxdepth 2 -type f | head -40
echo "--- dirs ---"
find /root/autodl-tmp/rankup_project/data/emobank_source/EmoBank -maxdepth 2 -type d | head -20
echo "--- sizes ---"
du -sh /root/autodl-tmp/rankup_project/data/emobank_source/EmoBank/*
