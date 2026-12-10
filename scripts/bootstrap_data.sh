#!/usr/bin/env bash
# Fetch benchmark data on a fresh node (same paths as the configs expect). Idempotent.
# Charades is under a non-commercial licence: evaluation only, do not redistribute.
set -euo pipefail
command -v aria2c >/dev/null || (apt-get update -qq && apt-get install -y -qq aria2 unzip git >/dev/null)
mkdir -p /root/ext /root/data/charades /root/indexes /root/models /root/logs
[ -d /root/ext/VERIFIED ] || git clone -q https://github.com/hlchen23/VERIFIED.git /root/ext/VERIFIED
git -C /root/ext/VERIFIED checkout -q a22cc63c6f6bd26493ff2b35718bb93e81817271
cd /root/data/charades
if [ ! -d Charades_v1_480 ] || [ "$(ls Charades_v1_480 | wc -l)" -lt 9848 ]; then
  aria2c -c -x 8 -s 8 --console-log-level=warn --summary-interval=60 \
    https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip
  unzip -q -n Charades_v1_480.zip && rm -f Charades_v1_480.zip
fi
echo "DATA_OK $(ls Charades_v1_480 | wc -l) videos"
