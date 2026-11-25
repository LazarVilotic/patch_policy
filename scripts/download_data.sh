#!/bin/bash
# Downloads Push-T + Cube datasets and the LeVJEPA checkpoint, records hashes and HF commit ids.
# Log: ~/lazar_zadatak/logs/download_data.log
LOG=~/lazar_zadatak/logs/download_data.log
mkdir -p ~/lazar_zadatak/{logs,data,checkpoints,notes}
exec > >(tee -a "$LOG") 2>&1
source ~/lazar_zadatak/env.sh
echo "=== start $(date)"

echo "=== [1/4] datasets $(date)"
cd ~/lazar_zadatak/data
huggingface-cli download gaoyuezhou/patch-policy-datasets --repo-type dataset \
    --include "pusht_dataset.zip" "cube_dataset.zip" --local-dir . \
  || echo "!!! DATASET DOWNLOAD FAILED"
ls -la *.zip

echo "=== [2/4] unzip $(date)"
for f in pusht_dataset.zip cube_dataset.zip; do
  [ -f "$f" ] && unzip -q -o "$f" && echo "unzipped $f" || echo "!!! UNZIP FAILED: $f"
done
du -sh pusht_dataset cube_dataset 2>/dev/null

echo "=== [3/4] LeVJEPA checkpoint $(date)"
cd ~/lazar_zadatak/checkpoints
huggingface-cli download galilai-group/LeVJEPA-1.5-Large --local-dir LeVJEPA-1.5-Large \
  || echo "!!! CHECKPOINT DOWNLOAD FAILED"
ls -la LeVJEPA-1.5-Large

echo "=== [4/4] hashes and HF commits $(date)"
cd ~/lazar_zadatak
sha256sum data/pusht_dataset.zip data/cube_dataset.zip | tee notes/dataset_hashes.txt
find checkpoints/LeVJEPA-1.5-Large -maxdepth 1 -type f -exec sha256sum {} \; | tee notes/checkpoint_hashes.txt
python - <<'PYEOF' | tee notes/hf_commits.txt
from huggingface_hub import HfApi
api = HfApi()
for repo, kind in [("galilai-group/LeVJEPA-1.5-Large", "model"), ("gaoyuezhou/patch-policy-datasets", "dataset")]:
    print(f"## {repo} ({kind})")
    try:
        info = api.repo_info(repo, repo_type=kind)
        print("current sha:", info.sha, " last_modified:", info.last_modified)
        for c in api.list_repo_commits(repo, repo_type=kind)[:6]:
            print(" ", c.commit_id[:12], c.created_at, "|", c.title)
    except Exception as e:
        print("!!! could not read commits:", type(e).__name__, e)
PYEOF
echo "=== done $(date)"
