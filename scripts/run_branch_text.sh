#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
profile="${1:-pilot}"
branch_python="${BRANCH_PYTHON:-python}"
case "$profile" in
  pilot) branch_vocab=2048; branch_nodes=128; branch_device=cpu ;;
  scale) branch_vocab=8192; branch_nodes=512; branch_device=cuda ;;
  *) echo 'Usage: scripts/run_branch_text.sh [pilot|scale]' >&2; exit 2 ;;
esac
branch_data="data/external/branch-bpe-${branch_vocab}"
branch_output="runs/branch-text-${profile}"
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"

"$branch_python" - "$profile" <<'PY'
import sys, torch, tokenizers
if sys.argv[1] == 'scale' and not torch.cuda.is_available():
    raise SystemExit('The scale profile requires a CUDA/ROCm PyTorch GPU installation.')
print({'torch': torch.__version__, 'tokenizers': tokenizers.__version__})
PY

# Reuse the repository's pinned checksums. Leave the test split untouched.
"$branch_python" - <<'PY'
import pathlib, runpy, urllib.request
source = runpy.run_path('scripts/download_wikitext2.py')
root = pathlib.Path('data/external/wikitext-2')
root.mkdir(parents=True, exist_ok=True)
for filename in ('train.txt', 'valid.txt'):
    target = root / filename
    expected = source['FILES'][filename]
    if not target.exists():
        temporary = target.with_suffix('.download')
        with urllib.request.urlopen(f"{source['BASE_URL']}/{filename}", timeout=60) as response:
            temporary.write_bytes(response.read())
        if source['checksum'](temporary) != expected:
            raise RuntimeError(f'checksum mismatch for {filename}')
        temporary.replace(target)
    if source['checksum'](target) != expected:
        raise RuntimeError(f'existing data has an unexpected checksum: {target}')
    print(f'verified {target}')
PY

if [[ ! -f "$branch_data/manifest.json" ]]; then
  "$branch_python" -m trlm.text_data --source data/external/wikitext-2 \
    --out "$branch_data" --vocab-size "$branch_vocab" --node-count "$branch_nodes"
fi

"$branch_python" - "$branch_data" "$branch_vocab" "$branch_nodes" <<'PY'
import json, pathlib, sys
from trlm.text_data import digest
root = pathlib.Path(sys.argv[1])
manifest = json.loads((root / 'manifest.json').read_text())
assert manifest['vocab_size'] == int(sys.argv[2]), 'cached vocabulary mismatch'
assert manifest['node_count'] == int(sys.argv[3]), 'cached graph vocabulary mismatch'
for split in ('train', 'valid'):
    assert manifest['sources'][split]['sha256'] == digest(pathlib.Path(f'data/external/wikitext-2/{split}.txt'))
PY

"$branch_python" -m trlm.branch_train --config "configs/branch_text_${profile}.json" \
  --data "$branch_data" --output "$branch_output" --device "$branch_device" \
  --threads "${BRANCH_THREADS:-4}" --resume
