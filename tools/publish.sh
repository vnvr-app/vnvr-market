#!/usr/bin/env bash
# Copies the model files of merged models to the release "models" and writes
# index.json to the branch "index", which VNVR reads. Runs on main only.
# A file already in the release is never replaced: another one needs a version.
set -euo pipefail
: "${GH_REPO:?}" "${GITHUB_SERVER_URL:=https://github.com}"
work=$(mktemp -d)
mkdir "$work/sizes" "$work/files"
gh release view models >/dev/null 2>&1 || gh release create models --title "Model files" --notes "Model files of the market. VNVR downloads them from here."
gh release view models --json assets -q '.assets[] | [.name, .size, (.digest // "")] | @tsv' > "$work/assets"
for d in models/*/; do
  id=$(basename "$d")
  name="$id-$(jq -r .version "$d/vnvr-model.json").onnx"
  sha=$(jq -r .sha256 "$d/vnvr-model.json")
  line=$(awk -F'\t' -v n="$name" '$1 == n' "$work/assets")
  if [ -n "$line" ]; then
    digest=$(cut -f3 <<<"$line")
    if [ -n "$digest" ] && [ "$digest" != "sha256:$sha" ]; then
      echo "$name is in the release with another content: raise the version" >&2
      exit 1
    fi
    cut -f2 <<<"$line" > "$work/sizes/$id"
    continue
  fi
  python3 tools/market.py fetch --root . --id "$id" --out "$work/files/$name" > "$work/sizes/$id"
  gh release upload models "$work/files/$name"
  echo "published $name"
done
python3 tools/market.py index --root . --files "$GITHUB_SERVER_URL/$GH_REPO/releases/download/models/" --sizes "$work/sizes" --out "$work/index.json"
blob=$(git hash-object -w "$work/index.json")
tree=$(printf '100644 blob %s\tindex.json\n' "$blob" | git mktree)
if git fetch -q origin index 2>/dev/null; then
  [ "$(git rev-parse FETCH_HEAD^{tree})" = "$tree" ] && { echo "index unchanged"; exit 0; }
  commit=$(git commit-tree "$tree" -p FETCH_HEAD -m "Index of ${GITHUB_SHA:-main}")
else
  commit=$(git commit-tree "$tree" -m "Index of ${GITHUB_SHA:-main}")
fi
git push origin "$commit:refs/heads/index"
