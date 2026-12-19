#!/usr/bin/env sh
# Downloads the two arm models from MuJoCo Menagerie (Apache-2.0) into assets/.
set -e
tmp=$(mktemp -d)
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie "$tmp"
git -C "$tmp" sparse-checkout set robotstudio_so101 franka_emika_panda
mkdir -p assets
cp -r "$tmp/robotstudio_so101" "$tmp/franka_emika_panda" assets/
rm -rf "$tmp"
