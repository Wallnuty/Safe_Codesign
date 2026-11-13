#!/usr/bin/env bash
# Pull the newest checkpoint step (+ fixed_body.npz, if any) of each results run
# from the cluster into checkpoints/cluster/<run>/, for main.py and eval_design.py.
#
#   eval "$(ssh-agent -s)" && ssh-add ~/.ssh/id_ed25519   # passphrase once
#   bash cluster/pull_checkpoints.sh                       # all 21 runs (~230 MB)
#   bash cluster/pull_checkpoints.sh cd_speed_s0 nom_s0    # just these
set -euo pipefail
H=${CLUSTER:-ssnyman@146.141.21.100}
RUNS=${*:-$(echo {nom,cd_speed,cd_ff,cd_unc,fx_cd_speed,fx_cd_ff,fx_cd_unc}_s{0,1,2})}
cd "$(dirname "$0")/.."
list=$(mktemp)
trap 'rm -f "$list"' EXIT
ssh "$H" "cd MorphoSafety/checkpoints && for r in $RUNS; do
  s=\$(ls \$r 2>/dev/null | grep -E '^[0-9]+\$' | sort | tail -1)
  if [ -n \"\$s\" ]; then echo \$r/\$s; else echo \"missing: \$r\" >&2; fi
  if [ -f \$r/fixed_body.npz ]; then echo \$r/fixed_body.npz; fi
done" > "$list"
mkdir -p checkpoints/cluster
rsync -azr --info=progress2 --files-from="$list" "$H:MorphoSafety/checkpoints/" checkpoints/cluster/
echo "pulled $(grep -vc fixed_body "$list") runs into checkpoints/cluster/"
