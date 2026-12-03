#!/bin/bash
# Brings the cluster's code up to date with GitHub, from the laptop (Git Bash):
#     git push                         # first: the cluster pulls from GitHub, not from the laptop
#     bash hpc/sync_to_hpc.sh          # git pull on the cluster, and copy hpc/config.local there
#     bash hpc/sync_to_hpc.sh -n       # dry run: only list the commits the cluster would get
# The cluster's ~/dna-splicing is a git clone of the repo. Its data/, results/ and logs/ sit next to
# the code, outside git, and are never touched by this script.
# Only committed and pushed code reaches the cluster: the script stops if this laptop has commits
# that are not on GitHub yet. Uncommitted changes stay on the laptop.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/config.local" ] || { echo "missing hpc/config.local (copy hpc/config.local.example)"; exit 1; }
source "$HERE/config.local"
TARGET="${HPC_SSH:-$HPC_USER@$HPC_HOST}"
DRY=0; [ "${1:-}" = "-n" ] && DRY=1

cd "$HERE"
git fetch -q origin
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
AHEAD="$(git rev-list --count "origin/$BRANCH..HEAD" 2>/dev/null || echo "?")"
if [ "$AHEAD" != "0" ]; then
    echo "this laptop has $AHEAD commit(s) on $BRANCH that are not on GitHub: git push first"; exit 1
fi
[ -z "$(git status --porcelain)" ] || echo "note: uncommitted changes on the laptop are not sent"

if [ "$DRY" = 1 ]; then
    ssh "$TARGET" "cd $HPC_DIR && git fetch -q origin && git log --oneline HEAD..origin/$BRANCH" \
        2> >(grep -v -e bash-completion -e slurm_completion -e 'Missing required source' >&2)
    exit 0
fi
ssh "$TARGET" "cd $HPC_DIR && git pull --ff-only -q origin $BRANCH && git log -1 --format='cluster now at %h %s'" \
    2> >(grep -v -e bash-completion -e slurm_completion -e 'Missing required source' >&2)
# submit.sh on the cluster reads the email address from here; it is git-ignored, so git can't bring it
scp -q "$HERE/config.local" "$TARGET:$HPC_DIR/02_dna-splicing-pipeline/hpc/config.local"
echo "copied hpc/config.local"
