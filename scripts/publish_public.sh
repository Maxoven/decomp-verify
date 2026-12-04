#!/bin/bash
# Publish the code, data and results to the public repository (https://github.com/Maxoven/decomp-verify)
# as one new commit on top of its own history. The working repository stays private: the thesis documents
# (top-level *.docx and *.pdf) and the working history are not published.
#
#     git remote add public https://github.com/Maxoven/decomp-verify.git    (once)
#     scripts/publish_public.sh "What changed"
#
# The public commits are written with git plumbing from the committed state of HEAD, so the working tree
# and the index are not touched. Author and committer are the GitHub no-reply address.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

REMOTE=public
BRANCH=public
MSG="${1:-Update from the working repository}"
export GIT_AUTHOR_NAME="Maxoven"
export GIT_AUTHOR_EMAIL="70879922+Maxoven@users.noreply.github.com"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME"
export GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"

if ! git diff --quiet HEAD; then
    echo "note: uncommitted changes are not published (only what is committed in HEAD)" >&2
fi

TMP_INDEX="$(mktemp -u)"
export GIT_INDEX_FILE="$TMP_INDEX"
git read-tree HEAD
git ls-files -z -- ':(glob)*.docx' ':(glob)*.pdf' | xargs -0 git rm -q --cached --
if git ls-files | grep -q -i -E '\.(docx|pdf)$|(^|/)\.env'; then
    echo "refusing to publish: a document or .env file is still in the tree" >&2
    rm -f "$TMP_INDEX"
    exit 1
fi
TREE="$(git write-tree)"
rm -f "$TMP_INDEX"
unset GIT_INDEX_FILE

PARENT="$(git rev-parse -q --verify "refs/heads/$BRANCH" || true)"
if [ -n "$PARENT" ]; then
    if [ "$(git rev-parse "$PARENT^{tree}")" = "$TREE" ]; then
        echo "nothing new to publish"
        exit 0
    fi
    COMMIT="$(git commit-tree "$TREE" -p "$PARENT" -m "$MSG")"
else
    COMMIT="$(git commit-tree "$TREE" -m "$MSG")"
fi
git update-ref "refs/heads/$BRANCH" "$COMMIT"
git push "$REMOTE" "$BRANCH:main"
echo "published $COMMIT"
