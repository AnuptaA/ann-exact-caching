#!/bin/bash
# Exit 1 unless this checkout is the stored commit plus round files only (nothing else differs) and the tree is clean.
STORED=$1
[ "$(git rev-parse HEAD~1)" = "$STORED" ] || { echo "HEAD~1 is not $STORED"; exit 1; }
if git diff --name-only "$STORED" HEAD | grep -qv '^scripts/rounds/'; then
    echo "files outside scripts/rounds differ from $STORED:"
    git diff --name-only "$STORED" HEAD | grep -v '^scripts/rounds/'
    exit 1
fi
git diff --quiet HEAD || { echo "uncommitted changes to tracked files"; exit 1; }
echo "identical to $STORED outside scripts/rounds at $(git rev-parse HEAD)"
