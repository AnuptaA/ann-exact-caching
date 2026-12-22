#!/bin/bash
# Fetch SPACEV1B vectors_1..3.bin (microsoft/SPTAG, datasets/SPACEV1B, Git LFS) over HTTPS.
# A piece is renamed into place only after its size and SHA-256 match, so an existing piece is complete.
# usage: fetch_pieces.sh <dest dir>
set -u
DEST=${1:?dest dir}
SIZE=4294967295
mkdir -p "$DEST"
SHA_1=802f735e6bd1472bacdd93eedf8d1305291659117c2b5e3ca9ac38feb89509af
SHA_2=c8f772d430aa817bbd60319486dce7390924a7b71c3038312c89ab93a6382d43
SHA_3=787c77685a1603d4aa7f2b4b7f9e19ddff2d828ea21554aca52c82e8d7a6a755

sha256() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

for i in 1 2 3; do
  final="$DEST/vectors_$i.bin"
  [ -f "$final" ] && continue
  want_var="SHA_$i"
  want=${!want_var}
  ok=0
  for url in \
    "https://media.githubusercontent.com/media/microsoft/SPTAG/main/datasets/SPACEV1B/vectors.bin/vectors_$i.bin" \
    "https://huggingface.co/datasets/jkhe/spacev1b/resolve/main/vectors.bin/vectors_$i.bin"; do
    part="$final.part"
    for try in 1 2 3; do
      curl -fL --retry 5 --retry-delay 15 -C - -o "$part" "$url" && break
      sleep 30
    done
    got_size=$(stat -c %s "$part" 2>/dev/null || stat -f %z "$part" 2>/dev/null || echo 0)
    if [ "$got_size" = "$SIZE" ] && [ "$(sha256 "$part")" = "$want" ]; then
      mv "$part" "$final"
      ok=1
      break
    fi
    echo "piece $i from $url: size $got_size or checksum wrong, discarding"
    rm -f "$part"
  done
  [ "$ok" = 1 ] || { echo "piece $i could not be fetched"; exit 1; }
  echo "piece $i ok"
done
