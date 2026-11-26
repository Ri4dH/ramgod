#!/bin/sh
# Recreate the sample texts in data/ that the expert traces in data/traces/ were made from.
# They aren't stored in the repo because they carry their own licenses:
#   prose.txt  first 8,000 characters of two English Wikipedia articles (CC BY-SA 4.0)
#   code.txt   Python's json/decoder.py (PSF License), from your local python3
#   docs.txt   the zsh man page (zsh license), from your local man pages
set -e
cd "$(dirname "$0")/../data"
: > prose.txt
for t in Western_honey_bee History_of_the_bicycle; do
  curl -sSL --max-time 60 -A "ramgod-sample-texts/0.1" \
    "https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&titles=$t" |
    python3 -c 'import json,sys;d=json.load(sys.stdin);print(next(iter(d["query"]["pages"].values()))["extract"])' |
    head -c 8000 >> prose.txt
  printf '\n\n' >> prose.txt
done
head -c 16000 "$(python3 -c 'import json,os;print(os.path.dirname(json.__file__))')/decoder.py" > code.txt
man -P cat zsh | col -b | head -c 16000 > docs.txt
wc -c prose.txt code.txt docs.txt
