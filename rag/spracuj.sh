#!/bin/bash
# Spracuje dokumenty zo zoznam_$1.txt na jednej GPU (pracovník $1 = 0..3).
# Hotové dokumenty preskočí, takže úlohu možno po prerušení spustiť znova.
IFS=, read -ra GPU <<< "$CUDA_VISIBLE_DEVICES"
export CUDA_VISIBLE_DEVICES=${GPU[$1]}
while read -r f; do
    [ -z "$f" ] && continue
    n=$(basename "$f"); n=${n%.*}          # názov bez prípony (.pdf aj .PDF)
    if [ -f "md/$n/$n.md" ]; then echo "preskakujem $n"; continue; fi
    echo "=== $(date +%H:%M) GPU $1: $n"
    marker_single "$f" --output_dir md --output_format markdown --paginate_output
done < zoznam_$1.txt
echo "=== $(date +%H:%M) GPU $1: hotovo"
