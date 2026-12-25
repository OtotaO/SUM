#!/usr/bin/env bash
# The engine milestone demo on a synthetic lease with a deadline, an exception, a numeric condition and a later
# correction. Every step runs the real commands; nothing is staged. Needs Node 22 and Python 3.10 or later.
#   bash scripts/engine_demo.sh [WORKDIR]
set -euo pipefail
cd "$(dirname "$0")/.."
LEASE=fixtures/reading_packets/lease.md
WORK=${1:-$(mktemp -d)}
mkdir -p "$WORK"
step() { printf '\n== %s\n' "$1"; }

# A failed command is only a successful demonstration if it failed for the intended reason.
expect_result() {
  local expected=$1 marker=$2 actual=0 output
  shift 2
  output=$("$@" 2>&1) || actual=$?
  if [[ "$actual" != "$expected" || "$output" != *"$marker"* ]]; then
    printf 'Expected exit %s and "%s", got exit %s\n%s\n' "$expected" "$marker" "$actual" "$output" >&2
    return 1
  fi
  printf '%s\n' "$output"
}

step "1. Three depths of the same source (each passage is a span of the text)"
for d in 0 1 2; do
  expect_result 0 '254:334 The rent deadline moved' node scripts/sum_read.mjs read "$LEASE" --depth "$d" | sed -n '1p;/^\[/p;/^Possible corrections/,+1p'
done

step "2. What the summary depth leaves out that holds a detail (the 12 March correction is one)"
node scripts/sum_read.mjs left-out "$LEASE" --depth 1 | sed -n '1p;/^\[254-334\]/,+1p'

step "3. Source navigation: the exact text at a span, in three offset units"
node scripts/sum_read.mjs span "$LEASE" 254:334

step "4. Pin the correction inside a hard 30-word budget, then ask for one that cannot fit"
node scripts/sum_read.mjs fit "$LEASE" --words 30 --hard --pin 254:334
expect_result 1 'INFEASIBLE' node scripts/sum_read.mjs fit "$LEASE" --words 10 --hard --pin 254:334

step "5. Keep the correction, drop the superseded deadline and export the summary"
node scripts/sum_read.mjs export "$LEASE" --out "$WORK/lease.json" --depth 1 --keep 254:334 --drop 16:57

step "6. A fresh Python process checks it with its own policy: a size limit, and the hash it expects for the text,"
echo "   computed here from the recipient's own copy of the lease, not read from the packet"
HASH=$(python3 -c "import hashlib,sys; t=open(sys.argv[1],'rb').read().decode('utf-8').replace('\r\n','\n').replace('\r','\n'); print('sha256-'+hashlib.sha256(t.encode()).hexdigest())" "$LEASE")
expect_result 0 '12 March 2027' python3 scripts/reading_packet_check.py "$WORK/lease.json" --max-bytes 200000 --expect-sha256 "$HASH" --depth 1 | sed -n '1p;/^Depth/,$p'

step "7. A fresh Node process reopens it as stored and recomputes the selection"
node scripts/sum_read.mjs verify "$WORK/lease.json" | sed -n '1p'
expect_result 0 '12 March 2027' node scripts/sum_read.mjs view "$WORK/lease.json" | sed -n '1p;/^\[/p'

step "8. Tampering is refused by name in both runtimes"
sed 's/12 March 2027/19 March 2027/' "$WORK/lease.json" > "$WORK/tampered.json"
expect_result 1 'text_hash_mismatch' node scripts/sum_read.mjs verify "$WORK/tampered.json"
expect_result 1 'text_hash_mismatch' python3 scripts/reading_packet_check.py "$WORK/tampered.json"
echo "   and a recipient whose copy of the text differs refuses even a self-consistent packet:"
expect_result 1 'unexpected_text' python3 scripts/reading_packet_check.py "$WORK/lease.json" --expect-sha256 "sha256-$(printf 'another copy' | shasum -a 256 | cut -c1-64)"

step "9. A detected change: a summary that states the superseded deadline, with the correction protected"
printf 'The tenant must pay rent of $1,200 by 5 March 2027.\n' > "$WORK/stale.txt"
expect_result 1 'protected-missing' node scripts/sum_read.mjs compare "$LEASE" --candidate "$WORK/stale.txt" --protect "12 March 2027" | sed -n '1,4p;/protected-missing/p'

step "10. An uncertain result: a reworded candidate with the right deadline but the late fee and the rent cap dropped"
printf 'Rent ($1,200 a month) is now due by 12 March 2027 instead of 5 March. The deposit is returned unless rent is more than 30 days late.\n' > "$WORK/reworded.txt"
expect_result 1 'Protected: 1 of 1' node scripts/sum_read.mjs compare "$LEASE" --candidate "$WORK/reworded.txt" --protect "12 March 2027" | grep -E '^Differences|^Protected|\$50|2028'
echo "(The lexical checks cannot tell an omission a summary may make from a consequential one: a person decides.)"

step "11. Not checked is not a pass: a source over the check limit"
python3 -c "import sys; sys.stdout.write(''.join(f'Clause {i}: the tenant keeps the flat clean.\n' for i in range(3000)))" > "$WORK/long.txt"
expect_result 3 'Not checked' node scripts/sum_read.mjs compare "$WORK/long.txt" --candidate "$WORK/reworded.txt" | sed -n '1,2p'

printf '\nArtifacts in %s\n' "$WORK"
