# The reference build

`notebend-eval compare` and the golden tests (`tests/golden.rs`) hold every build to one frozen
**reference build**: its recorded run over the corpus (`corpus/reference`, rebuilt by
`notebend-eval reference`), its noise floor (`eval/noise_floor_summary.json`) and the golden data
of the test inputs (`testdata/golden/`). The frozen binary lives in `.reference/` (gitignored) and
is rebuilt from its tag.

| Reference | Tag | Binary | SHA-256 |
|---|---|---|---|
| `reference-v1` | `reference-v1` | `.reference/intone-v1` | `3a835eac57bc3a5fac75e685738c5b1dd509bdc7db229377d31d1617fed8625b` |

Its noise floor (9 dither seeds, 2 held out, over all 157 inputs): the control is identical to the
recorded run; each dither seed flips 111 to 143 detection decisions and changes the key on 34 to
43 inputs, the tuning on 33 to 52 and the tempo map on 29 to 36; the calibration and both held-out
seeds pass. Against its own run it passes `compare` with 0 differences.

**Held-out sets.** The tempo-truth held-out set (`tempo-truth --set holdout`, 48 scenarios) and CSD
English (`singing-truth --set csd-en`, 100 songs) are scored once per change, after the work, to
judge it; they must stay out of every test, which would make them development sets. The accuracy
floors in `tests/` use the tempo-truth dev set, Molina and CSD Korean only, and
`notebend_eval::accuracy` offers no entry for the held-out sets.

A reference changes only on evidence that the new build is at least as right where the right answer
is known. Every other build is held to the current one.

One check needs no reference: the identity render made at the input's own rate and channels must
null against the input itself (`identity.input_*`, hard checks; `eval/thresholds.toml`, `[render]`).
`reference` records the reference's own value in `run.json` and `golden` in
`testdata/golden/reference.json`, and `compare` reports it next to the candidate's, but it never
excuses a candidate. `reference-v1` nulls at -165.7 dB or below on every input.

## Changing an algorithm

A change that makes output differ from the current reference is welcome when it is measurably more
right, and only then. Conventions are not defects: which metrical level is "the tempo", or whether
a note includes its consonant. A change that can't be shown better on ground truth is held, even if
it is principled.

Before starting, restore what the measures read (`corpus/README.md`): the current reference's
recorded run, and the singing datasets for a detection change. Then judge every change:

1. **On the targeted measure, development sets only:**
   * `tempo-truth` (dev);
   * `singing-truth --set molina` and `--set csd-ko`;
   * `onset-truth`;
   * `notes-consistency` and `tempo-consistency`, averaged over several shifts that the tracker's
     0.2 s blocks don't align; a single shift moves by about ±0.05.

   Use paired differences with their bootstrap CIs, as `singing-truth` (per recording) and
   `onset-truth` (per truth, resampling clips) report them.
2. **On the gates:** the change may not make any of these worse beyond their noise.
   * `truth` (synthetic notes, keys, tuning);
   * `onset-truth`;
   * the render intents of `compare`;
   * the reference's own instability under dither: run `noise-floor` with `--seeds 3 --holdout 1
     --no-extras` on a recording of the candidate, and compare its detection flips and key, tempo
     and beat failures with the reference's.

   The dither gate is a hard gate: a change that makes the map or the key less stable under dither
   is not taken, whatever it gains elsewhere.
3. **Once, on the held-out sets, after the work:** `tempo-truth --set holdout` and `singing-truth
   --set csd-en`. A change that helps development and not the held-out set is reverted. Choosing
   between variants after looking at a held-out set uses it up for that choice; say so in the
   promotion.
4. **Bump `CACHE_FORMAT`** (`src/cache/mod.rs`) whenever detection gives a different result for the
   same audio, not only when a stored type changes. The cache key holds that number and the
   package version, not the build, so a cache written by another build would otherwise be read
   back.
5. **Promote** ([Promoting a reference](#promoting-a-reference)) once the change is merged.

## Promoting a reference

The merged build becomes `reference-vN`, with `N` one more than the current reference's:

1. Tag the merge `reference-vN`, build it and record it as in
   [Rebuilding a reference](#rebuilding-a-reference): its binary, recorded run, noise floor and
   golden data.
2. Point everything that names the reference at it (`git grep -e reference-v -e intone-v -e notebend-v`): the
   table above, `eval/thresholds.toml`, the golden binary path (`eval/src/golden/mod.rs`),
   `testdata/README.md` and the docs of the accuracy floors.
3. The accuracy floors in `tests/` record the reference's scores: record the new ones, and raise
   any floor the change has cleared.
4. Check the new reference against its own run (`compare`: 0 differences) and run
   `cargo test --release --workspace -- --include-ignored`.

The commit message of the promotion records the evidence: the measures of
[Changing an algorithm](#changing-an-algorithm), against the previous reference.

## Rebuilding a reference

`reference-v1` was built before this repository's first commit, when this was called Intone,
so its source isn't here. Its binary is kept locally, and what it found is in `testdata/golden/`.

The frozen binary is rebuilt from its tag, then its recorded run, its noise floor and the golden
data from the binary (for `reference-vN`):

```
git checkout reference-vN && cargo build --release && cp target/release/notebend .reference/notebend-vN
cargo run --release -p notebend-eval -- reference --bin .reference/notebend-vN --out corpus/reference
cargo run --release -p notebend-eval -- noise-floor --bin .reference/notebend-vN \
    --reference corpus/reference --out corpus/reports/noise-floor
cargo run --release -p notebend-eval -- golden --bin .reference/notebend-vN
```

The noise floor's defaults are 9 dither seeds, the last two held out.

The binary differs between platforms in the last bits (each platform's libm), so a reference run
recorded on one platform is the reference there; the golden data and noise floors committed here
were recorded on macOS on Apple silicon.
