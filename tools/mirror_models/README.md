# Rebuild the decide model mirror

This standard-library Python tool prepares `datazoo/anofox-decide-models` for an orchestrator to upload.
It does not upload or convert weights. Run from the repository root:

```sh
python3 tools/mirror_models/rebuild.py \
  --output /home/jr/Projects/datazoo/hf-staging/anofox-decide-models
python3 tools/mirror_models/rebuild.py --verify-only \
  --output /home/jr/Projects/datazoo/hf-staging/anofox-decide-models
```

The output must be outside this repository. `sources.json` pins upstream commits, file paths, sizes and
SHA-256 digests. Runtime files match `src/decide_catalog.cpp`. The builder reuses verified files from
`~/.cache/anofox-decide/<model>/<upstream-revision-prefix>` and optional source snapshots under
`~/.cache/anofox-decide-mirror-sources/<upstream-repo>/<full-revision>/<source-path>`.
Override these roots with `--cache-dir` and `--source-cache`. Otherwise it downloads the exact pinned
public upstream URL, streaming files without loading weights into memory. No token is read or sent.
`--offline` requires all missing payloads to be cached. A size/hash mismatch is terminal.

Rebuilding the same sources produces identical file bytes and a sorted manifest with no timestamps or
machine-specific paths. Existing staging payloads are verified and reused; unexpected files are rejected
rather than silently included or deleted. `--verify-only` checks the exact file set, source hashes,
generated metadata and manifest without writing. The printed inventory also hashes the manifest itself.

Each model folder contains weights, tokenizer/config sidecars, `UPSTREAM_README.md` (the unchanged original
model card), `README.md`, `LICENSE`, and `NOTICE`. Additional Julia configuration and provenance sidecars
are retained. The root contains `README.md`, `LICENSE`, `NOTICE`, and `manifest.json`. Every payload file
has a size and hash in the manifest, with its source path where applicable. The manifest excludes itself
to avoid a circular hash. All HF model cards use an HTTPS `license_link`.

The pinned upstream model cards declare Apache-2.0; those snapshots do not contain separate LICENSE or
NOTICE files. `Apache-2.0.txt` is the unmodified SPDX license-list-data v3.27.0 text, with its source and
hash in the lock. The supplied notices identify Supersonic Labs and ConvAI Innovations, retain their
original cards, and describe DataZoo's path reorganization. No weight modifications are made.

Julia-1 stays F32; the pinned Laya files actually contain F16 tensors, widened losslessly to fp32 at load
(they are not BF16). The extension already embeds the weight-free graphs and tensor maps, so no conversion
runs on first use. Quantized variants are excluded: Phase 6 changed 19/400, 8/400 and 1/48 ticket decisions
for Julia-1, Laya multilingual and Laya typed-decisions respectively, failing the zero-change gate.

Test the staged files directly:

```sql
SET anofox_decide_mirror_base_url = 'file:///home/jr/Projects/datazoo/hf-staging/anofox-decide-models';
CALL decide_download('julia-1');
CALL decide_download('laya-multilingual');
CALL decide_download('laya-typed-decisions');
```

Consumers retain the original upstream cache revision. Before release, the orchestrator must upload,
record the resulting commit, and replace `TODO_HF_MIRROR_COMMIT` in `DecideDefaultMirrorBaseURL()` and the
settings documentation. Never use `main`. The staged manifest has `hf_revision: null` because it cannot
embed the commit that contains itself. The extension's commit pin is the consumer's authority.
