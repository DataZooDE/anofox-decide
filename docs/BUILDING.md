# Building from source

Clone with submodules (`git clone --recurse-submodules`; they include the shared `posthog-telemetry`,
`datazoo-banner` and `datazoo-http` libraries), then:

```bash
# vcpkg is required: vcpkg.json depends on openssl and zlib. The in-process engine (ggml) is vendored and built with the extension.
git clone https://github.com/microsoft/vcpkg && ./vcpkg/bootstrap-vcpkg.sh -disableMetrics
export VCPKG_TOOLCHAIN_PATH=$PWD/vcpkg/scripts/buildsystems/vcpkg.cmake

GEN=ninja make release                # release build
make test_release                     # offline suite: SQL tests + Catch2 (no network, no weights)
make test-live                        # live TypeSafe + Liquid D1 tests; SKIP without TYPESAFE_API_KEY / LIQUID_API_KEY
./build/release/test/unittest --test-dir "$PWD" test/sql/decide_contract.test       # a single file
```

Without `VCPKG_TOOLCHAIN_PATH` the configure step stops with a cascade of CMake errors in which only the
first line is the real cause (`Could not find toolchain file: .../vcpkg_installed//share/vcpkg/...`); the
"no build program" and "compiler not set" lines after it are consequences, reported even when Ninja and the
compilers are installed. For this vcpkg route, use CMake (3.19 or newer to build the bundled C++ unit tests), a C++17
toolchain, and vcpkg.

Alternatively, a Linux development build can use installed system OpenSSL and zlib directly:

```bash
cmake -S duckdb -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDUCKDB_EXTENSION_CONFIGS="$PWD/extension_config.cmake" -DBUILD_UNITTESTS=ON
cmake --build build/release --target unittest duckdb -j 8
make test_release
python3 -m unittest discover -s tools/mirror_models -p 'test_*.py'
```

The test runner must run in the extension root to find its fixtures. The Makefile and `e2e_local.sh`
pass `--test-dir` explicitly; supply it when invoking `unittest` directly. Mirror tests use local HTTP
servers and tiny file fixtures, with no Hugging Face access. See the
[staging rebuild instructions](../tools/mirror_models/README.md) to verify real mirrored artifacts.

A locally built extension is unsigned: start DuckDB with `duckdb -unsigned` and
`LOAD '/path/to/anofox_decide.duckdb_extension';`, or use the `duckdb` binary from `build/release`, which
has the extension linked in.

Some tests need model weights or a network and warn-and-pass without them: Catch2 `[tokenizer]` goldens
(`JULIA_WEIGHTS_DIR`, `LAYA_TYPED_DIR`), `[local]` real graphs (`JULIA_ONNX`, `LAYA_MULTILINGUAL_DIR` +
`LAYA_ONNX`, `LAYA_TYPED_DIR` + `LAYA_TYPED_ONNX`), and the export pytest in `tools/export_julia`
(`JULIA_WEIGHTS_DIR`, `JULIA_SRC_MODEL`, `JULIA_ONNX`). Run the suite with `TYPESAFE_API_KEY` and
`LIQUID_API_KEY` unset, as CI does, so tests do not depend on your own key. Tests always run with
`DATAZOO_DISABLE_TELEMETRY=1` (the Makefile does this).

With cached models and exports, run `scripts/e2e_local.sh build` using the environment in
[GGML_DECIDE.md](GGML_DECIDE.md). This strict runner rejects missing weights and skipped
real-weight C++ tests. On a busy shared host, DuckDB's existing `DUCKDB_TEST_CONFIG` can point to a
JSON file containing `{"max_threads": 1}` to limit SQL inference threads without changing the corpus
or assertions. Use an idle host for reliable latency/RSS comparisons.

## The Claude Code skills

The Claude Code plugin is in [`plugins/anofox-decide/`](../plugins/anofox-decide/README.md): one `SKILL.md` per
skill, with the marketplace entry in `.claude-plugin/marketplace.json` at the repository root. To try your
edits, start Claude Code with `claude --plugin-dir ./plugins/anofox-decide`. The `[docs]` Catch2 tests
(`test/cpp/test_decide_docs.cpp`) treat the skills like the documentation, with these additions:

- Every SQL block of a skill **runs** against the static extension, blocks in order with one database per skill,
  so write them for the `stub` model. A block that needs a key, the network, a GPU or files on disk starts with
  `-- needs: <what>`. Such a block is only parsed.
- Every `decide_*` name a skill writes in backticks, or names in its frontmatter `description`, must exist, and
  every public `decide_*` function must appear in at least one skill. A new function therefore needs a line in a skill.
- Each skill's `name` matches its folder, and the `version` of `plugin.json` and of every skill equals the release.
- Link to the documentation with `https://github.com/DataZooDE/anofox-decide/blob/main/...` URLs: an installed
  plugin is copied out of the repository, so relative links would not resolve.

## Releases

Releases are calendar-versioned tags (`vYYYY.MM.DD`); see [CHANGELOG.md](../CHANGELOG.md). The version strings
to bump: `vcpkg.json`, `src/anofox_decide_extension.cpp`, `DECIDE_PLUGIN_RELEASE_TAG` in
`src/include/decide_plugin_artifacts.hpp`, the status line in `README.md`, and the Claude Code plugin
(`plugins/anofox-decide/.claude-plugin/plugin.json` and the `version:` line of every
`plugins/anofox-decide/skills/*/SKILL.md`). The docs tests fail when the plugin's versions lag behind.

The GPU plugins are anofox-ggml-adapter's, built and released from [its repository](https://github.com/DataZooDE/anofox-ggml-adapter);
see [GPU_BACKENDS.md](GPU_BACKENDS.md).
