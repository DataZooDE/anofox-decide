PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# VCPKG setup (mirrors ../anofox-tabfm/Makefile).
ifeq ($(VCPKG_ROOT),)
export VCPKG_TOOLCHAIN_PATH ?= $(PROJ_DIR)/vcpkg_installed/$(VCPKG_TARGET_TRIPLET)/share/vcpkg/scripts/buildsystems/vcpkg.cmake
else
export VCPKG_TOOLCHAIN_PATH ?= $(VCPKG_ROOT)/scripts/buildsystems/vcpkg.cmake
endif

EXT_NAME=anofox_decide
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

# DuckDB / extension-ci-tools pins for local builds: v2.0.1 / v2.0-cyanoptera (the duckdb
# submodule). CI also builds, smoke-tests and deploys v1.5.6 (v1.5-variegata).
# Bootstrap: `make init` clones the submodules at these pins.
DUCKDB_VER ?= v2.0.1
CI_TOOLS_BRANCH ?= v2.0-cyanoptera

include extension-ci-tools/makefiles/duckdb_extension.Makefile

# `make test_release` (what CI runs) must run OUR suite below on every extension-ci-tools line. v1.5-variegata
# routes it to test_release_internal; v2.0-cyanoptera gives it its own recipe (run_tests.py over test/*), which
# skipped the Catch2 [anofox_decide] cases and the offline environment on the DuckDB 2.0 line. This recipe
# replaces that one (make reports "overriding recipe" on v2.0-cyanoptera) and keeps SKIP_TESTS working (CI sets it
# for the build outside the Docker container, where unittest cannot run).
ifeq ($(SKIP_TESTS),1)
test_release:
	@echo "Tests are skipped in this run..."
else
test_release: test_release_internal
	@:
endif

BUILD_ROOT:=$(or $(DECIDE_BUILD_ROOT),build)

# Tests always run telemetry-disabled (tabfm convention).
DECIDE_TEST_ENV = DATAZOO_DISABLE_TELEMETRY=1
# The offline suite must not depend on the developer's own API keys (they hide
# missing-key and secret-lookup bugs): unset them for everything except test-live.
DECIDE_OFFLINE_ENV = env -u TYPESAFE_API_KEY -u LIQUID_API_KEY -u CLOUDFLARE_API_TOKEN -u CLOUDFLARE_ACCOUNT_ID -u OPENAI_API_KEY -u GEMINI_API_KEY -u OPENROUTER_API_KEY -u HF_TOKEN DATAZOO_DISABLE_TELEMETRY=1

# The real-weight end-to-end suite for the in-process models; fails when weights, exports or the engine are missing
# (docs/GGML_DECIDE.md): make e2e_local
e2e_local:
	scripts/e2e_local.sh $(BUILD_ROOT)

# Default suite is offline-only: the live TypeSafe test runs exclusively via
# `make test-live` (it needs TYPESAFE_API_KEY + HTTPS egress).
test_release_internal:
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_contract.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_registry.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_catalog.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local_only.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local_engine.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_batching.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_devices.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local_access.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local_validate.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_profile.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_remote_providers.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_function_docs.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_telemetry.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_calibration_option.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_score.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_errors.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_diagnostics.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_decision.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_table.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_calibration.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_remote_config.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_anofox_contract.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql_northwind.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql_enterprise.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql_compose.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql_semantics.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_inline_peg.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_check.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_map.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_join.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_taxonomy.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_plot.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_source_session.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" "[anofox_decide]"
ifneq ($(OS),Windows_NT)
	$(DECIDE_OFFLINE_ENV) python3 scripts/broken_tls_test.py ./$(BUILD_ROOT)/release/duckdb
endif

test_debug_internal:
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_contract.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_registry.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_catalog.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local_only.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local_engine.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_batching.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_devices.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local_access.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_local_validate.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_profile.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_remote_providers.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_function_docs.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_telemetry.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_calibration_option.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_score.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_errors.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_diagnostics.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_decision.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_table.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_calibration.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_remote_config.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_anofox_contract.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql_northwind.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql_enterprise.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql_compose.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_sql_semantics.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_inline_peg.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_check.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_map.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_join.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_taxonomy.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_plot.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "test/sql/decide_source_session.test"
	$(DECIDE_OFFLINE_ENV) ./$(BUILD_ROOT)/debug/test/unittest --test-dir "$(PROJ_DIR)" "[anofox_decide]"

# Live TypeSafe E2E (DoD gate). Explicit SKIP without a key — never
# fake-green. Requires TYPESAFE_API_KEY + HTTPS egress to api.typesafe.ai.
test-live:
	if [ -z "$$TYPESAFE_API_KEY" ]; then echo "SKIP: TYPESAFE_API_KEY not set — TypeSafe live E2E not run"; else $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_remote_live.test"; fi
	if [ -z "$$LIQUID_API_KEY" ]; then echo "SKIP: LIQUID_API_KEY not set — Liquid D1 live E2E not run"; else $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_remote_live_liquid.test"; $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_sql_live_northwind.test"; $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_sql_live_enterprise.test"; $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_sql_live_compose.test"; $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_inline_peg_live.test"; $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_check_live.test"; $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_map_live.test"; $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_join_live.test"; $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_taxonomy_live.test"; $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_plot_live.test"; fi
	if [ -z "$$CLOUDFLARE_API_TOKEN" ] || [ -z "$$CLOUDFLARE_ACCOUNT_ID" ]; then echo "SKIP: CLOUDFLARE_API_TOKEN / CLOUDFLARE_ACCOUNT_ID not set — Cloudflare Clef live E2E not run"; else $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_remote_live_cloudflare.test"; fi
	if [ -z "$$OPENAI_API_KEY" ]; then echo "SKIP: OPENAI_API_KEY not set — OpenAI Decisions live E2E not run"; else $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_remote_live_openai.test"; fi
	if [ -z "$$GEMINI_API_KEY" ]; then echo "SKIP: GEMINI_API_KEY not set — Gemini Decisions live E2E not run"; else $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_remote_live_gemini.test"; fi
	if [ -z "$$MICROSOFT_DECISION_API_KEY" ] || [ -z "$$MICROSOFT_DECISION_ENDPOINT" ] || [ -z "$$MICROSOFT_DECISION_DEPLOYMENT" ]; then echo "SKIP: MICROSOFT_DECISION_* not set — Microsoft Decision live E2E not run"; else $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_remote_live_microsoft.test"; fi
	if [ -z "$$OPENROUTER_API_KEY" ]; then echo "SKIP: OPENROUTER_API_KEY not set — OpenRouter live E2E not run"; else $(DECIDE_TEST_ENV) ./$(BUILD_ROOT)/release/test/unittest --test-dir "$(PROJ_DIR)" --test-config test/configs/live.json "test/sql/decide_remote_live_openrouter.test"; fi

# anofox-visualization picks up the contract producers (#34, DoD): the built artifact next to a released
# anofox_visualization in the official DuckDB CLI. Needs network (CLI and extension download).
# VIZ_REPO=community or another extension repository to test against a different visualization build.
test_visualization:
	python3 scripts/visualization_pickup.py $(BUILD_ROOT)/release/extension/anofox_decide/anofox_decide.duckdb_extension

init:
	git submodule add -b $(CI_TOOLS_BRANCH) https://github.com/duckdb/extension-ci-tools.git extension-ci-tools || true
	git submodule add https://github.com/duckdb/duckdb.git duckdb || true
	cd duckdb && git checkout $(DUCKDB_VER) || true
