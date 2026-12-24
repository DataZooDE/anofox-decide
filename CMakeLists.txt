cmake_minimum_required(VERSION 3.10...3.29)

set(TARGET_NAME anofox_decide)
set(EXTENSION_NAME ${TARGET_NAME}_extension)
set(LOADABLE_EXTENSION_NAME ${TARGET_NAME}_loadable_extension)

project(${TARGET_NAME} LANGUAGES C CXX)

# Feedback banner (header-only). Telemetry ON so a printed banner counts as a
# banner_shown event through the instance configured below.
set(DATAZOO_BANNER_TELEMETRY ON CACHE BOOL "" FORCE)
set(DATAZOO_BANNER_TELEMETRY_INCLUDE_DIR
    ${CMAKE_CURRENT_SOURCE_DIR}/posthog-telemetry/include CACHE PATH "" FORCE)
add_subdirectory(datazoo-banner)

include_directories(src/include)
# DuckDB 1.5 / 2.0 API differences (header-only). Include path only: a
# target_link_libraries() to duckdb_compat breaks DuckDB's export() of the
# extension targets. The target is for datazoo-http, which takes its include path from it.
add_subdirectory(duckdb-compat)
include_directories(duckdb-compat/include)
# The HTTP client shared with the other DataZoo extensions, see docs/design/datazoo-http-move.md. It compiles httplib into a
# namespace of its own; its client of before stays out.
set(DATAZOO_HTTP_TRANSPORT ON CACHE BOOL "" FORCE)
set(DATAZOO_OAUTH2_OLD_CLIENT OFF CACHE BOOL "" FORCE)
add_subdirectory(datazoo-http)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- Dependencies (DuckDB-bundled only; no vcpkg) ---
# HTTPS via cpp-httplib (third_party/httplib) needs system OpenSSL.
find_package(OpenSSL REQUIRED)

# The ggml engine shared with anofox-tabfm (vendor/anofox-ggml-adapter, ggml as its submodule): the in-process models run on it
# (docs/GGML_DECIDE.md).
include(${CMAKE_CURRENT_SOURCE_DIR}/vendor/anofox-ggml-adapter/cmake/anofox_ggml_adapter.cmake)

# Weight-free graphs + tensor maps from resources/ compiled into the extension.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_resources.cmake)

# --- Telemetry ---
# Build telemetry as OBJECT library to avoid link order issues with DuckDB symbols.
add_library(posthog_telemetry_obj OBJECT
    ${CMAKE_CURRENT_SOURCE_DIR}/posthog-telemetry/src/telemetry.cpp
)

target_include_directories(posthog_telemetry_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/posthog-telemetry/include
    ${CMAKE_CURRENT_SOURCE_DIR}/duckdb/src/include
    ${CMAKE_CURRENT_SOURCE_DIR}/duckdb/third_party
    ${CMAKE_CURRENT_SOURCE_DIR}/duckdb/third_party/httplib
    ${OPENSSL_INCLUDE_DIR}
)

target_compile_features(posthog_telemetry_obj PUBLIC cxx_std_17)

# --- Build ---
set(EXTENSION_SOURCES
        src/anofox_decide_extension.cpp
        src/decide_settings.cpp
        src/decide_provider.cpp
        src/decide_scalars.cpp
        src/decide_table.cpp
        src/decide_remote.cpp
        src/decide_http.cpp
        src/decide_tokenizer.cpp
        src/decide_local_nli.cpp
        src/decide_local_ggml.cpp
        src/decide_local_validate.cpp
        src/decide_metrics.cpp
        src/decide_secret.cpp
        src/decide_calibration.cpp
        src/decide_errors.cpp
        src/decide_safetensors.cpp
        src/decide_local_weights.cpp
        src/decide_catalog.cpp
        src/decide_plugin_loader.cpp
        src/decide_devices.cpp
        src/decide_accelerate.cpp
        src/decide_gpu_precompile.cpp
        src/decide_sql_literals.cpp
        src/decide_source.cpp
        src/decide_sql_catalog.cpp
        src/decide_sql_compose.cpp
        src/decide_peg_dialect.cpp
        src/decide_sql_engine.cpp
        src/decide_inline_compile.cpp
        src/decide_sql.cpp
        src/decide_stats.cpp
        src/decide_row_state.cpp
        src/decide_check.cpp
        src/decide_map.cpp
        src/decide_join.cpp
        src/decide_taxonomy.cpp
        src/decide_plot.cpp
        src/decide_contract.cpp
        ${DECIDE_BUNDLED_RESOURCES_SRC}
        ${ANOFOX_GGML_ADAPTER_SOURCES}
)

build_static_extension(${TARGET_NAME} ${EXTENSION_SOURCES})
build_loadable_extension(${TARGET_NAME} " " ${EXTENSION_SOURCES})

# Telemetry objects + include path into both extension targets.
foreach(_tgt ${EXTENSION_NAME} ${LOADABLE_EXTENSION_NAME})
    target_sources(${_tgt} PRIVATE $<TARGET_OBJECTS:posthog_telemetry_obj>)
    target_include_directories(${_tgt} PRIVATE
        ${CMAKE_SOURCE_DIR}/third_party/httplib
        ${CMAKE_SOURCE_DIR}/third_party/yyjson/include
        ${CMAKE_CURRENT_SOURCE_DIR}/posthog-telemetry/include)
    target_link_libraries(${_tgt}
        datazoo_banner
        datazoo_http_duckdb
        datazoo_http_transport
        datazoo_oauth2
        OpenSSL::SSL
        OpenSSL::Crypto
        anofox_ggml)
    add_dependencies(${_tgt} ggml)
endforeach()

# posthog-telemetry reads the machine id from the IORegistry on macOS; DuckDB
# 2.0's httplib reads the keychain (Security) when built with OpenSSL.
if(APPLE)
    target_link_libraries(${EXTENSION_NAME} "-framework IOKit" "-framework CoreFoundation" "-framework Security")
    target_link_libraries(${LOADABLE_EXTENSION_NAME} "-framework IOKit" "-framework CoreFoundation" "-framework Security")
endif()

# posthog-telemetry's machine id (GetMacAddress -> GetAdaptersInfo) needs the
# Windows IP Helper API.
if(WIN32)
    target_link_libraries(${EXTENSION_NAME} iphlpapi ws2_32)
    target_link_libraries(${LOADABLE_EXTENSION_NAME} iphlpapi ws2_32)
endif()

# GCC 14 COMDAT vs non-COMDAT conflict on Linux for DuckDB v1.5+ (see
# extension_config.cmake for the full explanation).
if(UNIX AND NOT APPLE)
    target_link_options(${EXTENSION_NAME} PUBLIC -Wl,--allow-multiple-definition)
    target_link_options(${LOADABLE_EXTENSION_NAME} PRIVATE -Wl,--allow-multiple-definition)
endif()

# --- C++ unit tests (Catch2, compiled into DuckDB's test/unittest binary) ---
#
# Same deferred pattern as tabfm: this CMakeLists is processed via
# add_subdirectory() before duckdb/test/ creates the `unittest` target.
set(DECIDE_CPP_TEST_SOURCES
    test/cpp/test_decide_stub.cpp
    test/cpp/test_decide_remote.cpp
    test/cpp/test_decide_remote_http.cpp
    test/cpp/test_decide_concurrency.cpp
    test/cpp/test_decide_wire.cpp
    test/cpp/test_decide_http.cpp
    test/cpp/test_decide_docs.cpp
    test/cpp/test_decide_cloudflare.cpp
    test/cpp/test_decide_openai.cpp
    test/cpp/test_decide_gemini.cpp
    test/cpp/test_decide_microsoft.cpp
    test/cpp/test_decide_openrouter.cpp
    test/cpp/test_decide_secret.cpp
    test/cpp/test_decide_tokenizer.cpp
    test/cpp/test_decide_local.cpp
    test/cpp/test_decide_local_only.cpp
    test/cpp/test_decide_batching.cpp
    test/cpp/test_decide_calibration.cpp
    test/cpp/test_decide_catalog.cpp
    test/cpp/test_decide_plugin.cpp
    test/cpp/test_decide_sql_literals.cpp
    test/cpp/test_decide_source_session.cpp
    test/cpp/test_decide_sql_catalog.cpp
    test/cpp/test_decide_sql_compose.cpp
    test/cpp/test_decide_peg_dialect.cpp
    test/cpp/test_decide_sql.cpp
    test/cpp/test_decide_inline_compile.cpp
    test/cpp/test_decide_stats.cpp
    test/cpp/test_decide_row_state.cpp
    test/cpp/test_decide_check.cpp
    test/cpp/test_decide_map.cpp
    test/cpp/test_decide_join.cpp
    test/cpp/test_decide_taxonomy.cpp
    test/cpp/test_decide_plot.cpp
    test/cpp/test_decide_tournament.cpp
)
if(NOT CLANG_TIDY AND NOT EMSCRIPTEN AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.19")
    # GPU plugin fixtures. The real backends need hardware CI does not have, which would leave the loader (the
    # trust boundary: a wrong ABI is undefined behaviour, not a wrong answer) and everything behind it untested.
    # These stand in for them: real shared libraries, one correct and one built with a deliberately wrong ABI.
    add_library(anofox_decide_fake_plugin SHARED test/cpp/plugin_fixture/fake_plugin.cpp)
    target_include_directories(anofox_decide_fake_plugin PRIVATE "${ANOFOX_GGML_ADAPTER_INCLUDE_DIR}")
    target_compile_features(anofox_decide_fake_plugin PRIVATE cxx_std_17)
    set_target_properties(anofox_decide_fake_plugin PROPERTIES POSITION_INDEPENDENT_CODE ON)

    add_library(anofox_decide_fake_plugin_bad_abi SHARED test/cpp/plugin_fixture/fake_plugin.cpp)
    target_include_directories(anofox_decide_fake_plugin_bad_abi PRIVATE "${ANOFOX_GGML_ADAPTER_INCLUDE_DIR}")
    target_compile_features(anofox_decide_fake_plugin_bad_abi PRIVATE cxx_std_17)
    target_compile_definitions(anofox_decide_fake_plugin_bad_abi PRIVATE DECIDE_FAKE_PLUGIN_BAD_ABI=1)
    set_target_properties(anofox_decide_fake_plugin_bad_abi PROPERTIES POSITION_INDEPENDENT_CODE ON)

    add_library(anofox_decide_unittest_tests OBJECT ${DECIDE_CPP_TEST_SOURCES})
    add_dependencies(anofox_decide_unittest_tests anofox_decide_fake_plugin anofox_decide_fake_plugin_bad_abi)
    target_compile_definitions(anofox_decide_unittest_tests PRIVATE
        DECIDE_FAKE_PLUGIN_PATH="$<TARGET_FILE:anofox_decide_fake_plugin>"
        DECIDE_FAKE_PLUGIN_BAD_ABI_PATH="$<TARGET_FILE:anofox_decide_fake_plugin_bad_abi>")
    target_compile_features(anofox_decide_unittest_tests PRIVATE cxx_std_17)
    target_include_directories(anofox_decide_unittest_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src/include
        "${ANOFOX_GGML_ADAPTER_INCLUDE_DIR}"
        ${CMAKE_CURRENT_SOURCE_DIR}/posthog-telemetry/include
        ${CMAKE_SOURCE_DIR}/third_party/catch
        ${CMAKE_SOURCE_DIR}/third_party/miniz
        ${CMAKE_SOURCE_DIR}/third_party/yyjson/include
        ${CMAKE_SOURCE_DIR}/third_party/httplib
        ${OPENSSL_INCLUDE_DIR}
    )
    target_link_libraries(anofox_decide_unittest_tests PRIVATE duckdb_static datazoo_http_transport datazoo_oauth2
        OpenSSL::SSL OpenSSL::Crypto)

    # Keep the link dependencies of datazoo-http and OpenSSL (platform-specific) and imported-target scope for the deferred hookup.
    add_library(anofox_decide_test_tls INTERFACE)
    target_link_libraries(anofox_decide_test_tls INTERFACE datazoo_http_transport datazoo_oauth2 OpenSSL::SSL OpenSSL::Crypto)

    function(anofox_decide_register_cpp_tests)
        if(TARGET unittest)
            target_sources(unittest PRIVATE $<TARGET_OBJECTS:anofox_decide_unittest_tests>)
            add_dependencies(unittest anofox_decide_fake_plugin anofox_decide_fake_plugin_bad_abi)
            # TARGET_OBJECTS alone does not propagate the test library's link dependencies.
            set_property(TARGET unittest APPEND PROPERTY LINK_LIBRARIES anofox_decide_test_tls)
        endif()
    endfunction()
    cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL anofox_decide_register_cpp_tests)
endif()

# --- GPU backend plugins ---
# The CUDA, ROCm and MLX plugins are anofox-ggml-adapter's (vendor/anofox-ggml-adapter), built and released from its repository;
# decide_accelerate() downloads them. Nothing here builds a plugin.

# --- Installation ---

install(
  TARGETS ${EXTENSION_NAME}
  EXPORT "${DUCKDB_EXPORT_SET}"
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")

install(
  TARGETS ${LOADABLE_EXTENSION_NAME}
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
