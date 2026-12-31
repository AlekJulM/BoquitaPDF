cmake_minimum_required(VERSION 3.22)
project(boquitapdf VERSION 3.3.0 LANGUAGES C)

option(BOQUITA_BUILD_CLI "Build standalone boquitapdf CLI" ON)
option(BOQUITA_BUILD_TESTS "Build and register mathematical regression tests" OFF)
option(BOQUITA_LTO "Enable IPO/LTO in Release builds" OFF)

set(PGB_SOURCES
    src/pgb_threads.c
    src/pgb_deflate.c
    src/pgb_filters.c
    src/pgb_ccitt.c
    src/pgb_jbig2.c
    src/pgb_jpx.c
    src/pgb_brotli.c
    src/pgb_brotli_dict.c
    src/pgb_number.c
    src/pgb_pdf.c
    src/pgb_ps.c
    src/pgb_rast.c
    src/pgb_seams.c
    src/pgb_union.c
    src/pgb_outline.c
    src/pgb_clip_lt.c
    src/pgb_color.c
    src/pgb_icc.c
    src/pgb_mesh.c
    src/pgb_pattern.c
    src/pgb_ttvm.c
    src/pgb_font.c
    src/pgb_std_fonts.c
    src/pgb_cjk_tables.c
    src/pgb_cmap_tables.c
    src/pgb_cmaps.c
    src/pgb_render.c
    src/pgb_api.c
)

add_library(boquitapdf STATIC ${PGB_SOURCES})
add_library(boquitapdf::boquitapdf ALIAS boquitapdf)

set_target_properties(boquitapdf PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS ON
)

target_include_directories(boquitapdf
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(boquitapdf PRIVATE
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter
        $<$<CONFIG:Release>:-O3 -fno-math-errno -fno-trapping-math>
    )
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        target_compile_options(boquitapdf PRIVATE $<$<CONFIG:Release>:-mcpu=apple-m1>)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        include(CheckCCompilerFlag)
        check_c_compiler_flag("-mavx2" COMPILER_HAS_AVX2)
        if(COMPILER_HAS_AVX2)
            target_compile_options(boquitapdf PRIVATE $<$<CONFIG:Release>:-mavx2 -mfma>)
        endif()
        # The function evaluator lives in one tight loop: its speed changed 10 % with where the linker put it
        check_c_compiler_flag("-falign-functions=64 -falign-loops=64" COMPILER_HAS_ALIGN)
        if(COMPILER_HAS_ALIGN)
            set_source_files_properties(src/pgb_ps.c PROPERTIES COMPILE_OPTIONS "-falign-functions=64;-falign-loops=64")
        endif()
    endif()
endif()

find_package(Threads REQUIRED)
target_link_libraries(boquitapdf PUBLIC Threads::Threads)
if(APPLE)
    find_package(ZLIB QUIET)
    if(ZLIB_FOUND)
        target_link_libraries(boquitapdf PRIVATE ZLIB::ZLIB)
        target_compile_definitions(boquitapdf PRIVATE PGB_HAVE_ZLIB=1)
    endif()
endif()
if(NOT WIN32)
    target_link_libraries(boquitapdf PUBLIC m)
endif()

if(BOQUITA_BUILD_CLI)
    add_executable(boquitapdf_cli cli/main.c)
    set_target_properties(boquitapdf_cli PROPERTIES
        OUTPUT_NAME boquitapdf
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS ON
    )
    target_link_libraries(boquitapdf_cli PRIVATE boquitapdf::boquitapdf)
endif()

if(BOQUITA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(BOQUITA_LTO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT BOQUITA_IPO_OK OUTPUT BOQUITA_IPO_ERR)
    if(BOQUITA_IPO_OK)
        set_property(TARGET boquitapdf PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
        if(BOQUITA_BUILD_CLI)
            set_property(TARGET boquitapdf_cli PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
        endif()
    else()
        message(WARNING "IPO/LTO requested but not supported: ${BOQUITA_IPO_ERR}")
    endif()
endif()
