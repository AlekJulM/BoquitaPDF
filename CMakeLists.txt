cmake_minimum_required(VERSION 3.22)
project(pdf_go_brrr VERSION 1.0.0 LANGUAGES C)

option(PGB_BUILD_CLI "Build standalone pdfgobrrr CLI" ON)

set(PGB_SOURCES
    src/pgb_threads.c
    src/pgb_deflate.c
    src/pgb_pdf.c
    src/pgb_ps.c
    src/pgb_rast.c
    src/pgb_mesh.c
    src/pgb_pattern.c
    src/pgb_render.c
    src/pgb_api.c
)

add_library(pdfgobrrr STATIC ${PGB_SOURCES})
add_library(pdfgobrrr::pdfgobrrr ALIAS pdfgobrrr)

set_target_properties(pdfgobrrr PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS ON
)

target_include_directories(pdfgobrrr
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pdfgobrrr PRIVATE
        -Wall -Wextra -Wno-unused-function -Wno-unused-parameter
        $<$<CONFIG:Release>:-O3 -fno-math-errno -fno-trapping-math>
    )
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        target_compile_options(pdfgobrrr PRIVATE $<$<CONFIG:Release>:-mcpu=apple-m1>)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        include(CheckCCompilerFlag)
        check_c_compiler_flag("-mavx2" COMPILER_HAS_AVX2)
        if(COMPILER_HAS_AVX2)
            target_compile_options(pdfgobrrr PRIVATE $<$<CONFIG:Release>:-mavx2 -mfma>)
        endif()
    endif()
endif()

find_package(Threads REQUIRED)
target_link_libraries(pdfgobrrr PUBLIC Threads::Threads)
if(APPLE)
    find_package(ZLIB QUIET)
    if(ZLIB_FOUND)
        target_link_libraries(pdfgobrrr PRIVATE ZLIB::ZLIB)
        target_compile_definitions(pdfgobrrr PRIVATE PGB_HAVE_ZLIB=1)
    endif()
endif()
if(NOT WIN32)
    target_link_libraries(pdfgobrrr PUBLIC m)
endif()

if(PGB_BUILD_CLI)
    add_executable(pdfgobrrr_cli cli/main.c)
    set_target_properties(pdfgobrrr_cli PROPERTIES
        OUTPUT_NAME pdfgobrrr
        C_STANDARD 11
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS ON
    )
    target_link_libraries(pdfgobrrr_cli PRIVATE pdfgobrrr::pdfgobrrr)
endif()
