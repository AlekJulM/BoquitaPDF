# Adaptador de PDF Go Brrr para pdf-arena. No incluye copia del motor: CMake descarga
# la etiqueta fijada desde el repositorio público y compila la biblioteca estática junto
# al adaptador. Lo invoca `medir/arena.py compilar`.
#
#   cmake -S medir/adaptadores/pdf-go-brrr -B lectores/pdf-go-brrr -DCMAKE_BUILD_TYPE=Release
#   cmake --build lectores/pdf-go-brrr --parallel
#
# -DPDF_GO_BRRR_FUENTE=/ruta/al/codigo compila una copia local en lugar de descargarla.
cmake_minimum_required(VERSION 3.22)
project(arena_pdf_go_brrr C)

set(PDF_GO_BRRR_GIT https://github.com/AlekJulM/pdf-go-brrr.git CACHE STRING "Repositorio de PDF Go Brrr")
set(PDF_GO_BRRR_REF v1.0.0 CACHE STRING "Etiqueta o commit de PDF Go Brrr")
set(PDF_GO_BRRR_FUENTE "" CACHE PATH "Código local de PDF Go Brrr (en lugar de descargarlo)")

include(FetchContent)
if(PDF_GO_BRRR_FUENTE)
  set(FETCHCONTENT_SOURCE_DIR_PDF_GO_BRRR ${PDF_GO_BRRR_FUENTE})
endif()
FetchContent_Declare(
  pdf_go_brrr
  GIT_REPOSITORY ${PDF_GO_BRRR_GIT}
  GIT_TAG ${PDF_GO_BRRR_REF}
  GIT_SHALLOW ON
)
set(PGB_BUILD_CLI OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(pdf_go_brrr)

add_executable(adaptador pdf_go_brrr.c)
set_target_properties(adaptador PROPERTIES
  OUTPUT_NAME pdf-go-brrr
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
target_include_directories(adaptador PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(adaptador PRIVATE pdfgobrrr::pdfgobrrr)
if(NOT WIN32)
  target_link_libraries(adaptador PRIVATE m)
endif()
