# Adaptador de BoquitaPDF para pdf-arena. No incluye copia del motor: CMake descarga
# la etiqueta fijada desde el repositorio público y compila la biblioteca estática junto
# al adaptador. Lo invoca `medir/arena.py compilar`.
#
#   cmake -S medir/adaptadores/boquitapdf -B lectores/boquitapdf -DCMAKE_BUILD_TYPE=Release
#   cmake --build lectores/boquitapdf --parallel
#
# -DBOQUITAPDF_FUENTE=/ruta/al/codigo compila una copia local en lugar de descargarla.
cmake_minimum_required(VERSION 3.22)
project(arena_boquitapdf C)

set(BOQUITAPDF_GIT https://github.com/AlekJulM/BoquitaPDF.git CACHE STRING "Repositorio de BoquitaPDF")
set(BOQUITAPDF_REF v3.2.1 CACHE STRING "Etiqueta o commit de BoquitaPDF")
set(BOQUITAPDF_FUENTE "" CACHE PATH "Código local de BoquitaPDF (en lugar de descargarlo)")

include(FetchContent)
if(BOQUITAPDF_FUENTE)
  set(FETCHCONTENT_SOURCE_DIR_BOQUITAPDF ${BOQUITAPDF_FUENTE})
endif()
FetchContent_Declare(
  boquitapdf
  GIT_REPOSITORY ${BOQUITAPDF_GIT}
  GIT_TAG ${BOQUITAPDF_REF}
  GIT_SHALLOW ON
)
set(BOQUITA_BUILD_CLI OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(boquitapdf)

add_executable(adaptador boquitapdf.c)
set_target_properties(adaptador PROPERTIES
  OUTPUT_NAME boquitapdf
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
)
target_include_directories(adaptador PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(adaptador PRIVATE boquitapdf::boquitapdf)
if(NOT WIN32)
  target_link_libraries(adaptador PRIVATE m)
endif()
get_target_property(_pgb_ipo boquitapdf INTERPROCEDURAL_OPTIMIZATION_RELEASE)
if(_pgb_ipo)
  set_property(TARGET adaptador PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
endif()
