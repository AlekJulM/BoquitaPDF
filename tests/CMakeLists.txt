find_package(Python3 COMPONENTS Interpreter REQUIRED)

# The white-box tests include one implementation file for its static
# functions. The static library supplies the remaining translation units.
foreach(test IN ITEMS transfer jbig2_ids field_invariants decimals)
    add_executable(test_${test} ${test}.c)
    target_include_directories(test_${test} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../src")
    target_compile_features(test_${test} PRIVATE c_std_11)
    target_compile_options(test_${test} PRIVATE $<TARGET_PROPERTY:boquitapdf,COMPILE_OPTIONS>)
    target_link_libraries(test_${test} PRIVATE boquitapdf)
endforeach()

add_test(NAME transfer COMMAND test_transfer)
add_test(NAME jbig2_ids COMMAND test_jbig2_ids)
add_test(NAME field_invariants COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/field_graph.py" $<TARGET_FILE:test_field_invariants>)
add_test(NAME decimals COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/decimals.py" $<TARGET_FILE:test_decimals>)
if(BOQUITA_BUILD_CLI)
    add_test(NAME extremes COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/extremes.py" $<TARGET_FILE:boquitapdf_cli>)
    add_test(NAME bandas COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/bandas.py" $<TARGET_FILE:boquitapdf_cli>)
endif()
