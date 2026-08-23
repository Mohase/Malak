idf_component_register(SRC_DIRS "." INCLUDE_DIRS ".")

# Forward `idf.py -DTX_RATE_HZ=n` to the compiler. Without this the value stays
# a CMake-only variable and the C code silently keeps its #ifndef default.
if(DEFINED TX_RATE_HZ)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE TX_RATE_HZ=${TX_RATE_HZ})
endif()
