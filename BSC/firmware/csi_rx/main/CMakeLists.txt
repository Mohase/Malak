idf_component_register(SRC_DIRS "." INCLUDE_DIRS ".")

# Forward `idf.py -DRX_ID=n` to the compiler. Without this the value stays a
# CMake-only variable, the C code silently falls back to its #ifndef default,
# and every receiver reports the same id.
#
# Fail loudly rather than defaulting: a receiver flashed with the wrong id
# mislabels an entire capture, and nothing downstream can detect it.
if(DEFINED RX_ID)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE RX_ID=${RX_ID})
    message(STATUS "BSC: building receiver with RX_ID=${RX_ID}")
else()
    message(FATAL_ERROR
        "RX_ID was not specified.\n"
        "Every receiver must be given an explicit id so two-RX captures can be "
        "told apart. Build with:  idf.py -DRX_ID=1 build\n"
        "or use:  ./BSC/flash.sh rx <port> <id>")
endif()
