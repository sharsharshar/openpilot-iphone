# ESP-IDF component. Add this folder to EXTRA_COMPONENT_DIRS and require "gate".
# Set GATE_CAR_TX_ENABLED in the project CMakeLists (or with -D) to allow car modes; the default is locked.
idf_component_register(SRCS "gate.c" INCLUDE_DIRS "." PRIV_INCLUDE_DIRS "vendor")

# The flags panda's SConscript gives the safety code that change what it computes or rejects.
target_compile_options(${COMPONENT_LIB} PRIVATE -std=gnu11 -Os -fsingle-precision-constant -Wall -Wextra -Wstrict-prototypes -Werror)

if(GATE_CAR_TX_ENABLED)
  target_compile_definitions(${COMPONENT_LIB} PRIVATE GATE_CAR_TX_ENABLED=1)
endif()
