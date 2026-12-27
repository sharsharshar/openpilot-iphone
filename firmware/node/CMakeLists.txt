# ESP-IDF component: node.c and the link codec. Add firmware/gate and firmware/node to EXTRA_COMPONENT_DIRS and require "node".
idf_component_register(SRCS "node.c" "../../link/opl_proto.c" INCLUDE_DIRS "." "../../link" REQUIRES gate)
target_compile_options(${COMPONENT_LIB} PRIVATE -std=gnu11 -Wall -Wextra -Werror)
