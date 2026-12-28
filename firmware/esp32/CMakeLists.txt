# ESP32 bridge firmware: firmware/node + firmware/gate and a platform layer. See README.md.
cmake_minimum_required(VERSION 3.16)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../gate" "${CMAKE_CURRENT_LIST_DIR}/../node")
set(COMPONENTS main)

# Car transmit is chosen with CONFIG_OPL_CAR_TX_ENABLED only, so that the key check in main cannot be skipped.
if(DEFINED GATE_CAR_TX_ENABLED OR DEFINED CACHE{GATE_CAR_TX_ENABLED})
  message(FATAL_ERROR "Do not set GATE_CAR_TX_ENABLED. Use CONFIG_OPL_CAR_TX_ENABLED (idf.py menuconfig).")
endif()

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(opl_bridge)

if(CONFIG_OPL_CAR_TX_ENABLED)
  idf_component_get_property(gate_lib gate COMPONENT_LIB)
  target_compile_definitions(${gate_lib} PRIVATE GATE_CAR_TX_ENABLED=1)
  message(WARNING "CAR TRANSMIT IS ENABLED. This firmware can send steering and acceleration commands to a car.")
endif()
