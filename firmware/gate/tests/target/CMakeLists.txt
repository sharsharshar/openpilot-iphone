# Replays a trace recorded from the host build of gate.c, on the ESP32 (or QEMU). Driven by ../target.sh.
cmake_minimum_required(VERSION 3.16)
set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../..")
set(COMPONENTS main)
set(GATE_CAR_TX_ENABLED 1)   # the replay has no CAN hardware: frames go to a counter
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(gate_replay)
