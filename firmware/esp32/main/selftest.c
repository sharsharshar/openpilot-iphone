#include <stdio.h>

#include "esp_cpu.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "selftest.h"

static uint32_t cycles(void) { return esp_cpu_get_cycle_count(); }

void selftest_main(void) {
  selftest_run(cycles);
  printf("ST stack_free=%u\nSELFTEST END\n", (unsigned)uxTaskGetStackHighWaterMark(NULL));
  for (;;) vTaskDelay(1000);
}
