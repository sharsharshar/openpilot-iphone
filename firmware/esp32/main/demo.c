// Output that needs no car: MODEL_CMD on the console and, if a pin is set, a hobby servo that follows the curvature.
// A low priority task does both, so that a slow console cannot hold up the gate.
#include <math.h>
#include <stdio.h>

#include "driver/ledc.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#include "board.h"

#define PERIOD_US 20000U      // 50 Hz
#define CENTRE_US 1500
#define SWING_US 500
#define BITS LEDC_TIMER_14_BIT
#define QUIET_MS 500          // no command for this long: centre

static QueueHandle_t latest;

static void servo_us(int us) {
  if (CONFIG_OPL_PIN_SERVO < 0) return;
  ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, (uint32_t)us * (1U << BITS) / PERIOD_US);
  ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
}

static void demo_task(void *arg) {
  for (;;) {
    opl_model_cmd_t c;
    if (xQueueReceive(latest, &c, pdMS_TO_TICKS(QUIET_MS)) != pdTRUE) {
      servo_us(CENTRE_US);
      continue;
    }
    printf("MODEL_CMD frame=%" PRIu32 " curvature=%.5f accel=%.2f v_ego=%.2f stop=%d valid=%d age_ms=%u\n", c.frame_id,
           (double)c.desired_curvature, (double)c.desired_accel, (double)c.v_ego_used, c.should_stop, c.valid, c.age_ms);
    const float full = CONFIG_OPL_SERVO_MAX_CURVATURE_E4 * 1e-4f;
    float x = c.valid ? c.desired_curvature / full : 0.0f;
    if (!isfinite(x)) x = 0.0f;
    x = fminf(1.0f, fmaxf(-1.0f, x));
    servo_us(CENTRE_US + (int)(x * SWING_US));
  }
}

void demo_start(void) {
  latest = xQueueCreate(1, sizeof(opl_model_cmd_t));
  if (CONFIG_OPL_PIN_SERVO >= 0) {
    const ledc_timer_config_t timer = {.speed_mode = LEDC_LOW_SPEED_MODE, .duty_resolution = BITS, .timer_num = LEDC_TIMER_0,
                                       .freq_hz = 1000000U / PERIOD_US, .clk_cfg = LEDC_AUTO_CLK};
    const ledc_channel_config_t channel = {.gpio_num = CONFIG_OPL_PIN_SERVO, .speed_mode = LEDC_LOW_SPEED_MODE,
                                           .channel = LEDC_CHANNEL_0, .timer_sel = LEDC_TIMER_0};
    ESP_ERROR_CHECK(ledc_timer_config(&timer));
    ESP_ERROR_CHECK(ledc_channel_config(&channel));
    servo_us(CENTRE_US);
  }
  xTaskCreate(demo_task, "demo", 3072, NULL, 3, NULL);
}

void demo_model_cmd(const opl_model_cmd_t *cmd) {
  if (latest != NULL) xQueueOverwrite(latest, cmd);
}
