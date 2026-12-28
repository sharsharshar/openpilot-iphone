// Pins and the hardware watchdog. The unpowered and reset state of the relay output must be "stock wiring": that needs a
// pull-down and a relay that is off without power. Software only adds to it.
#include "driver/gpio.h"
#include "esp_clk_tree.h"
#include "esp_attr.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "hal/gpio_ll.h"
#include "hal/wdt_hal.h"
#include "esp_rom_sys.h"
#include "sdkconfig.h"

#include "board.h"

#define ESTOP_RELEASE_US 50000  // released must hold this long; pressed acts at once

static const char *TAG = "io";
static wdt_hal_context_t wdt;
static uint32_t wdt_ticks;

static void output_init(int pin) {
  if (pin < 0) return;
  gpio_reset_pin(pin);
  gpio_set_level(pin, 0);
  gpio_set_direction(pin, GPIO_MODE_INPUT_OUTPUT);
}

static void input_init(int pin, bool pull_up) {
  if (pin < 0) return;
  const gpio_config_t c = {.pin_bit_mask = 1ULL << pin, .mode = GPIO_MODE_INPUT,
                           .pull_up_en = pull_up ? GPIO_PULLUP_ENABLE : GPIO_PULLUP_DISABLE,
                           .pull_down_en = pull_up ? GPIO_PULLDOWN_DISABLE : GPIO_PULLDOWN_ENABLE};
  ESP_ERROR_CHECK(gpio_config(&c));
}

void io_init_early(void) {
#if !CONFIG_OPL_CAN_SIMULATED
  output_init(CONFIG_OPL_PIN_RELAY);
#endif
  output_init(CONFIG_OPL_PIN_LED);
  input_init(CONFIG_OPL_PIN_ESTOP, true);
  input_init(CONFIG_OPL_PIN_IGNITION, false);
  if (CONFIG_OPL_PIN_ESTOP < 0) ESP_LOGW(TAG, "no e-stop pin: the e-stop reads as released. Do not use this in a car");
}

void io_relay_set(bool intercept) {
#if CONFIG_OPL_CAN_SIMULATED
  esp_rom_printf("relay (simulated) %d\n", intercept);
#else
  if (CONFIG_OPL_PIN_RELAY >= 0) gpio_set_level(CONFIG_OPL_PIN_RELAY, intercept);
#endif
}

bool io_estop_pressed(void) {
  if (CONFIG_OPL_PIN_ESTOP < 0) return false;
  static bool pressed = true;
  static int64_t closed_since;
  const int64_t now = esp_timer_get_time();
  if (gpio_get_level(CONFIG_OPL_PIN_ESTOP) != 0) {
    pressed = true;
    closed_since = 0;
  } else if (pressed) {
    if (closed_since == 0) closed_since = now;
    if (now - closed_since >= ESTOP_RELEASE_US) pressed = false;
  }
  return pressed;
}

bool io_ignition(void) {
  return CONFIG_OPL_PIN_IGNITION >= 0 && gpio_get_level(CONFIG_OPL_PIN_IGNITION) != 0;
}

// fault: fast blink. e-stop: two flashes. relay intercepting: on (with a short gap while controls are off).
// session without relay: 1 Hz. nothing: a short flash every second.
void io_led_update(const gate_status_t *s, bool session) {
  if (CONFIG_OPL_PIN_LED < 0) return;
  const uint32_t ms = (uint32_t)(esp_timer_get_time() / 1000);
  const uint32_t t = ms % 1000U;
  bool on;
  if (s->faults != 0U) on = (ms % 200U) < 100U;
  else if (s->estop) on = t < 100U || (t >= 200U && t < 300U);
  else if (s->relay_intercept) on = s->controls_allowed || t < 900U;
  else if (session) on = t < 500U;
  else on = t < 50U;
  gpio_set_level(CONFIG_OPL_PIN_LED, on);
}

// The RTC watchdog: its own slow clock, and it resets the whole chip including the pins.
void io_wdt_start(void) {
  uint32_t hz = 0;
  ESP_ERROR_CHECK(esp_clk_tree_src_get_freq_hz((soc_module_clk_t)SOC_MOD_CLK_RTC_SLOW, ESP_CLK_TREE_SRC_FREQ_PRECISION_CACHED, &hz));
  wdt_ticks = (uint32_t)((uint64_t)hz * CONFIG_OPL_WDT_MS / 1000U);
  wdt_hal_init(&wdt, WDT_RWDT, 0, false);
  wdt_hal_write_protect_disable(&wdt);
  wdt_hal_config_stage(&wdt, WDT_STAGE0, wdt_ticks, WDT_STAGE_ACTION_RESET_RTC);
  wdt_hal_enable(&wdt);
  wdt_hal_write_protect_enable(&wdt);
  ESP_LOGI(TAG, "hardware watchdog %d ms (%" PRIu32 " ticks of %" PRIu32 " Hz)", CONFIG_OPL_WDT_MS, wdt_ticks, hz);
}

void io_wdt_feed(void) {
  wdt_hal_write_protect_disable(&wdt);
  wdt_hal_feed(&wdt);
  wdt_hal_write_protect_enable(&wdt);
}

// Linked in front of the panic handler (main/CMakeLists.txt): the relay releases before anything is printed.
void __real_esp_panic_handler(void *info);
void IRAM_ATTR __wrap_esp_panic_handler(void *info) {
#if !CONFIG_OPL_CAN_SIMULATED
  if (CONFIG_OPL_PIN_RELAY >= 0) gpio_ll_set_level(&GPIO, CONFIG_OPL_PIN_RELAY, 0);
#endif
  esp_rom_printf("panic: relay released\n");
  __real_esp_panic_handler(info);
}
