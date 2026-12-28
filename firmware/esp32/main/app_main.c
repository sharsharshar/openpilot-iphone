// Start-up and the gate task. The gate task is the only caller of the node and the gate.
#include <stdio.h>
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#if CONFIG_OPL_SELFTEST
#include "selftest.h"

void app_main(void) { selftest_main(); }  // no pins, no CAN, no radio

#else
#include "driver/uart.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_system.h"
#include "esp_timer.h"

#include "board.h"
#include "node.h"
#include "opl_secrets.h"

#if CONFIG_OPL_CAR_TX_ENABLED
#define GATE_EXPECT_UNLOCKED 1
#else
#define GATE_EXPECT_UNLOCKED 0
#endif
#define CAN_PER_PASS 64
#define DATAGRAMS_PER_PASS 4

static const char *TAG = "bridge";

#if CONFIG_OPL_CAN_SIMULATED
void can_sim_relay(bool on);
void can_sim_key(int c);
static volatile bool test_hang;  // console key h: the gate task stops, to see the watchdog act
#endif

typedef struct {
  gate_status_t gate;
  node_info_t node;
  can_stats_t can;
  uint32_t passes, worst_pass_us, stack_free;
} snapshot_t;

static QueueHandle_t snapshot_queue;
static net_peer_t peer;
static bool have_peer;

static uint32_t h_now(void *ctx) { return (uint32_t)esp_timer_get_time(); }
static uint64_t h_now64(void *ctx) { return (uint64_t)esp_timer_get_time(); }
static uint32_t h_random(void *ctx) { return esp_random(); }
static bool h_can_send(void *ctx, const gate_frame_t *f) { return can_send(f); }
static void h_set_silent(void *ctx, bool silent) { can_set_silent(silent); }
static void h_datagram(void *ctx, const uint8_t *buf, size_t len) {
  if (have_peer) net_send(&peer, buf, len);
}
static void h_model(void *ctx, const opl_model_cmd_t *cmd) { demo_model_cmd(cmd); }

static bool h_can_intercept(void *ctx) { return can_can_intercept(); }

static void h_set_relay(void *ctx, bool intercept) {
#if CONFIG_OPL_CAN_SIMULATED
  can_sim_relay(intercept);
#endif
  io_relay_set(intercept);
}

static const node_hal_t HAL = {.gate = {h_now, h_can_send, h_set_relay, h_set_silent, h_can_intercept},
                               .now64_us = h_now64,
                               .random32 = h_random,
                               .send_datagram = h_datagram,
                               .on_model_cmd = h_model};

static void gate_task(void *arg) {
  static uint8_t key[OPL_KEY_LEN] = OPL_KEY_BYTES;
  static net_packet_t packet;
  static snapshot_t snap;
  if (!OPL_HAVE_KEY) esp_fill_random(key, sizeof(key));  // nobody knows it, so nobody gets in

  can_init();
  node_t *node = calloc(1, node_size());
  assert(node != NULL);
  node_init(node, &HAL, NULL, key, can_bus_count());  // starts the gate's tick deadline: nothing slow after this
  node_set_link_release_us(node, CONFIG_OPL_LINK_RELEASE_MS * 1000U);
  gate_status_t s;
  gate_get_status(&s);
  if (s.locked == (bool)GATE_EXPECT_UNLOCKED) {
    ESP_LOGE(TAG, "the gate was not built as the configuration says");
    abort();
  }
  io_wdt_start();

  for (;;) {
    vTaskDelay(1);  // 1 ms. Always yields, so a flood cannot starve the other tasks
#if CONFIG_OPL_CAN_SIMULATED
    while (test_hang) {
    }
#endif
    const int64_t t0 = esp_timer_get_time();
    gate_set_ignition_line(io_ignition());
    gate_set_estop(io_estop_pressed());
    if (can_service()) {  // a controller is on hold: back to stock until the phone sets a mode again
      gate_tick();        // releases for that reason if the relay was intercepting
      (void)gate_set_mode(0, 0);
    }
    gate_frame_t f;
    for (int i = 0; i < CAN_PER_PASS && can_receive(&f); i++) node_on_can_rx(node, &f);
    for (int i = 0; i < DATAGRAMS_PER_PASS && net_receive(&packet); i++) {
      // The answer to a datagram that ends an old session still goes to the old peer; adopt the sender afterwards.
      if (node_on_datagram(node, packet.data, packet.len)) {
        peer = packet.peer;
        have_peer = true;
      }
    }
    if (net_receive_hello(&packet)) {
      if (node_on_datagram(node, packet.data, packet.len)) {
        peer = packet.peer;
        have_peer = true;
      } else {
        uint8_t reply[64];
        const size_t len = node_version_reply(node, packet.data, packet.len, reply, sizeof(reply));
        if (len) net_send(&packet.peer, reply, len);
      }
    }
    node_info_t info;
    node_get_info(node, &info);
    net_set_peer(&peer, have_peer ? info.session : 0);  // before node_poll sends the WELCOME
    node_poll(node);
    io_wdt_feed();  // only here: a tick has completed

    gate_get_status(&snap.gate);
    node_get_info(node, &snap.node);
    can_get_stats(&snap.can);
    io_led_update(&snap.gate, snap.node.session != 0);
    const uint32_t took = (uint32_t)(esp_timer_get_time() - t0);
    if (took > snap.worst_pass_us) snap.worst_pass_us = took;
    snap.passes++;
    if ((snap.passes % 1024U) == 1U) snap.stack_free = uxTaskGetStackHighWaterMark(NULL);
    xQueueOverwrite(snapshot_queue, &snap);
  }
}

static void status_task(void *arg) {
  static snapshot_t s;
  gate_status_t last = {0};
  int ticks = 0;
  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(100));
#if CONFIG_OPL_CAN_SIMULATED
    uint8_t c;
    while (uart_read_bytes(CONFIG_ESP_CONSOLE_UART_NUM, &c, 1, 0) == 1) {
      if (c == 'p') abort();  // to see the panic path
      if (c == 'h') test_hang = true;
      can_sim_key(c);
    }
#endif
    if (xQueuePeek(snapshot_queue, &s, 0) != pdTRUE) continue;
    const bool changed = s.gate.mode != last.mode || s.gate.controls_allowed != last.controls_allowed ||
                         s.gate.relay_intercept != last.relay_intercept || s.gate.faults != last.faults || s.gate.estop != last.estop ||
                         s.gate.release_reason != last.release_reason;
    if (!changed && ++ticks < 50) continue;
    ticks = 0;
    last = s.gate;
    ESP_LOGI(TAG, "mode=%u controls=%d relay=%d estop=%d release=%u fwd_failed=%" PRIu32 " faults=%" PRIu32 " session=%d tx_sent=%" PRIu32 " tx_blocked=%" PRIu32
                  " can rx=%" PRIu32 " drop=%" PRIu32 " err=%" PRIu32 " off=%" PRIu32 " fd_refused=%" PRIu32
                  " net_drop=%" PRIu32 " worst_pass_us=%" PRIu32 " stack_free=%" PRIu32,
             s.gate.mode, s.gate.controls_allowed, s.gate.relay_intercept, s.gate.estop, s.gate.release_reason, s.gate.fwd_failed, s.gate.faults, s.node.session != 0,
             s.gate.tx_sent, s.gate.tx_blocked, s.can.rx, s.can.rx_dropped, s.can.bus_errors, s.can.bus_off, s.can.tx_refused_fd,
             net_drops(), s.worst_pass_us, s.stack_free);
  }
}

static void release_relay(void) { io_relay_set(false); }

void app_main(void) {
  io_init_early();
  ESP_ERROR_CHECK(esp_register_shutdown_handler(release_relay));
  ESP_LOGW(TAG, "%s", GATE_EXPECT_UNLOCKED
                          ? "CAR TRANSMIT ENABLED: this firmware can steer and brake a car"
                          : "car modes are locked in this build: nothing can be sent to a car");
  ESP_LOGI(TAG, "reset reason %d", (int)esp_reset_reason());
  if (!OPL_HAVE_KEY) ESP_LOGE(TAG, "no key was built in: no phone can connect (README.md)");

  snapshot_queue = xQueueCreate(1, sizeof(snapshot_t));
#if CONFIG_OPL_CAN_SIMULATED
  ESP_ERROR_CHECK(uart_driver_install(CONFIG_ESP_CONSOLE_UART_NUM, 256, 0, 0, NULL, 0));
#endif
  demo_start();
  if (!net_start()) ESP_LOGE(TAG, "no link to the phone; the gate stays SILENT");  // slow work comes before the gate

  // Highest priority, and on the core that the radio and the network stack do not use.
  xTaskCreatePinnedToCore(gate_task, "gate", 8192, NULL, configMAX_PRIORITIES - 1, NULL, portNUM_PROCESSORS - 1);
  xTaskCreate(status_task, "status", 4096, NULL, 2, NULL);
}
#endif
