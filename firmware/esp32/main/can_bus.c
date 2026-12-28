// CAN on the on-chip TWAI controllers. A controller is destroyed and made again to change between listen-only and normal
// and after bus-off: that is the only way to be sure nothing queued is left to go out.
// Controller slot -> gate bus: car side 0, camera side 2, third 1.
// An external CAN FD controller (for example an SPI MCP2518FD) is not supported. It would be another slot kind here:
// it needs init in listen-only, send, receive, flush and bus-off report, as bus_open/can_send/bus_close below.
#include <string.h>

#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "sdkconfig.h"
#include "soc/soc_caps.h"

#include "board.h"

// Without this a listen-only controller of these chips still drives dominant error frames (Kconfig of the `driver`
// component, which main/CMakeLists.txt must keep in the build).
#if !CONFIG_OPL_CAN_SIMULATED && !CONFIG_TWAI_ERRATA_FIX_LISTEN_ONLY_DOM && \
    (CONFIG_IDF_TARGET_ESP32 || CONFIG_IDF_TARGET_ESP32S2 || CONFIG_IDF_TARGET_ESP32S3 || CONFIG_IDF_TARGET_ESP32C3)
#error "CONFIG_TWAI_ERRATA_FIX_LISTEN_ONLY_DOM is missing: listen-only would not be silent on this chip"
#endif

#define RX_QUEUE 128

static const char *TAG = "can";
static can_stats_t stats;
static bool want_silent = true;

#if CONFIG_OPL_CAN_SIMULATED

#include "car.h"
#include "esp_rom_sys.h"

static car_t car;
static QueueHandle_t rx_queue;
static bool relay_on;

// The simulated wiring of firmware/sim/sim.c: with the relay released the camera and the car share one pair of wires.
static void from_wire(void *ctx, const gate_frame_t *f, bool from_camera) {
  gate_frame_t g = *f;
  if (from_camera && !relay_on) car_on_frame(&car, (uint64_t)esp_timer_get_time(), f);
  if (!relay_on) {
    g.bus = 0;
    if (xQueueSend(rx_queue, &g, 0) != pdTRUE) stats.rx_dropped++;
    g.bus = 2;
  } else {
    g.bus = from_camera ? 2 : 0;
  }
  if (xQueueSend(rx_queue, &g, 0) != pdTRUE) stats.rx_dropped++;
  else stats.rx++;
}

void can_init(void) {
  rx_queue = xQueueCreate(RX_QUEUE, sizeof(gate_frame_t));
  car_init(&car, (uint64_t)esp_timer_get_time());
  ESP_LOGW(TAG, "SIMULATED CAR: no CAN pin and no relay pin is driven");
}
uint8_t can_bus_count(void) { return 3; }
bool can_can_intercept(void) { return true; }
void can_sim_relay(bool on) { relay_on = on; }
bool can_send(const gate_frame_t *f) {
  if (want_silent) return false;
  stats.tx++;
  if (f->bus == 0 || (f->bus == 2 && !relay_on)) car_on_frame(&car, (uint64_t)esp_timer_get_time(), f);
  return true;
}
void can_set_silent(bool silent) { want_silent = silent; }
bool can_receive(gate_frame_t *f) { return xQueueReceive(rx_queue, f, 0) == pdTRUE; }
bool can_service(void) {
  car_step(&car, (uint64_t)esp_timer_get_time(), from_wire, NULL);
  return false;
}
void can_sim_key(int c) {
  if (c == 'c') car_set_cruise(&car, !car.cruise_engaged);
  if (c == 'b') car_set_brake(&car, !car.brake);
  if (c == 'c' || c == 'b') esp_rom_printf("car cruise %d brake %d\n", car.cruise_engaged, car.brake);
  if (c == 's') esp_rom_printf("car steer_rx %u active %u acc_rx %u\n", (unsigned)car.steer_rx, (unsigned)car.steer_active_rx,
                               (unsigned)car.acc_rx);
}

#else  // TWAI hardware

#include "esp_twai.h"
#include "esp_twai_onchip.h"

#define SLOTS 3
#define TX_SLOTS 16
#define TX_STALE_US 100000  // a frame that has not left after this long is dropped, not sent late

typedef struct {
  twai_frame_t frame;
  uint8_t data[64];
  volatile bool busy;
  int64_t at_us;
} tx_slot_t;

typedef struct {
  int tx_pin, rx_pin;
  uint8_t bus;
  bool used, listen_only;
  twai_node_handle_t node;
  volatile bool went_off;
  int64_t held_until;       // listen-only until then, after bus-off or a stuck transmit
  bool fd_brs;              // the bus has been seen to switch bit rate: transmit FD frames the same way, as panda
  tx_slot_t tx[TX_SLOTS];
} bus_t;

static bus_t buses[SLOTS] = {
  {.tx_pin = CONFIG_OPL_PIN_CAN0_TX, .rx_pin = CONFIG_OPL_PIN_CAN0_RX, .bus = 0},
  {.tx_pin = CONFIG_OPL_PIN_CAN2_TX, .rx_pin = CONFIG_OPL_PIN_CAN2_RX, .bus = 2},
  {.tx_pin = CONFIG_OPL_PIN_CAN1_TX, .rx_pin = CONFIG_OPL_PIN_CAN1_RX, .bus = 1},
};
static QueueHandle_t rx_queue;

static bool on_rx(twai_node_handle_t node, const twai_rx_done_event_data_t *e, void *user) {
  bus_t *b = user;
  uint8_t data[64];
  twai_frame_t in = {.buffer = data, .buffer_len = sizeof(data)};
  if (twai_node_receive_from_isr(node, &in) != ESP_OK || in.header.rtr) return false;
  gate_frame_t f;
  memset(&f, 0, sizeof(f));
  f.addr = in.header.id;
  f.extended = in.header.ide;
  f.fd = in.header.fdf;
  f.bus = b->bus;
  // classic DLC 9 to 15 means 8 bytes
  static const uint8_t len_of[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64};
  f.len = len_of[in.header.dlc & 0xFU];
  if (!f.fd && f.len > 8) f.len = 8;
  if (in.header.brs) b->fd_brs = true;
  memcpy(f.data, data, f.len);
  BaseType_t woken = pdFALSE;
  if (xQueueSendFromISR(rx_queue, &f, &woken) == pdTRUE) stats.rx++;
  else stats.rx_dropped++;
  return woken == pdTRUE;
}

static bool on_tx_done(twai_node_handle_t node, const twai_tx_done_event_data_t *e, void *user) {
  bus_t *b = user;
  for (int i = 0; i < TX_SLOTS; i++) {
    if (e->done_tx_frame == &b->tx[i].frame) b->tx[i].busy = false;
  }
  return false;
}

static bool on_state(twai_node_handle_t node, const twai_state_change_event_data_t *e, void *user) {
  if (e->new_sta == TWAI_ERROR_BUS_OFF) ((bus_t *)user)->went_off = true;
  return false;
}

static void bus_close(bus_t *b) {
  if (b->node == NULL) return;
  (void)twai_node_disable(b->node);  // refused when bus-off, and then the node is already stopped
  ESP_ERROR_CHECK(twai_node_delete(b->node));
  b->node = NULL;
  for (int i = 0; i < TX_SLOTS; i++) b->tx[i].busy = false;
}

// A controller that cannot be made leaves no safe way on: ESP_ERROR_CHECK restarts, which releases the relay.
static void bus_open(bus_t *b, bool listen_only) {
  const twai_onchip_node_config_t c = {
    .io_cfg = {.tx = b->tx_pin, .rx = b->rx_pin, .quanta_clk_out = -1, .bus_off_indicator = -1},
    .bit_timing = {.bitrate = CONFIG_OPL_CAN_BITRATE, .sp_permill = 800},
#if SOC_TWAI_SUPPORT_FD
    .data_timing = {.bitrate = CONFIG_OPL_CAN_FD_DATA_BITRATE, .sp_permill = 750},
#endif
    .fail_retry_cnt = -1,
    .tx_queue_depth = TX_SLOTS,
    .flags = {.enable_listen_only = listen_only, .no_receive_rtr = 1},
  };
  static const twai_event_callbacks_t cbs = {.on_rx_done = on_rx, .on_tx_done = on_tx_done, .on_state_change = on_state};
  ESP_ERROR_CHECK(twai_new_node_onchip(&c, &b->node));
  ESP_ERROR_CHECK(twai_node_register_event_callbacks(b->node, &cbs, b));
  ESP_ERROR_CHECK(twai_node_enable(b->node));
  b->listen_only = listen_only;
}

#if !SOC_TWAI_SUPPORT_FD
static void warn_every_second(int64_t *last, const char *what) {
  const int64_t now = esp_timer_get_time();
  if (now - *last >= 1000000) {
    *last = now;
    ESP_EARLY_LOGW(TAG, "%s", what);
  }
}
#endif

static bus_t *bus_of(uint8_t bus) {
  for (int i = 0; i < SLOTS; i++) {
    if (buses[i].used && buses[i].bus == bus) return &buses[i];
  }
  return NULL;
}

static bool has_both(void) { return bus_of(0) != NULL && bus_of(2) != NULL; }
static bool held(const bus_t *b) { return b->went_off || esp_timer_get_time() < b->held_until; }

// Listen-only because the gate asked for silence does not count: set_silent(false) then makes the controller normal.
static bool can_take_part(const bus_t *b) {
  return b != NULL && b->node != NULL && !held(b) && (want_silent || !b->listen_only);
}

bool can_can_intercept(void) { return can_take_part(bus_of(0)) && can_take_part(bus_of(2)); }

uint8_t can_bus_count(void) {
  uint8_t n = 0;
  for (int i = 0; i < SLOTS; i++) {
    if (buses[i].used && buses[i].bus >= n) n = (uint8_t)(buses[i].bus + 1U);
  }
  return n;
}

static bool listen_only_wanted(const bus_t *b) { return want_silent || !has_both() || held(b); }

static void apply(bus_t *b) {
  const bool lo = listen_only_wanted(b);
  if (b->node != NULL && b->listen_only == lo) return;
  bus_close(b);
  bus_open(b, lo);
}

void can_init(void) {
  rx_queue = xQueueCreate(RX_QUEUE, sizeof(gate_frame_t));
  assert(rx_queue != NULL);
  int controllers = 0;
  for (int i = 0; i < SLOTS; i++) {
    bus_t *b = &buses[i];
    if (b->tx_pin < 0 || b->rx_pin < 0) continue;
    if (controllers >= SOC_TWAI_CONTROLLER_NUM) {
      ESP_LOGE(TAG, "bus %d has pins but this chip has only %d CAN controller(s): not used", b->bus, (int)SOC_TWAI_CONTROLLER_NUM);
      continue;
    }
    controllers++;
    b->used = true;
  }
  for (int i = 0; i < SLOTS; i++) {
    if (buses[i].used) apply(&buses[i]);
  }
#if !SOC_TWAI_SUPPORT_FD
  ESP_LOGW(TAG, "classic CAN only. Never connect this chip to a CAN FD bus unless listen-only: it destroys FD frames");
#endif
  if (!has_both()) ESP_LOGW(TAG, "buses 0 and 2 are not both there: no car mode, every controller stays listen-only");
#if CONFIG_IDF_TARGET_ESP32C5
  ESP_LOGE(TAG, "ESP32-C5: listen-only may not be silent on a bus with more than two nodes (IDF-13059). "
                "Do not connect this board to a car before a bench test with three nodes (README.md)");
#endif
}

void can_set_silent(bool silent) {
  want_silent = silent;
  for (int i = 0; i < SLOTS; i++) {
    bus_t *b = &buses[i];
    if (!b->used) continue;
    if (silent) {  // listen-only holds nothing; anything else is remade, which drops the queue
      if (b->node == NULL || !b->listen_only) {
        bus_close(b);
        bus_open(b, true);
      }
    } else {
      apply(b);
    }
  }
}

bool can_send(const gate_frame_t *f) {
  bus_t *b = bus_of(f->bus);
#if !SOC_TWAI_SUPPORT_FD
  static int64_t warned;
  if (f->fd) {
    stats.tx_refused_fd++;
    warn_every_second(&warned, "refused: CAN FD frame on a classic CAN controller");
    return false;
  }
#endif
  if (b == NULL || b->node == NULL || b->listen_only || b->went_off) {
    stats.tx_refused_off++;
    return false;
  }
  for (int i = 0; i < TX_SLOTS; i++) {
    tx_slot_t *s = &b->tx[i];
    if (s->busy) continue;
    memset(&s->frame, 0, sizeof(s->frame));
    memcpy(s->data, f->data, f->len);
    s->frame.header.id = f->addr;
    s->frame.header.ide = f->extended;
    s->frame.header.fdf = f->fd;
    s->frame.header.brs = f->fd && b->fd_brs;
    s->frame.buffer = s->data;
    s->frame.buffer_len = f->len;
    s->busy = true;
    s->at_us = esp_timer_get_time();
    if (twai_node_transmit(b->node, &s->frame, 0) != ESP_OK) {
      s->busy = false;
      return false;
    }
    stats.tx++;
    return true;
  }
  return false;
}

bool can_receive(gate_frame_t *f) { return xQueueReceive(rx_queue, f, 0) == pdTRUE; }

static bool stuck(const bus_t *b, int64_t now) {
  for (int k = 0; k < TX_SLOTS; k++) {
    if (b->tx[k].busy && now - b->tx[k].at_us > TX_STALE_US) return true;
  }
  return false;
}

// A controller that went bus-off, or has not sent a frame for TX_STALE_US, is remade listen-only (which drops its queue)
// and held: can_can_intercept() says no until the hold is over.
bool can_service(void) {
  bool off = false;
  const int64_t now = esp_timer_get_time();
  for (int i = 0; i < SLOTS; i++) {
    bus_t *b = &buses[i];
    if (!b->used) continue;
    const bool went_off = b->went_off;
    if (went_off || stuck(b, now)) {
      // Never twai_node_recover: the driver would send what is still queued once the bus is back.
      b->went_off = false;
      off = true;
      if (went_off) stats.bus_off++;
      else stats.stale_flushes++;
      ESP_EARLY_LOGE(TAG, "bus %d %s: listen-only for %d ms", b->bus, went_off ? "off" : "cannot send", CONFIG_OPL_BUS_OFF_WAIT_MS);
      b->held_until = now + CONFIG_OPL_BUS_OFF_WAIT_MS * 1000LL;
      bus_close(b);
      bus_open(b, true);
      continue;
    }
    apply(b);  // also ends the hold
  }
  return off;
}

#endif

void can_get_stats(can_stats_t *out) {
  *out = stats;
#if !CONFIG_OPL_CAN_SIMULATED
  out->bus_errors = 0;
  for (int i = 0; i < SLOTS; i++) {
    twai_node_record_t r;
    if (buses[i].node != NULL && twai_node_get_info(buses[i].node, NULL, &r) == ESP_OK) out->bus_errors += r.bus_err_num;
  }
#endif
}
