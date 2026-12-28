// Host test of the platform layer. The real app_main.c, can_bus.c, net.c and safety_io.c run with the real node.c and
// gate.c against stubs/, on a model of two CAN controllers, the relay, a Ford (firmware/sim/car.c), a UDP socket and a
// phone. Virtual time, 1 ms per gate pass. Usage: platform SCENARIO   (run_tests.sh builds and runs all of them)
// Not modelled: arbitration and bit errors, relay travel time, interrupts arriving in the middle of a pass, lwIP's own
// queue, Wi-Fi.
#include <setjmp.h>
#include <stdarg.h>

#include "stub.h"

#include "board.h"
#include "car.h"
#include "node.h"
#include "opl_secrets.h"
#include "sdkconfig.h"

void app_main(void);

// ---------------------------------------------------------------- time, FreeRTOS, pins

static int64_t T, end_at;
static jmp_buf done, rx_empty, tx_empty;
static void (*gate_task_f)(void *), (*rx_task_f)(void *), (*tx_task_f)(void *);
static void (*script)(void);
static int pins[64], relay_changes, wdt_feeds, failures;

int64_t esp_timer_get_time(void) { return T; }
static int ms(void) { return (int)(T / 1000); }
uint32_t esp_random(void) {
  static uint32_t r = 77;
  return r = r * 1664525u + 1013904223u;
}
void esp_fill_random(void *p, size_t n) { memset(p, 0x5a, n); }
void stub_log(const char *tag, const char *fmt, ...) {
  if (getenv("V") == NULL) return;
  va_list a;
  va_start(a, fmt);
  printf("%8.3f %s: ", (double)T / 1e6, tag);
  vprintf(fmt, a);
  printf("\n");
  va_end(a);
}
QueueHandle_t xQueueCreate(uint32_t n, uint32_t size) {
  QueueHandle_t q = calloc(1, sizeof(*q));
  q->n = n;
  q->size = size;
  q->data = calloc(n, size);
  return q;
}
int xQueueSend(QueueHandle_t q, const void *item, TickType_t wait) {
  if (q->head - q->tail >= q->n) return pdFALSE;
  memcpy(q->data + (q->head++ % q->n) * q->size, item, q->size);
  return pdTRUE;
}
int xQueueSendFromISR(QueueHandle_t q, const void *item, BaseType_t *woken) {
  *woken = 0;
  return xQueueSend(q, item, 0);
}
int xQueuePeek(QueueHandle_t q, void *item, TickType_t wait) {
  if (q->head == q->tail) return pdFALSE;
  memcpy(item, q->data + (q->tail % q->n) * q->size, q->size);
  return pdTRUE;
}
int xQueueReceive(QueueHandle_t q, void *item, TickType_t wait) {
  if (xQueuePeek(q, item, 0) != pdTRUE) {
    if (wait == portMAX_DELAY) longjmp(tx_empty, 1);  // only tx_task waits for ever
    return pdFALSE;
  }
  q->tail++;
  return pdTRUE;
}
int xQueueOverwrite(QueueHandle_t q, const void *item) {
  q->head = q->tail = 0;
  return xQueueSend(q, item, 0);
}
int xTaskCreatePinnedToCore(void (*f)(void *), const char *name, uint32_t stack, void *arg, int prio, void *handle, int core) {
  if (strcmp(name, "gate") == 0) gate_task_f = f;
  if (strcmp(name, "udp_rx") == 0) rx_task_f = f;
  if (strcmp(name, "udp_tx") == 0) tx_task_f = f;
  return pdTRUE;
}
int xTaskCreate(void (*f)(void *), const char *name, uint32_t stack, void *arg, int prio, void *handle) { return pdTRUE; }
void demo_start(void) {}
void demo_model_cmd(const opl_model_cmd_t *cmd) {}
void stub_wdt_feed(void) { wdt_feeds++; }
void __real_esp_panic_handler(void *info) {}

#define RELAY pins[CONFIG_OPL_PIN_RELAY]
void gpio_set_level(int pin, int level) {
  if (pin == CONFIG_OPL_PIN_RELAY && level != pins[pin]) {
    relay_changes++;
    stub_log("relay", "pin %d", level);
  }
  pins[pin] = level;
}
int gpio_get_level(int pin) { return pins[pin]; }  // the e-stop pin stays low: released

// ---------------------------------------------------------------- CAN controllers, relay, car

struct controller {
  int side;  // 0 car, 1 camera
  bool listen_only, enabled, off;
  const twai_event_callbacks_t *cbs;
  void *user;
  const twai_frame_t *queue[64];
  uint32_t head, tail, depth;
  const gate_frame_t *incoming;
};
static struct controller *ctl[2];
static bool deaf[2], mute[2], relay_stuck, car_on = true;  // deaf: hears nothing. mute: its frames never leave
static car_t car;
static uint32_t car_sent[2048], cam_sent[2048], car_got[2048], cam_got[2048];

esp_err_t twai_new_node_onchip(const twai_onchip_node_config_t *c, twai_node_handle_t *out) {
  const int side = c->io_cfg.tx == CONFIG_OPL_PIN_CAN0_TX ? 0 : 1;
  if (ctl[side] != NULL || c->flags.enable_self_test || c->flags.enable_loopback) return 1;  // never hear yourself
  struct controller *n = calloc(1, sizeof(*n));
  n->side = side;
  n->listen_only = c->flags.enable_listen_only;
  n->depth = c->tx_queue_depth + 1;
  *out = ctl[side] = n;
  return ESP_OK;
}
esp_err_t twai_node_register_event_callbacks(twai_node_handle_t n, const twai_event_callbacks_t *c, void *user) {
  n->cbs = c;
  n->user = user;
  return ESP_OK;
}
esp_err_t twai_node_enable(twai_node_handle_t n) {
  n->enabled = true;
  return ESP_OK;
}
esp_err_t twai_node_disable(twai_node_handle_t n) {
  if (n->off) return 1;  // as ESP-IDF: a bus-off node is already stopped
  n->enabled = false;
  return ESP_OK;
}
esp_err_t twai_node_delete(twai_node_handle_t n) {
  if (n->enabled && !n->off) return 1;
  ctl[n->side] = NULL;
  free(n);
  return ESP_OK;
}
esp_err_t twai_node_transmit(twai_node_handle_t n, const twai_frame_t *f, int timeout_ms) {
  if (n->listen_only || n->off || n->head - n->tail >= n->depth) return 1;
  n->queue[n->head++ % 64] = f;
  return ESP_OK;
}
esp_err_t twai_node_receive_from_isr(twai_node_handle_t n, twai_frame_t *f) {
  f->header = (twai_frame_header_t){.id = n->incoming->addr, .dlc = n->incoming->len};
  memcpy(f->buffer, n->incoming->data, n->incoming->len);
  return ESP_OK;
}
esp_err_t twai_node_get_info(twai_node_handle_t n, void *status, twai_node_record_t *r) {
  r->bus_err_num = 0;
  return ESP_OK;
}

static bool joined(void) { return !RELAY || relay_stuck; }
static void hear(int side, const gate_frame_t *f) {
  struct controller *n = ctl[side];
  if (n == NULL || !n->enabled || n->off || deaf[side]) return;
  n->incoming = f;
  const twai_rx_done_event_data_t e = {0};
  n->cbs->on_rx_done(n, &e, n->user);
}
// A frame appears on the wires of one side, sent by the controller of that side (by_us) or by the car or camera.
static void wire(int side, const gate_frame_t *f, bool by_us) {
  for (int s = 0; s < 2; s++) {
    if (s != side && !joined()) continue;
    (s == 0 ? car_got : cam_got)[f->addr & 2047]++;
    if (!by_us || s != side) hear(s, f);
  }
}
static void from_car(void *ctx, const gate_frame_t *f, bool from_camera) {
  (from_camera ? cam_sent : car_sent)[f->addr & 2047]++;
  wire(from_camera ? 1 : 0, f, false);
}
static void bus_off(int side) {
  struct controller *n = ctl[side];
  assert(n != NULL && !n->listen_only);  // only a transmitter can go bus-off
  n->off = true;
  const twai_state_change_event_data_t e = {TWAI_ERROR_PASSIVE, TWAI_ERROR_BUS_OFF};
  n->cbs->on_state_change(n, &e, n->user);
}
static void controllers_send(void) {
  int room[2] = {4, 4};  // about what fits in 1 ms at 500 kbit/s; joined sides share it
  for (int k = 0; k < 4; k++) {
    for (int s = 0; s < 2; s++) {
      struct controller *n = ctl[s];
      int *r = &room[joined() ? 0 : s];
      if (n == NULL || !n->enabled || n->off || mute[s] || n->head == n->tail || *r <= 0) continue;
      (*r)--;
      const twai_frame_t *f = n->queue[n->tail++ % 64];
      gate_frame_t g = {.addr = f->header.id, .len = (uint8_t)f->buffer_len};
      memcpy(g.data, f->buffer, f->buffer_len);
      const twai_tx_done_event_data_t e = {true, f};
      n->cbs->on_tx_done(n, &e, n->user);
      wire(s, &g, true);
    }
  }
}

// ---------------------------------------------------------------- UDP socket and phone

#define PHONE_IP 0x0204a8c0u
#define OTHER_IP 0x0304a8c0u
typedef struct {
  uint32_t ip;
  uint16_t port, len;
  uint8_t data[256];
} datagram_t;
static datagram_t inbox[512];
static int inbox_n, inbox_at;

static struct {
  uint32_t session, seq, nonce;
  uint16_t port;
  bool alive, sends_can;
  int beats_from;
  opl_health_t health;
  bool have_health;
  uint64_t echo_t, echo_at;
} phone;
static const uint8_t KEY[OPL_KEY_LEN] = OPL_KEY_BYTES;

static void deliver(uint32_t ip, uint16_t port, const uint8_t *data, size_t len) {
  if (inbox_n >= 512 || len > sizeof(inbox[0].data)) return;
  datagram_t *d = &inbox[inbox_n++];
  d->ip = ip;
  d->port = port;
  d->len = (uint16_t)len;
  memcpy(d->data, data, len);
}
int stub_socket(int domain, int type, int protocol) { return 3; }
int stub_bind(int s, const struct sockaddr *a, socklen_t len) { return 0; }
int stub_recvfrom(int s, void *buf, size_t len, int flags, struct sockaddr *from, socklen_t *from_len) {
  if (inbox_at == inbox_n) longjmp(rx_empty, 1);
  const datagram_t *d = &inbox[inbox_at++];
  memcpy(buf, d->data, d->len);
  struct sockaddr_in *in = (struct sockaddr_in *)from;
  in->sin_addr.s_addr = d->ip;
  in->sin_port = d->port;
  return d->len;
}
int stub_sendto(int s, const void *buf, size_t len, int flags, const struct sockaddr *to, socklen_t to_len) {
  const struct sockaddr_in *in = (const struct sockaddr_in *)to;
  opl_msg_t m;
  if (in->sin_addr.s_addr != PHONE_IP || in->sin_port != phone.port || opl_decode(buf, len, KEY, &m) != OPL_OK) return (int)len;
  if (m.type == OPL_WELCOME) {
    phone.session = m.session;
    phone.seq = 0;
    phone.have_health = false;
  }
  if (m.session == phone.session) {  // the newest message of the bridge, which every heartbeat names
    phone.echo_t = m.t_us;
    phone.echo_at = (uint64_t)T;
  }
  if (m.type == OPL_HEALTH && m.session == phone.session) phone.have_health = opl_unpack_health(m.payload, m.len, &phone.health);
  return (int)len;
}

static void say(uint8_t type, const uint8_t *payload, size_t len) {
  uint8_t b[256];
  const bool hello = type == OPL_HELLO;
  const size_t n = opl_encode(b, sizeof(b), type, hello ? 0 : phone.session, hello ? 0 : ++phone.seq, (uint64_t)T, payload, len, KEY);
  assert(n != 0);
  deliver(PHONE_IP, phone.port, b, n);
}
static void hello(void) {
  uint8_t p[4];
  opl_pack_hello(p, sizeof(p), ++phone.nonce);
  phone.alive = phone.sends_can = true;
  phone.session = 0;
  say(OPL_HELLO, p, sizeof(p));
}
static void set_mode(uint16_t mode) {
  uint8_t p[8];
  const opl_set_safety_t v = {mode, 0, 0};
  say(OPL_SET_SAFETY, p, opl_pack_set_safety(p, sizeof(p), &v));
}
static void put_bits(uint8_t *d, int first, int width, uint32_t v) {
  for (int i = 0; i < width; i++) {
    if ((v >> (width - 1 - i)) & 1U) d[(first + i) / 8] |= (uint8_t)(0x80U >> ((first + i) % 8));
  }
}
// Ford steering, inactive: what openpilot sends while not engaged, allowed by the gate at any time.
static void send_can(void) {
  uint8_t list[64];
  size_t used = 0;
  list[0] = 0;
  opl_can_frame_t f = {.addr = 0x3D3, .len = 8};
  put_bits(f.data, 0, 11, 1000);
  put_bits(f.data, 11, 13, 4096);
  put_bits(f.data, 24, 11, 1000);
  put_bits(f.data, 40, 10, 512);
  opl_can_append(list, sizeof(list), &used, &f);
  say(OPL_CAN_TX, list, used);
}
static void phone_step(void) {
  if (!phone.alive || phone.session == 0) return;
  if (ms() % 50 == 0) {
    const opl_heartbeat_t beat = {car.cruise_engaged, phone.echo_t, (uint32_t)((uint64_t)T - phone.echo_at)};
    uint8_t p[OPL_HEARTBEAT_LEN];
    say(OPL_HEARTBEAT, p, opl_pack_heartbeat(p, sizeof(p), &beat));
  }
  if (phone.sends_can && ms() % 50 == 25) send_can();
}

// ---------------------------------------------------------------- the pass

static gate_status_t status(void) {
  gate_status_t s;
  gate_get_status(&s);
  return s;
}
#define CHECK(what)                                     \
  do {                                                  \
    if (!(what)) {                                      \
      printf("  FAIL at %d ms: %s\n", ms(), #what);     \
      failures++;                                       \
    }                                                   \
  } while (0)

#ifdef GATE_HOST_QUIET_US  // gate.h has release reasons (an older tree does not)
#define CHECK_REASON(r) CHECK(status().release_reason == (r))
#else
#define CHECK_REASON(r)
#endif

static int relay_dead_ms;  // the relay intercepts and one side cannot take part
void vTaskDelay(TickType_t ticks) {
  if (RELAY) {
    bool dead = false;
    for (int s = 0; s < 2; s++) dead |= ctl[s] == NULL || !ctl[s]->enabled || ctl[s]->off || ctl[s]->listen_only;
    relay_dead_ms += dead;
  }
  T += 1000;
  if (T >= end_at) longjmp(done, 1);
  if (car_on) car_step(&car, (uint64_t)T, from_car, NULL);
  controllers_send();
  if (ms() == 20) hello();
  script();  // before the phone, so that junk is ahead of its datagrams
  phone_step();
  if (tx_task_f != NULL && !setjmp(tx_empty)) tx_task_f(NULL);
  if (rx_task_f != NULL && !setjmp(rx_empty)) rx_task_f(NULL);
  inbox_n = inbox_at = 0;
}

// ---------------------------------------------------------------- scenarios

static void engage(void) {
  if (ms() == 300) set_mode(6);  // Ford
  if (ms() == 1500) car_set_cruise(&car, true);
}
static void forwarding(uint32_t *mark, int from_ms, int to_ms) {  // both ways, with the relay intercepting
  if (ms() == from_ms) {
    mark[0] = cam_sent[0x187], mark[1] = car_got[0x187], mark[2] = car_sent[0x415], mark[3] = cam_got[0x415];
  }
  if (ms() == to_ms) {
    CHECK(cam_sent[0x187] - mark[0] > 5);
    CHECK(car_got[0x187] - mark[1] + 2 >= cam_sent[0x187] - mark[0]);
    CHECK(cam_got[0x415] - mark[3] + 2 >= car_sent[0x415] - mark[2]);
  }
}
static uint32_t mark[4];

static void s_drive(void) {
  engage();
  if (ms() == 2900) {
    CHECK(RELAY && status().controls_allowed && status().faults == 0 && status().tx_sent > 40);
    CHECK(wdt_feeds > 2800);
  }
  forwarding(mark, 2000, 2900);
}

static int side;  // which controller the fault is on
static void s_busoff(void) {
  engage();
  if (ms() == 3000) bus_off(side);
  if (ms() == 3003) {
    CHECK(!RELAY && status().mode == 0);
    CHECK_REASON(GATE_REL_HARDWARE);
  }
  if (ms() == 3100) set_mode(6);  // while the controller is held
  if (ms() == 3200) CHECK(!RELAY && status().mode == 0 && status().faults == 0);
  forwarding(mark, 3200, 3900);   // stock wiring meanwhile
  if (ms() == 4300) set_mode(6);  // after the hold
  if (ms() == 4400) CHECK(RELAY && status().mode == 6);
  forwarding(mark, 4400, 5400);
  if (ms() == 5400) CHECK(relay_dead_ms <= 2);
}

static void s_deaf(void) {
  engage();
  if (ms() == 3000) deaf[side] = true;
  if (ms() == 3600) {
    CHECK(!RELAY);
    CHECK_REASON(GATE_REL_BUS_QUIET);
  }
  if (ms() == 4000) set_mode(6);  // still deaf: may close again, must let go again
  if (ms() == 4700) CHECK(!RELAY);
}

static void s_stuck_tx(void) {
  engage();
  if (ms() == 3000) {
    mute[side] = true;
    memset(car_got, 0, sizeof(car_got));
  }
  if (ms() == 3250) {
    CHECK(!RELAY);
    // with traffic towards the stuck side the queue fills first and the gate lets go for the failed forwards
    CHECK_REASON(side == 0 ? GATE_REL_HARDWARE : GATE_REL_FWD_FAIL);
  }
  if (ms() == 3400) set_mode(6);  // still held
  if (ms() == 3500) CHECK(!RELAY);
  if (ms() == 4500) set_mode(6);  // hold over, still cannot send: closes and lets go again
  if (ms() == 4900) CHECK(!RELAY);
}

static void s_relay_stuck(void) {
  relay_stuck = true;
  if (ms() == 300) set_mode(6);
  if (ms() == 500) CHECK(!RELAY && (status().faults & GATE_FAULT_RELAY_MALFUNCTION));
}

static void s_no_can_tx(void) {
  engage();
  if (ms() == 3000) phone.sends_can = false;
  if (ms() == 4100) {
    CHECK(!RELAY && !status().controls_allowed);
    CHECK_REASON(GATE_REL_HOST_QUIET);
  }
}

static void s_death(void) {
  engage();
  if (ms() == 2900) CHECK(RELAY && status().controls_allowed);
  if (ms() == 3000) phone.alive = false;
  if (ms() == 3400) CHECK(!status().controls_allowed);
  if (ms() == 4100) CHECK(!RELAY);
}

static void s_reconnect(void) {
  engage();
  if (ms() == 3000) {
    phone.port++;  // the app restarts: new socket, new session
    hello();
  }
  if (ms() == 3200) CHECK(!RELAY && phone.session != 0);
  if (ms() == 3300) set_mode(6);
  if (ms() == 4500) CHECK(RELAY && status().controls_allowed);
}

static void junk(uint32_t ip, uint8_t type, uint32_t session, bool magic, size_t len) {
  uint8_t b[64] = {magic ? 'O' : 'x', 'L', OPL_VERSION, type, (uint8_t)session, (uint8_t)(session >> 8), (uint8_t)(session >> 16),
                   (uint8_t)(session >> 24)};
  deliver(ip, ip == PHONE_IP ? phone.port : 999, b, len);
}
static void s_flood(void) {
  engage();
  if (ms() >= 2000 && ms() < 5000) {
    for (int i = 0; i < 40; i++) {
      junk(OTHER_IP, OPL_HEARTBEAT, 1234, false, 41);          // not this protocol
      junk(OTHER_IP, OPL_HEARTBEAT, 1234, true, 41);           // no such session
      junk(OTHER_IP, OPL_HELLO, 0, true, 44);                  // forged HELLOs
      junk(OTHER_IP, OPL_HEARTBEAT, phone.session, true, 41);  // the session number, from another address
      junk(PHONE_IP, OPL_HEARTBEAT, 1234, true, 8);            // too short
      junk(PHONE_IP, OPL_HEARTBEAT, 1234, true, 41);           // the phone's address forged, wrong session
    }
  }
  if (ms() >= 2000 && ms() < 5000 && ms() % 10 == 0) CHECK(RELAY && status().controls_allowed);
}

static void s_one_controller(void) {
  if (ms() == 300) set_mode(6);
  if (ms() % 100 == 0) CHECK(!RELAY);
  if (ms() == 3000) {
    CHECK(relay_changes == 0 && status().mode == 0 && status().faults == 0 && !status().relay_intercept);
    CHECK(phone.have_health && phone.health.relay_intercept == 0 && phone.health.faults == 0);
    CHECK(ctl[0] != NULL && ctl[0]->listen_only && ctl[1] == NULL);
  }
}

int main(int argc, char **argv) {
  static const struct {
    const char *name;
    void (*f)(void);
    int side, ms;
  } all[] = {{"drive", s_drive, 0, 3000},          {"busoff0", s_busoff, 0, 5500},       {"busoff2", s_busoff, 1, 5500},
             {"deaf0", s_deaf, 0, 4800},           {"deaf2", s_deaf, 1, 4800},           {"stucktx0", s_stuck_tx, 0, 5000},
             {"stucktx2", s_stuck_tx, 1, 5000},    {"relaystuck", s_relay_stuck, 0, 600}, {"nocantx", s_no_can_tx, 0, 4200},
             {"phonedeath", s_death, 0, 4200},     {"reconnect", s_reconnect, 0, 4600},  {"junkflood", s_flood, 0, 5200},
             {"onecontroller", s_one_controller, 0, 3100}};
  for (size_t i = 0; argc == 2 && i < sizeof(all) / sizeof(all[0]); i++) {
    if (strcmp(argv[1], all[i].name) != 0) continue;
    script = all[i].f;
    side = all[i].side;
    end_at = all[i].ms * 1000LL;
    phone.port = 5000;
    T = 1000;
    car_init(&car, (uint64_t)T);
    app_main();
    assert(gate_task_f != NULL && rx_task_f != NULL && tx_task_f != NULL);
    if (!setjmp(done)) gate_task_f(NULL);
    printf("%-14s %s\n", all[i].name, failures ? "FAIL" : "ok");
    return failures != 0;
  }
  return 2;
}
