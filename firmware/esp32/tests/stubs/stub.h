// The parts of ESP-IDF 5.5.1 and FreeRTOS that the platform files use, for the host test. ../platform.c implements the
// functions that are only declared here. Behaviour that matters is copied from the drivers; nothing else is promised.
#ifndef OPL_STUB_H
#define OPL_STUB_H
#include <arpa/inet.h>
#include <assert.h>
#include <inttypes.h>
#include <netinet/in.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

typedef int esp_err_t, BaseType_t;
typedef uint32_t TickType_t;
#define ESP_OK 0
#define pdTRUE 1
#define pdFALSE 0
#define pdMS_TO_TICKS(x) (x)
#define portMAX_DELAY 0xffffffffu
#define IRAM_ATTR
#define ESP_ERROR_CHECK(x)                                     \
  do {                                                         \
    if ((x) != ESP_OK) {                                       \
      printf("ESP_ERROR_CHECK %s:%d\n", __FILE__, __LINE__);   \
      exit(9);                                                 \
    }                                                          \
  } while (0)

int64_t esp_timer_get_time(void);
void stub_log(const char *tag, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
#define ESP_LOGE stub_log
#define ESP_LOGW stub_log
#define ESP_LOGI stub_log
#define ESP_EARLY_LOGE stub_log
#define ESP_EARLY_LOGW stub_log
#define esp_rom_printf printf

// FreeRTOS: queues are real, tasks are recorded and run by the test
typedef struct queue {
  uint32_t n, size, head, tail;
  uint8_t *data;
} *QueueHandle_t;
QueueHandle_t xQueueCreate(uint32_t n, uint32_t size);
int xQueueSend(QueueHandle_t q, const void *item, TickType_t wait);
int xQueueSendFromISR(QueueHandle_t q, const void *item, BaseType_t *woken);
int xQueueReceive(QueueHandle_t q, void *item, TickType_t wait);
int xQueuePeek(QueueHandle_t q, void *item, TickType_t wait);
int xQueueOverwrite(QueueHandle_t q, const void *item);
void vTaskDelay(TickType_t ticks);
int xTaskCreatePinnedToCore(void (*f)(void *), const char *name, uint32_t stack, void *arg, int prio, void *handle, int core);
int xTaskCreate(void (*f)(void *), const char *name, uint32_t stack, void *arg, int prio, void *handle);
#define uxTaskGetStackHighWaterMark(t) 1u
#define configMAX_PRIORITIES 25
#define portNUM_PROCESSORS 2

// system
uint32_t esp_random(void);
void esp_fill_random(void *p, size_t n);
#define esp_register_shutdown_handler(f) ((void)(f), ESP_OK)
#define esp_reset_reason() 1
#define uart_read_bytes(...) 0
#define esp_event_loop_create_default() ESP_OK

// TWAI
typedef struct {
  uint32_t id;
  uint16_t dlc;
  uint32_t ide : 1, rtr : 1, fdf : 1, brs : 1, esi : 1;
} twai_frame_header_t;
typedef struct {
  twai_frame_header_t header;
  uint8_t *buffer;
  size_t buffer_len;
} twai_frame_t;
typedef struct controller *twai_node_handle_t;
typedef enum { TWAI_ERROR_ACTIVE, TWAI_ERROR_WARNING, TWAI_ERROR_PASSIVE, TWAI_ERROR_BUS_OFF } twai_error_state_t;
typedef struct {
  int unused;
} twai_rx_done_event_data_t;
typedef struct {
  bool is_tx_success;
  const twai_frame_t *done_tx_frame;
} twai_tx_done_event_data_t;
typedef struct {
  twai_error_state_t old_sta, new_sta;
} twai_state_change_event_data_t;
typedef struct {
  bool (*on_tx_done)(twai_node_handle_t, const twai_tx_done_event_data_t *, void *);
  bool (*on_rx_done)(twai_node_handle_t, const twai_rx_done_event_data_t *, void *);
  bool (*on_state_change)(twai_node_handle_t, const twai_state_change_event_data_t *, void *);
} twai_event_callbacks_t;
typedef struct {
  uint32_t bus_err_num;
} twai_node_record_t;
typedef struct {
  struct {
    int tx, rx, quanta_clk_out, bus_off_indicator;
  } io_cfg;
  struct {
    uint32_t bitrate;
    uint16_t sp_permill;
  } bit_timing, data_timing;
  int8_t fail_retry_cnt;
  uint32_t tx_queue_depth;
  struct {
    uint32_t enable_listen_only : 1, enable_self_test : 1, enable_loopback : 1, no_receive_rtr : 1;
  } flags;
} twai_onchip_node_config_t;
esp_err_t twai_new_node_onchip(const twai_onchip_node_config_t *config, twai_node_handle_t *out);
esp_err_t twai_node_register_event_callbacks(twai_node_handle_t n, const twai_event_callbacks_t *cbs, void *user);
esp_err_t twai_node_enable(twai_node_handle_t n);
esp_err_t twai_node_disable(twai_node_handle_t n);
esp_err_t twai_node_delete(twai_node_handle_t n);
esp_err_t twai_node_transmit(twai_node_handle_t n, const twai_frame_t *f, int timeout_ms);
esp_err_t twai_node_receive_from_isr(twai_node_handle_t n, twai_frame_t *f);
esp_err_t twai_node_get_info(twai_node_handle_t n, void *status, twai_node_record_t *record);

// GPIO, clock and RTC watchdog
typedef enum { GPIO_MODE_INPUT, GPIO_MODE_INPUT_OUTPUT } gpio_mode_t;
enum { GPIO_PULLUP_DISABLE, GPIO_PULLUP_ENABLE, GPIO_PULLDOWN_DISABLE = 0, GPIO_PULLDOWN_ENABLE = 1 };
typedef struct {
  uint64_t pin_bit_mask;
  gpio_mode_t mode;
  int pull_up_en, pull_down_en;
} gpio_config_t;
#define gpio_reset_pin(pin) ((void)(pin))
#define gpio_set_direction(pin, mode) ((void)(pin), (void)(mode))
#define gpio_config(c) ((void)(c), ESP_OK)
void gpio_set_level(int pin, int level);
int gpio_get_level(int pin);
#define gpio_ll_set_level(dev, pin, level) gpio_set_level(pin, level)
typedef int soc_module_clk_t;
#define SOC_MOD_CLK_RTC_SLOW 0
#define ESP_CLK_TREE_SRC_FREQ_PRECISION_CACHED 0
#define esp_clk_tree_src_get_freq_hz(clk, precision, hz) (*(hz) = 136000, ESP_OK)
typedef struct {
  int unused;
} wdt_hal_context_t;
enum { WDT_RWDT, WDT_STAGE0, WDT_STAGE_ACTION_RESET_RTC };
void stub_wdt_feed(void);
#define wdt_hal_init(ctx, inst, prescaler, intr) ((void)(ctx))
#define wdt_hal_write_protect_disable(ctx) ((void)(ctx))
#define wdt_hal_write_protect_enable(ctx) ((void)(ctx))
#define wdt_hal_config_stage(ctx, stage, ticks, action) ((void)(ctx))
#define wdt_hal_enable(ctx) ((void)(ctx))
#define wdt_hal_feed(ctx) ((void)(ctx), stub_wdt_feed())

// network: the UDP socket is the test's, Wi-Fi only records nothing
int stub_socket(int domain, int type, int protocol);
int stub_bind(int s, const struct sockaddr *a, socklen_t len);
int stub_recvfrom(int s, void *buf, size_t len, int flags, struct sockaddr *from, socklen_t *from_len);
int stub_sendto(int s, const void *buf, size_t len, int flags, const struct sockaddr *to, socklen_t to_len);
typedef struct {
  int unused;
} esp_netif_t;
#define ESP_NETIF_OP_SET 0
#define ESP_NETIF_ROUTER_SOLICITATION_ADDRESS 1
#define ESP_NETIF_DOMAIN_NAME_SERVER 2
#define esp_netif_init() ESP_OK
#define esp_netif_create_default_wifi_ap() NULL
#define esp_netif_dhcps_stop(n) ESP_OK
#define esp_netif_dhcps_option(n, op, id, value, len) ((void)(n), (void)(value), ESP_OK)
#define esp_netif_dhcps_start(n) ESP_OK
#define ESP_ERR_NVS_NO_FREE_PAGES 1
#define ESP_ERR_NVS_NEW_VERSION_FOUND 2
#define nvs_flash_init() ESP_OK
#define nvs_flash_erase() ESP_OK
typedef struct {
  int unused;
} wifi_init_config_t;
#define WIFI_INIT_CONFIG_DEFAULT() {0}
typedef struct {
  struct {
    char ssid[32], password[64];
    int channel, max_connection, authmode, sae_pwe_h2e;
    struct {
      bool required;
    } pmf_cfg;
  } ap;
} wifi_config_t;
enum { WIFI_STORAGE_RAM, WIFI_AUTH_WPA2_WPA3_PSK, WIFI_AUTH_WPA3_PSK, WPA3_SAE_PWE_BOTH, WIFI_MODE_AP, WIFI_IF_AP };
#define esp_wifi_init(c) ((void)(c), ESP_OK)
#define esp_wifi_set_storage(s) ESP_OK
#define esp_wifi_set_mode(m) ESP_OK
#define esp_wifi_set_config(i, c) ((void)(c), ESP_OK)
#define esp_wifi_start() ESP_OK
#endif
