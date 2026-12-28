// The transport brings up one network interface; the UDP side is the same for all of them. Nothing here can block the gate
// task: it only touches queues, without waiting. rx_task sorts datagrams before queueing them, so that traffic from another
// device cannot push the phone's heartbeats out. The node checks everything again, the HMAC included.
#include <string.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "sdkconfig.h"

#include "board.h"
#include "opl_secrets.h"

#if CONFIG_OPL_TRANSPORT_WIFI
#include "esp_wifi.h"
#include "nvs_flash.h"
#elif CONFIG_OPL_TRANSPORT_USB_NCM
#include "bootloader_random.h"
#include "tinyusb.h"
#include "tinyusb_net.h"
#include "esp_netif_net_stack.h"
#elif CONFIG_OPL_TRANSPORT_QEMU_ETH
#include "bootloader_random.h"
#include "esp_eth.h"
#include "esp_eth_mac_openeth.h"
#include "esp_eth_netif_glue.h"
#endif

#define IN_SLOTS 8
#define HELLO_SLOTS 2
#define OUT_SLOTS 12

static const char *TAG = "net";
typedef struct {
  net_peer_t peer;
  uint32_t session;
} current_t;

static QueueHandle_t in_queue, hello_queue, out_queue, current_queue;
static current_t current;  // as last given to current_queue; the gate task's copy
static int sock = -1;
static uint32_t drops;

#if CONFIG_OPL_TRANSPORT_WIFI || CONFIG_OPL_TRANSPORT_USB_NCM
// Our DHCP server hands out an address and no router and no DNS server, so that the phone keeps using cellular for the rest.
static void dhcp_offer_address_only(esp_netif_t *netif) {
  uint8_t no = 0;
  (void)esp_netif_dhcps_stop(netif);
  ESP_ERROR_CHECK(esp_netif_dhcps_option(netif, ESP_NETIF_OP_SET, ESP_NETIF_ROUTER_SOLICITATION_ADDRESS, &no, sizeof(no)));
  ESP_ERROR_CHECK(esp_netif_dhcps_option(netif, ESP_NETIF_OP_SET, ESP_NETIF_DOMAIN_NAME_SERVER, &no, sizeof(no)));
  ESP_ERROR_CHECK(esp_netif_dhcps_start(netif));
}
#endif

#if CONFIG_OPL_TRANSPORT_WIFI
static bool transport_start(void) {
  if (strlen(OPL_WIFI_PASS) < 8) {
    ESP_LOGE(TAG, "no Wi-Fi password was built in: no access point (there is no open one)");
    return false;
  }
  esp_err_t e = nvs_flash_init();  // Wi-Fi calibration data
  if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    ESP_ERROR_CHECK(nvs_flash_erase());
    e = nvs_flash_init();
  }
  ESP_ERROR_CHECK(e);
  esp_netif_t *netif = esp_netif_create_default_wifi_ap();
  const wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&init));
  ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));  // no flash writes while driving: they stall both cores
  wifi_config_t cfg = {.ap = {.ssid = CONFIG_OPL_WIFI_SSID, .password = OPL_WIFI_PASS, .channel = CONFIG_OPL_WIFI_CHANNEL,
                              .max_connection = 2, .authmode = WIFI_AUTH_WPA3_PSK,
                              .sae_pwe_h2e = WPA3_SAE_PWE_BOTH, .pmf_cfg = {.required = true}}};  // no forged deauthentication
  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &cfg));
  ESP_ERROR_CHECK(esp_wifi_start());
  dhcp_offer_address_only(netif);
  ESP_LOGI(TAG, "access point \"%s\", channel %d, bridge address 192.168.4.1", CONFIG_OPL_WIFI_SSID, CONFIG_OPL_WIFI_CHANNEL);
  return true;
}

#elif CONFIG_OPL_TRANSPORT_USB_NCM
// TinyUSB's NCM device is the wire; an esp_netif with a DHCP server sits on it.
static esp_netif_t *usb_netif;

static esp_err_t netif_transmit(void *h, void *buffer, size_t len) {
  (void)tinyusb_net_send_sync(buffer, (uint16_t)len, NULL, pdMS_TO_TICKS(20));  // dropped if the phone is not reading
  return ESP_OK;
}
static void netif_free_rx(void *h, void *buffer) { free(buffer); }

static esp_err_t usb_receive(void *buffer, uint16_t len, void *ctx) {
  void *copy = malloc(len);
  if (copy == NULL) return ESP_ERR_NO_MEM;
  memcpy(copy, buffer, len);
  return esp_netif_receive(usb_netif, copy, len, NULL);  // netif_free_rx frees it
}

static bool transport_start(void) {
  bootloader_random_enable();  // the radio is off: keep a true random source for esp_random
  static const esp_netif_ip_info_t ip = {.ip = {ESP_IP4TOADDR(192, 168, 7, 1)}, .netmask = {ESP_IP4TOADDR(255, 255, 255, 0)}};
  esp_netif_inherent_config_t base = {.flags = ESP_NETIF_DHCP_SERVER | ESP_NETIF_FLAG_AUTOUP, .ip_info = &ip,
                                      .if_key = "usb", .if_desc = "usb ncm", .route_prio = 10};
  const esp_netif_driver_ifconfig_t driver = {.handle = (void *)1, .transmit = netif_transmit, .driver_free_rx_buffer = netif_free_rx};
  const esp_netif_config_t cfg = {.base = &base, .driver = &driver, .stack = ESP_NETIF_NETSTACK_DEFAULT_ETH};
  usb_netif = esp_netif_new(&cfg);
  assert(usb_netif != NULL);
  const tinyusb_config_t usb = {0};
  ESP_ERROR_CHECK(tinyusb_driver_install(&usb));
  tinyusb_net_config_t net = {.on_recv_callback = usb_receive};
  ESP_ERROR_CHECK(esp_read_mac(net.mac_addr, ESP_MAC_ETH));  // the host's side of the cable
  ESP_ERROR_CHECK(tinyusb_net_init(TINYUSB_USBDEV_0, &net));
  uint8_t mac[6];
  memcpy(mac, net.mac_addr, sizeof(mac));
  mac[0] |= 0x02;  // our side: a different, locally administered address
  mac[5] ^= 0x01;
  ESP_ERROR_CHECK(esp_netif_set_mac(usb_netif, mac));
  esp_netif_action_start(usb_netif, NULL, 0, NULL);
  dhcp_offer_address_only(usb_netif);
  ESP_LOGI(TAG, "USB Ethernet (NCM) on the native USB port, bridge address 192.168.7.1");
  return true;
}

#elif CONFIG_OPL_TRANSPORT_QEMU_ETH
static bool transport_start(void) {
  bootloader_random_enable();
  const esp_netif_config_t cfg = ESP_NETIF_DEFAULT_ETH();
  esp_netif_t *netif = esp_netif_new(&cfg);
  const eth_mac_config_t mac_cfg = ETH_MAC_DEFAULT_CONFIG();
  eth_phy_config_t phy_cfg = ETH_PHY_DEFAULT_CONFIG();
  phy_cfg.autonego_timeout_ms = 100;
  esp_eth_config_t eth = ETH_DEFAULT_CONFIG(esp_eth_mac_new_openeth(&mac_cfg), esp_eth_phy_new_dp83848(&phy_cfg));
  // QEMU does not reset its timers with the chip: an alarm of the periodic link check, left armed across a reset, can crash
  // the next boot. The link is checked once at the start.
  eth.check_link_period_ms = 3600000;
  esp_eth_handle_t handle = NULL;
  ESP_ERROR_CHECK(esp_eth_driver_install(&eth, &handle));
  ESP_ERROR_CHECK(esp_netif_attach(netif, esp_eth_new_netif_glue(handle)));
  ESP_ERROR_CHECK(esp_eth_start(handle));
  ESP_LOGI(TAG, "QEMU Ethernet (test only)");
  return true;
}
#endif

// NULL: not worth the gate task's time.
static QueueHandle_t sort_datagram(const net_packet_t *p) {
  const uint8_t *b = p->data;
  if (p->len < OPL_HEADER_LEN + OPL_TAG_LEN || p->len > OPL_MAX_DATAGRAM || b[0] != 'O' || b[1] != 'L' || (b[2] != OPL_VERSION && b[3] != OPL_HELLO)) {
    return NULL;
  }
  if (b[3] == OPL_HELLO) return hello_queue;
  current_t now;
  if (xQueuePeek(current_queue, &now, 0) != pdTRUE || now.session == 0) return NULL;
  const uint32_t session = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
  if (session != now.session || p->peer.ip != now.peer.ip || p->peer.port != now.peer.port) return NULL;
  return in_queue;
}

static void rx_task(void *arg) {
  static net_packet_t p;
  for (;;) {
    struct sockaddr_in from;
    socklen_t from_len = sizeof(from);
    const int n = recvfrom(sock, p.data, sizeof(p.data), 0, (struct sockaddr *)&from, &from_len);
    if (n < 0) {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }
    p.len = (uint16_t)n;
    p.peer.ip = from.sin_addr.s_addr;
    p.peer.port = from.sin_port;
    QueueHandle_t q = sort_datagram(&p);
    if (q == NULL || xQueueSend(q, &p, 0) != pdTRUE) drops++;
  }
}

static void tx_task(void *arg) {
  static net_packet_t p;
  for (;;) {
    if (xQueueReceive(out_queue, &p, portMAX_DELAY) != pdTRUE) continue;
    struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = p.peer.port, .sin_addr.s_addr = p.peer.ip};
    if (sendto(sock, p.data, p.len, 0, (struct sockaddr *)&to, sizeof(to)) < 0) drops++;
  }
}

bool net_start(void) {
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  if (!transport_start()) return false;
  in_queue = xQueueCreate(IN_SLOTS, sizeof(net_packet_t));
  hello_queue = xQueueCreate(HELLO_SLOTS, sizeof(net_packet_t));
  out_queue = xQueueCreate(OUT_SLOTS, sizeof(net_packet_t));
  current_queue = xQueueCreate(1, sizeof(current_t));
  sock = socket(AF_INET, SOCK_DGRAM, 0);
  struct sockaddr_in me = {.sin_family = AF_INET, .sin_port = htons(OPL_UDP_PORT), .sin_addr.s_addr = htonl(INADDR_ANY)};
  if (in_queue == NULL || hello_queue == NULL || out_queue == NULL || current_queue == NULL || sock < 0 || bind(sock, (struct sockaddr *)&me, sizeof(me)) != 0) {
    ESP_LOGE(TAG, "cannot open UDP port %d", OPL_UDP_PORT);
    return false;
  }
  // core 0 with the network stack; below it in priority
  xTaskCreatePinnedToCore(rx_task, "udp_rx", 3072, NULL, 12, NULL, 0);
  xTaskCreatePinnedToCore(tx_task, "udp_tx", 3072, NULL, 12, NULL, 0);
  return true;
}

void net_set_peer(const net_peer_t *peer, uint32_t session) {
  if (current_queue == NULL || (session == current.session && peer->ip == current.peer.ip && peer->port == current.peer.port)) return;
  current.peer = *peer;
  current.session = session;
  (void)xQueueOverwrite(current_queue, &current);
}

bool net_receive(net_packet_t *p) { return in_queue != NULL && xQueueReceive(in_queue, p, 0) == pdTRUE; }
bool net_receive_hello(net_packet_t *p) { return hello_queue != NULL && xQueueReceive(hello_queue, p, 0) == pdTRUE; }

void net_send(const net_peer_t *peer, const uint8_t *buf, size_t len) {
  static net_packet_t p;  // only the gate task comes here
  if (out_queue == NULL || len > OPL_MAX_DATAGRAM) return;
  p.peer = *peer;
  p.len = (uint16_t)len;
  memcpy(p.data, buf, len);
  if (xQueueSend(out_queue, &p, 0) != pdTRUE) drops++;
}

uint32_t net_drops(void) { return drops; }
