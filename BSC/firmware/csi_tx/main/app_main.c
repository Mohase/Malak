/*
 * BSC thesis firmware -- CSI transmitter.
 *
 * Broadcasts ESP-NOW frames at a fixed rate so the receiver has a steady
 * stream to extract CSI from. The payload is just an incrementing counter;
 * the RX copies it into packet_id, which lets the host separate over-the-air
 * loss (packet_id gaps) from host-side loss (seq gaps).
 *
 * Channel, bandwidth, PHY mode and rate MUST match the receiver.
 *
 * Sends via a periodic FreeRTOS task rather than usleep() in a loop, so the
 * interval does not drift with the time esp_now_send() itself takes.
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "nvs_flash.h"

#include "esp_mac.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

/* ── Configuration ──────────────────────────────────────────────────────── */

#define CONFIG_LESS_INTERFERENCE_CHANNEL    1
#define CONFIG_WIFI_BANDWIDTH               WIFI_BW20
#define CONFIG_ESP_NOW_PHYMODE              WIFI_PHY_MODE_HT20
#define CONFIG_ESP_NOW_RATE                 WIFI_PHY_RATE_MCS0_LGI

/* Packets per second. 100 Hz suits localisation and is generous for
 * breathing (0.1-0.5 Hz). Override at build time:  idf.py build -DTX_RATE_HZ=50
 * Must divide 1000 evenly to land on whole FreeRTOS ticks at 1000 Hz. */
#ifndef TX_RATE_HZ
#define TX_RATE_HZ                          100
#endif

/* Per-second summary on the TX console. Safe here -- unlike the RX, this
 * board's UART carries no binary stream to corrupt. */
#define DIAG_MODE                           1

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
#define ESP_IF_WIFI_STA ESP_MAC_WIFI_STA
#endif

/* Must match the RX filter. */
static const uint8_t CONFIG_CSI_SEND_MAC[] = {0x1a, 0x00, 0x00, 0x00, 0x00, 0x00};

static volatile uint32_t s_attempted = 0;
static volatile uint32_t s_done_ok   = 0;
static volatile uint32_t s_done_fail = 0;

static void espnow_send_cb(const esp_now_send_info_t *tx_info, esp_now_send_status_t status)
{
    (void)tx_info;
    if (status == ESP_NOW_SEND_SUCCESS) {
        s_done_ok++;
    } else {
        s_done_fail++;
    }
}

static void wifi_init(void)
{
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(esp_netif_init());

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(ESP_IF_WIFI_STA, CONFIG_WIFI_BANDWIDTH));
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL,
                                         WIFI_SECOND_CHAN_NONE));
    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, CONFIG_CSI_SEND_MAC));
}

static void wifi_esp_now_init(esp_now_peer_info_t peer)
{
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_set_pmk((uint8_t *)"pmk1234567890123"));
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(esp_now_register_send_cb(espnow_send_cb));

    esp_now_rate_config_t rate_config = {
        .phymode = CONFIG_ESP_NOW_PHYMODE,
        .rate    = CONFIG_ESP_NOW_RATE,
        .ersu    = false,
        .dcm     = false,
    };
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(peer.peer_addr, &rate_config));
}

static void tx_task(void *arg)
{
    const uint8_t *peer_addr = (const uint8_t *)arg;
    const TickType_t period = pdMS_TO_TICKS(1000 / TX_RATE_HZ);
    TickType_t last_wake = xTaskGetTickCount();
    uint32_t count = 0;

#if DIAG_MODE
    TickType_t last_diag = last_wake;
#endif

    while (true) {
        if (esp_now_send(peer_addr, (const uint8_t *)&count, sizeof(count)) != ESP_OK) {
            s_done_fail++;
        }
        s_attempted++;
        count++;

#if DIAG_MODE
        if ((xTaskGetTickCount() - last_diag) >= pdMS_TO_TICKS(1000)) {
            last_diag = xTaskGetTickCount();
            printf("TX  sent=%lu  ok=%lu  fail=%lu  (target %d Hz)\n",
                   (unsigned long)s_attempted,
                   (unsigned long)s_done_ok,
                   (unsigned long)s_done_fail,
                   TX_RATE_HZ);
            s_attempted = 0;
            s_done_ok   = 0;
            s_done_fail = 0;
        }
#endif

        vTaskDelayUntil(&last_wake, period);
    }
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    esp_log_level_set("*", ESP_LOG_NONE);
    wifi_init();

    static esp_now_peer_info_t peer = {
        .channel   = CONFIG_LESS_INTERFERENCE_CHANNEL,
        .ifidx     = WIFI_IF_STA,
        .encrypt   = false,
        .peer_addr = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
    };
    wifi_esp_now_init(peer);

    xTaskCreate(tx_task, "csi_tx", 4096, peer.peer_addr, 5, NULL);
}
