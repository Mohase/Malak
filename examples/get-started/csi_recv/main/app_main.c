/*
 * SPDX-FileCopyrightText: 2025-2026 Espressif Systems (Shanghai) CO LTD
 *
 * SPDX-License-Identifier: Apache-2.0
 */
/* Get Start Example

   This example code is in the Public Domain (or CC0 licensed, at your option.)

   Unless required by applicable law or agreed to in writing, this
   software is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
   CONDITIONS OF ANY KIND, either express or implied.
*/

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include <math.h>

#include "nvs_flash.h"

#include "esp_mac.h"
#include "esp_timer.h"
#include "rom/ets_sys.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_csi_gain_ctrl.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

#define CONFIG_LESS_INTERFERENCE_CHANNEL   1
#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61 || (CONFIG_IDF_TARGET_ESP32C6 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 4, 0))
#define CONFIG_WIFI_BAND_MODE               WIFI_BAND_MODE_2G_ONLY
#define CONFIG_WIFI_2G_BANDWIDTHS           WIFI_BW_HT40
#define CONFIG_WIFI_5G_BANDWIDTHS           WIFI_BW_HT40
#define CONFIG_WIFI_2G_PROTOCOL             WIFI_PROTOCOL_11N
#define CONFIG_WIFI_5G_PROTOCOL             WIFI_PROTOCOL_11N
#else
#define CONFIG_WIFI_BANDWIDTH           WIFI_BW20
#endif

#define CONFIG_ESP_NOW_PHYMODE           WIFI_PHY_MODE_HT20
#define CONFIG_ESP_NOW_RATE              WIFI_PHY_RATE_MCS0_LGI
#define CONFIG_FORCE_GAIN                   0

#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61
#define CSI_FORCE_LLTF                      0
#endif

#if CONFIG_IDF_TARGET_ESP32S3 || CONFIG_IDF_TARGET_ESP32C3 || CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C6 || CONFIG_IDF_TARGET_ESP32C61
#define CONFIG_GAIN_CONTROL                 1
#endif

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
#define ESP_IF_WIFI_STA ESP_MAC_WIFI_STA
#endif

#define CSI_BINARY_MODE                     1
#define CSI_QUEUE_DEPTH                     64
#define CSI_N_SUBCARRIERS                   185
#define CSI_IQ_SAMPLES                      (CSI_N_SUBCARRIERS * 2)      // int8 I/Q samples
#define CSI_MAX_BUF_BYTES                   CSI_IQ_SAMPLES               // bytes
#define CSI_AMP_LEN_BYTES                   (CSI_N_SUBCARRIERS * 2)      // uint16 amplitudes
#define CSI_FRAME_MAGIC0                    'C'
#define CSI_FRAME_MAGIC1                    'S'
#define CSI_FRAME_MAGIC2                    'I'
#define CSI_FRAME_MAGIC3                    '1'
#define CSI_FRAME_VERSION                   5

static const uint8_t CONFIG_CSI_SEND_MAC[] = {0x1a, 0x00, 0x00, 0x00, 0x00, 0x00};

static QueueHandle_t s_csi_q;
static volatile uint32_t s_q_drops = 0;

typedef struct {
    uint32_t device_ts_us;
    uint32_t rx_id;
    uint8_t mac[6];
    uint16_t csi_len;
    int8_t csi[CSI_MAX_BUF_BYTES];
    wifi_pkt_rx_ctrl_t rx_ctrl;
} csi_q_item_t;

static inline bool addr2_matches_tx(const uint8_t *payload, int len)
{
    if (!payload || len < 16) {
        return false;
    }
    const uint8_t *addr2 = payload + 10;
    return memcmp(addr2, CONFIG_CSI_SEND_MAC, 6) == 0;
}

static void promisc_rx_cb(void *buf, wifi_promiscuous_pkt_type_t type)
{
    (void)type;
    (void)buf;
}

static void wifi_init()
{
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(esp_netif_init());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));

#if CONFIG_IDF_TARGET_ESP32C5
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_band_mode(CONFIG_WIFI_BAND_MODE);
    wifi_protocols_t protocols = {
        .ghz_2g = CONFIG_WIFI_2G_PROTOCOL,
        .ghz_5g = CONFIG_WIFI_5G_PROTOCOL
    };
    ESP_ERROR_CHECK(esp_wifi_set_protocols(ESP_IF_WIFI_STA, &protocols));
    wifi_bandwidths_t bandwidth = {
        .ghz_2g = CONFIG_WIFI_2G_BANDWIDTHS,
        .ghz_5g = CONFIG_WIFI_5G_BANDWIDTHS
    };
    ESP_ERROR_CHECK(esp_wifi_set_bandwidths(ESP_IF_WIFI_STA, &bandwidth));
#elif (CONFIG_IDF_TARGET_ESP32C6 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 4, 0)) || CONFIG_IDF_TARGET_ESP32C61
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_band_mode(CONFIG_WIFI_BAND_MODE);
    wifi_protocols_t protocols = {
        .ghz_2g = CONFIG_WIFI_2G_PROTOCOL,
    };
    ESP_ERROR_CHECK(esp_wifi_set_protocols(ESP_IF_WIFI_STA, &protocols));
    wifi_bandwidths_t bandwidth = {
        .ghz_2g = CONFIG_WIFI_2G_BANDWIDTHS,
    };
    ESP_ERROR_CHECK(esp_wifi_set_bandwidths(ESP_IF_WIFI_STA, &bandwidth));
#else
    ESP_ERROR_CHECK(esp_wifi_set_bandwidth(ESP_IF_WIFI_STA, CONFIG_WIFI_BANDWIDTH));
    ESP_ERROR_CHECK(esp_wifi_start());
#endif

    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
#if CONFIG_IDF_TARGET_ESP32C5
    if ((CONFIG_WIFI_BAND_MODE == WIFI_BAND_MODE_2G_ONLY && CONFIG_WIFI_2G_BANDWIDTHS == WIFI_BW_HT20)
            || (CONFIG_WIFI_BAND_MODE == WIFI_BAND_MODE_5G_ONLY && CONFIG_WIFI_5G_BANDWIDTHS == WIFI_BW_HT20)) {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_NONE));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    }
#elif (CONFIG_IDF_TARGET_ESP32C6 && ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 4, 0)) || CONFIG_IDF_TARGET_ESP32C61
    if (CONFIG_WIFI_BAND_MODE == WIFI_BAND_MODE_2G_ONLY && CONFIG_WIFI_2G_BANDWIDTHS == WIFI_BW_HT20) {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_NONE));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    }
#else
    if (CONFIG_WIFI_BANDWIDTH == WIFI_BW20) {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_NONE));
    } else {
        ESP_ERROR_CHECK(esp_wifi_set_channel(CONFIG_LESS_INTERFERENCE_CHANNEL, WIFI_SECOND_CHAN_BELOW));
    }
#endif

    ESP_ERROR_CHECK(esp_wifi_set_mac(WIFI_IF_STA, CONFIG_CSI_SEND_MAC));
}

static void wifi_esp_now_init(esp_now_peer_info_t peer)
{
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_set_pmk((uint8_t *)"pmk1234567890123"));
    esp_now_rate_config_t rate_config = {
        .phymode = CONFIG_ESP_NOW_PHYMODE,
        .rate = CONFIG_ESP_NOW_RATE,
        .ersu = false,
        .dcm = false
    };
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(peer.peer_addr, &rate_config));
}

static inline void console_write(const void *data, size_t len)
{
    if (len == 0) {
        return;
    }
    const uint8_t *p = (const uint8_t *)data;
    size_t remaining = len;
    while (remaining > 0) {
        ssize_t n = write(STDOUT_FILENO, p, remaining);
        if (n <= 0) {
            // Best-effort: if console is busy, drop remaining bytes.
            return;
        }
        p += (size_t)n;
        remaining -= (size_t)n;
    }
}

static void csi_uart_writer_task(void *arg)
{
    (void)arg;
    csi_q_item_t item;
    // magic + frame_len + ver + flags + ts + seq + rx_id + rssi + mac + csi_len
    uint8_t header[4 + 2 + 1 + 1 + 4 + 4 + 4 + 1 + 6 + 2];
    uint16_t amps[CSI_N_SUBCARRIERS];
    uint32_t s_count = 0;
    uint32_t seq = 0;
    uint8_t agc_gain = 0;
    int8_t fft_gain = 0;
    uint8_t agc_gain_baseline = 0;
    int8_t fft_gain_baseline = 0;

    while (true) {
        if (xQueueReceive(s_csi_q, &item, portMAX_DELAY) != pdTRUE) {
            continue;
        }

        // Gain compensation and baseline tracking happen here (not in CSI callback),
        // to keep the callback minimal and avoid throttling.
        float compensate_gain = 1.0f;
#if CONFIG_GAIN_CONTROL
        esp_csi_gain_ctrl_get_rx_gain(&item.rx_ctrl, &agc_gain, &fft_gain);
        if (s_count < 100) {
            esp_csi_gain_ctrl_record_rx_gain(agc_gain, fft_gain);
        } else if (s_count == 100) {
            esp_csi_gain_ctrl_get_rx_gain_baseline(&agc_gain_baseline, &fft_gain_baseline);
#if CONFIG_FORCE_GAIN
            esp_csi_gain_ctrl_set_rx_force_gain(agc_gain_baseline, fft_gain_baseline);
#endif
        }
        esp_csi_gain_ctrl_get_gain_compensation(&compensate_gain, agc_gain, fft_gain);
#endif

        // Convert raw int8 I/Q to amplitude uint16, fixed 185 columns (zero padded).
        // Layout in item.csi is: imag0, real0, imag1, real1, ...
        for (int sc = 0; sc < CSI_N_SUBCARRIERS; sc++) {
            int idx = sc * 2;
            int8_t imag8 = (idx < item.csi_len) ? item.csi[idx] : 0;
            int8_t real8 = (idx + 1 < item.csi_len) ? item.csi[idx + 1] : 0;
            float imag = compensate_gain * (float)imag8;
            float real = compensate_gain * (float)real8;
            float a = sqrtf(real * real + imag * imag);
            if (a < 0) a = 0;
            if (a > 65535.0f) a = 65535.0f;
            amps[sc] = (uint16_t)(a + 0.5f);
        }
        s_count++;

        size_t off = 0;
        header[off++] = CSI_FRAME_MAGIC0;
        header[off++] = CSI_FRAME_MAGIC1;
        header[off++] = CSI_FRAME_MAGIC2;
        header[off++] = CSI_FRAME_MAGIC3;

        // Payload is fixed-length uint16 amplitudes (no CRC).
        const uint16_t payload_csi_len = (uint16_t)CSI_AMP_LEN_BYTES;
        uint16_t frame_len = (uint16_t)(1 + 1 + 4 + 4 + 4 + 1 + 6 + 2 + payload_csi_len);
        header[off++] = (uint8_t)(frame_len & 0xFF);
        header[off++] = (uint8_t)((frame_len >> 8) & 0xFF);
        header[off++] = CSI_FRAME_VERSION;
        header[off++] = 0;

        header[off++] = (uint8_t)(item.device_ts_us & 0xFF);
        header[off++] = (uint8_t)((item.device_ts_us >> 8) & 0xFF);
        header[off++] = (uint8_t)((item.device_ts_us >> 16) & 0xFF);
        header[off++] = (uint8_t)((item.device_ts_us >> 24) & 0xFF);

        // seq
        header[off++] = (uint8_t)(seq & 0xFF);
        header[off++] = (uint8_t)((seq >> 8) & 0xFF);
        header[off++] = (uint8_t)((seq >> 16) & 0xFF);
        header[off++] = (uint8_t)((seq >> 24) & 0xFF);

        header[off++] = (uint8_t)(item.rx_id & 0xFF);
        header[off++] = (uint8_t)((item.rx_id >> 8) & 0xFF);
        header[off++] = (uint8_t)((item.rx_id >> 16) & 0xFF);
        header[off++] = (uint8_t)((item.rx_id >> 24) & 0xFF);

        header[off++] = (uint8_t)item.rx_ctrl.rssi;
        memcpy(&header[off], item.mac, 6);
        off += 6;

        header[off++] = (uint8_t)(payload_csi_len & 0xFF);
        header[off++] = (uint8_t)((payload_csi_len >> 8) & 0xFF);

        console_write(header, off);
        console_write(amps, payload_csi_len);

        seq++;
    }
}

static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    (void)ctx;
    if (!info || !info->buf) {
        return;
    }

    if (memcmp(info->mac, CONFIG_CSI_SEND_MAC, 6)) {
        return;
    }

    csi_q_item_t item;
    item.device_ts_us = (uint32_t)esp_timer_get_time();
    memcpy(item.mac, info->mac, 6);
    memcpy(&item.rx_ctrl, &info->rx_ctrl, sizeof(item.rx_ctrl));
    item.rx_id = 0;
    if (info->payload && info->payload_len >= 19) {
        item.rx_id = *(uint32_t *)(info->payload + 15);
    }

    uint16_t n = info->len <= CSI_MAX_BUF_BYTES ? info->len : CSI_MAX_BUF_BYTES;
    item.csi_len = n;
    memcpy(item.csi, info->buf, n);

    if (xQueueSend(s_csi_q, &item, 0) != pdTRUE) {
        s_q_drops++;
    }
}

static void wifi_csi_init()
{
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(promisc_rx_cb));
    wifi_promiscuous_filter_t filt = {
        .filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA,
    };
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&filt));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));

#if CONFIG_IDF_TARGET_ESP32C5 || CONFIG_IDF_TARGET_ESP32C61
    wifi_csi_config_t csi_config = {
        .enable                   = true,
        .acquire_csi_legacy       = false,
        .acquire_csi_force_lltf   = CSI_FORCE_LLTF,
        .acquire_csi_ht20         = true,
        .acquire_csi_ht40         = true,
        .acquire_csi_vht          = false,
        .acquire_csi_su           = false,
        .acquire_csi_mu           = false,
        .acquire_csi_dcm          = false,
        .acquire_csi_beamformed   = false,
        .acquire_csi_he_stbc_mode = 2,
        .val_scale_cfg            = 0,
        .dump_ack_en              = false,
        .reserved                 = false
    };
#elif CONFIG_IDF_TARGET_ESP32C6
    wifi_csi_config_t csi_config = {
        .enable                 = true,
        .acquire_csi_legacy     = false,
        .acquire_csi_ht20       = true,
        .acquire_csi_ht40       = true,
        .acquire_csi_su         = true,
        .acquire_csi_mu         = true,
        .acquire_csi_dcm        = true,
        .acquire_csi_beamformed = true,
        .acquire_csi_he_stbc    = 2,
        .val_scale_cfg          = false,
        .dump_ack_en            = false,
        .reserved               = false
    };
#else
    wifi_csi_config_t csi_config = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = false,
        .ltf_merge_en      = false,
        .channel_filter_en = false,
        .manu_scale        = false,
        .shift             = false,
    };
#endif
    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

void app_main()
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    esp_log_level_set("*", ESP_LOG_NONE);
    wifi_init();

    esp_now_peer_info_t peer = {
        .channel   = CONFIG_LESS_INTERFERENCE_CHANNEL,
        .ifidx     = WIFI_IF_STA,
        .encrypt   = false,
        .peer_addr = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
    };

    wifi_esp_now_init(peer);
    wifi_csi_init();

#if CSI_BINARY_MODE
    s_csi_q = xQueueCreate(CSI_QUEUE_DEPTH, sizeof(csi_q_item_t));
    ESP_ERROR_CHECK(s_csi_q ? ESP_OK : ESP_ERR_NO_MEM);
    xTaskCreate(csi_uart_writer_task, "csi_uart_writer", 4096, NULL, 10, NULL);
#endif
}
