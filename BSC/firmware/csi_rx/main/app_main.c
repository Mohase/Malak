/*
 * BSC thesis firmware -- CSI receiver.
 *
 * Streams RAW int8 I/Q CSI over UART as length-prefixed "CSI2" v6 frames.
 *
 * Differences from the upstream esp-csi csi_recv example, and why:
 *
 *   1. RAW I/Q, NOT amplitude.
 *      Upstream computes sqrt(re^2 + im^2) on-device and ships uint16
 *      amplitudes, which destroys phase. Breathing detection needs phase
 *      (chest displacement is millimetre-scale and invisible in amplitude),
 *      so the conversion has to happen on the host instead -- or not at all.
 *
 *   2. Gain is REPORTED, not applied.
 *      Upstream multiplies the samples by a gain-compensation factor before
 *      transmitting. That is lossy and irreversible. Here the raw samples go
 *      out untouched and agc_gain/fft_gain travel in the header, so the host
 *      can compensate reproducibly and can always recover what the radio
 *      actually measured.
 *
 *   3. Raw UART writes, NOT stdout.
 *      Upstream uses write(STDOUT_FILENO, ...), which goes through the VFS
 *      console layer and translates LF -> CRLF. That injects 0x0D bytes into
 *      the binary payload, byte-misaligning everything downstream. (In the
 *      earlier datasets this showed up as amplitude 0x0A0D = 2573 and a rash
 *      of 256-multiples.) uart_write_bytes() bypasses the VFS entirely.
 *
 *   4. CRC16 per frame, so corruption is detected rather than silently
 *      parsed into plausible-looking garbage.
 *
 *   5. RX_ID is compile-time settable, so two receivers can be told apart
 *      in a merged capture:  idf.py build -DRX_ID=1
 *
 * Wire format (little-endian):
 *
 *   'C''S''I''2'   magic                        4 bytes
 *   frame_len      u16   bytes that follow      2 bytes
 *   ---- payload, frame_len bytes, CRC covers all of it except the CRC ----
 *   ver            u8    = 6
 *   flags          u8    bit0 = gain baseline ready
 *   device_ts_us   u32   esp_timer, RX-local
 *   seq            u32   frames emitted by this RX (gap => host lost data)
 *   packet_id      u32   TX-side counter (gap => over-the-air loss)
 *   rssi           i8
 *   noise_floor    i8
 *   channel        u8
 *   rx_id          u8
 *   agc_gain       u8
 *   fft_gain       i8
 *   mac[6]         TX MAC
 *   csi_len        u16   bytes of I/Q that follow
 *   csi[csi_len]   i8    interleaved: imag0, real0, imag1, real1, ...
 *   crc16          u16   CCITT-FALSE over the payload above
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "nvs_flash.h"

#include "esp_mac.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_csi_gain_ctrl.h"
#include "driver/uart.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"

/* ── Configuration ──────────────────────────────────────────────────────── */

#define CONFIG_LESS_INTERFERENCE_CHANNEL    1
#define CONFIG_WIFI_BANDWIDTH               WIFI_BW20
#define CONFIG_ESP_NOW_PHYMODE              WIFI_PHY_MODE_HT20
#define CONFIG_ESP_NOW_RATE                 WIFI_PHY_RATE_MCS0_LGI

/* Lock the AGC after the baseline settles. Forced gain removes AGC steps,
 * which otherwise appear as amplitude jumps that look like motion. Costs some
 * packets when the level drifts far from baseline. Recommended ON for
 * breathing captures, where the gain must not move. */
#define CONFIG_FORCE_GAIN                   1
#define GAIN_BASELINE_SAMPLES               100

/* Override at build time for a second receiver:  idf.py build -DRX_ID=1 */
#ifndef RX_ID
#define RX_ID                               0
#endif

#define CSI_QUEUE_DEPTH                     128
#define CSI_MAX_IQ_BYTES                    768     /* covers HT40 headroom  */

#define UART_PORT                           UART_NUM_0
#define UART_BAUD                           921600
#define UART_TX_BUF                         (16 * 1024)

#define FRAME_VERSION                       6
#define FRAME_HEADER_BYTES                  28      /* ver .. csi_len        */
#define FLAG_GAIN_BASELINE_READY            0x01

#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(6, 0, 0)
#define ESP_IF_WIFI_STA ESP_MAC_WIFI_STA
#endif

/* Must match the TX. The RX filters on this so other traffic is ignored. */
static const uint8_t CONFIG_CSI_SEND_MAC[] = {0x1a, 0x00, 0x00, 0x00, 0x00, 0x00};

static QueueHandle_t s_csi_q;
static volatile uint32_t s_q_drops = 0;

typedef struct {
    uint32_t device_ts_us;
    uint32_t packet_id;
    uint8_t  mac[6];
    uint16_t csi_len;
    int8_t   csi[CSI_MAX_IQ_BYTES];
    wifi_pkt_rx_ctrl_t rx_ctrl;
} csi_q_item_t;

/* ── CRC16 / CCITT-FALSE ────────────────────────────────────────────────── */

static uint16_t crc16_ccitt(const uint8_t *data, size_t len)
{
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; b++) {
            crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
        }
    }
    return crc;
}

/* ── Wi-Fi ──────────────────────────────────────────────────────────────── */

static void promisc_rx_cb(void *buf, wifi_promiscuous_pkt_type_t type)
{
    (void)buf;
    (void)type;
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
    esp_now_rate_config_t rate_config = {
        .phymode = CONFIG_ESP_NOW_PHYMODE,
        .rate    = CONFIG_ESP_NOW_RATE,
        .ersu    = false,
        .dcm     = false,
    };
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    ESP_ERROR_CHECK(esp_now_set_peer_rate_config(peer.peer_addr, &rate_config));
}

/* ── CSI callback ───────────────────────────────────────────────────────── */

/* Kept deliberately short: this runs in Wi-Fi context, and blocking here
 * throttles the radio. Copy, enqueue, return. All work happens in the task. */
static void wifi_csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    (void)ctx;

    if (!info || !info->buf) {
        return;
    }
    if (memcmp(info->mac, CONFIG_CSI_SEND_MAC, 6) != 0) {
        return;
    }

    csi_q_item_t item;
    item.device_ts_us = (uint32_t)esp_timer_get_time();
    memcpy(item.mac, info->mac, 6);
    memcpy(&item.rx_ctrl, &info->rx_ctrl, sizeof(item.rx_ctrl));

    /* TX sends a uint32 counter as the ESP-NOW payload; it sits after the
     * 802.11 + ESP-NOW headers at offset 15. Lets us see over-the-air loss
     * separately from host-side loss. */
    item.packet_id = 0;
    if (info->payload && info->payload_len >= 19) {
        memcpy(&item.packet_id, info->payload + 15, sizeof(uint32_t));
    }

    uint16_t n = (info->len <= CSI_MAX_IQ_BYTES) ? (uint16_t)info->len : CSI_MAX_IQ_BYTES;
    item.csi_len = n;
    memcpy(item.csi, info->buf, n);

    if (xQueueSend(s_csi_q, &item, 0) != pdTRUE) {
        s_q_drops++;
    }
}

/* ── UART writer ────────────────────────────────────────────────────────── */

static void csi_uart_writer_task(void *arg)
{
    (void)arg;

    csi_q_item_t item;
    static uint8_t frame[6 + FRAME_HEADER_BYTES + CSI_MAX_IQ_BYTES + 2];
    uint32_t seq = 0;
    uint32_t count = 0;
    uint8_t  agc_gain = 0;
    int8_t   fft_gain = 0;
    bool     baseline_ready = false;

    while (true) {
        if (xQueueReceive(s_csi_q, &item, portMAX_DELAY) != pdTRUE) {
            continue;
        }

#if WIFI_CSI_PHY_GAIN_ENABLE
        esp_csi_gain_ctrl_get_rx_gain(&item.rx_ctrl, &agc_gain, &fft_gain);

        if (count < GAIN_BASELINE_SAMPLES) {
            esp_csi_gain_ctrl_record_rx_gain(agc_gain, fft_gain);
        } else if (count == GAIN_BASELINE_SAMPLES) {
            uint8_t agc_baseline = 0;
            int8_t  fft_baseline = 0;
            if (esp_csi_gain_ctrl_get_rx_gain_baseline(&agc_baseline, &fft_baseline) == ESP_OK) {
                baseline_ready = true;
#if CONFIG_FORCE_GAIN
                esp_csi_gain_ctrl_set_rx_force_gain(agc_baseline, fft_baseline);
#endif
            }
        }
#endif
        count++;

        const uint16_t csi_len   = item.csi_len;
        const uint16_t frame_len = (uint16_t)(FRAME_HEADER_BYTES + csi_len + 2);

        size_t o = 0;
        frame[o++] = 'C';
        frame[o++] = 'S';
        frame[o++] = 'I';
        frame[o++] = '2';
        frame[o++] = (uint8_t)(frame_len & 0xFF);
        frame[o++] = (uint8_t)(frame_len >> 8);

        const size_t payload_start = o;

        frame[o++] = FRAME_VERSION;
        frame[o++] = baseline_ready ? FLAG_GAIN_BASELINE_READY : 0;

        memcpy(&frame[o], &item.device_ts_us, 4);   o += 4;
        memcpy(&frame[o], &seq, 4);                 o += 4;
        memcpy(&frame[o], &item.packet_id, 4);      o += 4;

        frame[o++] = (uint8_t)item.rx_ctrl.rssi;
        frame[o++] = (uint8_t)item.rx_ctrl.noise_floor;
        frame[o++] = (uint8_t)item.rx_ctrl.channel;
        frame[o++] = (uint8_t)RX_ID;
        frame[o++] = agc_gain;
        frame[o++] = (uint8_t)fft_gain;

        memcpy(&frame[o], item.mac, 6);             o += 6;
        memcpy(&frame[o], &csi_len, 2);             o += 2;

        /* Raw samples, untouched -- phase intact. */
        memcpy(&frame[o], item.csi, csi_len);       o += csi_len;

        uint16_t crc = crc16_ccitt(&frame[payload_start], o - payload_start);
        memcpy(&frame[o], &crc, 2);                 o += 2;

        uart_write_bytes(UART_PORT, (const char *)frame, o);
        seq++;
    }
}

/* ── Init ───────────────────────────────────────────────────────────────── */

static void uart_init(void)
{
    uart_config_t cfg = {
        .baud_rate  = UART_BAUD,
        .data_bits  = UART_DATA_8_BITS,
        .parity     = UART_PARITY_DISABLE,
        .stop_bits  = UART_STOP_BITS_1,
        .flow_ctrl  = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(UART_PORT, 256, UART_TX_BUF, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(UART_PORT, &cfg));
}

static void wifi_csi_init(void)
{
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(promisc_rx_cb));

    wifi_promiscuous_filter_t filt = {
        .filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT | WIFI_PROMIS_FILTER_MASK_DATA,
    };
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&filt));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));

    /* ESP32-S3 CSI config. channel_filter_en off keeps the guard/null
     * subcarriers in the buffer, so the layout is fixed and the host can
     * decide what to discard. */
    wifi_csi_config_t csi_config = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = false,
        .ltf_merge_en      = false,
        .channel_filter_en = false,
        .manu_scale        = false,
        .shift             = false,
    };

    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_config));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(wifi_csi_rx_cb, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES || ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    /* Silence all logging: any stray log line would land in the binary
     * stream and force the host into a resync. */
    esp_log_level_set("*", ESP_LOG_NONE);

    uart_init();
    wifi_init();

    esp_now_peer_info_t peer = {
        .channel   = CONFIG_LESS_INTERFERENCE_CHANNEL,
        .ifidx     = WIFI_IF_STA,
        .encrypt   = false,
        .peer_addr = {0xff, 0xff, 0xff, 0xff, 0xff, 0xff},
    };

    wifi_esp_now_init(peer);
    wifi_csi_init();

    s_csi_q = xQueueCreate(CSI_QUEUE_DEPTH, sizeof(csi_q_item_t));
    ESP_ERROR_CHECK(s_csi_q ? ESP_OK : ESP_ERR_NO_MEM);
    xTaskCreate(csi_uart_writer_task, "csi_uart_writer", 4096, NULL, 10, NULL);
}
