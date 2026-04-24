/*
 * workloads/ble_advertising.c
 * BLE 5.0 advertising packet construction and CRC kernel.
 * IoT use-case: periodic sensor data broadcast over BLE advertisement.
 * Demonstrates I/O-heavy pattern with burst radio activity.
 * No FPU required — runs on Cortex-M0.
 *
 * Packet format (Core Spec 5.0, Vol 6, Part B, Section 2.3):
 *   Preamble (1B) | Access Address (4B) | PDU (2–39B) | CRC (3B)
 *
 * Cross-compile:
 *   arm-none-eabi-gcc -O2 -mcpu=cortex-m0 -mthumb -o bin/ble_advertising ble_advertising.c
 */

#include <stdint.h>
#include <string.h>

#define ADV_PAYLOAD_MAX   31    /* BLE advertisement data max length */
#define N_PACKETS       1000    /* number of advertisement cycles to simulate */

/* BLE CRC-24 polynomial: x^24 + x^10 + x^9 + x^6 + x^4 + x^3 + x + 1 */
#define BLE_CRC_POLY  0x00065B

/* Access address for advertising channel (fixed by spec) */
static const uint8_t ADV_ACCESS_ADDR[4] = {0xD6, 0xBE, 0x89, 0x8E};

/* ------------------------------------------------------------------ */
/* CRC-24 computation (hardware-emulated in software)                  */
/* ------------------------------------------------------------------ */
static uint32_t ble_crc24(const uint8_t *data, uint8_t len, uint32_t init)
{
    uint32_t crc = init & 0xFFFFFF;
    for (uint8_t i = 0; i < len; i++) {
        uint8_t byte = data[i];
        for (uint8_t bit = 0; bit < 8; bit++) {
            uint8_t lsb_in = (byte >> bit) & 1;
            uint8_t lsb_crc = crc & 1;
            crc >>= 1;
            if (lsb_in ^ lsb_crc)
                crc ^= BLE_CRC_POLY;
        }
    }
    return crc & 0xFFFFFF;
}

/* ------------------------------------------------------------------ */
/* Whitening (BLE data whitening, Chapter 3.2)                         */
/* ------------------------------------------------------------------ */
static void ble_whiten(uint8_t *data, uint8_t len, uint8_t channel)
{
    /* LFSR seed = channel index | 0x40 */
    uint8_t lfsr = (channel & 0x3F) | 0x40;
    for (uint8_t i = 0; i < len; i++) {
        uint8_t whitened = 0;
        for (uint8_t bit = 0; bit < 8; bit++) {
            uint8_t out = lfsr & 0x01;
            lfsr >>= 1;
            if (lfsr & 0x20) lfsr ^= 0x11;   /* feedback polynomial */
            whitened |= (out << bit);
        }
        data[i] ^= whitened;
    }
}

/* ------------------------------------------------------------------ */
/* PDU builder — ADV_NONCONN_IND (non-connectable advertisement)       */
/* ------------------------------------------------------------------ */
typedef struct {
    uint8_t pdu_type;           /* Header byte 0: PDU type + TxAdd/RxAdd */
    uint8_t length;             /* Header byte 1: total payload length    */
    uint8_t adv_addr[6];        /* Advertiser address (6 bytes)           */
    uint8_t adv_data[ADV_PAYLOAD_MAX]; /* Advertisement data              */
    uint8_t adv_data_len;
} BLE_ADV_PDU;

static void build_adv_pdu(BLE_ADV_PDU *pdu, const uint8_t *addr,
                           const uint8_t *payload, uint8_t payload_len)
{
    pdu->pdu_type = 0x02;   /* ADV_NONCONN_IND, TxAdd=0 (public addr) */
    if (payload_len > ADV_PAYLOAD_MAX) payload_len = ADV_PAYLOAD_MAX;
    pdu->length = 6 + payload_len;
    memcpy(pdu->adv_addr, addr, 6);
    memcpy(pdu->adv_data, payload, payload_len);
    pdu->adv_data_len = payload_len;
}

/* ------------------------------------------------------------------ */
/* Full packet serializer                                               */
/* ------------------------------------------------------------------ */
static uint8_t packet_buf[48];

static uint8_t serialize_packet(const BLE_ADV_PDU *pdu,
                                 uint8_t channel,
                                 uint32_t crc_init)
{
    uint8_t pos = 0;

    /* Preamble (1 byte, alternating bits based on AA LSB) */
    packet_buf[pos++] = (ADV_ACCESS_ADDR[0] & 0x01) ? 0xAA : 0x55;

    /* Access address */
    memcpy(&packet_buf[pos], ADV_ACCESS_ADDR, 4);  pos += 4;

    /* PDU header */
    packet_buf[pos++] = pdu->pdu_type;
    packet_buf[pos++] = pdu->length;

    /* PDU payload */
    memcpy(&packet_buf[pos], pdu->adv_addr, 6);    pos += 6;
    memcpy(&packet_buf[pos], pdu->adv_data, pdu->adv_data_len);
    pos += pdu->adv_data_len;

    /* CRC (over PDU header + payload, 3 bytes little-endian) */
    uint32_t crc = ble_crc24(&packet_buf[5], pos - 5, crc_init);
    packet_buf[pos++] = (uint8_t)(crc & 0xFF);
    packet_buf[pos++] = (uint8_t)((crc >> 8) & 0xFF);
    packet_buf[pos++] = (uint8_t)((crc >> 16) & 0xFF);

    /* Whiten the PDU + CRC (from byte 5 onward) */
    ble_whiten(&packet_buf[5], pos - 5, channel);

    return pos;   /* total packet length in bytes */
}

/* ------------------------------------------------------------------ */
int main(void)
{
    /* Device address (simulated static random) */
    static const uint8_t dev_addr[6] = {0xC0, 0xFF, 0xEE, 0xDE, 0xAD, 0xBE};

    /* Sensor payload: type=0x09 (Complete Local Name) + "IoTNode" */
    static const uint8_t adv_payload[9] = {
        0x08, 0x09,
        'I','o','T','N','o','d','e'
    };

    /* BLE advertising channels: 37, 38, 39 */
    static const uint8_t adv_channels[3] = {37, 38, 39};
    static const uint32_t crc_init       = 0x555555;   /* advertising CRC init */

    BLE_ADV_PDU pdu;
    build_adv_pdu(&pdu, dev_addr, adv_payload, sizeof(adv_payload));

    uint8_t total_bytes = 0;
    for (int i = 0; i < N_PACKETS; i++) {
        /* Broadcast on all three advertising channels per event */
        for (int ch = 0; ch < 3; ch++) {
            total_bytes += serialize_packet(&pdu, adv_channels[ch], crc_init);
        }
    }

    volatile uint8_t check = packet_buf[0];
    volatile uint8_t check2 = total_bytes;
    (void)check; (void)check2;

    return 0;
}
