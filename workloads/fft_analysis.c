/*
 * workloads/fft_analysis.c
 * Cooley-Tukey Radix-2 DIT FFT — 64-point, fixed-point integer arithmetic.
 * IoT use-case: vibration / acoustic feature extraction.
 * No libm dependency — suitable for Cortex-M0 (no FPU).
 *
 * Cross-compile:
 *   arm-none-eabi-gcc -O2 -mcpu=cortex-m0 -mthumb -o bin/fft_analysis fft_analysis.c
 */

#include <stdint.h>

#define FFT_SIZE   64
#define LOG2_N      6    /* log2(64) */
#define SCALE      (1 << 15)   /* Q15 fixed-point scale */

/* Pre-computed Q15 twiddle factors cos(-2πk/N), sin(-2πk/N) for N=64 */
/* Values generated offline: round(cos(-2*pi*k/64) * 32768) */
static const int16_t cos_table[FFT_SIZE / 2] = {
     32767,  32609,  32137,  31356,  30272,  28897,  27245,  25329,
     23169,  20787,  18204,  15446,  12539,   9511,   6392,   3211,
         0,  -3211,  -6392,  -9511, -12539, -15446, -18204, -20787,
    -23169, -25329, -27245, -28897, -30272, -31356, -32137, -32609
};

static const int16_t sin_table[FFT_SIZE / 2] = {
         0,  -3211,  -6392,  -9511, -12539, -15446, -18204, -20787,
    -23169, -25329, -27245, -28897, -30272, -31356, -32137, -32609,
    -32767, -32609, -32137, -31356, -30272, -28897, -27245, -25329,
    -23169, -20787, -18204, -15446, -12539,  -9511,  -6392,  -3211
};

/* Complex sample stored as two int32_t (re, im) in Q15 */
static int32_t re[FFT_SIZE];
static int32_t im[FFT_SIZE];

/* Bit-reversal permutation */
static void bit_reverse(void)
{
    int j = 0;
    for (int i = 1; i < FFT_SIZE - 1; i++) {
        int bit = FFT_SIZE >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            int32_t t;
            t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
}

static void fft_compute(void)
{
    bit_reverse();

    for (int s = 1; s <= LOG2_N; s++) {
        int m    = 1 << s;        /* butterfly span */
        int half = m >> 1;
        int step = FFT_SIZE / m;  /* twiddle index stride */

        for (int k = 0; k < FFT_SIZE; k += m) {
            for (int j = 0; j < half; j++) {
                int tw = j * step;
                /* Twiddle multiply (Q15 × Q15 → Q30, shift back to Q15) */
                int32_t wr = cos_table[tw];
                int32_t wi = sin_table[tw];
                int32_t tr = ((wr * re[k + j + half]) >> 15)
                           - ((wi * im[k + j + half]) >> 15);
                int32_t ti = ((wr * im[k + j + half]) >> 15)
                           + ((wi * re[k + j + half]) >> 15);
                /* Butterfly */
                re[k + j + half] = re[k + j] - tr;
                im[k + j + half] = im[k + j] - ti;
                re[k + j]       += tr;
                im[k + j]       += ti;
            }
        }
    }
}

static void load_synthetic_signal(void)
{
    /* Single-tone at bin 4 (4/64 * Fs) */
    for (int i = 0; i < FFT_SIZE; i++) {
        /* cos(2π*4*i/64) in Q15 */
        re[i] = cos_table[(4 * i) % (FFT_SIZE / 2)];
        im[i] = 0;
    }
}

int main(void)
{
    /* Execute FFT 500 times to generate measurable cache/pipeline activity */
    for (int iter = 0; iter < 500; iter++) {
        load_synthetic_signal();
        fft_compute();
    }

    volatile int32_t check = re[4];   /* DC bin should carry all energy */
    (void)check;

    return 0;
}
