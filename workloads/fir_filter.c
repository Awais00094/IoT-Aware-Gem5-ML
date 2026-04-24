/*
 * workloads/fir_filter.c
 * 8-tap FIR low-pass filter kernel for ARM Cortex-M
 * IoT use-case: sensor signal conditioning (256-sample window)
 *
 * Cross-compile:
 *   arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mthumb -o bin/fir_filter fir_filter.c
 */

#include <stdint.h>
#include <string.h>

#define N_SAMPLES  256
#define N_TAPS     8

/* 8-tap Hamming-windowed low-pass FIR coefficients (Fc = 0.1 * Fs) */
static const float h[N_TAPS] = {
     0.0109f,  0.0545f,  0.1654f,  0.2782f,
     0.2782f,  0.1654f,  0.0545f,  0.0109f
};

/* Synthetic ADC input: simulates a 50 Hz sine corrupted by 200 Hz noise */
static float input[N_SAMPLES];
static float output[N_SAMPLES];

/* ------------------------------------------------------------------ */
static void generate_input(void)
{
    /* Simple fixed-point approximation of sin without libm */
    for (int i = 0; i < N_SAMPLES; i++) {
        /* 50 Hz component (normalized index) */
        float t  = (float)i / (float)N_SAMPLES;
        float s  = t - 0.5f;                        /* ramp proxy */
        float s2 = s * s;
        float sine_approx = s * (1.0f - 4.0f * s2); /* Bhaskara I */
        /* Add high-freq noise via a second harmonic */
        float noise_approx = 0.1f * (t - (int)t - 0.5f);
        input[i] = sine_approx + noise_approx;
    }
}

/* Direct-form FIR convolution — O(N * N_TAPS) */
static void fir_filter(void)
{
    for (int n = 0; n < N_SAMPLES; n++) {
        float acc = 0.0f;
        for (int k = 0; k < N_TAPS; k++) {
            int idx = n - k;
            acc += h[k] * (idx >= 0 ? input[idx] : 0.0f);
        }
        output[n] = acc;
    }
}

/* ------------------------------------------------------------------ */
int main(void)
{
    generate_input();

    /* Run filter 100 times to stress cache and execution units */
    for (int iter = 0; iter < 100; iter++) {
        fir_filter();
    }

    /* Prevent dead-code elimination */
    volatile float check = output[N_SAMPLES - 1];
    (void)check;

    return 0;
}
