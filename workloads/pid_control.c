/*
 * workloads/pid_control.c
 * Discrete PID controller kernel — IoT temperature regulation use-case.
 * Demonstrates control-loop execution pattern with minimal memory footprint.
 *
 * Cross-compile:
 *   arm-none-eabi-gcc -O2 -mcpu=cortex-m3 -mthumb -o bin/pid_control pid_control.c
 */

#include <stdint.h>

/* PID gains (pre-tuned for a first-order thermal plant) */
#define KP   2.0f
#define KI   0.5f
#define KD   0.1f
#define DT   0.01f   /* 10 ms sample interval */

/* Output saturation — maps to PWM duty cycle 0–100% */
#define OUT_MIN   0.0f
#define OUT_MAX 100.0f

/* Setpoint and simulation steps */
#define SETPOINT    25.0f   /* degrees Celsius */
#define N_STEPS   10000

typedef struct {
    float kp, ki, kd, dt;
    float integral;
    float prev_error;
    float out_min, out_max;
} PID;

static void pid_init(PID *p)
{
    p->kp        = KP;
    p->ki        = KI;
    p->kd        = KD;
    p->dt        = DT;
    p->integral  = 0.0f;
    p->prev_error = 0.0f;
    p->out_min   = OUT_MIN;
    p->out_max   = OUT_MAX;
}

static float pid_update(PID *p, float setpoint, float measurement)
{
    float error      = setpoint - measurement;
    p->integral     += error * p->dt;
    float derivative = (error - p->prev_error) / p->dt;
    p->prev_error    = error;

    float output = p->kp * error + p->ki * p->integral + p->kd * derivative;

    /* Anti-windup clamping */
    if (output > p->out_max) {
        output = p->out_max;
        p->integral -= error * p->dt;   /* back-calculate */
    } else if (output < p->out_min) {
        output = p->out_min;
        p->integral -= error * p->dt;
    }
    return output;
}

/* Simple first-order plant model: τ*dy/dt = -y + K*u */
static float plant_step(float y, float u, float K, float tau)
{
    return y + DT * ((-y + K * u) / tau);
}

int main(void)
{
    PID    pid;
    float  temperature = 20.0f;   /* Initial condition */
    float  control_output;

    pid_init(&pid);

    for (int i = 0; i < N_STEPS; i++) {
        control_output = pid_update(&pid, SETPOINT, temperature);
        temperature    = plant_step(temperature, control_output,
                                    0.5f /* K */, 5.0f /* tau */);
    }

    volatile float check = temperature;
    (void)check;

    return 0;
}
