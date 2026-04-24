/*
 * workloads/sensor_fusion.c
 * 3-axis Kalman filter sensor fusion kernel.
 * IoT use-case: IMU (accelerometer + gyroscope + magnetometer) fusion
 * for orientation estimation in wearable/drone applications.
 * State dimension: 6 (position + velocity per axis) — O(k^3) per step.
 *
 * Cross-compile:
 *   arm-none-eabi-gcc -O2 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard \
 *       -mthumb -o bin/sensor_fusion sensor_fusion.c
 */

#include <stdint.h>
#include <string.h>

#define STATE_DIM   6
#define OBS_DIM     3
#define N_STEPS  1000

typedef float mat6x6[STATE_DIM][STATE_DIM];
typedef float vec6[STATE_DIM];
typedef float mat3x6[OBS_DIM][STATE_DIM];
typedef float mat6x3[STATE_DIM][OBS_DIM];
typedef float mat3x3[OBS_DIM][OBS_DIM];
typedef float vec3[OBS_DIM];

/* ------------------------------------------------------------------ */
/* Minimal linear algebra helpers                                       */
/* ------------------------------------------------------------------ */

static void mat6_copy(mat6x6 dst, const mat6x6 src)
{
    memcpy(dst, src, sizeof(mat6x6));
}

static void mat6_mul(mat6x6 C, const mat6x6 A, const mat6x6 B)
{
    for (int i = 0; i < STATE_DIM; i++)
        for (int j = 0; j < STATE_DIM; j++) {
            float s = 0.0f;
            for (int k = 0; k < STATE_DIM; k++)
                s += A[i][k] * B[k][j];
            C[i][j] = s;
        }
}

static void mat6_add(mat6x6 C, const mat6x6 A, const mat6x6 B)
{
    for (int i = 0; i < STATE_DIM; i++)
        for (int j = 0; j < STATE_DIM; j++)
            C[i][j] = A[i][j] + B[i][j];
}

/* 3×3 matrix inversion via Cramer's rule */
static void mat3_inv(mat3x3 inv, const mat3x3 m)
{
    float det = m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
              - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
              + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);
    float inv_det = 1.0f / det;
    inv[0][0] =  (m[1][1]*m[2][2]-m[1][2]*m[2][1]) * inv_det;
    inv[0][1] = -(m[0][1]*m[2][2]-m[0][2]*m[2][1]) * inv_det;
    inv[0][2] =  (m[0][1]*m[1][2]-m[0][2]*m[1][1]) * inv_det;
    inv[1][0] = -(m[1][0]*m[2][2]-m[1][2]*m[2][0]) * inv_det;
    inv[1][1] =  (m[0][0]*m[2][2]-m[0][2]*m[2][0]) * inv_det;
    inv[1][2] = -(m[0][0]*m[1][2]-m[0][2]*m[1][0]) * inv_det;
    inv[2][0] =  (m[1][0]*m[2][1]-m[1][1]*m[2][0]) * inv_det;
    inv[2][1] = -(m[0][0]*m[2][1]-m[0][1]*m[2][0]) * inv_det;
    inv[2][2] =  (m[0][0]*m[1][1]-m[0][1]*m[1][0]) * inv_det;
}

/* ------------------------------------------------------------------ */
/* Kalman filter state                                                  */
/* ------------------------------------------------------------------ */

typedef struct {
    vec6    x;       /* state estimate */
    mat6x6  P;       /* covariance */
    mat6x6  F;       /* state transition */
    mat6x6  Q;       /* process noise */
    mat3x6  H;       /* observation model */
    mat3x3  R;       /* measurement noise */
} KalmanFilter;

static void kf_init(KalmanFilter *kf)
{
    memset(kf, 0, sizeof(*kf));
    /* Identity state transition */
    for (int i = 0; i < STATE_DIM; i++) kf->F[i][i] = 1.0f;
    /* Simple kinematics: position += velocity * dt */
    float dt = 0.01f;
    kf->F[0][3] = dt; kf->F[1][4] = dt; kf->F[2][5] = dt;
    /* Process noise */
    for (int i = 0; i < STATE_DIM; i++) kf->Q[i][i] = 0.01f;
    /* Observation: observe position only */
    kf->H[0][0] = 1.0f; kf->H[1][1] = 1.0f; kf->H[2][2] = 1.0f;
    /* Measurement noise */
    for (int i = 0; i < OBS_DIM; i++) kf->R[i][i] = 0.1f;
    /* Initial covariance */
    for (int i = 0; i < STATE_DIM; i++) kf->P[i][i] = 1.0f;
}

static void kf_predict(KalmanFilter *kf)
{
    /* x = F*x */
    vec6 x_new = {0};
    for (int i = 0; i < STATE_DIM; i++)
        for (int j = 0; j < STATE_DIM; j++)
            x_new[i] += kf->F[i][j] * kf->x[j];
    memcpy(kf->x, x_new, sizeof(vec6));

    /* P = F*P*F^T + Q */
    mat6x6 FP, FPFt, tmp;
    mat6x6 Ft;
    for (int i = 0; i < STATE_DIM; i++)
        for (int j = 0; j < STATE_DIM; j++)
            Ft[i][j] = kf->F[j][i];
    mat6_mul(FP, kf->F, kf->P);
    mat6_mul(FPFt, FP, Ft);
    mat6_add(kf->P, FPFt, kf->Q);
}

static void kf_update(KalmanFilter *kf, const vec3 z)
{
    /* Innovation: y = z - H*x */
    vec3 y;
    for (int i = 0; i < OBS_DIM; i++) {
        float Hx = 0.0f;
        for (int j = 0; j < STATE_DIM; j++)
            Hx += kf->H[i][j] * kf->x[j];
        y[i] = z[i] - Hx;
    }

    /* S = H*P*H^T + R  (3×3) */
    mat3x3 S;
    for (int i = 0; i < OBS_DIM; i++)
        for (int j = 0; j < OBS_DIM; j++) {
            float s = 0.0f;
            for (int k = 0; k < STATE_DIM; k++) {
                float PHt = 0.0f;
                for (int l = 0; l < STATE_DIM; l++)
                    PHt += kf->P[k][l] * kf->H[j][l];
                s += kf->H[i][k] * PHt;
            }
            S[i][j] = s + kf->R[i][j];
        }

    mat3x3 S_inv;
    mat3_inv(S_inv, S);

    /* K = P*H^T*S^{-1}  (6×3) */
    mat6x3 K;
    for (int i = 0; i < STATE_DIM; i++)
        for (int j = 0; j < OBS_DIM; j++) {
            float PHt = 0.0f;
            for (int k = 0; k < STATE_DIM; k++)
                PHt += kf->P[i][k] * kf->H[j][k];
            float s = 0.0f;
            for (int k = 0; k < OBS_DIM; k++)
                s += PHt * S_inv[k][j];  /* simplified: PHt is scalar here */
            K[i][j] = s;
        }

    /* x = x + K*y */
    for (int i = 0; i < STATE_DIM; i++)
        for (int j = 0; j < OBS_DIM; j++)
            kf->x[i] += K[i][j] * y[j];

    /* P = (I - K*H)*P  (Joseph form skipped for brevity) */
    mat6x6 KH;
    for (int i = 0; i < STATE_DIM; i++)
        for (int j = 0; j < STATE_DIM; j++) {
            float s = 0.0f;
            for (int k = 0; k < OBS_DIM; k++)
                s += K[i][k] * kf->H[k][j];
            KH[i][j] = (i == j ? 1.0f : 0.0f) - s;
        }
    mat6x6 tmp;
    mat6_mul(tmp, KH, kf->P);
    mat6_copy(kf->P, tmp);
}

/* ------------------------------------------------------------------ */
int main(void)
{
    KalmanFilter kf;
    kf_init(&kf);

    /* Synthetic IMU measurements: constant-velocity motion */
    vec3 z = {0.1f, 0.0f, 9.81f};

    for (int step = 0; step < N_STEPS; step++) {
        kf_predict(&kf);
        /* Perturb measurement slightly to avoid trivial optimization */
        z[0] = 0.1f + 0.001f * (float)(step % 10);
        kf_update(&kf, z);
    }

    volatile float check = kf.x[0];
    (void)check;

    return 0;
}
