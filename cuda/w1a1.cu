// W1A1 1-D convolution on the GPU: XNOR-popcount over 32-bit words. Padding is -1 (clear bits).
// x: [B][T][Wi] words (Wi = ceil(Cin/32)), w: [Co][k][Wi], y: [B][T][Co] int16.
// Each block takes 16 neighbouring positions and 128 outputs. Inputs sit in shared memory and every weight
// word is loaded once for all 16 positions, because weight traffic dominates otherwise.
#include <cstdint>

constexpr int kP = 16, kT = 128;

template <int K>
__global__ void conv1d_k(const uint32_t* __restrict__ x, const uint32_t* __restrict__ w, int16_t* __restrict__ y,
                         int T, int Wi, int Co, int dil, int Cin, int Tb) {
    extern __shared__ uint32_t sh[];
    const int o = blockIdx.x * kT + threadIdx.x;
    const int t0 = (blockIdx.y % Tb) * kP, b = blockIdx.y / Tb;
    const uint32_t* xb = x + size_t(b) * T * Wi;
    const int first = t0 - (K / 2) * dil, rows = kP + (K - 1) * dil;
    for (int q = threadIdx.x; q < rows * Wi; q += kT) {
        const int r = first + q / Wi;
        sh[q] = r >= 0 && r < T ? xb[size_t(r) * Wi + q % Wi] : 0u;
    }
    __syncthreads();
    if (o >= Co) return;
    const uint32_t* wo = w + size_t(o) * K * Wi;
    int d[kP];
#pragma unroll
    for (int p = 0; p < kP; p++) d[p] = 0;
    for (int j = 0; j < K; j++)
        for (int i = 0; i < Wi; i++) {
            const uint32_t v = wo[j * Wi + i];
            const uint32_t* s = sh + j * dil * Wi + i;
#pragma unroll
            for (int p = 0; p < kP; p++) d[p] += __popc(s[p * Wi] ^ v);
        }
    for (int p = 0; p < kP && t0 + p < T; p++) y[(size_t(b) * T + t0 + p) * Co + o] = int16_t(K * Cin - 2 * d[p]);
}

extern "C" int binnocr_cuda_conv1d(const uint32_t* x, const uint32_t* w, int16_t* y, int B, int T, int Wi, int Co, int K,
                                   int dil, int Cin) {
    const int Tb = (T + kP - 1) / kP, bytes = (kP + (K - 1) * dil) * Wi * 4;
    const dim3 g((Co + kT - 1) / kT, B * Tb);
    if (K * Cin > 32767) return -1;
    if (g.y > 65535 || bytes > 49152) return -2;
    switch (K) {
        case 1: conv1d_k<1><<<g, kT, bytes>>>(x, w, y, T, Wi, Co, dil, Cin, Tb); break;
        case 3: conv1d_k<3><<<g, kT, bytes>>>(x, w, y, T, Wi, Co, dil, Cin, Tb); break;
        case 5: conv1d_k<5><<<g, kT, bytes>>>(x, w, y, T, Wi, Co, dil, Cin, Tb); break;
        default: return -3;
    }
    return int(cudaGetLastError());
}
