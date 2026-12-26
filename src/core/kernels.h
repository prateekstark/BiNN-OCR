// Integer matrix kernels: Y[p][o] = sum_i W[o][i] * X[p][i], Y is int32, rows are positions.
// Convolution is patch gathering followed by one of these.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace binnocr {

// W1A1. A set bit means +1, a clear bit means -1. Bits are packed LSB first; x rows use `stride` bytes.
// There is no zero, so padding is -1: training must pad binary activations with -1 as well.
struct BitPanels {
    int n = 0, m = 0;             // inputs, outputs
    std::vector<uint8_t> w;       // panels of 32 outputs; each 32-byte vector holds 8 inputs per output
};
BitPanels pack_bits(const int8_t* w, int m, int n);  // w: m*n values, positive means +1
void w1a1(const BitPanels&, const uint8_t* x, size_t stride, int positions, int32_t* y, int threads = 1);
void w1a1_scalar(const BitPanels&, const uint8_t* x, size_t stride, int positions, int32_t* y);

// Byte kernels: panels of 16 outputs, groups of 4 inputs. x is unsigned; zero point handled by the caller.
// W1A8: weights are -1/+1 and x uses 0..255. INT8: weights -127..127 and x must be 0..127, because
// vpmaddubsw saturates otherwise.
struct BytePanels {
    int n = 0, m = 0;
    std::vector<int8_t> w;
};
BytePanels pack_bytes(const int8_t* w, int m, int n);  // values are stored as given
void w1a8(const BytePanels&, const uint8_t* x, size_t stride, int positions, int32_t* y, int threads = 1);
void int8(const BytePanels&, const uint8_t* x, size_t stride, int positions, int32_t* y, int threads = 1);
void bytes_scalar(const BytePanels&, const uint8_t* x, size_t stride, int positions, int32_t* y);

// Compact 1-bit packed panels for W1A8: 8x smaller in RAM/cache than BytePanels.
// Each panel of 16 outputs x 4 inputs is stored as two uint32_t masks (8 bytes instead of 64).
struct PackedW1Panels {
    int n = 0, m = 0;
    std::vector<uint32_t> w;  // [up(m,16) * up(n,4) * 2]
};
PackedW1Panels pack_w1(const int8_t* w, int m, int n);
// Pack directly from row-major BIT1 storage (LSB-first, ceil(n/8) bytes per output row), also computes w_sum.
PackedW1Panels pack_w1_from_bit1(const uint8_t* bit1, int m, int n, std::vector<float>& w_sum);
void w1a8_packed(const PackedW1Panels&, const uint8_t* x, size_t stride, int positions, int32_t* y, int threads = 1);

// W1A8 by table lookup, for few positions and many outputs: the sums of every four inputs are looked up for 32 outputs at a time.
// Reads the weights straight from their 1-bit form. n <= 65535.
void w1a8_lut(const BitPanels&, const uint8_t* x, size_t stride, int positions, int32_t* y);

// BiTorch standalone zero-dependency AVX2/Harley-Seal W1A1 BGEMM (row-major uint64_t packed).
// Ideal for large-K (K >= 1024) and multi-threaded W1A1 layers (1.1x-2.7x faster than BitPanels).
inline size_t bitorch_words_u64(int cols) { return (static_cast<size_t>(cols) + 63) / 64; }
void bitorch_pack_bits_f32(const float* input, uint64_t* output, int rows, int cols, int threads = 1);
void bitorch_bgemm_w1a1(const uint64_t* A_packed, const uint64_t* B_packed, float* C,
                        const float* alpha, const float* bias, int M, int N, int K, int threads = 1);

// Fast AVX2 per-row min/max affine quantization to uint8 [0, 255] (exact match to lroundf for >=0).
// Writes zero-padded rows of length `stride` into `qx`, plus `xmins[p]` and `scales[p]`.
void quantize_minmax_u8(const float* x, int P, int n, size_t stride,
                        uint8_t* qx, float* xmins, float* scales);
// Single-row version (no heap allocation, for tiled/fused im2col).
void quantize_row_minmax_u8(const float* x, int n, uint8_t* qx, float& xmin, float& scale);

// Quantized 3x3 patches of a channels-last map x [H, W, c], for convolutions. Same result as copying each patch and calling
// quantize_row_minmax_u8 (outside of the map is 0), but every value is searched for the range once instead of nine times.
// pixel_ranges() fills lo and hi for `count` pixels. quantize_patches3x3() writes n rows of `stride` bytes for the patches whose
// upper left pixels are (iy, ix), (iy, ix + step), ...
void pixel_ranges(const float* x, int count, int c, float* lo, float* hi);
void quantize_patches3x3(const float* x, int H, int W, int c, const float* lo, const float* hi, int iy, int ix, int step, int n,
                         uint8_t* qx, size_t stride, float* xmins, float* scales);
// Output of one pixel of a W1A8 convolution: y = prelu((lo * w_sum + step * acc) * scale + bias + shortcut).
void finish_w1a8(const int32_t* acc, float lo, float step, const float* w_sum, const float* scale, const float* bias, const float* shortcut,
                 const float* slope, int n, float* y);
// Patches per call of w1a8 that keep one panel of weights and the patches in the first-level cache.
inline int patch_tile(size_t stride) { return stride <= 256 ? 64 : stride <= 700 ? 24 : 12; }

// Weights of a dense layer (m outputs, n inputs) as floats, 16 outputs side by side. y = x * w' + bias for P rows of x.
struct FloatPanels {
    int m = 0, n = 0;
    std::vector<float> w;  // panels of 16 outputs: n rows of 16
    void init(const int8_t* weights, const float* scale, int outputs, int inputs);
    void run(const float* x, int P, const float* bias, float* y) const;
};

// Fast AVX2 int8-weight x float32-activation matrix multiply:
// Y[p, o] = (sum_d W_i8[o, d] * X[p, d]) * scale[o] + bias[o]
void matmul_i8_f32(const int8_t* w, const float* scale, const float* bias,
                   const float* x, int P, int m, int n, float* y, int threads = 1);

// Input row strides, in bytes. Rows must be readable to this length and zero past n.
inline size_t bit_stride(int n) { return (n + 7) / 8; }
inline size_t byte_stride(int n) { return (n + 3) / 4 * 4; }

}  // namespace binnocr
