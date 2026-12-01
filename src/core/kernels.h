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
void w1a1(const BitPanels&, const uint8_t* x, size_t stride, int positions, int32_t* y);
void w1a1_scalar(const BitPanels&, const uint8_t* x, size_t stride, int positions, int32_t* y);

// Byte kernels: panels of 16 outputs, groups of 4 inputs. x is unsigned; zero point handled by the caller.
// W1A8: weights are -1/+1 and x uses 0..255. INT8: weights -127..127 and x must be 0..127, because
// vpmaddubsw saturates otherwise.
struct BytePanels {
    int n = 0, m = 0;
    std::vector<int8_t> w;
};
BytePanels pack_bytes(const int8_t* w, int m, int n);  // values are stored as given
void w1a8(const BytePanels&, const uint8_t* x, size_t stride, int positions, int32_t* y);
void int8(const BytePanels&, const uint8_t* x, size_t stride, int positions, int32_t* y);
void bytes_scalar(const BytePanels&, const uint8_t* x, size_t stride, int positions, int32_t* y);

// Input row strides, in bytes. Rows must be readable to this length and zero past n.
inline size_t bit_stride(int n) { return (n + 7) / 8; }
inline size_t byte_stride(int n) { return (n + 3) / 4 * 4; }

}  // namespace binnocr
