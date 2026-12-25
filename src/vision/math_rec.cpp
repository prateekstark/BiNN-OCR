#include "vision/math_rec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "core/kernels.h"
#include "core/model_file.h"

namespace binnocr {

namespace {

int resolve_math_threads(int threads) {
    if (threads > 0) return threads;
    unsigned hc = std::thread::hardware_concurrency();
    return static_cast<int>(std::clamp(hc ? hc : 4u, 1u, 4u));
}

// Keys and values of the page side are kept as half floats: they are streamed from memory for every token.
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
using Half = uint16_t;
inline __m256 load8(const Half* p) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }
inline void to_half(const float* src, Half* dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; ++i) dst[i] = static_cast<Half>(_cvtss_sh(src[i], _MM_FROUND_TO_NEAREST_INT));
}
inline float to_float(Half v) { return _cvtsh_ss(v); }
#else
using Half = float;
inline void to_half(const float* src, Half* dst, int n) { std::copy(src, src + n, dst); }
#endif
#if defined(__AVX2__) && defined(__FMA__)
inline __m256 load8(const float* p) { return _mm256_loadu_ps(p); }
#endif
inline float to_float(float v) { return v; }

// One attention head: ah += sum_i softmax(q . K_i * scale)_i * V_i over n rows of hd numbers. `w` holds n floats.
// Weights below e^-30 are taken as zero: they change nothing, and as denormal numbers they are very slow.
template <class T>
void attend(const float* q, const T* K, const T* V, int n, int hd, float scale, float* w, float* ah) {
    float mx = -1e30f;
    int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    if (hd % 8 == 0) {
        const __m128 vs = _mm_set1_ps(scale);
        __m128 vm = _mm_set1_ps(mx);
        for (; i + 4 <= n; i += 4) {
            const T* k = K + static_cast<size_t>(i) * hd;
            __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
            for (int j = 0; j < hd; j += 8) {
                const __m256 qj = _mm256_loadu_ps(q + j);
                a = _mm256_fmadd_ps(qj, load8(k + j), a);
                b = _mm256_fmadd_ps(qj, load8(k + hd + j), b);
                c = _mm256_fmadd_ps(qj, load8(k + 2 * hd + j), c);
                d = _mm256_fmadd_ps(qj, load8(k + 3 * hd + j), d);
            }
            const __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
            const __m128 r = _mm_mul_ps(_mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)), vs);
            _mm_storeu_ps(w + i, r);
            vm = _mm_max_ps(vm, r);
        }
        alignas(16) float m4[4];
        _mm_store_ps(m4, vm);
        for (float v : m4) mx = std::max(mx, v);
    }
#endif
    for (; i < n; ++i) {
        float d = 0.f;
        for (int j = 0; j < hd; ++j) d += q[j] * to_float(K[static_cast<size_t>(i) * hd + j]);
        mx = std::max(mx, w[i] = d * scale);
    }
    float sum = 0.f;
    i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    {
        // exp(x) = 2^k * exp(r) with |r| <= ln(2)/2, a polynomial of degree 6 for exp(r).
        const __m256 vmx = _mm256_set1_ps(mx), lo = _mm256_set1_ps(-30.f), one = _mm256_set1_ps(1.f);
        __m256 total = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            const __m256 x = _mm256_sub_ps(_mm256_loadu_ps(w + i), vmx), keep = _mm256_cmp_ps(x, lo, _CMP_GT_OQ), y = _mm256_max_ps(x, lo);
            const __m256 k = _mm256_round_ps(_mm256_mul_ps(y, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(-2.12194440e-4f), _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693359375f), y));
            __m256 e = _mm256_set1_ps(1.f / 720.f);
            for (float c : {1.f / 120.f, 1.f / 24.f, 1.f / 6.f, 0.5f}) e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(c));
            e = _mm256_fmadd_ps(_mm256_fmadd_ps(e, r, one), r, one);
            e = _mm256_mul_ps(e, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23)));
            e = _mm256_and_ps(e, keep);
            _mm256_storeu_ps(w + i, e);
            total = _mm256_add_ps(total, e);
        }
        alignas(32) float t8[8];
        _mm256_store_ps(t8, total);
        for (float v : t8) sum += v;
    }
#endif
    for (; i < n; ++i) sum += w[i] = w[i] - mx > -30.f ? std::exp(w[i] - mx) : 0.f;
    const float inv = 1.f / sum;
    for (i = 0; i < n; ++i) {
        const float a = w[i] * inv;
        if (a < 1e-8f) continue;
        const T* v = V + static_cast<size_t>(i) * hd;
        int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
        for (const __m256 va = _mm256_set1_ps(a); j + 8 <= hd; j += 8) _mm256_storeu_ps(ah + j, _mm256_fmadd_ps(va, load8(v + j), _mm256_loadu_ps(ah + j)));
#endif
        for (; j < hd; ++j) ah[j] += a * to_float(v[j]);
    }
}

int json_int(std::string_view s, std::string_view key, int def = 0) {
    const std::string pat = "\"" + std::string(key) + "\":";
    auto p = s.find(pat);
    if (p == std::string_view::npos) return def;
    p += pat.size();
    return std::atoi(std::string(s.substr(p, 16)).c_str());
}

// Parse a JSON array of strings (handles escaped \" and \\ cleanly).
std::vector<std::string> parse_json_vocab(std::string_view s) {
    std::vector<std::string> out;
    size_t i = 0, n = s.size();
    while (i < n && s[i] != '[') ++i;
    if (i >= n) return out;
    ++i;
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == ',' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
        if (i >= n || s[i] == ']') break;
        if (s[i] != '"') { ++i; continue; }
        ++i;
        std::string tok;
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) {
                ++i;
                if (s[i] == 'n') tok.push_back('\n');
                else if (s[i] == 't') tok.push_back('\t');
                else if (s[i] == 'r') tok.push_back('\r');
                else tok.push_back(s[i]);
            } else {
                tok.push_back(s[i]);
            }
            ++i;
        }
        if (i < n && s[i] == '"') ++i;
        out.push_back(std::move(tok));
    }
    return out;
}

std::vector<float> copy_f32(const ModelFile& mf, const std::string& name) {
    const auto& tv = mf.require(name, DType::F32);
    std::vector<float> v(tv.numel());
    std::memcpy(v.data(), tv.data, v.size() * sizeof(float));
    return v;
}

struct MathScratch {
    std::vector<uint8_t> qx;
    std::vector<float> x_min, x_step, patch;
    std::vector<int32_t> yi;
    std::vector<float> sc, csc;
    // Reusable flat KV-cache slots for beam=3 search (2*kBeam = 6 slots, zero heap allocs per step)
    std::vector<float> kv_k[6], kv_v[6];
};
MathScratch& math_scratch() {
    thread_local MathScratch s;
    return s;
}

struct BinMatW1A8 {
    int m = 0, n = 0;
    bool few_rows = false;  // decoder layers see one to three rows at a time and use the lookup kernel
    BytePanels bytes;
    BitPanels bits;
    std::vector<float> w_sum;
    std::vector<float> scale;
    std::vector<float> bias;

    void init(const ModelFile& mf, const std::string& w_name,
              std::vector<float> sc, std::vector<float> bi = {}, bool lookup = false) {
        const auto& tv = mf.require(w_name, DType::BIT1);
        m = static_cast<int>(tv.shape[0]);
        n = static_cast<int>(tv.shape[1]);
        few_rows = lookup;
        const size_t row_bytes = (static_cast<size_t>(n) + 7) / 8;
        std::vector<int8_t> unpacked(static_cast<size_t>(m) * n);
        w_sum.assign(m, 0.f);
        for (int o = 0; o < m; ++o) {
            const uint8_t* row = tv.data + o * row_bytes;
            int sum = 0;
            for (int i = 0; i < n; ++i) {
                int8_t val = (row[i >> 3] & (1u << (i & 7))) ? 1 : -1;
                unpacked[static_cast<size_t>(o) * n + i] = val;
                sum += val;
            }
            w_sum[o] = static_cast<float>(sum);
        }
        if (few_rows) bits = pack_bits(unpacked.data(), m, n);
        else bytes = pack_bytes(unpacked.data(), m, n);
        scale = std::move(sc);
        bias = std::move(bi);
    }

    void init_nhwc3x3(const ModelFile& mf, const std::string& w_name, int ci,
                      std::vector<float> sc, std::vector<float> bi = {}) {
        const auto& tv = mf.require(w_name, DType::BIT1);
        m = static_cast<int>(tv.shape[0]);
        n = static_cast<int>(tv.shape[1]);
        few_rows = false;
        const size_t row_bytes = (static_cast<size_t>(n) + 7) / 8;
        std::vector<int8_t> unpacked(static_cast<size_t>(m) * n);
        w_sum.assign(m, 0.f);
        for (int o = 0; o < m; ++o) {
            const uint8_t* row = tv.data + o * row_bytes;
            int sum = 0;
            int8_t* dst_o = unpacked.data() + static_cast<size_t>(o) * n;
            for (int c = 0; c < ci; ++c) {
                for (int k = 0; k < 9; ++k) {
                    const int src_i = c * 9 + k;
                    const int dst_i = k * ci + c;
                    int8_t val = (row[src_i >> 3] & (1u << (src_i & 7))) ? 1 : -1;
                    dst_o[dst_i] = val;
                    sum += val;
                }
            }
            w_sum[o] = static_cast<float>(sum);
        }
        bytes = pack_bytes(unpacked.data(), m, n);
        scale = std::move(sc);
        bias = std::move(bi);
    }

    // Apply to `positions` rows of float input X (positions * n) -> Y (positions * m).
    void matmul(const float* x, int positions, float* y, int threads = 1) const {
        auto& sc = math_scratch();
        const size_t stride = byte_stride(n);
        sc.qx.resize(static_cast<size_t>(positions) * stride);
        sc.x_min.resize(positions);
        sc.x_step.resize(positions);
        quantize_minmax_u8(x, positions, n, stride, sc.qx.data(), sc.x_min.data(), sc.x_step.data());
        sc.yi.resize(static_cast<size_t>(positions) * m);
        if (few_rows) {
            w1a8_lut(bits, sc.qx.data(), stride, positions, sc.yi.data());
        } else {
            w1a8(bytes, sc.qx.data(), stride, positions, sc.yi.data(), threads);
        }
        const float* ws_p = w_sum.data();
        const float* sc_p = scale.data();
        const float* bi_p = bias.empty() ? nullptr : bias.data();
        for (int p = 0; p < positions; ++p) {
            const int32_t* yr = sc.yi.data() + static_cast<size_t>(p) * m;
            float* out = y + static_cast<size_t>(p) * m;
            const float mn = sc.x_min[p], st = sc.x_step[p];
            if (bi_p) {
                for (int o = 0; o < m; ++o)
                    out[o] = (static_cast<float>(yr[o]) * st + mn * ws_p[o]) * sc_p[o] + bi_p[o];
            } else {
                for (int o = 0; o < m; ++o)
                    out[o] = (static_cast<float>(yr[o]) * st + mn * ws_p[o]) * sc_p[o];
            }
        }
    }
};

struct LayerNormParam {
    std::vector<float> w, b;
    void load(const ModelFile& mf, const std::string& p) {
        w = copy_f32(mf, p + ".w");
        b = copy_f32(mf, p + ".b");
    }
    void apply(const float* x, int rows, int d, float* y) const {
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + static_cast<size_t>(r) * d;
            float* yr = y + static_cast<size_t>(r) * d;
            // Eight partial sums, so that the compiler can use vectors.
            float part[8] = {};
            const int d8 = d & ~7;
            for (int i = 0; i < d8; i += 8) for (int k = 0; k < 8; ++k) part[k] += xr[i + k];
            float mean = 0.f;
            for (float v : part) mean += v;
            for (int i = d8; i < d; ++i) mean += xr[i];
            mean /= static_cast<float>(d);
            float sq[8] = {}, var = 0.f;
            for (int i = 0; i < d8; i += 8) for (int k = 0; k < 8; ++k) { const float df = xr[i + k] - mean; sq[k] += df * df; }
            for (float v : sq) var += v;
            for (int i = d8; i < d; ++i) var += (xr[i] - mean) * (xr[i] - mean);
            const float inv = 1.f / std::sqrt(var / static_cast<float>(d) + 1e-5f);
            for (int i = 0; i < d; ++i) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
        }
    }
};

struct EncBlock {
    int ci = 0, co = 0, sh = 1, sw = 1;
    BinMatW1A8 conv;
    std::vector<float> prelu;
};

struct DecBlock {
    LayerNormParam n1, n2, n3;
    BinMatW1A8 sqkv, so, cq, ckv, co, f1, f2;
};

std::vector<float> sin_pos_1d(int len, int dim) {
    std::vector<float> pe(static_cast<size_t>(len) * dim, 0.f);
    for (int p = 0; p < len; ++p) {
        for (int i = 0; i < dim; i += 2) {
            float div = std::exp(static_cast<float>(i) * (-std::log(10000.f) / static_cast<float>(dim)));
            float ang = static_cast<float>(p) * div;
            pe[static_cast<size_t>(p) * dim + i] = std::sin(ang);
            if (i + 1 < dim) pe[static_cast<size_t>(p) * dim + i + 1] = std::cos(ang);
        }
    }
    return pe;
}

std::vector<float> sin_pos_2d(int H, int W, int dim) {
    const int half = dim / 2;
    auto py = sin_pos_1d(H, half);
    auto px = sin_pos_1d(W, half);
    std::vector<float> pe(static_cast<size_t>(H) * W * dim);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float* dst = pe.data() + static_cast<size_t>(y * W + x) * dim;
            std::memcpy(dst, py.data() + static_cast<size_t>(y) * half, half * sizeof(float));
            std::memcpy(dst + half, px.data() + static_cast<size_t>(x) * half, half * sizeof(float));
        }
    }
    return pe;
}

// 3x3 Conv2d on NHWC float [H, W, ci] -> NHWC float [outH, outW, co] using 3-memcpy im2col + W1A8 + OpenMP.
std::vector<float> run_enc_block(const EncBlock& blk, const std::vector<float>& in,
                                 int H, int W, int& outH, int& outW, int threads) {
    outH = (H + blk.sh - 1) / blk.sh;
    outW = (W + blk.sw - 1) / blk.sw;
    const int ci = blk.ci, co = blk.co;
    const int kdim = ci * 9;
    const size_t stride = byte_stride(kdim);
    const size_t row_floats = static_cast<size_t>(W) * ci;

    std::vector<float> out(static_cast<size_t>(outH) * outW * co);
    const float* ws_p = blk.conv.w_sum.data();
    const float* sc_p = blk.conv.scale.data();
    const float* bi_p = blk.conv.bias.data();
    const float* pr_p = blk.prelu.data();
    const bool use_omp = (threads > 1) && (outH >= 4);
    std::vector<float> lo_px(static_cast<size_t>(H) * W), hi_px(lo_px.size());
    pixel_ranges(in.data(), H * W, ci, lo_px.data(), hi_px.data());

    #pragma omp parallel num_threads(threads) if(use_omp)
    {
        const int tile = patch_tile(stride);
        std::vector<uint8_t> qx(static_cast<size_t>(std::min(outW, tile)) * stride);
        std::vector<float> xmins(tile), xsteps(tile), mean(ci);
        std::vector<int32_t> yi(static_cast<size_t>(tile) * co);

        #pragma omp for schedule(static)
        for (int oy = 0; oy < outH; ++oy) {
            for (int ox0 = 0; ox0 < outW; ox0 += tile) {
                const int n = std::min(tile, outW - ox0);
                quantize_patches3x3(in.data(), H, W, ci, lo_px.data(), hi_px.data(), oy * blk.sh - 1, ox0 * blk.sw - 1, blk.sw, n, qx.data(), stride, xmins.data(), xsteps.data());
                w1a8(blk.conv.bytes, qx.data(), stride, n, yi.data(), 1);
                for (int k = 0; k < n; ++k) {
                    // Shortcut: average over the stride window (as far as it lies on the map), repeated when the block widens.
                    const float* h = in.data() + static_cast<size_t>(oy * blk.sh) * row_floats + static_cast<size_t>((ox0 + k) * blk.sw) * ci;
                    if (blk.sh * blk.sw > 1) {
                        const int dh_end = std::min(blk.sh, H - oy * blk.sh), dw_end = std::min(blk.sw, W - (ox0 + k) * blk.sw);
                        float* __restrict t = mean.data();
                        std::fill_n(t, ci, 0.f);
                        for (int dy = 0; dy < dh_end; ++dy)
                            for (int dx = 0; dx < dw_end; ++dx) {
                                const float* __restrict src = h + dy * row_floats + static_cast<size_t>(dx) * ci;
                                for (int c = 0; c < ci; ++c) t[c] += src[c];
                            }
                        const float inv = 1.f / static_cast<float>(dh_end * dw_end);
                        for (int c = 0; c < ci; ++c) t[c] *= inv;
                        h = t;
                    }
                    float* yo = out.data() + (static_cast<size_t>(oy) * outW + ox0 + k) * co;
                    for (int c0 = 0; c0 < co; c0 += ci)
                        finish_w1a8(yi.data() + static_cast<size_t>(k) * co + c0, xmins[k], xsteps[k], ws_p + c0, sc_p + c0, bi_p + c0, h, pr_p + c0, std::min(ci, co - c0), yo + c0);
                }
            }
        }
    }
    return out;
}

std::string detokenize_latex(const std::vector<std::string>& toks) {
    std::string out;
    std::string prev;
    for (const auto& t : toks) {
        if (!prev.empty() && prev[0] == '\\' && prev.size() > 1 &&
            std::isalpha(static_cast<unsigned char>(prev[1]))) {
            if (!t.empty() && std::isalpha(static_cast<unsigned char>(t[0]))) {
                out.push_back(' ');
            }
        }
        out += t;
        prev = t;
    }
    // Canonicalize formatting macros (\mathrm{fn} -> \fn, strip \displaystyle)
    static const char* kFns[] = {"log", "ln", "sin", "cos", "tan", "exp", "lim", "max", "min", "det", "sup", "inf"};
    for (const char* fn : kFns) {
        const std::string from = std::string("\\mathrm{") + fn + "}";
        const std::string to = std::string("\\") + fn;
        size_t pos = 0;
        while ((pos = out.find(from, pos)) != std::string::npos) {
            out.replace(pos, from.size(), to);
            pos += to.size();
        }
    }
    for (const char* strip : {"\\displaystyle ", "\\displaystyle", "\\bf "}) {
        const std::string s(strip);
        size_t pos = 0;
        while ((pos = out.find(s, pos)) != std::string::npos) out.erase(pos, s.size());
    }
    return out;
}

}  // namespace

struct MathRecognizer::Impl {
    int D = 256, L = 4, heads = 4, V = 0, H = 64, W_max = 384;
    int bos_id = 1, eos_id = 2, pad_id = 0;
    std::vector<std::string> vocab;

    std::vector<float> stem_w, stem_b, stem_prelu;
    std::vector<EncBlock> enc;
    LayerNormParam enc_norm;

    std::vector<float> tok_emb;  // dequantized (V, D) for fast lookup
    std::vector<DecBlock> dec;
    LayerNormParam dec_norm;

    std::vector<int8_t> head_w;
    std::vector<float> head_scale, head_b;
    bool ready = false;
};

MathRecognizer::MathRecognizer() : impl_(std::make_unique<Impl>()) {}
MathRecognizer::~MathRecognizer() = default;
MathRecognizer::MathRecognizer(MathRecognizer&&) noexcept = default;
MathRecognizer& MathRecognizer::operator=(MathRecognizer&&) noexcept = default;

bool MathRecognizer::loaded() const { return impl_ && impl_->ready; }
int MathRecognizer::vocab_size() const { return impl_ ? impl_->V : 0; }
int MathRecognizer::hidden_dim() const { return impl_ ? impl_->D : 0; }

void MathRecognizer::load(const std::string& binn_path) {
    ModelFile mf;
    std::string err;
    if (!mf.load_file(binn_path, &err)) {
        throw std::runtime_error("MathRecognizer: failed to load " + binn_path + ": " + err);
    }
    const std::string_view meta = mf.require("meta.json", DType::UTF8).as_utf8();
    impl_->D = json_int(meta, "D", 256);
    impl_->L = json_int(meta, "L", 4);
    impl_->heads = json_int(meta, "heads", 4);
    impl_->V = json_int(meta, "V", 0);
    impl_->H = json_int(meta, "H", 64);
    impl_->W_max = json_int(meta, "W_max", 384);
    impl_->bos_id = json_int(meta, "bos_id", 1);
    impl_->eos_id = json_int(meta, "eos_id", 2);
    impl_->pad_id = json_int(meta, "pad_id", 0);
    impl_->vocab = parse_json_vocab(mf.require("vocab.json", DType::UTF8).as_utf8());
    if (impl_->V <= 0) impl_->V = static_cast<int>(impl_->vocab.size());

    impl_->stem_w = copy_f32(mf, "stem.w");
    impl_->stem_b = copy_f32(mf, "stem.b");
    impl_->stem_prelu = copy_f32(mf, "stem.prelu");

    const int enc_cfg[6][4] = {
        {32, 64, 2, 2}, {64, 64, 1, 1},
        {64, 128, 2, 2}, {128, 128, 1, 1},
        {128, impl_->D, 2, 1}, {impl_->D, impl_->D, 1, 1},
    };
    impl_->enc.resize(6);
    for (int i = 0; i < 6; ++i) {
        std::string p = "enc." + std::to_string(i);
        auto& b = impl_->enc[i];
        b.ci = enc_cfg[i][0]; b.co = enc_cfg[i][1];
        b.sh = enc_cfg[i][2]; b.sw = enc_cfg[i][3];
        b.conv.init_nhwc3x3(mf, p + ".w", b.ci, copy_f32(mf, p + ".scale"), copy_f32(mf, p + ".bias"));
        b.prelu = copy_f32(mf, p + ".prelu");
    }
    impl_->enc_norm.load(mf, "enc_norm");

    // Dequantize token embedding into float table (~420 KB RAM)
    {
        const auto& tv = mf.require("tok_emb.w", DType::I8);
        auto sc = copy_f32(mf, "tok_emb.scale");
        impl_->tok_emb.resize(static_cast<size_t>(impl_->V) * impl_->D);
        const auto* qw = reinterpret_cast<const int8_t*>(tv.data);
        for (int v = 0; v < impl_->V; ++v) {
            const float s = sc[v];
            for (int d = 0; d < impl_->D; ++d) {
                impl_->tok_emb[static_cast<size_t>(v) * impl_->D + d] =
                    static_cast<float>(qw[static_cast<size_t>(v) * impl_->D + d]) * s;
            }
        }
    }

    impl_->dec.resize(impl_->L);
    for (int i = 0; i < impl_->L; ++i) {
        std::string p = "dec." + std::to_string(i);
        auto& b = impl_->dec[i];
        b.n1.load(mf, p + ".n1");
        // The decoder keeps its weights in 1-bit form (2 MB): as bytes they would not fit into the cache.
        b.sqkv.init(mf, p + ".sqkv.w", copy_f32(mf, p + ".sqkv.alpha"), {}, true);
        b.so.init(mf, p + ".so.w", copy_f32(mf, p + ".so.alpha"), {}, true);
        b.n2.load(mf, p + ".n2");
        b.cq.init(mf, p + ".cq.w", copy_f32(mf, p + ".cq.alpha"), {}, true);
        b.ckv.init(mf, p + ".ckv.w", copy_f32(mf, p + ".ckv.alpha"), {}, false);
        b.co.init(mf, p + ".co.w", copy_f32(mf, p + ".co.alpha"), {}, true);
        b.n3.load(mf, p + ".n3");
        b.f1.init(mf, p + ".f1.w", copy_f32(mf, p + ".f1.alpha"), {}, true);
        b.f2.init(mf, p + ".f2.w", copy_f32(mf, p + ".f2.alpha"), {}, true);
    }
    impl_->dec_norm.load(mf, "dec_norm");

    {
        const auto& tv = mf.require("head.w", DType::I8);
        impl_->head_w.resize(tv.numel());
        std::memcpy(impl_->head_w.data(), tv.data, tv.numel());
        impl_->head_scale = copy_f32(mf, "head.scale");
        impl_->head_b = copy_f32(mf, "head.b");
    }
    impl_->ready = true;
}

MathResult MathRecognizer::recognize(const uint8_t* gray, int w, int h, int max_tokens, int threads) const {
    MathResult res;
    if (!loaded() || !gray || w <= 0 || h <= 0) return res;
    const int nth = resolve_math_threads(threads);

    // 0. Normalize shaded/yellowed paper background to pure 255 white so phone photos & old_scans_math
    //    match BiMathNet's clean white-background training distribution before border trimming!
    std::vector<uint8_t> norm_buf(gray, gray + static_cast<size_t>(w) * h);
    {
        int hist[256] = {};
        for (uint8_t v : norm_buf) ++hist[v];
        const int tot = static_cast<int>(norm_buf.size());
        int acc = 0, fg = 0, bg = 255;
        for (int i = 0; i < 256; ++i) { acc += hist[i]; if (acc >= tot / 30) { fg = i; break; } }
        acc = 0;
        for (int i = 0; i < 256; ++i) { acc += hist[i]; if (acc >= (tot * 4) / 5) { bg = i; break; } }
        if (bg - fg > 20 && (bg < 245 || fg > 18)) {
            const float lo = static_cast<float>(fg);
            const float hi = lo + 0.85f * static_cast<float>(bg - fg);
            const float inv = 255.0f / std::max(1.0f, hi - lo);
            for (uint8_t& v : norm_buf) {
                float u = (static_cast<float>(v) - lo) * inv;
                v = static_cast<uint8_t>(u <= 0.f ? 0 : (u >= 255.f ? 255 : static_cast<int>(u + 0.5f)));
            }
        }
    }
    const uint8_t* src_g = norm_buf.data();

    // 1. Trim white borders (matching prepare_math.py)
    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (src_g[y * w + x] < 235) {
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
        }
    }
    if (x1 < x0 || y1 < y0) return res;
    x0 = std::max(0, x0 - 4);
    y0 = std::max(0, y0 - 4);
    x1 = std::min(w - 1, x1 + 4);
    y1 = std::min(h - 1, y1 + 4);
    const int cw = x1 - x0 + 1;
    const int ch = y1 - y0 + 1;

    float scale = 56.f / static_cast<float>(ch);
    int nw = std::max(8, static_cast<int>(std::lround(cw * scale)));
    int nh = 56;
    if (nw > impl_->W_max - 8) {
        scale = static_cast<float>(impl_->W_max - 8) / static_cast<float>(cw);
        nw = impl_->W_max - 8;
        nh = std::max(12, static_cast<int>(std::lround(ch * scale)));
    }
    const int W = std::clamp(((nw + 8 + 7) / 8) * 8, 32, impl_->W_max);
    const int H = impl_->H;
    std::vector<float> img(static_cast<size_t>(H) * W, 0.f);  // 0=white, 1=ink
    const int y_off = (H - nh) / 2;
    const int x_off = (W - nw) / 2;

    for (int dy = 0; dy < nh; ++dy) {
        const float sy = (static_cast<float>(dy) + 0.5f) * static_cast<float>(ch) / static_cast<float>(nh) - 0.5f;
        const int iy0 = std::clamp(static_cast<int>(std::floor(sy)), 0, ch - 1);
        const int iy1 = std::min(ch - 1, iy0 + 1);
        const float fy = std::clamp(sy - static_cast<float>(iy0), 0.f, 1.f);
        for (int dx = 0; dx < nw; ++dx) {
            const float sx = (static_cast<float>(dx) + 0.5f) * static_cast<float>(cw) / static_cast<float>(nw) - 0.5f;
            const int ix0 = std::clamp(static_cast<int>(std::floor(sx)), 0, cw - 1);
            const int ix1 = std::min(cw - 1, ix0 + 1);
            const float fx = std::clamp(sx - static_cast<float>(ix0), 0.f, 1.f);
            float p00 = src_g[(y0 + iy0) * w + (x0 + ix0)];
            float p01 = src_g[(y0 + iy0) * w + (x0 + ix1)];
            float p10 = src_g[(y0 + iy1) * w + (x0 + ix0)];
            float p11 = src_g[(y0 + iy1) * w + (x0 + ix1)];
            float p = (p00 * (1.f - fx) + p01 * fx) * (1.f - fy) +
                      (p10 * (1.f - fx) + p11 * fx) * fy;
            img[(y_off + dy) * W + (x_off + dx)] = 1.f - p / 255.f;
        }
    }

    // 2. Stem: Conv2d(1, 32, 3, stride=2, pad=1) + fused BN + PReLU -> NHWC [curH, curW, 32]
    int curH = (H + 1) / 2, curW = (W + 1) / 2;
    std::vector<float> feat(static_cast<size_t>(curH) * curW * 32, 0.f);
    #pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1 && curH >= 4)
    for (int oy = 0; oy < curH; ++oy) {
        for (int ox = 0; ox < curW; ++ox) {
            float patch9[9];
            for (int ky = 0; ky < 3; ++ky) {
                const int iy = oy * 2 + ky - 1;
                for (int kx = 0; kx < 3; ++kx) {
                    const int ix = ox * 2 + kx - 1;
                    patch9[ky * 3 + kx] = (iy >= 0 && iy < H && ix >= 0 && ix < W) ? img[iy * W + ix] : 0.f;
                }
            }
            float* dst = feat.data() + static_cast<size_t>(oy * curW + ox) * 32;
            for (int oc = 0; oc < 32; ++oc) {
                const float* kw = impl_->stem_w.data() + oc * 9;
                float s = impl_->stem_b[oc];
                for (int k = 0; k < 9; ++k) s += patch9[k] * kw[k];
                dst[oc] = s >= 0.f ? s : impl_->stem_prelu[oc] * s;
            }
        }
    }

    // 3. 1-bit 2D Encoder blocks (NHWC -> NHWC)
    for (const auto& blk : impl_->enc) {
        int nh2 = 0, nw2 = 0;
        feat = run_enc_block(blk, feat, curH, curW, nh2, nw2, nth);
        curH = nh2;
        curW = nw2;
    }

    // 4. feat is already NHWC [curH, curW, D] == [S, D]! Add 2D pos emb + LayerNorm in place.
    const int D = impl_->D;
    const int S = curH * curW;
    auto pe2d = sin_pos_2d(curH, curW, D);
    for (size_t i = 0; i < feat.size(); ++i) feat[i] += pe2d[i];
    std::vector<float> mem(static_cast<size_t>(S) * D);
    impl_->enc_norm.apply(feat.data(), S, D, mem.data());

    // Precompute cross-attention K and V for each decoder layer, pre-transposed to [nH, S, hd] for contiguous AVX2 FMA.
    const int nH = impl_->heads;
    const int hd = D / nH;
    const float inv_sqrt_hd = 1.f / std::sqrt(static_cast<float>(hd));
    std::vector<std::vector<Half>> cross_k(impl_->L), cross_v(impl_->L);
    {
        std::vector<float> tmp_kv(static_cast<size_t>(S) * 2 * D);
        for (int l = 0; l < impl_->L; ++l) {
            impl_->dec[l].ckv.matmul(mem.data(), S, tmp_kv.data(), nth);
            cross_k[l].resize(static_cast<size_t>(nH) * S * hd);
            cross_v[l].resize(static_cast<size_t>(nH) * S * hd);
            for (int h_i = 0; h_i < nH; ++h_i) {
                Half* dk = cross_k[l].data() + static_cast<size_t>(h_i) * S * hd;
                Half* dv = cross_v[l].data() + static_cast<size_t>(h_i) * S * hd;
                const int off = h_i * hd;
                for (int s = 0; s < S; ++s) {
                    const float* src = tmp_kv.data() + static_cast<size_t>(s) * 2 * D;
                    to_half(src + off, dk + static_cast<size_t>(s) * hd, hd);
                    to_half(src + D + off, dv + static_cast<size_t>(s) * hd, hd);
                }
            }
        }
    }

    // 5. Batched KV-cached autoregressive Beam=3 search with length normalization & repetition guard
    auto pe1d = sin_pos_1d(max_tokens + 2, D);

    auto has_rep_loop = [](const std::vector<int>& ids) -> bool {
        const size_t L_id = ids.size();
        if (L_id < 7) return false;
        bool rep1 = true;
        for (size_t k = 1; k < 7; ++k) if (ids[L_id - 1 - k] != ids[L_id - 1]) { rep1 = false; break; }
        if (rep1) return true;
        if (L_id >= 10) {
            bool rep2 = true;
            for (size_t k = 0; k < 8; ++k) if (ids[L_id - 1 - k] != ids[L_id - 1 - (k % 2)]) { rep2 = false; break; }
            if (rep2) return true;
        }
        if (L_id >= 12) {
            bool rep3 = true;
            for (size_t k = 0; k < 9; ++k) if (ids[L_id - 1 - k] != ids[L_id - 1 - (k % 3)]) { rep3 = false; break; }
            if (rep3) return true;
        }
        return false;
    };

    struct Beam {
        int last_tok = 1;
        float logp = 0.f;
        float prob_sum = 0.f;
        bool done = false;
        int kv_slot = 0;
        std::vector<int> ids;
        float norm_score() const {
            return logp / std::pow(static_cast<float>(ids.size() + 1), 0.65f);
        }
    };

    constexpr int kBeam = 3;
    constexpr int kSlots = 2 * kBeam;
    constexpr float kMargin = 3.5f;
    const size_t head_stride = static_cast<size_t>(max_tokens + 2) * hd;
    const size_t slot_floats = static_cast<size_t>(impl_->L) * nH * head_stride;
    auto& sc = math_scratch();
    for (int s_i = 0; s_i < kSlots; ++s_i) {
        if (sc.kv_k[s_i].size() < slot_floats) sc.kv_k[s_i].resize(slot_floats);
        if (sc.kv_v[s_i].size() < slot_floats) sc.kv_v[s_i].resize(slot_floats);
    }

    std::vector<Beam> beams(1);
    beams[0].last_tok = impl_->bos_id;
    beams[0].kv_slot = 0;

    std::vector<float> x_b(kBeam * D), xn_b(kBeam * D), qkv_b(kBeam * 3 * D);
    std::vector<float> attn_b(kBeam * D), proj_b(kBeam * D), ff1_b(kBeam * 2 * D);
    std::vector<float> logits_b(static_cast<size_t>(kBeam) * impl_->V);
    sc.sc.resize(max_tokens + 2);
    sc.csc.resize(S);

    for (int step = 0; step < max_tokens; ++step) {
        int active_idx[kBeam];
        int B = 0;
        std::vector<Beam> next_beams;
        bool slot_taken[kSlots] = {};
        for (int bi = 0; bi < static_cast<int>(beams.size()); ++bi) {
            if (beams[bi].done) {
                next_beams.push_back(beams[bi]);
            } else {
                active_idx[B++] = bi;
            }
        }
        if (B == 0) break;

        // Gather token + positional embeddings for all B active beams
        const float* pe_step = pe1d.data() + static_cast<size_t>(step) * D;
        for (int a = 0; a < B; ++a) {
            const float* te = impl_->tok_emb.data() + static_cast<size_t>(beams[active_idx[a]].last_tok) * D;
            float* xd = x_b.data() + static_cast<size_t>(a) * D;
            for (int d = 0; d < D; ++d) xd[d] = te[d] + pe_step[d];
        }

        const int T = step + 1;
        for (int l = 0; l < impl_->L; ++l) {
            const auto& blk = impl_->dec[l];
            blk.n1.apply(x_b.data(), B, D, xn_b.data());
            blk.sqkv.matmul(xn_b.data(), B, qkv_b.data(), nth);

            std::fill(attn_b.begin(), attn_b.begin() + static_cast<size_t>(B) * D, 0.f);
            for (int a = 0; a < B; ++a) {
                const int slot = beams[active_idx[a]].kv_slot;
                const float* qkv = qkv_b.data() + static_cast<size_t>(a) * 3 * D;
                float* aout = attn_b.data() + static_cast<size_t>(a) * D;
                for (int h_i = 0; h_i < nH; ++h_i) {
                    const int off = h_i * hd;
                    const size_t base = (static_cast<size_t>(l) * nH + h_i) * head_stride;
                    float* skp = sc.kv_k[slot].data() + base;
                    float* svp = sc.kv_v[slot].data() + base;
                    std::memcpy(skp + static_cast<size_t>(step) * hd, qkv + D + off, hd * sizeof(float));
                    std::memcpy(svp + static_cast<size_t>(step) * hd, qkv + 2 * D + off, hd * sizeof(float));
                    const float* qh = qkv + off;
                    float* ah = aout + off;
                    attend(qh, skp, svp, T, hd, inv_sqrt_hd, sc.sc.data(), ah);
                }
            }
            blk.so.matmul(attn_b.data(), B, proj_b.data(), nth);
            for (int i = 0; i < B * D; ++i) x_b[i] += proj_b[i];

            blk.n2.apply(x_b.data(), B, D, xn_b.data());
            blk.cq.matmul(xn_b.data(), B, qkv_b.data(), nth);  // reuse first B*D floats as Q
            std::fill(attn_b.begin(), attn_b.begin() + static_cast<size_t>(B) * D, 0.f);
            for (int h_i = 0; h_i < nH; ++h_i) {  // all beams on one head at a time: they share its keys and values
                const Half* ckp = cross_k[l].data() + static_cast<size_t>(h_i) * S * hd;
                const Half* cvp = cross_v[l].data() + static_cast<size_t>(h_i) * S * hd;
                for (int a = 0; a < B; ++a) {
                    const size_t at = static_cast<size_t>(a) * D + static_cast<size_t>(h_i) * hd;
                    attend(qkv_b.data() + at, ckp, cvp, S, hd, inv_sqrt_hd, sc.csc.data(), attn_b.data() + at);
                }
            }
            blk.co.matmul(attn_b.data(), B, proj_b.data(), nth);
            for (int i = 0; i < B * D; ++i) x_b[i] += proj_b[i];

            blk.n3.apply(x_b.data(), B, D, xn_b.data());
            blk.f1.matmul(xn_b.data(), B, ff1_b.data(), nth);
            for (int i = 0; i < B * 2 * D; ++i) if (ff1_b[i] < 0.f) ff1_b[i] = 0.f;
            blk.f2.matmul(ff1_b.data(), B, proj_b.data(), nth);
            for (int i = 0; i < B * D; ++i) x_b[i] += proj_b[i];
        }

        impl_->dec_norm.apply(x_b.data(), B, D, xn_b.data());
        matmul_i8_f32(impl_->head_w.data(), impl_->head_scale.data(), impl_->head_b.data(),
                      xn_b.data(), B, impl_->V, D, logits_b.data(), nth);

        struct Cand { int bidx; int tok; float logp; float prob; };
        std::vector<Cand> cands;
        cands.reserve(B * kBeam);
        for (int a = 0; a < B; ++a) {
            const int bi = active_idx[a];
            const auto& bm = beams[bi];
            const float* logits = logits_b.data() + static_cast<size_t>(a) * impl_->V;
            float mx = logits[0];
            for (int v = 1; v < impl_->V; ++v) if (logits[v] > mx) mx = logits[v];
            float sum_e = 0.f;
            const float cut = mx - 16.f;
            for (int v = 0; v < impl_->V; ++v) if (logits[v] >= cut) sum_e += std::exp(logits[v] - mx);
            const float log_z = mx + std::log(sum_e);

            int top_i[kBeam] = {0, 0, 0};
            float top_v[kBeam] = {-1e30f, -1e30f, -1e30f};
            for (int v = 0; v < impl_->V; ++v) {
                if (v == impl_->pad_id || v == impl_->bos_id) continue;
                float lg = logits[v];
                if (lg > top_v[kBeam - 1]) {
                    int pos = kBeam - 1;
                    while (pos > 0 && lg > top_v[pos - 1]) {
                        top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos;
                    }
                    top_v[pos] = lg; top_i[pos] = v;
                }
            }
            for (int k = 0; k < kBeam; ++k) {
                float lp = top_v[k] - log_z;
                cands.push_back({bi, top_i[k], bm.logp + lp, std::exp(lp)});
            }
        }

        // Rank expanded candidates by length-normalized score
        std::sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
            float sa = a.logp / std::pow(static_cast<float>(beams[a.bidx].ids.size() + 2), 0.65f);
            float sb = b.logp / std::pow(static_cast<float>(beams[b.bidx].ids.size() + 2), 0.65f);
            return sa > sb;
        });

        // Select up to kBeam candidates first, then assign KV slots with zero-copy slot reuse.
        std::vector<Cand> chosen;
        chosen.reserve(kBeam);
        int parent_refs[kBeam] = {};
        for (const auto& cd : cands) {
            if (static_cast<int>(next_beams.size() + chosen.size()) >= kBeam) break;
            // Far behind the best continuation: it never catches up, and carrying it costs as much as the best one.
            if (!chosen.empty() && cd.logp < chosen.front().logp - kMargin) continue;
            if (cd.tok != impl_->eos_id && cd.tok > 3 && cd.tok < static_cast<int>(impl_->vocab.size())) {
                // Quick repetition loop check without copying KV cache
                std::vector<int> tmp_ids = beams[cd.bidx].ids;
                tmp_ids.push_back(cd.tok);
                if (has_rep_loop(tmp_ids)) continue;
            }
            chosen.push_back(cd);
            if (cd.tok != impl_->eos_id) ++parent_refs[cd.bidx];
        }
        bool parent_in_use[kSlots] = {};
        for (int bi = 0; bi < static_cast<int>(beams.size()); ++bi)
            if (parent_refs[bi] > 0) parent_in_use[beams[bi].kv_slot] = true;

        auto alloc_slot = [&]() -> int {
            for (int s_i = 0; s_i < kSlots; ++s_i) {
                if (!slot_taken[s_i] && !parent_in_use[s_i]) {
                    slot_taken[s_i] = true;
                    return s_i;
                }
            }
            return 0;
        };

        for (const auto& cd : chosen) {
            Beam nb = beams[cd.bidx];
            nb.logp = cd.logp;
            if (cd.tok == impl_->eos_id) {
                nb.done = true;
                nb.kv_slot = 0;
            } else {
                nb.last_tok = cd.tok;
                if (cd.tok > 3 && cd.tok < static_cast<int>(impl_->vocab.size())) {
                    nb.ids.push_back(cd.tok);
                    nb.prob_sum += cd.prob;
                }
                const int pslot = beams[cd.bidx].kv_slot;
                if (--parent_refs[cd.bidx] == 0) {
                    // Last child of this parent: steal parent's KV slot with ZERO bytes copied!
                    nb.kv_slot = pslot;
                    slot_taken[pslot] = true;
                    parent_in_use[pslot] = false;
                } else {
                    const int nslot = alloc_slot();
                    nb.kv_slot = nslot;
                    const size_t copy_bytes = static_cast<size_t>(T) * hd * sizeof(float);
                    const size_t n_heads_tot = static_cast<size_t>(impl_->L) * nH;
                    for (size_t lh = 0; lh < n_heads_tot; ++lh) {
                        const size_t base = lh * head_stride;
                        std::memcpy(sc.kv_k[nslot].data() + base, sc.kv_k[pslot].data() + base, copy_bytes);
                        std::memcpy(sc.kv_v[nslot].data() + base, sc.kv_v[pslot].data() + base, copy_bytes);
                    }
                }
            }
            next_beams.push_back(std::move(nb));
        }
        if (next_beams.empty()) break;
        std::sort(next_beams.begin(), next_beams.end(),
                  [](const Beam& a, const Beam& b) { return a.norm_score() > b.norm_score(); });
        if (static_cast<int>(next_beams.size()) > kBeam) next_beams.resize(kBeam);
        beams = std::move(next_beams);
    }

    if (beams.empty() || has_rep_loop(beams[0].ids)) {
        res.tokens = 0; res.avg_conf = 0.f; res.latex.clear();
        return res;
    }
    const auto& best = beams[0];
    std::vector<std::string> out_toks;
    out_toks.reserve(best.ids.size());
    for (int id : best.ids) out_toks.push_back(impl_->vocab[id]);
    res.tokens = static_cast<int>(out_toks.size());
    res.avg_conf = res.tokens > 0 ? best.prob_sum / static_cast<float>(res.tokens) : 0.f;
    res.latex = detokenize_latex(out_toks);
    // The decoder sometimes spells a command as a line break plus letters ("\\\\sqrt{a}"). Outside arrays a line
    // break is meaningless, so restore the command, or drop the backslashes when no such command exists.
    if (res.latex.find("\\begin") == std::string::npos) {
        std::string fixed;
        for (size_t i = 0; i < res.latex.size();) {
            if (res.latex.compare(i, 2, "\\\\") != 0) { fixed.push_back(res.latex[i++]); continue; }
            size_t j = i + 2;
            while (j < res.latex.size() && std::isalpha(static_cast<unsigned char>(res.latex[j]))) ++j;
            std::string name = "\\" + res.latex.substr(i + 2, j - i - 2);
            const auto& voc = impl_->vocab;
            if (std::find(voc.begin(), voc.end(), name) == voc.end())
                for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (name.size() > 2 && std::find(voc.begin(), voc.end(), name) != voc.end()) { fixed += name; i = j; }
            else i += 2;
        }
        res.latex = std::move(fixed);
    }
    // Sanitize invalid LaTeX backslash noise on degraded scans (e.g. "\x" -> " x", "\+" -> "+", "\2" -> "2", "\\tan" -> "\tan")
    {
        std::string clean;
        clean.reserve(res.latex.size() + 8);
        const size_t n = res.latex.size();
        for (size_t i = 0; i < n; ++i) {
            if (res.latex[i] == '\\' && i + 1 < n) {
                const char c = res.latex[i + 1];
                // Invalid escaped digits or operators ("\+","\-","\=","\*","\0".."9")
                if ((c >= '0' && c <= '9') || c == '+' || c == '-' || c == '=' || c == '*') {
                    clean.push_back(c);
                    ++i;
                    continue;
                }
                // Invalid single-letter commands ("\x" -> "x", inserting space if preceded by a letter like "\log")
                if (std::isalpha(static_cast<unsigned char>(c))) {
                    const bool single_alpha = (i + 2 >= n || !std::isalpha(static_cast<unsigned char>(res.latex[i + 2])));
                    if (single_alpha && c != 'P' && c != 'S' && c != 'L' && c != 'O') {
                        if (!clean.empty() && std::isalpha(static_cast<unsigned char>(clean.back()))) clean.push_back(' ');
                        clean.push_back(c);
                        ++i;
                        continue;
                    }
                }
            }
            clean.push_back(res.latex[i]);
        }
        res.latex = std::move(clean);
    }
    return res;
}

std::string wrap_inline_equations(const std::string& text) {
    if (text.find('=') == std::string::npos || text.find('$') != std::string::npos) return text;
    static const char* kWords[] = {"a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "for", "had", "has", "he", "her", "him", "his",
                                   "if", "in", "is", "it", "its", "let", "may", "no", "nor", "not", "now", "of", "on", "or", "our", "out", "per", "put",
                                   "say", "she", "so", "the", "to", "two", "up", "us", "was", "we", "who", "yet", "you", "all", "any", "how", "one", "see"};
    std::vector<std::string> tok;
    for (size_t i = 0; i < text.size();) {
        size_t j = text.find(' ', i);
        if (j == std::string::npos) j = text.size();
        if (j > i) tok.push_back(text.substr(i, j - i));
        i = j + 1;
    }
    auto operand = [&](std::string t) {
        while (!t.empty() && std::strchr(".,;:", t.back())) t.pop_back();
        if (t.empty() || t.size() > 24) return false;
        std::string low;
        int run = 0, best = 0, other = 0;
        for (unsigned char c : t) {
            if (c >= 0x80 || std::strchr("%&#$_{}\\\"", c)) return false;
            if (std::isalpha(c)) { best = std::max(best, ++run); low += static_cast<char>(std::tolower(c)); }
            else { run = 0; ++other; }
        }
        if (best > 3) return false;
        if (other == 0) for (const char* w : kWords) if (low == w && !(low.size() == 1)) return false;
        return true;
    };
    std::vector<bool> used(tok.size(), false);
    std::string out;
    for (size_t i = 0; i < tok.size(); ++i) {
        if (used[i]) continue;
        size_t eq = i;
        // Longest run of operands starting here that contains an equals sign.
        size_t j = i;
        bool has_eq = false;
        while (j < tok.size() && operand(tok[j])) {
            has_eq = has_eq || tok[j].find('=') != std::string::npos;
            ++j;
            if (std::strchr(",;:.", tok[j - 1].back()) && tok[j - 1].size() > 1) break;
        }
        (void)eq;
        std::string run;
        for (size_t k = i; k < j; ++k) run += (k > i ? " " : "") + tok[k];
        std::string tail;
        while (!run.empty() && std::strchr(".,;:", run.back())) { tail.insert(tail.begin(), run.back()); run.pop_back(); }
        const size_t p = run.find('=');
        const bool ok = has_eq && p != std::string::npos && run.find_first_not_of(" =", 0) < p && run.find_last_not_of(" =") > p;
        if (!out.empty()) out += ' ';
        if (ok) { out += "$" + run + "$" + tail; i = j - 1; }
        else out += tok[i];
    }
    return out;
}

bool is_likely_math_line(const std::string& ocr_text, int box_w, int box_h, float median_line_h) {
    if (box_w <= 0 || box_h <= 0) return false;
    const bool tall = (median_line_h > 4.f && static_cast<float>(box_h) > 1.45f * median_line_h);
    int math_ops = 0, rule_chars = 0, uni_math = 0, has_eq = 0;
    int alpha_words = 0, cur_word = 0, non_space = 0, digits = 0, letters = 0;

    size_t i = 0, n = ocr_text.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(ocr_text[i]);
        if (c < 0x80) {
            ++i;
            if (std::isspace(c)) {
                if (cur_word >= 4) ++alpha_words;
                cur_word = 0;
                continue;
            }
            ++non_space;
            if (std::isalpha(c)) {
                ++cur_word;
                ++letters;
            } else {
                if (cur_word >= 4) ++alpha_words;
                cur_word = 0;
                if (std::isdigit(c)) {
                    ++digits;
                } else if (c == '=') {
                    ++math_ops; ++has_eq; ++rule_chars;
                } else if (c == '-' || c == '~' || c == '_') {
                    ++math_ops; ++rule_chars;
                } else if (c == '+' || c == '^' || c == '<' || c == '>' ||
                           c == '/' || c == '\\' || c == '{' || c == '}' || c == '|') {
                    ++math_ops;
                }
            }
            continue;
        }
        // Decode UTF-8 codepoint
        uint32_t cp = 0;
        if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(ocr_text[i + 1]) & 0x3F);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(ocr_text[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(ocr_text[i + 2]) & 0x3F);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(ocr_text[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(ocr_text[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(ocr_text[i + 3]) & 0x3F);
            i += 4;
        } else {
            ++i;
            continue;
        }
        if (cur_word >= 4) ++alpha_words;
        cur_word = 0;
        ++non_space;
        // Greek, math operators, arrows, blackboard/script symbols, ±, ×, ÷
        if ((cp >= 0x0370 && cp <= 0x03FF) || (cp >= 0x2190 && cp <= 0x22FF) ||
            (cp >= 0x2A00 && cp <= 0x2AFF) || (cp >= 0x2100 && cp <= 0x214F) ||
            (cp >= 0x1D400 && cp <= 0x1D7FF) || cp == 0x00B1 || cp == 0x00D7 || cp == 0x00F7) {
            ++uni_math;
            ++math_ops;
        }
    }
    if (cur_word >= 4) ++alpha_words;
    // Reject pure punctuation/border/rule fragments (e.g. "-----", "-=-=-", "~ r----~~") with no math symbols
    if ((digits + letters + uni_math) == 0) return false;
    if (rule_chars >= 4 && rule_chars * 2 > non_space && uni_math == 0) return false;
    if (tall && alpha_words <= 2 && (digits + math_ops + uni_math >= 1 || letters >= 2)) return true;
    if (uni_math >= 1 && alpha_words <= 2 && non_space >= 2) return true;
    if (has_eq >= 1 && ((alpha_words <= 1 && non_space >= 3) || (alpha_words == 0 && non_space >= 2))) return true;
    if (non_space >= 4 && math_ops >= 2 && alpha_words <= 1 &&
        static_cast<float>(math_ops) / static_cast<float>(non_space) >= 0.16f) {
        return true;
    }
    return false;
}

}  // namespace binnocr
