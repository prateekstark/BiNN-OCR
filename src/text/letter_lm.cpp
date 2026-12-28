#include "text/letter_lm.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>

namespace binnocr {

bool LetterLM::load(const std::string& path) {
    scripts_.clear();
    std::ifstream f(path, std::ios::binary);
    const std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
    size_t p = 0;
    bool ok = b.size() > 12 && std::memcmp(b.data(), "BLLM", 4) == 0;
    auto u32 = [&] { uint32_t v = 0; if (p + 4 > b.size()) { ok = false; return v; } std::memcpy(&v, b.data() + p, 4); p += 4; return v; };
    auto bytes = [&](std::vector<uint8_t>& out, size_t n) { if (p + n > b.size()) { ok = false; return; } out.assign(b.begin() + static_cast<long>(p), b.begin() + static_cast<long>(p + n)); p += n; };
    if (!ok) return false;
    p = 4;
    if (u32() != 1) return false;
    const uint32_t n = u32();
    for (uint32_t k = 0; ok && k < n && k < 32; ++k) {
        Script s;
        s.base = u32();
        const uint32_t bits = u32();
        std::memcpy(&s.unseen, &bits, 4);
        for (size_t o = 0; ok && o < 4; ++o) {
            const uint32_t count = u32();
            if (count > b.size()) { ok = false; break; }
            uint32_t last = 0;
            for (uint32_t i = 0; ok && i < count; ++i) {
                uint32_t v = 0;
                for (int shift = 0;; shift += 7) {
                    if (p >= b.size() || shift > 28) { ok = false; break; }
                    const auto c = static_cast<uint8_t>(b[p++]);
                    v |= static_cast<uint32_t>(c & 127) << shift;
                    if (c < 128) break;
                }
                s.t[o].key.push_back(last += v);
            }
            bytes(s.t[o].lp, count);
            if (o < 3) bytes(s.t[o].bow, count);
        }
        scripts_.push_back(std::move(s));
    }
    if (!ok || p != b.size()) scripts_.clear();
    return !scripts_.empty();
}

const LetterLM::Script* LetterLM::find(char32_t cp) const {
    for (const auto& s : scripts_) if (letter(cp) && s.base == (static_cast<uint32_t>(cp) & ~0x7Fu)) return &s;
    return nullptr;
}

float LetterLM::Script::lp(uint32_t last, uint32_t letter) const {
    float sum = 0;
    for (int n = 3; n >= 0; --n) {
        const uint32_t h = n ? last & ((1u << (7 * n)) - 1) : 0;
        const auto& g = t[static_cast<size_t>(n)];
        const uint32_t key = h << 7 | letter;
        if (const auto it = std::lower_bound(g.key.begin(), g.key.end(), key); it != g.key.end() && *it == key)
            if (const uint8_t v = g.lp[static_cast<size_t>(it - g.key.begin())]; v < 255) return sum - static_cast<float>(v) / 16.f;
        if (n) {
            const auto& c = t[static_cast<size_t>(n - 1)];
            if (const auto it = std::lower_bound(c.key.begin(), c.key.end(), h); it != c.key.end() && *it == h) sum -= static_cast<float>(c.bow[static_cast<size_t>(it - c.key.begin())]) / 16.f;
        }
    }
    return sum + unseen;
}

}  // namespace binnocr
