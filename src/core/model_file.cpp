#include "core/model_file.h"

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace binnocr {

namespace {
uint32_t read_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
uint16_t read_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
uint64_t read_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
}  // namespace

uint32_t ModelFile::crc32(const uint8_t* data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
}

float ModelFile::f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t e = 127 - 14;
            uint32_t f = frac;
            while ((f & 0x400u) == 0) { f <<= 1; --e; }
            bits = sign | (e << 23) | ((f & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (frac << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

bool ModelFile::load_file(const std::string& path, std::string* err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (err) *err = "cannot open file: " + path;
        return false;
    }
    const auto sz = f.tellg();
    if (sz < 20) {
        if (err) *err = "file too small";
        return false;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        if (err) *err = "read failed";
        return false;
    }
    return load_bytes(std::move(bytes), err);
}

bool ModelFile::load_bytes(std::vector<uint8_t> bytes, std::string* err) {
    entries_.clear();
    buf_ = std::move(bytes);
    auto fail = [&](const char* msg) {
        entries_.clear();
        buf_.clear();
        if (err) *err = msg;
        return false;
    };
    // Header: magic(4), version(4), n_tensors(4), payload_offset(4), crc32(4) = 20 bytes.
    if (buf_.size() < 20) return fail("truncated header");
    const uint8_t* p = buf_.data();
    if (read_u32(p) != kMagic) return fail("bad magic");
    if (read_u32(p + 4) != kVersion) return fail("unsupported version");
    const uint32_t n_tensors = read_u32(p + 8);
    const uint32_t payload_off = read_u32(p + 12);
    const uint32_t want_crc = read_u32(p + 16);
    if (payload_off < 20 || payload_off > buf_.size()) return fail("bad payload offset");
    if (crc32(buf_.data() + 20, buf_.size() - 20) != want_crc) return fail("crc32 mismatch");

    size_t cur = 20;
    for (uint32_t i = 0; i < n_tensors; ++i) {
        if (cur + 4 > payload_off) return fail("truncated directory");
        const uint16_t name_len = read_u16(p + cur);
        const uint8_t dtype_u8 = p[cur + 2];
        const uint8_t ndims = p[cur + 3];
        cur += 4;
        if (dtype_u8 > static_cast<uint8_t>(DType::UTF8) || ndims > 8) return fail("bad tensor header");
        if (cur + name_len + ndims * 4 + 16 > payload_off) return fail("truncated tensor entry");
        std::string name(reinterpret_cast<const char*>(p + cur), name_len);
        cur += name_len;
        TensorView tv;
        tv.dtype = static_cast<DType>(dtype_u8);
        tv.shape.resize(ndims);
        for (uint8_t d = 0; d < ndims; ++d) {
            tv.shape[d] = read_u32(p + cur);
            cur += 4;
        }
        const uint64_t rel_off = read_u64(p + cur);
        const uint64_t nbytes = read_u64(p + cur + 8);
        cur += 16;
        if (rel_off > buf_.size() - payload_off || nbytes > buf_.size() - payload_off - rel_off)
            return fail("tensor out of bounds");
        tv.data = p + payload_off + rel_off;
        tv.nbytes = static_cast<size_t>(nbytes);
        entries_[std::move(name)] = std::move(tv);
    }
    return true;
}

const TensorView* ModelFile::get(const std::string& name) const {
    auto it = entries_.find(name);
    return it == entries_.end() ? nullptr : &it->second;
}

const TensorView& ModelFile::require(const std::string& name, DType dtype) const {
    const TensorView* tv = get(name);
    if (!tv) throw std::runtime_error("missing tensor: " + name);
    if (tv->dtype != dtype) throw std::runtime_error("dtype mismatch for tensor: " + name);
    return *tv;
}

}  // namespace binnocr
