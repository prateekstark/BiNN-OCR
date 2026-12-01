// Flat little-endian binary model container (.binn): versioned, CRC32-checksummed, bounds-checked.
// Zero runtime dependencies; safe on untrusted files.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace binnocr {

enum class DType : uint8_t {
    F32 = 0,
    F16 = 1,
    I8 = 2,
    U8 = 3,
    BIT1 = 4,  // packed 1-bit weights, LSB first: bit 1 -> +1, bit 0 -> -1
    UTF8 = 5,
};

struct TensorView {
    DType dtype = DType::F32;
    std::vector<uint32_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    size_t numel() const {
        size_t n = 1;
        for (uint32_t d : shape) n *= d;
        return n;
    }
    const float* as_f32() const { return reinterpret_cast<const float*>(data); }
    const uint16_t* as_f16() const { return reinterpret_cast<const uint16_t*>(data); }
    const int8_t* as_i8() const { return reinterpret_cast<const int8_t*>(data); }
    std::string_view as_utf8() const { return {reinterpret_cast<const char*>(data), nbytes}; }
};

class ModelFile {
public:
    static constexpr uint32_t kMagic = 0x4E4E4942u;  // "BINN" little-endian
    static constexpr uint32_t kVersion = 1;

    // Load from file or memory buffer. Returns false and sets err on any corruption or truncation.
    bool load_file(const std::string& path, std::string* err = nullptr);
    bool load_bytes(std::vector<uint8_t> bytes, std::string* err = nullptr);

    bool has(const std::string& name) const { return entries_.count(name) > 0; }
    const TensorView* get(const std::string& name) const;
    const TensorView& require(const std::string& name, DType dtype) const;

    size_t file_bytes() const { return buf_.size(); }
    size_t num_tensors() const { return entries_.size(); }

    static uint32_t crc32(const uint8_t* data, size_t len);
    static float f16_to_f32(uint16_t h);

private:
    std::vector<uint8_t> buf_;
    std::unordered_map<std::string, TensorView> entries_;
};

}  // namespace binnocr
