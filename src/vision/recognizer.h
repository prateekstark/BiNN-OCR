// C++20 1-bit OCR Recognizer (W1A1 and W1A8) backed by AVX2/scalar kernels.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace binnocr {

struct RecResult {
    std::string text;       // NFC-normalized UTF-8
    std::string lang;       // predicted language code
    int lang_id = 0;
    float confidence = 0.f; // mean max-softmax probability over non-blank frames
};

class Recognizer {
public:
    Recognizer();
    ~Recognizer();
    Recognizer(Recognizer&&) noexcept;
    Recognizer& operator=(Recognizer&&) noexcept;

    bool load(const std::string& model_path, std::string* err = nullptr);
    bool loaded() const;

    // Recognize a grayscale line crop (0 = black ink, 255 = white paper), row-major h x w.
    // Automatically resizes height to 32 if h != 32. Optional force_lang restricts CTC decoding to that script.
    RecResult recognize(const uint8_t* gray, int w, int h, const std::string& force_lang = "") const;

    // Below this confidence a line deserves a second look.
    static constexpr float kSure = 0.96f;
    // Reads the line again, a little wider, and replaces `first` if that reading is more confident.
    bool second_look(const uint8_t* gray, int w, int h, RecResult& first, const std::string& force_lang = "") const;
    // Both together.
    RecResult recognize_twice(const uint8_t* gray, int w, int h, const std::string& force_lang = "") const;

    // Raw forward pass on an already 32-px-tall grayscale line crop (width rounded up to multiple of 4).
    // Returns logits of shape [T, n_cls] and script logits of shape [n_lang].
    void forward_logits(const uint8_t* gray, int w, std::vector<float>& logits,
                        std::vector<float>& script_logits) const;

    int n_cls() const;
    int n_lang() const;
    const std::vector<std::string>& langs() const;
    std::string mixer() const;
    int abits() const;
    size_t model_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The 32-px-tall gray line that recognize() feeds to the network (row-major, width = size / 32).
std::vector<uint8_t> line_input(const uint8_t* gray, int w, int h);

// Share of the words of three or more Latin letters that are in the English lexicon; 1 when there are fewer than four.
float english_ratio(const std::string& text);
bool english_word(const std::string& lower_case);  // in the word list

}  // namespace binnocr
