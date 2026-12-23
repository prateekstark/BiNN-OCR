// Pure C++20 AVX2 1-bit Vision-to-LaTeX recognizer (BiMathNet, ~750 KB .binn).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace binnocr {

struct MathResult {
    std::string latex;
    int tokens = 0;
    float avg_conf = 0.0f;
};

class MathRecognizer {
public:
    MathRecognizer();
    ~MathRecognizer();
    MathRecognizer(MathRecognizer&&) noexcept;
    MathRecognizer& operator=(MathRecognizer&&) noexcept;

    // Load a BiMathNet .binn model file.
    void load(const std::string& binn_path);
    bool loaded() const;

    // Recognize a grayscale crop (0=black, 255=white, row-major w*h) into a LaTeX string.
    // Automatically trims borders and resizes to H=64, W<=384 matching training preprocessing.
    // `threads`: 0 = auto (up to 4 cores for standalone calls), 1 = single-threaded (for outer thread pools).
    MathResult recognize(const uint8_t* gray, int w, int h, int max_tokens = 140, int threads = 0) const;

    int vocab_size() const;
    int hidden_dim() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Heuristic detector: returns true if a cropped line/block looks like a display/inline math
// formula (tall aspect or high fraction of math symbols/operators/isolated variables).
// Marks simple equations inside recognized prose ("Put CD = h, AB = 2c") with $...$.
std::string wrap_inline_equations(const std::string& text);

bool is_likely_math_line(const std::string& ocr_text, int box_w, int box_h, float median_line_h);

}  // namespace binnocr
