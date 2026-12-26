#include "structure/table_detect.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace binnocr {

namespace {

float median_val(std::vector<float> v) {
    if (v.empty()) return 0.f;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

std::string trim_ws(std::string_view s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string_view::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return std::string(s.substr(a, b - a + 1));
}

// Cluster 1D horizontal intervals [x0, x1] into non-overlapping column intervals.
// Uses adaptive bin resolution (for both PDF-pt and high-DPI px coords) and ignores
// single spanning-header cells (cov == 1) when >= 5 data rows establish clear column valleys.
std::vector<std::pair<float, float>> cluster_columns(const std::vector<std::pair<float, float>>& spans,
                                                     float min_gap) {
    if (spans.empty()) return {};
    auto sorted = spans;
    std::sort(sorted.begin(), sorted.end());
    float gx0 = sorted.front().first, gx1 = sorted.front().second;
    for (const auto& [a, b] : sorted) { gx0 = std::min(gx0, a); gx1 = std::max(gx1, b); }
    const float kBin = std::clamp(min_gap * 0.25f, 1.0f, 4.0f);
    const int nb = std::max(1, static_cast<int>(std::ceil((gx1 - gx0) / kBin)) + 1);
    std::vector<int> cov(nb, 0);
    int max_cov = 0;
    for (const auto& [a, b] : sorted) {
        int i0 = std::clamp(static_cast<int>(std::floor((a - gx0) / kBin)), 0, nb - 1);
        int i1 = std::clamp(static_cast<int>(std::ceil((b - gx0) / kBin)) - 1, i0, nb - 1);
        for (int i = i0; i <= i1; ++i) {
            ++cov[i];
            if (cov[i] > max_cov) max_cov = cov[i];
        }
    }

    // Extract contiguous active column bands separated by zero/spanning-only valleys >= min_gap
    const int valley_thr = (max_cov >= 5) ? 1 : 0;
    std::vector<std::pair<float, float>> cols;
    int s = -1;
    for (int i = 0; i <= nb; ++i) {
        bool active = (i < nb) && (cov[i] > valley_thr);
        if (active) {
            if (s < 0) s = i;
        } else if (s >= 0) {
            float c0 = gx0 + s * kBin;
            float c1 = gx0 + i * kBin;
            if (!cols.empty() && c0 - cols.back().second < min_gap) {
                cols.back().second = c1;
            } else {
                cols.emplace_back(c0, c1);
            }
            s = -1;
        }
    }
    return cols;
}

}  // namespace

PageTableSplit extract_page_tables(const std::vector<DocLine>& page_lines, int page_idx) {
    PageTableSplit out;
    if (page_lines.size() < 6) {
        out.non_table = page_lines;
        return out;
    }

    // Manuscript line numbers: consecutive integers stacked in one narrow column are not content.
    {
        std::vector<size_t> ints;
        for (size_t i = 0; i < page_lines.size(); ++i) {
            const std::string t = trim_ws(page_lines[i].text);
            if (!t.empty() && t.size() <= 4 && std::all_of(t.begin(), t.end(), [](unsigned char c) { return std::isdigit(c); })) ints.push_back(i);
        }
        std::sort(ints.begin(), ints.end(), [&](size_t a, size_t b) { return page_lines[a].y0 < page_lines[b].y0; });
        std::vector<bool> drop(page_lines.size(), false);
        size_t dropped = 0;
        for (size_t a = 0; a < ints.size(); ++a) {
            if (drop[ints[a]]) continue;
            std::vector<size_t> run = {ints[a]};
            for (size_t b = a + 1; b < ints.size(); ++b) {
                const int d = std::atoi(page_lines[ints[b]].text.c_str()) - std::atoi(page_lines[run.back()].text.c_str());
                if (std::abs(page_lines[ints[b]].x1 - page_lines[run[0]].x1) < 6.f && (d == 1 || (d == 5 && std::atoi(page_lines[ints[b]].text.c_str()) % 5 == 0))) run.push_back(ints[b]);
            }
            if (run.size() >= 12) for (size_t i : run) { drop[i] = true; ++dropped; }
        }
        // Only when plenty of real text remains next to them (a table's index column stays).
        size_t text_lines = 0;
        for (const auto& l : page_lines) text_lines += l.text.size() >= 25;
        if (dropped && text_lines * 3 >= dropped * 2) {
            std::vector<DocLine> kept;
            for (size_t i = 0; i < page_lines.size(); ++i) if (!drop[i]) kept.push_back(page_lines[i]);
            return extract_page_tables(kept, page_idx);
        }
    }

    std::vector<float> hs;
    for (const auto& l : page_lines) hs.push_back(l.y1 - l.y0);
    const float med_h = std::max(4.f, median_val(hs));

    // 1. Group lines into horizontal rows by vertical center proximity
    std::vector<size_t> order(page_lines.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const float ca = 0.5f * (page_lines[a].y0 + page_lines[a].y1);
        const float cb = 0.5f * (page_lines[b].y0 + page_lines[b].y1);
        if (std::abs(ca - cb) > 0.45f * med_h) return ca < cb;
        return page_lines[a].x0 < page_lines[b].x0;
    });

    struct Row {
        float y0 = 1e9f, y1 = -1e9f, avg_h = 0.f;
        std::vector<size_t> idxs;
    };
    std::vector<Row> rows;
    for (size_t idx : order) {
        const auto& l = page_lines[idx];
        const float lh = std::max(2.f, l.y1 - l.y0);
        const float cy = 0.5f * (l.y0 + l.y1);
        if (!rows.empty()) {
            const float rcy = 0.5f * (rows.back().y0 + rows.back().y1);
            const float local_h = std::max(4.f, std::min(med_h, 1.35f * rows.back().avg_h));
            if (std::abs(cy - rcy) <= 0.48f * local_h) {
                const float n = static_cast<float>(rows.back().idxs.size());
                rows.back().avg_h = (rows.back().avg_h * n + lh) / (n + 1.f);
                rows.back().idxs.push_back(idx);
                rows.back().y0 = std::min(rows.back().y0, l.y0);
                rows.back().y1 = std::max(rows.back().y1, l.y1);
                continue;
            }
        }
        rows.push_back({l.y0, l.y1, lh, {idx}});
    }
    for (auto& r : rows) {
        std::sort(r.idxs.begin(), r.idxs.end(), [&](size_t a, size_t b) {
            return page_lines[a].x0 < page_lines[b].x0;
        });
    }

    // 2. Find contiguous table bands: >= 3 rows with >= 3 cells (or >= 4 rows of 2-col numeric key-value tables)
    //    (allow 1-cell section subheaders like "Financial figures" / "Stock data" inside a table!)
    auto has_digit_val = [](const std::string& s) {
        if (s.empty() || s.size() > 22) return false;
        for (unsigned char ch : s) if (ch >= '0' && ch <= '9') return true;
        return s == "-" || s == "—" || s == "N/A" || s == "n/a";
    };
    std::vector<bool> is_multi(rows.size(), false);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].idxs.size() >= 3) {
            is_multi[i] = true;
        } else if (rows[i].idxs.size() == 2) {
            // 2-column financial/key-value row: right column is a short numeric/metric value
            if (has_digit_val(page_lines[rows[i].idxs[1]].text)) is_multi[i] = true;
        }
    }

    std::vector<bool> in_table_line(page_lines.size(), false);
    size_t r = 0;
    while (r < rows.size()) {
        if (!is_multi[r]) { ++r; continue; }
        // Expand band while gaps between multi-cell rows are small (<= 2 non-multi rows like subheaders)
        size_t start = r;
        // Include 1 header row immediately above if it has >= 2 cells
        if (start > 0 && rows[start - 1].idxs.size() >= 2 &&
            (rows[start].y0 - rows[start - 1].y1) < 2.2f * med_h) {
            --start;
        }
        size_t end = r + 1;
        int non_multi_run = 0;
        while (end < rows.size()) {
            if ((rows[end].y0 - rows[end - 1].y1) > 3.0f * med_h) break;
            if (is_multi[end]) {
                non_multi_run = 0;
            } else {
                ++non_multi_run;
                if (non_multi_run > 2) break;
            }
            ++end;
        }
        while (end > start && !is_multi[end - 1]) --end;

        int multi_cnt = 0, tri_cnt = 0;
        for (size_t k = start; k < end; ++k) {
            if (is_multi[k]) ++multi_cnt;
            if (rows[k].idxs.size() >= 3) ++tri_cnt;
        }
        if (tri_cnt >= 3 || multi_cnt >= 4) {
            // Cluster columns from all cells in [start, end)
            std::vector<std::pair<float, float>> spans;
            for (size_t k = start; k < end; ++k) {
                if (rows[k].idxs.size() >= 2) {
                    for (size_t li : rows[k].idxs) spans.emplace_back(page_lines[li].x0, page_lines[li].x1);
                }
            }
            auto cols = cluster_columns(spans, 0.45f * med_h);
            // Guard against 2-column papers where an inset table sits next to a continuous prose column:
            // if the leftmost or rightmost column has long non-numeric lines AND >=3 lines aligned in that
            // same horizontal column immediately outside [start, end), drop that sibling prose column!
            auto strip_sibling_prose_col = [&](bool check_right) {
                if (cols.size() < 3) return;
                const size_t tc = check_right ? (cols.size() - 1) : 0;
                const auto [cx0, cx1] = cols[tc];
                int in_cnt = 0, long_prose = 0, num_cnt = 0;
                for (size_t k = start; k < end; ++k) {
                    for (size_t li : rows[k].idxs) {
                        const auto& pl = page_lines[li];
                        float lcx = 0.5f * (pl.x0 + pl.x1);
                        if (lcx >= cx0 - med_h && lcx <= cx1 + med_h) {
                            ++in_cnt;
                            if (pl.text.size() >= 24) ++long_prose;
                            if (has_digit_val(pl.text)) ++num_cnt;
                        }
                    }
                }
                if (in_cnt < 3 || long_prose * 2 < in_cnt || num_cnt * 4 > in_cnt) return;
                int out_aligned = 0;
                for (size_t k = 0; k < rows.size(); ++k) {
                    if (k >= start && k < end) continue;
                    for (size_t li : rows[k].idxs) {
                        const auto& pl = page_lines[li];
                        if (pl.x0 >= cx0 - 2.0f * med_h && pl.x1 <= cx1 + 2.0f * med_h && pl.text.size() >= 18) {
                            ++out_aligned;
                        }
                    }
                }
                if (out_aligned >= 3) {
                    cols.erase(cols.begin() + static_cast<ptrdiff_t>(tc));
                }
            };
            strip_sibling_prose_col(true);
            strip_sibling_prose_col(false);

            // Allow long row labels in col 0 (financial statements!), while requiring right-side columns
            // to be short/numeric so 2-column prose is NEVER falsely turned into a table.
            int right_cells = 0, short_right = 0, num_right = 0;
            int math_cells = 0, total_cells = 0;
            if (!cols.empty()) {
                const float lxov_min = cols.front().first - 1.5f * med_h;
                const float lxov_max = cols.back().second + 1.5f * med_h;
                for (size_t k = start; k < end; ++k) {
                    bool first_kept = true;
                    for (size_t li : rows[k].idxs) {
                        const auto& l = page_lines[li];
                        if (l.x1 < lxov_min || l.x0 > lxov_max) continue;
                        ++total_cells;
                        if (l.text.find('\\') != std::string::npos || l.text.find('=') != std::string::npos ||
                            l.text.find("_{") != std::string::npos || l.text.find("^{") != std::string::npos) {
                            ++math_cells;
                        }
                        if (!first_kept) {
                            ++right_cells;
                            if (l.text.size() <= 24) ++short_right;
                            if (has_digit_val(l.text)) ++num_right;
                        }
                        first_kept = false;
                    }
                }
            }
            // Prose set in columns: most rows carry two or more long word runs and hardly any numbers.
            int prose_cells = 0, body_cells = 0;
            for (size_t k = start; k < end; ++k)
                for (size_t li : rows[k].idxs) {
                    const std::string& t = page_lines[li].text;
                    int words = 0, run = 0;
                    for (unsigned char c : t) { if (std::isalpha(c) || c >= 0x80) { if (++run == 2) ++words; } else run = 0; }
                    if (t.size() > 3) ++body_cells;
                    if (words >= 5) ++prose_cells;
                }
            const bool prose_columns = prose_cells >= 3 && prose_cells * 10 >= body_cells * 6 && num_right * 4 < std::max(1, right_cells) * 3;
            const bool is_math_eq_band = (end - start <= 5 && math_cells >= 2 && math_cells * 4 >= total_cells);
            const bool looks_like_table = !cols.empty() && !is_math_eq_band && !prose_columns && (
                (cols.size() >= 4) ||
                (cols.size() >= 3 && right_cells > 0 && short_right * 10 >= right_cells * 7) ||
                (cols.size() == 2 && multi_cnt >= 4 && right_cells > 0 && num_right * 10 >= right_cells * 7));
            if (looks_like_table) {
                DocBlock tbl;
                tbl.role = "table";
                tbl.page_idx = page_idx;
                std::vector<size_t> cand_line_idxs;
                for (size_t k = start; k < end; ++k) {
                    std::vector<std::string> grid_row(cols.size());
                    for (size_t li : rows[k].idxs) {
                        const auto& l = page_lines[li];
                        // Skip lines that fell outside kept columns when a sibling prose column was stripped
                        const float lxov_min = cols.front().first - 1.5f * med_h;
                        const float lxov_max = cols.back().second + 1.5f * med_h;
                        if (l.x1 < lxov_min || l.x0 > lxov_max) continue;
                        cand_line_idxs.push_back(li);
                        tbl.lines.push_back(l);
                        // Assign to column with maximum horizontal overlap (or closest center)
                        size_t best_c = 0;
                        float best_ov = -1e9f;
                        const float lcx = 0.5f * (l.x0 + l.x1);
                        for (size_t c = 0; c < cols.size(); ++c) {
                            const float ov = std::min(l.x1, cols[c].second) - std::max(l.x0, cols[c].first);
                            const float score = (ov > 0.f) ? ov : -std::abs(lcx - 0.5f * (cols[c].first + cols[c].second));
                            if (score > best_ov) { best_ov = score; best_c = c; }
                        }
                        if (!grid_row[best_c].empty()) grid_row[best_c] += " ";
                        grid_row[best_c] += l.text;
                    }
                    // Merge wrapped multi-line continuation rows into the preceding row:
                    // only merge text-only / single-cell wrapped labels so distinct numeric data rows
                    // in dense tables (where a cell was missed/empty) are never fused together.
                    bool merged_cont = false;
                    if (k > start && !tbl.table_rows.empty()) {
                        const float vgap = rows[k].y0 - rows[k - 1].y1;
                        const auto& prev = tbl.table_rows.back();
                        int cur_filled = 0, prev_filled = 0, cur_nums = 0;
                        bool subset_of_prev = true;
                        for (size_t c = 0; c < cols.size(); ++c) {
                            if (!prev[c].empty()) ++prev_filled;
                            if (!grid_row[c].empty()) {
                                ++cur_filled;
                                if (has_digit_val(grid_row[c])) ++cur_nums;
                                if (prev[c].empty()) subset_of_prev = false;
                            }
                        }
                        const bool is_data_cont = (tbl.table_rows.size() >= 2 && vgap <= 0.70f * med_h &&
                                                   cur_filled > 0 && cur_filled < prev_filled && subset_of_prev);
                        const bool is_hdr_cont = (tbl.table_rows.size() == 1 && vgap <= 0.65f * med_h &&
                                                  cur_filled > 0 && cur_nums == 0 && subset_of_prev);
                        if (is_data_cont || is_hdr_cont) {
                            auto& dst = tbl.table_rows.back();
                            for (size_t c = 0; c < cols.size(); ++c) {
                                if (!grid_row[c].empty()) {
                                    if (!dst[c].empty() && dst[c].back() != '-') dst[c] += " ";
                                    dst[c] += grid_row[c];
                                }
                            }
                            merged_cont = true;
                        }
                    }
                    if (!merged_cont) tbl.table_rows.push_back(std::move(grid_row));
                }
                // Reject false-positive prose/scatter bands that only contain <=1 multi-cell row
                // or ultra-sparse wide grids (>=5 columns with <25% non-empty cells)
                int grid_multi_rows = 0;
                size_t grid_non_empty = 0;
                for (const auto& gr : tbl.table_rows) {
                    int row_nn = 0;
                    for (const auto& cell : gr) if (!cell.empty()) ++row_nn;
                    grid_non_empty += static_cast<size_t>(row_nn);
                    if (row_nn >= 2) ++grid_multi_rows;
                }
                const size_t total_grid_cells = tbl.table_rows.size() * cols.size();
                const bool density_ok = (cols.size() < 4) ||
                    (cols.size() == 4 ? (grid_non_empty * 3 >= total_grid_cells) : (grid_non_empty * 4 >= total_grid_cells));
                if (tbl.table_rows.size() >= 2 && grid_multi_rows >= 2 && density_ok) {
                    for (size_t li : cand_line_idxs) in_table_line[li] = true;
                    out.table_y0.push_back(rows[start].y0);
                    out.tables.push_back(std::move(tbl));
                    r = end;
                    continue;
                }
            }
        }
        r = std::max(r + 1, end);
    }

    for (size_t i = 0; i < page_lines.size(); ++i) {
        if (!in_table_line[i]) out.non_table.push_back(page_lines[i]);
    }
    return out;
}

std::vector<DocBlock> parse_layout_text_page(const std::string& page_text, int page_idx, int& line_counter) {
    std::vector<std::string> raw_lines;
    std::istringstream ss(page_text);
    for (std::string ln; std::getline(ss, ln);) {
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        raw_lines.push_back(ln);
    }

    // Split a layout line into (start_col, end_col, text) segments separated by >= 3 spaces
    struct Seg { int c0, c1; std::string txt; };
    auto split_segs = [](const std::string& ln) {
        std::vector<Seg> segs;
        size_t i = 0, n = ln.size();
        while (i < n) {
            while (i < n && ln[i] == ' ') ++i;
            if (i >= n) break;
            size_t start = i;
            while (i < n) {
                if (ln[i] == ' ') {
                    size_t sp = i;
                    while (sp < n && ln[sp] == ' ') ++sp;
                    if (sp - i >= 3 || sp == n) break;
                    i = sp;
                } else {
                    ++i;
                }
            }
            segs.push_back({static_cast<int>(start), static_cast<int>(i), trim_ws(ln.substr(start, i - start))});
        }
        return segs;
    };

    std::vector<std::vector<Seg>> line_segs(raw_lines.size());
    for (size_t i = 0; i < raw_lines.size(); ++i) line_segs[i] = split_segs(raw_lines[i]);

    std::vector<DocBlock> blocks;
    DocBlock prose;
    prose.role = "text";
    prose.page_idx = page_idx;
    auto flush_prose = [&]() {
        if (!prose.lines.empty()) {
            blocks.push_back(std::move(prose));
            prose = DocBlock{};
            prose.role = "text";
            prose.page_idx = page_idx;
        }
    };

    size_t i = 0;
    while (i < raw_lines.size()) {
        // Check if a table starts here: >= 3 rows with >= 3 segments within a contiguous block
        if (line_segs[i].size() >= 3) {
            size_t start = i;
            if (start > 0 && line_segs[start - 1].size() >= 2) --start;
            size_t end = i + 1;
            int non_multi = 0;
            while (end < raw_lines.size()) {
                if (line_segs[end].empty()) {
                    ++non_multi;
                    if (non_multi > 1) break;
                } else if (line_segs[end].size() >= 3) {
                    non_multi = 0;
                } else {
                    ++non_multi;
                    if (non_multi > 2) break;
                }
                ++end;
            }
            while (end > start && line_segs[end - 1].size() < 2) --end;
            int multi_cnt = 0;
            for (size_t k = start; k < end; ++k) if (line_segs[k].size() >= 3) ++multi_cnt;

            if (multi_cnt >= 3) {
                std::vector<std::pair<float, float>> spans;
                for (size_t k = start; k < end; ++k) {
                    if (line_segs[k].size() >= 2)
                        for (const auto& sg : line_segs[k]) spans.emplace_back(float(sg.c0 * 4), float(sg.c1 * 4));
                }
                auto cols = cluster_columns(spans, 4.0f);
                if (cols.size() >= 3) {
                    // Remove last line from prose if we pulled `start = i - 1` into the table
                    if (start < i && !prose.lines.empty()) prose.lines.pop_back();
                    flush_prose();

                    DocBlock tbl;
                    tbl.role = "table";
                    tbl.page_idx = page_idx;
                    for (size_t k = start; k < end; ++k) {
                        if (line_segs[k].empty()) continue;
                        std::vector<std::string> grow(cols.size());
                        for (const auto& sg : line_segs[k]) {
                            float x0 = float(sg.c0 * 4), x1 = float(sg.c1 * 4), cx = 0.5f * (x0 + x1);
                            size_t best_c = 0;
                            float best_sc = -1e9f;
                            for (size_t c = 0; c < cols.size(); ++c) {
                                float ov = std::min(x1, cols[c].second) - std::max(x0, cols[c].first);
                                float sc = (ov > 0.f) ? ov : -std::abs(cx - 0.5f * (cols[c].first + cols[c].second));
                                if (sc > best_sc) { best_sc = sc; best_c = c; }
                            }
                            if (!grow[best_c].empty()) grow[best_c] += " ";
                            grow[best_c] += sg.txt;
                        }
                        tbl.table_rows.push_back(std::move(grow));
                        DocLine dl;
                        dl.id = "p" + std::to_string(page_idx) + "_l" + std::to_string(line_counter++);
                        dl.page_idx = page_idx; dl.role = "table"; dl.lang = "en"; dl.confidence = 1.0f;
                        dl.text = trim_ws(raw_lines[k]);
                        tbl.lines.push_back(std::move(dl));
                    }
                    blocks.push_back(std::move(tbl));
                    i = end;
                    continue;
                }
            }
        }

        std::string t = trim_ws(raw_lines[i]);
        if (t.empty()) {
            flush_prose();
        } else {
            DocLine dl;
            dl.id = "p" + std::to_string(page_idx) + "_l" + std::to_string(line_counter++);
            dl.page_idx = page_idx; dl.role = "text"; dl.lang = "en"; dl.confidence = 1.0f;
            dl.text = std::move(t);
            prose.lines.push_back(std::move(dl));
        }
        ++i;
    }
    flush_prose();
    return blocks;
}

}  // namespace binnocr
