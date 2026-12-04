#include "structure/reading_order.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace binnocr {

namespace {

float median_val(std::vector<float> v) {
    if (v.empty()) return 0.f;
    const size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    return v[m];
}

// Recursive XY-cut on indices into `lines`.
void xy_cut_rec(const std::vector<LineBox>& lines, std::vector<int>& idxs, std::vector<int>& out,
                float min_x_gap, float min_y_gap) {
    if (idxs.size() <= 1) {
        for (int i : idxs) out.push_back(i);
        return;
    }

    // Try vertical (column) split first: sort by x0, find largest empty x-interval.
    std::vector<int> by_x = idxs;
    std::sort(by_x.begin(), by_x.end(), [&](int a, int b) { return lines[a].x0 < lines[b].x0; });
    float max_x1 = lines[by_x[0]].x1;
    float best_xgap = 0.f, best_xsplit = 0.f;
    for (size_t i = 1; i < by_x.size(); ++i) {
        const float gap = lines[by_x[i]].x0 - max_x1;
        if (gap > best_xgap) {
            best_xgap = gap;
            best_xsplit = 0.5f * (max_x1 + lines[by_x[i]].x0);
        }
        max_x1 = std::max(max_x1, lines[by_x[i]].x1);
    }

    // Also find largest empty y-interval.
    std::vector<int> by_y = idxs;
    std::sort(by_y.begin(), by_y.end(), [&](int a, int b) { return lines[a].y0 < lines[b].y0; });
    float max_y1 = lines[by_y[0]].y1;
    float best_ygap = 0.f, best_ysplit = 0.f;
    for (size_t i = 1; i < by_y.size(); ++i) {
        const float gap = lines[by_y[i]].y0 - max_y1;
        if (gap > best_ygap) {
            best_ygap = gap;
            best_ysplit = 0.5f * (max_y1 + lines[by_y[i]].y0);
        }
        max_y1 = std::max(max_y1, lines[by_y[i]].y1);
    }

    if (best_xgap >= min_x_gap && best_xgap >= best_ygap) {
        std::vector<int> left, right;
        for (int i : idxs) (lines[i].cx() < best_xsplit ? left : right).push_back(i);
        if (!left.empty() && !right.empty()) {
            xy_cut_rec(lines, left, out, min_x_gap, min_y_gap);
            xy_cut_rec(lines, right, out, min_x_gap, min_y_gap);
            return;
        }
    }
    if (best_ygap >= min_y_gap) {
        std::vector<int> top, bot;
        for (int i : idxs) (lines[i].cy() < best_ysplit ? top : bot).push_back(i);
        if (!top.empty() && !bot.empty()) {
            xy_cut_rec(lines, top, out, min_x_gap, min_y_gap);
            xy_cut_rec(lines, bot, out, min_x_gap, min_y_gap);
            return;
        }
    }

    // Base case: sort top-to-bottom, then left-to-right.
    std::sort(idxs.begin(), idxs.end(), [&](int a, int b) {
        if (std::abs(lines[a].cy() - lines[b].cy()) > 0.5f * std::min(lines[a].h(), lines[b].h()))
            return lines[a].cy() < lines[b].cy();
        return lines[a].x0 < lines[b].x0;
    });
    for (int i : idxs) out.push_back(i);
}

struct Column {
    float x0 = 0, x1 = 0;
    std::vector<int> lines;
};

// Detect vertical column gutters for a subset of lines inside [px0, px1].
std::vector<float> find_band_gutters(const std::vector<LineBox>& lines, const std::vector<int>& idxs,
                                     float px0, float px1, float med_h) {
    const float page_w = std::max(1.f, px1 - px0);
    const float kBin = std::clamp(med_h * 0.25f, 1.0f, 4.0f);
    const int nbins = std::max(1, static_cast<int>(std::ceil(page_w / kBin)));
    std::vector<int> cov(nbins, 0);

    int narrow_cnt = 0;
    for (int i : idxs) {
        if (lines[i].w() < 0.58f * page_w) ++narrow_cnt;
    }
    if (narrow_cnt < static_cast<int>(idxs.size() * 0.45f) || idxs.size() < 4) return {};

    for (int i : idxs) {
        if (lines[i].w() > 0.62f * page_w) continue;
        int b0 = std::clamp(static_cast<int>((lines[i].x0 - px0) / kBin), 0, nbins - 1);
        int b1 = std::clamp(static_cast<int>((lines[i].x1 - px0) / kBin), 0, nbins - 1);
        for (int b = b0; b <= b1; ++b) ++cov[b];
    }

    // Find true vertical gutters: valleys (<= 5% of lines) of width >= 0.48 * med_h well inside the band
    std::vector<float> gutters;
    const int min_gutter_bins = std::max(2, static_cast<int>(std::ceil(0.48f * med_h / kBin)));
    const int max_valley = std::max(1, static_cast<int>(idxs.size() * 0.05f));
    int run_start = -1;
    for (int b = 0; b <= nbins; ++b) {
        const bool empty = (b < nbins) && (cov[b] <= max_valley);
        if (empty) {
            if (run_start < 0) run_start = b;
        } else if (run_start >= 0) {
            const int run_len = b - run_start;
            const float gx = px0 + 0.5f * (run_start + b) * kBin;
            if (run_len >= min_gutter_bins && gx > px0 + 0.14f * page_w && gx < px1 - 0.14f * page_w) {
                float ly0 = 1e9f, ly1 = -1e9f, ry0 = 1e9f, ry1 = -1e9f;
                int lc = 0, rc = 0;
                for (int i : idxs) {
                    if (lines[i].w() > 0.62f * page_w) continue;
                    if (lines[i].x1 <= gx + 4.f) {
                        ly0 = std::min(ly0, lines[i].y0); ly1 = std::max(ly1, lines[i].y1); ++lc;
                    } else if (lines[i].x0 >= gx - 4.f) {
                        ry0 = std::min(ry0, lines[i].y0); ry1 = std::max(ry1, lines[i].y1); ++rc;
                    }
                }
                const float y_ov = std::min(ly1, ry1) - std::max(ly0, ry0);
                if (lc >= 2 && rc >= 2 && y_ov > 1.6f * med_h) gutters.push_back(gx);
            }
            run_start = -1;
        }
    }
    return gutters;
}

// Detect vertical column gutters on a band/subset of lines and order left-to-right column-wise,
// top-to-bottom within each column.
std::vector<int> order_band_columns(const std::vector<LineBox>& lines, const std::vector<int>& idxs,
                                    float px0, float px1, float med_h,
                                    std::map<int, std::pair<float, float>>& col_bounds,
                                    int depth = 0) {
    if (idxs.empty()) return {};
    if (idxs.size() == 1) {
        col_bounds[idxs[0]] = {lines[idxs[0]].x0, lines[idxs[0]].x1};
        return idxs;
    }

    const float page_w = std::max(1.f, px1 - px0);
    std::vector<float> gutters = find_band_gutters(lines, idxs, px0, px1, med_h);

    if (gutters.empty()) {
        std::vector<int> ord = idxs;
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (std::abs(lines[a].y0 - lines[b].y0) > 0.45f * med_h)
                return lines[a].y0 < lines[b].y0;
            return lines[a].x0 < lines[b].x0;
        });
        // If narrow multi-col lines exist but a diagram/figure below bridged the gutter,
        // split along a page-wide horizontal whitespace cut that reveals a column gutter.
        if (depth < 3 && ord.size() >= 8) {
            float run_max_y1 = lines[ord[0]].y1;
            int best_k = -1;
            float best_gap = 1.8f * med_h;
            for (size_t k = 1; k + 4 <= ord.size(); ++k) {
                const float hgap = lines[ord[k]].y0 - run_max_y1;
                if (k >= 4 && hgap > best_gap) {
                    std::vector<int> top_h(ord.begin(), ord.begin() + static_cast<ptrdiff_t>(k));
                    std::vector<int> bot_h(ord.begin() + static_cast<ptrdiff_t>(k), ord.end());
                    if (!find_band_gutters(lines, top_h, px0, px1, med_h).empty() ||
                        !find_band_gutters(lines, bot_h, px0, px1, med_h).empty()) {
                        best_gap = hgap;
                        best_k = static_cast<int>(k);
                    }
                }
                run_max_y1 = std::max(run_max_y1, lines[ord[k]].y1);
            }
            if (best_k > 0) {
                std::vector<int> top_h(ord.begin(), ord.begin() + best_k);
                std::vector<int> bot_h(ord.begin() + best_k, ord.end());
                auto res = order_band_columns(lines, top_h, px0, px1, med_h, col_bounds, depth + 1);
                auto bot = order_band_columns(lines, bot_h, px0, px1, med_h, col_bounds, depth + 1);
                res.insert(res.end(), bot.begin(), bot.end());
                return res;
            }
        }
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            if (std::abs(lines[a].cy() - lines[b].cy()) > 0.5f * med_h)
                return lines[a].cy() < lines[b].cy();
            return lines[a].x0 < lines[b].x0;
        });
        for (int i : ord) col_bounds[i] = {px0, px1};
        return ord;
    }

    // Check if any residual wide lines inside this band cross a gutter -> split sub-zones at them
    std::vector<int> spanning, col_lines;
    for (int i : idxs) {
        bool crosses = false;
        if (lines[i].w() > 0.48f * page_w) {
            for (float g : gutters) {
                if (lines[i].x0 < g - 1.2f * med_h && lines[i].x1 > g + 1.2f * med_h) {
                    crosses = true;
                    break;
                }
            }
        }
        (crosses ? spanning : col_lines).push_back(i);
    }
    std::sort(spanning.begin(), spanning.end(), [&](int a, int b) { return lines[a].y0 < lines[b].y0; });

    std::vector<int> result;
    float zone_top = -1e9f;
    auto flush_zone = [&](float zone_bot) {
        const int ncols = static_cast<int>(gutters.size()) + 1;
        std::vector<Column> cols(ncols);
        for (int i : col_lines) {
            if (lines[i].cy() < zone_top || lines[i].cy() >= zone_bot) continue;
            int c = 0;
            while (c < static_cast<int>(gutters.size()) && lines[i].cx() > gutters[c]) ++c;
            cols[c].lines.push_back(i);
        }
        for (int c = 0; c < ncols; ++c) {
            auto& cl = cols[c].lines;
            if (cl.empty()) continue;
            std::sort(cl.begin(), cl.end(), [&](int a, int b) {
                if (std::abs(lines[a].cy() - lines[b].cy()) > 0.5f * med_h)
                    return lines[a].cy() < lines[b].cy();
                return lines[a].x0 < lines[b].x0;
            });
            float cx0 = lines[cl[0]].x0, cx1 = lines[cl[0]].x1;
            for (int i : cl) { cx0 = std::min(cx0, lines[i].x0); cx1 = std::max(cx1, lines[i].x1); }
            for (int i : cl) {
                col_bounds[i] = {cx0, cx1};
                result.push_back(i);
            }
        }
    };

    for (int sp : spanning) {
        flush_zone(lines[sp].cy());
        col_bounds[sp] = {px0, px1};
        result.push_back(sp);
        zone_top = lines[sp].cy();
    }
    flush_zone(1e9f);
    return result;
}

// Horizontal-Band 2D Reading Order:
// First segment the page vertically into Spanning Bands (full-width Title/Abstract/Figures)
// vs Column Bands, then run independent gutter detection inside each Column Band.
std::vector<int> order_page_main_flow(const std::vector<LineBox>& lines, const std::vector<int>& idxs,
                                      std::map<int, std::pair<float, float>>& col_bounds) {
    if (idxs.empty()) return {};
    if (idxs.size() == 1) {
        col_bounds[idxs[0]] = {lines[idxs[0]].x0, lines[idxs[0]].x1};
        return idxs;
    }

    float px0 = lines[idxs[0]].x0, px1 = lines[idxs[0]].x1;
    std::vector<float> hs;
    hs.reserve(idxs.size());
    for (int i : idxs) {
        px0 = std::min(px0, lines[i].x0);
        px1 = std::max(px1, lines[i].x1);
        hs.push_back(lines[i].h());
    }
    const float med_h = std::max(4.f, median_val(hs));
    const float page_w = std::max(1.f, px1 - px0);

    // Sort top-to-bottom first
    std::vector<int> by_y = idxs;
    std::sort(by_y.begin(), by_y.end(), [&](int a, int b) {
        if (std::abs(lines[a].cy() - lines[b].cy()) > 0.45f * med_h)
            return lines[a].cy() < lines[b].cy();
        return lines[a].x0 < lines[b].x0;
    });

    // Identify true full-width / center-spanning lines that have no side-by-side sibling at the same y
    const float mid_lo = px0 + 0.40f * page_w;
    const float mid_hi = px0 + 0.60f * page_w;
    std::vector<bool> is_span(by_y.size(), false);
    for (size_t k = 0; k < by_y.size(); ++k) {
        const auto& lk = lines[by_y[k]];
        if (lk.w() <= 0.54f * page_w || lk.x0 > mid_lo || lk.x1 < mid_hi) continue;
        bool has_sibling = false;
        for (size_t j = 0; j < by_y.size(); ++j) {
            if (j == k) continue;
            const auto& lj = lines[by_y[j]];
            const float y_ov = std::min(lk.y1, lj.y1) - std::max(lk.y0, lj.y0);
            if (y_ov > 0.30f * std::min(lk.h(), lj.h()) &&
                (lj.x1 <= lk.x0 + 4.f || lj.x0 >= lk.x1 - 4.f)) {
                has_sibling = true;
                break;
            }
        }
        if (!has_sibling) is_span[k] = true;
    }

    // Absorb narrow final/continuation lines directly below a spanning line (e.g. last short line of Abstract/Title)
    for (size_t k = 1; k < by_y.size(); ++k) {
        if (is_span[k] || !is_span[k - 1]) continue;
        const auto& prev = lines[by_y[k - 1]];
        const auto& cur = lines[by_y[k]];
        const float vgap = cur.y0 - prev.y1;
        if (vgap >= -0.3f * med_h && vgap <= 1.5f * med_h && cur.w() <= 0.60f * page_w) {
            bool has_sibling = false;
            for (size_t j = 0; j < by_y.size(); ++j) {
                if (j == k) continue;
                const auto& lj = lines[by_y[j]];
                if (std::abs(lj.cy() - cur.cy()) <= 0.60f * med_h &&
                    (lj.x1 <= cur.x0 + 4.f || lj.x0 >= cur.x1 - 4.f)) {
                    has_sibling = true;
                    break;
                }
            }
            if (!has_sibling && (std::abs(cur.x0 - prev.x0) <= 2.0f * med_h || cur.cx() > mid_lo)) {
                is_span[k] = true;
            }
        }
    }

    // Group contiguous Spanning vs Non-Spanning bands and resolve each band independently
    std::vector<int> result;
    size_t k = 0;
    while (k < by_y.size()) {
        bool sp_mode = is_span[k];
        std::vector<int> band;
        while (k < by_y.size() && is_span[k] == sp_mode) {
            band.push_back(by_y[k]);
            ++k;
        }
        if (sp_mode) {
            for (int i : band) {
                col_bounds[i] = {px0, px1};
                result.push_back(i);
            }
        } else {
            auto ord = order_band_columns(lines, band, px0, px1, med_h, col_bounds);
            result.insert(result.end(), ord.begin(), ord.end());
        }
    }
    return result;
}

// Link a small auxiliary group (e.g. captions or footnotes) on one page into nearby multi-line clusters.
void link_aux_group(const std::vector<LineBox>& lines, const std::vector<int>& idxs,
                    std::vector<FlowLink>& out) {
    if (idxs.size() < 2) return;
    std::vector<int> ord = idxs;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (std::abs(lines[a].y0 - lines[b].y0) > 4.f) return lines[a].y0 < lines[b].y0;
        return lines[a].x0 < lines[b].x0;
    });
    // Greedily link line a to the closest line b directly below it with horizontal overlap
    std::vector<bool> has_pred(ord.size(), false);
    for (size_t i = 0; i < ord.size(); ++i) {
        const auto& a = lines[ord[i]];
        int best_j = -1;
        float best_dy = 1e9f;
        for (size_t j = 0; j < ord.size(); ++j) {
            if (i == j || has_pred[j]) continue;
            const auto& b = lines[ord[j]];
            const float dy = b.y0 - a.y1;
            const float x_ov = std::min(a.x1, b.x1) - std::max(a.x0, b.x0);
            if (dy >= -0.3f * a.h() && dy < 1.3f * a.h() && x_ov > 0.f && dy < best_dy) {
                best_dy = dy;
                best_j = static_cast<int>(j);
            }
        }
        if (best_j >= 0) {
            has_pred[best_j] = true;
            out.push_back({a.id, lines[ord[best_j]].id, "same"});
        }
    }
}

}  // namespace

std::vector<FlowLink> xy_cut_order(const std::vector<LineBox>& doc_lines) {
    // Group by page_idx
    std::map<int, std::vector<int>> pages;
    for (size_t i = 0; i < doc_lines.size(); ++i) pages[doc_lines[i].page_idx].push_back(static_cast<int>(i));

    std::vector<int> all_ord;
    for (auto& [pidx, idxs] : pages) {
        std::vector<float> hs;
        for (int i : idxs) hs.push_back(doc_lines[i].h());
        const float mh = std::max(8.f, median_val(hs));
        xy_cut_rec(doc_lines, idxs, all_ord, 1.5f * mh, 2.5f * mh);
    }

    std::vector<FlowLink> links;
    for (size_t i = 0; i + 1 < all_ord.size(); ++i) {
        const auto& a = doc_lines[all_ord[i]];
        const auto& b = doc_lines[all_ord[i + 1]];
        const bool same_col = a.page_idx == b.page_idx &&
                              (std::min(a.x1, b.x1) - std::max(a.x0, b.x0)) > 0.f &&
                              b.y0 > a.y0 && (b.y0 - a.y1) < 0.8f * a.h();
        links.push_back({a.id, b.id, same_col ? "same" : "next"});
    }
    return links;
}

std::vector<FlowLink> flow_link_order(const std::vector<LineBox>& doc_lines) {
    // Deskew each page's coordinates by its median line skew angle so rotated scans have clean vertical gutters.
    std::vector<LineBox> deskewed = doc_lines;
    {
        std::map<int, std::vector<float>> page_angles;
        for (const auto& b : doc_lines) page_angles[b.page_idx].push_back(b.angle);
        std::map<int, float> med_ang;
        for (auto& [p, v] : page_angles) med_ang[p] = median_val(v);
        for (auto& b : deskewed) {
            const float th = med_ang[b.page_idx];
            if (std::abs(th) < 1e-4f) continue;
            const float cs = std::cos(-th), sn = std::sin(-th);
            const float cx = b.cx(), cy = b.cy();
            const float nx = cx * cs - cy * sn;
            const float ny = cx * sn + cy * cs;
            // Approximate unrotated width/height from bounding box + angle
            const float hw = 0.5f * std::max(4.f, (b.w() * std::abs(cs) - b.h() * std::abs(sn)) / std::max(0.5f, cs * cs - sn * sn));
            const float hh = 0.5f * std::max(4.f, (b.h() * std::abs(cs) - b.w() * std::abs(sn)) / std::max(0.5f, cs * cs - sn * sn));
            b.x0 = nx - hw; b.x1 = nx + hw;
            b.y0 = ny - hh; b.y1 = ny + hh;
        }
    }

    // Group by page_idx and separate flows
    std::map<int, std::vector<int>> main_pages, cap_pages, fn_pages;
    for (size_t i = 0; i < deskewed.size(); ++i) {
        const auto& r = deskewed[i].role;
        if (r == "text" || r == "heading") main_pages[deskewed[i].page_idx].push_back(static_cast<int>(i));
        else if (r == "caption") cap_pages[deskewed[i].page_idx].push_back(static_cast<int>(i));
        else if (r == "footnote") fn_pages[deskewed[i].page_idx].push_back(static_cast<int>(i));
        // header & pagenum are page furniture: excluded from main reading flow
    }

    std::vector<FlowLink> links;
    std::vector<int> doc_main;
    std::map<int, std::pair<float, float>> col_bounds;

    for (auto& [pidx, idxs] : main_pages) {
        auto ord = order_page_main_flow(deskewed, idxs, col_bounds);
        doc_main.insert(doc_main.end(), ord.begin(), ord.end());
    }

    // Estimate median vertical line pitch (dy) and median line height across main flow
    std::vector<float> dys, hs;
    for (size_t i = 0; i < doc_main.size(); ++i) hs.push_back(deskewed[doc_main[i]].h());
    for (size_t i = 0; i + 1 < doc_main.size(); ++i) {
        const auto& a = deskewed[doc_main[i]];
        const auto& b = deskewed[doc_main[i + 1]];
        if (a.page_idx == b.page_idx && a.role == "text" && b.role == "text") {
            const float dy = b.y0 - a.y0;
            if (dy > 0.5f * a.h() && dy < 3.0f * a.h()) dys.push_back(dy);
        }
    }
    const float med_h = std::max(8.f, median_val(hs));
    const float med_dy = dys.empty() ? (1.4f * med_h) : median_val(dys);

    // Classify consecutive main-flow links as "same" vs "next"
    for (size_t i = 0; i + 1 < doc_main.size(); ++i) {
        const int ia = doc_main[i], ib = doc_main[i + 1];
        const auto& a = deskewed[ia];
        const auto& b = deskewed[ib];
        const auto [ax0, ax1] = col_bounds[ia];
        const auto [bx0, bx1] = col_bounds[ib];
        const float aw = std::max(1.f, ax1 - ax0);

        bool is_same = true;
        if (a.role == "heading" || b.role == "heading") {
            is_same = false;
        } else {
            const bool same_col = (a.page_idx == b.page_idx) && (std::abs(ax0 - bx0) < 2.0f * med_h) &&
                                  (b.y0 > a.y0);
            const bool b_indented = (b.x0 - bx0) > 0.65f * med_h;
            const bool a_short = (ax1 - a.x1) > 0.25f * aw;
            if (same_col) {
                const float dy = b.y0 - a.y0;
                if (dy > 1.24f * med_dy) is_same = false;
                else if (b_indented) is_same = false;
                else if (a_short && (std::abs(a.x0 - b.x0) < 0.8f * med_h)) is_same = false;
            } else {
                // Cross-column or cross-page continuation
                if (b_indented || a_short) is_same = false;
            }
        }
        links.push_back({a.id, b.id, is_same ? "same" : "next"});
    }

    // Link multi-line captions and footnotes internally
    for (auto& [pidx, idxs] : cap_pages) link_aux_group(deskewed, idxs, links);
    for (auto& [pidx, idxs] : fn_pages) link_aux_group(deskewed, idxs, links);

    return links;
}

}  // namespace binnocr
