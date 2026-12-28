// Tables on born-digital pages, rebuilt from words and ruling lines: ruled grids, booktabs-style tables and,
// given a region, tables that are aligned by white space only.
#pragma once
#include <string>
#include <vector>

#include "emit/ir.h"

namespace binnocr {

struct TWord { float x0, y0, x1, y1; std::string text; };
struct TRule { float x0, y0, x1, y1; };

struct BuiltTable {
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    std::vector<float> cuts;  // column borders, left to right
    bool drawn = false;       // framed by at least three wide rules
    DocBlock block;  // role "table"; table_rows (plain grid) and table_cells (with spans)
    std::vector<float> row_y;  // middle of the first text line of every row
};

// A sentence cut into one word per cell: real cells do not consist of "of" or "the" alone.
bool sentence_cells(const std::vector<std::vector<std::string>>& rows);

// Last repairs on any table: a currency sign that sticks to the cell on its left, and columns that hold nothing but
// stray words of a group heading.
void tidy_table(DocBlock& table);

// Text blocks side by side: most cells go on with the sentence of the cell above.
bool flowing_cells(const std::vector<std::vector<std::string>>& rows);

// Columns of running text rather than table cells?
bool prose_like(const std::vector<std::vector<std::string>>& rows);

// Finds table regions from ruling lines and builds them.
std::vector<BuiltTable> build_ruled_tables(const std::vector<TWord>& words, const std::vector<TRule>& rules,
                                           float page_w, float page_h);

// Finds tables that are aligned by white space only, outside the already `taken` ones.
std::vector<BuiltTable> build_aligned_tables(const std::vector<TWord>& words, const std::vector<TRule>& rules, float page_w,
                                             const std::vector<BuiltTable>& taken);

// Enough signs of a table (numbers, full rows, lines) and few of a card or running text: 1 or more. For tables without a frame.
bool ruled_grid(const BuiltTable& t, const std::vector<TWord>& words, const std::vector<TRule>& rules);  // columns ruled from top to bottom
int table_evidence(const BuiltTable& t, const std::vector<TWord>& words, const std::vector<TRule>& rules, bool ruled);

// Takes tables apart that were read as one: the same heading comes again beside or below the first one, over its own label column.
// A table stays whole unless every part is a table of its own.
void part_tables(std::vector<BuiltTable>& tables, const std::vector<TWord>& words, const std::vector<TRule>& rules);

// One table that was cut from top to bottom: the rows of both parts line up and the right part has no names of its own.
void join_beside(std::vector<BuiltTable>& tables, const std::vector<TWord>& words, const std::vector<TRule>& rules);

// One table that was cut from left to right, by a line, a gap or the name of a section: pieces of the same width close below each
// other, whose columns line up and of which the lower one has no heading of its own.
void join_below(std::vector<BuiltTable>& tables, const std::vector<TWord>& words);

// Takes in the headings that stand above a table: names of the columns, also over several lines, and names of groups of columns.
// scan: the words were read from pixels, line by line, and their places within a line are estimates.
void add_headings(std::vector<BuiltTable>& tables, const std::vector<TWord>& words, const std::vector<TRule>& rules, bool scan = false);

// Builds one table from the words inside a known region. Returns false when no grid of >= 2x2 emerges.
bool build_table_region(const std::vector<TWord>& words, const std::vector<TRule>& rules,
                        float x0, float y0, float x1, float y1, BuiltTable& out);

}  // namespace binnocr
