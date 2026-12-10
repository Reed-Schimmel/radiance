// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rad::gen {

class RestorationTiles {
public:
    RestorationTiles(int source_width, int source_height, int factor, int tile_side = 1024);
    /* The tiles a picture takes, without allocating its sums. */
    static size_t count(int source_width, int source_height, int factor, int tile_side);

    int width() const { return width_; }
    int height() const { return height_; }
    size_t tile_count() const { return tiles_.size(); }

    // RGB, interleaved. The VAE input and the decoded tiles use [0, 1] before stitching.
    std::vector<float> prepare(std::span<const uint8_t> source, size_t tile) const;
    void blend(std::span<const float> decoded);
    std::vector<float> finish() &&;

private:
    struct Tile {
        int x, y;
        bool left, right, top, bottom;
    };
    struct Cubic {
        std::array<int, 4> offset;
        std::array<float, 4> weight;
    };

    int source_width_, source_height_, factor_, side_, width_, height_;
    std::vector<Tile> tiles_;
    std::vector<Cubic> cubic_;
    std::vector<float> window_, sum_, weights_;
    size_t next_tile_ = 0;
};

} // namespace rad::gen
