// SPDX-License-Identifier: Apache-2.0
#include "restoration_tiles.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace rad::gen {
namespace {

constexpr int channels = 3;

std::vector<int> positions(int length, int size) {
    const int end = std::max(0, length - size);
    const int stride = std::max(1, static_cast<int>(3LL * size / 4));
    std::vector<int> result;
    for (int p = 0; p < end; p += std::min(stride, end - p))
        result.push_back(p);
    result.push_back(end);
    return result;
}

int scaled_side(int side, int factor) {
    if ((factor != 1 && factor != 2 && factor != 4) || side <= 0 ||
        side > std::numeric_limits<int>::max() / factor)
        throw std::invalid_argument("invalid restoration geometry");
    return side * factor;
}

float cubic_inner(float x) {
    constexpr float a = -0.75f;
    return ((a + 2) * x - (a + 3)) * x * x + 1;
}

float cubic_outer(float x) {
    constexpr float a = -0.75f;
    return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
}

float window_weight(const std::vector<float>& window, int p, bool first, bool last) {
    return (p < static_cast<int>(window.size()) / 2 ? first : last) ? 1.0f : window[p];
}

} // namespace

size_t RestorationTiles::count(int source_width, int source_height, int factor, int tile_side) {
    return positions(source_width, tile_side / factor).size() *
           positions(source_height, tile_side / factor).size();
}

RestorationTiles::RestorationTiles(int source_width, int source_height, int factor, int tile_side)
    : source_width_(source_width), source_height_(source_height), factor_(factor), side_(tile_side),
      width_(scaled_side(source_width, factor)), height_(scaled_side(source_height, factor)) {
    if (side_ <= 0 || side_ % factor_)
        throw std::invalid_argument("restoration tile must be divisible by the scale");
    const int input_side = side_ / factor_;
    const auto xs = positions(source_width_, input_side);
    const auto ys = positions(source_height_, input_side);
    for (size_t row = 0; row < ys.size(); ++row) {
        for (size_t col = 0; col < xs.size(); ++col) {
            tiles_.push_back({xs[col], ys[row], col == 0, col + 1 == xs.size(),
                              row == 0, row + 1 == ys.size()});
        }
    }
    window_.resize(side_);
    for (int p = 0; p < side_; ++p)
        window_[p] = 0.5f - 0.5f * std::cos(2 * std::numbers::pi_v<float> * p / side_);

    if (factor_ > 1) {
        cubic_.resize(side_);
        for (int p = 0; p < side_; ++p) {
            const float src = (p + 0.5f) / factor_ - 0.5f;
            const int base = static_cast<int>(std::floor(src));
            const float frac = src - base;
            cubic_[p].weight = {cubic_outer(frac + 1), cubic_inner(frac),
                                cubic_inner(1 - frac), cubic_outer(2 - frac)};
            for (int tap = 0; tap < 4; ++tap)
                cubic_[p].offset[tap] = std::clamp(base + tap - 1, 0, input_side - 1);
        }
    }
    const auto pixels = static_cast<size_t>(width_) * height_;
    sum_.resize(pixels * channels);
    weights_.resize(pixels);
}

std::vector<float> RestorationTiles::prepare(std::span<const uint8_t> source, size_t index) const {
    if (source.size() != static_cast<size_t>(source_width_) * source_height_ * channels)
        throw std::invalid_argument("restoration source size does not match its geometry");
    const Tile& tile = tiles_.at(index);
    const auto input = [&](int x, int y, int c) {
        x = std::min(x + tile.x, source_width_ - 1);
        y = std::min(y + tile.y, source_height_ - 1);
        return static_cast<float>(source[(static_cast<size_t>(y) * source_width_ + x) * channels + c]) / 255.0f;
    };
    std::vector<float> prepared(static_cast<size_t>(side_) * side_ * channels);
    if (factor_ == 1) {
        for (int y = 0; y < side_; ++y)
            for (int x = 0; x < side_; ++x)
                for (int c = 0; c < channels; ++c)
                    prepared[(static_cast<size_t>(y) * side_ + x) * channels + c] = input(x, y, c);
        return prepared;
    }

    const int source_rows = side_ / factor_;
    std::vector<float> horizontal(static_cast<size_t>(source_rows) * side_ * channels);
    for (int y = 0; y < source_rows; ++y) {
        for (int x = 0; x < side_; ++x) {
            const auto& k = cubic_[x];
            for (int c = 0; c < channels; ++c) {
                float v = 0;
                for (int tap = 0; tap < 4; ++tap)
                    v += input(k.offset[tap], y, c) * k.weight[tap];
                horizontal[(static_cast<size_t>(y) * side_ + x) * channels + c] = v;
            }
        }
    }
    for (int y = 0; y < side_; ++y) {
        const auto& k = cubic_[y];
        for (int x = 0; x < side_; ++x) {
            for (int c = 0; c < channels; ++c) {
                float v = 0;
                for (int tap = 0; tap < 4; ++tap)
                    v += horizontal[(static_cast<size_t>(k.offset[tap]) * side_ + x) * channels + c] * k.weight[tap];
                prepared[(static_cast<size_t>(y) * side_ + x) * channels + c] = std::clamp(v, 0.0f, 1.0f);
            }
        }
    }
    return prepared;
}

void RestorationTiles::blend(std::span<const float> decoded) {
    if (decoded.size() != static_cast<size_t>(side_) * side_ * channels)
        throw std::invalid_argument("restoration tile size does not match its geometry");
    const Tile& tile = tiles_.at(next_tile_);
    const int x0 = tile.x * factor_, y0 = tile.y * factor_;
    const int rows = std::min(side_, height_ - y0), cols = std::min(side_, width_ - x0);
    for (int y = 0; y < rows; ++y) {
        const float wy = window_weight(window_, y, tile.top, tile.bottom);
        for (int x = 0; x < cols; ++x) {
            const float w = wy * window_weight(window_, x, tile.left, tile.right);
            const size_t dst = static_cast<size_t>(y0 + y) * width_ + x0 + x;
            const size_t src = static_cast<size_t>(y) * side_ + x;
            weights_[dst] += w;
            for (int c = 0; c < channels; ++c)
                sum_[dst * channels + c] += w * decoded[src * channels + c];
        }
    }
    ++next_tile_;
}

std::vector<float> RestorationTiles::finish() && {
    if (next_tile_ != tiles_.size())
        throw std::logic_error("restoration tiles are incomplete");
    for (size_t i = 0; i < weights_.size(); ++i) {
        const float w = std::max(weights_[i], 1e-6f);
        for (int c = 0; c < channels; ++c)
            sum_[i * channels + c] /= w;
    }
    return std::move(sum_);
}

} // namespace rad::gen
