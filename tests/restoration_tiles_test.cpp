// SPDX-License-Identifier: Apache-2.0
#include "gen/restoration_tiles.h"
#include "rad_test.h"

#include <array>
#include <utility>
#include <vector>

using rad::gen::RestorationTiles;

TEST(bicubic_preparation_uses_replicated_edges_per_channel) {
    RestorationTiles tiles(1, 3, 2, 8);
    const std::array<uint8_t, 9> source{0, 64, 128, 128, 64, 64, 255, 64, 0};
    REQUIRE_EQ(tiles.tile_count(), 1u);
    const auto prepared = tiles.prepare(source, 0);
    REQUIRE_EQ(prepared.size(), 8u * 8 * 3);
    for (int x = 0; x < 8; ++x) {
        CHECK_EQ(prepared[3 * x], 0.0f);
        CHECK_NEAR(prepared[3 * x + 1], 64.0f / 255, 1e-6);
        CHECK_EQ(prepared[(7 * 8 + x) * 3], 1.0f);
        CHECK_EQ(prepared[(7 * 8 + x) * 3 + 2], 0.0f);
    }
}

TEST(stitching_blends_floats_across_the_join_and_crops_the_pad) {
    RestorationTiles tiles(6, 3, 1, 4);
    REQUIRE_EQ(tiles.tile_count(), 2u);
    const auto left = std::vector<float>(4 * 4 * 3, 0.2f);
    const auto right = std::vector<float>(4 * 4 * 3, 0.7f);
    tiles.blend(left);
    tiles.blend(right);
    const auto output = std::move(tiles).finish();
    REQUIRE_EQ(output.size(), 6u * 3 * 3);
    const std::array<float, 6> row{0.2f, 0.2f, 0.2f, 0.45f, 0.7f, 0.7f};
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 6; ++x)
            for (int c = 0; c < 3; ++c)
                CHECK_NEAR(output[(y * 6 + x) * 3 + c], row[x], 1e-6);
}

RAD_TEST_MAIN()
