// Compile from the repository root with g++ -std=c++17 -O2 -I. <this file>.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#include "fla/ops/ascendc/gdn/chunk_gdn_fwd/chunk_fwd_h/op_host/chunk_fwd_h_tiling_processor.h"

namespace {
using namespace optiling;

// Independent reference. Split an expanded list of head pairs into exactly
// 'cores' nonempty contiguous ranges by enumerating the last cut.
int64_t OptimalPeak(const std::vector<int64_t> &prefix, int cores)
{
    std::vector<int64_t> dp(prefix.size(), INT64_MAX);
    dp[0] = 0;
    for (int k = 1; k <= cores; ++k) {
        for (int end = static_cast<int>(prefix.size()) - 1; end >= k; --end) {
            int64_t cost = INT64_MAX;
            for (int start = k - 1; start < end; ++start) {
                cost = std::min(cost, std::max(dp[start], prefix[end] - prefix[start]));
            }
            dp[end] = cost;
        }
    }
    return dp.back();
}

bool Check(int heads, int cores, const std::vector<int64_t> &chunks, bool initial, bool store = false)
{
    const int n = static_cast<int>(chunks.size());
    ChunkFwdHTilingContext ctx{};
    ctx.aicCoreNum = cores;
    ctx.kNumHead = ctx.vNumHead = heads;
    ctx.kHeadDim = ctx.vHeadDim = 128;
    ctx.hasCuSeqlens = true;
    ctx.shapeBatchDim = 1;
    ctx.cuSeqlensDim0 = n + 1;
    ctx.chunkSize = 64;
    ctx.useInitialState = initial;
    ctx.storeFinalState = store;
    ctx.seqlen = 64 * std::accumulate(chunks.begin(), chunks.end(), int64_t{0});
    ChunkFwdHPlainTilingData data{};
    uint32_t blocks = 0;
    size_t workspace = 0;
    ChunkFwdHTilingProcessor(ctx).Process(data, blocks, workspace);
    assert(data.coreBoundCount == 0);
    ChunkFwdHPlainTilingData saved{};
    std::memcpy(&saved, &data, sizeof(data));
    assert(!ShouldBalanceKda3510(ctx, nullptr, n));
    assert(!ShouldBalanceKda3510(ctx, chunks.data(), n - 1));
    const bool use = ShouldBalanceKda3510(ctx, chunks.data(), n);
    if (use) {
        KdaCompactBounds(ctx, chunks.data(), n, blocks, data);
    }
    const auto limits = std::minmax_element(chunks.begin(), chunks.end());
    const bool eligible = !store && !(heads % 2) && heads * n >= 2 * cores &&
                          heads * n <= 65536 && *limits.first != *limits.second;
    assert(use == eligible);
    if (!eligible) {
        assert(std::memcmp(&data, &saved, sizeof(data)) == 0);
        return false;
    }
    // Keep the default cut when aligning pairs would erase the gain.
    const int width = (heads * n + cores - 1) / cores;
    const int active = (heads * n + width - 1) / width;
    assert(blocks == static_cast<uint32_t>(active));
    int64_t uniform = 0;
    for (int begin = 0; begin < heads * n; begin += width) {
        int64_t load = 0;
        for (int i = begin; i < std::min(begin + width, heads * n); ++i) {
            load += chunks[i / heads];
        }
        uniform = std::max(uniform, load);
    }
    std::vector<int64_t> prefix{0};
    for (int i = 0; i < heads * n; i += 2) {
        prefix.push_back(prefix.back() + 2 * chunks[i / heads]);
    }
    const int64_t optimal = OptimalPeak(prefix, active);
    if (optimal >= uniform) {
        assert(std::memcmp(&data, &saved, sizeof(data)) == 0);
        return false;
    }
    assert(data.coreBoundCount == active);
    int prev = 0;
    int64_t peak = 0;
    for (int i = 0; i < active; ++i) {
        const int end = data.coreTaskBounds[i];
        assert(prev < end && end <= n * heads && end % 2 == 0);
        peak = std::max(peak, prefix[end / 2] - prefix[prev / 2]);
        prev = end;
        saved.coreTaskBounds[i] = end;
    }
    assert(prev == n * heads && peak == optimal);
    saved.coreBoundCount = active;
    assert(std::memcmp(&data, &saved, sizeof(data)) == 0);
    return true;
}
}  // namespace

int main()
{
    assert(!Check(12, 32, std::vector<int64_t>(48, 4), true));
    assert(!Check(12, 32, {1, 4, 6, 1, 1, 80}, false, true));
    assert(!Check(3, 8, {1, 2, 3, 4, 5, 6}, false));
    assert(!Check(12, 32, {1, 64}, false));
    assert(Check(12, 32, {1, 1, 1, 1, 1, 1, 1, 200}, false));
    std::mt19937 rng(25);
    unsigned active = 0;
    for (int i = 0; i < 1024; ++i) {
        std::vector<int64_t> counts(2 + rng() % 16);
        for (auto &c : counts) {
            c = 1 + rng() % 256;
        }
        const int heads = 2 + 2 * (rng() % 6);
        const int cores = 2 + rng() % 31;
        active += Check(heads, cores, counts, (i % 2) != 0);
    }
    assert(active > 0 && active < 1024);
    std::cout << "OK: " << active << " active partitions in 1024 randomized cases\n";
}
