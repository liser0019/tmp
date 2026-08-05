/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include "acc_offload_lru_compact_simt.h"

#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510))
#include "acc_offload_lru_compact.h"
#endif

extern "C" __global__ __aicore__ void OffloadLruCompactSimtOps(
    GM_ADDR reqIds, GM_ADDR lastReqIds, GM_ADDR topkIndices, GM_ADDR stablePrefixLens,
    GM_ADDR slotToToken, GM_ADDR lruSlots, GM_ADDR currentSlots, GM_ADDR missCount,
    GM_ADDR missTokens, GM_ADDR missSlots, GM_ADDR tokenMarkWorkspace,
    GM_ADDR tokenPositionWorkspace, GM_ADDR epochs, int64_t numReqs, int64_t topk,
    int64_t capacity, int64_t maxToken, int32_t strictSemantics)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AccOffloadLruCompactSimt::LruResidentCompactSimtKernel op;
#else
    // The side-by-side symbol remains usable in non-A5 packages, but only the
    // dav-c310 build enters the SIMT implementation.
    LruResidentCompactKernel op;
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    op.Init(reqIds, lastReqIds, topkIndices, stablePrefixLens, slotToToken, lruSlots,
            currentSlots, missCount, missTokens, missSlots, tokenMarkWorkspace,
            tokenPositionWorkspace, epochs, numReqs, topk, capacity, maxToken,
            strictSemantics);
#else
    (void)strictSemantics;
    op.Init(reqIds, lastReqIds, topkIndices, stablePrefixLens, slotToToken, lruSlots,
            currentSlots, missCount, missTokens, missSlots, tokenMarkWorkspace,
            tokenPositionWorkspace, epochs, numReqs, topk, capacity, maxToken);
#endif
    op.Process();
}

namespace {
void LaunchLruCompactSimt(
    uint64_t reqIds, uint64_t lastReqIds, uint64_t topkIndices,
    uint64_t stablePrefixLens, uint64_t slotToToken, uint64_t lruSlots,
    uint64_t currentSlots, uint64_t missCount, uint64_t missTokens,
    uint64_t missSlots, uint64_t tokenMarkWorkspace,
    uint64_t tokenPositionWorkspace, uint64_t epochs, int64_t numReqs,
    int64_t topk, int64_t capacity, int64_t maxToken, int32_t strictSemantics,
    void *stream)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    constexpr uint32_t blockDim = AccOffloadLruCompactSimt::LRU_COMPACT_SIMT_BLOCK_DIM;
#else
    constexpr uint32_t blockDim = LRU_COMPACT_BLOCK_DIM;
#endif
    OffloadLruCompactSimtOps<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(reqIds), reinterpret_cast<GM_ADDR>(lastReqIds),
        reinterpret_cast<GM_ADDR>(topkIndices), reinterpret_cast<GM_ADDR>(stablePrefixLens),
        reinterpret_cast<GM_ADDR>(slotToToken), reinterpret_cast<GM_ADDR>(lruSlots),
        reinterpret_cast<GM_ADDR>(currentSlots), reinterpret_cast<GM_ADDR>(missCount),
        reinterpret_cast<GM_ADDR>(missTokens), reinterpret_cast<GM_ADDR>(missSlots),
        reinterpret_cast<GM_ADDR>(tokenMarkWorkspace),
        reinterpret_cast<GM_ADDR>(tokenPositionWorkspace), reinterpret_cast<GM_ADDR>(epochs),
        numReqs, topk, capacity, maxToken, strictSemantics);
}
} // namespace

extern "C" void OffloadOpsLruCompactSimt(
    uint64_t reqIds, uint64_t lastReqIds, uint64_t topkIndices,
    uint64_t stablePrefixLens, uint64_t slotToToken, uint64_t lruSlots,
    uint64_t currentSlots, uint64_t missCount, uint64_t missTokens,
    uint64_t missSlots, uint64_t tokenMarkWorkspace,
    uint64_t tokenPositionWorkspace, uint64_t epochs, int64_t numReqs,
    int64_t topk, int64_t capacity, int64_t maxToken, void *stream)
{
    LaunchLruCompactSimt(reqIds, lastReqIds, topkIndices, stablePrefixLens,
        slotToToken, lruSlots, currentSlots, missCount, missTokens, missSlots,
        tokenMarkWorkspace, tokenPositionWorkspace, epochs, numReqs, topk,
        capacity, maxToken, 0, stream);
}

extern "C" void OffloadOpsLruCompactSimtStrict(
    uint64_t reqIds, uint64_t lastReqIds, uint64_t topkIndices,
    uint64_t stablePrefixLens, uint64_t slotToToken, uint64_t lruSlots,
    uint64_t currentSlots, uint64_t missCount, uint64_t missTokens,
    uint64_t missSlots, uint64_t tokenMarkWorkspace,
    uint64_t tokenPositionWorkspace, uint64_t epochs, int64_t numReqs,
    int64_t topk, int64_t capacity, int64_t maxToken, void *stream)
{
    LaunchLruCompactSimt(reqIds, lastReqIds, topkIndices, stablePrefixLens,
        slotToToken, lruSlots, currentSlots, missCount, missTokens, missSlots,
        tokenMarkWorkspace, tokenPositionWorkspace, epochs, numReqs, topk,
        capacity, maxToken, 1, stream);
}
