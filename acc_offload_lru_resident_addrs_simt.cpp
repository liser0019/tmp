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

#include "acc_offload_lru_resident_addrs_simt.h"

#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510))
#include "acc_offload_lru_resident_addrs.h"
#endif

extern "C" __global__ __aicore__ void OffloadComputeLruResidentAddrsSimtOps(
    GM_ADDR missCount, GM_ADDR missTokens, GM_ADDR missSlots, GM_ADDR blockTable,
    GM_ADDR gvasBuffer, GM_ADDR addrBuffer, GM_ADDR sizeBuffer, GM_ADDR numTokensBuffer,
    int32_t blockSize, int32_t tokenSizeBytesK, int32_t tokenSizeBytesV,
    int64_t gvasKBase, int64_t gvasVBase, int64_t addrKBase, int64_t addrVBase,
    int32_t residentCapacity, int64_t numReqs, int64_t topk, int64_t maxNumBlocks,
    int32_t strictSemantics)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    AccOffloadLruResidentAddrsSimt::ComputeLruResidentAddrsSimtKernel op;
#else
    ComputeLruResidentAddrsKernel op;
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    op.Init(missCount, missTokens, missSlots, blockTable, gvasBuffer, addrBuffer,
            sizeBuffer, numTokensBuffer, blockSize, tokenSizeBytesK, tokenSizeBytesV,
            gvasKBase, gvasVBase, addrKBase, addrVBase, residentCapacity, numReqs,
            topk, maxNumBlocks, strictSemantics);
#else
    (void)strictSemantics;
    op.Init(missCount, missTokens, missSlots, blockTable, gvasBuffer, addrBuffer,
            sizeBuffer, numTokensBuffer, blockSize, tokenSizeBytesK, tokenSizeBytesV,
            gvasKBase, gvasVBase, addrKBase, addrVBase, residentCapacity, numReqs,
            topk, maxNumBlocks);
#endif
    op.Process();
}

namespace {
void LaunchComputeLruResidentAddrsSimt(
    uint64_t missCount, uint64_t missTokens, uint64_t missSlots,
    uint64_t blockTable, uint64_t gvasBuffer, uint64_t addrBuffer,
    uint64_t sizeBuffer, uint64_t numTokensBuffer, int32_t blockSize,
    int32_t tokenSizeBytesK, int32_t tokenSizeBytesV, int64_t gvasKBase,
    int64_t gvasVBase, int64_t addrKBase, int64_t addrVBase,
    int32_t residentCapacity, int64_t numReqs, int64_t topk,
    int64_t maxNumBlocks, int32_t strictSemantics, void *stream)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    constexpr uint32_t blockDim = AccOffloadLruResidentAddrsSimt::LRU_ADDRS_SIMT_BLOCK_DIM;
#else
    constexpr uint32_t blockDim = LRU_ADDRS_BLOCK_DIM;
#endif
    OffloadComputeLruResidentAddrsSimtOps<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(missCount), reinterpret_cast<GM_ADDR>(missTokens),
        reinterpret_cast<GM_ADDR>(missSlots), reinterpret_cast<GM_ADDR>(blockTable),
        reinterpret_cast<GM_ADDR>(gvasBuffer), reinterpret_cast<GM_ADDR>(addrBuffer),
        reinterpret_cast<GM_ADDR>(sizeBuffer), reinterpret_cast<GM_ADDR>(numTokensBuffer),
        blockSize, tokenSizeBytesK, tokenSizeBytesV, gvasKBase, gvasVBase,
        addrKBase, addrVBase, residentCapacity, numReqs, topk, maxNumBlocks,
        strictSemantics);
}
} // namespace

extern "C" void OffloadOpsComputeLruResidentAddrsSimt(
    uint64_t missCount, uint64_t missTokens, uint64_t missSlots,
    uint64_t blockTable, uint64_t gvasBuffer, uint64_t addrBuffer,
    uint64_t sizeBuffer, uint64_t numTokensBuffer, int32_t blockSize,
    int32_t tokenSizeBytesK, int32_t tokenSizeBytesV, int64_t gvasKBase,
    int64_t gvasVBase, int64_t addrKBase, int64_t addrVBase,
    int32_t residentCapacity, int64_t numReqs, int64_t topk,
    int64_t maxNumBlocks, void *stream)
{
    LaunchComputeLruResidentAddrsSimt(missCount, missTokens, missSlots,
        blockTable, gvasBuffer, addrBuffer, sizeBuffer, numTokensBuffer,
        blockSize, tokenSizeBytesK, tokenSizeBytesV, gvasKBase, gvasVBase,
        addrKBase, addrVBase, residentCapacity, numReqs, topk, maxNumBlocks,
        0, stream);
}

extern "C" void OffloadOpsComputeLruResidentAddrsSimtStrict(
    uint64_t missCount, uint64_t missTokens, uint64_t missSlots,
    uint64_t blockTable, uint64_t gvasBuffer, uint64_t addrBuffer,
    uint64_t sizeBuffer, uint64_t numTokensBuffer, int32_t blockSize,
    int32_t tokenSizeBytesK, int32_t tokenSizeBytesV, int64_t gvasKBase,
    int64_t gvasVBase, int64_t addrKBase, int64_t addrVBase,
    int32_t residentCapacity, int64_t numReqs, int64_t topk,
    int64_t maxNumBlocks, void *stream)
{
    LaunchComputeLruResidentAddrsSimt(missCount, missTokens, missSlots,
        blockTable, gvasBuffer, addrBuffer, sizeBuffer, numTokensBuffer,
        blockSize, tokenSizeBytesK, tokenSizeBytesV, gvasKBase, gvasVBase,
        addrKBase, addrVBase, residentCapacity, numReqs, topk, maxNumBlocks,
        1, stream);
}
