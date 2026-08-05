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
#ifndef ACC_OFFLOAD_LRU_RESIDENT_ADDRS_SIMT_H
#define ACC_OFFLOAD_LRU_RESIDENT_ADDRS_SIMT_H

#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

namespace AccOffloadLruResidentAddrsSimt {

constexpr uint32_t LRU_ADDRS_SIMT_BLOCK_DIM = 8;
constexpr uint32_t LRU_ADDRS_SIMT_MAX_THREADS = 2048;
constexpr uint32_t LRU_ADDRS_SIMT_ALIGN = 32;

// Each request owns one output reqStart element. Its thread computes the
// exclusive prefix directly, avoiding atomics and an intra-VF block barrier.
// All eight AIV blocks deliberately build the same private UB prefix copy.
__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_ADDRS_SIMT_MAX_THREADS) inline void BuildExclusivePrefix(
    __local_mem__ const int32_t *missCount, __local_mem__ int64_t *reqStart,
    __local_mem__ int64_t *totalMisses, int64_t numReqs, int64_t topk)
{
    for (int64_t req = static_cast<int64_t>(Simt::GetThreadIdx()); req < numReqs;
         req += static_cast<int64_t>(Simt::GetThreadNum())) {
        int64_t prefix = 0;
        for (int64_t prev = 0; prev < req; ++prev) {
            int64_t count = static_cast<int64_t>(missCount[prev]);
            if (count < 0) {
                count = 0;
            } else if (count > topk) {
                count = topk;
            }
            prefix += count;
        }
        reqStart[req] = prefix;
    }

    if (Simt::GetThreadIdx() == 0) {
        int64_t total = 0;
        for (int64_t req = 0; req < numReqs; ++req) {
            int64_t count = static_cast<int64_t>(missCount[req]);
            if (count < 0) {
                count = 0;
            } else if (count > topk) {
                count = topk;
            }
            total += count;
        }
        totalMisses[0] = total;
    }
}

// Emits K and V descriptors into separate contiguous regions. Invalid entries
// are intentionally skipped without initializing their descriptor positions,
// preserving the existing operator's hole behavior.
__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_ADDRS_SIMT_MAX_THREADS) inline void EmitDescriptors(
    __local_mem__ const int32_t *missCount, __local_mem__ const int64_t *reqStart,
    __gm__ const int32_t *missTokens, __gm__ const int32_t *missSlots,
    __gm__ const int32_t *blockTable, __gm__ int64_t *gvasBuffer,
    __gm__ int64_t *addrBuffer, __gm__ int32_t *sizeBuffer,
    int64_t totalMisses, int32_t blockSize, int32_t tokenSizeBytesK,
    int32_t tokenSizeBytesV, int64_t gvasKBase, int64_t gvasVBase,
    int64_t addrKBase, int64_t addrVBase, int32_t residentCapacity,
    int64_t numReqs, int64_t topk, int64_t maxNumBlocks,
    int32_t outerBlockIdx, int32_t outerBlockNum, int32_t strictSemantics)
{
    if (blockSize <= 0 || residentCapacity < 0 || maxNumBlocks < 0) {
        return;
    }

    for (int64_t req = outerBlockIdx; req < numReqs; req += outerBlockNum) {
        int64_t count = static_cast<int64_t>(missCount[req]);
        if (strictSemantics != 0) {
            if (count < 0) {
                count = 0;
            } else if (count > topk) {
                count = topk;
            }
        } else if (count <= 0) {
            // Compatibility mode mirrors the scalar emission loop: positive
            // miss_count is consumed without a second clamp. Its documented
            // caller precondition remains miss_count <= topk.
            continue;
        }
        int64_t start = reqStart[req];
        for (int64_t idx = static_cast<int64_t>(Simt::GetThreadIdx()); idx < count;
             idx += static_cast<int64_t>(Simt::GetThreadNum())) {
            int32_t token = missTokens[req * topk + idx];
            int32_t slot = missSlots[req * topk + idx];
            if (token < 0 || slot < 0 || slot >= residentCapacity) {
                continue;
            }

            // NEEDS_SERVER_CONFIRMATION: CANN 9.1 dav-c310 must accept runtime
            // integer division/modulo inside a SIMT VF. Simt::UintDiv cannot be
            // used safely without the required host/tiling magic parameters.
            int64_t blockId = static_cast<int64_t>(token) / blockSize;
            if (blockId < 0 || blockId >= maxNumBlocks) {
                continue;
            }
            int64_t offsetInBlock = static_cast<int64_t>(token) % blockSize;
            int64_t blockIndex = static_cast<int64_t>(blockTable[req * maxNumBlocks + blockId]);
            int64_t blockBytesK = static_cast<int64_t>(blockSize) * tokenSizeBytesK;
            int64_t blockBytesV = static_cast<int64_t>(blockSize) * tokenSizeBytesV;
            int64_t gvasK = gvasKBase + blockIndex * blockBytesK + offsetInBlock * tokenSizeBytesK;
            int64_t gvasV = gvasVBase + blockIndex * blockBytesV + offsetInBlock * tokenSizeBytesV;
            int64_t residentIndex = req * static_cast<int64_t>(residentCapacity) + slot;
            int64_t addrK = addrKBase + residentIndex * tokenSizeBytesK;
            int64_t addrV = addrVBase + residentIndex * tokenSizeBytesV;

            int64_t posK = start + idx;
            int64_t posV = totalMisses + posK;
            gvasBuffer[posK] = gvasK;
            gvasBuffer[posV] = gvasV;
            addrBuffer[posK] = addrK;
            addrBuffer[posV] = addrV;
            sizeBuffer[posK] = tokenSizeBytesK;
            sizeBuffer[posV] = tokenSizeBytesV;
        }
    }
}

class ComputeLruResidentAddrsSimtKernel {
public:
    __aicore__ inline ComputeLruResidentAddrsSimtKernel() {}

    __aicore__ inline void Init(GM_ADDR missCount, GM_ADDR missTokens, GM_ADDR missSlots,
                                GM_ADDR blockTable, GM_ADDR gvasBuffer, GM_ADDR addrBuffer,
                                GM_ADDR sizeBuffer, GM_ADDR numTokensBuffer, int32_t blockSize,
                                int32_t tokenSizeBytesK, int32_t tokenSizeBytesV,
                                int64_t gvasKBase, int64_t gvasVBase, int64_t addrKBase,
                                int64_t addrVBase, int32_t residentCapacity, int64_t numReqs,
                                int64_t topk, int64_t maxNumBlocks, int32_t strictSemantics)
    {
        blockIdx_ = AscendC::GetBlockIdx();
        numReqs_ = numReqs > 0 ? numReqs : 0;
        topk_ = topk > 0 ? topk : 0;
        maxNumBlocks_ = maxNumBlocks;
        blockSize_ = blockSize;
        tokenSizeBytesK_ = tokenSizeBytesK;
        tokenSizeBytesV_ = tokenSizeBytesV;
        gvasKBase_ = gvasKBase;
        gvasVBase_ = gvasVBase;
        addrKBase_ = addrKBase;
        addrVBase_ = addrVBase;
        residentCapacity_ = residentCapacity;
        strictSemantics_ = strictSemantics != 0 ? 1 : 0;

        missCount_ = reinterpret_cast<__gm__ int32_t *>(missCount);
        missTokens_ = reinterpret_cast<__gm__ int32_t *>(missTokens);
        missSlots_ = reinterpret_cast<__gm__ int32_t *>(missSlots);
        blockTable_ = reinterpret_cast<__gm__ int32_t *>(blockTable);
        gvasBuffer_ = reinterpret_cast<__gm__ int64_t *>(gvasBuffer);
        addrBuffer_ = reinterpret_cast<__gm__ int64_t *>(addrBuffer);
        sizeBuffer_ = reinterpret_cast<__gm__ int32_t *>(sizeBuffer);
        numTokensBuffer_ = reinterpret_cast<__gm__ int32_t *>(numTokensBuffer);

        uint32_t countBytes = AlignUp(static_cast<uint32_t>(
            (numReqs_ > 0 ? numReqs_ : 1) * sizeof(int32_t)));
        uint32_t startBytes = AlignUp(static_cast<uint32_t>(
            (numReqs_ > 0 ? numReqs_ : 1) * sizeof(int64_t)));
        pipe_.InitBuffer(missCountBuf_, countBytes);
        pipe_.InitBuffer(reqStartBuf_, startBytes);
        pipe_.InitBuffer(totalMissesBuf_, LRU_ADDRS_SIMT_ALIGN);
        pipe_.InitBuffer(numTokensBuf_, LRU_ADDRS_SIMT_ALIGN);
    }

    __aicore__ inline void Process()
    {
        // Correctness prototype: only one AIV core may dirty descriptor cache
        // lines. Request-contiguous descriptor ranges are not cache-line
        // isolated, so striding requests across cores would permit two private
        // DCache instances to write different bytes of the same line.
        if (blockIdx_ != 0) {
            return;
        }

        auto missCountLocal = missCountBuf_.Get<int32_t>();
        auto reqStartLocal = reqStartBuf_.Get<int64_t>();
        auto totalLocal = totalMissesBuf_.Get<int64_t>();

        if (blockSize_ <= 0 || tokenSizeBytesK_ <= 0 || tokenSizeBytesV_ <= 0 ||
            residentCapacity_ < 0 || maxNumBlocks_ < 0) {
            StoreNumTokens(0);
            return;
        }

        if (numReqs_ > 0) {
            AscendC::GlobalTensor<int32_t> gm;
            gm.SetGlobalBuffer(missCount_, numReqs_);
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(numReqs_ * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(missCountLocal, gm, cp, pad);
            // MTE2 must complete before the prefix VF reads missCountLocal.
            AscendC::PipeBarrier<PIPE_ALL>();

            uint32_t prefixThreads = ThreadCount(numReqs_);
            Simt::VF_CALL<BuildExclusivePrefix>(Simt::Dim3{prefixThreads, 1, 1},
                reinterpret_cast<__local_mem__ const int32_t *>(missCountLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int64_t *>(reqStartLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int64_t *>(totalLocal.GetPhyAddr()),
                numReqs_, topk_);
            CompleteVf();
        } else {
            totalLocal.SetValue(0, 0);
        }

        int64_t totalMisses = totalLocal.GetValue(0);
        // The public output is int32. Valid callers must keep 2*totalMisses
        // within int32 range, matching the existing scalar contract.
        StoreNumTokens(static_cast<int32_t>(totalMisses * 2));

        int64_t workItems = topk_ > numReqs_ ? topk_ : numReqs_;
        uint32_t descriptorThreads = ThreadCount(workItems);
        if (descriptorThreads > 0 && numReqs_ > 0) {
            Simt::VF_CALL<EmitDescriptors>(Simt::Dim3{descriptorThreads, 1, 1},
                reinterpret_cast<__local_mem__ const int32_t *>(missCountLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int64_t *>(reqStartLocal.GetPhyAddr()),
                missTokens_, missSlots_, blockTable_, gvasBuffer_, addrBuffer_, sizeBuffer_,
                totalMisses, blockSize_, tokenSizeBytesK_, tokenSizeBytesV_, gvasKBase_,
                gvasVBase_, addrKBase_, addrVBase_, residentCapacity_, numReqs_, topk_,
                maxNumBlocks_, 0, 1, strictSemantics_);
            CompleteVf();
        }
        // Descriptor stores are persistent GM outputs consumed by SparseCopy.
        // Wait for the SIMT accesses, then explicitly write dirty DCache lines
        // to GM before the kernel retires.
        asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
        asc_dcci_entire_all();
    }

private:
    __aicore__ inline uint32_t AlignUp(uint32_t bytes) const
    {
        return (bytes + LRU_ADDRS_SIMT_ALIGN - 1) & ~(LRU_ADDRS_SIMT_ALIGN - 1);
    }

    __aicore__ inline uint32_t ThreadCount(int64_t workItems) const
    {
        if (workItems <= 0) {
            return 0;
        }
        return static_cast<uint32_t>(workItems < LRU_ADDRS_SIMT_MAX_THREADS ?
                                     workItems : LRU_ADDRS_SIMT_MAX_THREADS);
    }

    __aicore__ inline void CompleteVf() const
    {
        asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    }

    __aicore__ inline void StoreNumTokens(int32_t value)
    {
        auto local = numTokensBuf_.Get<int32_t>();
        local.SetValue(0, value);
        // Publish the scalar UB value before its MTE3 copy.
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer(numTokensBuffer_, 1);
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(gm, local, cp);
        // Finish num_tokens before the staging buffer or kernel can retire.
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<> missCountBuf_;
    AscendC::TBuf<> reqStartBuf_;
    AscendC::TBuf<> totalMissesBuf_;
    AscendC::TBuf<> numTokensBuf_;

    uint32_t blockIdx_ = 0;
    int64_t numReqs_ = 0;
    int64_t topk_ = 0;
    int64_t maxNumBlocks_ = 0;
    int32_t blockSize_ = 0;
    int32_t tokenSizeBytesK_ = 0;
    int32_t tokenSizeBytesV_ = 0;
    int64_t gvasKBase_ = 0;
    int64_t gvasVBase_ = 0;
    int64_t addrKBase_ = 0;
    int64_t addrVBase_ = 0;
    int32_t residentCapacity_ = 0;
    int32_t strictSemantics_ = 0;

    __gm__ int32_t *missCount_ = nullptr;
    __gm__ int32_t *missTokens_ = nullptr;
    __gm__ int32_t *missSlots_ = nullptr;
    __gm__ int32_t *blockTable_ = nullptr;
    __gm__ int64_t *gvasBuffer_ = nullptr;
    __gm__ int64_t *addrBuffer_ = nullptr;
    __gm__ int32_t *sizeBuffer_ = nullptr;
    __gm__ int32_t *numTokensBuffer_ = nullptr;
};

} // namespace AccOffloadLruResidentAddrsSimt

#endif // __NPU_ARCH__ == 3510

#endif // ACC_OFFLOAD_LRU_RESIDENT_ADDRS_SIMT_H
