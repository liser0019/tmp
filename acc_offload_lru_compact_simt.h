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
#ifndef ACC_OFFLOAD_LRU_COMPACT_SIMT_H
#define ACC_OFFLOAD_LRU_COMPACT_SIMT_H

#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

namespace AccOffloadLruCompactSimt {

constexpr uint32_t LRU_COMPACT_SIMT_BLOCK_DIM = 8;
constexpr uint32_t LRU_COMPACT_SIMT_MAX_THREADS = 2048;
constexpr uint32_t LRU_COMPACT_SIMT_ALIGN = 32;
constexpr int32_t LRU_COMPACT_SIMT_EPOCH_RESET_THRESHOLD = 1 << 30;
constexpr int32_t LRU_COMPACT_SIMT_INVALID = -1;

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_COMPACT_SIMT_MAX_THREADS) inline void ResetRow(
    __local_mem__ int32_t *slotToToken, __local_mem__ int32_t *lruSlots, int32_t capacity)
{
    for (int32_t idx = static_cast<int32_t>(Simt::GetThreadIdx()); idx < capacity;
         idx += static_cast<int32_t>(Simt::GetThreadNum())) {
        slotToToken[idx] = LRU_COMPACT_SIMT_INVALID;
        lruSlots[idx] = idx;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_COMPACT_SIMT_MAX_THREADS) inline void ClearMarkAndPosition(
    __gm__ int32_t *tokenMark, __gm__ int32_t *tokenPosition, int64_t maxToken)
{
    for (int64_t token = static_cast<int64_t>(Simt::GetThreadIdx()); token < maxToken;
         token += static_cast<int64_t>(Simt::GetThreadNum())) {
        tokenMark[token] = 0;
        tokenPosition[token] = 0;
    }
}

// Each top-k position is owned by one thread. A position writes tokenPosition
// only when no earlier position contains the same valid token. Consequently a
// token has exactly one writer and the first occurrence wins without atomics.
__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_COMPACT_SIMT_MAX_THREADS) inline void MarkFirstOccurrences(
    __local_mem__ const int32_t *topkIndices, __gm__ int32_t *tokenMark, __gm__ int32_t *tokenPosition,
    int32_t topk, int64_t maxToken, int32_t epoch)
{
    for (int32_t pos = static_cast<int32_t>(Simt::GetThreadIdx()); pos < topk;
         pos += static_cast<int32_t>(Simt::GetThreadNum())) {
        int32_t token = topkIndices[pos];
        if (token < 0 || static_cast<int64_t>(token) >= maxToken) {
            continue;
        }

        bool first = true;
        for (int32_t prev = 0; prev < pos; ++prev) {
            if (topkIndices[prev] == token) {
                first = false;
                break;
            }
        }
        if (first) {
            tokenMark[token] = epoch;
            tokenPosition[token] = pos;
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_COMPACT_SIMT_MAX_THREADS) inline void InvalidateSpeculativeSlots(
    __local_mem__ const int32_t *lruSlots, __local_mem__ int32_t *slotToToken,
    int32_t capacity, int64_t maxToken, int32_t stablePrefixLen)
{
    for (int32_t order = static_cast<int32_t>(Simt::GetThreadIdx()); order < capacity;
         order += static_cast<int32_t>(Simt::GetThreadNum())) {
        int32_t slot = lruSlots[order];
        if (slot < 0 || slot >= capacity) {
            continue;
        }
        int32_t token = slotToToken[slot];
        if (token >= 0 && static_cast<int64_t>(token) < maxToken && token >= stablePrefixLen) {
            slotToToken[slot] = LRU_COMPACT_SIMT_INVALID;
        }
    }
}

// Publishes resident hits at the first top-k position. Compatibility mode can
// contain the same token in multiple resident slots after a duplicate-token
// miss. The scalar loop's last LRU occurrence wins, so only that occurrence is
// allowed to write currentSlots; this removes a same-address write race.
__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_COMPACT_SIMT_MAX_THREADS) inline void ClassifyResidentSlots(
    __local_mem__ const int32_t *lruSlots, __local_mem__ const int32_t *slotToToken,
    __local_mem__ int32_t *currentSlots, __gm__ const int32_t *tokenMark,
    __gm__ const int32_t *tokenPosition, int32_t capacity, int64_t maxToken,
    int32_t epoch)
{
    for (int32_t order = static_cast<int32_t>(Simt::GetThreadIdx()); order < capacity;
         order += static_cast<int32_t>(Simt::GetThreadNum())) {
        int32_t slot = lruSlots[order];
        if (slot < 0 || slot >= capacity) {
            continue;
        }
        int32_t token = slotToToken[slot];
        bool valid = token >= 0 && static_cast<int64_t>(token) < maxToken;
        if (valid && tokenMark[token] == epoch) {
            bool lastResidentOccurrence = true;
            for (int32_t next = order + 1; next < capacity; ++next) {
                int32_t nextSlot = lruSlots[next];
                if (nextSlot >= 0 && nextSlot < capacity && slotToToken[nextSlot] == token) {
                    lastResidentOccurrence = false;
                    break;
                }
            }
            if (!lastResidentOccurrence) {
                continue;
            }
            int32_t pos = tokenPosition[token];
            if (pos >= 0) {
                currentSlots[pos] = slot;
            }
        }
    }
}

// Computes stable hit/evictable ranks directly from preceding LRU entries.
// This is an O(capacity^2) work, O(capacity / threadCount) span fallback that
// avoids an unconfirmed block-barrier API and unordered atomic append.
__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_COMPACT_SIMT_MAX_THREADS) inline void BuildStableSlotLists(
    __local_mem__ const int32_t *lruSlots, __local_mem__ const int32_t *slotToToken,
    __local_mem__ int32_t *hitSlots, __local_mem__ int32_t *evictableSlots,
    __local_mem__ int32_t *counts, __gm__ const int32_t *tokenMark,
    int32_t capacity, int64_t maxToken, int32_t epoch)
{
    for (int32_t order = static_cast<int32_t>(Simt::GetThreadIdx()); order < capacity;
         order += static_cast<int32_t>(Simt::GetThreadNum())) {
        int32_t slot = lruSlots[order];
        if (slot < 0 || slot >= capacity) {
            continue;
        }
        int32_t token = slotToToken[slot];
        bool hit = token >= 0 && static_cast<int64_t>(token) < maxToken && tokenMark[token] == epoch;
        int32_t rank = 0;
        for (int32_t prev = 0; prev < order; ++prev) {
            int32_t prevSlot = lruSlots[prev];
            if (prevSlot < 0 || prevSlot >= capacity) {
                continue;
            }
            int32_t prevToken = slotToToken[prevSlot];
            bool prevHit = prevToken >= 0 && static_cast<int64_t>(prevToken) < maxToken &&
                           tokenMark[prevToken] == epoch;
            if (prevHit == hit) {
                ++rank;
            }
        }
        if (hit) {
            hitSlots[rank] = slot;
        } else {
            evictableSlots[rank] = slot;
        }
    }

    if (Simt::GetThreadIdx() == 0) {
        int32_t hitCount = 0;
        int32_t evictableCount = 0;
        for (int32_t order = 0; order < capacity; ++order) {
            int32_t slot = lruSlots[order];
            if (slot < 0 || slot >= capacity) {
                continue;
            }
            int32_t token = slotToToken[slot];
            if (token >= 0 && static_cast<int64_t>(token) < maxToken && tokenMark[token] == epoch) {
                ++hitCount;
            } else {
                ++evictableCount;
            }
        }
        counts[0] = hitCount;
        counts[1] = evictableCount;
    }
}

// Stable miss compaction. Compat mode retains the scalar duplicate-miss rule;
// strict mode admits first occurrences only. Threads derive their exclusive
// rank from earlier predicates, so every destination has exactly one writer.
__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_COMPACT_SIMT_MAX_THREADS) inline void BuildStableMissList(
    __local_mem__ const int32_t *topkIndices, __local_mem__ const int32_t *currentSlots,
    __local_mem__ int32_t *missTokens, __local_mem__ int32_t *missPositions,
    __local_mem__ int32_t *counts, __gm__ const int32_t *tokenMark,
    __gm__ const int32_t *tokenPosition, int32_t topk, int64_t maxToken, int32_t epoch,
    int32_t strictSemantics)
{
    for (int32_t pos = static_cast<int32_t>(Simt::GetThreadIdx()); pos < topk;
         pos += static_cast<int32_t>(Simt::GetThreadNum())) {
        int32_t token = topkIndices[pos];
        bool valid = token >= 0 && static_cast<int64_t>(token) < maxToken;
        bool firstOccurrence = valid && tokenMark[token] == epoch && tokenPosition[token] == pos;
        bool miss = valid && currentSlots[pos] < 0 && (strictSemantics == 0 || firstOccurrence);
        if (!miss) {
            continue;
        }
        int32_t rank = 0;
        for (int32_t prev = 0; prev < pos; ++prev) {
            int32_t prevToken = topkIndices[prev];
            bool prevValid = prevToken >= 0 && static_cast<int64_t>(prevToken) < maxToken;
            bool prevFirst = prevValid && tokenMark[prevToken] == epoch && tokenPosition[prevToken] == prev;
            bool prevMiss = prevValid && currentSlots[prev] < 0 &&
                            (strictSemantics == 0 || prevFirst);
            if (prevMiss) {
                ++rank;
            }
        }
        missTokens[rank] = token;
        missPositions[rank] = pos;
    }

    if (Simt::GetThreadIdx() == 0) {
        int32_t missCount = 0;
        for (int32_t pos = 0; pos < topk; ++pos) {
            int32_t token = topkIndices[pos];
            bool valid = token >= 0 && static_cast<int64_t>(token) < maxToken;
            bool firstOccurrence = valid && tokenMark[token] == epoch && tokenPosition[token] == pos;
            if (valid && currentSlots[pos] < 0 && (strictSemantics == 0 || firstOccurrence)) {
                ++missCount;
            }
        }
        counts[2] = missCount;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_COMPACT_SIMT_MAX_THREADS) inline void AssignMissSlots(
    __local_mem__ int32_t *slotToToken, __local_mem__ int32_t *currentSlots,
    __local_mem__ const int32_t *missTokens, __local_mem__ int32_t *missSlots,
    __local_mem__ const int32_t *missPositions, __local_mem__ const int32_t *evictableSlots,
    __local_mem__ int32_t *assignedSlots, int32_t assignCount)
{
    for (int32_t miss = static_cast<int32_t>(Simt::GetThreadIdx()); miss < assignCount;
         miss += static_cast<int32_t>(Simt::GetThreadNum())) {
        int32_t slot = evictableSlots[miss];
        int32_t token = missTokens[miss];
        int32_t pos = missPositions[miss];
        slotToToken[slot] = token;
        currentSlots[pos] = slot;
        missSlots[miss] = slot;
        assignedSlots[miss] = slot;
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(LRU_COMPACT_SIMT_MAX_THREADS) inline void RebuildLruOrder(
    __local_mem__ int32_t *lruSlots, __local_mem__ const int32_t *hitSlots,
    __local_mem__ const int32_t *evictableSlots, __local_mem__ const int32_t *assignedSlots,
    int32_t hitCount, int32_t evictableCount, int32_t assignCount)
{
    int32_t validCount = hitCount + evictableCount;
    int32_t unassignedCount = evictableCount - assignCount;
    for (int32_t dst = static_cast<int32_t>(Simt::GetThreadIdx()); dst < validCount;
         dst += static_cast<int32_t>(Simt::GetThreadNum())) {
        if (dst < unassignedCount) {
            lruSlots[dst] = evictableSlots[assignCount + dst];
        } else if (dst < evictableCount) {
            lruSlots[dst] = assignedSlots[dst - unassignedCount];
        } else {
            lruSlots[dst] = hitSlots[dst - evictableCount];
        }
    }
}

class LruResidentCompactSimtKernel {
public:
    __aicore__ inline LruResidentCompactSimtKernel() {}

    __aicore__ inline void Init(GM_ADDR reqIds, GM_ADDR lastReqIds, GM_ADDR topkIndices,
                                GM_ADDR stablePrefixLens, GM_ADDR slotToToken, GM_ADDR lruSlots,
                                GM_ADDR currentSlots, GM_ADDR missCount, GM_ADDR missTokens, GM_ADDR missSlots,
                                GM_ADDR tokenMarkWorkspace, GM_ADDR tokenPositionWorkspace, GM_ADDR epochs,
                                int64_t numReqs, int64_t topk, int64_t capacity, int64_t maxToken,
                                int32_t strictSemantics)
    {
        blockNum_ = AscendC::GetBlockNum();
        blockIdx_ = AscendC::GetBlockIdx();
        numReqs_ = numReqs;
        topk_ = topk > 0 ? static_cast<int32_t>(topk) : 0;
        capacity_ = capacity > 0 ? static_cast<int32_t>(capacity) : 0;
        maxToken_ = maxToken > 0 ? maxToken : 0;
        strictSemantics_ = strictSemantics != 0 ? 1 : 0;

        reqIds_ = reinterpret_cast<__gm__ int64_t *>(reqIds);
        lastReqIds_ = reinterpret_cast<__gm__ int64_t *>(lastReqIds);
        topkIndices_ = reinterpret_cast<__gm__ int32_t *>(topkIndices);
        stablePrefixLens_ = reinterpret_cast<__gm__ int32_t *>(stablePrefixLens);
        slotToToken_ = reinterpret_cast<__gm__ int32_t *>(slotToToken);
        lruSlots_ = reinterpret_cast<__gm__ int32_t *>(lruSlots);
        currentSlots_ = reinterpret_cast<__gm__ int32_t *>(currentSlots);
        missCount_ = reinterpret_cast<__gm__ int32_t *>(missCount);
        missTokens_ = reinterpret_cast<__gm__ int32_t *>(missTokens);
        missSlots_ = reinterpret_cast<__gm__ int32_t *>(missSlots);
        tokenMark_ = reinterpret_cast<__gm__ int32_t *>(tokenMarkWorkspace) + blockIdx_ * maxToken_;
        tokenPosition_ = reinterpret_cast<__gm__ int32_t *>(tokenPositionWorkspace) + blockIdx_ * maxToken_;
        epochGm_ = reinterpret_cast<__gm__ int32_t *>(epochs) + blockIdx_;

        uint32_t topkBytes = AlignUp(static_cast<uint32_t>((topk_ > 0 ? topk_ : 1) * sizeof(int32_t)));
        uint32_t capacityBytes = AlignUp(
            static_cast<uint32_t>((capacity_ > 0 ? capacity_ : 1) * sizeof(int32_t)));
        pipe_.InitBuffer(topkBuf_, topkBytes);
        pipe_.InitBuffer(lruSlotsBuf_, capacityBytes);
        pipe_.InitBuffer(slotToTokenBuf_, capacityBytes);
        pipe_.InitBuffer(currentSlotsBuf_, topkBytes);
        pipe_.InitBuffer(missTokensBuf_, topkBytes);
        pipe_.InitBuffer(missSlotsBuf_, topkBytes);
        pipe_.InitBuffer(hitSlotsBuf_, capacityBytes);
        pipe_.InitBuffer(evictableSlotsBuf_, capacityBytes);
        pipe_.InitBuffer(assignedSlotsBuf_, topkBytes);
        pipe_.InitBuffer(missPositionsBuf_, topkBytes);
        pipe_.InitBuffer(countsBuf_, LRU_COMPACT_SIMT_ALIGN);
        pipe_.InitBuffer(epochBuf_, LRU_COMPACT_SIMT_ALIGN);
        pipe_.InitBuffer(scalarStageBuf_, LRU_COMPACT_SIMT_ALIGN);
    }

    __aicore__ inline void Process()
    {
        LoadEpoch();
        for (int64_t row = blockIdx_; row < numReqs_; row += blockNum_) {
            ProcessRow(row);
        }
        StoreEpoch();
        // SIMT GM stores use the per-core DCache. DSB waits for outstanding
        // accesses; DCCI publishes dirty workspace lines and invalidates the
        // retained cache before another invocation consumes persistent state.
        // Host validation guarantees that different cores' writable workspace
        // slices cannot share a 64-byte cache line.
        asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
        asc_dcci_entire_all();
    }

private:
    __aicore__ inline uint32_t AlignUp(uint32_t bytes) const
    {
        return (bytes + LRU_COMPACT_SIMT_ALIGN - 1) & ~(LRU_COMPACT_SIMT_ALIGN - 1);
    }

    __aicore__ inline uint32_t ThreadCount(int64_t workItems) const
    {
        if (workItems <= 0) {
            return 0;
        }
        return static_cast<uint32_t>(workItems < LRU_COMPACT_SIMT_MAX_THREADS ?
                                     workItems : LRU_COMPACT_SIMT_MAX_THREADS);
    }

    __aicore__ inline void LoadEpoch()
    {
        auto local = epochBuf_.Get<int32_t>();
        AscendC::GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer(epochGm_, 1);
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        AscendC::DataCopyPad(local, gm, cp, pad);
        // MTE2 must finish before the scalar pipeline reads the staged epoch.
        AscendC::PipeBarrier<PIPE_ALL>();
        epochValue_ = local.GetValue(0);
    }

    __aicore__ inline void StoreEpoch()
    {
        auto local = epochBuf_.Get<int32_t>();
        local.SetValue(0, epochValue_);
        // Publish the scalar UB write before starting the MTE3 copy.
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer(epochGm_, 1);
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(gm, local, cp);
        // Finish the epoch store before kernel exit or staging-buffer reuse.
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreLastReqId(int64_t row, int64_t value)
    {
        auto local = scalarStageBuf_.Get<int64_t>();
        local.SetValue(0, value);
        // Publish the scalar UB write before starting the MTE3 copy.
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<int64_t> gm;
        gm.SetGlobalBuffer(lastReqIds_ + row, 1);
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        AscendC::DataCopyPad(gm, local, cp);
        // Protect scalarStageBuf_ before it is reused for miss_count.
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void StoreMissCount(int64_t row, int32_t value)
    {
        auto local = scalarStageBuf_.Get<int32_t>();
        local.SetValue(0, value);
        // Publish the scalar UB write before starting the MTE3 copy.
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::GlobalTensor<int32_t> gm;
        gm.SetGlobalBuffer(missCount_ + row, 1);
        AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        AscendC::DataCopyPad(gm, local, cp);
        // Protect scalarStageBuf_ and complete miss_count before the next row.
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ProcessRow(int64_t row)
    {
        auto topkLocal = topkBuf_.Get<int32_t>();
        auto lruLocal = lruSlotsBuf_.Get<int32_t>();
        auto slotLocal = slotToTokenBuf_.Get<int32_t>();
        auto currentLocal = currentSlotsBuf_.Get<int32_t>();
        auto missTokensLocal = missTokensBuf_.Get<int32_t>();
        auto missSlotsLocal = missSlotsBuf_.Get<int32_t>();
        auto hitSlotsLocal = hitSlotsBuf_.Get<int32_t>();
        auto evictableSlotsLocal = evictableSlotsBuf_.Get<int32_t>();
        auto assignedSlotsLocal = assignedSlotsBuf_.Get<int32_t>();
        auto missPositionsLocal = missPositionsBuf_.Get<int32_t>();
        auto countsLocal = countsBuf_.Get<int32_t>();

        AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
        if (topk_ > 0) {
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(topk_ * sizeof(int32_t)), 0, 0, 0};
            AscendC::GlobalTensor<int32_t> topkGm;
            topkGm.SetGlobalBuffer(topkIndices_ + row * topk_, topk_);
            AscendC::DataCopyPad(topkLocal, topkGm, cp, pad);
            AscendC::Duplicate<int32_t>(currentLocal, LRU_COMPACT_SIMT_INVALID, topk_);
            AscendC::Duplicate<int32_t>(missTokensLocal, LRU_COMPACT_SIMT_INVALID, topk_);
            AscendC::Duplicate<int32_t>(missSlotsLocal, LRU_COMPACT_SIMT_INVALID, topk_);
        }
        if (capacity_ > 0) {
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(capacity_ * sizeof(int32_t)), 0, 0, 0};
            AscendC::GlobalTensor<int32_t> lruGm;
            lruGm.SetGlobalBuffer(lruSlots_ + row * capacity_, capacity_);
            AscendC::DataCopyPad(lruLocal, lruGm, cp, pad);
            AscendC::GlobalTensor<int32_t> slotGm;
            slotGm.SetGlobalBuffer(slotToToken_ + row * capacity_, capacity_);
            AscendC::DataCopyPad(slotLocal, slotGm, cp, pad);
        }
        // Complete GM->UB copies and Duplicate initialization before SIMT reads UB.
        AscendC::PipeBarrier<PIPE_ALL>();

        int64_t reqId = reqIds_[row];
        if (lastReqIds_[row] != reqId) {
            uint32_t threads = ThreadCount(capacity_);
            if (threads > 0) {
                Simt::VF_CALL<ResetRow>(Simt::Dim3{threads, 1, 1},
                    reinterpret_cast<__local_mem__ int32_t *>(slotLocal.GetPhyAddr()),
                    reinterpret_cast<__local_mem__ int32_t *>(lruLocal.GetPhyAddr()), capacity_);
                CompleteVf();
            }
            StoreLastReqId(row, reqId);
        }

        int32_t stablePrefixLen = stablePrefixLens_[row];
        if (stablePrefixLen < 0) {
            stablePrefixLen = 0;
        } else if (static_cast<int64_t>(stablePrefixLen) > maxToken_) {
            stablePrefixLen = static_cast<int32_t>(maxToken_);
        }

        int32_t epoch = epochValue_ + 1;
        if (epoch >= LRU_COMPACT_SIMT_EPOCH_RESET_THRESHOLD) {
            uint32_t threads = ThreadCount(maxToken_);
            if (threads > 0) {
                Simt::VF_CALL<ClearMarkAndPosition>(Simt::Dim3{threads, 1, 1},
                    tokenMark_, tokenPosition_, maxToken_);
                CompleteVf();
            }
            epoch = 1;
        }
        epochValue_ = epoch;

        uint32_t topkThreads = ThreadCount(topk_);
        if (topkThreads > 0) {
            Simt::VF_CALL<MarkFirstOccurrences>(Simt::Dim3{topkThreads, 1, 1},
                reinterpret_cast<__local_mem__ const int32_t *>(topkLocal.GetPhyAddr()),
                tokenMark_, tokenPosition_, topk_, maxToken_, epoch);
            CompleteVf();
        }

        uint32_t capacityThreads = ThreadCount(capacity_);
        if (capacityThreads > 0) {
            Simt::VF_CALL<InvalidateSpeculativeSlots>(Simt::Dim3{capacityThreads, 1, 1},
                reinterpret_cast<__local_mem__ const int32_t *>(lruLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(slotLocal.GetPhyAddr()),
                capacity_, maxToken_, stablePrefixLen);
            CompleteVf();

            Simt::VF_CALL<ClassifyResidentSlots>(Simt::Dim3{capacityThreads, 1, 1},
                reinterpret_cast<__local_mem__ const int32_t *>(lruLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int32_t *>(slotLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(currentLocal.GetPhyAddr()),
                tokenMark_, tokenPosition_, capacity_, maxToken_, epoch);
            CompleteVf();

            Simt::VF_CALL<BuildStableSlotLists>(Simt::Dim3{capacityThreads, 1, 1},
                reinterpret_cast<__local_mem__ const int32_t *>(lruLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int32_t *>(slotLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(hitSlotsLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(evictableSlotsLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(countsLocal.GetPhyAddr()),
                tokenMark_, capacity_, maxToken_, epoch);
            CompleteVf();
        } else {
            countsLocal.SetValue(0, 0);
            countsLocal.SetValue(1, 0);
        }

        if (topkThreads > 0) {
            Simt::VF_CALL<BuildStableMissList>(Simt::Dim3{topkThreads, 1, 1},
                reinterpret_cast<__local_mem__ const int32_t *>(topkLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int32_t *>(currentLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(missTokensLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(missPositionsLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(countsLocal.GetPhyAddr()),
                tokenMark_, tokenPosition_, topk_, maxToken_, epoch, strictSemantics_);
            CompleteVf();
        } else {
            countsLocal.SetValue(2, 0);
        }

        int32_t hitCount = countsLocal.GetValue(0);
        int32_t evictableCount = countsLocal.GetValue(1);
        int32_t localMissCount = countsLocal.GetValue(2);
        int32_t assignCount = localMissCount < evictableCount ? localMissCount : evictableCount;

        uint32_t assignThreads = ThreadCount(assignCount);
        if (assignThreads > 0) {
            Simt::VF_CALL<AssignMissSlots>(Simt::Dim3{assignThreads, 1, 1},
                reinterpret_cast<__local_mem__ int32_t *>(slotLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(currentLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int32_t *>(missTokensLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(missSlotsLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int32_t *>(missPositionsLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int32_t *>(evictableSlotsLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ int32_t *>(assignedSlotsLocal.GetPhyAddr()), assignCount);
            CompleteVf();
        }
        if (capacityThreads > 0) {
            Simt::VF_CALL<RebuildLruOrder>(Simt::Dim3{capacityThreads, 1, 1},
                reinterpret_cast<__local_mem__ int32_t *>(lruLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int32_t *>(hitSlotsLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int32_t *>(evictableSlotsLocal.GetPhyAddr()),
                reinterpret_cast<__local_mem__ const int32_t *>(assignedSlotsLocal.GetPhyAddr()),
                hitCount, evictableCount, assignCount);
            CompleteVf();
        }
        // All SIMT UB writes must be visible before the MTE3 output copies.
        AscendC::PipeBarrier<PIPE_ALL>();

        if (topk_ > 0) {
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(topk_ * sizeof(int32_t)), 0, 0, 0};
            AscendC::GlobalTensor<int32_t> currentGm;
            currentGm.SetGlobalBuffer(currentSlots_ + row * topk_, topk_);
            AscendC::DataCopyPad(currentGm, currentLocal, cp);
            AscendC::GlobalTensor<int32_t> missTokensGm;
            missTokensGm.SetGlobalBuffer(missTokens_ + row * topk_, topk_);
            AscendC::DataCopyPad(missTokensGm, missTokensLocal, cp);
            AscendC::GlobalTensor<int32_t> missSlotsGm;
            missSlotsGm.SetGlobalBuffer(missSlots_ + row * topk_, topk_);
            AscendC::DataCopyPad(missSlotsGm, missSlotsLocal, cp);
        }
        StoreMissCount(row, assignCount);
        if (capacity_ > 0) {
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(capacity_ * sizeof(int32_t)), 0, 0, 0};
            AscendC::GlobalTensor<int32_t> slotGm;
            slotGm.SetGlobalBuffer(slotToToken_ + row * capacity_, capacity_);
            AscendC::DataCopyPad(slotGm, slotLocal, cp);
            AscendC::GlobalTensor<int32_t> lruGm;
            lruGm.SetGlobalBuffer(lruSlots_ + row * capacity_, capacity_);
            AscendC::DataCopyPad(lruGm, lruLocal, cp);
        }
        // Finish row output before reusing the same per-block UB buffers.
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    // Official mixed-programming documentation specifies that VFs execute in
    // issue order. DSB additionally makes the completed VF's UB/GM accesses
    // visible before the scalar outer kernel reads UB or issues the next VF.
    __aicore__ inline void CompleteVf() const
    {
        asc_sync_data_barrier(mem_dsb_t::DSB_ALL);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<> topkBuf_;
    AscendC::TBuf<> lruSlotsBuf_;
    AscendC::TBuf<> slotToTokenBuf_;
    AscendC::TBuf<> currentSlotsBuf_;
    AscendC::TBuf<> missTokensBuf_;
    AscendC::TBuf<> missSlotsBuf_;
    AscendC::TBuf<> hitSlotsBuf_;
    AscendC::TBuf<> evictableSlotsBuf_;
    AscendC::TBuf<> assignedSlotsBuf_;
    AscendC::TBuf<> missPositionsBuf_;
    AscendC::TBuf<> countsBuf_;
    AscendC::TBuf<> epochBuf_;
    AscendC::TBuf<> scalarStageBuf_;

    uint32_t blockNum_ = 0;
    uint32_t blockIdx_ = 0;
    int64_t numReqs_ = 0;
    int32_t topk_ = 0;
    int32_t capacity_ = 0;
    int64_t maxToken_ = 0;
    int32_t epochValue_ = 0;
    int32_t strictSemantics_ = 0;

    __gm__ int64_t *reqIds_ = nullptr;
    __gm__ int64_t *lastReqIds_ = nullptr;
    __gm__ int32_t *topkIndices_ = nullptr;
    __gm__ int32_t *stablePrefixLens_ = nullptr;
    __gm__ int32_t *slotToToken_ = nullptr;
    __gm__ int32_t *lruSlots_ = nullptr;
    __gm__ int32_t *currentSlots_ = nullptr;
    __gm__ int32_t *missCount_ = nullptr;
    __gm__ int32_t *missTokens_ = nullptr;
    __gm__ int32_t *missSlots_ = nullptr;
    __gm__ int32_t *tokenMark_ = nullptr;
    __gm__ int32_t *tokenPosition_ = nullptr;
    __gm__ int32_t *epochGm_ = nullptr;
};

} // namespace AccOffloadLruCompactSimt

#endif // __NPU_ARCH__ == 3510

#endif // ACC_OFFLOAD_LRU_COMPACT_SIMT_H
