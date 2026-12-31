// Host-only tests for Xing4.1-Flash DSA IndexShare scheduler.
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "arch_xing41.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond)) {                                                             \
      ++g_failures;                                                            \
      std::cerr << "FAIL line " << __LINE__ << ": " << msg << "\n";            \
    }                                                                          \
  } while (0)

std::vector<int32_t> make_indices(uint32_t rows, uint32_t topk, int32_t base,
                                  int32_t stride) {
  std::vector<int32_t> v(static_cast<size_t>(rows) * topk);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t i = 0; i < topk; ++i) {
      v[static_cast<size_t>(r) * topk + i] =
          base + static_cast<int32_t>(r) * 10000 + static_cast<int32_t>(i) * stride;
    }
  }
  return v;
}

bool same_view(const int32_t *ptr, size_t count, const std::vector<int32_t> &want) {
  if (!ptr || count != want.size()) return false;
  for (size_t i = 0; i < count; ++i) {
    if (ptr[i] != want[i]) return false;
  }
  return true;
}

void test_map(const xing41::IndexShareScheduler &sch) {
  const uint32_t n = static_cast<uint32_t>(sch.layer_types().size());
  CHECK(n == 45, "45 layer schedule");
  CHECK(sch.full_layer_count() == 12, "12 full layers");
  CHECK(sch.shared_layer_count() == 33, "33 shared layers");
  const std::vector<uint32_t> expected_full = {0, 1, 5, 9, 13, 17, 21,
                                               25, 29, 33, 37, 41};
  for (uint32_t l = 0; l < n; ++l) {
    const bool is_full =
        sch.type_for_layer(l) == xing41::IndexerType::Full;
    bool want_full = false;
    for (uint32_t f : expected_full) {
      if (f == l) want_full = true;
    }
    CHECK(is_full == want_full, "type at layer " + std::to_string(l));
    const uint32_t want_producer =
        l < 2 ? l : (l < 5 ? 1 : ((l - 1) / 4) * 4 + 1);
    CHECK(sch.producer_for_layer(l) == want_producer,
          "producer at layer " + std::to_string(l));
  }
  CHECK(sch.producer_for_layer(0) == 0, "layer 0 producer self");
  CHECK(sch.producer_for_layer(1) == 1, "layer 1 producer self");
  CHECK(sch.producer_for_layer(2) == 1, "layer 2 producer 1");
  CHECK(sch.producer_for_layer(4) == 1, "layer 4 producer 1");
  CHECK(sch.producer_for_layer(5) == 5, "layer 5 producer self");
  CHECK(sch.producer_for_layer(8) == 5, "layer 8 producer 5");
  CHECK(sch.producer_for_layer(41) == 41, "layer 41 producer self");
  CHECK(sch.producer_for_layer(44) == 41, "layer 44 producer 41");
  CHECK(sch.producer_for_layer(45) == std::numeric_limits<uint32_t>::max(),
        "out-of-range producer invalid");
}

void test_reuse(const xing41::Config &cfg) {
  xing41::IndexShareScheduler sch(cfg, 4);
  const uint32_t topk = cfg.index_topk;  // 2048
  CHECK(topk == 2048, "scheduler uses index_topk=2048");

  CHECK(sch.begin_chunk(0, 100), "begin_chunk slot0");
  CHECK(!sch.has_valid_cache(0), "no cache after begin_chunk");
  CHECK(sch.chunk_id_of(0) == 100, "chunk id recorded");

  const std::vector<int32_t> l0 = make_indices(1, topk, 10, 1);
  CHECK(sch.produce(0, 0, 100, 1, l0.data(), l0.size()) ==
            xing41::IndexShareStatus::Ok,
        "produce layer0");
  CHECK(sch.has_valid_cache(0), "cache valid after produce");
  CHECK(sch.cached_producer(0) == 0, "producer is layer0");

  // Layer 2 is shared and expects latest full layer 1, not stale layer 0.
  const int32_t *out = nullptr;
  size_t count = 0;
  CHECK(sch.acquire(0, 2, 100, 1, out, count) ==
            xing41::IndexShareStatus::NeedFullIndexer,
        "layer2 must not reuse layer0 when layer1 is expected producer");

  const std::vector<int32_t> l1 = make_indices(1, topk, 2000, 2);
  CHECK(sch.produce(0, 1, 100, 1, l1.data(), l1.size()) ==
            xing41::IndexShareStatus::Ok,
        "produce layer1");
  CHECK(sch.cached_producer(0) == 1, "producer is layer1");

  for (uint32_t l : {2u, 3u, 4u}) {
    CHECK(sch.acquire(0, l, 100, 1, out, count) == xing41::IndexShareStatus::Ok,
          "shared layer reuses layer1 topk at layer " + std::to_string(l));
    CHECK(same_view(out, count, l1), "reused topk equals layer1 topk");
  }

  // Full layers always need their own indexer run.
  CHECK(sch.acquire(0, 5, 100, 1, out, count) ==
            xing41::IndexShareStatus::NeedFullIndexer,
        "full layer5 requires indexer");
  const std::vector<int32_t> l5 = make_indices(1, topk, 3000, 3);
  CHECK(sch.produce(0, 5, 100, 1, l5.data(), l5.size()) ==
            xing41::IndexShareStatus::Ok,
        "produce layer5");
  for (uint32_t l : {6u, 7u, 8u}) {
    CHECK(sch.acquire(0, l, 100, 1, out, count) == xing41::IndexShareStatus::Ok,
          "shared layer reuses layer5 topk at layer " + std::to_string(l));
    CHECK(same_view(out, count, l5), "reused topk equals layer5 topk, not old layer1");
  }

  // Multi-row prefill chunk.
  const std::vector<int32_t> l9 = make_indices(2, topk, 4000, 5);
  CHECK(sch.produce(0, 9, 100, 2, l9.data(), l9.size()) ==
            xing41::IndexShareStatus::Ok,
        "produce layer9 rows=2");
  CHECK(sch.cached_producer(0) == 9, "producer layer9");
  for (uint32_t l : {10u, 11u, 12u}) {
    CHECK(sch.acquire(0, l, 100, 2, out, count) == xing41::IndexShareStatus::Ok,
          "multi-row shared reuse layer " + std::to_string(l));
    CHECK(same_view(out, count, l9), "multi-row reused content");
    CHECK(count == 2ull * topk, "multi-row count=4096");
  }
  // Row-count mismatch cannot silently reuse a different shaped buffer.
  CHECK(sch.acquire(0, 10, 100, 1, out, count) ==
            xing41::IndexShareStatus::NeedFullIndexer,
        "row mismatch is a cache miss");
  CHECK(sch.acquire(0, 10, 100, 2, out, count) == xing41::IndexShareStatus::Ok,
        "cache remains intact after row mismatch miss");

  // Shared layers carry no indexer weights and cannot produce.
  CHECK(sch.produce(0, 2, 100, 1, l1.data(), l1.size()) ==
            xing41::IndexShareStatus::InvalidLayer,
        "shared layer produce rejected");
  CHECK(sch.produce(0, 45, 100, 1, l1.data(), l1.size()) ==
            xing41::IndexShareStatus::InvalidLayer,
        "out-of-range produce layer rejected");
  CHECK(sch.acquire(0, 45, 100, 1, out, count) ==
            xing41::IndexShareStatus::InvalidLayer,
        "out-of-range acquire layer rejected");

  // Bad index buffers.
  std::vector<int32_t> short_buf(topk - 1, 1);
  CHECK(sch.produce(0, 13, 100, 1, short_buf.data(), short_buf.size()) ==
            xing41::IndexShareStatus::BadIndices,
        "short index buffer rejected");
  CHECK(sch.produce(0, 13, 100, 1, nullptr, topk) ==
            xing41::IndexShareStatus::BadIndices,
        "null index buffer rejected");
  CHECK(sch.produce(0, 13, 100, 0, l1.data(), l1.size()) ==
            xing41::IndexShareStatus::BadIndices,
        "zero rows rejected");
  std::vector<int32_t> neg = l1;
  neg[17] = -1;
  CHECK(sch.produce(0, 13, 100, 1, neg.data(), neg.size()) ==
            xing41::IndexShareStatus::BadIndices,
        "negative token index rejected");
  CHECK(sch.cached_producer(0) == 9, "failed produce did not clobber cache");
}

void test_slots_and_eviction(const xing41::Config &cfg) {
  xing41::IndexShareScheduler sch(cfg, 2);
  const uint32_t topk = cfg.index_topk;
  const std::vector<int32_t> a = make_indices(1, topk, 100, 1);
  const std::vector<int32_t> b = make_indices(1, topk, 9000, 1);

  CHECK(sch.begin_chunk(0, 10), "slot0 chunk10");
  CHECK(sch.begin_chunk(1, 20), "slot1 chunk20");
  CHECK(sch.produce(0, 1, 10, 1, a.data(), a.size()) == xing41::IndexShareStatus::Ok,
        "slot0 produce a");
  CHECK(sch.produce(1, 1, 20, 1, b.data(), b.size()) == xing41::IndexShareStatus::Ok,
        "slot1 produce b");

  const int32_t *out = nullptr;
  size_t count = 0;
  CHECK(sch.acquire(0, 2, 10, 1, out, count) == xing41::IndexShareStatus::Ok &&
            same_view(out, count, a),
        "slot0 holds a");
  CHECK(sch.acquire(1, 2, 20, 1, out, count) == xing41::IndexShareStatus::Ok &&
            same_view(out, count, b),
        "slot1 holds b");

  const uint64_t resets_before = sch.reset_count(1) + 1;
  CHECK(sch.evict_slot(1), "evict slot1");
  CHECK(!sch.has_valid_cache(1), "evicted slot1 has no cache");
  CHECK(sch.cached_producer(1) == std::numeric_limits<uint32_t>::max(),
        "evicted slot1 has no producer");
  CHECK(sch.chunk_id_of(1) == 0, "evicted slot1 chunk cleared");
  CHECK(sch.reset_count(1) >= resets_before, "eviction counted as reset");
  CHECK(sch.acquire(1, 2, 20, 1, out, count) ==
            xing41::IndexShareStatus::ChunkMismatch,
        "evicted slot1 cannot reuse old chunk");
  CHECK(sch.acquire(1, 2, 21, 1, out, count) ==
            xing41::IndexShareStatus::ChunkMismatch,
        "evicted slot1 chunk id is cleared, so old/new id mismatches");
  // Other slot untouched by eviction.
  CHECK(sch.has_valid_cache(0), "slot0 cache survives slot1 eviction");
  CHECK(sch.acquire(0, 2, 10, 1, out, count) == xing41::IndexShareStatus::Ok &&
            same_view(out, count, a),
        "slot0 still reuses a");
  // Re-populate evicted slot with a new chunk.
  CHECK(sch.begin_chunk(1, 21), "slot1 new chunk21");
  CHECK(sch.acquire(1, 2, 21, 1, out, count) ==
            xing41::IndexShareStatus::NeedFullIndexer,
        "re-begun slot1 needs fresh full indexer before reuse");
  CHECK(sch.produce(1, 1, 21, 1, b.data(), b.size()) == xing41::IndexShareStatus::Ok,
        "slot1 re-produce b");
  CHECK(sch.acquire(1, 2, 21, 1, out, count) == xing41::IndexShareStatus::Ok &&
            same_view(out, count, b),
        "slot1 reuses fresh b");

  // Invalid slots.
  CHECK(!sch.begin_chunk(2, 30), "begin_chunk invalid slot");
  CHECK(!sch.evict_slot(2), "evict invalid slot");
  CHECK(sch.produce(2, 1, 30, 1, a.data(), a.size()) ==
            xing41::IndexShareStatus::InvalidSlot,
        "produce invalid slot");
  CHECK(sch.acquire(2, 2, 30, 1, out, count) ==
            xing41::IndexShareStatus::InvalidSlot,
        "acquire invalid slot");
  CHECK(!sch.has_valid_cache(2), "invalid slot has no cache");
  CHECK(sch.reset_count(2) == 0, "invalid slot reset count 0");
}

void test_chunk_boundaries(const xing41::Config &cfg) {
  xing41::IndexShareScheduler sch(cfg, 2);
  const uint32_t topk = cfg.index_topk;
  const std::vector<int32_t> old_topk = make_indices(1, topk, 50, 1);
  const std::vector<int32_t> new_topk = make_indices(1, topk, 7000, 1);

  CHECK(sch.begin_chunk(0, 1), "chunk1 begin");
  CHECK(sch.produce(0, 5, 1, 1, old_topk.data(), old_topk.size()) ==
            xing41::IndexShareStatus::Ok,
        "chunk1 produce layer5");
  const int32_t *out = nullptr;
  size_t count = 0;
  CHECK(sch.acquire(0, 6, 1, 1, out, count) == xing41::IndexShareStatus::Ok,
        "chunk1 shared6 reuses");

  // Chunk boundary resets cached top-k even if the slot stays alive.
  const uint64_t resets0 = sch.reset_count(0);
  CHECK(sch.begin_chunk(0, 2), "chunk2 begin");
  CHECK(!sch.has_valid_cache(0), "chunk boundary cleared cache");
  CHECK(sch.reset_count(0) == resets0 + 1, "chunk boundary counted reset");
  CHECK(sch.acquire(0, 6, 1, 1, out, count) ==
            xing41::IndexShareStatus::ChunkMismatch,
        "old chunk id rejected after boundary");
  CHECK(sch.acquire(0, 6, 2, 1, out, count) ==
            xing41::IndexShareStatus::NeedFullIndexer,
        "shared layer at new chunk cannot reuse prior chunk topk");
  CHECK(sch.produce(0, 5, 2, 1, new_topk.data(), new_topk.size()) ==
            xing41::IndexShareStatus::Ok,
        "chunk2 produce layer5");
  CHECK(sch.acquire(0, 6, 2, 1, out, count) == xing41::IndexShareStatus::Ok &&
            same_view(out, count, new_topk),
        "chunk2 shared6 reuses new chunk topk");

  // Producing with a new chunk id without begin_chunk also invalidates safely.
  const std::vector<int32_t> third_topk = make_indices(1, topk, 12345, 1);
  const uint64_t resets_before = sch.reset_count(0);
  CHECK(sch.produce(0, 5, 3, 1, third_topk.data(), third_topk.size()) ==
            xing41::IndexShareStatus::Ok,
        "chunk3 implicit boundary on produce");
  CHECK(sch.reset_count(0) == resets_before + 1,
        "implicit chunk change counted as reset");
  CHECK(sch.acquire(0, 6, 2, 1, out, count) ==
            xing41::IndexShareStatus::ChunkMismatch,
        "chunk2 rejected after chunk3 produce");
  CHECK(sch.acquire(0, 6, 3, 1, out, count) == xing41::IndexShareStatus::Ok &&
            same_view(out, count, third_topk),
        "chunk3 shared6 reuses third topk");
}

void test_cache_disabled(const xing41::Config &cfg) {
  xing41::Config off = cfg;
  off.use_index_cache = false;
  xing41::IndexShareScheduler sch(off, 1);
  const std::vector<int32_t> buf(cfg.index_topk, 1);
  CHECK(sch.produce(0, 0, 1, 1, buf.data(), buf.size()) ==
            xing41::IndexShareStatus::CacheDisabled,
        "produce disabled when use_index_cache=false");
  const int32_t *out = nullptr;
  size_t count = 0;
  CHECK(sch.acquire(0, 2, 1, 1, out, count) ==
            xing41::IndexShareStatus::CacheDisabled,
        "acquire disabled when use_index_cache=false");
}

}  // namespace

int main(int argc, char **argv) {
  const std::string config_path = argc > 1 ? argv[1] : "config.json";
  xing41::Config cfg;
  std::string err;
  if (!xing41::parse_config_file(config_path, cfg, &err)) {
    std::cerr << "FAIL config parse: " << err << "\n";
    return 1;
  }
  {
    const xing41::IndexShareScheduler sch(cfg, 4);
    test_map(sch);
  }
  test_reuse(cfg);
  test_slots_and_eviction(cfg);
  test_chunk_boundaries(cfg);
  test_cache_disabled(cfg);
  std::cout << "test_indexshare: checks=" << g_checks
            << " failures=" << g_failures << "\n";
  return g_failures == 0 ? 0 : 1;
}
