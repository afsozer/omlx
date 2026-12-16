// SPDX-License-Identifier: Apache-2.0
// Fast incremental Suffix Automaton (Blumer SAM) with dual-position (pos1, pos2)
// and exact occurrence counts for zero-GPU speculative suffix drafting.
//
// Each state tracks:
//   len   - length of the longest substring in this equivalence class
//   link  - suffix link (-1 for root)
//   pos1  - most recent end position in the token stream (-1 if none)
//   pos2  - second most recent end position (-1 if unique so far)
//   occ   - occurrence count (saturated at 65535; exact for small counts, esp. occ==1)
//
// Transitions use a hybrid inline-4 + open-addressed FlatEdgeMap representation:
//   - >85% of SAM states have out-degree <= 4 -> zero heap allocation, L1 scan.
//   - High-degree hubs (root, newlines, common syntax tokens) spill into a compact
//     power-of-2 linear-probing hash table -> O(1) lookup and O(N) build even at 512K+.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kInlineCap = 4;
constexpr int kOnlinePropagateDepth = 64;
constexpr int32_t kEmptyTok = -1;
constexpr int32_t kTurnSeparator = 0x7fffffff;

struct Edge {
    int32_t tok;
    int32_t dst;
};

struct FlatEdgeMap {
    uint32_t cap = 0;
    uint32_t size = 0;
    Edge* slots = nullptr;

    static inline uint32_t hash_tok(int32_t tok) {
        uint32_t h = static_cast<uint32_t>(tok) * 0x9e3779b1u;
        h ^= h >> 16;
        return h;
    }

    explicit FlatEdgeMap(uint32_t initial_cap = 16) : cap(initial_cap), size(0) {
        slots = static_cast<Edge*>(std::malloc(sizeof(Edge) * cap));
        for (uint32_t i = 0; i < cap; ++i) slots[i].tok = kEmptyTok;
    }

    FlatEdgeMap(const FlatEdgeMap& o) : cap(o.cap), size(o.size) {
        slots = static_cast<Edge*>(std::malloc(sizeof(Edge) * cap));
        std::memcpy(slots, o.slots, sizeof(Edge) * cap);
    }

    ~FlatEdgeMap() {
        std::free(slots);
    }

    void grow() {
        const uint32_t new_cap = cap * 2;
        const uint32_t mask = new_cap - 1;
        Edge* ns = static_cast<Edge*>(std::malloc(sizeof(Edge) * new_cap));
        for (uint32_t i = 0; i < new_cap; ++i) ns[i].tok = kEmptyTok;
        for (uint32_t i = 0; i < cap; ++i) {
            const int32_t k = slots[i].tok;
            if (k != kEmptyTok) {
                uint32_t idx = hash_tok(k) & mask;
                while (ns[idx].tok != kEmptyTok) idx = (idx + 1) & mask;
                ns[idx] = slots[i];
            }
        }
        std::free(slots);
        slots = ns;
        cap = new_cap;
    }

    inline int32_t find(int32_t tok) const {
        const uint32_t mask = cap - 1;
        uint32_t idx = hash_tok(tok) & mask;
        while (true) {
            const int32_t k = slots[idx].tok;
            if (k == tok) return slots[idx].dst;
            if (k == kEmptyTok) return -1;
            idx = (idx + 1) & mask;
        }
    }

    inline void set(int32_t tok, int32_t dst) {
        if ((size + 1) * 10 >= cap * 7) grow();
        const uint32_t mask = cap - 1;
        uint32_t idx = hash_tok(tok) & mask;
        while (true) {
            const int32_t k = slots[idx].tok;
            if (k == tok) {
                slots[idx].dst = dst;
                return;
            }
            if (k == kEmptyTok) {
                slots[idx] = {tok, dst};
                ++size;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
};

struct State {
    int32_t len = 0;
    int32_t link = -1;
    int32_t pos1 = -1;
    int32_t pos2 = -1;
    uint16_t occ = 0;
    uint8_t n_inline = 0;
    uint8_t flags = 0; // bit 0: primary (non-clone) end-state
    Edge inline_edges[kInlineCap];
    FlatEdgeMap* extra = nullptr;

    inline int32_t find_edge(int32_t tok) const {
        for (uint8_t i = 0; i < n_inline; ++i) {
            if (inline_edges[i].tok == tok) return inline_edges[i].dst;
        }
        if (extra) return extra->find(tok);
        return -1;
    }

    inline void set_edge(int32_t tok, int32_t dst) {
        for (uint8_t i = 0; i < n_inline; ++i) {
            if (inline_edges[i].tok == tok) {
                inline_edges[i].dst = dst;
                return;
            }
        }
        if (extra) {
            extra->set(tok, dst);
            return;
        }
        if (n_inline < kInlineCap) {
            inline_edges[n_inline++] = {tok, dst};
        } else {
            extra = new FlatEdgeMap(16);
            extra->set(tok, dst);
        }
    }

    inline void copy_edges_from(const State& o) {
        n_inline = o.n_inline;
        for (uint8_t i = 0; i < n_inline; ++i) inline_edges[i] = o.inline_edges[i];
        if (o.extra && o.extra->size > 0) {
            extra = new FlatEdgeMap(*o.extra);
        } else {
            extra = nullptr;
        }
    }
};

inline void merge_pos(State& dst, int32_t p) {
    if (p < 0) return;
    if (p == dst.pos1 || p == dst.pos2) return;
    if (p > dst.pos1) {
        dst.pos2 = dst.pos1;
        dst.pos1 = p;
    } else if (p > dst.pos2) {
        dst.pos2 = p;
    }
}

struct SamEngine {
    std::vector<State> st;
    std::vector<int32_t> tokens;
    int32_t last = 0;

    explicit SamEngine(int32_t reserve_tokens = 4096) {
        st.reserve(reserve_tokens * 2 + 16);
        tokens.reserve(reserve_tokens);
        st.emplace_back();
        last = 0;
    }

    ~SamEngine() { clear_extras(); }

    void clear_extras() {
        for (State& s : st) {
            if (s.extra) {
                delete s.extra;
                s.extra = nullptr;
            }
        }
    }

    void reset(int32_t reserve_tokens = 0) {
        clear_extras();
        st.clear();
        tokens.clear();
        if (reserve_tokens > 0) {
            st.reserve(reserve_tokens * 2 + 16);
            tokens.reserve(reserve_tokens);
        }
        st.emplace_back();
        last = 0;
    }

    int32_t extend_one(int32_t tok, bool propagate_online) {
        // Reserve kEmptyTok (-1) strictly for hash empty sentinels.
        if (tok == kEmptyTok) tok = kTurnSeparator;
        const int32_t pos = static_cast<int32_t>(tokens.size());
        tokens.push_back(tok);

        const int32_t cur = static_cast<int32_t>(st.size());
        st.emplace_back();
        st[cur].len = st[last].len + 1;
        st[cur].pos1 = pos;
        st[cur].pos2 = -1;
        st[cur].occ = 1;
        st[cur].flags = 1; // primary prefix state

        int32_t p = last;
        while (p != -1 && st[p].find_edge(tok) == -1) {
            st[p].set_edge(tok, cur);
            p = st[p].link;
        }
        if (p == -1) {
            st[cur].link = 0;
        } else {
            const int32_t q = st[p].find_edge(tok);
            if (st[p].len + 1 == st[q].len) {
                st[cur].link = q;
            } else {
                const int32_t clone = static_cast<int32_t>(st.size());
                st.emplace_back();
                st[clone].len = st[p].len + 1;
                st[clone].link = st[q].link;
                st[clone].pos1 = st[q].pos1;
                st[clone].pos2 = st[q].pos2;
                st[clone].occ = st[q].occ;
                st[clone].flags = 0; // clone
                st[clone].copy_edges_from(st[q]);
                while (p != -1 && st[p].find_edge(tok) == q) {
                    st[p].set_edge(tok, clone);
                    p = st[p].link;
                }
                st[q].link = st[cur].link = clone;
            }
        }
        last = cur;

        if (propagate_online) {
            int32_t u = st[cur].link;
            int depth = 0;
            while (u > 0 && depth < kOnlinePropagateDepth) {
                merge_pos(st[u], pos);
                if (st[u].occ < 65535) st[u].occ += 1;
                u = st[u].link;
                ++depth;
            }
        }
        return cur;
    }

    void build_bulk(const int32_t* data, int32_t n) {
        reset(n);
        if (n <= 0) return;
        for (int32_t i = 0; i < n; ++i) {
            extend_one(data[i], false);
        }
        const int32_t num_states = static_cast<int32_t>(st.size());
        std::vector<int32_t> cnt(n + 1, 0);
        for (int32_t i = 0; i < num_states; ++i) {
            ++cnt[st[i].len];
        }
        for (int32_t i = 1; i <= n; ++i) cnt[i] += cnt[i - 1];
        std::vector<int32_t> order(num_states);
        for (int32_t i = num_states - 1; i >= 0; --i) {
            order[--cnt[st[i].len]] = i;
        }
        for (int32_t i = 1; i < num_states; ++i) {
            if (st[i].flags & 1) {
                st[i].occ = 1;
                st[i].pos2 = -1;
            } else {
                st[i].occ = 0;
                st[i].pos1 = -1;
                st[i].pos2 = -1;
            }
        }
        for (int32_t idx = num_states - 1; idx >= 1; --idx) {
            const int32_t v = order[idx];
            const int32_t lk = st[v].link;
            if (lk > 0) {
                uint32_t sum = static_cast<uint32_t>(st[lk].occ) + st[v].occ;
                st[lk].occ = static_cast<uint16_t>(sum > 65535u ? 65535u : sum);
                merge_pos(st[lk], st[v].pos1);
                merge_pos(st[lk], st[v].pos2);
            }
        }
    }

    inline bool valid_follow(int32_t pos) const {
        const int32_t n = static_cast<int32_t>(tokens.size());
        if (pos < 0 || pos + 1 >= n) return false;
        const int32_t nxt = tokens[pos + 1];
        return nxt >= 0 && nxt != kTurnSeparator;
    }

    void query_tail(int32_t max_match, int32_t* out_len, int32_t* out_end, int32_t* out_occ) const {
        const int32_t n = static_cast<int32_t>(tokens.size());
        if (n < 2) {
            *out_len = 0; *out_end = -1; *out_occ = 0;
            return;
        }
        const int32_t tail_pos = n - 1;
        int32_t u = st[last].link;
        while (u > 0) {
            const int32_t prev_end = (st[u].pos1 == tail_pos) ? st[u].pos2 : st[u].pos1;
            if (prev_end >= 0 && prev_end < tail_pos && valid_follow(prev_end)) {
                int32_t mlen = st[u].len;
                if (max_match > 0 && mlen > max_match) mlen = max_match;
                int32_t pocc = (st[u].pos1 == tail_pos) ? std::max(0, int(st[u].occ) - 1) : int(st[u].occ);
                if (pocc <= 0) pocc = 1;
                *out_len = mlen;
                *out_end = prev_end;
                *out_occ = pocc;
                return;
            }
            u = st[u].link;
        }
        *out_len = 0; *out_end = -1; *out_occ = 0;
    }

    void query_probe(
        const int32_t* probe,
        int32_t probe_len,
        int32_t exclude_pos,
        int32_t* out_len,
        int32_t* out_end,
        int32_t* out_occ
    ) const {
        if (probe_len <= 0 || tokens.size() < 2) {
            *out_len = 0; *out_end = -1; *out_occ = 0;
            return;
        }
        int32_t v = 0;
        int32_t l = 0;
        for (int32_t i = 0; i < probe_len; ++i) {
            int32_t tok = probe[i];
            if (tok == kEmptyTok) tok = kTurnSeparator;
            int32_t nxt = st[v].find_edge(tok);
            while (v != 0 && nxt == -1) {
                v = st[v].link;
                l = st[v].len;
                nxt = st[v].find_edge(tok);
            }
            if (nxt != -1) {
                v = nxt;
                ++l;
            } else {
                v = 0;
                l = 0;
            }
        }
        int32_t u = v;
        int32_t cur_l = l;
        while (u > 0 && cur_l > 0) {
            int32_t cand = st[u].pos1;
            if (cand == exclude_pos || !valid_follow(cand)) {
                cand = st[u].pos2;
            }
            if (cand != exclude_pos && valid_follow(cand)) {
                int32_t pocc = (st[u].pos1 == exclude_pos) ? std::max(0, int(st[u].occ) - 1) : int(st[u].occ);
                if (pocc <= 0) pocc = 1;
                *out_len = cur_l;
                *out_end = cand;
                *out_occ = pocc;
                return;
            }
            u = st[u].link;
            cur_l = (u > 0) ? st[u].len : 0;
        }
        *out_len = 0; *out_end = -1; *out_occ = 0;
    }
};

} // namespace

extern "C" {

void* sam_create(int32_t reserve_tokens) {
    return new SamEngine(reserve_tokens > 0 ? reserve_tokens : 4096);
}

void sam_destroy(void* handle) {
    delete static_cast<SamEngine*>(handle);
}

void sam_build(void* handle, const int32_t* data, int32_t n) {
    static_cast<SamEngine*>(handle)->build_bulk(data, n);
}

void sam_append(void* handle, const int32_t* data, int32_t n) {
    auto* eng = static_cast<SamEngine*>(handle);
    for (int32_t i = 0; i < n; ++i) {
        eng->extend_one(data[i], true);
    }
}

int32_t sam_size(void* handle) {
    return static_cast<int32_t>(static_cast<SamEngine*>(handle)->tokens.size());
}

void sam_query_tail(
    void* handle,
    int32_t max_match,
    int32_t* out_len,
    int32_t* out_end,
    int32_t* out_occ
) {
    static_cast<SamEngine*>(handle)->query_tail(max_match, out_len, out_end, out_occ);
}

void sam_query_probe(
    void* handle,
    const int32_t* probe,
    int32_t probe_len,
    int32_t exclude_pos,
    int32_t* out_len,
    int32_t* out_end,
    int32_t* out_occ
) {
    static_cast<SamEngine*>(handle)->query_probe(
        probe, probe_len, exclude_pos, out_len, out_end, out_occ
    );
}

int32_t sam_copy_following(
    void* handle,
    int32_t end_pos,
    int32_t max_copy,
    int32_t* out_buf
) {
    auto* eng = static_cast<SamEngine*>(handle);
    const int32_t n = static_cast<int32_t>(eng->tokens.size());
    if (end_pos < 0 || end_pos + 1 >= n || max_copy <= 0) return 0;
    const int32_t avail = n - (end_pos + 1);
    const int32_t limit = avail < max_copy ? avail : max_copy;
    const int32_t* src = eng->tokens.data() + end_pos + 1;
    int32_t take = 0;
    for (; take < limit; ++take) {
        const int32_t t = src[take];
        if (t < 0 || t == kTurnSeparator) break;
        out_buf[take] = t;
    }
    return take;
}

} // extern "C"
