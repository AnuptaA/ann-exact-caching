// Cache core (doc 9ah): the request path of our cache, shared by the headline (simulator) and timing runs.
//
// State, maintained incrementally (no rebuild per change):
//   cached vectors   refcounted by database id (an id is cached while some entry's ball holds it); an
//                    HNSW graph over them (hnswlib; evicted ids are marked deleted, revived ids unmarked;
//                    rebuild_index() when the deleted share grows) and a dense store for exact search
//   shell samples    refcounted by database id (the union of the entries' sampled shells), stored as given
//                    (already quantized by the caller); a sample counts as an intruder candidate only while
//                    its id is not cached (the simulator's shell = union of shells minus cached vectors)
//   entries          center vector, radius, ball ids, shell sample ids, last use (LRU)
// Request path, lookup(x):
//   knn    the k nearest cached vectors: exact scan (ef1 = 0) or HNSW at search list ef1 (stage 1);
//          neighborhood radius nr = distance to the k-th (+1e-12)
//   balls  fit = (nr + d(x, center)) / radius for every entry; features of the 3 best-fitting balls:
//          d / radius and nr / radius (POOR_FIT when fewer entries)
//   shell  intruders: samples (not cached) within nr, over the whole sample (shell_balls = 0) or over the
//          shells of the shell_balls best-fitting entries (a sample shared by several counts once)
//   model  score = ((f - mu) / sd) . coef + b with f[6] = log1p(intruders); hit iff score >= lambda
//   serve  on a hit, with ef2 > 0: the k nearest cached vectors at search list ef2 (stage 2)
// Exact squared distances in float32 with float accumulation (as FAISS / hnswlib).
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "third_party/hnswlib/hnswlib.h"

namespace py = pybind11;
using i64 = int64_t;

static const int DEFAULT_BALLS = 3;
static const double POOR_FIT = 10.0;
static const double EPS = 1e-12;

static inline float l2sq(const float* a, const float* b, int d) {
    float s = 0.f;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < d; ++i) {
        float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// score of an exact repeat (fast path, doc 9ak): above any threshold, so calibration counts it as a hit at
// every cutoff (it is served at every cutoff); finite so the threshold code needs no special case
static const double FAST_SCORE = 1e9;

struct LookupResult {
    bool hit = false;
    bool fast = false;              // exact repeat of a cached center (fast path)
    bool cert = false;              // 11-28: served from the one ball proven to hold the answer (certified serving)
    double score = -std::numeric_limits<double>::infinity();
    double nr = 0.0;
    int intruders = 0;
    std::vector<i64> near;          // stage-1 neighbors; on a hit with stage 2: the served points
    std::vector<double> features;   // 7
    double t_knn = 0, t_balls = 0, t_shell = 0, t_model = 0, t_serve = 0;   // seconds
};

class Core {
public:
    Core(int dim, int k, int shell_balls, int M, int ef_construction, size_t capacity, int seed, bool graph)
        : d_(dim), k_(k), shell_balls_(shell_balls), M_(M), efc_(ef_construction), seed_(seed), graph_on_(graph),
          space_(dim) {
        cap_ = std::max<size_t>(capacity, 1024);
        if (graph_on_) hnsw_.reset(new hnswlib::HierarchicalNSW<float>(&space_, cap_, M_, efc_, seed_));
        set_n_balls(DEFAULT_BALLS);
    }

    // ---------------------------------------------------------------- model / settings
    void set_model(std::vector<double> mu, std::vector<double> sd, std::vector<double> coef, double b) {
        if ((int)mu.size() != nfeat_ || (int)sd.size() != nfeat_ || (int)coef.size() != nfeat_)
            throw std::invalid_argument("model needs 2 * n_balls + 1 features");
        mu_ = mu; sd_ = sd; coef_ = coef; b_ = b;
    }
    void set_shell_balls(int n) { shell_balls_ = n; }
    // best-fitting balls whose offset and size are model features (default 3: 7 features); resets the model
    void set_n_balls(int n) {
        n_balls_ = std::max(n, 1);
        nfeat_ = 2 * n_balls_ + 1;
        ball_m_ = std::max(ball_m_, n_balls_);
        mu_.assign(nfeat_, 0.0);
        sd_.assign(nfeat_, 1.0);
        coef_.assign(nfeat_, 0.0);
    }
    void set_sample_rate(double p) { sample_p_ = p; }
    void set_scan_frac(double f) { scan_frac_ = f; scan_thr_ = f >= 1.0 ? 0xFFFFFFFFu : (uint32_t)(f * 4294967296.0); }

    py::tuple live_samples() const {
        std::vector<int> slots;
        std::vector<i64> ids;
        for (size_t s = 0; s < sid_.size(); ++s)
            if (sref_[s] > 0 && !scached_[s]) { slots.push_back((int)s); ids.push_back(sid_[s]); }
        return py::make_tuple(py::array_t<int>(slots.size(), slots.data()), py::array_t<i64>(ids.size(), ids.data()));
    }

    void set_shell_index(py::array_t<float, py::array::c_style | py::array::forcecast> cent,
                         py::array_t<float, py::array::c_style | py::array::forcecast> rad,
                         py::array_t<int, py::array::c_style | py::array::forcecast> start,
                         py::array_t<int, py::array::c_style | py::array::forcecast> slots) {
        if (cent.ndim() != 2 || cent.shape(1) != d_ || rad.shape(0) != cent.shape(0) || start.shape(0) != cent.shape(0) + 1)
            throw std::invalid_argument("shell index shapes");
        sidx_c_ = (int)cent.shape(0);
        sidx_cent_.assign(cent.data(), cent.data() + cent.size());
        sidx_rad_.assign(rad.data(), rad.data() + rad.size());
        sidx_start_.assign(start.data(), start.data() + start.size());
        sidx_slots_.assign(slots.data(), slots.data() + slots.size());
        sidx_on_ = true;
        sidx_valid_ = true;
    }
    void clear_shell_index() { sidx_on_ = sidx_valid_ = false; sidx_c_ = 0; }
    bool shell_index_valid() const { return sidx_valid_; }
    py::dict shell_index_stats() const {
        py::dict d;
        d["lookups"] = sidx_lookups_.load();
        d["cells_scanned"] = sidx_cells_.load();
        d["samples_scanned"] = sidx_scanned_.load();
        d["stale_lookups"] = sidx_stale_.load();
        d["cells"] = sidx_c_;
        return d;
    }
    void reset_shell_index_stats() { sidx_lookups_ = sidx_cells_ = sidx_scanned_ = sidx_stale_ = 0; }

    // Shell samples as packed 4-bit codes (doc 9ai): sample values are lo + c * step per dimension (the
    // simulator's b-bit quantization); stored as two codes per byte instead of the decoded float32 values,
    // distances computed from the codes (identical counts, 1/8 of the memory read). Set before any sample.
    void set_quantizer(std::vector<double> lo, std::vector<double> hi, int bits) {
        if (!sid_.empty() && sslot_.size()) throw std::logic_error("set_quantizer: samples present");
        rq_ = false;
        if (bits != 4) { qpack_ = false; return; }
        if ((int)lo.size() != d_ || (int)hi.size() != d_) throw std::invalid_argument("quantizer dims");
        qpack_ = true;
        nb_ = (d_ + 1) / 2;
        qlo_.assign(d_, 0.f); qstep_.assign(d_, 0.f);
        for (int i = 0; i < d_; ++i) { qlo_[i] = (float)lo[i]; qstep_[i] = (float)(std::max(hi[i] - lo[i], 1e-12) / 15.0); }
        se_.assign(nb_, 0.f); so_.assign(nb_, 0.f);
        for (int j = 0; j < nb_; ++j) { se_[j] = qstep_[2 * j]; if (2 * j + 1 < d_) so_[j] = qstep_[2 * j + 1]; }
        sstore_.clear(); scode_.clear(); snorm_.clear(); sid_.clear(); sref_.clear(); scached_.clear(); sstamp_.clear(); sfree_.clear();
        sslot_.clear(); n_samp_eff_ = 0;
    }

    // How the balls of a request are found (doc 9ai): 0 = every entry, best fit (default); 1 = best fit among
    // the m nearest centers (graph over the centers at search list ef); 2 = the nearest centers themselves
    // (3 for the score features, shell_balls for the intruder count), no fit ordering
    // mode 3: the nearest centers by a full scan (the same features as mode 2, exact); in mode 2, caches of at
    // most scan_below entries are scanned too (a scan is cheaper than the graph there, doc 9ai)
    void set_ball_mode(int mode, int m, int ef, int scan_below) {
        ball_mode_ = mode; ball_m_ = std::max(m, n_balls_); ball_ef_ = std::max(ef, ball_m_); ball_scan_below_ = scan_below;
        if ((mode == 1 || mode == 2) && !cidx_) rebuild_center_index();
    }
    void set_threads(int n) { threads_ = std::max(1, n); }
    // hnswlib M of the graph over the entry centers (default 16)
    void set_center_m(int m) {
        center_m_ = std::max(m, 2);
        if (cidx_) rebuild_center_index();
    }
    // Cheap serving (doc 9an): a hit is answered with the k nearest among the members of the n best-fitting entries
    // (exact scan of at most n x K vectors) instead of a search over the whole cache (stage 2); ef1 = the stage-1
    // search list that serve() uses to find those entries. n = 0: stage 2 as before.
    void set_serve_balls(int n, int ef1) { serve_balls_ = std::max(n, 0); serve_ef1_ = ef1; }
    // 11-28 certified serving: a hit whose best-fitting entry has fit < 1, i.e. d(q, center) + nr < radius (nr = distance to the
    // k-th nearest cached vector stage 1 found), is served the exact k nearest among that entry's members (a scan of at most K
    // vectors): by the triangle inequality every database vector within nr of q lies within the radius of the center, so when the
    // entry holds its center's exact top-K the scan returns q's exact top-k. Other hits take stage 2 (ef2) as before.
    void set_serve_cert(bool on, int ef1) { serve_cert_ = on; serve_ef1_ = ef1; }
    // efConstruction of incremental graph inserts (an entry's ball; default 40, doc 9al: does the online graph degrade?)
    void set_insert_ef(int n) { inc_efc_ = std::max(n, 1); }

    // Exact-repeat fast path (doc 9ak): a request whose vector equals a cached entry's center (hash of the
    // bytes, then an exact compare) is served that entry's own k nearest ball members, skipping kNN, balls,
    // shell and model. With an exact backend that is the backend's own top-k for it (retention 1).
    void set_repeat_fast(bool on) {
        repeat_fast_ = on;
        chash_.clear();
        if (on) for (size_t r = 0; r < ec_.size(); ++r) chash_.emplace(vec_hash(&cstore_[r * d_]), ec_[r]);
    }

    // RaBitQ 1-bit shell codes (doc 9ak; Gao & Long, SIGMOD 2024, as ballfit_experiments.RaBitQ): with
    // centroid c and orthogonal P (rows of PT = columns of P), a sample o is stored as the signs of
    // u = P^T (o - c) / ||o - c|| (1 bit per dimension), ||o - c|| and <x, u> = sum |u_i| / sqrt(D); the
    // distance to a request q is estimated from <x, P^T (q - c)> (per-byte lookup tables, d / 8 adds per
    // sample). Replaces the packed 4-bit codes; set before any sample.
    void set_rabitq(std::vector<double> centroid, py::array_t<float, py::array::c_style | py::array::forcecast> PT) {
        if (!sid_.empty() && sslot_.size()) throw std::logic_error("set_rabitq: samples present");
        auto P = PT.unchecked<2>();
        if ((int)centroid.size() != d_ || P.shape(0) != d_ || P.shape(1) != d_) throw std::invalid_argument("rabitq dims");
        rq_ = true; qpack_ = false;
        rq_c_.assign(d_, 0.f);
        for (int i = 0; i < d_; ++i) rq_c_[i] = (float)centroid[i];
        rq_pt_.assign((size_t)d_ * d_, 0.f);
        for (int j = 0; j < d_; ++j) for (int i = 0; i < d_; ++i) rq_pt_[(size_t)j * d_ + i] = P(j, i);
        rq_nb_ = (d_ + 7) / 8;
        rq_isd_ = (float)(1.0 / std::sqrt((double)d_));
        sstore_.clear(); scode_.clear(); snorm_.clear(); sxo_.clear(); sid_.clear(); sref_.clear(); scached_.clear();
        sstamp_.clear(); sfree_.clear(); sslot_.clear(); n_samp_eff_ = 0;
    }

    // The backend's in-memory PQ codes as the shell (doc 9au; optional optimization): DiskANN keeps a PQ code
    // for every database vector in RAM. A shell sample is then just its id; its distance to a request is the
    // asymmetric PQ distance (a per-request table of M x 256 chunk distances, one lookup per chunk). No shell
    // vectors are read or stored; memory per sample = one 4-byte id. Set before any sample.
    void set_pq(py::array_t<float, py::array::c_style | py::array::forcecast> pivots,
                std::vector<double> centroid, std::vector<long long> chunk_offsets,
                py::array_t<uint8_t, py::array::c_style> codes) {
        if (!sid_.empty() && sslot_.size()) throw std::logic_error("set_pq: samples present");
        auto P = pivots.unchecked<2>();
        if (P.shape(0) != 256 || P.shape(1) != d_ || (int)centroid.size() != d_) throw std::invalid_argument("pq dims");
        pq_ = true; qpack_ = false; rq_ = false;
        pq_piv_.assign((size_t)256 * d_, 0.f);
        for (int j = 0; j < 256; ++j) for (int i = 0; i < d_; ++i) pq_piv_[(size_t)j * d_ + i] = P(j, i);
        pq_cen_.assign(d_, 0.f);
        for (int i = 0; i < d_; ++i) pq_cen_[i] = (float)centroid[i];
        pq_chunk_.assign(chunk_offsets.begin(), chunk_offsets.end());
        pq_M_ = (int)pq_chunk_.size() - 1;
        if (codes.ndim() != 2 || codes.shape(1) != pq_M_) throw std::invalid_argument("pq codes shape");
        pq_codes_ref_ = codes;                       // keep the numpy buffer alive (no copy)
        pq_codes_ = codes.data();
        pq_n_ = (size_t)codes.shape(0);
        sstore_.clear(); scode_.clear(); snorm_.clear(); sid_.clear(); sref_.clear(); scached_.clear(); sstamp_.clear();
        sfree_.clear(); sslot_.clear(); n_samp_eff_ = 0;
    }

    // ---------------------------------------------------------------- cached vectors
    // ids may already be cached (refcount + 1); vecs: one row per id
    void add_cached(py::array_t<i64, py::array::c_style | py::array::forcecast> ids,
                    py::array_t<float, py::array::c_style | py::array::forcecast> vecs) {
        auto I = ids.unchecked<1>();
        auto V = vecs.unchecked<2>();
        if (V.shape(0) != I.shape(0) || V.shape(1) != d_) throw std::invalid_argument("vecs shape");
        std::vector<std::pair<i64, int>> fresh;      // (id, slot) needing a graph insert
        for (ssize_t j = 0; j < I.shape(0); ++j) {
            i64 id = I(j);
            auto it = vslot_.find(id);
            int s;
            if (it == vslot_.end()) {
                s = new_vslot(id, &V(j, 0));
                fresh.push_back({id, s});
            } else {
                s = it->second;
            }
            if (vref_[s]++ == 0) {
                ++n_cached_;
                on_cached_change(id, true);
                if (it != vslot_.end() && graph_on_) {    // revived: was evicted, still in the graph
                    if (in_graph_[s]) { hnsw_->unmarkDelete((size_t)id); --n_deleted_; }
                    else fresh.push_back({id, s});
                }
            }
        }
        graph_insert(fresh);
    }

    void remove_cached(py::array_t<i64, py::array::c_style | py::array::forcecast> ids) {
        auto I = ids.unchecked<1>();
        for (ssize_t j = 0; j < I.shape(0); ++j) drop_vector(I(j));
    }

    // ---------------------------------------------------------------- shell samples
    void add_samples(py::array_t<i64, py::array::c_style | py::array::forcecast> ids,
                     py::array_t<float, py::array::c_style | py::array::forcecast> vecs) {
        auto I = ids.unchecked<1>();
        auto V = vecs.unchecked<2>();
        if (pq_) {                                   // ids only (vecs may be empty)
            for (ssize_t j = 0; j < I.shape(0); ++j) add_sample(I(j), nullptr);
            return;
        }
        if (V.shape(0) != I.shape(0) || V.shape(1) != d_) throw std::invalid_argument("sample vecs shape");
        for (ssize_t j = 0; j < I.shape(0); ++j) add_sample(I(j), &V(j, 0));
    }

    void remove_samples(py::array_t<i64, py::array::c_style | py::array::forcecast> ids) {
        auto I = ids.unchecked<1>();
        for (ssize_t j = 0; j < I.shape(0); ++j) drop_sample(I(j));
    }

    // ---------------------------------------------------------------- entries
    // center: the entry's query vector; ball: its cached ids (added to the cached set here); shell: sample
    // ids (with their stored vectors in shell_vecs; added to the sample pool here)
    void add_entry(i64 c, py::array_t<float, py::array::c_style | py::array::forcecast> center, double radius,
                   py::array_t<i64, py::array::c_style | py::array::forcecast> ball,
                   py::array_t<float, py::array::c_style | py::array::forcecast> ball_vecs,
                   py::array_t<i64, py::array::c_style | py::array::forcecast> shell,
                   py::array_t<float, py::array::c_style | py::array::forcecast> shell_vecs, double t) {
        if (crow_.count(c)) throw std::invalid_argument("entry exists");
        auto C = center.unchecked<1>();
        if (C.shape(0) != d_) throw std::invalid_argument("center dim");
        add_cached(ball, ball_vecs);
        add_samples(shell, shell_vecs);
        int r = (int)ec_.size();
        crow_[c] = r;
        ec_.push_back(c);
        cstore_.insert(cstore_.end(), &C(0), &C(0) + d_);
        radius_.push_back(std::max(radius, EPS));
        auto B = ball.unchecked<1>();
        std::vector<i64> bv(B.shape(0));
        for (ssize_t j = 0; j < B.shape(0); ++j) { bv[j] = B(j); holders_[B(j)].push_back(c); }
        eball_.push_back(std::move(bv));
        {
            std::vector<int> sl(B.shape(0));
            for (ssize_t j = 0; j < B.shape(0); ++j) sl[j] = vslot_.at(B(j));
            eslot_.push_back(std::move(sl));
        }
        auto S = shell.unchecked<1>();
        std::vector<int> sv(S.shape(0));
        for (ssize_t j = 0; j < S.shape(0); ++j) sv[j] = sslot_.at(S(j));
        eshell_.push_back(std::move(sv));
        std::vector<i64> sid(S.shape(0));
        for (ssize_t j = 0; j < S.shape(0); ++j) sid[j] = S(j);
        eshell_ids_.push_back(std::move(sid));
        used_.push_back(t);
        if (cidx_) center_insert(c, &C(0));
        if (repeat_fast_) chash_.emplace(vec_hash(&C(0)), c);
    }

    void remove_entry(i64 c) {
        auto it = crow_.find(c);
        if (it == crow_.end()) throw std::invalid_argument("no such entry");
        int r = it->second, last = (int)ec_.size() - 1;
        if (repeat_fast_) {
            auto range = chash_.equal_range(vec_hash(&cstore_[(size_t)r * d_]));
            for (auto h = range.first; h != range.second; ++h) if (h->second == c) { chash_.erase(h); break; }
        }
        for (i64 v : eball_[r]) {
            auto& h = holders_[v];
            h.erase(std::find(h.begin(), h.end(), c));
            if (h.empty()) holders_.erase(v);
            drop_vector(v);
        }
        for (i64 s : eshell_ids_[r]) drop_sample(s);
        if (r != last) {
            std::copy(cstore_.begin() + (size_t)last * d_, cstore_.begin() + (size_t)(last + 1) * d_,
                      cstore_.begin() + (size_t)r * d_);
            radius_[r] = radius_[last];
            ec_[r] = ec_[last];
            eball_[r] = std::move(eball_[last]);
            eslot_[r] = std::move(eslot_[last]);
            eshell_[r] = std::move(eshell_[last]);
            eshell_ids_[r] = std::move(eshell_ids_[last]);
            used_[r] = used_[last];
            crow_[ec_[r]] = r;
        }
        cstore_.resize((size_t)last * d_);
        radius_.pop_back(); ec_.pop_back(); eball_.pop_back(); eslot_.pop_back(); eshell_.pop_back(); eshell_ids_.pop_back();
        used_.pop_back();
        crow_.erase(c);
        if (cidx_) {
            cidx_->markDelete((size_t)c);
            ++c_deleted_;
            if (c_deleted_ > 1000 && c_deleted_ > ec_.size() / 2) rebuild_center_index();
        }
    }

    // 11-26: change an entry in place (database inserts / deletes, a new sampling rate): the ball / sample ids that joined
    // (with their vectors) and left, the new radius. Only the differences touch refcounts, the graph and the sample pool.
    void update_entry(i64 c, double radius,
                      py::array_t<i64, py::array::c_style | py::array::forcecast> ball_add,
                      py::array_t<float, py::array::c_style | py::array::forcecast> ball_add_vecs,
                      py::array_t<i64, py::array::c_style | py::array::forcecast> ball_rem,
                      py::array_t<i64, py::array::c_style | py::array::forcecast> shell_add,
                      py::array_t<float, py::array::c_style | py::array::forcecast> shell_add_vecs,
                      py::array_t<i64, py::array::c_style | py::array::forcecast> shell_rem) {
        auto it = crow_.find(c);
        if (it == crow_.end()) throw std::invalid_argument("no such entry");
        int r = it->second;
        radius_[r] = std::max(radius, EPS);
        add_cached(ball_add, ball_add_vecs);
        add_samples(shell_add, shell_add_vecs);
        auto BA = ball_add.unchecked<1>();
        for (ssize_t j = 0; j < BA.shape(0); ++j) { eball_[r].push_back(BA(j)); holders_[BA(j)].push_back(c); }
        auto BR = ball_rem.unchecked<1>();
        for (ssize_t j = 0; j < BR.shape(0); ++j) {
            i64 v = BR(j);
            auto& eb = eball_[r];
            auto pos = std::find(eb.begin(), eb.end(), v);
            if (pos == eb.end()) throw std::invalid_argument("ball vector not in entry");
            *pos = eb.back(); eb.pop_back();
            auto& h = holders_[v];
            h.erase(std::find(h.begin(), h.end(), c));
            if (h.empty()) holders_.erase(v);
            drop_vector(v);
        }
        auto SA = shell_add.unchecked<1>();
        for (ssize_t j = 0; j < SA.shape(0); ++j) eshell_ids_[r].push_back(SA(j));
        auto SR = shell_rem.unchecked<1>();
        for (ssize_t j = 0; j < SR.shape(0); ++j) {
            i64 v = SR(j);
            auto& es = eshell_ids_[r];
            auto pos = std::find(es.begin(), es.end(), v);
            if (pos == es.end()) throw std::invalid_argument("sample not in entry");
            *pos = es.back(); es.pop_back();
            drop_sample(v);
        }
        eslot_[r].resize(eball_[r].size());
        for (size_t j = 0; j < eball_[r].size(); ++j) eslot_[r][j] = vslot_.at(eball_[r][j]);
        eshell_[r].resize(eshell_ids_[r].size());
        for (size_t j = 0; j < eshell_ids_[r].size(); ++j) eshell_[r][j] = sslot_.at(eshell_ids_[r][j]);
    }

    void center_insert(i64 c, const float* v) {
        if (cidx_labels_.count(c)) { cidx_->unmarkDelete((size_t)c); --c_deleted_; return; }
        if (cidx_->getCurrentElementCount() + 1 > ccap_) { ccap_ *= 2; cidx_->resizeIndex(ccap_); }
        cidx_->addPoint(v, (size_t)c);
        cidx_labels_.insert(c);
    }

    void rebuild_center_index() {
        ccap_ = std::max<size_t>(2 * ec_.size() + 1024, 4096);
        cidx_.reset(new hnswlib::HierarchicalNSW<float>(&space_, ccap_, center_m_, 100, seed_));
        cidx_labels_.clear();
        c_deleted_ = 0;
        for (size_t r = 0; r < ec_.size(); ++r) center_insert(ec_[r], &cstore_[r * d_]);
    }

    bool has_entry(i64 c) const { return crow_.count(c) > 0; }

    // ---------------------------------------------------------------- LRU bookkeeping
    void mark_used(py::array_t<i64, py::array::c_style | py::array::forcecast> ids, double t) {
        auto I = ids.unchecked<1>();
        for (ssize_t j = 0; j < I.shape(0); ++j) {
            auto it = holders_.find(I(j));
            if (it == holders_.end()) continue;
            for (i64 c : it->second) used_[crow_[c]] = t;
        }
    }
    void set_used(i64 c, double t) { used_[crow_.at(c)] = t; }
    double last_used(i64 c) const { return used_[crow_.at(c)]; }
    // entry centers, least recently used first
    std::vector<i64> lru_order() const {
        std::vector<int> idx(ec_.size());
        for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return used_[a] < used_[b]; });
        std::vector<i64> out(idx.size());
        for (size_t i = 0; i < idx.size(); ++i) out[i] = ec_[idx[i]];
        return out;
    }

    // ---------------------------------------------------------------- sizes
    size_t n_cached() const { return n_cached_; }
    size_t n_samples() const { return n_samp_eff_; }      // samples whose id is not cached
    size_t n_entries() const { return ec_.size(); }
    double memory(int bits) const {
        if (pq_) return (double)n_cached_ + (double)n_samp_eff_ / (double)d_;   // a 4-byte id per sample
        return (double)n_cached_ + (double)n_samp_eff_ * bits / 32.0;
    }
    size_t graph_elements() const { return hnsw_ ? hnsw_->getCurrentElementCount() : 0; }
    // Bytes of an hnswlib graph without the vectors: per element the level-0 link list and the label, the label map node
    // (key, value, next pointer, bucket pointer) and the level, plus the upper-level link lists, measured from the index's
    // own sizes. Elements marked deleted are not counted (a real cache compacts them).
    static constexpr double kMapAndLevelBytes = 36.0;
    static double graph_bytes_of(const hnswlib::HierarchicalNSW<float>* h, size_t deleted) {
        if (!h) return 0.0;
        size_t n = h->cur_element_count;
        if (n == 0) return 0.0;
        double total = (double)n * ((double)(h->size_links_level0_ + sizeof(hnswlib::labeltype)) + kMapAndLevelBytes);
        for (size_t i = 0; i < n; ++i) total += (double)h->element_levels_[i] * (double)h->size_links_per_element_;
        return total * (double)(n > deleted ? n - deleted : 0) / (double)n;
    }
    double graph_bytes() const { return graph_bytes_of(hnsw_.get(), n_deleted_); }
    double center_graph_bytes() const { return graph_bytes_of(cidx_.get(), c_deleted_); }
    // The n entry centers nearest to x by the center graph at search list ef (finding the entries an inserted vector may
    // fall into, without a scan of every center).
    std::vector<i64> center_search(py::array_t<float, py::array::c_style | py::array::forcecast> x, int n, int ef) {
        if (!cidx_) throw std::logic_error("no graph over the centers (--core-ball-mode fit-m or near)");
        if (ec_.empty()) return {};
        cidx_->setEf(std::max<size_t>((size_t)ef, (size_t)n));
        auto pq = cidx_->searchKnn(x.data(), std::max<size_t>(1, std::min<size_t>((size_t)n, ec_.size())));
        std::vector<i64> out;
        while (!pq.empty()) { out.push_back((i64)pq.top().second); pq.pop(); }
        std::reverse(out.begin(), out.end());
        return out;
    }
    size_t dead_slots() const { return vid_.size() - vfree_.size() - n_cached_; }
    size_t graph_deleted() const { return n_deleted_; }
    std::vector<i64> entries() const { return ec_; }
    std::vector<i64> cached_ids() const {
        std::vector<i64> out;
        out.reserve(n_cached_);
        for (size_t s = 0; s < vid_.size(); ++s) if (vref_[s] > 0) out.push_back(vid_[s]);
        return out;
    }
    double radius(i64 c) const { return radius_[crow_.at(c)]; }

    // rebuild the graph over the live cached vectors (background work in a real system)
    void rebuild_index(int threads) {
        cap_ = std::max<size_t>(cap_, 2 * n_cached_ + 1024);
        if (graph_on_) hnsw_.reset(new hnswlib::HierarchicalNSW<float>(&space_, cap_, M_, efc_, seed_));
        std::fill(in_graph_.begin(), in_graph_.end(), 0);
        n_deleted_ = 0;
        for (size_t s = 0; s < vid_.size(); ++s)          // evicted vectors leave the store
            if (vref_[s] == 0 && vid_[s] >= 0) { vslot_.erase(vid_[s]); vid_[s] = -1; vfree_.push_back((int)s); }
        std::vector<std::pair<i64, int>> all;
        for (size_t s = 0; s < vid_.size(); ++s) if (vref_[s] > 0) all.push_back({vid_[s], (int)s});
        int keep = threads_;
        threads_ = std::max(1, threads);
        graph_insert(all);
        threads_ = keep;
    }

    // ---------------------------------------------------------------- request path
    LookupResult lookup(py::array_t<float, py::array::c_style | py::array::forcecast> x, double lam, int ef1, int ef2) {
        auto X = x.unchecked<1>();
        if (X.shape(0) != d_) throw std::invalid_argument("query dim");
        return lookup_ptr(&X(0), lam, ef1, ef2, threads_);
    }

    // a batch with no cache change in between (static caches, headline batches): parallel over queries
    py::tuple lookup_batch(py::array_t<float, py::array::c_style | py::array::forcecast> xs, double lam, int ef1, int ef2) {
        auto Xs = xs.unchecked<2>();
        if (Xs.shape(1) != d_) throw std::invalid_argument("query dim");
        ssize_t n = Xs.shape(0);
        std::vector<LookupResult> res(n);
        const float* base = &Xs(0, 0);
        {
            py::gil_scoped_release nogil;
            // phase 1: decisions (stage 1); hnswlib's search list is global, so it is set once per phase
            if (ef1 > 0) hnsw_->setEf(std::max(ef1, k_));
            if (cidx_ && ball_mode_ > 0) cidx_->setEf(std::max<size_t>(ball_ef_, std::max<size_t>(ball_m_, std::max(n_balls_, shell_balls_))));
            parallel_for(n, threads_, [&](ssize_t i) { res[i] = lookup_ptr(base + i * d_, lam, ef1, 0, 1, true, true); });
            // phase 2: served points of the hits (stage 2); exact repeats keep the fast path's answer
            if (ef2 > 0 && serve_balls_ == 0) {
                hnsw_->setEf(std::max(ef2, k_));
                parallel_for(n, threads_, [&](ssize_t i) {
                    if (!res[i].hit || res[i].fast || res[i].cert) return;
                    std::vector<std::pair<float, i64>> nn2;
                    graph_knn(base + i * d_, ef2, nn2, true);
                    if ((int)nn2.size() < k_) res[i].hit = false;
                    else for (int j = 0; j < k_; ++j) res[i].near[j] = nn2[j].second;
                });
            }
        }
        py::array_t<bool> hit(n), fast(n);
        py::array_t<double> score(n), nr(n);
        py::array_t<i64> near({(ssize_t)n, (ssize_t)k_});
        py::array_t<double> feat({(ssize_t)n, (ssize_t)nfeat_});
        auto H = hit.mutable_unchecked<1>(); auto S = score.mutable_unchecked<1>(); auto R = nr.mutable_unchecked<1>();
        auto N = near.mutable_unchecked<2>(); auto F = feat.mutable_unchecked<2>(); auto FA = fast.mutable_unchecked<1>();
        for (ssize_t i = 0; i < n; ++i) {
            H(i) = res[i].hit; S(i) = res[i].score; R(i) = res[i].nr; FA(i) = res[i].fast;
            for (int j = 0; j < k_; ++j) N(i, j) = j < (int)res[i].near.size() ? res[i].near[j] : -1;
            for (int j = 0; j < nfeat_; ++j) F(i, j) = res[i].features[j];
        }
        return py::make_tuple(hit, score, near, nr, feat, fast);
    }

    // stage 2 alone (labels of misses need the would-be served answer)
    std::vector<i64> serve(py::array_t<float, py::array::c_style | py::array::forcecast> x, int ef2) {
        auto X = x.unchecked<1>();
        if (serve_balls_ > 0 || serve_cert_) {   // the answer a hit would get: run the request path with every request a hit
            LookupResult r = lookup_ptr(&X(0), -std::numeric_limits<double>::infinity(), serve_ef1_, serve_cert_ ? ef2 : 0, threads_);
            return r.near;
        }
        std::vector<std::pair<float, i64>> nn;
        if (ef2 > 0) graph_knn(&X(0), ef2, nn); else exact_knn(&X(0), nn, threads_);
        std::vector<i64> out;
        for (auto& p : nn) out.push_back(p.second);
        return out;
    }

private:
    // ---------------------------------------------------------------- vector / sample slots
    int new_vslot(i64 id, const float* v) {
        int s;
        if (!vfree_.empty()) { s = vfree_.back(); vfree_.pop_back(); vid_[s] = id; vref_[s] = 0; in_graph_[s] = 0;
                               std::copy(v, v + d_, vstore_.begin() + (size_t)s * d_); }
        else { s = (int)vid_.size(); vid_.push_back(id); vref_.push_back(0); in_graph_.push_back(0);
               vstore_.insert(vstore_.end(), v, v + d_); }
        vslot_[id] = s;
        return s;
    }

    void drop_vector(i64 id) {
        auto it = vslot_.find(id);
        if (it == vslot_.end()) throw std::invalid_argument("vector not cached");
        int s = it->second;
        if (vref_[s] <= 0) throw std::logic_error("vector refcount");
        if (--vref_[s] == 0) {
            --n_cached_;
            on_cached_change(id, false);
            if (graph_on_ && in_graph_[s]) { hnsw_->markDelete((size_t)id); ++n_deleted_; }
            // the slot keeps the vector (and the graph node) for a cheap revival; a rebuild drops it
        }
    }

    void encode(const float* v, uint8_t* out) const {
        for (int j = 0; j < nb_; ++j) {
            int c0 = (int)std::lrint((v[2 * j] - qlo_[2 * j]) / qstep_[2 * j]);
            int c1 = 2 * j + 1 < d_ ? (int)std::lrint((v[2 * j + 1] - qlo_[2 * j + 1]) / qstep_[2 * j + 1]) : 0;
            c0 = std::min(std::max(c0, 0), 15); c1 = std::min(std::max(c1, 0), 15);
            out[j] = (uint8_t)(c0 | (c1 << 4));
        }
    }

    float decoded_norm(const uint8_t* c) const {
        float acc = 0.f;
        for (int j = 0; j < nb_; ++j) {
            float v0 = qlo_[2 * j] + qstep_[2 * j] * (float)(c[j] & 15);
            acc += v0 * v0;
            if (2 * j + 1 < d_) { float v1 = qlo_[2 * j + 1] + qstep_[2 * j + 1] * (float)(c[j] >> 4); acc += v1 * v1; }
        }
        return acc;
    }

    void add_sample(i64 id, const float* v) {
        auto it = sslot_.find(id);
        int s;
        if (it == sslot_.end()) {
            if (!sfree_.empty()) { s = sfree_.back(); sfree_.pop_back(); sid_[s] = id; sref_[s] = 0; sstamp_[s] = 0; }
            else { s = (int)sid_.size(); sid_.push_back(id); sref_.push_back(0); scached_.push_back(0); sstamp_.push_back(0); }
            store_sample(s, v);
            sslot_[id] = s;
            auto vt = vslot_.find(id);
            scached_[s] = (vt != vslot_.end() && vref_[vt->second] > 0) ? 1 : 0;
        } else {
            s = it->second;
        }
        if (sref_[s]++ == 0) {
            sidx_valid_ = false;
            if (!scached_[s]) ++n_samp_eff_;
        }
    }

    // the sample's stored form in slot s: packed 4-bit codes + decoded norm, RaBitQ bits + norm + <x, u>, or float32
    void store_sample(int s, const float* v) {
        size_t n = (size_t)s + 1;
        if (pq_) {
            if ((size_t)sid_[s] >= pq_n_) throw std::invalid_argument("pq: id out of range");
            return;
        }
        if (qpack_) {
            if (scode_.size() < n * nb_) scode_.resize(n * nb_);
            if (snorm_.size() < n) snorm_.resize(n);
            encode(v, &scode_[(size_t)s * nb_]);
            snorm_[s] = decoded_norm(&scode_[(size_t)s * nb_]);
        } else if (rq_) {
            if (scode_.size() < n * rq_nb_) scode_.resize(n * rq_nb_);
            if (snorm_.size() < n) { snorm_.resize(n); sxo_.resize(n); }
            std::vector<float> r(d_);
            double rn = 0.0;
            for (int i = 0; i < d_; ++i) { r[i] = v[i] - rq_c_[i]; rn += (double)r[i] * r[i]; }
            rn = std::sqrt(rn);
            uint8_t* c = &scode_[(size_t)s * rq_nb_];
            std::fill(c, c + rq_nb_, 0);
            double ax = 0.0;
            for (int j = 0; j < d_; ++j) {
                float u = 0.f;
                const float* pj = &rq_pt_[(size_t)j * d_];
#pragma omp simd reduction(+ : u)
                for (int i = 0; i < d_; ++i) u += pj[i] * r[i];
                if (u >= 0.f) c[j >> 3] |= (uint8_t)(1u << (j & 7));
                ax += std::fabs((double)u);
            }
            snorm_[s] = (float)rn;
            // <x, u> with u = P^T r / ||r|| and x = sign(u) / sqrt(D)
            sxo_[s] = rn > EPS ? (float)(ax / rn / std::sqrt((double)d_)) : 1.f;
        } else {
            if (sstore_.size() < n * d_) sstore_.resize(n * d_);
            std::copy(v, v + d_, sstore_.begin() + (size_t)s * d_);
        }
    }

    void drop_sample(i64 id) {
        auto it = sslot_.find(id);
        if (it == sslot_.end()) throw std::invalid_argument("sample not present");
        int s = it->second;
        if (--sref_[s] == 0) {
            sidx_valid_ = false;
            if (!scached_[s]) --n_samp_eff_;
            sslot_.erase(it);
            sfree_.push_back(s);
        }
    }

    void on_cached_change(i64 id, bool cached) {
        auto it = sslot_.find(id);
        if (it == sslot_.end()) return;
        int s = it->second;
        if (sref_[s] > 0 && scached_[s] != (cached ? 1 : 0)) sidx_valid_ = false;
        scached_[s] = cached ? 1 : 0;
        if (sref_[s] > 0) n_samp_eff_ += cached ? -1 : 1;
    }

    // ---------------------------------------------------------------- graph
    void graph_insert(const std::vector<std::pair<i64, int>>& items) {
        if (items.empty() || !graph_on_) return;      // exact mode (headline): no graph to maintain
        size_t need = hnsw_->getCurrentElementCount() + items.size();
        if (need > cap_) { cap_ = std::max(need, 2 * cap_); hnsw_->resizeIndex(cap_); }
        // bulk builds (warm-up, rebuilds) at ef_construction; incremental inserts (an entry's ball) at 40, as
        // the Python harness did (2x cheaper, measured 11-11): background work either way
        hnsw_->ef_construction_ = std::max<size_t>(items.size() > 256 ? (size_t)efc_ : std::min(inc_efc_, efc_), (size_t)M_);
        auto add = [&](ssize_t j) {
            hnsw_->addPoint(&vstore_[(size_t)items[j].second * d_], (size_t)items[j].first);
            in_graph_[items[j].second] = 1;
        };
        static const bool seq_build = std::getenv("CORE_SEQ_BUILD") != nullptr;      // diagnostic: deterministic sequential build
        if (threads_ > 1 && items.size() > 256 && !seq_build) {
            py::gil_scoped_release nogil;
            parallel_for((ssize_t)items.size(), threads_, add);
        } else {
            for (ssize_t j = 0; j < (ssize_t)items.size(); ++j) add(j);
        }
    }

    void graph_knn(const float* x, int ef, std::vector<std::pair<float, i64>>& out, bool ef_set = false) const {
        if (!ef_set) hnsw_->setEf(std::max(ef, k_));
        auto pq = hnsw_->searchKnn(x, k_);
        out.resize(pq.size());
        for (int i = (int)pq.size() - 1; i >= 0; --i) { out[i] = {pq.top().first, (i64)pq.top().second}; pq.pop(); }
    }

    void exact_knn(const float* x, std::vector<std::pair<float, i64>>& out, int threads) const {
        size_t n = vid_.size();
        auto scan = [&](size_t lo, size_t hi, std::vector<std::pair<float, i64>>& heap) {
            for (size_t s = lo; s < hi; ++s) {
                if (vref_[s] <= 0) continue;
                float dd = l2sq(x, &vstore_[s * d_], d_);
                if ((int)heap.size() < k_) { heap.push_back({dd, vid_[s]}); std::push_heap(heap.begin(), heap.end()); }
                else if (dd < heap.front().first) {
                    std::pop_heap(heap.begin(), heap.end()); heap.back() = {dd, vid_[s]}; std::push_heap(heap.begin(), heap.end());
                }
            }
        };
        std::vector<std::pair<float, i64>> heap;
        if (threads > 1 && n > 20000) {
            std::vector<std::vector<std::pair<float, i64>>> parts(threads);
            std::vector<std::thread> th;
            for (int t = 0; t < threads; ++t)
                th.emplace_back([&, t] { scan(n * t / threads, n * (t + 1) / threads, parts[t]); });
            for (auto& h : th) h.join();
            for (auto& p : parts) for (auto& e : p) {
                if ((int)heap.size() < k_) { heap.push_back(e); std::push_heap(heap.begin(), heap.end()); }
                else if (e.first < heap.front().first) {
                    std::pop_heap(heap.begin(), heap.end()); heap.back() = e; std::push_heap(heap.begin(), heap.end());
                }
            }
        } else {
            scan(0, n, heap);
        }
        std::sort(heap.begin(), heap.end());
        out = heap;
    }

    // ---------------------------------------------------------------- one lookup
    // full: compute the features even for an exact repeat (batch lookups: the controllers fit / calibrate on
    // them); the decision, score and served answer of an exact repeat are the fast path's either way
    LookupResult lookup_ptr(const float* x, double lam, int ef1, int ef2, int threads, bool ef_set = false,
                            bool full = false) {
        LookupResult r;
        r.features.assign(nfeat_, POOR_FIT);
        double t0 = now_s();
        int fe = (repeat_fast_ && n_cached_ >= (size_t)k_) ? fast_row(x) : -1;
        if (fe >= 0 && !full) {
            fast_answer(x, fe, r, lam);
            r.t_serve = now_s() - t0;
            return r;
        }
        LookupResult res = lookup_full(x, lam, ef1, ef2, threads, ef_set);
        if (fe >= 0) fast_answer(x, fe, res, lam);
        return res;
    }

    // the k nearest among the members of the first m entries of `best` (rows): exact; too few members: keep the
    // stage-1 answer
    void union_serve(const float* x, const std::vector<int>& best, size_t m, LookupResult& r) const {
        // members' slots are stored per entry (stable while referenced); dedupe by a stamp per slot
        std::vector<int> slots;
        // thread-local stamps (batch lookups run requests in parallel); the counter is global so cores never clash
        thread_local std::vector<uint32_t> vstamp;
        static std::atomic<uint32_t> ctr(0);
        if (vstamp.size() < vid_.size()) vstamp.resize(vid_.size(), 0);
        uint32_t st = ++ctr;
        if (st == 0) { std::fill(vstamp.begin(), vstamp.end(), 0); st = ctr = 1; }
        for (size_t j = 0; j < std::min(m, best.size()); ++j)
            for (int sl : eslot_[best[j]])
                if (vstamp[sl] != st) { vstamp[sl] = st; slots.push_back(sl); }
        if ((int)slots.size() < k_) return;
        std::vector<std::pair<float, i64>> heap;
        heap.reserve(k_ + 1);
        for (int s : slots) {
            float dd = l2sq(x, &vstore_[(size_t)s * d_], d_);
            if ((int)heap.size() < k_) { heap.push_back({dd, vid_[s]}); std::push_heap(heap.begin(), heap.end()); }
            else if (dd < heap.front().first) {
                std::pop_heap(heap.begin(), heap.end()); heap.back() = {dd, vid_[s]}; std::push_heap(heap.begin(), heap.end());
            }
        }
        std::sort(heap.begin(), heap.end());
        r.near.resize(k_);
        for (int j = 0; j < k_; ++j) r.near[j] = heap[j].second;
    }

    // 11-28 certified serving: the exact k nearest among entry row e's members (slots: no id lookups)
    void ball_serve(const float* x, int e, LookupResult& r) const {
        const auto& sl = eslot_[e];
        std::vector<std::pair<float, i64>> dv(sl.size());
        for (size_t j = 0; j < sl.size(); ++j) dv[j] = {l2sq(x, &vstore_[(size_t)sl[j] * d_], d_), vid_[sl[j]]};
        std::partial_sort(dv.begin(), dv.begin() + k_, dv.end());
        r.near.resize(k_);
        for (int j = 0; j < k_; ++j) r.near[j] = dv[j].second;
    }

    // the entry (row) whose center equals x, or -1
    int fast_row(const float* x) const {
        auto range = chash_.equal_range(vec_hash(x));
        for (auto h = range.first; h != range.second; ++h) {
            int r = crow_.at(h->second);
            if (std::memcmp(x, &cstore_[(size_t)r * d_], sizeof(float) * d_) == 0 && (int)eball_[r].size() >= k_)
                return r;
        }
        return -1;
    }

    // serve entry row e's own k nearest ball members (exact distances over the ball)
    void fast_answer(const float* x, int e, LookupResult& r, double lam) const {
        const auto& ball = eball_[e];
        std::vector<std::pair<float, i64>> dv(ball.size());
        for (size_t j = 0; j < ball.size(); ++j)
            dv[j] = {l2sq(x, &vstore_[(size_t)vslot_.at(ball[j]) * d_], d_), ball[j]};
        std::partial_sort(dv.begin(), dv.begin() + k_, dv.end());
        r.near.resize(k_);
        for (int j = 0; j < k_; ++j) r.near[j] = dv[j].second;
        r.nr = std::sqrt(std::max((double)dv[k_ - 1].first, 0.0)) + EPS;
        r.fast = true;
        r.score = FAST_SCORE;
        r.hit = std::isinf(lam) && lam < 0 ? true : (std::isfinite(lam) && FAST_SCORE >= lam);
    }

    uint64_t vec_hash(const float* x) const {
        // FNV-1a style over 64-bit words of the vector's bytes
        const unsigned char* b = reinterpret_cast<const unsigned char*>(x);
        size_t n = sizeof(float) * (size_t)d_;
        uint64_t h = 1469598103934665603ULL;
        size_t i = 0;
        for (; i + 8 <= n; i += 8) { uint64_t w; std::memcpy(&w, b + i, 8); h = (h ^ w) * 1099511628211ULL; h ^= h >> 29; }
        for (; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
        return h;
    }

    LookupResult lookup_full(const float* x, double lam, int ef1, int ef2, int threads, bool ef_set) {
        LookupResult r;
        r.features.assign(nfeat_, POOR_FIT);
        double t0 = now_s();
        std::vector<std::pair<float, i64>> nn;
        if (n_cached_ < (size_t)k_) {        // fewer than k cached vectors: nothing can be served (scored as the simulator)
            r.features[nfeat_ - 1] = 0.0;
            r.score = model_score(r.features);
            return r;
        }
        if (ef1 > 0 && !graph_on_) throw std::invalid_argument("graph search on a core built without graph");
        if (ef1 > 0) graph_knn(x, ef1, nn, ef_set); else exact_knn(x, nn, threads);
        double t1 = now_s();
        r.near.resize(nn.size());
        for (size_t i = 0; i < nn.size(); ++i) r.near[i] = nn[i].second;
        if ((int)nn.size() < k_) { r.t_knn = t1 - t0; return r; }
        double nr = std::sqrt(std::max((double)nn.back().first, 0.0)) + EPS;
        r.nr = nr;
        // balls
        size_t ne = ec_.size();
        std::vector<double> fit(ne), de(ne);
        size_t nb = std::min<size_t>(n_balls_, ne);
        size_t ns = shell_balls_ > 0 ? std::min<size_t>(shell_balls_, ne) : 0;
        size_t sv = serve_balls_ > 0 ? std::min<size_t>(serve_balls_, ne) : 0;
        size_t top = std::max(std::max(nb, ns), sv);
        std::vector<int> best;
        auto by_fit = [&](int a, int b) { return fit[a] < fit[b] || (fit[a] == fit[b] && a < b); };
        if (ball_mode_ == 3 || (ball_mode_ == 2 && ne <= (size_t)ball_scan_below_)) {     // nearest by full scan
            for (size_t e = 0; e < ne; ++e) {
                de[e] = std::sqrt(std::max((double)l2sq(x, &cstore_[e * d_], d_), 0.0));
                fit[e] = (nr + de[e]) / radius_[e];
            }
            std::vector<int> idx(ne);
            for (size_t e = 0; e < ne; ++e) idx[e] = (int)e;
            auto by_d = [&](int a, int b) { return de[a] < de[b] || (de[a] == de[b] && a < b); };
            if (top < ne) std::nth_element(idx.begin(), idx.begin() + top, idx.end(), by_d);
            best.assign(idx.begin(), idx.begin() + top);
            std::sort(best.begin(), best.end(), by_d);
        } else if (ball_mode_ == 0 || !cidx_) {
            for (size_t e = 0; e < ne; ++e) {
                de[e] = std::sqrt(std::max((double)l2sq(x, &cstore_[e * d_], d_), 0.0));
                fit[e] = (nr + de[e]) / radius_[e];
            }
            std::vector<int> idx(ne);
            for (size_t e = 0; e < ne; ++e) idx[e] = (int)e;
            if (top < ne) std::nth_element(idx.begin(), idx.begin() + top, idx.end(), by_fit);
            best.assign(idx.begin(), idx.begin() + top);
            std::sort(best.begin(), best.end(), by_fit);
        } else {
            size_t want = ball_mode_ == 1 ? std::max<size_t>(ball_m_, top) : top;
            if (!ef_set) cidx_->setEf(std::max<size_t>(ball_ef_, want));
            auto pq = cidx_->searchKnn(x, std::min(want, ne));
            std::vector<int> cand;
            while (!pq.empty()) {
                int e = crow_.at((i64)pq.top().second);
                de[e] = std::sqrt(std::max((double)pq.top().first, 0.0));
                fit[e] = (nr + de[e]) / radius_[e];
                cand.push_back(e);
                pq.pop();
            }
            if (ball_mode_ == 1) std::sort(cand.begin(), cand.end(), by_fit);
            else std::sort(cand.begin(), cand.end(), [&](int a, int b) { return de[a] < de[b] || (de[a] == de[b] && a < b); });
            if (cand.size() > top) cand.resize(top);
            best = cand;
            nb = std::min(nb, best.size());
            ns = std::min(ns, best.size());
        }
        for (size_t j = 0; j < nb; ++j) {
            int e = best[j];
            r.features[2 * j] = de[e] / radius_[e];
            r.features[2 * j + 1] = nr / radius_[e];
        }
        double t2 = now_s();
        // shell
        float nr2 = (float)(nr * nr);
        int cnt = 0;
        QPrep qp;
        if (qpack_ || rq_ || pq_) qprep(x, qp);
        if (shell_balls_ <= 0 && sidx_valid_) {
            cnt = indexed_count(x, qp, nr, nr2);
        } else if (shell_balls_ <= 0) {
            if (sidx_on_) sidx_stale_.fetch_add(1, std::memory_order_relaxed);
            for (size_t s = 0; s < sid_.size(); ++s) {
                if (scan_frac_ < 1.0 && (uint32_t)((uint32_t)s * 2654435761u) > scan_thr_) continue;
                if (sref_[s] > 0 && !scached_[s] && sample_d2(x, qp, (int)s) < nr2) ++cnt;
            }
        } else if (!ef_set) {             // one lookup at a time: one stamp array
            uint32_t stamp = next_stamp();
            for (size_t j = 0; j < ns; ++j)
                for (int s : eshell_[best[j]]) {
                    if (sstamp_[s] == stamp) continue;
                    sstamp_[s] = stamp;
                    if (!scached_[s] && sample_d2(x, qp, s) < nr2) ++cnt;
                }
        } else {                          // parallel batch: local dedupe
            std::vector<int> sl;
            for (size_t j = 0; j < ns; ++j) sl.insert(sl.end(), eshell_[best[j]].begin(), eshell_[best[j]].end());
            std::sort(sl.begin(), sl.end());
            sl.erase(std::unique(sl.begin(), sl.end()), sl.end());
            for (int s : sl) if (!scached_[s] && sample_d2(x, qp, s) < nr2) ++cnt;
        }
        r.intruders = cnt;
        // 11-26: the feature is the ESTIMATED number of intruders, count / p (a sample of rate p), so it does not move when the sampling
        // rate does; without a sample (p ~ 0) the number is unknown: a large value (pessimistic)
        r.features[nfeat_ - 1] = std::log1p(sample_p_ > 1e-3 ? (double)cnt / (sample_p_ * scan_frac_) : 1e4);
        double t3 = now_s();
        double sc = model_score(r.features);
        r.score = sc;
        // lambda -inf: every request takes the hit path (the would-be served answer, for labels / tuning)
        r.hit = std::isfinite(sc) && (std::isinf(lam) && lam < 0 ? true : (std::isfinite(lam) && sc >= lam));
        double t4 = now_s();
        bool served = false;
        if (r.hit && serve_cert_) {
            int eb = -1;
            double fb = 1.0;
            for (int e : best)
                if (fit[e] < fb && (int)eslot_[e].size() >= k_) { fb = fit[e]; eb = e; }
            if (eb >= 0) { ball_serve(x, eb, r); r.cert = true; served = true; }
        }
        if (served) {
        } else if (r.hit && serve_balls_ > 0) {
            union_serve(x, best, sv, r);
        } else if (r.hit && ef2 > 0) {
            std::vector<std::pair<float, i64>> nn2;
            graph_knn(x, ef2, nn2);
            if (ef1 > 0 && ef_set) hnsw_->setEf(std::max(ef1, k_));
            if ((int)nn2.size() < k_) r.hit = false;
            else for (int i = 0; i < k_; ++i) r.near[i] = nn2[i].second;
        }
        double t5 = now_s();
        r.t_knn = t1 - t0; r.t_balls = t2 - t1; r.t_shell = t3 - t2; r.t_model = t4 - t3; r.t_serve = t5 - t4;
        return r;
    }

    // per-request data for the packed-code distance: a = x - lo, split into even / odd dimensions
    // ||x - v||^2 = ||x||^2 + ||v||^2 - 2 x.lo - 2 sum_i x_i step_i c_i (v = lo + step * c; ||v||^2 stored
    // per sample): one multiply-add per dimension on the codes (the simulator's form, sv_sq - 2 sv.x + x.x)
    struct QPrep { std::vector<float> we, wo; float base = 0.f; std::vector<float> tab; float qn = 0.f, qsum = 0.f;
                   const float* ptab = nullptr; };       // 11-28 PQ: the ADC table lives in a per-thread buffer
    void qprep(const float* x, QPrep& p) const {
        if (pq_) {
            // tab[c][j] = || (x - centroid)[chunk c] - pivot_j[chunk c] ||^2
            // 11-28: pivot rows read in order (j outer, chunks inner: the same arithmetic per entry, so identical values) into a
            // per-thread buffer (no 0.5 MB allocation and zeroing per lookup); the ADC table build was most of the shell stage
            thread_local std::vector<float> xc, tabbuf;
            xc.resize(d_);
            for (int i = 0; i < d_; ++i) xc[i] = x[i] - pq_cen_[i];
            tabbuf.resize((size_t)pq_M_ * 256);
            float* tab = tabbuf.data();
            for (int j = 0; j < 256; ++j) {
                const float* pv = &pq_piv_[(size_t)j * d_];
                for (int c = 0; c < pq_M_; ++c) {
                    int a = (int)pq_chunk_[c], b = (int)pq_chunk_[c + 1];
                    float acc = 0.f;
                    for (int i = a; i < b; ++i) { float u = xc[i] - pv[i]; acc += u * u; }
                    tab[(size_t)c * 256 + j] = acc;
                }
            }
            p.ptab = tab;
            return;
        }
        if (rq_) {
            // q' = P^T (x - c) / ||x - c||; tab[j][b] = sum of q'_i over the set bits of byte value b in byte j
            std::vector<float> r(d_), qp(d_);
            double qn = 0.0;
            for (int i = 0; i < d_; ++i) { r[i] = x[i] - rq_c_[i]; qn += (double)r[i] * r[i]; }
            qn = std::sqrt(qn);
            float inv = qn > EPS ? (float)(1.0 / qn) : 0.f;
            double qs = 0.0;
            for (int j = 0; j < d_; ++j) {
                float u = 0.f;
                const float* pj = &rq_pt_[(size_t)j * d_];
#pragma omp simd reduction(+ : u)
                for (int i = 0; i < d_; ++i) u += pj[i] * r[i];
                qp[j] = u * inv;
                qs += qp[j];
            }
            p.tab.assign((size_t)rq_nb_ * 256, 0.f);
            for (int j = 0; j < rq_nb_; ++j) {
                float* t = &p.tab[(size_t)j * 256];
                for (int b = 1; b < 256; ++b) {
                    int low = __builtin_ctz((unsigned)b), dim = 8 * j + low;
                    t[b] = t[b & (b - 1)] + (dim < d_ ? qp[dim] : 0.f);
                }
            }
            p.qn = (float)qn;
            p.qsum = (float)qs;
            return;
        }
        p.we.assign(nb_, 0.f); p.wo.assign(nb_, 0.f);
        double xx = 0.0, xl = 0.0;
        for (int i = 0; i < d_; ++i) { xx += (double)x[i] * x[i]; xl += (double)x[i] * qlo_[i]; }
        for (int j = 0; j < nb_; ++j) {
            p.we[j] = x[2 * j] * qstep_[2 * j];
            if (2 * j + 1 < d_) p.wo[j] = x[2 * j + 1] * qstep_[2 * j + 1];
        }
        p.base = (float)(xx - 2.0 * xl);
    }
    inline float sample_d2(const float* x, const QPrep& p, int s) const {
        if (pq_) {
            const uint8_t* c = pq_codes_ + (size_t)sid_[s] * pq_M_;
            const float* t = p.ptab;
            float S = 0.f;
            for (int j = 0; j < pq_M_; ++j) S += t[(size_t)j * 256 + c[j]];
            return S;
        }
        if (rq_) {
            const uint8_t* c = &scode_[(size_t)s * rq_nb_];
            const float* t = p.tab.data();
            float S = 0.f;
            for (int j = 0; j < rq_nb_; ++j) S += t[(size_t)j * 256 + c[j]];
            // <x, q'> = sum sign_i q'_i / sqrt(D) = (2 S - sum q') / sqrt(D); <o', q'> ~ <x, q'> / <x, o'>
            float ip = (2.f * S - p.qsum) * rq_isd_ / std::max(sxo_[s], 1e-6f);
            float on = snorm_[s];
            return on * on + p.qn * p.qn - 2.f * on * p.qn * ip;
        }
        if (!qpack_) return l2sq(x, &sstore_[(size_t)s * d_], d_);
        const uint8_t* c = &scode_[(size_t)s * nb_];
        const float *we = p.we.data(), *wo = p.wo.data();
        float acc = 0.f;
#pragma omp simd reduction(+ : acc)
        for (int j = 0; j < nb_; ++j) acc += we[j] * (float)(c[j] & 15) + wo[j] * (float)(c[j] >> 4);
        return p.base + snorm_[s] - 2.f * acc;
    }

    // Shell index (IVF over the live samples). The caller clusters the samples' reconstructed vectors; a cell is pruned when
    // d(x, centroid) - radius > nr, so the count equals the whole-sample scan exactly. Any change of the live sample set
    // invalidates it (lookups then scan every sample until the next set_shell_index).
    int indexed_count(const float* x, const QPrep& qp, double nr, float nr2) const {
        static thread_local std::vector<int> keep;
        keep.clear();
        const double lim = nr * (1.0 + 1e-3) + 1e-6;
        for (int c = 0; c < sidx_c_; ++c) {
            double dc = std::sqrt((double)l2sq(x, &sidx_cent_[(size_t)c * d_], d_));
            if (dc - (double)sidx_rad_[c] <= lim) keep.push_back(c);
        }
        int cnt = 0;
        size_t scanned = 0;
        for (int c : keep) {
            for (int j = sidx_start_[c]; j < sidx_start_[c + 1]; ++j) {
                int s = sidx_slots_[j];
                ++scanned;
                if (!scached_[s] && sample_d2(x, qp, s) < nr2) ++cnt;
            }
        }
        sidx_lookups_.fetch_add(1, std::memory_order_relaxed);
        sidx_cells_.fetch_add((uint64_t)keep.size(), std::memory_order_relaxed);
        sidx_scanned_.fetch_add((uint64_t)scanned, std::memory_order_relaxed);
        return cnt;
    }

    double model_score(const std::vector<double>& f) const {
        double sc = b_;
        for (int j = 0; j < nfeat_; ++j) sc += (f[j] - mu_[j]) / sd_[j] * coef_[j];
        return sc;
    }

    uint32_t next_stamp() {
        // single-threaded shell scans use one stamp array; batch lookups (parallel) use the whole-sample
        // mode or are run with one thread when shell_balls > 0
        if (++stamp_ == 0) { std::fill(sstamp_.begin(), sstamp_.end(), 0); stamp_ = 1; }
        return stamp_;
    }

    template <class F>
    static void parallel_for(ssize_t n, int threads, F f) {
        if (threads <= 1 || n < 2) { for (ssize_t i = 0; i < n; ++i) f(i); return; }
        std::vector<std::thread> th;
        std::atomic<ssize_t> next(0);
        for (int t = 0; t < threads; ++t)
            th.emplace_back([&] { for (ssize_t i; (i = next.fetch_add(1)) < n;) f(i); });
        for (auto& h : th) h.join();
    }

    int d_, k_, shell_balls_, M_, efc_, seed_, threads_ = 1, inc_efc_ = 40, serve_balls_ = 0, serve_ef1_ = 0;
    bool serve_cert_ = false;
    bool graph_on_ = true;
    // packed 4-bit shell samples
    bool qpack_ = false;
    int nb_ = 0;
    std::vector<float> qlo_, qstep_, se_, so_;
    std::vector<uint8_t> scode_;
    std::vector<float> snorm_;
    // RaBitQ 1-bit shell samples (scode_: d / 8 bytes per slot; snorm_: ||o - c||; sxo_: <x, u>)
    bool rq_ = false;
    int rq_nb_ = 0;
    float rq_isd_ = 1.f;
    std::vector<float> rq_c_, rq_pt_, sxo_;
    // the backend's PQ codes as the shell (doc 9au)
    bool pq_ = false;
    int pq_M_ = 0;
    size_t pq_n_ = 0;
    std::vector<float> pq_piv_, pq_cen_;
    std::vector<long long> pq_chunk_;
    py::array_t<uint8_t> pq_codes_ref_;
    const uint8_t* pq_codes_ = nullptr;
    // exact-repeat fast path: center hash -> entry
    bool repeat_fast_ = false;
    std::unordered_multimap<uint64_t, i64> chash_;
    // center index (ball modes 1 / 2)
    int ball_mode_ = 0, ball_m_ = 64, ball_ef_ = 64, ball_scan_below_ = 0;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> cidx_;
    std::unordered_set<i64> cidx_labels_;
    size_t ccap_ = 0, c_deleted_ = 0;
    int center_m_ = 16;
    size_t cap_;
    hnswlib::L2Space space_;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw_;
    std::vector<double> mu_, sd_, coef_;
    double b_ = 0.0;
    // cached vectors (slots)
    std::unordered_map<i64, int> vslot_;
    std::vector<i64> vid_;
    std::vector<int> vref_;
    std::vector<char> in_graph_;
    std::vector<float> vstore_;
    std::vector<int> vfree_;
    size_t n_cached_ = 0, n_deleted_ = 0;
    // shell samples (slots)
    std::unordered_map<i64, int> sslot_;
    std::vector<i64> sid_;
    std::vector<int> sref_;
    std::vector<char> scached_;
    std::vector<float> sstore_;
    std::vector<uint32_t> sstamp_;
    std::vector<int> sfree_;
    bool sidx_on_ = false, sidx_valid_ = false;
    int sidx_c_ = 0;
    std::vector<float> sidx_cent_, sidx_rad_;
    std::vector<int> sidx_start_, sidx_slots_;
    mutable std::atomic<uint64_t> sidx_lookups_{0}, sidx_cells_{0}, sidx_scanned_{0}, sidx_stale_{0};
    uint32_t stamp_ = 0;
    size_t n_samp_eff_ = 0;
    // entries (rows)
    std::unordered_map<i64, int> crow_;
    std::vector<i64> ec_;
    std::vector<float> cstore_;
    std::vector<double> radius_;
    std::vector<std::vector<i64>> eball_;
    std::vector<std::vector<int>> eslot_;       // eball_ as vector slots (union serving)

    std::vector<std::vector<int>> eshell_;
    int n_balls_ = DEFAULT_BALLS, nfeat_ = 2 * DEFAULT_BALLS + 1;
    double scan_frac_ = 1.0;          // fixed fraction of the shell samples scanned per lookup (--shell-scan-frac)
    uint32_t scan_thr_ = 0xFFFFFFFFu;
    double sample_p_ = 1.0;           // sampling rate of the shell sample (the intruder estimate is count / sample_p_)
    std::vector<std::vector<i64>> eshell_ids_;
    std::vector<double> used_;
    std::unordered_map<i64, std::vector<i64>> holders_;
};

#include "qvcache.h"

PYBIND11_MODULE(_cachecore, m) {
    m.doc() = "Cache core: incremental cache state and the two-stage hit path (doc 9ah)";
    py::class_<LookupResult>(m, "LookupResult")
        .def_readonly("hit", &LookupResult::hit)
        .def_readonly("fast", &LookupResult::fast)
        .def_readonly("cert", &LookupResult::cert)
        .def_readonly("score", &LookupResult::score)
        .def_readonly("nr", &LookupResult::nr)
        .def_readonly("intruders", &LookupResult::intruders)
        .def_readonly("near", &LookupResult::near)
        .def_readonly("features", &LookupResult::features)
        .def_readonly("t_knn", &LookupResult::t_knn)
        .def_readonly("t_balls", &LookupResult::t_balls)
        .def_readonly("t_shell", &LookupResult::t_shell)
        .def_readonly("t_model", &LookupResult::t_model)
        .def_readonly("t_serve", &LookupResult::t_serve);
    py::class_<Core>(m, "Core")
        .def(py::init<int, int, int, int, int, size_t, int, bool>(), py::arg("dim"), py::arg("k"), py::arg("shell_balls"),
             py::arg("M") = 32, py::arg("ef_construction") = 200, py::arg("capacity") = 1 << 16, py::arg("seed") = 100,
             py::arg("graph") = true)
        .def("set_model", &Core::set_model)
        .def("set_shell_balls", &Core::set_shell_balls)
        .def("set_sample_rate", &Core::set_sample_rate)
        .def("set_scan_frac", &Core::set_scan_frac)
        .def("set_n_balls", &Core::set_n_balls)
        .def("set_quantizer", &Core::set_quantizer)
        .def("set_ball_mode", &Core::set_ball_mode, py::arg("mode"), py::arg("m") = 64, py::arg("ef") = 64,
             py::arg("scan_below") = 0)
        .def("set_threads", &Core::set_threads)
        .def("set_repeat_fast", &Core::set_repeat_fast)
        .def("set_insert_ef", &Core::set_insert_ef)
        .def("set_serve_balls", &Core::set_serve_balls)
        .def("set_serve_cert", &Core::set_serve_cert)
        .def("set_rabitq", &Core::set_rabitq)
        .def("set_pq", &Core::set_pq)
        .def("add_cached", &Core::add_cached)
        .def("remove_cached", &Core::remove_cached)
        .def("add_samples", &Core::add_samples)
        .def("remove_samples", &Core::remove_samples)
        .def("add_entry", &Core::add_entry, py::arg("c"), py::arg("center"), py::arg("radius"), py::arg("ball"),
             py::arg("ball_vecs"), py::arg("shell"), py::arg("shell_vecs"), py::arg("t") = 0.0)
        .def("remove_entry", &Core::remove_entry)
        .def("update_entry", &Core::update_entry, py::arg("c"), py::arg("radius"), py::arg("ball_add"), py::arg("ball_add_vecs"),
             py::arg("ball_rem"), py::arg("shell_add"), py::arg("shell_add_vecs"), py::arg("shell_rem"))
        .def("has_entry", &Core::has_entry)
        .def("mark_used", &Core::mark_used)
        .def("set_used", &Core::set_used)
        .def("last_used", &Core::last_used)
        .def("lru_order", &Core::lru_order)
        .def("n_cached", &Core::n_cached)
        .def("n_samples", &Core::n_samples)
        .def("live_samples", &Core::live_samples)
        .def("set_shell_index", &Core::set_shell_index)
        .def("clear_shell_index", &Core::clear_shell_index)
        .def("shell_index_valid", &Core::shell_index_valid)
        .def("shell_index_stats", &Core::shell_index_stats)
        .def("reset_shell_index_stats", &Core::reset_shell_index_stats)
        .def("n_entries", &Core::n_entries)
        .def("memory", &Core::memory)
        .def("graph_elements", &Core::graph_elements)
        .def("graph_bytes", &Core::graph_bytes)
        .def("center_graph_bytes", &Core::center_graph_bytes)
        .def("center_search", &Core::center_search, py::arg("x"), py::arg("n"), py::arg("ef") = 64)
        .def("set_center_m", &Core::set_center_m)
        .def("graph_deleted", &Core::graph_deleted)
        .def("dead_slots", &Core::dead_slots)
        .def("entries", &Core::entries)
        .def("cached_ids", &Core::cached_ids)
        .def("radius", &Core::radius)
        .def("rebuild_index", &Core::rebuild_index)
        .def("lookup", &Core::lookup, py::arg("x"), py::arg("lam"), py::arg("ef1"), py::arg("ef2") = 0)
        .def("lookup_batch", &Core::lookup_batch, py::arg("xs"), py::arg("lam"), py::arg("ef1"), py::arg("ef2") = 0)
        .def("serve", &Core::serve);
    py::class_<QVCore>(m, "QVCore")
        .def(py::init<int, int, int, size_t, double, double, py::array_t<double>, py::array_t<double>,
                      py::array_t<double>, py::array_t<double>, int, bool, int, int, int>(),
             py::arg("dim"), py::arg("k"), py::arg("n_mini"), py::arg("cap"), py::arg("D"), py::arg("alpha"),
             py::arg("mu"), py::arg("P"), py::arg("lo"), py::arg("hi"), py::arg("nb"), py::arg("graph"),
             py::arg("M") = 16, py::arg("ef_construction") = 64, py::arg("ef") = 64)
        .def("lookup", &QVCore::lookup)
        .def("on_miss", &QVCore::on_miss)
        .def("n_cached", &QVCore::n_cached)
        .def("n_fetched", &QVCore::n_fetched)
        .def("n_minis_used", &QVCore::n_minis_used)
        .def("n_regions", &QVCore::n_regions)
        .def("cached_ids", &QVCore::cached_ids);
}
