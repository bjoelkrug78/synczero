// Distributed trainer (`synczero dtrain`): runs optimizer steps over the worker pipeline.
//
// One step: the trainer samples the batch (a pure function of seed and step), pushes it forward through the hops, the last hop
// computes loss and starts backward, the earlier hops recompute their activations and run backward (gradients accumulate on the
// node that owns each shard), the per-tensor gradient norms are summed here (in tensor-name order, exactly like single-process
// training), then each shard's primary STAGES the AdamW update on itself and on all replicas, and after everybody has it the update
// is COMMITTED. If anything fails before the commit, the step is aborted everywhere and redone from scratch on a re-planned route;
// the weights never change before the commit, so a redo reproduces the same step bit for bit.
#pragma once
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <atomic>
#include <climits>
#include <csignal>
#include <cstring>
#include <fstream>
#include <functional>
#include <deque>
#include <iterator>
#include <map>
#include <set>
#include <thread>
#include "auth.hpp"
#include "data.hpp"
#include "json.hpp"
#include "net.hpp"
#include "shards.hpp"
#include "islands.hpp"
#include "signals.hpp"
#include "train.hpp"

namespace swarm {
using islands::OuterArrival; using islands::OuterFeed; using islands::OuterParams;

struct DTrainOpts {
  OuterFeed* outer = nullptr; OuterParams outer_p;   // outer mode (see above); steps must be 0 (a standing run)
  std::string master = "127.0.0.1:" + std::to_string(net::default_http_port()), data;   // data: the corpus on THIS machine (a file, or a directory of files); empty: the corpus that lives in the swarm (synczero data add)
  int steps = 100, batch = 8, retries = 6, log_every = 1, stop_after = 0;   // stop_after: pause after this step (the schedule still covers `steps`); run again to continue
  float lr = 3e-3f, wd = 0.1f, clip = 1.f, b1 = 0.9f, b2 = 0.95f; uint64_t seed = 42;
  int dp = 1;   // 0 = auto (as many as there are complete copies, see plan()); data parallelism: the batch is cut into this many groups of sequences, each computed over its OWN replicas of every shard (needs replication >= dp); their gradients are added in group order
  int microbatches = 1;   // the batch is cut into this many groups of sequences that flow through the hops one behind the other (0 = one per hop); the result does not depend on it
  bool chain = true;   // the workers hand activations to each other (TCHAIN); false: every activation goes through this process (the relay)
  int reattach_s = 300;   // when the leader changes (or the master is gone), wait this long for the swarm's new leader and carry on instead of stopping
  bool constant_lr = false;   // a warm-up and then a constant learning rate instead of a cosine decay over --steps (a run of --steps 0 always does)
  int rescan_s = 60;          // a standing run (--steps 0) looks for new or changed corpus files this often (checked when a snapshot is published); 0 = never
  double split_balance = 0; int split_every = 2000;   // a standing run that may grow also splits an overloaded expert: when the posted expert profile (synczero experts profile --post) says one expert takes at least split_balance times its fair share of the load; at most every split_every steps (0: never)
  bool grow = false; int grow_max_layers = 0, grow_every = 500; double grow_free = 0.35, grow_gain = 0.01;   // a standing run grows the model by a block when the swarm has room AND the current size has had its say: at a publish, if grow_every steps passed since the last growth, the loss over the last grow_every steps improved by less than grow_gain (1%) against the grow_every steps before, the model has fewer than grow_max_layers layers (0 = no limit) and at least grow_free of the disks' quota would still be free afterwards
  int repair_every_s = 120;   // a standing run opens a REPAIR WINDOW at a publish when the leader has copies to make or drop (a node joined, one left, an always-on node needs its copy): at most this often (0 = never)
  bool yield = true;   // a standing run gives way to the swarm's users: while requests are served it takes only the share of the time the owner's policy reserves for training (--no-yield: always full speed)
  std::string trainer;   // this run's name: the leader lets ONE trainer train the model at a time (the swarm's own trainer is `auto-<node>`)
  bool ram = true; int snapshot_every = 100;   // keep the working state in the workers' RAM (no per-step disk writes), snapshot to disk every N steps; false: every step goes to disk
};

class DistTrainer {
 public:
  explicit DistTrainer(DTrainOpts o) : o_(std::move(o)) {}
  // What the thread that takes SIGINT / SIGTERM (src/signals.hpp) calls: a run in progress finishes its step and ends with a final snapshot; before one has started the process just ends.
  static void request_stop() { if (g_active.load()) g_stop.store(true); else _exit(130); }

  int run() {
    // --steps 0: a STANDING run. It has no end: the learning rate is constant after the warm-up, new corpus files are picked up while it runs, a step that cannot
    // be completed (too few workers for a while) is waited out instead of ending the run, and it stops - cleanly, with a final snapshot - on SIGINT / SIGTERM.
    const bool standing = o_.steps <= 0;
    if (standing && !o_.ram) { fprintf(stderr, "--steps 0 (a standing run) needs the training state in RAM: drop --no-ram\n"); return 1; }
    g_stop.store(false); g_active.store(true); struct Active { ~Active() { g_active.store(false); } } active;   // (a standing run is ended by SIGINT / SIGTERM, taken by one thread - see request_stop())
    swarm_data_ = o_.data.empty() && !o_.outer;   // no --data: train on the corpus that lives in the swarm; the workers fetch the windows, this process never holds the text
    std::string data, corpus_sig; if (!swarm_data_ && !o_.outer) { data = load_corpus(o_.data); corpus_sig = corpus_signature(o_.data); }
    Json st; try { st = status(); } catch (LeaderLost& e) { fprintf(stderr, "cannot reach the master: %s\n", e.what()); return 1; }
    read_config(st);
    if (!load_tokenizer(st)) { fprintf(stderr, "cannot get the swarm's tokenizer from the leader (or it does not fit the model's vocabulary)\n"); return 1; }
    if (tok_) printf("the model reads and writes tokens: %d symbols (tokenizer %s)\n", tok_->vocab(), tok_hash_.c_str());
    { const std::string owner = st.get("master").get("owner").s;   // training changes the model: if the swarm has an owner, only the owner's key may do it
      if (!owner.empty()) {
        const crypto::KeyPair* k = auth::owner_key();
        if (!k) {   // no owner key here: a node the owner has allowed to train may do it with its own key (--trainer-key)
          const crypto::KeyPair* t = auth::trainer_key(); bool allowed = false; if (t) for (auto& e : st.get("master").get("trainers").a) if (e.get("pk").s == crypto::hex(t->pk, 32)) allowed = true;
          if (t && allowed) { printf("training as a node the owner has allowed to train (key %.16s...)\n", crypto::hex(t->pk, 32).c_str()); goto owner_ok; }
          if (t) { fprintf(stderr, "this node's key (%.16s...) is not allowed to train this swarm: the owner allows it with `synczero ctl trainer allow NODE`\n", crypto::hex(t->pk, 32).c_str()); return 1; }
          fprintf(stderr, "this swarm has an owner (public key %s...) and training needs the owner's key: give it with --owner-key FILE, $SYNCZERO_OWNER_KEY or ~/.synczero/owner.key (or train as a node the owner allowed: --trainer-key)\n", owner.c_str()); return 1; }
        if (k->pk_hex().rfind(owner, 0) != 0) { fprintf(stderr, "the owner key %s is not this swarm's: the swarm's owner has public key %s... (this key: %.16s...)\n", auth::find_owner_key().c_str(), owner.c_str(), k->pk_hex().c_str()); return 1; }
      } }
    owner_ok:
    const int T = cfg_.ctx;
    if (swarm_data_) { std::string e; if (!load_layout(e)) { fprintf(stderr, "no corpus to train on: %s\n(give --data FILE, or put a corpus into the swarm first: synczero data add FILE)\n", e.c_str()); return 1; } }
    const size_t total = swarm_data_ ? layout_.total : data.size();
    if (!o_.outer && (int)total < 4 * (T + 1)) { fprintf(stderr, "need %s with at least %d bytes\n", swarm_data_ ? "a corpus in the swarm" : "--data", 4 * (T + 1)); return 1; }
    size_t ntr = total - total / 20;
    long done = 0; std::string err;
    struct Resume { DistTrainer* t; ~Resume() { t->release(); } } resume{this};
    try { if (!locate(done, err)) { fprintf(stderr, "cannot start: %s\n", err.c_str()); return 1; } } catch (LeaderLost& e) { fprintf(stderr, "cannot start: %s\n", e.what()); return 1; }
    if (o_.outer) o_.outer->snapshot(done);   // (the model the swarm serves now is the one of this step: what an island pulls first)
    { Plan p0; Json st2 = status(); if (!plan(st2, p0, err)) { fprintf(stderr, "cannot plan a route: %s\n", err.c_str()); return 1; }
      printf("distributed training on %zu hops: %zu bytes of data%s, %zu parameters, batch %d x ctx %d, steps %ld..%d\n", p0.hops.size(), total, swarm_data_ ? (" (in the swarm: " + std::to_string(layout_.shards.size()) + " chunks, fetched by the first hop)").c_str() : "", count_params(cfg_), o_.batch, T, done + 1, o_.steps); }
    const int last = standing ? (o_.stop_after > 0 ? o_.stop_after : INT_MAX) : (o_.stop_after > 0 && o_.stop_after < o_.steps) ? o_.stop_after : o_.steps;
    if (done >= last) { printf("nothing to do: the model is already at step %ld\n", done); return 0; }
    if (standing) printf("a standing run: no end, constant learning rate %g after the warm-up; stop it with SIGINT or SIGTERM (it ends with a final snapshot)\n", (double)o_.lr);
    take_hold(true);
    if (refused_) { fprintf(stderr, "cannot train: %s\n(`synczero ctl train` says which trainer it is; `ctl train off` ends the swarm's own)\n", refusal_.c_str()); return 3; }
    { std::lock_guard<std::mutex> lk(ka_mu_); ka_master_ = o_.master; }
    struct Beat { DistTrainer* t; ~Beat() { t->ka_stop_ = true; if (t->ka_.joinable()) t->ka_.join(); } } beat{this};   // (destroyed before `resume`: the leader hears that this trainer is alive until it lets go)
    ka_ = std::thread([this] { while (!ka_stop_.load()) { for (int i = 0; i < 50 && !ka_stop_.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(100)); std::string m; { std::lock_guard<std::mutex> lk(ka_mu_); m = ka_master_; } if (!ka_stop_.load()) try { auth::admin_call(m, "/admin/train", "{\"keepalive\":true}"); } catch (...) {} } });
    auto t0 = std::chrono::steady_clock::now(); long cur = done, base = done; snap_every_ = o_.snapshot_every; long next_snap = snap_every_ > 0 ? (done / snap_every_ + 1) * snap_every_ : 0;   // snapshots sit on multiples of the interval, also after a resume
    // A change of leader (or a master that is gone for a while) does not end the run: the trainer waits for the swarm's new leader, finds where training stands
    // (the shards' own state - exactly what running the same command again does) and goes on.
    bool continue_after_grow = false;
    for (;;) {
      std::string lost;
      try {
        for (int step = (int)cur + 1; step <= last; step++) {
          float gn = 0; const auto ts0 = std::chrono::steady_clock::now(); double loss = o_.outer ? outer_step(step, gn) : run_step(step, data, ntr, gn); if (o_.outer && outer_idle_) break; cur = step; stall_s_ = 5;
          const double step_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
          double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          report(step, loss, gn, lr_at(step, lr_steps(), o_.lr), (double)(step - base) * o_.batch * T / secs, step < last && !g_stop.load(), (long)o_.batch * T);
          if (!o_.outer) int8_hold_point();
          pace(step_s); if (o_.dp == 0 && !o_.outer) dp_note(dp_used_, (double)o_.batch * T / std::max(1e-6, step_s));
          if (!o_.outer && (step % o_.log_every == 0 || step == (int)base + 1 || step == last)) {
            printf("step %5d  loss %.3f  gnorm %.2f  lr %.5f  %.0f tok/s\n", step, loss, gn, (double)lr_at(step, lr_steps(), o_.lr), (double)(step - base) * o_.batch * T / secs); fflush(stdout);
          }
          if (ram_ && o_.snapshot_every > 0 && step >= next_snap && step != last) {
            { const bool snap_ok = snapshot(step); if (snap_ok && o_.outer) o_.outer->snapshot(step); } next_snap = (step / snap_every_ + 1) * snap_every_;
            if (standing && swarm_data_ && o_.rescan_s > 0 && now() - last_scan_ >= o_.rescan_s) {   // chunks may have been added to the swarm's corpus
              last_scan_ = now(); const size_t was = layout_.total; std::string e;
              if (load_layout(e) && layout_.total != was) { printf("the corpus in the swarm changed: %zu -> %zu bytes (new batches are drawn from all of it)\n", was, layout_.total); fflush(stdout); ntr = layout_.total - layout_.total / 20; }
            } else if (standing && o_.rescan_s > 0 && now() - last_scan_ >= o_.rescan_s) {   // the corpus may have grown: batches are drawn from what is there now
              last_scan_ = now(); const std::string sig = corpus_signature(o_.data);
              if (sig != corpus_sig) { std::string nd = load_corpus(o_.data); if ((int)nd.size() >= 4 * (T + 1)) { printf("the corpus changed: %zu -> %zu bytes (new batches are drawn from all of it)\n", data.size(), nd.size()); fflush(stdout); data.swap(nd); ntr = data.size() - data.size() / 20; corpus_sig = sig; } }
            }
          }
          { const size_t cap = 2 * (size_t)std::max(10, o_.grow_every); grow_hist_.push_back(loss); while (grow_hist_.size() > cap) grow_hist_.pop_front(); }
          if (standing && o_.grow && o_.split_balance > 0 && cfg_.moe() && cfg_.egroup == 0 && ram_ && last_snap_ == step && !g_stop.load() && step - last_split_ >= o_.split_every) {   // just published: is one expert overloaded (the profile the seed posts)?
            std::string why; Json stg = status(); const int J = split_candidate(stg);
            if (J >= 0 && grow_wanted(stg, why)) {
              if (grow_model(step, done, "{\"split\":" + std::to_string(J) + ",\"seed\":1}", "splitting expert " + std::to_string(J) + " (" + std::to_string(cfg_.experts) + " -> " + std::to_string(cfg_.experts + 1) + " experts)")) { cur = done; base = done; t0 = std::chrono::steady_clock::now(); next_snap = snap_every_ > 0 ? (done / snap_every_ + 1) * snap_every_ : 0; last_split_ = step; grow_hist_.clear(); continue_after_grow = true; break; }
            }
            last_split_ = step;   // not now (or it did not work): look again after split_every steps
          }
          if (standing && o_.grow && ram_ && last_snap_ == step && !g_stop.load() && step - last_grow_ >= o_.grow_every && grow_plateau()) {   // just published, and more training at this size no longer helps: a good moment to grow
            std::string why; Json stg = status();
            if (grow_wanted(stg, why)) {
              if (grow_model(step, done)) { cur = done; base = done; t0 = std::chrono::steady_clock::now(); next_snap = snap_every_ > 0 ? (done / snap_every_ + 1) * snap_every_ : 0; last_grow_ = step; grow_hist_.clear(); continue_after_grow = true; break; }
              last_grow_ = step;   // it did not work: do not try again at once
            } else if (!why.empty() && now() - last_grow_note_ > 300) { last_grow_note_ = now(); printf("not growing: %s\n", why.c_str()); fflush(stdout); }
          }
          if (standing && ram_ && !g_stop.load() && o_.repair_every_s > 0 && now() - last_repair_ >= o_.repair_every_s && (last_snap_ == step || now() - last_repair_check_ >= 30)) {   // (v0.8.1: not only just after a snapshot - on a slow computer the next one is hours away and a node that joined would wait for them; the window publishes the model itself) just published: the leader repairs only while nobody holds the model, so give it a window if it has something to do
            last_repair_check_ = now(); int pending = 0; try { pending = (int)status().get("life").get("repairs_pending").num(); } catch (std::exception&) {}
            if (pending > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(2500)); try { pending = (int)status().get("life").get("repairs_pending").num(); } catch (std::exception&) { pending = 0; } }   // (the leader's view of the nodes lags a heartbeat or two behind a publish: what is still pending after that is real)
            if (pending > 0) { last_repair_ = now(); if (repair_window(step, done, pending)) { cur = done; base = done; t0 = std::chrono::steady_clock::now(); next_snap = snap_every_ > 0 ? (done / snap_every_ + 1) * snap_every_ : 0; continue_after_grow = true; break; } }
          }
          if (g_stop.load()) { printf("stop requested: ending after step %d with a final snapshot\n", step); fflush(stdout); break; }
        }
        if (continue_after_grow) { continue_after_grow = false; continue; }
        break;   // all steps done, or a stop was requested
      } catch (LeaderLost& e) { lost = e.what(); }
      catch (FatalStep& e) { fprintf(stderr, "training stopped: %s\n", e.what()); return 1; }   // a torn commit: leave the RAM state exactly as it is, the next run completes it
      catch (std::exception& e) {
        if (standing && !g_stop.load()) {   // a standing run waits out a step that cannot be completed (too few workers, a network problem), finds where training stands and goes on
          fprintf(stderr, "a step could not be completed (%s): waiting %d s, then going on from the shards' own state\n", e.what(), stall_s_); fflush(stderr);
          for (int i = 0; i < stall_s_ * 10 && !g_stop.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
          stall_s_ = std::min(60, stall_s_ * 2);
          if (g_stop.load()) break;
          if (!recover(done, true, err)) { if (g_stop.load()) break; fprintf(stderr, "training stopped: %s\n", err.c_str()); return 1; }
          cur = done; base = done; t0 = std::chrono::steady_clock::now(); next_snap = snap_every_ > 0 ? (done / snap_every_ + 1) * snap_every_ : 0;
          continue;
        }
        fprintf(stderr, "training stopped: %s\n(the model is consistent at the last committed step; run the same command again to resume)\n", e.what());
        try { finish_ram(cur); } catch (std::exception& e2) { fprintf(stderr, "(the training state stays in the workers' RAM: %s)\n", e2.what()); }
        return 1;
      }
      if (g_stop.load()) break;   // asked to stop while the leader was away: finish below
      if (!reattach(lost)) { fprintf(stderr, "training stopped: no leader found within %d s (the model is consistent at the last committed step; run the same command again to resume)\n", o_.reattach_s); return 1; }
      if (!recover(done, standing, err)) { if (g_stop.load()) break; fprintf(stderr, "training stopped: cannot resume after the change of leader: %s\n", err.c_str()); return 1; }
      cur = done; base = done; t0 = std::chrono::steady_clock::now(); next_snap = snap_every_ > 0 ? (done / snap_every_ + 1) * snap_every_ : 0;
      printf("resumed after the change of leader (term %ld) at step %ld\n", term_, done); fflush(stdout);
      if (done >= last) break;
    }
    if (g_stop.load()) printf("stopped on request at step %ld\n", cur);
    for (int tries = 0;; tries++) {
      try { finish_ram(cur); break; }
      catch (LeaderLost& e) {
        if (tries >= 3 || !reattach(e.what())) { fprintf(stderr, "(could not finish cleanly: %s; the state stays in the workers' RAM, run the same command again)\n", e.what()); return 1; }
        try { take_hold(false); } catch (LeaderLost&) {}
      }
      catch (std::exception& e2) { fprintf(stderr, "(could not finish cleanly: %s; the state stays in the workers' RAM, run the same command again)\n", e2.what()); return 1; }
    }
    printf("trainer network traffic: %llu bytes sent, %llu bytes received (%s)\n", (unsigned long long)net::rpc_tx.load(), (unsigned long long)net::rpc_rx.load(), o_.chain ? "workers pass the activations on themselves" : "every activation goes through the trainer");
    return 0;
  }

 private:
  DTrainOpts o_; Config cfg_; std::map<std::string, long> ver_; std::map<std::string, double> bad_until_;
  struct Addr { std::string node, host; int port = 0; };
  struct Hop { Addr a; std::vector<std::string> shards; };
  struct Plan { std::vector<Hop> hops; std::vector<std::vector<Hop>> groups; std::map<std::string, std::vector<Addr>> replicas; std::vector<Addr> nodes; };   // hops: the first group's route (it also holds the total gradient); groups: the routes of the other data-parallel groups
  struct StepFailure : std::runtime_error { std::string node; StepFailure(const std::string& n, const std::string& m) : std::runtime_error(n + ": " + m), node(n) {} };
  struct FatalStep : std::runtime_error { using std::runtime_error::runtime_error; };
  struct LeaderLost : std::runtime_error { using std::runtime_error::runtime_error; };   // the master is gone, or a worker follows a newer leader than the one this trainer started under
  static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

  // Every command carries the term of the leader this trainer started under ("@term"): a worker that follows a NEWER leader refuses it, so a trainer that
  // outlived a failover stops instead of working against a stale view of the swarm (a new run resumes from the shards' own state).
  long term_ = 0;
  static inline std::atomic<bool> g_active{false};   // a run is going on (before it starts a stop signal simply ends the process)
  static inline std::atomic<bool> g_stop{false};   // a standing run is ended by SIGINT / SIGTERM: it finishes the step in progress and ends with a final snapshot (a second signal ends it at once)
  int lr_steps() const { return (o_.constant_lr || o_.steps <= 0) ? 0 : o_.steps; }   // what lr_at() gets: 0 = constant after the warm-up
  static constexpr int kDpAutoMax = 4; int dp_seen_ = 0, dp_used_ = 1, dp_last_ = 0;
  // --dp auto only pays when the helper is fast enough and its link is good enough: more groups also mean more traffic every step (the gradients), and a helper slower than the others holds every step back. So the trainer
  // MEASURES: tps_[d] is the throughput (tokens/s, smoothed) seen with d groups, tn_[d] the steps measured. It climbs one level at a time (a level is tried once the one below has 3 steps), keeps a level that is at least
  // 3% faster than the one below, and drops one that is not for half an hour (then it tries again: the helper, the link or the load may have changed).
  double tps_[kDpAutoMax + 2] = {0}; int tn_[kDpAutoMax + 2] = {0}; int dp_cap_ = kDpAutoMax; double cap_until_ = 0;
  int dp_target() {
    if (dp_cap_ < kDpAutoMax && now() > cap_until_) { dp_cap_ = kDpAutoMax; for (auto& x : tn_) x = 0; }
    int lvl = 1; while (lvl < dp_cap_ && tn_[lvl] >= 3) lvl++; return lvl;
  }
  void dp_note(int dp, double tps) {   // a step with `dp` groups ran at `tps` tokens/s (the first one after a change of dp is not counted: it carries the change)
    if (dp != dp_last_) { dp_last_ = dp; return; }
    if (dp < 1 || dp > kDpAutoMax) return; tps_[dp] = tn_[dp] ? 0.7 * tps_[dp] + 0.3 * tps : tps; tn_[dp]++;
    if (dp > 1 && tn_[dp] >= 3 && tn_[dp - 1] >= 3 && tps_[dp] < 0.97 * tps_[dp - 1]) {
      dp_cap_ = dp - 1; cap_until_ = now() + 1800;
      printf("not using %d complete copies: it is slower (%.1f against %.1f tokens/s with %d) - the helper or its link is the bottleneck; trying again in 30 minutes\n", dp, tps_[dp], tps_[dp - 1], dp - 1); fflush(stdout);
    }
  }   // --dp auto: the most groups it will use, and how many it used at the last plan
  double last_repair_check_ = 0, last_scan_ = 0, last_grow_note_ = 0; int stall_s_ = 5; long last_grow_ = 0; std::deque<double> grow_hist_;   // grow_hist_: the losses of the last steps at this size (twice grow_every of them)
  // Has the current size had its say? The mean loss of the last grow_every steps against the grow_every before: if it fell by less than grow_gain, more training at this size no longer helps and
  // capacity (a new block, computing what the model computes now) is what the model lacks. Too few steps at this size to tell: no.
  bool grow_plateau() const {
    const size_t W = (size_t)std::max(10, o_.grow_every); if (grow_hist_.size() < 2 * W) return false;
    double a = 0, b = 0; for (size_t i = 0; i < W; i++) { a += grow_hist_[grow_hist_.size() - 2 * W + i]; b += grow_hist_[grow_hist_.size() - W + i]; }
    a /= (double)W; b /= (double)W; return (a - b) < o_.grow_gain * std::max(1e-9, a);
  }
  // Is there room to grow by one block? The swarm's disks must keep grow_free of their quota free once every replica of the new block (live copy plus the previous
  // snapshot, 6x the weights) is stored; needs quotas on every node (an unlimited node says nothing about capacity).
  bool grow_wanted(const Json& st, std::string& why) {
    const Json& net = st.get("network"); const double quota = net.get("disk_quota_bytes").num(), used = net.get("disk_used_bytes").num(); const int R = std::max(1, (int)st.get("replication").num(1));
    if (o_.grow_max_layers > 0 && cfg_.layers + 1 > o_.grow_max_layers) { why.clear(); return false; }
    if (net.get("disk_quota_unlimited_nodes").b || quota <= 0) { why = "a node has no disk quota, so there is no capacity to measure (give every node --disk)"; return false; }
    const double need = (double)R * 6.0 * (double)shard_bytes(cfg_, "l0"), free_after = (quota - used - need) / quota;
    if (free_after < o_.grow_free) { char b[160]; snprintf(b, sizeof b, "a new block would leave %.0f%% of the disk quota free (wanted at least %.0f%%)", 100 * free_after, 100 * o_.grow_free); why = b; return false; }
    // The always-on nodes keep a copy of every shard (with one of them: the whole model): the model only grows while THEY have room for the new block too - past that it waits for another always-on node.
    double aq = 0, au = 0; int nao = 0; for (auto& n : st.get("nodes").a) if (n.get("always_on").b && n.get("state").s == "alive") { nao++; aq += n.get("quota_bytes").num(); au += n.get("used_bytes").num(); }
    if (nao > 0) {
      if (aq <= 0) { why = "an always-on node has no disk quota, so there is no capacity to measure (give every node --disk)"; return false; }
      const double fa = (aq - au - 6.0 * (double)shard_bytes(cfg_, "l0")) / aq;
      if (fa < o_.grow_free) { char b[200]; snprintf(b, sizeof b, "a new block would leave %.0f%% of the always-on node(s)' disk quota free (wanted at least %.0f%%): the model waits for another always-on node", 100 * fa, 100 * o_.grow_free); why = b; return false; }
    }
    return true;
  }
  // Grow the model by one block (the swarm's growth is function-preserving: the grown model computes exactly what it did, see Master::grow): publish the final snapshot
  // and leave RAM mode, let the master grow (the model is out of service for those moments), look at the new shape, go back into RAM mode and carry on.
  // A REPAIR WINDOW. A standing run never ends, and while a run holds the model the leader does not copy shards (a copy would be of a state that changes every step), so a node that joined,
  // a seed that needs its copy of every shard, a node that came back with outdated shards would wait for ever. So at a publish - when every replica holds the same version - the run lets go for a
  // moment: it leaves RAM mode, the leader repairs until nothing is pending (or two minutes have passed), and the run takes the model back, now with the new replicas, at the same step.
  double last_repair_ = 0;
  bool repair_window(long step, long& done, int pending) {
    printf("repair window at step %ld: %d shard(s) to copy or drop; training lets go of the model for a moment\n", step, pending); fflush(stdout);
    try { finish_ram(step); } catch (std::exception& e) { fprintf(stderr, "no repair window: could not publish the model first (%s)\n", e.what()); return false; }
    const double t0 = now(); int quiet = 0;
    for (int i = 0; i < 240 && !g_stop.load(); i++) {
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
      try { const Json s = status(); if (s.get("life").get("repairs_pending").num() == 0 && s.get("health").s != "red") { if (++quiet >= 3) break; } else quiet = 0; } catch (std::exception&) {}
    }
    std::string err;
    for (int i = 0; i < 90; i++) { try { read_config(status()); if (locate(done, err)) { take_hold(false); break; } } catch (std::exception& e) { err = e.what(); } std::this_thread::sleep_for(std::chrono::seconds(1)); }
    last_snap_ = -1; printf("repair window over after %.0f s: training goes on from step %ld\n", now() - t0, done); fflush(stdout);
    return true;
  }
  long last_split_ = 0; long long split_profile_at_ = 0;
  // The expert to split: the profile the seed posted names every expert's share of the load; one that takes at least split_balance times its fair share (and is not older than a week, and is of THIS model: the same number of experts).
  int split_candidate(const Json& st) {
    const Json& ep = st.get("serving").get("experts_profile"); if (ep.is_null() || ep.get("experts").a.empty()) return -1; const long long at = (long long)ep.get("at").num(); const double age = (double)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count() - (double)at;
    if (age > 7 * 86400 || at <= split_profile_at_ || (int)ep.get("experts").a.size() != cfg_.experts) return -1; int best = -1; double bs = 0;
    for (auto& e : ep.get("experts").a) if (e.get("share").num() > bs) { bs = e.get("share").num(); best = (int)e.get("id").num(); }
    if (best < 0 || bs * cfg_.experts < o_.split_balance) return -1; split_profile_at_ = at; return best;   // (each profile is acted on once)
  }
  bool grow_model(long step, long& done, const std::string& body = "{\"add_layers\":1,\"seed\":1}", const std::string& what = "") {
    if (what.empty()) printf("growing the model at step %ld: %d -> %d layers\n", step, cfg_.layers, cfg_.layers + 1); else printf("%s at step %ld\n", what.c_str(), step); fflush(stdout);
    try { finish_ram(step); } catch (std::exception& e) { fprintf(stderr, "not growing: could not publish the model first (%s)\n", e.what()); return false; }
    bool grown = false; std::string msg;
    for (int tries = 0; tries < 3 && !grown; tries++) {
      try { Json r = Json::parse(auth::admin_call(o_.master, "/admin/grow", body)); grown = r.get("ok").b; msg = r.get("message").s; }
      catch (std::exception& e) { msg = e.what(); }
      if (!grown) std::this_thread::sleep_for(std::chrono::seconds(3));
    }
    if (!grown) fprintf(stderr, "the master did not grow the model: %s\n", msg.c_str());
    std::string err;
    for (int i = 0; i < 60; i++) {   // the new block is created and copied in the background; wait for a consistent model, then look at its shape and where training stands
      try { read_config(status()); if (locate(done, err)) { take_hold(false); break; } } catch (std::exception& e) { err = e.what(); }
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    last_snap_ = -1; if (grown) printf("grown: %s\n", msg.c_str()); fflush(stdout);
    return grown;
  }
  net::Reply rpc_t(const std::string& host, int port, const std::string& line, const std::string* payload = nullptr, int connect_ms = 1000, int io_ms = 20000) {
    return net::rpc(host, port, "@" + std::to_string(term_) + " " + auth::lease_prefix() + line, payload, connect_ms, io_ms);   // the owner's lease: workers refuse training commands without it
  }
  // ---- the corpus in the swarm ----
  bool swarm_data_ = false; data::Layout layout_;
  // A swarm with a tokenizer is trained on TOKENS: a window is a span of the corpus's text that whoever fetches it turns into T+1 tokens (src/bpe.hpp, bpe::window_tokens). The leader names the
  // tokenizer in its status; its file is fetched and checked against that hash, and the hash goes to the first hop with every step.
  std::shared_ptr<bpe::Tokenizer> tok_; std::string tok_hash_;
  bool load_tokenizer(const Json& st) {
    tok_.reset(); tok_hash_.clear(); const Json& tj = st.get("master").get("tokenizer"); if (tj.is_null()) return true;
    try { const std::string txt = net::http_call(o_.master, "GET", "/tokenizer"); auto t = std::make_shared<bpe::Tokenizer>(); if (!bpe::Tokenizer::parse(txt, *t) || t->hash() != tj.get("hash").s || t->vocab() != cfg_.vocab) return false; tok_ = t; tok_hash_ = t->hash().substr(0, 16); return true; } catch (std::exception&) { return false; }
  }
  bool load_layout(std::string& err) {   // the manifest from the leader: the chunks in corpus order
    try {
      Json j = Json::parse(net::http_call(o_.master, "GET", "/data/manifest")); std::vector<data::Shard> v;
      for (auto& e : j.get("shards").a) { data::Shard d; if (e.a.size() < 3) { err = "bad manifest"; return false; } d.name = e.a[0].s; d.size = (size_t)e.a[1].num(); d.hash = e.a[2].s; if (!data::valid_name(d.name) || d.size == 0) { err = "bad manifest"; return false; } v.push_back(d); }
      if (v.empty()) { err = "the swarm holds no data"; return false; }
      layout_.set(std::move(v)); return true;
    } catch (std::exception& e) { err = e.what(); return false; }
  }
  // Who holds the chunks the windows of this step lie in: asked at every attempt (a node may have died since the last one)
  std::map<std::string, std::vector<std::string>> holders_of(const std::set<std::string>& names) {
    Json req = Json::object(), arr = Json::array(); for (auto& n : names) arr.push(n); req.set("names", arr); Json j;
    try { j = Json::parse(net::http_call(o_.master, "POST", "/data/holders", req.dump())); } catch (std::exception& e) { throw LeaderLost(std::string("the master does not answer: ") + e.what()); }
    std::map<std::string, std::vector<std::string>> m; for (auto& kv : j.o) { auto& v = m[kv.first]; for (auto& h : kv.second.a) v.push_back(h.s); }
    return m;
  }
  std::vector<Addr> known_;   // the workers the master listed last time: whom to ask for the new leader when it is gone
  Json status() {
    Json j;
    try { j = Json::parse(net::http_call(o_.master, "GET", "/status")); } catch (std::exception& e) { throw LeaderLost(std::string("the master does not answer: ") + e.what()); }
    term_ = (long)j.get("master").get("term").num((double)term_);
    std::vector<Addr> v; for (auto& n : j.get("nodes").a) { const std::string ad = n.get("address").s; const auto c = ad.rfind(':'); if (c != std::string::npos) v.push_back(Addr{n.get("name").s, ad.substr(0, c), atoi(ad.c_str() + c + 1)}); }
    if (!v.empty()) known_ = v;
    return j;
  }
  // The master is gone or a newer leader exists: ask the workers who leads (the highest term wins), check that leader answers, adopt its term and wait a moment
  // for the workers to report to it. false if nobody turns up within --reattach seconds.
  bool reattach(const std::string& why) {
    fprintf(stderr, "lost the leader (%s): waiting up to %d s for the swarm's new leader, then training goes on from the shards' own state\n", why.substr(0, 120).c_str(), o_.reattach_s); fflush(stderr);
    const double deadline = now() + o_.reattach_s;
    while (now() < deadline && !g_stop.load()) {
      long best = -1; std::string where;
      for (auto& a : known_) {
        auto r = net::rpc(a.host, a.port, "WHO", nullptr, 500, 1500); if (!r.ok) continue;
        std::istringstream rs(r.line); std::string ok, ctl, http, sw; long t = 0; rs >> ok >> t >> ctl >> http >> sw;
        if (t > best && http.find(':') != std::string::npos) { best = t; where = http; }
      }
      std::vector<std::string> cand; if (!where.empty()) cand.push_back(where); cand.push_back(o_.master);   // a gateway or the old address may lead again
      for (auto& c : cand) {
        try {
          Json j = Json::parse(net::http_call(c, "GET", "/status")); const long t = (long)j.get("master").get("term").num(0);
          if (t < best) continue;   // a deposed leader that still answers
          o_.master = c; term_ = t; { std::lock_guard<std::mutex> lk(ka_mu_); ka_master_ = c; }
          const size_t want = known_.size(); const double ready = now() + 30;   // the new leader learns the swarm from heartbeats: give it a moment
          for (;;) { Json k = Json::parse(net::http_call(c, "GET", "/status")); if ((size_t)k.get("nodes_alive").num(0) >= want || now() > ready) { status(); break; } std::this_thread::sleep_for(std::chrono::milliseconds(500)); }
          fprintf(stderr, "found the leader at %s (term %ld)\n", c.c_str(), term_); return true;
        } catch (std::exception&) {}
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    }
    return false;
  }
  // After a failure the run cannot go on from memory (shards may have been restored to an older snapshot, a worker rebooted, the leader changed): find where training
  // stands in the shards' own state and take the hold again. A standing run keeps trying (the swarm may be short of workers for a while); a finite one tries once.
  bool recover(long& done, bool patient, std::string& why) {
    int wait_s = 5;
    for (;;) {
      std::string err;
      try { if (locate(done, err)) { take_hold(false); return true; } why = err; }
      catch (LeaderLost& e) { why = e.what(); if (!reattach(why)) return false; continue; }
      catch (std::exception& e) { why = e.what(); }
      if (!patient || g_stop.load()) return false;
      fprintf(stderr, "cannot go on yet (%s): trying again in %d s\n", why.substr(0, 150).c_str(), wait_s); fflush(stderr);
      for (int i = 0; i < wait_s * 10 && !g_stop.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
      wait_s = std::min(60, wait_s * 2);
    }
  }
  // Where does training stand, and is the model in a state to continue? (After a reboot or a partial loss: back to the newest snapshot every shard has; after a
  // killed run: finish or refuse a torn commit.)
  bool locate(long& done, std::string& err) {
    wait_for_nodes();
    if (o_.ram) sync_with_snapshots();
    return find_start(done, err);
  }
  // The leader notices a silent node only after a few seconds, so right after a reboot it still lists nodes as alive that have only just been restarted and do not answer yet. Judging the
  // swarm by the nodes that happen to answer would look like a partial loss (or, if none answers, like a lost model): give them a few seconds first.
  void wait_for_nodes() {
    for (int attempt = 0; attempt < 15; attempt++) {
      size_t silent = 0; for (auto& a : alive_nodes()) if (!rpc_t(a.host, a.port, "PING", nullptr, 500, 2000).ok) silent++;
      if (silent == 0) return;
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }
  // How the model is held while this run goes on: with the working state in the workers' RAM the disk copies are not touched, so the model stays in service and the
  // master serves it at a published version (the one this run starts from, then every snapshot); otherwise it changes on disk with every step: out of service.
  // Also called again after a change of leader: the new master knows nothing of this run yet.
  void take_hold(bool first) {
    hold_ = (o_.ram && set_training(true)) ? Hold::Serving : Hold::None;
    if (refused_) return;   // another trainer holds the model: this run does not touch it (not even maintenance mode)
    if (o_.ram) {
      ram_ = enter_ram_mode();
      if (first) {
        if (ram_) printf("working state kept in the workers' RAM, snapshot to disk every %d steps and at the end%s\n", o_.snapshot_every, hold_ == Hold::Serving ? "; the model stays in service (served at its last snapshot)" : "");
        else fprintf(stderr, "note: a worker cannot keep the training state in RAM (no tmpfs, or not enough RAM): committing every step to disk instead\n");
      }
    }
    if (hold_ == Hold::Serving && !ram_) { set_training(false); hold_ = Hold::None; }
    if (hold_ == Hold::None) { set_maintenance(true); hold_ = Hold::Maintenance; }
  }
  // SPARE CYCLES. The swarm's users come first and training takes what they leave: while requests are being served (one is running, or one ended within the last two seconds) a standing
  // run takes only the share of the time that the owner's policy reserves for training (`train_reserve`, 25% by default) - after a step of t seconds it waits t x (1 - f) / f - and when nobody
  // asks, it takes everything. It only changes WHEN steps run, never what they compute. (A run with an end, started by hand, is not paced: it is asked for its full speed.)
  void pace(double step_s) {
    if (o_.steps > 0 || !o_.yield) return;
    if (now() - pace_checked_ >= 1.0) {
      pace_checked_ = now();
      try { const Json st = status(); busy_ = !st.get("requests").get("active").a.empty() || st.get("requests").get("idle_s").num(1e9) < 2.0; reserve_ = st.get("budget").get("train_reserve").num(0.25); } catch (...) {}
    }
    if (!busy_) return;
    const double f = std::min(0.9, std::max(0.02, reserve_)), wait = std::min(30.0, step_s * (1 - f) / f);
    for (double w = 0; w < wait && !g_stop.load(); w += 0.05) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    paced_s_ += wait;
  }
  double pace_checked_ = 0, reserve_ = 0.25, paced_s_ = 0; bool busy_ = false;
  std::vector<std::string> route_;   // the nodes of the route of the last training step (token accounts: each earns an equal part of the step's tokens)
  std::map<std::string, double> used_;   // the bytes of each corpus chunk this run has sampled since the last report: the leader retires chunks the training has used up (the rolling corpus)
  // Every 5 s at a step boundary: should the trainer hold still while the nodes make their int8 copies of this version (the int8 snapshot, docs/DESIGN.md "int8 serving")? The leader answers.
  void int8_hold_point() {
    const double t = (double)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); if (t - hold_asked_ < 5) return; hold_asked_ = t;
    auto asks = [&] { try { return auth::admin_call(o_.master, "/admin/int8hold", "{}").find("\"hold\":true") != std::string::npos; } catch (...) { return false; } };
    bool first = true; while (asks() && !g_stop.load()) { if (first) { fprintf(stderr, "the int8 snapshot: holding still until every node has its int8 copy of this version\n"); first = false; } try { auth::admin_call(o_.master, "/admin/train", "{\"keepalive\":true}"); } catch (...) {} std::this_thread::sleep_for(std::chrono::seconds(2)); }
    if (!first) fprintf(stderr, "the int8 snapshot is done: training goes on\n");
    hold_asked_ = (double)std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  double hold_asked_ = 0;
  void report(int step, double loss, float gnorm, float lr, double tok_s, bool active, long tokens_per_step = 0) {   // progress for `ctl status` and the dashboard (best effort)
    char b[400]; snprintf(b, sizeof b, "{\"active\":%s,\"trainer\":\"%s\",\"step\":%d,\"steps\":%d,\"loss\":%.6g,\"gnorm\":%.6g,\"lr\":%.6g,\"tok_s\":%.1f,\"tps\":%ld}", active ? "true" : "false", o_.trainer.c_str(), step, o_.steps, loss, (double)gnorm, (double)lr, tok_s, tokens_per_step);
    std::string body = b; if (!used_.empty()) { body.pop_back(); body += ",\"used\":{"; bool first = true; for (auto& [n, v] : used_) { char u[64]; snprintf(u, sizeof u, "%s\"%s\":%.0f", first ? "" : ",", n.c_str(), v); body += u; first = false; } body += "}}"; used_.clear(); }
    if (!o_.outer && active && !route_.empty()) { body.pop_back(); body += ",\"route\":["; for (size_t i = 0; i < route_.size(); i++) body += (i ? ",\"" : "\"") + route_[i] + "\""; body += "]}"; }   // (the nodes whose shards computed this step: the leader credits their token accounts)
    try { auth::admin_call(o_.master, "/admin/train", body); } catch (...) {}
  }
  // The calls that switch the leader's mode (and release it again) must not be lost: tried up to three times, half a second apart (a leader that is busy answers 503, or not at all, for a moment).
  std::string admin_retry(const char* path, const std::string& body) {
    for (int i = 0; i < 3; i++) {
      const auto t0 = std::chrono::steady_clock::now(); auto ms = [&] { return (long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count(); };
      try { std::string r = auth::admin_call(o_.master, path, body); if (!r.empty()) return r; } catch (std::exception& e) { if (i == 2) throw; fprintf(stderr, "%s: %s after %ld ms - again\n", path, e.what(), ms()); }
      fprintf(stderr, "%s: the leader answered '%s' after %ld ms - again\n", path, net::last_http_status().c_str(), ms()); std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    return std::string();   // (the caller's JSON parse then fails with the reason)
  }
  void set_maintenance(bool on) {
    try { Json r = Json::parse(admin_retry("/admin/maintenance", on ? "{\"on\":true}" : "{\"on\":false}"));
      if (!r.get("ok").b) fprintf(stderr, "master: %s\n", r.get("message").s.c_str()); }
    catch (std::exception& e) { fprintf(stderr, "maintenance %s failed: %s (the leader said: %s)\n", on ? "on" : "off", e.what(), net::last_http_status().c_str()); }
  }
  // Training mode of the master: the model stays in service and is served at published versions. false = the master refused (or is an older one):
  // the caller falls back to maintenance mode.
  bool set_training(bool on) {
    try { Json r = Json::parse(admin_retry("/admin/training", std::string("{\"on\":") + (on ? "true" : "false") + ",\"trainer\":\"" + o_.trainer + "\"}"));
      if (!r.get("ok").b) { if (on && r.get("message").s.rfind("another trainer", 0) == 0) { refused_ = true; refusal_ = r.get("message").s; return false; }
        fprintf(stderr, "master: %s%s\n", r.get("message").s.c_str(), on ? " (the model is out of service during this run)" : ""); return false; }
      return true; }
    catch (std::exception& e) { if (!on) fprintf(stderr, "training mode off failed: %s (the leader said: %s)\n", e.what(), net::last_http_status().c_str()); return false; }
  }
  enum class Hold { None, Serving, Maintenance }; Hold hold_ = Hold::None;
  bool refused_ = false; std::string refusal_;   // the leader refused this run's claim: another trainer is training the model
  std::mutex ka_mu_; std::string ka_master_; std::atomic<bool> ka_stop_{false}; std::thread ka_;   // keepalives to the leader while a step takes long
  void release() {   // give the model back to the master's normal mode (once)
    const Hold h = hold_; hold_ = Hold::None;
    if (h == Hold::Serving) set_training(false); else if (h == Hold::Maintenance) set_maintenance(false);
  }
  void read_config(const Json& st) { const Json& c = st.get("config"); cfg_.vocab = (int)c.get("vocab").num(); cfg_.d = (int)c.get("d").num(); cfg_.layers = (int)c.get("layers").num(); cfg_.heads = (int)c.get("heads").num(); cfg_.ctx = (int)c.get("ctx").num(); cfg_.ff = (int)c.get("ff").num(); cfg_.arch = (int)c.get("arch").num(0); cfg_.kvh = (int)c.get("kv_heads").num(0); cfg_.experts = (int)c.get("experts").num(0); cfg_.topk = (int)c.get("topk").num(0); cfg_.egroup = (int)c.get("egroup").num(0); if (cfg_.kvh == cfg_.heads) cfg_.kvh = 0; }
  std::string cfgs() const { return std::to_string(cfg_.vocab) + " " + std::to_string(cfg_.d) + " " + std::to_string(cfg_.layers) + " " + std::to_string(cfg_.heads) + " " + std::to_string(cfg_.ctx) + " " + ffs(cfg_); }
  std::string specs(const Hop& h) const { std::string r; for (auto& s : h.shards) r += (r.empty() ? "" : ",") + s + "@" + std::to_string(ver_.at(s)); return r; }
  static unsigned bits(float f) { unsigned u; memcpy(&u, &f, 4); return u; }

  // The TRUE version of every shard on every node, asked from the workers themselves (the master's view is a heartbeat old, and
  // training changes every version many times a second). A node that does not answer is not used.
  std::map<std::string, std::map<std::string, long>> actual_versions(const std::vector<Addr>& nodes) {
    std::map<std::string, std::map<std::string, long>> r;
    for (auto& a : nodes) { auto x = rpc_t(a.host, a.port, "TVER", nullptr, 1000, 10000); if (!x.ok) continue; auto& m = r[a.node]; std::istringstream ls(x.payload); std::string sh; long v; while (ls >> sh >> v) m[sh] = v; }
    return r;
  }
  // Route over live nodes that hold the CURRENT version of each shard (consecutive shards on one node = one hop), skipping recently
  // failed nodes. Replicas that fell behind are re-synced from a current holder first, so redundancy is real during training.
  bool plan(const Json& st, Plan& p, std::string& err, bool torn_ok = false) {
    std::map<std::string, Addr> alive;
    for (auto& n : st.get("nodes").a) if (n.get("state").s == "alive") { std::string ad = n.get("address").s; auto c = ad.rfind(':'); alive[n.get("name").s] = Addr{n.get("name").s, ad.substr(0, c), atoi(ad.c_str() + c + 1)}; }
    std::map<std::string, double> speed; for (auto& n : st.get("nodes").a) speed[n.get("name").s] = n.get("bench").num(0);   // what each node measured of itself at its start: when two nodes could run the same shards, the faster one does
    std::vector<Addr> all; for (auto& [n, a] : alive) all.push_back(a);
    auto actual = actual_versions(all); auto order = shard_names(cfg_);
    for (auto& sh : order) { long mx = -1; for (auto& [n, m] : actual) { auto it = m.find(sh); if (it != m.end()) mx = std::max(mx, it->second); } if (mx < 0) { err = "no live node holds shard '" + sh + "'"; return false; } ver_[sh] = mx; }
    long v0 = ver_[order[0]]; if (!torn_ok) for (auto& sh : order) if (ver_[sh] != v0) { err = "shards are at different versions (" + sh + " is at " + std::to_string(ver_[sh]) + ", " + order[0] + " at " + std::to_string(v0) + ")"; return false; }
    auto usable = [&](const std::string& nd) { auto b = bad_until_.find(nd); return b == bad_until_.end() || b->second < now(); };
    std::map<std::string, std::set<std::string>> cand;
    for (auto& [nd, m] : actual) for (auto& [sh, v] : m) if (v == ver_[sh] && usable(nd)) cand[sh].insert(nd);
    for (auto& [nd, m] : actual) for (auto& [sh, v] : m) {   // heal: a replica behind the current version fetches it from a current holder
      if (v >= ver_[sh] || !usable(nd) || cand[sh].empty()) continue;
      const Addr& src = alive[*cand[sh].begin()];
      auto r = rpc_t(alive[nd].host, alive[nd].port, "FETCH " + sh + " " + src.host + " " + std::to_string(src.port), nullptr, 2000, 120000);
      if (r.ok) cand[sh].insert(nd);
    }
    p = Plan();
    auto build = [&](std::map<std::string, std::set<std::string>>& cd, std::vector<Hop>& hops) -> bool {   // consecutive shards on one node = one hop
      size_t pos = 0;
      while (pos < order.size()) {
        std::string best; size_t best_run = 0;
        for (auto& nd : cd[order[pos]]) { size_t run = 0; while (pos + run < order.size() && cd[order[pos + run]].count(nd)) run++; if (run > best_run || (run == best_run && run > 0 && speed[nd] > speed[best])) { best_run = run; best = nd; } }
        if (best.empty()) { err = "no usable node holds the current version of shard '" + order[pos] + "'"; return false; }
        Hop h; h.a = alive[best]; h.shards.assign(order.begin() + pos, order.begin() + pos + best_run); hops.push_back(h); pos += best_run;
      }
      return true;
    };
    if (!build(cand, p.hops)) return false;
    std::map<std::string, std::set<std::string>> used; for (auto& h : p.hops) for (auto& s : h.shards) used[s].insert(h.a.node);
    // --dp auto (o_.dp == 0): as many groups as there are complete copies of the model on live nodes right now (at most kDpAutoMax, and no more than the batch has sequences): a helper that joins is used from the next
    // step, one that leaves is not missed (the step in flight is retried on the copies that are left). The groups are summed in group order as always, so a run with a helper is a valid run, but not bit for bit the run without one.
    const int want = o_.dp > 0 ? o_.dp : std::max(1, std::min(std::min(kDpAutoMax, o_.batch), dp_target()));
    for (int g = 1; g < want; g++) {   // data parallelism: every further group gets replicas the earlier groups do not use for that shard
      auto cd = cand; for (auto& [sh, nodes] : used) for (auto& nd : nodes) cd[sh].erase(nd);
      std::vector<Hop> hops; std::string why;
      if (!build(cd, hops)) { if (o_.dp == 0) { err.clear(); break; } err = "--dp " + std::to_string(o_.dp) + " needs " + std::to_string(o_.dp) + " current replicas of every shard on live nodes (replication >= " + std::to_string(o_.dp) + "): " + err; return false; }
      for (auto& h : hops) for (auto& s : h.shards) used[s].insert(h.a.node);
      p.groups.push_back(hops);
    }
    dp_used_ = (int)p.groups.size() + 1;
    if (o_.dp == 0 && (int)p.groups.size() + 1 != dp_seen_) { dp_seen_ = (int)p.groups.size() + 1; printf("training now uses %d complete cop%s of the model at the same time (--dp auto)\n", dp_seen_, dp_seen_ == 1 ? "y" : "ies"); fflush(stdout); }
    for (auto& h : p.hops) for (auto& s : h.shards) for (auto& nd : cand[s]) if (nd != h.a.node) p.replicas[s].push_back(alive[nd]);
    for (auto& [n, m] : actual) p.nodes.push_back(alive[n]);
    return true;
  }
  // Run the jobs concurrently (they are independent calls to different workers); the first exception is rethrown once all have finished.
  static void par(std::vector<std::function<void()>>& jobs) {
    if (jobs.size() == 1) { jobs[0](); return; }
    std::vector<std::thread> th; std::exception_ptr first; std::mutex mu;
    for (auto& j : jobs) th.emplace_back([&] { try { j(); } catch (...) { std::lock_guard<std::mutex> lk(mu); if (!first) first = std::current_exception(); } });
    for (auto& t : th) t.join();
    if (first) std::rethrow_exception(first);
  }
  net::Reply call(const Addr& a, const std::string& line, const std::string* payload = nullptr, int io_ms = 600000) {
    auto r = rpc_t(a.host, a.port, line, payload, 2000, io_ms);
    if (!r.ok && r.line.find("stale-term") != std::string::npos) throw LeaderLost("the swarm has a newer leader (" + r.line.substr(0, 60) + ")");
    if (!r.ok) {
      std::string node = a.node;   // a chained step names the worker that failed ("ERR @node: reason"), however deep in the chain it was
      if (r.line.rfind("ERR @", 0) == 0) { const size_t c = r.line.find(':', 5); if (c != std::string::npos) node = r.line.substr(5, c - 5); }
      throw StepFailure(node, r.line.substr(0, 300));
    }
    return r;
  }
  long rid_ = 0;   // the attempt number of the step in progress: chains of an aborted attempt are refused by the workers
  // Where did training stop? Every shard's AdamW state records its step. If a previous run died while committing, some shards are one
  // step ahead of the others: finish that commit if the staged updates still exist, otherwise refuse (never train on a torn model).
  bool find_start(long& done, std::string& err) {
    for (int round = 0; round < 2; round++) {
      Json st = status(); Plan p; if (!plan(st, p, err, round == 0)) return false;   // (round 0 accepts shards one step apart: that is what a torn commit looks like, and this function repairs it)
      long tmin = LONG_MAX, tmax = -1;
      for (auto& hop : p.hops) for (auto& sh : hop.shards) {
        auto r = rpc_t(hop.a.host, hop.a.port, "TINFO " + sh, nullptr, 2000, 20000); long v = 0, t = -1; if (r.ok) sscanf(r.line.c_str(), "OK %ld %ld", &v, &t);
        t = std::max(0L, t); tmin = std::min(tmin, t); tmax = std::max(tmax, t);
      }
      if (tmin == tmax) { done = tmax; return true; }
      if (round == 1) break;
      fprintf(stderr, "a previous run was interrupted while committing (shards are at optimizer steps %ld..%ld): completing the commit of step %ld\n", tmin, tmax, tmax);
      std::string all; for (auto& sh : shard_names(cfg_)) all += (all.empty() ? "" : ",") + sh;
      for (auto& a : p.nodes) rpc_t(a.host, a.port, "TCOMMIT " + std::to_string(tmax) + " " + all, nullptr, 2000, 120000);
      std::this_thread::sleep_for(std::chrono::milliseconds(2500));
    }
    err = "shards are at different optimizer steps and the staged update is gone; restore a consistent model (re-push a saved one) first";
    return false;
  }

  // ---- RAM-resident working state (the workers' side: TRAMON / TSNAP / TSNAPGC / TSNAPS / TRESTORE; docs/DESIGN.md, "Write endurance") ----------------
  bool ram_ = false;
  std::vector<Addr> alive_nodes() {
    Json st = status(); std::vector<Addr> v;
    for (auto& n : st.get("nodes").a) if (n.get("state").s == "alive") { std::string ad = n.get("address").s; auto c = ad.rfind(':'); v.push_back(Addr{n.get("name").s, ad.substr(0, c), atoi(ad.c_str() + c + 1)}); }
    return v;
  }
  std::vector<net::Reply> ask_all(const std::vector<Addr>& nodes, const std::string& line, int io_ms = 600000) {   // the same request to every node, in parallel
    std::vector<net::Reply> r(nodes.size()); std::vector<std::thread> th;
    for (size_t i = 0; i < nodes.size(); i++) th.emplace_back([&, i] { r[i] = rpc_t(nodes[i].host, nodes[i].port, line, nullptr, 2000, io_ms); });
    for (auto& t : th) t.join();
    return r;
  }
  std::string all_shards() const { std::string a; for (auto& s : shard_names(cfg_)) a += (a.empty() ? "" : ",") + s; return a; }
  // Every node moves the shards it holds into RAM. All or nothing: if any node cannot, none does and the run commits every step to disk.
  bool enter_ram_mode() {
    auto nodes = alive_nodes(); auto rs = ask_all(nodes, "TRAMON " + all_shards()); bool ok = true;
    for (auto& r : rs) { if (!r.ok) { ok = false; continue; } std::istringstream ls(r.payload); std::string s, m; while (ls >> s >> m) if (m == "disk") ok = false; }
    if (!ok) ask_all(nodes, "TRESTORE -1");
    return ok;
  }
  int snap_every_ = 0;   // the snapshot interval in force: it doubles (up to 8x) while a worker's write budget is used up, and relaxes again afterwards
  bool snapshot(long step, bool fin = false) {   // every node writes its RAM-resident shards to disk as a set; only when all have, the older sets are deleted
    auto nodes = alive_nodes(); auto rs = ask_all(nodes, "TSNAP " + std::to_string(step) + (fin ? " final" : ""));
    for (auto& r : rs) if (!r.ok) {
      const bool budget = r.line.find("write budget") != std::string::npos;
      if (budget) { snap_every_ = std::min(snap_every_ * 2, o_.snapshot_every * 8); fprintf(stderr, "a worker's disk write budget is used up (%s): snapshots every %d steps for now\n", r.line.substr(0, 150).c_str(), snap_every_); }
      else fprintf(stderr, "warning: the snapshot at step %ld failed (%s): the previous one stays valid\n", step, r.line.c_str());
      for (auto& q : rs) if (q.ok) {}   // the nodes that did write keep their set; the older ones are only deleted after a complete snapshot
      return false;
    }
    snap_every_ = std::max(o_.snapshot_every, snap_every_ / 2);
    // Publish = promote: the snapshot becomes the live disk copy as well (a hard link on each worker: nothing is written). So the published version is what a
    // worker that restarts, or a leader that has just been elected, sees - the served model never falls back to the version this run started from.
    if (!fin) for (auto& r : ask_all(nodes, "TPROMOTE " + std::to_string(step))) if (!r.ok) fprintf(stderr, "warning: a worker could not make the snapshot its live copy: %s\n", r.line.substr(0, 150).c_str());
    // While the model is served from the snapshots the one before this stays too: sessions that began on it finish there, and the master moves to the new
    // one only once every shard has it. (Otherwise only the newest set is kept: a set is a full copy of weights and optimizer state.)
    ask_all(nodes, "TSNAPGC " + std::to_string(hold_ == Hold::Serving && last_snap_ >= 0 ? last_snap_ : step) + " " + std::to_string(hold_ == Hold::Serving ? kServeGraceS : 0)); last_snap_ = step; return true;
  }
  long last_snap_ = -1;   // the newest complete snapshot of this run
  static constexpr int kServeGraceS = 30;   // while the model is served from snapshots, a set stays at least this long (the master's view of a worker is a heartbeat old)
  void finish_ram(long step) {   // training ended with a consistent model at `step`: make it durable and go back to ordinary files
    if (!ram_) return;
    if (last_snap_ != step && !snapshot(step, true)) { fprintf(stderr, "the final snapshot failed: the training state stays in the workers' RAM; run the same command again to continue or to retry\n"); return; }   // (a periodic snapshot at this very step is already the final one)
    auto nodes = alive_nodes(); ask_all(nodes, "TRESTORE " + std::to_string(step)); ram_ = false;   // the disk copies are now the final model
    release();                                                                                         // the master goes back to serving them (sessions on the last snapshot carry on: it is the same version)
    ask_all(nodes, "TSNAPGC 4611686018427387904");                                                     // and only now the snapshot sets can go
    if (o_.outer) o_.outer->snapshot(step);
  }
  long common_snapshot(const std::vector<Addr>& nodes) {   // the newest step for which every shard has a complete set on some node, or -1
    std::map<std::string, std::set<long>> have;
    for (auto& r : ask_all(nodes, "TSNAPS", 60000)) if (r.ok) { std::istringstream ls(r.payload); std::string s; long st, v; while (ls >> s >> st >> v) have[s].insert(st); }
    long best = -1; if (have.empty() || have.size() < shard_names(cfg_).size()) return -1;
    for (long st : have.begin()->second) { bool all = true; for (auto& sh : shard_names(cfg_)) if (!have[sh].count(st)) { all = false; break; } if (all) best = std::max(best, st); }
    return best;
  }
  // After a reboot the RAM state is gone and the disk holds the last snapshot; after a partial loss the survivors are ahead of the rebooted. If some shard has
  // no copy at the newest step, or the disk is behind the snapshots, go back to the newest snapshot every shard has (training then replays the same steps).
  void sync_with_snapshots() {
    auto nodes = alive_nodes(); const long snap = common_snapshot(nodes); if (snap < 0) return;
    std::map<std::string, long> best; for (auto& sh : shard_names(cfg_)) best[sh] = -1;
    for (auto& a : nodes) {
      auto x = rpc_t(a.host, a.port, "TVER", nullptr, 1000, 10000); if (!x.ok) continue;
      std::istringstream ls(x.payload); std::string sh; long v; while (ls >> sh >> v) {
        auto r = rpc_t(a.host, a.port, "TINFO " + sh, nullptr, 2000, 20000); long vv = 0, t = -1; if (r.ok) sscanf(r.line.c_str(), "OK %ld %ld", &vv, &t);
        if (best.count(sh)) best[sh] = std::max(best[sh], std::max(0L, t));
      }
    }
    long lo = LONG_MAX, hi = -1; for (auto& [sh, t] : best) { lo = std::min(lo, t); hi = std::max(hi, t); }
    if (lo >= 0 && hi - lo <= 1 && hi >= snap) return;   // the live state is complete, consistent and not older than the snapshots (a one-step gap is a torn commit: find_start completes it)
    fprintf(stderr, "restoring the snapshot at step %ld (the live shards are at steps %ld..%ld)\n", snap, lo, hi);
    set_maintenance(true);   // the live copies are replaced under the served model: out of service for the moment, so no answer mixes the two versions
    ask_all(nodes, "TRESTORE " + std::to_string(snap));
    set_maintenance(false);
  }
  void abort_nodes(const std::vector<Addr>& nodes) {   // TABORT to every node at once (a node that does not answer is skipped)
    std::vector<std::thread> th; for (auto& a : nodes) th.emplace_back([&, a] { rpc_t(a.host, a.port, "TABORT", nullptr, 1000, 15000); });
    for (auto& t : th) t.join();
  }
  void abort_all(const Json* st) {
    try { Json s = st ? *st : status(); for (auto& n : s.get("nodes").a) if (n.get("state").s == "alive") { std::string ad = n.get("address").s; auto c = ad.rfind(':'); rpc_t(ad.substr(0, c), atoi(ad.c_str() + c + 1), "TABORT", nullptr, 1000, 10000); } } catch (...) {}
  }

  double run_step(int step, const std::string& data, size_t ntr, float& gnorm) {
    for (int attempt = 0;; attempt++) {
      try { return try_step(step, data, ntr, gnorm); }
      catch (FatalStep&) { throw; }
      catch (LeaderLost&) { throw; }
      catch (std::exception& e) {
        if (auto* sf = dynamic_cast<StepFailure*>(&e)) bad_until_[sf->node] = now() + 15;
        fprintf(stderr, "step %d attempt %d failed: %s\n", step, attempt + 1, e.what());
        abort_all(nullptr);
        if (attempt >= o_.retries) throw std::runtime_error(std::string("giving up on step ") + std::to_string(step) + ": " + e.what());
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));   // let heartbeats settle, then re-plan
      }
    }
  }

  // ... then commit everywhere. From here the step is final: every shard must be committed on at least one node.
  void commit_step(const Plan& P, int step, const std::string& all) {
    std::map<std::string, int> committed;
    { std::mutex cm; std::vector<std::function<void()>> jobs;
      // (TCOMMIT is idempotent - a node that has committed a shard answers without it the second time - so a failed call is tried again; and a shard that no reply names is checked at the nodes before the step is
      // called lost: a reply can be lost AFTER the node committed.)
      for (auto& a : P.nodes) jobs.push_back([&, a] {
        for (int attempt = 0; attempt < 3; attempt++) {
          auto rc = rpc_t(a.host, a.port, "TCOMMIT " + std::to_string(step) + " " + all, nullptr, 2000, 120000);
          if (rc.ok) { std::istringstream ls(rc.payload); std::string s; std::lock_guard<std::mutex> lk(cm); while (ls >> s) committed[s]++; return; }
          std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
      });
      par(jobs); }
    for (auto& hop : P.hops) for (auto& sh : hop.shards) if (!committed[sh]) {
      bool there = false; for (auto& a : P.nodes) { auto r = rpc_t(a.host, a.port, "TINFO " + sh, nullptr, 2000, 20000); long v = 0, t = -1; if (r.ok && sscanf(r.line.c_str(), "OK %ld %ld", &v, &t) == 2 && t == step) { there = true; break; } }   // a node holds the shard at this step: it was committed
      if (there) { committed[sh] = 1; continue; }
      throw FatalStep("commit incomplete: no node committed shard " + sh + " for step " + std::to_string(step) + " - restore from a checkpoint");
    }
  }

  // ---- outer mode: a step is an arrival of an island (see OuterFeed) ----------------------------------------------------------------------------------------------------------------------------------------------
  bool outer_idle_ = false, outer_first_ = true;   // outer_idle_: stopped while waiting for an arrival (no step was taken); outer_first_: the next step starts the momentum from zero
  double outer_step(int step, float& gn) {
    gn = 0; outer_idle_ = false; OuterArrival a;
    for (;;) {
      for (;;) { if (g_stop.load()) { outer_idle_ = true; return 0; } if (o_.outer->next(a, 200)) break; }
      const long stale = a.weighted ? 0 : (long)step - 1 - a.base;
      if (!a.weighted && (a.base < 0 || a.base > (long)step - 1)) { o_.outer->refused(a, "unknown base version"); continue; }
      if (!a.weighted && o_.outer_p.max_stale > 0 && stale > o_.outer_p.max_stale) { o_.outer->refused(a, "your weights are " + std::to_string(stale) + " outer steps old (the limit is " + std::to_string(o_.outer_p.max_stale) + "): pull again"); continue; }
      const float scale = a.weighted ? 1.f : (1.f / (float)std::max(1, o_.outer_p.islands)) * islands::stale_weight(stale, o_.outer_p.alpha);
      for (int attempt = 0;; attempt++) {
        try { outer_try(step, a, scale); break; }
        catch (FatalStep& e) { o_.outer->failed(a, e.what()); throw; }
        catch (LeaderLost& e) { o_.outer->failed(a, "the swarm's leader changed: push again"); throw; }
        catch (std::exception& e) {
          if (auto* sf = dynamic_cast<StepFailure*>(&e)) bad_until_[sf->node] = now() + 15;
          fprintf(stderr, "outer step %d attempt %d failed: %s\n", step, attempt + 1, e.what()); abort_all(nullptr);
          if (attempt >= o_.retries) { o_.outer->failed(a, std::string("giving up: ") + e.what()); throw std::runtime_error(std::string("giving up on outer step ") + std::to_string(step) + ": " + e.what()); }
          std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        }
      }
      outer_first_ = false; o_.outer->applied(a, step, stale, scale);
      printf("outer step %d: arrival from %.16s (started at version %ld, %ld outer steps old), weight %.4f\n", step, a.peer.c_str(), a.base, stale, (double)scale); fflush(stdout);
      return 0;
    }
  }
  void outer_try(int step, const OuterArrival& a, float scale) {
    Json st = status(); Plan P; std::string err; if (!plan(st, P, err)) throw std::runtime_error("cannot plan a route: " + err);
    const long rid = ++rid_;
    { std::vector<std::function<void()>> jobs; for (auto& n : P.nodes) jobs.push_back([&, n] { call(n, "TZERO " + std::to_string(rid), nullptr, 30000); }); par(jobs); }   // clean slate: no staged updates anywhere
    islands::Tensors d; if (!islands::decode_delta(cfg_, a.payload, a.fmt == "q8", d, a.part)) throw FatalStep("the pseudo-gradient does not fit this model");
    if (a.part != "all") for (auto& sp : model_specs(cfg_)) if (!d.count(sp.name)) d[sp.name].assign(spec_numel(sp), 0.f);   // (a part: the rest of the model gets a zero update)
    std::string all; { std::vector<std::function<void()>> jobs; std::mutex wm;
      for (auto& hop : P.hops) for (auto& sh : hop.shards) {
        all += (all.empty() ? "" : ",") + sh;
        std::string slice; for (auto& sp : shard_specs(cfg_, sh)) { auto it = d.find(sp.name); if (it == d.end() || it->second.size() != spec_numel(sp)) throw FatalStep("the pseudo-gradient has no tensor " + sp.name); slice.append((const char*)it->second.data(), it->second.size() * 4); }
        std::string reps; for (auto& r : P.replicas[sh]) reps += " " + r.host + ":" + std::to_string(r.port);
        const std::string line = "OUTERSTAGE " + cfgs() + " " + sh + "@" + std::to_string(ver_.at(sh)) + " " + std::to_string(step) + " " + std::to_string(bits(o_.outer_p.lr)) + " " + std::to_string(bits(o_.outer_p.mom)) + " " + std::to_string(bits(scale)) + " " + (outer_first_ ? "1" : "0") + reps;
        jobs.push_back([&, ad = hop.a, sh, line, slice] { auto rs = call(ad, line, &slice, 600000);
          if (!rs.payload.empty()) { std::lock_guard<std::mutex> lk(wm); fprintf(stderr, "warning: shard %s: replica(s) did not take the staged update (they will be repaired): %s\n", sh.c_str(), rs.payload.c_str()); } });
      }
      par(jobs); }
    commit_step(P, step, all);
  }

  double try_step(int step, const std::string& data, size_t ntr, float& gnorm_out) {
    Json st = status();
    Plan P; std::string err; if (!plan(st, P, err)) throw std::runtime_error("cannot plan a route: " + err);
    { route_.clear(); std::set<std::string> seen; for (auto& a : P.nodes) if (!a.node.empty() && seen.insert(a.node).second) route_.push_back(a.node); }
    const bool timing = getenv("SWARM_TIMING") != nullptr; double t_mark = now(); std::string tline;
    auto lap = [&](const char* what) { const double t = now(); if (timing) { char b[64]; snprintf(b, sizeof b, " %s %.0f ms", what, (t - t_mark) * 1e3); tline += b; } t_mark = t; };
    const long rid = ++rid_;
    { std::vector<std::function<void()>> jobs; for (auto& a : P.nodes) jobs.push_back([&, a] { call(a, "TZERO " + std::to_string(rid), nullptr, 30000); }); par(jobs); }   // clean slate: no gradients, no staged updates anywhere
    lap("zero");
    const int T = cfg_.ctx, B = o_.batch; const size_t rows = (size_t)B * T;
    // THE DATA. From a corpus on this machine the trainer cuts the windows out and sends the tokens. From the swarm's corpus it only DESCRIBES them (chunk, offset, length,
    // who holds the chunk) and the first hop fetches the bytes itself (TCHAIND); without chaining (--no-chain) this process fetches them.
    std::vector<std::vector<int>> batch; std::vector<std::string> windows;
    if (swarm_data_) {
      const size_t span = tok_ ? (size_t)bpe::span_bytes(T) : (size_t)T + 1;   // the bytes of the corpus a window needs: for tokens, a span the first hop tokenizes (it starts one byte early)
      const auto starts = tok_ ? sample_starts_span(ntr, span, B, o_.seed, step, 1) : sample_starts(ntr, T, B, o_.seed, step); std::vector<std::vector<data::Segment>> segs(B); std::set<std::string> names;
      for (int b = 0; b < B; b++) { segs[b] = layout_.cut(tok_ ? starts[b] - 1 : starts[b], span); if (segs[b].empty()) throw std::runtime_error("a training window lies outside the corpus"); for (auto& sg : segs[b]) { names.insert(sg.shard); used_[sg.shard] += (double)sg.len; } }
      const auto holders = holders_of(names);
      for (int b = 0; b < B; b++) for (auto& sg : segs[b]) { auto it = holders.find(sg.shard); if (it != holders.end()) sg.holders = it->second; }
      if (o_.chain) for (int b = 0; b < B; b++) windows.push_back(data::encode_window(segs[b]));
      else {
        batch.assign(B, std::vector<int>(T + 1));
        for (int b = 0; b < B; b++) { std::string w, e; for (auto& sg : segs[b]) { std::string part; if (!data::fetch_segment(sg, nullptr, part, e)) throw std::runtime_error(e); w += part; }
          if (tok_) bpe::window_tokens(*tok_, w, true, (size_t)T + 1, batch[b]); else for (int i = 0; i <= T; i++) batch[b][i] = (unsigned char)w[i]; }
      }
    } else batch = tok_ ? sample_batch_tokens(*tok_, data, ntr, T, B, o_.seed, step) : sample_batch(data, ntr, T, B, o_.seed, step);
    std::string tokens, targets;
    if (!(swarm_data_ && o_.chain)) {
      tokens.assign(rows * 4, '\0'); targets.assign(rows * 4, '\0');
      for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) { int32_t x = batch[b][t], y = batch[b][t + 1]; memcpy(&tokens[((size_t)b * T + t) * 4], &x, 4); memcpy(&targets[((size_t)b * T + t) * 4], &y, 4); }
    }
    // MICRO-BATCH PIPELINE. The batch is cut into M contiguous groups of sequences. Forward passes are stateless (the backward hop recomputes from its stored
    // input), so they run concurrently, which keeps every hop busy; but gradients ACCUMULATE on a worker in the order its backward calls arrive, and single-process
    // training accumulates sequence by sequence in order. So each hop's backward calls go through a turnstile: micro-batch m may enter hop h only after m-1 has left
    // it. Every worker therefore sums its gradients in exactly the single-process order, and the result is bit-identical for any M.
    // DATA PARALLELISM: with G groups the sequences are cut into G contiguous ranges; each group runs its own pipeline over its OWN replicas of every shard, so its
    // gradients are separate (each accumulates from zero over its own sequences in order). Afterwards the other groups' gradients are added to the first group's, in
    // group order (TGRADGET / TGRADADD): the canonical order that `train --dp-groups G` computes on one machine. G = 1 is the plain pipeline.
    const int G = 1 + (int)P.groups.size(); std::vector<const std::vector<Hop>*> routes{&P.hops}; for (auto& g : P.groups) routes.push_back(&g);
    std::vector<float> seq_loss(B, 0.f); const float scale = 1.f / B;   // the scale is per sequence of the WHOLE batch
    std::mutex tmu; std::condition_variable tcv; bool failed = false; std::exception_ptr first;
    std::vector<std::vector<int>> through(G), fthrough(G);   // per group and hop: how many micro-batches have left the hop in the backward / the forward direction
    auto turn = [&](int g, size_t h, int m) { std::unique_lock<std::mutex> lk(tmu); tcv.wait(lk, [&] { return failed || through[g][h] == m; }); if (failed) throw std::runtime_error("another micro-batch failed"); };
    auto left = [&](int g, size_t h) { { std::lock_guard<std::mutex> lk(tmu); through[g][h]++; } tcv.notify_all(); };
    // Forward passes enter each hop in order too: a hop's cores are busy with one micro-batch at a time, so letting all of them in at once would only slow each down
    // and keep them in lockstep. One behind the other, hop h works on micro-batch m while hop h+1 works on m-1: that is the overlap.
    auto fturn = [&](int g, size_t h, int m) { std::unique_lock<std::mutex> lk(tmu); tcv.wait(lk, [&] { return failed || fthrough[g][h] == m; }); if (failed) throw std::runtime_error("another micro-batch failed"); };
    auto fleft = [&](int g, size_t h) { { std::lock_guard<std::mutex> lk(tmu); fthrough[g][h]++; } tcv.notify_all(); };
    std::vector<std::thread> th;
    for (int g = 0; g < G; g++) {
      const std::vector<Hop>& hops = *routes[g]; const size_t Hg = hops.size(); through[g].assign(Hg, 0); fthrough[g].assign(Hg, 0);
      const int g0 = B * g / G, g1 = B * (g + 1) / G, n = g1 - g0;
      const int M = std::max(1, std::min(o_.microbatches > 0 ? o_.microbatches : (int)Hg, n));   // micro-batches of this group
      std::vector<int> lo(M + 1); for (int m = 0; m <= M; m++) lo[m] = g0 + (int)((long)n * m / M);
      auto run_micro = [&, g, Hg](int m, std::vector<int> lo_) {
        try {
          const int Bm = lo_[m + 1] - lo_[m]; const std::string shape = " " + std::to_string(Bm) + " " + std::to_string(T);
          std::vector<std::string> hin(Hg); hin[0] = tokens.substr((size_t)lo_[m] * T * 4, (size_t)Bm * T * 4);
          for (size_t h = 0; h + 1 < Hg; h++) { fturn(g, h, m); hin[h + 1] = call((*routes[g])[h].a, "TFWD " + cfgs() + " " + specs((*routes[g])[h]) + shape, &hin[h]).payload; fleft(g, h); }
          turn(g, Hg - 1, m);   // last hop: head, loss and the first part of backward
          std::string pl = hin[Hg - 1] + targets.substr((size_t)lo_[m] * T * 4, (size_t)Bm * T * 4);
          auto r = call((*routes[g])[Hg - 1].a, "TSTEP " + cfgs() + " " + specs((*routes[g])[Hg - 1]) + shape + " " + std::to_string(bits(scale)), &pl);
          if (r.payload.size() < (size_t)Bm * 4) throw std::runtime_error("short reply from the last hop");
          for (int i = 0; i < Bm; i++) memcpy(&seq_loss[lo_[m] + i], &r.payload[(size_t)i * 4], 4);
          std::string dy = r.payload.substr((size_t)Bm * 4); left(g, Hg - 1);
          for (size_t h = Hg - 1; h-- > 0;) { turn(g, h, m); std::string pb = hin[h] + dy; dy = call((*routes[g])[h].a, "TBWD " + cfgs() + " " + specs((*routes[g])[h]) + shape + " " + std::to_string(bits(scale)), &pb).payload; left(g, h); }
        } catch (...) { { std::lock_guard<std::mutex> lk(tmu); if (!failed) { failed = true; first = std::current_exception(); } } tcv.notify_all(); }
      };
      // CHAINED: the whole micro-batch (forward through every hop and back) is ONE call to the first hop, which passes the activations on itself (Worker::chain_hop).
      // The trainer sends the tokens and targets and gets the losses back; the turnstiles that order the micro-batches live on the workers.
      auto run_chain = [&, g, Hg](int m, std::vector<int> lo_) {
        try {
          const int Bm = lo_[m + 1] - lo_[m]; const auto& hs = *routes[g];
          std::string rest; for (size_t h = 1; h < Hg; h++) rest += (rest.empty() ? "" : ";") + hs[h].a.node + "|" + hs[h].a.host + "|" + std::to_string(hs[h].a.port) + "|" + specs(hs[h]);
          if (rest.empty()) rest = "-";
          std::string pl; if (swarm_data_) { if (tok_) pl += "@tok " + tok_hash_ + "\n"; for (int i = lo_[m]; i < lo_[m + 1]; i++) pl += windows[i] + "\n"; } else pl = tokens.substr((size_t)lo_[m] * T * 4, (size_t)Bm * T * 4) + targets.substr((size_t)lo_[m] * T * 4, (size_t)Bm * T * 4);
          auto r = call(hs[0].a, std::string(swarm_data_ ? "TCHAIND " : "TCHAIN ") + cfgs() + " " + std::to_string(rid) + " " + std::to_string(g) + " 0 " + std::to_string(m) + " " + std::to_string(Bm) + " " + std::to_string(T) + " " + std::to_string(bits(scale)) + " " + specs(hs[0]) + " " + rest, &pl);
          if (r.payload.size() != (size_t)Bm * 4) throw std::runtime_error("bad reply from the first hop");
          for (int i = 0; i < Bm; i++) memcpy(&seq_loss[lo_[m] + i], &r.payload[(size_t)i * 4], 4);
        } catch (...) {
          bool mine = false; { std::lock_guard<std::mutex> lk(tmu); if (!failed) { failed = true; first = std::current_exception(); mine = true; } } tcv.notify_all();
          // The ordering of the micro-batches lives on the workers: a chain that waits there for the one that just failed would wait forever, and this thread's call
          // would never return. Declare the attempt dead everywhere; the waiting chains give up and every thread can finish.
          if (mine) abort_nodes(P.nodes);
        }
      };
      for (int m = 0; m < M; m++) { if (o_.chain) th.emplace_back(run_chain, m, lo); else th.emplace_back(run_micro, m, lo); }
    }
    for (auto& t : th) t.join();
    if (first) std::rethrow_exception(first);
    if (G > 1) {   // the total gradient: group 0 + group 1 + ... in this order, per shard (different shards are independent, so they go at the same time)
      std::vector<std::function<void()>> jobs;
      for (auto& hop0 : P.hops) for (auto& sh : hop0.shards) {
        std::vector<Addr> src; for (int g = 1; g < G; g++) for (auto& hop : *routes[g]) for (auto& s2 : hop.shards) if (s2 == sh) src.push_back(hop.a);
        jobs.push_back([&, a0 = hop0.a, sh, src] { for (auto& a : src) { auto got = call(a, "TGRADGET " + sh, nullptr, 600000); call(a0, "TGRADADD " + sh, &got.payload, 600000); } });
      }
      par(jobs);
    }
    double loss = 0; for (int b = 0; b < B; b++) loss += seq_loss[b];   // summed in sequence order, as single-process training does
    lap("fwd+bwd");
    // global gradient norm: per-tensor sums of squares, added up in tensor-name order (as single-process training does)
    std::map<std::string, double> sq;
    { std::mutex sm; std::vector<std::function<void()>> jobs;
      for (auto& hop : P.hops) jobs.push_back([&, a = hop.a] { std::istringstream ls(call(a, "TNORM", nullptr, 30000).payload); std::string name, grad_hash; double v; std::lock_guard<std::mutex> lk(sm); while (ls >> name >> v >> grad_hash) sq[name] = v; });   // (the hash column fingerprints the gradient: handy when hunting a divergence)
      par(jobs); }
    lap("norm");
    double total = 0; for (auto& kv : sq) total += kv.second;
    float gnorm; float cs = grad_clip_scale(total, o_.clip, gnorm);
    // stage the update on every primary (which also sends it to the replicas) ...
    const float lr = lr_at(step, lr_steps(), o_.lr);
    std::string all; { std::vector<std::function<void()>> jobs; std::mutex wm;
      for (auto& hop : P.hops) for (auto& sh : hop.shards) {
        all += (all.empty() ? "" : ",") + sh;
        std::string reps; for (auto& a : P.replicas[sh]) reps += " " + a.host + ":" + std::to_string(a.port);
        const std::string line = "TSTAGE " + cfgs() + " " + sh + "@" + std::to_string(ver_.at(sh)) + " " + std::to_string(step) + " " + std::to_string(bits(lr)) + " " + std::to_string(bits(o_.wd)) + " " + std::to_string(bits(o_.b1)) + " " + std::to_string(bits(o_.b2)) + " " + std::to_string(bits(cs)) + reps;
        jobs.push_back([&, a = hop.a, sh, line] { auto rs = call(a, line, nullptr, 600000);   // the primaries of different shards work at the same time
          if (!rs.payload.empty()) { std::lock_guard<std::mutex> lk(wm); fprintf(stderr, "warning: shard %s: replica(s) did not take the staged update (they will be repaired): %s\n", sh.c_str(), rs.payload.c_str()); } });
      }
      par(jobs); }
    lap("stage");
    commit_step(P, step, all); lap("commit"); if (timing) fprintf(stderr, "step %d:%s\n", step, tline.c_str());
    gnorm_out = gnorm; return loss / B;
  }
};

}  // namespace swarm
