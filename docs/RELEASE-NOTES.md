## synczero v0.9.4

**Inference always runs on an int8 snapshot; the owner's browser can ask.**
- **The int8 model is a snapshot of the float32 model, refreshed every 6 hours** (`synczero ctl serve int8-every HOURS`; shown by `ctl status` as `INT8`). The float32 model trains all the time. When the snapshot is older than the interval, the trainer holds still for a moment (at most 15 minutes, usually seconds), every node makes its int8 copy of that one version, the leader serves it, and training goes on. Before, int8 was served only when it was as new as the float32 model, which never happens while training goes on: a continuously training swarm (the Pi seed) never showed an int8 entry. A node now quantizes only a shard that has kept its version for 4 seconds, so no int8 copies are made (and no write budget is spent) while the training changes the shards every second. A snapshot made before step 100 is replaced after 5 minutes. With the quality gate on (`ctl int8gate`), int8 is served only while the last gate run approved it (it covers the snapshots that follow, until the next run).
- **Questions from the owner's network are paid by the seed node**, from the tokens it earned by training (the dashboard shows that account). Before, the dashboard in your browser used a browser account of its own, which had earned nothing and stayed at 0. Browsers on the internet still use their own account (earned by the helper page).
- Tests: `int8_snapshot_demo` (a first snapshot by itself, the trainer holds still, a newer snapshot later, the float32 model trains on, a question is answered meanwhile); `int8gate_demo` and `int8_demo` keep passing.
- Not done / unknown: the Pi's DEAD/ALIVE flaps and the `master.txt.tmp` rename error in the log (a drive or load problem, not explained yet).

---

## synczero v0.9.3

**Token accounts: the loose ends, and protection against junk.**
- **An aggregator's work is credited to the helpers behind it.** The aggregator tells the swarm who did how much (`who=tokens`, only from a pusher that is not a browser; the amounts are scaled so that they never exceed the update's own tokens), so browsers behind an aggregator earn tokens like those that push directly.
- **Account recovery.** The helper page can show a recovery link (`/helper?id=...`): open it on any browser or device to use the same account. It is a secret: anybody with it can spend the tokens.
- **Junk protection at the browser door:** an update that changes nothing is refused; five refused updates (not a number, far larger than the recent median, or empty) shut that address out of earning for an hour; the tokens a browser claims for a push are capped at 5000 per second since its last push; a browser account earns at most 100000 tokens per hour. Refused updates earn nothing and never reach the model.
- Tests: `test_attr` (attribution rules), `test_aggregator` (credit through an aggregator), `test_webdoor` (empty updates, strikes).
- Not done: a held-out loss check of single updates (it costs compute), and the attribution is not kept across an aggregator restart (the day's updates are, their credit is not).

---

## synczero v0.9.2

**Tokens are earned.** The fair-use shares of tokens per second are gone. Every node and every browser starts at 0 tokens and earns them by helping to train: for each training token it contributes that the swarm integrates, it receives `earn-rate` (default 1.0) inference tokens. A question costs its answer length plus 0.25 per prompt token; what is not used is refunded. An empty account is refused with HTTP 402 (`insufficient_tokens`).
- **Browsers keep their account.** The helper page keeps a random ID in the browser (localStorage) and sends it with every request; the account lives on the leader (`accounts.json`), so the same browser coming back days later has its tokens, and an account holding tokens is never dropped (only empty accounts idle for 90 days are). Clearing the browser's site data, or a private window, starts a new account at 0; `?id=...` on the helper link moves an account to another browser.
- **The helper page has a question panel** that shows the balance and spends from it.
- **The monitoring dashboard's chat panel works from anywhere** (it uses its own browser ID, so it needs tokens too).
- Everybody is charged, the owner and the leader's own machine too (they pay from the account of the node on that machine, which earns by training). `ctl budget owner-free on` and `lan-free on` switch the exemptions back on. `synczero ctl accounts [credit ID N] [--json]`, `ctl budget earn-rate F | prompt-cost F | lan-free on|off`.
- **Automatic location.** A node without `--location` asks a free geo-IP service (ip-api.com, plain HTTP) where its own internet connection is - so a node behind a home router is placed too - and tells the leader the rounded place (0.1 degree, about 11 km); the leader does the same lookup for the browsers that help (their addresses go to that service, nowhere else; private addresses are never looked up). `--location` overrides it; `SYNCZERO_NO_GEOIP=1` turns it off.
- Limits: updates forwarded by an aggregator credit the aggregator, not the browsers; nothing has run on the real Pi yet.

---

## synczero v0.9.1

**Fixes for a seed behind a home router, and a better dashboard.** v0.9.0 is below; this release changes only what its first day on a real seed showed.
- **A seed that advertises its public address reaches itself directly.** With `--advertise 76.103.39.114` the seed used to talk to its own leader through the router's public address; routers that do not carry a connection from inside back to their own public address ("hairpin") left the trainer, the browser door and the corpus feed unable to connect, so they ended over and over. A node now reaches its own advertised address through the loopback (`SYNCZERO_SELF_ADDR` for it and its children, `~/.synczero/self-addr` for every command typed on the same machine), an advertised node listens on every interface, and computers on the same network take the address a beacon announcement came from instead of the leader's public one.
- **The browser door starts only when every shard has a fresh copy** (it used to start a moment too early and end once).
- **Dashboard:** fixed the error on a swarm without experts ("null is not an object (evaluating 'ep.experts')"); the model size sits beside the parameters; separate panels for the **float32 training network** and the **int8 inference network** (date, version, step, what answers now); and the dashboard page itself is **public and read-only** from the internet (`http://ADDRESS:7080/ui`; it only reads `/status`, its chat box and the other private endpoints stay closed; `SYNCZERO_UI_PUBLIC=off` turns it off).

---

## synczero v0.9.0

**Start it, or open a web page - and it helps.** v0.9 is about taking part with nothing to set up: a plain `synczero` finds the swarm and joins it with half of the computer, a browser trains through a web page, and a swarm of hundreds of such helpers - merging by night what they learned by day - is something the design now carries. Formats are those of v0.8 (state 3, node 1, protocol 3, arithmetic portable-1): a v0.8.1 node and a v0.9 node are in one swarm without trouble.

**A plain start asks nothing**
- `synczero` with no arguments shows a short notice once (what it lends: at most half of the CPU threads, memory and free disk; where it keeps its pieces; how to stop and remove it) and waits for Enter (`--yes` where there is no terminal), then looks for the swarm: on the local network, in the **seeds** (your own list `~/.synczero/seeds.txt` / `SYNCZERO_SEEDS`, the ones built into the program, the nodes it remembers from last time in `~/.synczero/peers.txt`) and joins it. It keeps looking while nobody answers and **never creates a swarm**. `synczero seeds [add|remove]`, `synczero setup` (the questions, no "new swarm" among them).
- **There is one swarm.** `synczero seed` on the computer that holds it *adopts* it: fixed ports 7100 / 7000 / 7080, its public address and the corpus feed are added to its saved settings (never `--new`). A new swarm is a recovery measure behind the hidden `--new` ([RECOVERY.md](RECOVERY.md)); it refuses while a swarm announces itself on the network.
- Every node has **one random ID** (kept in its data folder) and the leader keeps a **ledger** by ID - first seen, sessions, share of the last 24 hours and 7 days online, request latency, speed - in `master-state/ledger.json`: `synczero ctl nodes`, `/nodes/ledger`, a dashboard column. Saved settings use absolute paths: a plain `synczero` starts the same node from any folder.
- The seed feeds the corpus by itself (`--feed`): Wikipedia, FineWeb-Edu and Cosmopedia (stories, textbooks, maths) piece by piece, in proportions, with licenses recorded, **up to a limit** and the corpus **rolls**: `synczero ctl corpus limit SIZE|auto|off` (auto: a fifth of the disk the nodes give, divided by the copies); the trainer reports which chunks it samples, and over the limit the OLDEST chunks the training has used enough (`ctl corpus retire-after EPOCHS`, 2 by default: sampled that many times their size) are retired and the nodes drop them - chunks not yet used are never deleted, and the feed waits while the corpus is at its limit (`ctl corpus` shows where it stands). `synczero seed --new` also learns the tokenizer from the same mix and chooses the model's shape from the memory.

**Browsers help (no install)**
- The training core runs as **WebAssembly** (bit-identical to the native one, checked); the seed serves a page (`http://seed:7300/helper`) that shows the network (size, helpers, updates, tokens, the loss falling, where the nodes are, "your contribution"). While a browser helps the swarm's own training steps aside; when it is gone the swarm trains again. Safeguards at the door: shared code, limits per address, a size check on updates. https: a recipe (docs/BROWSER-HELPER.md), no TLS in the program.
- **Many helpers:** updates arriving together are combined into one step (weighted by staleness and tokens); measured with four real browsers: 2.7 times the tokens per second of one.

**Islands at scale (hundreds of helpers, blocks of hours)**
- **Training is float32 everywhere; the int8 copy is for inference only** - island updates are float32 (a coordinator refuses int8 updates), downloads are float32.
- Time-budgeted rounds (`--round-seconds`), an **aggregation tree** (`synczero islands aggregate`), **day / night aggregators** (`--defer --merge-window 01:00-05:00`, solar time from `--location`), measurements in docs/ISLANDS-SCALE.md (more islands help up to a point; long blocks cost efficiency but still merge).
- **Experts:** islands train **one expert** each (`--parts experts`; `--parts cycle`: experts by day, the router then the shared layers by night), with **expert dropout** and per-part versions; `synczero experts profile` says what each expert is expert in (share of the load, favourite tokens, which corpus chunk goes to which), islands get the chunks that go to their expert, an overloaded expert is **split** by itself (`ctl grow --split-expert J`), and `ctl serve experts M` answers a request with the experts its prompt needs (groups with no tokens are not asked).
- **Versions are times** (seconds since 1970, 64 bits) shown as dates for the float32 model and the int8 copy, per node. The **int8 quality gate** (`synczero int8 gate`, daily on the seed, `ctl int8gate`): an int8 copy serves only if it is within 1% of its float32 original.

**Fixes** `--no-ram`, `--no-chain` and `--no-yield` of `dtrain` work again (v0.8.1 shipped with them swallowed by a comment; fixed in the v0.8.1 tag).

**Upgrading** Unpack the new program next to the old one, stop the node (Ctrl-C: it ends with a snapshot), copy the data folder, run `synczero seed --yes` (on the seed) or a plain `synczero` (elsewhere). The seed needs python 3.6+ with pyarrow for the feed (it installs it into `~/.synczero/venv`). A Windows seed is not supported for the feed yet.

**Not yet** A downloader in the program itself (no python); load-following resource limits; real tests with hundreds of helpers and on iOS Safari.
