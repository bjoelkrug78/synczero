## synczero v0.8.1

**A computer that is simply started helps.** v0.8.0 completed experts across nodes and moved the islands' outer step to the shard holders. v0.8.1 is about the first thing an owner does with a swarm: add another computer and have it speed training up - with nothing to configure, on the seed as well as on the newcomer.

**Joining is one line, or none**
- `synczero join [ADDRESS]` puts this computer into the swarm without questions. With no address it looks for the swarm on the local network; the address can be the leader's (the one the dashboard shows is fine - the control port is looked up), any node's, or a `synczero://` link.
- A plain `synczero` on a first run now looks for a swarm first and, if it finds exactly one, asks ONE question (join it with what this computer suggests?) instead of the whole questionnaire. The settings are saved; next time `synczero` alone starts the node.
- `synczero helper [HOST]` is the same for a computer that is there for a while: nothing is asked, nothing is saved, its pieces are kept in `~/.synczero/helper`, it ends with Ctrl-C (closing the window or pulling the plug is tolerated).
- What the computer may use comes from the computer: half of its CPU threads, half of its memory, half of the free disk, never more; `--threads`, `--ram`, `--disk` change it. A computer that joins like this does not take the leader role (`--can-lead` allows it).

**The swarm uses it by itself (defaults, nothing to set on the seed)**
- **Automatic replication** (`ctl replication auto [MAX]`, on by default, saved with the swarm): while the swarm has up to MAX (100) nodes that can hold the whole model comfortably (three times its size within a quarter of their disk quota), every one of them keeps a copy of every shard; above that the fixed factor applies again. `ctl replication fixed` turns it off, `ctl replication N` sets the fixed factor.
- **`--dp auto` for a standing run:** the training uses every complete copy of the model there is. It climbs one level at a time and keeps a level only if it is at least 3% faster than the one below, so a slow helper or a slow link cannot make training slower (it is left idle for half an hour, then tried again). A helper that leaves is not missed: the step in flight is retried on the copies that are left.
- A node that joins gets its copies within about two minutes: a standing run now looks for repairs every 30 seconds and opens its short repair window at most every 2 minutes (it used to wait for the next snapshot, which on a slow computer can be hours away).
- When two nodes could run the same shards, the faster one (what each measured of itself at its start) does, not the one whose name sorts first.
- `SYNCZERO_NO_HELPERS=1` turns both defaults (automatic replication, `--dp auto`) off.

**Dashboard**
- The uptime reads like `2y 5mo 3d 21h 5m 3s`; the network's parameter count comes first; the "awake" and "machine disks free" panels are gone.
- The leader's address in `/status` (and so in the dashboard) is one others can use, not the 0.0.0.0 it listens on.

**Also**
- CI keeps a downloadable `synczero.exe` and a static ARM64 package for every push to `main`, so a change can be tried before a release exists.
- Tests: `helpers_demo` (a second node is simply started and used; it is killed and training goes on), `quick_join_demo`, and the regression exports `SYNCZERO_NO_HELPERS=1` so that the demos that compare with one machine bit for bit or count copies do not depend on the new defaults.

**Known limits**
- A run that uses helpers sums the groups' gradients in group order: it is a valid run, but not bit for bit the run without helpers (a run with a fixed `--dp N`, or with `SYNCZERO_NO_HELPERS=1`, still is).
- Every step ships the update to every copy, so automatic replication costs more as nodes are added: it is for models that are small next to the nodes' disks, and it stops above MAX nodes. Whether a helper pays depends on its speed and its link; the training measures this and leaves a helper that does not pay idle.
- Tried on one machine and on CI (Linux x86-64, ARM64, Windows build and tests), not on a real Raspberry Pi 400, a Windows laptop over Wi-Fi, or real routers.
- Everything listed under v0.8.0's known limits still holds (islands pull the whole model, the rare stuck commit has not been seen again, UPnP and hole punching are untried on real routers).

**Upgrading from v0.8.0:** the update system installs it node by node (`synczero release push`); the wire protocol (3) and the state formats are unchanged, and the new state line (`repauto`) is skipped and kept by older leaders, so v0.8.0 and v0.8.1 nodes work in one swarm during the update. NOTE: a swarm that was running v0.8.0 gets automatic replication switched ON by the update (every node that can hold the model keeps a copy, up to 100 nodes) - `synczero ctl replication fixed` keeps the old behaviour.
