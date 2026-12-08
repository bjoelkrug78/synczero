# Starting with nothing to set up (v0.9)

The goal: a computer joins the swarm by being started - the program, or a web page - with no settings, no setup, nothing to change on the seed or on any other node.

## A plain start (`synczero`, no arguments, nothing saved)
1. **A notice, once.** What the program lends of this computer (at most half of its CPU threads, half of its memory, half of its free disk, only while it runs), where it keeps its pieces (`~/.synczero`), that other nodes see this computer's address, how to stop it (Ctrl-C) and how to remove everything (delete `~/.synczero`). A terminal waits for Enter; with no terminal (a service, a script) it does not start unless `--yes` or `SYNCZERO_YES=1` says that this is fine. The answer is remembered in `~/.synczero/consent`. Nothing is installed to start at login.
2. **Finding the swarm.** In this order: the swarm that announces itself on the local network; the **seeds** - `SYNCZERO_SEEDS` (comma separated), `~/.synczero/seeds.txt` (one per line, `#` comments; `synczero seeds add ...`), the seeds built into the program, then the **peers** in `~/.synczero/peers.txt` (the nodes with a public address that the swarm had the last time; every node refreshes the list every half hour). An entry is `HOST` (the leader's API port 7080 is assumed), `HOST:PORT` or a `synczero://HOST:PORT/KEY` link (the key pins the swarm's owner: nobody else can pose as the seed). Only an address that answers is tried for real.
3. **Joining.** As `synczero join`: half of the computer's threads, memory and free disk (`--threads`, `--ram`, `--disk` change it), no coordinator role. The settings are saved in `~/.synczero/node.conf`; the next plain start runs them at once.
4. **Nobody answers?** It says so and tries again (5 s, then up to a minute between tries) for as long as it runs. It never creates a swarm: only the seed, started once with `synczero node --new`, does. A laptop that cannot reach anyone therefore cannot split the swarm in two.

`synczero setup` is the old questionnaire (own limits, a swarm of one's own).

## The built-in seeds
`10.0.0.200` (the owner's Raspberry Pi on the home network) and `76.103.39.114:7100` (the same computer from the internet: the router forwards TCP 7100, 7000 and 7080 to it, and the seed runs with `--advertise 76.103.39.114 --port 7100 --control-port 7000 --http-port 7080`). When the seed's owner key is known the second entry becomes a `synczero://76.103.39.114:7100/KEY` link, which pins the owner.

## Not done yet
The seed itself still needs its one start command (`node --new ...`); a model shape chosen from the hardware, a default corpus, the address learned from the other nodes, resource limits that follow the load, and a battery check are the next steps.
