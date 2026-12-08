# synczero

A language model that is stored, served and trained across a **swarm of machines** instead of one big computer. The model is cut
into pieces ("shards"), every piece is kept on several machines, and a request flows through the machines like an assembly line.
Machines can join and leave while it runs; the swarm repairs itself. Everything is written from scratch in C++20 - no ML frameworks,
no pretrained weights, no dependencies beyond the standard library and POSIX.

> **One swarm, one model.** There is exactly one swarm, and it has one model that all its nodes share and keep training. A node belongs to that one swarm, and there is nothing to choose between:
> nothing here creates, names, selects or manages several swarms, and a second one is refused. (Experts inside the one network are parts of that one model, one mind.)
>
> **You are in the swarm or you do not use it.** The model is used by running a node of the swarm (`synczero node ...`), through that node's own API port, `ask` or `chat`; there is no access for machines that run no node.

> **Just run it.** `./synczero` with **no arguments** asks nothing about the computer. The first time it shows a short notice (what it lends of this computer: at most half of its CPU threads, half of its memory and half of its free disk; where it keeps its pieces; how to stop and remove it) and waits for Enter (with no terminal: add `--yes`). Then it looks for the swarm - on the local network, then in the **seeds** (your own list, the ones built into the program, and the nodes it remembers from last time) - and joins it, and keeps looking while nobody answers; it never creates a swarm. It saves what it did in `~/.synczero/node.conf`, so the next `./synczero` starts the same node at once. `./synczero seeds` shows where it looks (`seeds add HOST` adds your own); `./synczero setup` is the old questionnaire (own limits, a new swarm of your own). There is ONE swarm - the owner's Raspberry Pi leads it, and a computer that starts joins it; a new swarm is only ever started on purpose, as a recovery ([docs/RECOVERY.md](docs/RECOVERY.md)). [docs/ZERO-CONFIG.md](docs/ZERO-CONFIG.md) says how a plain start works and how the seed adopts its swarm.
> Then, from any terminal on that computer: `./synczero ask "The swarm "` or `./synczero chat` (they find the node by themselves).

> **Status: experimental research prototype.** The model is a tiny byte-level transformer, so do not expect useful answers yet;
> the point is the distributed system around it. Goal: thousands of machines with terabytes of disk training and serving one giant
> model together. See [docs/DESIGN.md](docs/DESIGN.md) for the design, measurements and what is still missing.

| | state |
|---|---|
| distributed inference (pipeline over workers, KV cache, failover mid-request) | works |
| replicated storage, self-healing, joining/leaving nodes, per-worker disk and RAM quotas | works |
| load a trained model into the running swarm (`push`) | works |
| monitoring: terminal view, browser dashboard, JSON | works |
| API compatible with Anthropic Messages / OpenAI chat and completions (e.g. for Claude Code); `synczero ask` / `chat` on the command line | works |
| one kind of node: any node creates, joins or leads a swarm, shows the dashboard and answers the API; no node is special | works |
| distributed training: the model is split across the workers, which run forward and backward on the layers they hold and keep the gradients and replicated optimizer state; workers hand activations to each other, micro-batches keep them all busy, `--dp` adds data parallelism | works on the small model, tested with all processes on one machine. Bit-identical to single-machine training; survives a killed worker, a killed trainer and a change of leader. The model keeps answering while it trains (every published snapshot goes live); a *standing run* never ends and grows the model when the disks have room. It spreads the *model* so it can be larger than one machine; it is **not faster** than one machine (see [what "distributed" means here](#training)) |
| privileges and fair use: the swarm has an **owner key**; only the owner may train, push or administer; only a node of the swarm may use the model (there are no guests), within a token budget per node that follows what the node contributes (and adds up to less than the swarm's compute); node identities are keys; rate and connection limits | works, tested on one machine (see [Owner key and fair use](#owner-key-and-fair-use)). **No encryption yet, and nothing checks that a volunteer computes honestly** (see [Security](#security)) |
| the training text lives in the swarm: `data add` stores it in replicated chunks, `dtrain` needs no `--data`, the first hop fetches the windows; the result is bit-identical to training on the files | works (see [The corpus in the swarm](#the-corpus-in-the-swarm)); asynchronous training for slow links is **not** built |
| **the model is one organism that hibernates**: the swarm trains by itself whenever it has a corpus and an owner node - with the cycles the users leave - stops cleanly, sleeps on the nodes' disks, and wakes when the first nodes return, training exactly where it stopped | works (see [The model that trains by itself](#the-model-that-trains-by-itself-sleeps-and-wakes)) |
| **software updates**: the owner puts a signed release into the swarm (`release push`), the nodes install it by themselves, one at a time, the leader's node last; nodes say where they are (`--location`) | works (see [Updates](#updates), [Where the nodes are](#where-the-nodes-are)); a world map of the nodes is next |
| seed nodes (`--always-on`: the whole model on one always-on node, which wakes the swarm alone), repair windows (a swarm that trains for ever still heals), a node the owner allows to train with its own key, growth by default, a swarm is bound to one version of the arithmetic | works (see [The model that trains by itself](#the-model-that-trains-by-itself-sleeps-and-wakes), [A node that may train](#a-node-that-may-train)) |
| backups of the whole model to drives you can unplug, spread over several drives when it has grown; restore into any swarm of the same shape | works (see [Backups](#backups-to-drives-you-can-unplug)) |
| **any Linux machine takes part, and machines of different kinds mix in one swarm**: the arithmetic is defined by IEEE operations, not by the CPU or the compiler (AVX-512, AVX2, SSE, with or without an FMA instruction, clang or GCC: bit-identical weights), a release holds a build for each kind of x86-64 CPU and picks the right one | works (see [Portable numerics](#portable-numerics)); arm64 compiles from the same code but has never been run |
| **Llama-style blocks** (rotary positions, SwiGLU, grouped-query attention) next to the classic ones, and an **int8 serving copy** of every shard (quantized in the background, 3 to 5 times faster matrix products, the same bits on every machine; training stays float32) | works (see [The block architecture](#the-block-architecture), [docs/DESIGN.md](docs/DESIGN.md)) |
| **the model grows in every direction while the swarm runs, and answers as before**: deeper (`ctl grow --add-layers`), a wider MLP (`--ff`), a wider residual stream and more heads (`--widen K`), and into a mixture of experts (`--experts N`); a standing run adds blocks by itself when the swarm has room | works (see [Growing a model](#growing-a-model)) |
| **mixture of experts**: a router sends every token to its best K of N experts per block (with a load-balancing term); a dense swarm is upcycled exactly; the experts can live in **shards of their own on other nodes** (`--expert-group`), computed in parallel when the model is served; int8 experts; `ctl experts` shows the load; training over them is bit-identical to one machine. At small sizes experts show little benefit: they are there for when the network and the data are bigger | works |
| **a trainer killed at any instant** (a power cut, `kill -9`, a torn commit) is repaired by the next one, and the finished run has the weights of an uninterrupted one, bit for bit; a leader change, a dead worker or a missing replica is waited out or healed | works (`tests/kill_demo.sh`, `tests/torn_commit_demo.sh`) |
| **reaching nodes behind home routers**: an authenticated, encrypted channel between nodes (X25519, ChaCha20-Poly1305), one or several **relays** with failover, **UPnP / NAT-PMP** port forwarding (on by default for a node that others should reach), TCP **hole punching** (opt-in) | works against fake gateways and on one machine; **not tried on real routers** (see [Joining over the internet](#joining-over-the-internet-also-from-behind-a-home-router)) |
| **islands**: training over slow links - machines that train a full copy for 25 to 100 steps and send only the change; the outer step is applied at a coordinator or, with `--at-holders`, **by the shard holders themselves** (no machine holds the whole model; the model stays in service); a staleness bound; `islands replay` reproduces a run from its kept arrivals, bit for bit | works, experimental (see [Islands](#islands-training-over-slow-links-experimental)) |
| **Linux x86-64, Linux ARM64 (NEON kernels; Raspberry Pi, Termux) and Windows** releases; the same weights on every platform | built and tested in CI (the ARM and Windows packages have not been run on real boards by the author; see [Releases](#releases)) |
| **a swarm that scales and looks after itself**: a leader measured at 100,000 (synthetic) nodes, updates in waves (1, 1, 2, 4, 8 ... nodes at a time), cold corpus chunks go into erasure groups when the disks fill, scheduled backups, `/metrics` for Prometheus, rotated logs | works (see [Releases](#releases), [Backups](#backups-to-drives-you-can-unplug), [/metrics](#watching-a-swarm-from-outside-metrics)) |
| thousands of REAL nodes (the leader is measured to 100,000 synthetic ones), TLS for the HTTP ports, macOS binaries ([Releases](#releases)), admission of nodes, GPUs as a speed-up for training and inference, bf16 serving copies, a phone app (tabled: float32 stays for training) | not yet (roadmap: [docs/DESIGN.md](docs/DESIGN.md#roadmap)) |

## Contents
[Build](#build) | [Quick start](#quick-start-a-swarm-on-one-machine) | [**Getting started**](#getting-started-from-nothing-to-a-model-you-can-talk-to) | [Several machines](#running-on-several-machines) |
[Adding and removing workers](#adding-and-removing-workers) | [No fixed master](#no-fixed-master) | [Training](#training) | [Growing a model](#growing-a-model) | [Loading a pre-trained model](#loading-a-pre-trained-model) | [The corpus in the swarm](#the-corpus-in-the-swarm) | [Training by itself, sleeping and waking](#the-model-that-trains-by-itself-sleeps-and-wakes) | [Backups](#backups-to-drives-you-can-unplug) | [The organism on one big machine](#the-organism-on-one-big-machine) |
[Using the API](#using-the-api) | [Owner key and fair use](#owner-key-and-fair-use) | [Monitoring](#monitoring) | [Screenshots](#screenshots) | [Command reference](#command-reference) | [Quotas](#quotas) | [A node's API port](#the-api-port-of-a-node) |
[Releases](#releases) | [Tests](#tests) | [Troubleshooting](#troubleshooting) | [Security](#security) | [Layout](#project-layout)

## Build
Requirements: Linux x86-64, CMake >= 3.20, a C++20 compiler (developed with **clang 20**; GCC 8 is too old, newer GCC is untested),
`curl` and `python3` for the examples and tests. **Any x86-64 CPU works** (a node's results do not depend on the CPU): AVX-512 is the fastest, AVX2 + FMA about 70% of that, a CPU without an FMA instruction (before 2013) is slow but correct.

    git clone https://github.com/bjoelkrug78/synczero.git && cd synczero
    CXX=clang++ cmake -S . -B build
    cmake --build build -j
    ./build/test_basic && ./build/test_model        # quick self-checks, a few seconds

This produces one program, `build/synczero`. Every node of a swarm runs it (a node stores shards, computes, can take the master role, shows the dashboard and answers the API) and it is the command-line tool too. The build tunes for the machine
it runs on (`-march=native`: the fastest kernels for this CPU), or build what a [release](#releases) holds (`-DSWARM_RELEASE=ON`: a build for each kind of x86-64 CPU and a launcher that picks one). **Every build computes the same bits** - the arithmetic is written out in `src/fmath.hpp` and does not depend on the CPU, the instruction set or the compiler ([Portable numerics](#portable-numerics)) - so nodes built differently, on different machines, are equals in one swarm. What a swarm does bind its nodes to is the *version* of the arithmetic (`synczero version` prints it: `portable-1`), and every node checks at start that its own build computes it (a self-test of about 20 ms; a build made with `-ffast-math`-like flags fails it and refuses to start a node).

## Quick start: a swarm on one machine
There is **one kind of node**. Every node stores shards, computes, can take over the master role, shows the dashboard and answers the API. The first node
*creates* the swarm; every other node only says what it offers and finds the swarm by itself:

    # the first node creates THE swarm (model size, replication) and leads it until another node takes over; there is only one, so --new is refused where a swarm already exists
    ./build/synczero node --new --d 128 --heads 4 --layers 4 --ctx 128 --replication 2 --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n1
    # every other node: its quotas, nothing else - it finds the swarm on the network. (Several nodes on ONE machine each need their own --dir.)
    ./build/synczero node --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n2
    ./build/synczero node --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n3
    # look at it - through ANY node. A node prints its address when it starts ("API gateway on http://127.0.0.1:PORT") and keeps that port across restarts.
    ./build/synczero ctl 127.0.0.1:PORT status          # or open http://127.0.0.1:PORT/ui in a browser
    # a fresh swarm holds random weights. Load the small pre-trained model that ships with the repository (it has exactly this shape; the owner key made by the first node signs the push) ...
    export SYNCZERO_OWNER_KEY=/tmp/swarm/n1/owner.key
    ./build/synczero push models/demo
    # ... and use it from the command line: through the node that runs on this machine (a node started without --dir is found by itself; these live in /tmp/swarm: name one)
    ./build/synczero ask "#include <" --max-tokens 100 --temperature 0.7 --dir /tmp/swarm/n1
    ./build/synczero chat --dir /tmp/swarm/n1

`worker` is the same command as `node`. A fresh swarm holds randomly initialised weights, so its answers are gibberish until it is trained or a trained model is loaded (`push`; the model must have the swarm's shape: [Loading a pre-trained model](#loading-a-pre-trained-model)); see
[Training](#training), or follow [Getting started](#getting-started-from-nothing-to-a-model-you-can-talk-to) for the whole way from here to a model that answers. On other machines the commands are the same: nodes find the swarm on the local network
(UDP announcement), or you give `--master HOST:PORT`. Stop everything and start one node again, any node, and it resumes the swarm from the state it holds.

The first node also makes the swarm's **owner key**, `<dir>/owner.key` (here `/tmp/swarm/n1/owner.key`, mode 600), and says so when it starts. Only a node may use the model - running one is how you use the swarm - and on its own machine it needs no credential for that; **training, `push`, `ctl grow` and the other things that
change the swarm need that key** (`export SYNCZERO_OWNER_KEY=/tmp/swarm/n1/owner.key`, or leave it as `~/.synczero/owner.key`; see [Owner key and fair use](#owner-key-and-fair-use)). Back it up: it cannot be recovered.

`scripts/local-cluster.sh up 4` does the same with a *dedicated* master (a process that coordinates and stores nothing) and four workers; that is the older way to start a
swarm and is still supported:

    # 1. define the swarm once (model size, replication). Creates the master's state directory and the owner key (/tmp/swarm/master/owner.key).
    ./build/synczero cluster-init --dir /tmp/swarm/master --d 128 --heads 4 --layers 4 --ctx 128 --replication 2
    # 2. start the master (leave it running)
    ./build/synczero master --dir /tmp/swarm/master --port 7000 --http 7080
    # 3. start workers (leave them running): the master's address and what this machine offers, nothing else.
    ./build/synczero worker --master 127.0.0.1:7000 --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/w01
    ./build/synczero worker --master 127.0.0.1:7000 --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/w02
    # 4. look at it
    ./build/synczero ctl 127.0.0.1:7080 status

What happens: each node registers with the leader under its ID and starts sending a heartbeat every second. As soon as a worker is up the
master asks it to create the model's shards and then copies every shard to a second worker (replication 2). When the health line
says `GREEN`, every shard exists on 2 different workers and requests are served.

## Getting started: from nothing to a model you can talk to
This walks through the whole thing once, on one machine, with real commands: build, start a swarm of three nodes, ask the untrained model, train it across the swarm, ask it again, check what was trained, load a pre-trained model, stop everything and bring it back.
Plan on about ten minutes (the training run itself takes about three). Everything listens on `127.0.0.1`: nothing leaves your machine. Run the commands from the repository directory. The text the model learns from and the pre-trained model are in the repository
(`models/demo`), and training is deterministic - on any machine, with any compiler and instruction set ([Portable numerics](#portable-numerics)) - so you should see **exactly the same numbers and the same words as below**, except for random things (node IDs, ports, times, speeds) and sampled text (temperature above 0).
*Short on time?* Do steps 1, 3 and 8: the swarm then answers like a trained model one minute after it starts.
*Just want to be a node?* Run `./build/synczero` with **no arguments**: after a one-time notice it finds the swarm by itself (local network, then the seeds), gives it half of this computer's threads, memory and free disk, saves that and starts. Next time `synczero` alone starts it again. `synczero setup` asks the old questions (own limits, or a swarm of your own). The rest of this chapter does the same with explicit commands.

**1. Build** (once; see [Build](#build)) and run the quick self-checks:

    CXX=clang++ cmake -S . -B build && cmake --build build -j
    ./build/test_basic && ./build/test_model

**2. Something to learn from.** The model reads raw bytes, so any text file will do - at least a few kilobytes, more is better. The repository ships one, the text of this project (633,167 bytes), so that every run is the same: `models/demo/corpus.txt`.
(With your own text, replace the path in steps 5 and 7; the numbers will of course differ.)

**3. Start a swarm of three nodes.** Use three terminals (or add `> /tmp/swarm/n1.log 2>&1 &` to each command; the directory must exist: `mkdir -p /tmp/swarm`). In every terminal, first:

    export SYNCZERO_BEACON_PORT=47400     # only for a try-out next to a real swarm: a private announcement port, so that this try-out neither joins that swarm nor is refused by it

Terminal 1 creates THE swarm - a small model (4 layers, d = 128, 869,504 parameters, the shape of the pre-trained demo model), every piece stored on 2 nodes - and leads it. Terminals 2 and 3 only say what they offer, and find the swarm by themselves
(a node that says `no swarm has announced itself on this network yet - waiting` just needs a few seconds):

    ./build/synczero node --new --d 128 --heads 4 --layers 4 --ctx 128 --replication 2 --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n1
    ./build/synczero node --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n2
    ./build/synczero node --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n3

Node 1 says that it wrote the **owner key** (`/tmp/swarm/n1/owner.key`; you need it in steps 5 and 8), that it is creating the swarm and leading it, and, like every node, where its own dashboard and API are:

    owner key written to /tmp/swarm/n1/owner.key (public key 4e123bc1620cd52d...). Whoever holds this file can train, push to and administer this swarm: ...
    no swarm found: creating it (869504 parameters, 6 shards, replication 2); this node leads it and is a worker like any other
    [master] to add a worker (any machine that can reach 127.0.0.1:38947):   synczero worker --master 127.0.0.1:38947 --disk 8G --ram 1G --threads 2
    [worker 65b0774e] API gateway on http://127.0.0.1:35933 (dashboard at /ui; follows the swarm's leader)

Nodes 2 and 3 print `found the swarm (...), leader at ...` and a line about their new identity. Leave all three running. In a fourth terminal (again with the `export`):

    ./build/synczero ctl status          # `ctl watch` keeps refreshing; `ctl health` prints just green, yellow or red
    ./build/synczero leader              # where the swarm's leader announces itself

After about fifteen seconds the first line of `ctl status` says `GREEN` (every piece of the model has two copies), and the view lists the three nodes, which shards each holds and the owner:

    cluster GREEN | replication R=2 | nodes 3/3 alive | model 3.5 MB (x2 = 7.1 MB stored) | usable capacity 3.0 GB
    pipeline: 1 hops: 78c244f8[emb,l0,l1,l2,l3,head]
    OWNER   key 5672ded99fa0d7d9...: only the owner's signature may train, push, grow or change replication; the model is used by running a node
    NODE     STATE ADDRESS         DISK used/quota   ...   SHARDS
    04e27fd2 alive 127.0.0.1:38081 1.8 MB/2.0 GB     ...   emb,l1,l3
    78c244f8 alive 127.0.0.1:45085 3.5 MB/2.0 GB     ...   emb,head,l0,l1,l2,l3
    9a3ee757 alive 127.0.0.1:40747 1.7 MB/2.0 GB     ...   head,l0,l2

The route is the one with the fewest network hops: the node that created the swarm holds a first copy of every piece, so the whole model runs on it (one hop) and the other two hold the second copies; a model that no single node can hold is spread over several hops (`tests/pipeline_demo.sh`; `--dp` and `--microbatches` use more nodes at once). The same view is a web page on every node: open `http://127.0.0.1:PORT/ui` with the port from that node's `API gateway on ...` line (it is also in `/tmp/swarm/n1/api.port`).

**4. Ask the untrained model.** This is the baseline. The weights are random, so after your prompt comes noise - random bytes, which a terminal shows as junk:

    ./build/synczero ask "static void " --max-tokens 60 --temperature 0 --dir /tmp/swarm/n1

`ask` continues the text you give it (the model is a *base* model: it does not follow instructions, it continues text) and streams the answer. It talks to the node that runs on this machine: a node started without `--dir` keeps its files in `~/.synczero/worker` and `ask` finds it there; these three nodes live in `/tmp/swarm/...`, so name one with `--dir /tmp/swarm/n1` (or give any node's API address with `--node HOST:PORT`).

**5. Train it across the swarm.** Training changes the model, so it needs the swarm's owner key, the file node 1 wrote:

    export SYNCZERO_OWNER_KEY=/tmp/swarm/n1/owner.key
    ./build/synczero dtrain --data models/demo/corpus.txt --steps 1500 --batch 8 --lr 3e-3 --log-every 50 --snapshot-every 100

(This swarm holds no corpus yet, so it does not train by itself; `dtrain --data` trains on a file on this machine. Once a corpus is *in* the swarm, [the swarm trains by itself](#the-model-that-trains-by-itself-sleeps-and-wakes).)
`dtrain` finds the leader the same way and prints a line every 50 steps:

    distributed training on 1 hops: 633167 bytes of data, 869504 parameters, batch 8 x ctx 128, steps 1..1500
    working state kept in the workers' RAM, snapshot to disk every 100 steps and at the end; the model stays in service (served at its last snapshot)
    step     1  loss 5.624  gnorm 3.90  lr 0.00006  11201 tok/s
    step    50  loss 2.990  gnorm 0.85  lr 0.00299  8929 tok/s
    step   500  loss 2.663  gnorm 0.68  lr 0.00233  7793 tok/s
    step  1000  loss 2.268  gnorm 2.34  lr 0.00097  8024 tok/s
    step  1500  loss 1.658  gnorm 1.75  lr 0.00030  8434 tok/s
    trainer network traffic: 17399073 bytes sent, 2249221 bytes received (workers pass the activations on themselves)

The **loss** is the model's average surprise per byte in nats: 5.62 (about ln 256) means it knows nothing and guesses among all 256 bytes, 1.66 is about 2.4 bits per byte. The speeds (about 8,000 tokens per second) are those of the machine this was written on. While it runs, in another terminal,
`ctl status` shows `TRAINING running: step 114/1500 | loss 3.038 ...` and `serving: the model keeps answering while it trains - requests get version 100`: every 100 steps a snapshot is published and becomes the version that new requests get, so you can ask again and again
and watch the answer change (the same `ask` as in step 4; at version 100 it is `static void the the the the the the the ...`). The dashboard draws the loss curve. (A node that dies during a run costs one repeated step and does not change the result: `tests/dtrain_demo.sh` kills workers and
the trainer mid-run and compares the weights.)

**6. Use the trained model** - any of these, from any machine that can reach a node:

    ./build/synczero ask "static void " --max-tokens 60 --temperature 0 --dir /tmp/swarm/n1    # greedy: always the same answer for the same weights
    ./build/synczero ask "#include <" --max-tokens 60 --temperature 0 --dir /tmp/swarm/n1
    ./build/synczero ask "#include <" --max-tokens 120 --temperature 0.7 --dir /tmp/swarm/n1   # sampled: the higher the temperature, the more varied
    ./build/synczero chat --dir /tmp/swarm/n1                                                    # a conversation in the terminal (/quit /reset /temp 0.5 /max 300)
    curl -s localhost:7080/v1/completions -d '{"prompt":"static void ","max_tokens":60,"temperature":0}'      # HTTP; the leader's port, or any node's own port

The two greedy answers after 1500 steps are, exactly:

    static void stated the swarm the swarm the sead the swarm the seconde th
    #include <std::mutex> lk(mu_); std::string long = std::string long = "

A tiny model that decodes greedily soon loops - that is why one samples with a temperature. The HTTP answer is JSON and says which version of the model computed it:
`{"choices":[{"text":"stated the swarm the swarm ...","finish_reason":"length"}],"usage":{...},"swarm":{"version":1500,"moved":0}}`. The dashboard has a prompt box as well, and tools that speak the Anthropic or OpenAI API - Claude Code included - can use
the same address (see [Using the API](#using-the-api)). The model learned what this project's files *look like*, not what they mean.

**7. Check what was trained.** The swarm's answers must be exactly those of the weights it trained. Copy the weights out and use them without any swarm, then train the same model on one machine and compare:

    ./build/synczero pull /tmp/swarm/pulled                                              # the swarm's weights as a local model directory: "pulled version 1500 (869504 parameters)"
    ./build/synczero sample /tmp/swarm/pulled --prompt "static void " --n 60 --temp 0     # the same text as the first greedy answer in step 6, now from the local copy
    ./build/synczero init  /tmp/swarm/ref --nodes 1 --d 128 --heads 4 --layers 4 --ctx 128 --seed 1
    ./build/synczero train /tmp/swarm/ref --data models/demo/corpus.txt --steps 1500 --batch 8 --lr 3e-3 --log-every 500     # the same training on ONE machine (about a minute here)
    ./build/synczero sum /tmp/swarm/pulled; ./build/synczero sum /tmp/swarm/ref

    95e9328b38d643f9  (869504 parameters)
    95e9328b38d643f9  (869504 parameters)

The two fingerprints are the same: **training across three nodes produced exactly the weights one machine produces** (every bit), and `sample` on the pulled copy gives the swarm's answer byte for byte. (The single-machine run also prints a score on held-out text,
`held-out 64 windows: 2.8574 bits/byte`; 8 would be guessing. Distributing the model does not make training faster - the one-machine run is quicker - it makes a model possible that no single machine could hold.)

**8. Load a pre-trained model.** Training from scratch takes minutes even for this toy; a model that was trained elsewhere can be loaded into the running swarm instead. The repository ships one, `models/demo` (the shape of the swarm above - that is why it was created
that way; 3.5 MB; trained for four minutes on the same text, [details](models/demo/README.md)). `push` writes its weights to every node that holds a piece, as a new version, while the swarm is out of service for a moment. It needs the owner key, and it refuses a model of
another shape. It **replaces** what step 5 trained (the copy you pulled in step 7 keeps it):

    ./build/synczero push models/demo
    pushing models/demo (869504 params) as version 1501 to 3 alive nodes          # (version 1 on a swarm that was not trained first)
      emb    200.7 KB -> 2 node(s)
      l0     798.7 KB -> 2 node(s)
      ...
    done: 12 shard copies written (7.1 MB); all shards at version 1501; back in service

    ./build/synczero ask "#include <" --max-tokens 120 --temperature 0.7 --dir /tmp/swarm/n1   # sampled, so yours will differ - something like:
    #include <map>
    #include <string>
    #include <string>
    #include <map>
    #include <stdexcept>
    ./build/synczero ask "static void " --max-tokens 60 --temperature 0 --dir /tmp/swarm/n1   # exactly:  static void cryptop_keyPair of the swarm is not the swarm is needs the s
    ./build/synczero sample models/demo --prompt "static void " --n 60 --temp 0         # the same text from the model directory alone, no swarm: byte for byte
    ./build/synczero pull /tmp/swarm/pulled2; ./build/synczero sum /tmp/swarm/pulled2; ./build/synczero sum models/demo      # 651c34c10cf9188a, twice

The swarm now answers exactly like the model on its own, and what came out of the swarm is the fingerprint that was put in. The loaded model carries no optimizer state, so `dtrain` could go on training it from here (fresh Adam moments); see
[Loading a pre-trained model](#loading-a-pre-trained-model) for what `push` needs and does.

**9. Stop it and bring it back.** Press Ctrl-C in the three node terminals (or `kill` them). The model is on the nodes' disks - it is *hibernating* (`synczero ctl status --dir /tmp/swarm/n1` says so and where the model stands). Start one node again with the same command line as before, without `--new`, and wait until it has taken over (it says
`no swarm announces itself, but this node holds the state of one: it will lead it again`, then `election for term 2 got 1 of 1 votes` and `[master] control ...`); then start the others, which find it:

    ./build/synczero node --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n1
    ./build/synczero node --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n2        # in another terminal; and the same for n3
    ./build/synczero ask "static void " --max-tokens 60 --temperature 0 --dir /tmp/swarm/n1   # the same answer as before the stop, byte for byte

**10. Where next.** Leave it learning: put text into the swarm (`synczero data add DIRECTORY`) and the swarm trains by itself, for ever, with whatever the users leave of its compute, and picks up where it stopped after every sleep ([the model that trains by itself](#the-model-that-trains-by-itself-sleeps-and-wakes); `ctl train on --grow` lets it add layers when the disks have room). Add a fourth node (the same command as nodes 2 and 3, with
its own `--dir`) and watch the dashboard spread the model onto it; kill a node during a request or a training run and watch the swarm repair itself. Put nodes on other machines: [Running on several machines](#running-on-several-machines). See what the
owner key and the token budgets mean: [Owner key and fair use](#owner-key-and-fair-use). Every claim above is also checked by the scripts in `tests/` ([Tests](#tests)); if something does not work, see [Troubleshooting](#troubleshooting).

## Running on several machines
**Adding a computer is one line - and then it simply helps.** `synczero join` puts THIS computer into the swarm without questions: with no address it looks for the swarm on the local network (and a plain `synczero` on a first run does the same and asks ONE question); `synczero join HOST:PORT` takes the address of the leader or of any node (the one the dashboard shows is fine), `synczero join synczero://HOST:PORT/KEY` (the owner's `synczero link`) a node on the internet. What the computer may use comes from the computer itself - half of its CPU threads, half of its memory, half of the free disk, never more - and it says so; `--threads N`, `--ram 4G`, `--disk 50G` change any of it. The settings are saved: afterwards `synczero` alone starts the node again. A node that joins like this does not take the leader role (`--can-lead` allows it). **For a computer that is there for a while only:** `synczero helper [HOST[:PORT]]` - the same, but it asks nothing, saves nothing, keeps its pieces in `~/.synczero/helper`, and ends with Ctrl-C (or when the window is closed or the plug is pulled).
**Nothing has to be set on the seed for a helper to be used.** *Replication is automatic* (`ctl replication auto [MAX]`, the default, saved with the swarm): while the swarm has up to MAX (100) nodes that can hold the whole model comfortably (three times its size within a quarter of their disk quota), every one of them keeps a copy of every shard, so a computer that is simply started becomes a complete copy within about two minutes (a standing run opens a short repair window for it); above MAX such nodes the fixed factor (`ctl replication N`; `ctl replication fixed` turns automatic off) applies again. *A standing run uses every complete copy there is* (`--dp auto`, the default for `--steps 0`; `--dp N` fixes the number): it climbs one level at a time and keeps a level only if it is at least 3% faster than the one below, so a slow helper or a slow link cannot make training slower (it is left idle for half an hour, then tried again); a helper that leaves is not missed (the step in flight is retried on the copies that are left). With helpers the groups' gradients are summed in group order, so such a run is a valid run but not bit for bit the run without helpers. The cost: every step ships the update to every copy - this is for models that are small next to the nodes' disks; `SYNCZERO_NO_HELPERS=1` turns both defaults off (the tests that compare with one machine bit for bit do).

    clients / dashboard / ctl ---HTTP---> any node's API port (a gateway to the current leader) ---> the LEADER (a role: one of the nodes)
                                                                                                        ^
    every node ---TCP, heartbeat and commands every second---------------------------------------------+
    every node <---TCP---> every other node          (shard copies, pipeline hops, activations during training)

Every machine needs the `synczero` binary (build it there). On the **first machine** (say `10.0.0.1`) create the swarm; `--host` is the address the other machines will reach this node at:

    ./build/synczero node --new --d 128 --heads 4 --layers 8 --ctx 128 --replication 2 --host 10.0.0.1 --disk 500G --ram 16G --threads 16 --force-quota --dir /data/swarm

It writes the owner key to `/data/swarm/owner.key` (keep it safe, back it up; `scp` a copy to any machine you will train or administer from) and prints, among other lines, how to join:
`[master] to add a worker (any machine that can reach 10.0.0.1:41233): synczero worker --master 10.0.0.1:41233 ...` (the control port is a free port; the API is on 7080 when that is free). On **every other machine**
(`10.0.0.11`, `10.0.0.12`, ...) the quotas are all it takes, and on one network the swarm is found by itself:

    ./build/synczero node --disk 500G --ram 16G --threads 16 --force-quota --dir /data/swarm
    ./build/synczero node --master 10.0.0.1:41233 --disk 500G --ram 16G --threads 16 --force-quota --dir /data/swarm     # the same, saying where the swarm is (needed across networks)

**On one local network you can leave `--master` out**: the leader announces itself every 2 seconds (UDP multicast and broadcast, port 47099), and
a node without `--master` waits for that announcement and joins the swarm it announces. There is only one swarm: where two announce themselves a node (or `synczero leader`) says so and
refuses to choose, and a directory that already belongs to the swarm will not join another one. `synczero leader` prints what is announced; `ctl`, `ask`, `chat`, `push`,
`pull` and `dtrain` find the leader the same way when `--master` is missing or does not answer. Set `SYNCZERO_BEACON=off` to switch announcing
and listening off, or `SYNCZERO_BEACON_PORT=N` to use another UDP port (for tests and for a try-out next to a real swarm: the two then cannot see each other). The announcement stays
inside one network segment; across networks give `--master`.

(The older way, still supported: a dedicated `synczero cluster-init` + `synczero master --host 0.0.0.0 --port 7000 --http 7080` on one machine, which coordinates and stores nothing, and `synczero worker --master 10.0.0.1:7000 ...` on the others. `node` is the same program with the master role built in.)

That is the whole interface: what this machine offers, and - off a LAN - where the swarm is. Everything else is automatic:

- **Identity**: the first time it starts, a node makes a random 128-bit ID and a key pair (`worker.id` and `node.key` in its data directory, `~/.synczero/worker` by default). The leader binds the node's
  public key to its ID the first time it reports in; a restart with the same directory is the same node and rejoins with the shards it still holds. Tables show the first 8 characters of the ID.
  Two nodes cannot share a data directory (the second refuses to start); a second node on the same machine needs its own `--dir`. A copy of a directory on another machine is the same identity: it is refused while the original is alive.
- **Address and port**: the node picks a free port and tells the leader the address its operating system uses to reach the leader. For a swarm that other machines join, the first node needs `--host ITS_ADDRESS`; the default `127.0.0.1` accepts local connections only.
- **Politeness**: the node runs at low CPU priority (`--nice 10`; `--nice 0` turns that off).
- `--no-master` keeps this node out of elections (see [No fixed master](#no-fixed-master)), for example on a laptop that sleeps.
- Optional overrides, mostly for simulations: `--dir D` (data directory), `--port P`, `--host H` (listen and advertise this address),
  `--advertise A` (tell the leader another address, for containers), `--name LABEL` (a readable label instead of the random ID; it must be
  unique among live nodes), `--ram-policy`, `--prefetch`, `--kv-max`.
- `--force-quota` is needed for `--disk` above 8G or `--ram` above 1G while the swarm is in its test phase (see [Quotas](#quotas)).
- Network: the leader must be able to connect to every node, and nodes to each other (shard copies, pipeline hops); the ports are
  chosen automatically, so allow the machines to reach each other, or pin them with `--port`. The machine on which you run `synczero push` or `dtrain`
  must reach the nodes too. **A node behind a home router (NAT) is not supported yet** - see "The volunteer worker" in
  [docs/DESIGN.md](docs/DESIGN.md).
- **Who may do what**: only a node may use the model (a machine that runs none is refused), changing it needs the owner's key, and every node has a token budget - see [Owner key and fair use](#owner-key-and-fair-use). **What runs
  between machines is encrypted and each end knows the other's key, but the HTTP ports are plain text and there is no admission of nodes yet - read [Security](#security).**

Check from anywhere that can reach a node: `./build/synczero ctl 10.0.0.1:7080 status` (the leader's address; `synczero leader` prints it), or open the node's dashboard, `http://10.0.0.1:PORT/ui` (the port a node prints, `API gateway on ...`).

## Adding and removing workers
- **Add**: start another `synczero node ...` (on the same machine: with its own `--dir`). It registers within a second and the
  master starts putting shards on it (preferring nodes with the most free quota). With fewer workers than the replication factor the
  cluster stays yellow (shards readable but not fully replicated); you need at least as many workers as copies.
- **Remove / crash**: stop the process. After ~4 seconds without heartbeats the master calls it `dead` and rebuilds the missing
  copies on the remaining workers (peer to peer). There is no graceful "drain" command yet: to retire a node safely, add its
  replacement first, wait for `GREEN`, then stop the old one.
- **Restart**: start a node again with the **same directory** (that is where its identity and key are kept) and it rejoins with the shards it still has (stale copies
  are refreshed or dropped). A dedicated master restarts the same way: same `--dir`, it picks up its state and re-learns the nodes from heartbeats. An ID stays bound to the key it first came with; if the directory
  (and so the key) was lost, the owner releases the ID with `synczero ctl HOST:7080 unbind ID` and the node comes back as a new one.
- **Change redundancy live**: `./build/synczero ctl HOST:7080 replication 3` (copies are added or dropped in the background; the owner's key signs it).

`scripts/local-cluster.sh add [NAME]` does the "add" step on a local test cluster.

## No fixed master
The master is a **role, not a machine**. The node that creates the swarm (`node --new`; or a dedicated `synczero master`) leads at term 1, and every node keeps a copy of the master's
small durable state (model shape, replication, which shards exist) that it receives with its heartbeat replies. If the leader falls silent for
5-9 seconds, an eligible node stands for election: one vote per node per term, a majority of the electable nodes wins, a node that heard the
leader a moment ago refuses, and a candidate whose copy of the state is behind cannot win. The winner starts the master role as a child process
(`synczero master --term N --child`, which ends with its worker); within about a second it has re-learned the swarm from the heartbeats, and it
announces itself on the network. Every command a master sends carries its term and workers refuse an older one; a master that hears of a newer
term (from a worker's heartbeat, or a `DEPOSE` message when it wakes up from being frozen) exits. A leader that sees fewer than half of its
electable nodes stops repairing, in case it is the one that is cut off.

What you notice: `ctl status` shows `term N` on the MASTER line; after a failover `synczero leader` shows where the API is now (the same port
if the new leader's machine has it free, otherwise another one); starting the original `synczero master` again while a leader exists exits
with a message instead of deposing it. The trainer's commands carry the term too, so a trainer that outlived a failover is refused by the workers - it then asks the workers who leads now, waits for
the new leader and goes on from the shards' own state, without being restarted (`tests/failover_train_demo.sh`); a node's API port keeps its address across a failover (see [the API port](#the-api-port-of-a-node)). Not covered yet:
the swarm needs a majority of its electable nodes alive for an election - with two nodes both must be up. A node that holds the state of a swarm (it created or led it) and finds nobody
leading resumes it on its own after the usual silence, so after everything was stopped any one node can bring the swarm back (`tests/node_demo.sh`). See [docs/DESIGN.md](docs/DESIGN.md#without-a-central-master).

## Training
There are two ways, and they give **the same result bit for bit** (the tests check this).

**1. On one machine, then deploy.** Train a local model and push it into the running swarm:

    # a local model with the SAME dimensions as the cluster (push refuses a mismatch; models/demo, shipped with the repository, has the quick start's)
    ./build/synczero init  /tmp/swarm/local --nodes 1 --d 128 --heads 4 --layers 4 --ctx 128 --seed 1
    ./build/synczero train /tmp/swarm/local --data corpus.txt --steps 2000 --batch 8 --lr 3e-3
    ./build/synczero sample /tmp/swarm/local --prompt "The " --n 200            # try it locally
    ./build/synczero push  /tmp/swarm/local --master 127.0.0.1:7080            # deploy to the running swarm (needs the owner's key, like training)

For a long run add `--ckpt DIR --ckpt-every 1000 --val-every 1000`: every 1000 steps the weights, the Adam state and the step are written to
`DIR/ckpt.bin` (atomically, with a checksum), a bits-per-byte score on fixed held-out windows (the last 5% of the data) is printed, and a
text sample is logged. If the run dies, **run the same command again**: it resumes from the checkpoint and ends with exactly the weights an
uninterrupted run would have (`tests/resume_demo.sh`). A checkpoint that is damaged or belongs to a differently sized model is refused, never
silently ignored. `--threads N` sets the number of compute threads; the result does not depend on it.

Training keeps the weights **in RAM** and writes them to the model directory only at checkpoints and at the end (atomically). Mapping the
weight file instead (`--mmap-weights`, for a model larger than RAM) lets the operating system write the whole model back every few seconds,
which wears an SSD for no benefit: it measured about 3 MB/s for a 44 MB model. The log shows how much the process has written to disk.

**2. Across the swarm.** The workers do the forward and backward passes on the shards they hold:

    export SYNCZERO_OWNER_KEY=/tmp/swarm/n1/owner.key        # training changes the model: it is signed with the swarm's owner key (see "Owner key and fair use")
    ./build/synczero dtrain --master 127.0.0.1:7080 --data corpus.txt --steps 2000 --batch 8 --lr 3e-3
    ./build/synczero pull   /tmp/swarm/exported --master 127.0.0.1:7080        # copy the trained weights into a local model directory (reading needs no key)

`--master` is the address of any node's API port or of the leader (`synczero leader` prints it; with no `--master` the leader is found on the network): the commands that change the swarm find the leader through whichever node answers, because a node's API port itself forwards to the leader and refuses `/admin/` (unless the node was started with `--api-admin`). Without the owner's key `dtrain` and `push` stop at once and say so; the workers refuse their commands without it anyway.

**Training state lives in the workers' RAM.** Overwriting the weights and the Adam state at every step would wear the workers' SSDs (about 3x the
model per replica per step), so `dtrain` keeps the working state in a RAM-backed directory on each worker and writes snapshots to disk every
`--snapshot-every N` steps (default 100) and at the end. A restarted worker keeps its state; after a reboot the trainer goes back to the newest snapshot
every shard has and replays the lost steps, so the result is still bit-identical (`tests/ramstate_demo.sh`: 20x fewer bytes written, and a reboot of
all or most workers changes nothing in the end). `--no-ram` commits every step to disk instead; a worker without tmpfs makes the whole run do that.

**Publishing.** Every snapshot is also made the live copy on disk - by hard links, so nothing is written - and the master serves it (see "the model keeps answering while it
trains" below). So a worker that restarts, or a leader that has just been elected, sees the latest published version, never the version the run started from.

**A standing run** (`dtrain --steps 0`) has no end, which is how a swarm that is *always* improving its model runs: a warm-up and then a constant learning rate, `--data` may be a
directory whose files are picked up when new ones are added (`--rescan`, checked at every snapshot), a step that cannot be completed (too few workers for a while, three of four
rebooted) is waited out - the run goes back to the newest snapshot every shard has and replays, bit-identically - and SIGTERM / SIGINT end it cleanly: the step in progress finishes, a final
snapshot is written and becomes the live model. **A change of leader does not end a run** either: the trainer asks the workers who leads now, waits for the new leader and goes on from the
shards' own state (`--reattach 300` seconds at most). `synczero train --lr-schedule constant` is the single-machine reference (`tests/standing_demo.sh`, `tests/failover_train_demo.sh`). A swarm with a corpus runs exactly this by itself: [the owner's node supervises one standing run](#the-model-that-trains-by-itself-sleeps-and-wakes), so a `dtrain` of your own is refused (`another trainer ... is running`) until you say `ctl train off`.

**A standing run can grow the model by itself** when the swarm has room (`--grow --grow-max-layers N --grow-every 500 --grow-free 0.35 --grow-gain 0.01`; the swarm's own trainer does it by default, `ctl train on --no-grow` stops it): at a publish, if enough steps have passed
since the last growth, **the loss has stopped improving at this size** (it fell by less than `--grow-gain`, 1%, over the last `--grow-every` steps against the `--grow-every` before), the model has fewer than N layers and at least that share of the disks' quota would still be free after storing a new block everywhere (live copy plus the
previous snapshot, on every replica), the trainer publishes the model, the master grows it by one block - function-preserving, so the grown model computes exactly what it did - and
training goes on with the new shape. New nodes joining raise the free quota, so a swarm that gains machines gains layers. The model is out of service for the moments the master commits the
growth. With too little room it says so (`not growing: ...`). The result is bit-identical to training on one machine, growing the model and its checkpoint at the same steps (`tests/autogrow_demo.sh`).

**What "distributed" means here.** The model is split across the workers: each one runs the forward and backward pass for the layers it holds
and keeps their gradients and optimizer state, replicated on other workers. That is *model (pipeline) parallelism*: it is what lets a model
larger than one machine be trained. Two options make the workers compute at the same time, and neither changes the result's exactness:
- `--microbatches N` cuts the batch into N groups of sequences that flow through the hops one behind the other, so while hop 2 works on group 1, hop 1 already
  works on group 2. Gradients are still summed on every worker in the order single-process training uses, so the weights are **bit-identical for any N**. The
  update phase (norm, staging the new weights, commit) runs on the workers in parallel too.
- `--dp G` is data parallelism across replicas: the batch is cut into G groups, each computed over its *own* replica of every shard (so it needs
  `--replication >= G`), and the group gradients are added in group order. That sum order is a different (equally exact) computation from plain training, so
  the weights differ from `--dp 1` in the last bits; `synczero train --dp-groups G` computes the same order on one machine, and the distributed result is
  bit-identical to it (`tests/dp_demo.sh`).

One trainer process still drives each step (it samples the batch and sends the tokens to the first hop). **Activations travel from worker to worker**: each hop
hands its output to the next one itself and keeps its own input for the backward pass, so the trainer's network traffic is only tokens, targets and losses
(`--no-chain` makes the trainer relay every activation instead; `tests/chain_demo.sh`). So far everything has been tested with all processes on one machine and models up
to 4.9M parameters.

`corpus.txt` is any text file (the model is byte-level: no tokenizer, 256 symbols) of at least 4 x (ctx+1) bytes. Notes:
- **The model keeps answering while it trains.** With the working state in the workers' RAM (the default) the disk copies do not change during the run, so
  the master serves the version the run started from and then each snapshot as it is published (`--snapshot-every`); a request is answered entirely by
  the version it started on, and API responses say which one (`"swarm": {"version": 100, "moved": 0}`; `ctl status` and the dashboard show the version
  being served). Only a run that cannot keep its state in RAM (`--no-ram`) takes the model out of service (MAINTENANCE badge, HTTP 503) until it ends
  (`tests/servetrain_demo.sh`). `--steps` is the length of the whole run (the learning-rate schedule covers it); `--stop-after N` pauses after step N.
- **Resuming**: run the same command again. Every shard's optimizer state records the step it was left at, so training continues there, also
  after a crash of the trainer or of the whole swarm. A worker that dies mid-step makes the trainer redo that step on the remaining workers.
- Each worker needs room for the weights, the optimizer state (2x the weights) and, briefly, a staged copy of the next version. The optimizer
  state travels with the shard to every replica, so repairs and failover keep it.
- It is slower per step than training on one machine (every step crosses the network several times), which does not matter for the goal of
  scale and robustness; micro-batches and data parallelism win part of that back (measured on one machine: see `docs/DESIGN.md`). Progress is shown in `ctl status`, in `ctl watch` and in the dashboard (step, loss curve, gradient norm).
- `push` writes the new weights to every worker holding a copy as a new version while the master briefly refuses requests (HTTP 503); it resumes
  only when all shards are consistent. Weights survive restarts of the whole swarm. `synczero sum DIR` prints a fingerprint of a model's
  weights and `synczero diff DIR_A DIR_B` compares two models element by element.

## Growing a model
A model can get bigger without starting over: `synczero grow SRC NEW_DIR --add-layers 2 --at 1 --ff 384` writes a **new** model directory with two
more blocks (starting at layer 1) and a wider MLP that computes **exactly** what `SRC` computes: the new blocks start with zero output projections and
the new MLP neurons start with zero outgoing weights, so they add exactly nothing until training moves them (`tests/test_growth.cpp` checks logits, KV
cache path, loss and every old gradient bit for bit). Add `--ckpt DIR --out-ckpt DIR2` to grow a training checkpoint as well (weights, Adam moments, step);
then `train NEW_DIR --ckpt DIR2 ...` continues the run on the grown model. **A running swarm grows too**: `synczero ctl grow --add-layers 2 --ff 384` (optionally with the leader's address, `--seed S`; signed with the owner's key) appends blocks and widens the MLP
while the swarm stays up (it is out of service for a moment). The grown swarm answers exactly as before, its replicas are repaired automatically, and training
continues from where it was (`tests/swarmgrow_demo.sh`). Details and limits: [docs/DESIGN.md](docs/DESIGN.md#growing-the-model-as-resources-arrive).

**Wider, and with experts (v0.7).** The model can also grow in the other directions. `synczero ctl grow --widen 2` multiplies the width `d` (and the number of heads) of the *running* swarm by 2..8: every channel and head is duplicated and the weights that read the stream are divided, so the grown model answers like the old one to rounding (plus 1% noise that lets the copies learn different things; `tests/widen_demo.sh`: the loss goes on from where it was). `synczero ctl grow --experts 4 --topk 2` turns every block's MLP into 4 experts of which each token uses the best 2 (a **mixture of experts**; exact upcycling, a router with a load-balancing term; `ctl experts` shows how evenly they are used; `tests/experts_demo.sh`). A new swarm can start that way (`--experts 4 --topk 2`), and with `--expert-group 2` the experts live in shards of their own, on any node, so a block's capacity is not limited by one node's disk; training over them is still bit-identical to training on one machine (`tests/dtrain_demo.sh` with `EXPERTS=4 EXGROUP=2`). At small sizes experts show little benefit; they are there for when the network and the data are bigger. Details and limits: [docs/DESIGN.md](docs/DESIGN.md#mixture-of-experts-built-in-v07).

## Loading a pre-trained model
A swarm does not have to learn everything itself. A model trained somewhere else - on one machine with `synczero train`, or earlier by this swarm itself and copied out with `pull` - can be **loaded into a running swarm** with `push`. The repository ships a small one to try it with,
[`models/demo`](models/demo/README.md) (869,504 parameters, 3.5 MB, trained for four minutes on the text of this project). The steps:

    # 1. The swarm must have the model's shape. A model directory states it in cluster.txt:
    cat models/demo/cluster.txt             # config 256 128 4 4 128 512   = vocabulary, d, layers, heads, ctx, ff
    ./build/synczero node --new --d 128 --heads 4 --layers 4 --ctx 128 --replication 2 --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n1      # (--ff defaults to 4 x d = 512)
    ./build/synczero node --disk 2G --ram 512M --threads 2 --dir /tmp/swarm/n2          # ... and the other nodes, as in the quick start
    # 2. Load it. Changing the model is the owner's: the key the first node wrote signs the push.
    export SYNCZERO_OWNER_KEY=/tmp/swarm/n1/owner.key
    ./build/synczero push models/demo
    # 3. Use it (through the node on this machine: --dir says which)
    ./build/synczero ask "#include <" --max-tokens 100 --temperature 0.7 --dir /tmp/swarm/n1

`push` writes the weights to every node that holds a copy of each piece, as a new version, while the swarm refuses requests for a moment (HTTP 503); it resumes when every piece is consistent again. It refuses a model whose shape is not the swarm's
(`model config mismatch: cluster {...} vs local ...`) and a caller without the owner's key (HTTP 401, before anything is touched). Afterwards the swarm answers **exactly** like the model run on its own: `synczero sample models/demo --prompt "..." --temp 0` prints byte for byte
what `ask "..." --temperature 0` prints (`tests/demo_model_demo.sh` checks this, and that `pull` brings back the same fingerprint). The loaded model has no optimizer state, so `dtrain` can go on training it from there: its first steps start at the model's own loss,
not at the 5.5 of random weights, with fresh Adam moments. To keep what a swarm has learned before you load something over it, `pull` it first. A model of another shape needs a swarm of that shape: `synczero node --new ...` with the numbers from its `cluster.txt`.

## The corpus in the swarm
`dtrain --data FILE` reads the training text on the trainer's machine. For a swarm that is meant to keep learning, and for text that is bigger than one machine, the text can live **in the swarm** instead: cut into chunks that are stored, replicated and repaired like the model's own pieces. The owner puts it in once; after that any machine can train on it, because the nodes fetch the text themselves.

    export SYNCZERO_OWNER_KEY=/tmp/swarm/n1/owner.key            # putting text in is the owner's, like training
    ./build/synczero data add models/demo/corpus.txt              # files or directories; cut into 4 MB chunks (--chunk 64K for small tests); the swarm keeps every chunk on 2 nodes
    ./build/synczero data list                                    # size, chunks, copies (`ctl status` shows the same as its DATA line, the dashboard as a tile)
    # (nothing to do now: a swarm that has a corpus trains on it by itself - see the next chapter. A `dtrain` of your own needs `ctl train off` first.)
    ./build/synczero ctl train off && ./build/synczero dtrain --steps 1500 --batch 8 --lr 3e-3      # a run of your own, with no --data: train on the swarm's corpus
    ./build/synczero data cat > back.txt                          # read the corpus back out, every chunk checked against its hash
    ./build/synczero data clear                                   # empty it (the nodes drop the chunks after ten minutes)

The corpus is the added files one after the other with a newline between files, exactly what `train --data DIRECTORY` reads; adding more later appends (a standing run, `dtrain --steps 0`, notices at its next publish and draws later windows from all of it).
A training step does not send the text down the pipeline: the trainer only *describes* the step's windows (which chunk, from where, how long, which nodes hold it) and the first node of the pipeline fetches the bytes itself, from its own disk or from a holder - so the trainer needs no corpus
at all, and its traffic does not grow with the batch. The result is the same as if the trainer had read the files: **bit-identical weights** to single-process `train` on the same files, also when a window straddles two chunks, when a node holding chunks dies in the middle of a run (the fetch falls back to the other copy, a failed step is redone, the swarm makes the lost copies again)
and when a run starts on the swarm's corpus and goes on with `--data` (`tests/data_demo.sh`). Chunks count against the nodes' disk quotas; a corpus that is not fully replicated makes the swarm *yellow*. Whoever can reach a node's worker port can read the chunks (like the weights - see [Security](#security)); only the owner can add or clear them.
The design and what is not built (no erasure coding or scrubbing of chunks at rest, no rebalancing onto new nodes, no removal of single chunks): [docs/DESIGN.md](docs/DESIGN.md#the-corpus-lives-in-the-swarm).

### Text from Hugging Face, and where every part of the corpus came from
The Hugging Face Hub hosts many training datasets. `scripts/hf_fetch.py` (on the **owner's** machine: the swarm itself has no HTTPS client yet; Python 3.6+, standard library only, `pyarrow` for parquet files) brings a dataset's text into a directory and writes its **provenance**:

    scripts/hf_fetch.py roneneldan/TinyStories --list                                        # the license, the revision and the files (with sizes) - fetches nothing
    scripts/hf_fetch.py roneneldan/TinyStories --max-bytes 200M --out corpus/tinystories     # the first 200 MB of its training text; a story is never cut in half
    ./build/synczero data add corpus/tinystories                                              # the owner's key: the text goes into the swarm, and so does where it came from
    ./build/synczero data sources                                                             # dataset, revision, license, and which bytes of the corpus it is

It prints the **license** and flags the ones to read before you train (a share-alike license may reach a model made from the text; the owner decides what to publish). A partial download is a Range request (a 2 GB file costs only the bytes you ask for), a broken connection is resumed, `.jsonl` / `.jsonl.gz` and `.parquet` files are converted to text (documents separated by a line `<|endoftext|>`), and the access token of a gated dataset goes to the Hub and not to its CDN. The directory gets a hidden `.source.json` (dataset, revision, license, url, the sha256 of every file written); `data add` reads it - it is never trained on - and keeps it in the swarm's state with the corpus bytes it became. Your own text gets the same: `data add notes/ --source-name "my notes" --source-license MIT`. The records are in `ctl status` (the `SOURCES` line), in backups, and gone with `data clear`. The plan for what to take from the Hub, and in which order, is in [docs/DESIGN.md](docs/DESIGN.md#where-the-training-text-comes-from-hugging-face-datasets-first-the-web-later).

### A tokenizer
A byte-level model needs about four bytes of text for every token a BPE model needs one for, i.e. four times the compute for the same text. `synczero tokenizer` learns a **byte-pair-encoding tokenizer** from text, losslessly for any bytes:

    ./build/synczero tokenizer train corpus/tinystories --vocab 4096 --out tinystories.bpe       # 4096 symbols from 6 MB in 0.2 s: 4.01 bytes per token (3.98 on text it never saw)
    ./build/synczero tokenizer stats tinystories.bpe corpus/other                                  # bytes per token, which symbols occur, the most frequent
    ./build/synczero tokenizer encode tinystories.bpe "Once upon a time"                           # the ids;  decode TOKENIZER ID...  gives the text back

It is integers and strings only, so every machine makes the same tokens, and the training is deterministic: `tests/bpe_demo.sh` checks it against an independent Python implementation (the same file, byte for byte).

**A model that reads tokens.** Give a model (or a new swarm) a tokenizer and its vocabulary is the tokenizer's symbols; the corpus stays *text*:

    ./build/synczero init mymodel --d 384 --layers 8 --heads 6 --ff 1536 --ctx 256 --tokenizer tinystories.bpe     # one process: train, sample, serve, status read the tokenizer in the directory
    ./build/synczero train mymodel --data corpus/tinystories --steps 2000 --batch 32 --lr 1e-3 --threads 24
    ./build/synczero sample mymodel --prompt "Once upon a time" --n 80 --temp 0.7
    ./build/synczero eval mymodel --data corpus/valid --windows 300       # bits per byte of text the model has not seen - comparable between any two models, bytes or tokens
    ./build/synczero node --new --tokenizer tinystories.bpe --d 384 ...     # a swarm: every node gets the tokenizer from the leader, the first hop of the pipeline tokenizes the text windows it fetches,
                                                                             # and the API takes and gives text (a story ends at the end-of-text token)

A training window is T+1 consecutive tokens found from a byte offset of the corpus (`bpe::window_tokens`), so single-process and distributed training draw the same windows: **the weights are bit-identical** (`tests/token_demo.sh`: with the corpus in the swarm, chained and not, and with a file on the trainer's machine). A 3.4-million-parameter model trained for 109 seconds on one server (1.2 million tokens) already writes `Once upon a time, there was a little girl named Lily. She loved to play in her mom. One day, ...` and scores 1.30 bits per byte on TinyStories text it never saw. `push` refuses a model with another tokenizer than the swarm's, `pull` and `backup` carry the tokenizer, and `restore` refuses a swarm that reads other tokens.

## The model that trains by itself, sleeps and wakes
The model is **one organism**. The swarm improves it whenever it can, keeps it safe when everything is switched off, and goes on from exactly where it stopped when the first nodes come back - with nobody starting anything. Three rules:

**1. A swarm that has a corpus and an owner node trains by itself.** There is no command for it: put text in (`synczero data add DIRECTORY`) and within seconds the node that holds the owner's key (`<dir>/owner.key`, the first node) starts a trainer - a standing run, `dtrain --steps 0`, as a child process of the node - and keeps it going for ever. `ctl status` says what is happening:

    LIFE    awake | the swarm trains by itself: running at step 1188, loss 2.686
    LIFE    awake | the swarm trains by itself: waiting - the swarm holds no corpus yet (synczero data add FILE): training starts by itself as soon as there is one
    LIFE    waking (the model is not complete yet) | the swarm trains by itself: waiting - the model is not complete yet: it waits for more nodes

    ./build/synczero ctl train                      # the intent, the state and who trains
    ./build/synczero ctl train off                  # the owner stops it (the trainer ends with a final snapshot); `ctl train on` starts it again
    ./build/synczero ctl train on --batch 16 --lr 1e-3 --no-grow   # options of the standing run (batch, lr, seed, snapshot-every, microbatches, dp, no-grow ...); it is kept in the swarm's state

Only one trainer trains at a time (the leader hands the training mode to one run and refuses a second: a `dtrain` of your own gets `another trainer (auto-...) is running` until you say `ctl train off`). `ctl train off` is also what `data_demo` and friends do to run their own training. **The swarm grows by default**: when the disks have room *and* more training at the model's size no longer helps (the loss over the last 500 steps improved by less than 1% against the 500 before) the trainer adds a block - a layer that at first computes exactly what the model computed before - and goes on; `ctl train on --no-grow` keeps the model at the size it has (`--grow-every`, `--grow-gain`, `--grow-max-layers` tune it). **Training needs a node that may train**: one that holds the owner's key, or one the owner has allowed with `synczero ctl trainer allow NODE` (see [A node that may train](#a-node-that-may-train)): put that permission on a node that runs around the clock and the swarm keeps learning while your own machine is off.

**2. Users first, training in the gaps.** The swarm's users are served first and training takes what they leave: while requests are running (or ended a moment ago) the trainer takes only the share of the time that the owner's policy reserves for training (`ctl budget train-reserve`, 25% by default) and when nobody asks it takes everything. On three nodes with the toy model, `tests/hibernation_demo.sh` measures 48 steps a second idle,
8 while three clients ask all the time, 48 again afterwards. (It paces whole steps, so a model whose step takes minutes is slow to give way; `dtrain --no-yield` turns it off.)

**3. Hibernation.** Stop the nodes (Ctrl-C or SIGTERM: a node that runs the trainer lets it finish with a final snapshot first, then exits) and nothing is left running - the model is *hibernating*, stationary on the nodes' disks: every shard, its Adam state, the swarm's own state (identity, owner key, shape, versions, options, budgets, the corpus list). On a machine with a node directory `ctl status` says so:

    $ ./build/synczero ctl status --dir /tmp/swarm/n2
    HIBERNATING  no swarm is awake on this network. The model is stored in this machine's directory /tmp/swarm/n2 and ready: start a node and it wakes.
      swarm c5b284c5 | model d=64, 3 layers, 4 heads, context 32 (182720 parameters in 5 shards) at version 1100, optimizer step 1165 | replication 2
      this node keeps 3 of the 5 shards (360.4 KB: emb head l1) - the others are on other nodes; the swarm is awake once every shard has a node
      the swarm trains by itself (on): as soon as the model is whole again and a node that holds the owner's key is up, training goes on from the last snapshot

Start any one node (the same command as before, without `--new`): it holds the swarm's state, leads it again, and the swarm is **waking** while some shard has no live copy - nothing can answer yet. When the missing nodes are back - with replication 2, any two of three nodes hold the whole model - it is **awake**: it answers at once, and the owner's node starts the trainer, which goes on at the stored step.
In the test the model was whole 5 s after the owner's node was started, and training was running again 6 s after it. The result is one consistent model: the weights after *train, stop, hibernate, wake, train, stop* are **identical, bit for bit, to those of one uninterrupted single-process run** of the same number of steps (`tests/hibernation_demo.sh`). A node that never came back simply comes back later with outdated shards, which the leader repairs. If a node is killed rather than stopped, the run goes back to the newest snapshot
(every `--snapshot-every` steps, 100 by default) and replays - the result is the same.
Design, and what is not built (training needs the owner's node; no separate trainer keys yet): [docs/DESIGN.md](docs/DESIGN.md#a-living-model-that-hibernates).

**4. A seed that holds the whole model.** A node started with `--always-on` says that it runs around the clock. The swarm keeps one copy of every shard on such a node - with one of them, **the whole model sits on it** (and every chunk of the corpus, so that it can go on training alone, not only answer), while the other nodes keep the rest of each shard's copies - and when the swarm sleeps and only the seed is started it is *awake* at once, with nothing to wait for (`ctl status`: `ALWAYS-ON 62912456 is up and holds 5 of 5 shards: the whole model - this node alone can wake the swarm`). When the model outgrows the seed, or a second always-on node comes, the rule stays the same - "every shard has a copy on some always-on node" - and no node need hold everything. The model only grows while the always-on nodes have room for the new block.

    ./build/synczero node --new --d 128 --heads 4 --layers 4 --ctx 128 --disk 500G --ram 8G --threads 8 --always-on     # the seed: the swarm's first node, which also holds the owner key

A swarm that trains for ever would never copy a shard (a copy of a state that changes every step is no copy), so a standing run **opens a repair window** at a publish when the leader has something to copy or drop - a node joined, one died, the seed needs its copy: it lets go of the model for a moment, the leader repairs, and training takes the model back at the same step, bit-identical to a run that never paused (`--repair-every 300` seconds at most).
`tests/seed_node_demo.sh` kills a node in the middle of training, starts a new one, stops everything and starts only the seed; the weights after all that are those of one uninterrupted run.

## Backups to drives you can unplug
The living model cannot go into git: it changes every second and is spread over the nodes' disks. A **backup** copies the whole model through the swarm - every shard's weights *and* Adam state, so that training can go on exactly where it was, and with `--corpus` the training text - onto directories on drives you can take away. When the model has outgrown a drive the backup goes on on the next one; every volume describes itself and the last one lists the whole.

    ./build/synczero backup /mnt/driveA /mnt/driveB --corpus       # DRIVE: a directory on the drive; the backup goes on on the next drive given when one is full
    ./build/synczero backup /mnt/driveA --max-volume-bytes 2T      # limit a volume (otherwise the drive's free space is the limit); on a terminal it asks for the next drive when it runs out
    ./build/synczero backup --verify /mnt/driveA /mnt/driveB       # read everything back against its hashes; names a damaged file or a missing volume
    ./build/synczero backup --info   /mnt/driveA /mnt/driveB       # what it is: shape, version, optimizer step, size - and the `node --new ...` line for a swarm that can take it
    ./build/synczero restore /mnt/driveA /mnt/driveB               # into a running swarm of the same shape (any swarm: new nodes, other initial weights; the owner's key)

A backup is a copy of one published version, so the swarm's own training is **paused** while the model is copied (the trainer ends with its final snapshot, the backup runs, training goes on by itself afterwards; `--no-pause` copies anyway and fails if the model changed). It needs the swarm to be awake. **Restore** writes the weights and the Adam state into every node that holds a copy (the corpus too, if the backup has one and the swarm has none) and the swarm goes on at the backup's step:
`tests/backup_demo.sh` restores a backup into a different swarm and checks that the weights are identical to what was backed up, that the corpus reads back byte for byte, and that K more steps end with the weights of one uninterrupted run - which only holds if the Adam state came back too.
**Scheduled backups.** The node that holds the owner key (the seed) can make them by itself: `synczero node ... --backup-dir /mnt/driveA[,/mnt/driveB] --backup-every 24 --backup-keep 3 [--backup-corpus]` (hours; in `node.conf` one argument per line). Every `--backup-every` hours it runs `synczero backup DRIVE... --name synczero-backup-<date>` as a child process - training is paused while the model is copied and goes on by itself - and then `backup --verify`, which reads everything back against its hashes. Only a backup that verified lets the oldest ones go: the newest `--backup-keep` stay on every drive (the drives are used one after the other, as each fills, not as mirrors: for two copies, use two schedules or copy the folder). A failed one is tried again after an hour and the older ones stay. `<node dir>/backup.log` has the output of the runs, `<node dir>/backup.last` the time of the last good one; a node without the owner key says so and makes none. tests/backup_schedule_demo.sh. **A backup on the same disk as the model is no backup: use a drive that is not the node's.**

`backup --info` says what is on the drives:

    backup 845e4b3a09d6d3d9 of swarm 1d1c11cc, made 2026-12-02 10:54: model d=64, 3 layers, 4 heads, context 32, ff 256 (182720 parameters), version 224, optimizer step 224, with the Adam state, with the corpus
      4 volume(s), 28 files, 2.4 MB - COMPLETE

What a backup is not: it does not contain **the owner key** (back that file up separately: it is small and cannot be recovered), it is not encrypted, it is a full copy every time, and one shard must fit on one volume. `--weights-only` skips the Adam state (a third of the size; training then starts with fresh moments). Design: [docs/DESIGN.md](docs/DESIGN.md#backups-to-drives-you-can-unplug).

## The organism on one big machine
`scripts/organism.sh` kick-starts a swarm that lives on ONE computer and trains itself on text from the Hugging Face Hub - four nodes of 2 threads each by default (set `ORG_NODES` and `ORG_THREADS` to use more of a big machine), run at a low priority so that others on a shared server keep their speed. A node processes one training sequence at a time and stops scaling at about 24-32 threads, so a machine is used by several nodes at once, each a data-parallel group (`--dp`, bit-identical to one process) with its own copy of the model (replication = the number of nodes).

    scripts/organism.sh setup      # TinyStories (1.9 GB of stories, CDLA-Sharing-1.0) from the Hub, and an 8192-symbol tokenizer learned from stories AND some web text (4.1 bytes of story per token, 3.8 of web text)
    scripts/organism.sh start      # the nodes: the first creates the swarm - the model (d=384, 8 layers, 20.5 M parameters, reads tokens) and its OWNER KEY in $ORG_DIR/n1/owner.key
    scripts/organism.sh data       # the text goes into the swarm, with where it came from (`synczero data sources`)
    scripts/organism.sh train      # the swarm trains by itself (32 sequences per node and step, lr 1e-3, one group per node), publishes a snapshot every 50 steps, and grows when more training no longer helps
    scripts/organism.sh status     # step, loss, speed;   sample "Once upon a time"  = a story;   eval = held-out bits per byte;   monitor = a log of all that every ten minutes
    scripts/organism.sh backup     # the model (weights, Adam state, tokenizer) to a dated directory in the NFS home; backup-all adds the corpus and its sources: what to copy to another server
    scripts/organism.sh stop       # the model sleeps on the disks; `start` wakes it exactly where it stopped

Everything lives under `$ORG_DIR` (default `/scratch/<server>/<you>/organism`: not `/tmp`, which is cleaned after ten days) and every size is an environment variable (`ORG_NODES`, `ORG_THREADS`, `ORG_RAM`, `ORG_DISK`, `ORG_SHAPE`, `ORG_TEXT_MB`, `ORG_VOCAB`, `ORG_BEACON` - see the top of the script). The swarm announces itself on a private port (47100) of the local network and **opens no port to the internet** (the nodes listen on 127.0.0.1; between machines the nodes' traffic is encrypted and authenticated, see [Security](#security)).

**Which vocabulary.** A swarm's vocabulary is fixed when it is created: changing it later means starting over. The text the organism learns from FIRST is stories, but it should be able to read web text one day without a restart, so the tokenizer learns from both (150 MB of the stories and 64 MB of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), ODC-By; the web text only teaches the tokenizer its words, it is not added to the swarm). Measured on text that neither saw (bytes of text per token: more is better; the cost is the model's output layer, `vocab x d`):

| tokenizer | stories | web text | parameters of the model (d=384, 8 layers) |
|---|---|---|---|
| 4096 symbols, stories only | 3.99 | 2.80 | 17.4 M |
| **8192 symbols, stories + web (the default)** | **4.10** | **3.80** | 20.5 M |
| 16384 symbols, stories + web | 4.17 | 4.28 | 27 M |

The 8192 one reads stories slightly better than the stories-only one (the words are frequent in both) and web text 36% better; per byte of story text it costs about 7% more compute (a bigger output layer). `ORG_TOK_WEB=` (empty) learns it from the stories alone (the 4096 one: `ORG_VOCAB=4096`), `ORG_VOCAB=16384` the largest.
**Moving the organism to another server**: `scripts/organism.sh backup` writes it to a directory; copy that directory over, start a swarm there with the same model shape and the backup's tokenizer (`synczero node --new ... --tokenizer <backup>/meta/tokenizer.bpe`), and `synczero restore <directory>` - the weights, the Adam state (training goes on exactly where it was), the corpus and where it came from come back.

## Using the API
**Every node** serves an Anthropic-compatible and an OpenAI-compatible API on its API port (the `API gateway on http://...` line a node prints when it starts, remembered in `<dir>/api.port`; the leader's own port, 7080 by default, works too),
so use whichever node is closest. The model is a base model: messages are formatted as `User: ...` / `Assistant:` text.

    # Anthropic Messages API (add "stream": true for server-sent events)
    curl -s localhost:7080/v1/messages -H 'content-type: application/json' \
         -d '{"max_tokens":100,"temperature":0.8,"messages":[{"role":"user","content":"Hello"}]}'
    # OpenAI chat completions
    curl -s localhost:7080/v1/chat/completions -d '{"max_tokens":100,"messages":[{"role":"user","content":"Hello"}]}'
    # OpenAI raw completions: the prompt is continued exactly as given - what a BASE model is for
    curl -s localhost:7080/v1/completions -d '{"prompt":"The history of the ","max_tokens":100,"temperature":0.7}'
    # also: GET /v1/models, POST /v1/messages/count_tokens, GET /status, GET /health

**The model is used by running a node, within a budget.** Every request is charged to a node, and every node has a token budget that follows what it contributes (see [Owner key and fair use](#owner-key-and-fair-use)). A request through your own node's
API port is charged to your node and needs no credential; so is one that carries your node's **token** (`synczero token` prints it; send it as `Authorization: Bearer ...`, `x-api-key` or `ask --token`, to use your node's budget from another machine - it works only while that node is running); a request from a machine that
runs no node, and has no token, is refused (`HTTP 403`: start a node). When a budget is used up *and the swarm is busy* the answer is `HTTP 429` with a `Retry-After` header - Claude Code and the SDKs wait and retry on exactly that - and the `x-ratelimit-*` headers say what a node's rate and remaining tokens are. When the
swarm is not busy a budget is a guarantee, not a wall.

**From the command line** (no server to start, no client to configure):

    ./build/synczero ask "The history of the "          # streams the continuation, through the node that runs on this machine
    ./build/synczero ask "Hello" --chat                 # the same text framed as a conversation turn ("User: ... Assistant:")
    ./build/synczero chat                               # a conversation in the terminal: /quit  /reset  /temp 0.5  /max 300
    ./build/synczero ask "..." --node 192.168.1.20:41233   # through a particular node (charged to the budget of the node whose address that is: from another machine that needs --token)
    ./build/synczero ask "..." --token "$(./build/synczero token)"   # charged to this node's budget from wherever you are; the token is valid for 30 days (--days N)

The model is a **base model**: it continues text, it does not follow instructions, so `ask` with a text to continue is the natural way to use it (a model trained on
Wikipedia, for instance, answers `"In 1905, Albert Einstein "` with fluent, confidently wrong Wikipedia-style text). A model you trained on one machine can be tried without a swarm:
`synczero sample MODEL_DIR --prompt "..." --n 300 --temp 0.8`, or `synczero serve MODEL_DIR` (the same API on one process, so `ask --node` works against it).

A non-streaming response from a swarm also carries `"swarm": {"version": N, "moved": M}`: the model version that computed the answer (the number of
optimizer steps it has been trained for) and how often the request was moved to another version while it ran (normally 0).

To point Claude Code at it: `ANTHROPIC_BASE_URL=http://127.0.0.1:7080 ANTHROPIC_AUTH_TOKEN=x ANTHROPIC_MODEL=synczero-0 claude`
(any model name is accepted; the swarm calls itself `synczero-0`; a token that is not a synczero token, like the `x`, is ignored; use `ANTHROPIC_AUTH_TOKEN=$(synczero token)` to have the requests charged to your node's budget).
The interface works; the tiny model will not be a useful coding agent.

## Owner key and fair use
Two rules decide who may do what. Both are enforced by the swarm itself, not by the network around it.

### Only a node may use the model; only the owner may change it
A swarm made with `node --new` (or `cluster-init`) gets an **owner key**, an Ed25519 key pair. Its public half becomes part of the swarm's replicated state; its private half is written to `<dir>/owner.key` (mode 600)
on the machine that made the swarm and goes nowhere else. Everything that changes the model or the swarm needs it: `dtrain`, `push`, `ctl grow`, `ctl replication`, `ctl budget`, `ctl unbind`. The tools sign for you when they find the key, looking in this order at
`--owner-key FILE`, `$SYNCZERO_OWNER_KEY`, `~/.synczero/owner.key`, `~/.synczero/worker/owner.key`:

    ./build/synczero owner show                      # which key this machine would use, and its public key
    export SYNCZERO_OWNER_KEY=/tmp/swarm/n1/owner.key
    ./build/synczero dtrain ... / push ... / ctl grow ...

An HTTP admin request carries a signature over the request that expires within a minute (a recording of it cannot be replayed or reused for another request). The trainer's and `push`'s commands to the workers carry a **lease** the key signed
(valid for ten minutes, renewed by the tool as it runs), which the workers check themselves: a stranger who can reach a worker's port still cannot overwrite its weights, and the key travels with the swarm's state, so it survives a change of leader.
Reading the swarm's state - `/status`, the dashboard, `ctl status`, `pull` - needs nothing; using the model (the API) needs a node, as the next section says.

To train or administer from another machine, copy `owner.key` there over a channel you trust. **Back it up: a lost owner key cannot be replaced** (the swarm goes on serving, but can no longer be trained, pushed to or administered; there is no key rotation yet).
`node --new --no-owner` / `cluster-init --no-owner` make an *open* swarm with no owner - anyone who can reach it may train, push to and administer it (`ctl status` says `OPEN`); only for experiments on a machine of your own.
`--owner-key-out FILE` chooses where a new swarm's key is written; `synczero owner init --out FILE` makes a key pair of its own.

### A node that may train
The swarm trains by itself on a node that holds the owner's key - the owner's own machine, which is often off. Instead of copying the key to a machine that runs around the clock, the owner can **allow that node to train**:

    ./build/synczero ctl trainer allow 6a628774      # a node, by the start of its ID as `ctl status` shows it
    ./build/synczero ctl trainer                     # who may train besides the owner's key
    ./build/synczero ctl trainer remove 6a628774     # take it back

The node then runs the swarm's trainer with **its own key** (the one it already has, `<dir>/node.key`) - and that key is good for *training only*: the workers accept its leases for the commands of a training run but never for `push` or for the corpus, and the leader accepts its signature only for the calls of a run (`/admin/train`, `/admin/training`, `/admin/maintenance`, `/admin/grow`), not for the policy, the intent, the list of trainers or anything else the owner decides. Nothing is copied: no owner key leaves the owner's machine. `tests/trainer_key_demo.sh` stops the owner's node, allows node 2, watches it train the swarm from the stored step, tries everything a trainer must not do (all refused), takes the permission back (its lease is refused at once) and checks that a model trained by the owner's node, then by the allowed node, then by the owner's node again is bit-identical to one uninterrupted run.

### Fair use: a token budget for every node
Only a node of the swarm may use the model - **you are either in the swarm or not using it at all** - and **how much follows from what the node contributes**. Everything that may be used adds up to *less* than what the swarm can do, because a part of the compute is reserved for training.
With K the tokens per second the swarm could serve if all its compute served (a token is a byte here):

    K                              the swarm's capacity
      - training reserve           25% of K: never given to requests, so the model keeps improving however busy the users are
      = C                          the serving capacity: all of it is divided among the nodes in proportion to  threads x speed x availability x ramp-up

*Speed* is what the node measured of itself when it started (a short benchmark); *availability* is the share of the recent time it was there; the *ramp-up* lets a new node's weight grow from a quarter to its full value over an hour,
so a machine that appears for a few minutes does not take a full share. A node's share is the refill rate of a **token bucket** that holds two minutes of it. A request costs the tokens it may generate (`max_tokens`) plus a quarter of a token per prompt token, reserved up front and
given back for what was not used. The share is a *guarantee*, not a wall: while the swarm is not busy a node may spend beyond its bucket (it goes into debt, which its refill pays off before it may borrow again); when the swarm is busy, a node whose bucket is empty gets **HTTP 429**
with `Retry-After` and the `x-ratelimit-rate-tokens-per-second` / `x-ratelimit-remaining-tokens` headers. The answers of a node's own requests carry those headers too.

**Who is charged** is decided by the leader from what it can verify: a request through a node's own API port is charged to that node (the node vouches for it with a short signature tied to the connection); a request with a **node token** is charged to that node
from wherever it comes (`synczero token`, valid for 30 days; it is a bearer credential, so whoever holds it spends that node's budget); a request with the owner's lease is not limited; a request straight to the leader from its own machine is the operator's (charged to the node running the leader);
anybody else - a machine that runs no node - gets `403`. A token only works while its node is running (`401` otherwise). A token that is not a synczero token (a dummy `ANTHROPIC_AUTH_TOKEN=x`) is ignored; a forged, expired or foreign-key token gets `401`. A node's identity is a key
of its own (`<dir>/node.key`, public half bound to the node's ID when it first reports in; `ctl unbind ID` releases an ID, owner only), which is what lets a request be charged to a node and to nobody else.

`ctl status` (the BUDGET section), the dashboard ("Token budgets") and `/status` show every node's rate, bucket, spending and refusals. The capacity K is *estimated* (the larger of a guess from the nodes' threads and speeds and the best throughput the swarm has been seen to serve)
until the owner sets it; the owner also sets the other knobs, which the swarm remembers:

    ./build/synczero ctl HOST:7080 budget capacity 200 train-reserve 0.25 burst 120 ramp 3600 prompt-cost 0.25      # any of them; `capacity auto` goes back to the estimate

| setting | default | meaning |
|---|---|---|
| `capacity` | auto | K: tokens per second the whole swarm could serve |
| `train-reserve` | 0.25 | the share of K kept for training |
| `burst` | 120 | seconds of its rate that a node's bucket holds |
| `ramp` | 3600 | seconds over which a new node's weight grows from a quarter to its full value |
| `prompt-cost` | 0.25 | what a prompt token costs, in generated tokens |

Besides budgets the API protects itself without needing to know who is asking: at most 512 connections at once and 64 per address (256 from this machine), a request must arrive within 15 seconds, a request body may be at most 4 MB (`413`), and at most 256 generations run at once (`429`).
`tests/fairuse_demo.sh` and `tests/privileges_demo.sh` check all of this against real swarms; the design, and what is not built yet (verifying that the work was done, audits, budgets for storage contributions, encryption, an authenticated control plane), are in [docs/DESIGN.md](docs/DESIGN.md#privileges-and-identities) and [its Fair use section](docs/DESIGN.md#fair-use).

## Monitoring
- **How big, how much, how fast** - three lines of `ctl status`: `MODEL` (parameters, layers, width, context, vocabulary, size of one copy, nodes and threads), `TOTALS` (all tokens the trainer has used since the swarm was made, and the requests and tokens served) and `RATES` (training tokens per second, inference tokens per second averaged over the last minute, the speed of the last answer). The totals are kept in the leader's replicated state (written at most every 30 s), so they survive a restart and a change of leader; a run that starts again from an earlier step counts only from the point where it was already counted. The same numbers are in `/status` as `totals`, and `availability` is there for every node.
- `synczero ctl HOST:7080 status` - one-shot text view; `... watch` refreshes every second. Shows the master (name, uptime, load), network
  totals (nodes, machines, threads, disk quota used/total, RAM quota, free space on the nodes' disks, how full the swarm is), every node
  (state, disk and RAM use against quota, RAM hit rate, sessions, CPU load, shards), the pipeline route, latency, running and recent
  requests, the owner key and the token budgets (the swarm's serving capacity, every node's rate, what it has used and been refused), and the health of every shard.
- `http://HOST:7080/ui` - the same as a browser dashboard with a prompt box. **Every node serves it**: a node opens a gateway to the swarm's current leader (on a free port that
  it remembers; `--api-port P` to choose, `--no-api` to switch it off) and listens where the node itself listens - on this machine only when the swarm is local, on the network when the node
  is reachable there. Each node's row in the dashboard links to that node's own dashboard.
- `GET http://HOST:7080/status` - everything as JSON; `synczero ctl HOST:7080 health` prints `green`, `yellow` or `red`.
  Health: green = every shard has the configured number of fresh copies; yellow = readable but degraded; red = a shard has no live copy.

## Screenshots
Taken from a real run (one master, five workers, small model); `scripts/make-screenshots.sh` makes them again.

**Serving under load** - four clients at once, about 3,000 tokens per second in total (with the token budgets of every node below the capacity bar):

![dashboard while serving](docs/screenshots/dashboard-serving.png)

**Terminal view** (`synczero ctl HOST:7080 status`):

![terminal status](docs/screenshots/terminal-status.png)

<details><summary>Distributed training in progress, and a worker that was killed</summary>

![dashboard during training](docs/screenshots/dashboard-training.png)

![dashboard after a worker died](docs/screenshots/dashboard-worker-failure.png)
</details>

## Command reference
`synczero` takes a command first. Sizes accept `K M G T` (decimal: `1G` = 10^9 bytes).

| command | purpose and options (defaults in brackets) |
|---|---|
| `cluster-init` | `--dir D` `--d 64` `--layers 4` `--heads 4` `--ctx 64` `--ff 4*d` `--replication 2` `--seed 1` `--no-owner` `--owner-key-out D/owner.key`. Writes the master's state and the swarm's owner key. The model dimensions are fixed here. `--heads` must divide `--d`. |
| `master` | `--dir D` `--host 127.0.0.1` `--port 7000` (workers) `--http 7080` (clients) `--name synczero-0` (API model name) `--batch` (continuous batching, off) |
| *(no arguments)* | a computer with nothing set up: shows the notice once (Enter, or `--yes` with no terminal), finds the swarm (local network, then the seeds: `SYNCZERO_SEEDS`, `~/.synczero/seeds.txt`, the built-in ones, `~/.synczero/peers.txt`), joins it with half of the computer, saves the settings in `~/.synczero/node.conf` and starts; it keeps looking while nobody answers and never creates a swarm. Later `synczero` alone starts the saved node |
| `setup` | the questions: where to keep the data, how much disk, memory, CPU threads, always on?, coordinator?, a place; join, give an address or create a swarm of your own; saves the answers and starts |
| `seeds [add TARGET \| remove TARGET]` | where this computer looks for the swarm (after the local network); TARGET is HOST, HOST:PORT or a `synczero://HOST:PORT/KEY` link |
| `release push PACKAGE` | `--version V` `--platform P` `--numerics CLASS` `--master HOST:PORT` - the OWNER puts a release package (`synczero-VERSION-PLATFORM.tar.gz` from the Releases page) into the swarm; the nodes install it by themselves, one at a time ([Updates](#updates); `scripts/release-push.sh VERSION` downloads and pushes) |
| `version` | the version of this build, the version of the arithmetic it computes (`portable-1`; nodes of one swarm must match; `portable-1!...` = the build fails its self-test) and what the build is made of (compiler, instruction set) |
| `leader` | print the swarm(s) announcing themselves on this network: name, term, API and control address |
| `node` (alias `worker`) | `--new` (create THE swarm if none is found - an error where one exists; with `--d 64` `--layers 4` `--heads 4` `--ctx 64` `--ff 4*d` `--replication 2` `--seed 1` `--http-port 7080` `--no-owner` `--owner-key-out DIR/owner.key`) `--master HOST[:7000]` (optional on a LAN) `--swarm NAME` `--no-master` `--always-on` (this node runs around the clock: the swarm keeps one copy of every shard - and of every chunk of the corpus - on such a node) `--location LAT,LON[,NAME]` (where this node is: shown in the status and dashboard, [Where the nodes are](#where-the-nodes-are)) `--no-autoupdate` (do not install the owner's newer releases by itself, [Updates](#updates)) `--disk 8G` (alias `--quota`) `--ram 1G` `--threads 2`; optional: `--dir ~/.synczero/worker` `--port` (0 = any free port) `--host` `--advertise` `--name LABEL` `--nice 10` `--write-budget auto` `--api-port P` `--api-host H` `--api-admin` `--no-api` `--ram-dir D` `--ram-idle 600` `--ram-policy scan\|lru` `--prefetch` `--kv-max 0.5` `--force-quota` |
| `ask "TEXT"` | continue TEXT with the swarm's model, streamed (`--chat` frames it as a conversation turn; `--max-tokens 200` `--temperature 0.8`; no TEXT: read stdin); `--node HOST:PORT` (default: the node on this machine - there is no other way in: you use the swarm by running a node); `--token T` (default `$SYNCZERO_TOKEN`: charge the request to a node's budget, from another machine) |
| `chat` | a conversation in the terminal (`/quit` `/reset` `/temp T` `/max N`); same options |
| `ctl [HOST:HTTP]` | `status` `watch` `health` (open to everybody); the owner's (signed): `replication N`, `grow ...`, `budget [capacity N\|auto] [train-reserve F] [burst S] [ramp S] [prompt-cost F]`, `unbind NODE_ID`, `train [on [OPTIONS] \| off]` (should the swarm train by itself - it does, and grows, unless told otherwise; options: `--batch --lr --seed --snapshot-every --microbatches --dp --no-grow --grow-every --grow-gain --grow-max-layers --repair-every --no-yield`; with no argument: say what it does), `trainer [allow NODE \| remove NODE]` (nodes that may train with their own key). Without an address the leader is found on the network; on a machine that keeps a node directory but with nothing awake, `status` says `HIBERNATING` (`--dir`) |
| `owner` | `show` (the owner key this machine would use and its public key) or `init [--out FILE]` (make a key pair of its own) |
| `token` | `--days 30` `--dir ~/.synczero/worker` - a bearer token for this node (made with its `node.key`): requests that carry it are charged to this node's budget |
| `push LOCAL_DIR` | `--master 127.0.0.1:7080` - deploy a locally trained model into the swarm (the owner's key) |
| `pull LOCAL_DIR` | `--master 127.0.0.1:7080` - copy the swarm's current weights into a local model directory (created if missing) |
| `backup DRIVE...` | `--corpus` `--weights-only` `--max-volume-bytes N` `--name synczero-backup` `--no-pause` `--master HOST:PORT`; `--verify DRIVE...` / `--info DRIVE...` - copy the whole model (weights and Adam state, the corpus) to drives you can unplug; goes on on the next drive when one is full (the swarm's own training is paused meanwhile) |
| `restore DRIVE...` | `--no-corpus` `--weights-only` `--no-pause` `--master HOST:PORT` - put a backup into a running swarm of the same shape (the owner's key); training goes on at the backup's step |
| `eval` | `MODEL_DIR --data FILE_OR_DIR [--windows 200] [--threads N]`: the model's bits per byte on text it has not seen (windows spread evenly over the data; a model with a tokenizer is scored over the bytes its tokens stand for) |
| `data` | `add PATH... [--chunk 4M] [--source FILE | --source-name NAME --source-license LICENSE [--source-url URL]]` (the owner's: put files or directories into the swarm as replicated chunks, and record where they came from: a directory's `.source.json` is read automatically), `list`, `sources` (where the corpus came from: dataset, revision, license, which bytes), `cat [FILE]` (read the corpus back, checking every chunk), `clear` (the owner's); `--master HOST:PORT` as for `ctl` |
| `tokenizer` | `train PATH... [--vocab 8192] [--out tokenizer.bpe] [--max-bytes 200M]` (learn a byte-pair-encoding tokenizer from text), `stats TOKENIZER PATH...` (bytes per token), `encode TOKENIZER TEXT [--file F]`, `decode TOKENIZER ID...` |
| `dtrain` | `--master 127.0.0.1:7080` `--data FILE` (default: the corpus in the swarm, see `data`) `--steps 100` `--batch 8` `--lr 3e-3` `--seed 42` `--log-every 1` `--retries 6` `--stop-after N` `--snapshot-every 100` `--no-ram` `--no-chain` `--microbatches 1` `--dp 1` `--lr-schedule cosine\|constant` `--trainer-id NAME` `--trainer-key FILE` `--grow-gain 0.01` `--repair-every 300` `--no-yield` `--rescan 60` `--reattach 300` `--grow` `--grow-max-layers N` `--grow-every 500` `--grow-free 0.35`; `--steps 0` = a standing run with no end (SIGTERM stops it cleanly); `--data` may be a directory - train across the swarm; run again to resume |
| `init DIR` | local model: `--nodes 1` `--d 64` `--layers 4` `--heads 4` `--ctx 64` `--ff 4*d` `--seed 1` `--quota` |
| `train DIR` | `--data FILE` `--steps 500` `--batch 8` `--lr 3e-3` `--seed 42` `--log-every 25` `--threads N` `--dp-groups 1` `--ckpt DIR` `--ckpt-every 200` `--val-every N` `--val-windows 64` `--prompt "The "` `--mmap-weights` `--stop-after N` (resumable, RAM-resident weights, see Training) |
| `grow SRC NEW` | `--add-layers N` `--at POS` `--ff NEW_FF` `--widen K` `--experts N [--topk K]` `--ckpt DIR` `--out-ckpt DIR` `--seed 1` - a bigger model that computes the same function (see Growing a model) |
| `join [ADDRESS]` / `helper [ADDRESS]` | add this computer to the swarm without questions (`join`: saved, `synczero` alone starts it again) or for a while (`helper`: nothing saved); `--threads N` `--ram SIZE` `--disk SIZE` `--can-lead` |
| `ctl ... replication` | `N` (the fixed factor) `auto [MAX]` (every node that can hold the model keeps a copy, up to MAX nodes) `fixed` |
| `ctl ... grow` | `--add-layers N` `--ff NEW_FF` `--widen K` `--experts N [--topk K]` `--seed 1` - grow the running swarm (see Growing a model); `ctl experts` shows the load of the experts |
| `sample DIR` | `--prompt "The "` `--n 200` `--temp 0.8` |
| `serve DIR` | serve a local model with the same API: `--host 127.0.0.1` `--port 8080` `--name synczero-0` |
| `status DIR` | show a local model directory |
| `sum DIR` / `diff A B` | fingerprint of a model's weights / element-by-element comparison of two models |
| `crypto ...` | developer tool: `pub`, `sign`, `verify`, `sha512` - exposes the built-in SHA-512 and Ed25519 so `tests/crypto_demo.sh` can check them against Python |

Options every command accepts: `--owner-key FILE` (the owner's private key for commands that change the swarm: `dtrain`, `push`, `ctl replication|grow|budget|unbind`; default `$SYNCZERO_OWNER_KEY`, then `~/.synczero/owner.key`, then `~/.synczero/worker/owner.key`).
Environment variables: `SYNCZERO_OWNER_KEY` (as above), `SYNCZERO_TOKEN` (a node token for `ask` / `chat`), `SYNCZERO_BEACON=off` (no LAN announcement), `SYNCZERO_BEACON_PORT=N` (another announcement port, so swarms do not mix),
`SYNCZERO_BENCH_GFLOPS=N` (use this speed instead of the start-up benchmark - for simulations; it sets a node's share of the budget).

## Quotas
Every worker has two budgets, plus a guard for its flash storage. The budgets are: **disk** (`--disk`, the shard files it stores) and **RAM** (`--ram`, resident weights plus KV caches;
split dynamically - KV may use at most `--kv-max` of it). The defaults (8 GB disk, 1 GB RAM) are deliberately small *caps*: a bigger value
is clamped to the cap with a warning unless you add `--force-quota`. A worker never stores or caches more than its quotas; the master
only places shards where they fit. The model needs `size x replication` bytes of total quota, shared across the workers.

**What the model costs.** Weights are stored as raw binary float32: 4 bytes per parameter, and nothing is gained by compressing them (trained weights are noise to a lossless coder: 92% at best, run-length encoding makes them bigger). A node keeps one copy of each of its
shards and the swarm keeps R of each. **Training** also keeps Adam's two moments on every replica, so a replica is 3x the weights on disk and, with the working state in RAM, 3x in `/dev/shm` (6x for the moment an update is staged), and while a run goes on the newest snapshot sets bring the disk to about 7x; when
the run ends 3x stays, and the node gives its process memory back after ten seconds. Size `--disk` for 7x and `--ram` for about 10x the weights of the shards a training node holds (serving alone needs 1x). More in [docs/DESIGN.md](docs/DESIGN.md#space-what-is-stored-what-it-costs-what-could-be-saved).

**Write budget** (`--write-budget SIZE|auto|0`, default auto): training can write a lot, and flash storage wears out. Every worker counts the bytes it writes
to its data directory over a rolling 24 hours (kept across restarts) and refuses *deferrable* writes - the periodic training snapshots - once the budget is
used up; the trainer then snapshots less often (up to 8x) and relaxes again afterwards, and the result does not change. *Essential* writes (repairing a
replica, the final snapshot, restoring after a reboot, growth) always happen and are counted, because losing data to save wear is the worse trade. `auto`
looks at the media type of the data directory (`/sys/dev/block/.../queue/rotational`): 50 GB per day on an SSD or when unknown, 500 GB on a hard disk; `0`
means unlimited. `ctl status` shows `WRITES 24h/budget` per worker (`tests/budget_demo.sh`).

## The API port of a node
The leader can move to another machine, so its API address can change. That is why **every node** opens an API port of its own that follows the leader: it forwards every connection to the current leader,
streaming included, and a new connection after a failover simply reaches the new leader - so a client (Claude Code with `ANTHROPIC_BASE_URL=http://127.0.0.1:PORT`, the SDKs, `curl`) keeps one address while leaders come and go.
The port is the one the node prints (`API gateway on http://...`) and remembers in `<dir>/api.port`; `--api-port 8080` picks it, `--api-host 0.0.0.0` makes it reachable from other machines, `--api-admin` lets `/admin/` through (it is refused by default),
`--no-api` turns it off. **It is the only way to use the model** (apart from the leader's own address on the machine that runs the leader): there is no separate gateway program and no access for machines that run no node.
The port vouches for a request that comes from the machine it runs on - the node's operator - as that node's, and says where every other request really came from (it drops what a client claims about itself, and reads the whole request head before it does);
a request from another machine is served only if it carries a token of a node that is running. Admin requests need the owner's signature wherever they come from. The API port speaks plain HTTP (what the nodes say to each other between machines is encrypted, this is not); see [Security](#security).

## Releases
A **release** is a version of the program that people can download. On GitHub it is a git tag with files attached, and the files are made by a workflow (`.github/workflows/release.yml`), so making one is two commands:

    git tag v0.1.0 && git push origin v0.1.0

GitHub then builds the program (in an old-glibc container, so that it runs on every Linux of 2018 and later), runs the unit tests, packs `synczero-v0.1.0-linux-x86_64.tar.gz` (the launcher `synczero`, the three builds in `libexec/`, `START-HERE.txt`, this README, the design, the demo model) with its SHA-256 and puts both on a **draft** release (Releases page, "Publish release"). "Actions" - "release" - "Run workflow" builds the packages without making a release. `scripts/package-release.sh VERSION PLATFORM` does the same on your own machine (a 7 MB package; it needs only glibc 2.25 or later) - and trains a small model with every build the machine can run, refusing to package if the weights differ. `synczero` in the package is a small launcher that starts the build that suits the CPU (`SYNCZERO_BUILD=avx512|avx2|baseline ./synczero ...` picks one by hand, to compare speeds; `./synczero version` says which one runs).
**Who can download it**: the repository is public, so a *published* release is downloadable by everybody (a draft is visible to the maintainers only until "Publish release"). The workflow has not been run on GitHub yet: the first tag will show whether the old-glibc container builds as it does here.

| platform | state |
|---|---|
| Linux x86-64, any CPU: AVX-512 (Intel 2017 / AMD 2022 and later), AVX2 + FMA (Intel 2013 / AMD 2015 and later) and any older one (slow), chosen by a launcher | **built** and tested locally, with clang 20 and with GCC 14; the workflow has not run on GitHub yet |
| macOS (Apple silicon and Intel) | a port (smaller than Windows; list in [docs/DESIGN.md](docs/DESIGN.md#releases-and-portable-numerics)); the workflow has a manual job to try it |
| Windows 10 and 11, x86-64 | **built and tested on GitHub's Windows runner** (clang, statically linked, no DLLs): `synczero.exe` is ONE file that holds the three builds and runs the one that suits the CPU; it trains exactly the weights Linux trains (checked on every push); one node and short runs work; **experimental** for several nodes (see [Windows](#windows)) |
| Linux arm64 (Raspberry Pi, Graviton) | the same code, vectorized by the compiler for NEON; **never built or run** (there is no ARM machine here): the workflow has a manual job, and the startup self-test says whether it computes the reference arithmetic |

What a download is not yet, for someone who is not technical: a double-click program (it is a command line with explicit quotas: a first-run page that asks "how much disk, memory and CPU do you give?" is on the roadmap), something that joins across the internet (no NAT traversal: a node behind a home router cannot take part), signed (macOS and Windows will warn), or auto-updating (a swarm is bound to one version of the arithmetic, `synczero version` says which, and the leader refuses a node of another).

### Windows
`synczero-VERSION-windows-x86_64.zip` holds **one executable**, `synczero.exe`, and the usual README, design and demo model. Unpack it anywhere, open a terminal (Windows Terminal, PowerShell or cmd) in that folder and run `.\synczero.exe` with no arguments: it asks what this computer may give, starts a node, and next time starts it again without asking. `.\synczero.exe ask "The swarm "`, `ctl status`, `data add`, `backup` and every other command are the same as on Linux.
- **One file.** `synczero.exe` contains three builds of the program (AVX-512, AVX2 + FMA, any x86-64) and starts the one that suits the CPU: the first time it unpacks that one into `%LOCALAPPDATA%\synczero\bin` and runs it with your arguments, console and exit code (`SYNCZERO_BUILD=avx512|avx2|baseline` picks one by hand). The builds are static: nothing to install, no DLLs, no Visual C++ runtime.
- **The same model as on Linux.** The arithmetic is defined bit for bit (src/fmath.hpp), so a Windows node and a Linux node compute the same weights and take part in one swarm as equals. The build of every release checks it: all three builds train the weights the Linux reference trains (`788b776f9048268f` for the check run), and `synczero version` says `arithmetic: portable-1` like on Linux.
- **What is different.** The RAM-resident training state (the write-endurance mode of [the organism](#the-model-that-trains-by-itself-sleeps-and-wakes)) needs a RAM disk on Windows: without `--ram-dir` the working state of training stays in ordinary files. Automatic [updates](#updates) work as on Linux: the node renames its running `synczero.exe` to `synczero.exe.old` (Windows allows that), puts the new one in place and starts again with the same arguments (the release is a zip; `tar.exe` of Windows 10 and later unpacks it). The package is unsigned, so SmartScreen may warn about an unknown publisher; the first time a node listens on the network the firewall may ask (a node listens on this computer only unless you say `--host 0.0.0.0`). Load average, which disk is an SSD, and `/proc` information are not available and are shown as unknown.
- **What was wrong, and is fixed.** The first Windows runs with two nodes stalled, and the cause was one line: the socket timeout was given to Windows in the form Linux wants (seconds and microseconds) and Windows reads the same bytes as milliseconds, so every timeout was a thousandth of what was meant (10 s became 10 ms) and every request that took longer than that failed and was retried. That is fixed (`tests/test_httpwait.cpp` is the test: a server that answers after two seconds). Two more differences are handled: Windows cannot replace or remove a file that is open or mapped (a retrying rename, and the shard cache lets go of its mappings first), and a flush can be slow on some disks (`SYNCZERO_LAZY_FLUSH=1` flushes in the background instead of before the file is put in place; the default is the same as on Linux).
- **Still different from Linux.** The RAM-resident training state needs a RAM disk on Windows (`--ram-dir`), a new connection costs more time on Windows loopback than on Linux (about 5 ms). It is still the newest port: use Linux for a long run until it has had more hours.
- **How it is tested.** `.github/workflows/windows.yml` builds with clang in MSYS2 on a Windows runner at every push: 12 unit-test programs (arithmetic, kernels, model, growth, crypto, the secure channel with its 258 checks, backup, data, budget, tokenizer, network security), then `synczero.exe` itself - a training run whose weights must equal Linux's, a node that reaches green health, `ctl status`, `ask` - and the packaging. What has not been tried: two Windows computers in one swarm, long runs, and the demo scripts of `tests/` (they are bash scripts for Linux).

### Portable numerics
**Any Linux machine can be a node, and machines of different kinds can be nodes of the same swarm.** For that every machine has to compute the same bits - otherwise the replicas of a shard drift apart and a model trained on two machines differs from the one trained on one. That is not what a compiler gives by itself: measured on the same source and the same 60 training steps, an AVX-512 build, an AVX2 build, an SSE build, the same build with its vector kernels off and a GCC build ended in five different models. So the arithmetic is *defined*, in `src/fmath.hpp`: a result may depend on IEEE-754 `+ - * / sqrt` and the fused multiply-add (each correctly rounded) and on nothing else - no libm (`exp`, `log`, `tanh`, `cos` are written out), no `-ffast-math`, no `std::normal_distribution` or `std::hash`, and every sum has one written order (16 lanes added by a fixed tree). A machine without an FMA instruction computes it in software: slower, the same bits. The vector kernels (AVX-512) are the same computation in registers, and the tests prove it:

| | |
|---|---|
| `build/test_fmath` | the functions against libm in double; the software fma against the hardware one (21 million cases); **the AVX-512 kernels against the scalar definitions, bit for bit, over 8 million inputs each**; a fingerprint of a sweep through every function |
| `tests/portable_demo.sh` | **seven builds of the whole program - AVX-512, vector kernels off, AVX2 + FMA, SSE4.2 without FMA, plain x86-64, and GCC 14 twice - train the same model on the same text and end in IDENTICAL weights, and sample identical text** (three model shapes) |

At start every node runs a 20 ms self-test (function values, two small models trained and sampled) and compares its hash with the reference's: `synczero version` prints `arithmetic: portable-1` for a build that passes and `portable-1!<hash>` for one that does not (made with `-ffp-contract=fast`, say), and such a build refuses to start a node. Speed differs, bits do not: on the same Xeon, training d = 256 / 4 layers: AVX-512 8,900 tokens/s, AVX2 + FMA 6,400, a CPU without FMA 120. Details, and what is not covered (big-endian, musl, 32-bit, and arm64 which has never been run): [docs/DESIGN.md](docs/DESIGN.md#releases-and-portable-numerics).

## Updates
Nodes run the release **the owner has put into the swarm**, and install a newer one by themselves. Nothing is fetched from GitHub by a node (it has no TLS, and a hijacked account must not be able to run code on every volunteer's computer): the owner takes a release from the Releases page and puts it into the swarm with the owner key, and the nodes check *that* signature.

    scripts/release-push.sh v0.1.1               # downloads synczero-v0.1.1-linux-x86_64.tar.gz from GitHub, checks its SHA-256, and runs:
    synczero release push synczero-v0.1.1-linux-x86_64.tar.gz      # (the same with a package you have: signs it with your owner key, puts it into the swarm)
    synczero ctl status                          #   UPDATE  release v0.1.1 (linux-x86_64, arithmetic portable-1) is in the swarm: 3 of 4 nodes run it | still on an older one: 1f3a9c02

What happens: the leader keeps the signed manifest (version, platform, arithmetic class, size, SHA-512 of the package) in the replicated state and the package in its state directory; every node learns of it with its next heartbeat, fetches the package from the leader over the secure channel, and checks the signature against the owner key it **pinned** the first time it saw one (`<dir>/owner.pin`: a node that wins an election cannot present another owner and push code) and the hash. Then, **one node at a time, and the node that hosts the leader last**, a node unpacks the package next to its installed folder, checks that the new program starts and computes the same arithmetic, swaps the folders (the old one stays as `<folder>.old`), stops what it runs - the trainer ends with its final snapshot - and starts itself again from the new program. The swarm is yellow for a moment, trains on by itself afterwards, and elects a new leader if the old one's node restarted.
- Only a **release install** updates itself (a folder with `synczero`, `libexec/` and `START-HERE.txt`, as in the release package); a build in a source tree never does. `--no-autoupdate` (or `SYNCZERO_AUTOUPDATE=off`) opts a node out; it is not waited for.
- A release that **changes the arithmetic class** (`portable-1` to `portable-2`) is put into the swarm but **not** installed by itself: a swarm computes with one class (the leader refuses nodes of another), so that is the owner's decision. `ctl status` says so.
- Versions are compared by their numbers (`v0.1.10` is newer than `v0.1.9`); a node never goes back. Packages are for one platform; a node of another platform ignores them.
- `tests/update_demo.sh` (three nodes in three release folders: one at a time, the leader's node last, the opted-out node untouched, a release signed by another key refused, another arithmetic class held back) and `build/test_update` (versions, the signed manifest, tampering, install and swap).

## Updates and the formats on disk
An update spreads **in waves, and a node only after the nodes before it have proved themselves**: a node that has installed a release runs it on probation (it must hear the leader steadily), tells the leader so, and the leader waits for its confirmation - or its rollback, which stops the rollout - before it lets more nodes in. The first node goes alone; every confirmed node lets one more in, so the waves double (1, 1, 2, 4, 8, ...), capped at a share of the swarm (`SYNCZERO_UPDATE_WAVE_FRAC`, default 0.10); the always-on nodes go first (a bad release shows up there, not on a volunteer's laptop) and the leader's own node last. tests/test_waves.cpp.

Programs of different releases meet when nodes update one at a time, so every format carries its version: the leader's state (`format N` as its first line), a node's data directory (a `FORMAT` file) and the heartbeat (`proto N`); `synczero version` lists them. A program that finds a **newer** format than it reads does not touch it: a node stops with a message (exit code 3), a leader does not lead it, and an update to a release that cannot read the data on the machine is refused. An **older** format is migrated by the newer program after the files it changes have been copied; if that release is rolled back, the copies are put back first. See `docs/DESIGN.md`, "Format versions and upgrades".

## Joining over the internet, also from behind a home router
A computer at home cannot be reached from outside: nobody can open a connection *to* it. So a node there keeps **one connection out** to a node that can be reached - the **relay** - and everything for it comes through that node. The conversation is encrypted from end to end (the secure channel runs *through* the relay, and the caller checks that the key at the other end is the one in the node's address), so the relay can neither read nor change it; it only copies bytes. Any node can be a relay.

**The first node** (the seed, on a machine with a public address; the router forwards three TCP ports to it):
```
synczero node --new --always-on --force-quota --threads 8 --advertise seed.example.org --port 7100 --control-port 7000 --http-port 7080 --d 384 --layers 8 --heads 6 --ff 1536 --ctx 256
```
`--advertise` is the address everybody else is told (a name or a public IP; without it the node tells the address of its network card, which is private). The ports: **7100** the node itself (and the relay), **7000** the leader's control port, **7080** the API and the files nodes fetch (updates, the tokenizer). `--new` creates the swarm, so give it the model's shape.

**A join link.** On the seed, `synczero link --host seed.example.org --port 7100` prints `synczero://seed.example.org:7100/<the seed's key>`. Give that link to whoever should join: their node checks that the node it reaches has exactly that key (a secure handshake proves it), so a wrong address, a hijacked name or a man in the middle gets nothing.

**Every other node** needs no open port and no router setting:
```
synczero node --join synczero://seed.example.org:7100/<key> --force-quota --disk 100G --ram 8G --threads 4
```
(or just `synczero`: the setup asks for the address and whether it is a node on the internet). `--join` asks the node at that address who leads, then takes part through it. Such a node never becomes the leader and is known by an address `r!HOST!PORT!KEY`; `--direct` joins without a relay (for a computer that can be reached). Everything between nodes is encrypted, only the owner's key can change the swarm, and fair use limits what a node may use.

What this is **not** yet: (1) the seed carries the traffic of everyone behind a router - fast enough for a handful of nodes, a swarm of hundreds needs several relays and direct connections where they are possible (UPnP and hole punching are not built); (2) a plain `--join HOST:PORT` without the key trusts whoever answers there - use the link; (3) nothing checks that a stranger's node computes the right numbers: until the audits of fair use version 2 exist, let in only computers you trust.

## How far has the model come? (probes)
The model is a plain text-continuation model, and nothing in it is special for questions: a chat is text in the shape `User: ...\nAssistant:`, and a question can follow earlier text that sets the stage. Whether it *answers* is something it learns from reading a great deal. To follow that as a number, `synczero probe FILE.jsonl` takes prompts, continues each one as plain text (greedy, through the raw completion endpoint), and counts a probe as hit when the continuation contains one of the expected words:
```
{"prompt": "The capital of France is", "expect": ["Paris"], "max_tokens": 16, "kind": "fact"}
{"prompt": "User: What is 2 + 2?\nAssistant:", "expect": ["4", "four"], "max_tokens": 24, "kind": "chat"}
```
`data/probes/general.jsonl` has 44 probes (facts, simple language, the chat shape, questions after a context, and three story openings that are only shown). `synczero probe data/probes/general.jsonl --log progress.jsonl` prints the hits per kind and appends a line to the log; `scripts/organism.sh probe` and its monitor do the same for the organism. The held-out score (`scripts/organism.sh eval`, bits per byte) is the other number: how well the model predicts text it has not seen.

## Towards a general model: the recipe
Nothing here is special for questions: a general model is a text-continuation model that has read a very great deal, and what it can answer follows from that. The pieces exist; the order is:
1. **A tokenizer for general text** (the vocabulary is fixed when the swarm is created, so do this first): fetch about 150 MB each of Wikipedia and FineWeb-Edu (`scripts/hf_fetch.py wikimedia/wikipedia --file 20231101.en/train-00000-of-00041.parquet --max-bytes 150M --out tok/wiki`, the same for `HuggingFaceFW/fineweb-edu --file sample/10BT/000_00000.parquet`), mix them (`scripts/mix_text.py --out tok/mix.txt tok/wiki:150M tok/web:150M`) and learn 32,768 symbols: `synczero tokenizer train tok --vocab 32768 --out general.bpe`.
2. **The shape at creation** (since v0.7 the width can grow too, `ctl grow --widen`; so can the experts): for about 135 million parameters `--arch llama --d 768 --layers 12 --heads 12 --kv-heads 4 --ff 2048 --ctx 512` (rotary positions, SwiGLU, grouped-query attention; see "The block architecture"), with `--tokenizer general.bpe`. A smaller start (`--d 384 --layers 8`) works the same way and grows in depth by itself (`--grow`) when more training stops helping.
3. **Start the seed** on the machine with the room (see "Joining over the internet"), `--new --always-on`, and let others join as they can.
4. **Feed it**: `scripts/corpus_feed.py` (Wikipedia 1 : FineWeb-Edu 3), in the background, for as long as there is room. Conversations, if you want any, are just another text source in the `User: ... Assistant: ...` shape.
5. **Train**: a standing run, `synczero ctl train on --batch 64 --lr 6e-4 --grow` (it picks up the corpus as it grows; more nodes make it faster, a GPU later much faster).
6. **Watch**: `synczero probe data/probes/general.jsonl` and `scripts/organism.sh eval` (bits per byte on held-out text) - two numbers that should move as the weeks pass.

## Feeding the swarm with Wikipedia and FineWeb-Edu
A model that answers questions has to read a great deal first. `scripts/corpus_feed.py` puts text from Hugging Face into the swarm **piece by piece, for as long as there is room**: English Wikipedia (about 20 GB of text; articles start with their title) and FineWeb-Edu (about 5 TB), interleaved 1 : 3 by default. It reads the parquet files over HTTP Range requests (only the row groups it needs, 256 MB of text at a time), hands each piece to `synczero data add` (replicated, with the license and revision recorded: `synczero data sources`), deletes it and writes down how far it got in `~/.synczero/feed.json`.
```
scripts/corpus_feed.py --dry-run               # what there is, how big, which license; fetches nothing
scripts/corpus_feed.py                         # feed for ever; Ctrl+C stops it, running it again goes on where it stopped
scripts/corpus_feed.py --max-corpus 200G --ratio wikipedia=1,fineweb-edu=2
```
When the swarm has no room it **waits** (`--wait`, default 10 minutes) and goes on when nodes or disk have been added; `--once` exits with code 2 instead. A standing run (`synczero dtrain --steps 0`) picks up new corpus files by itself, so training sees the mix grow. It runs on the owner's machine (the owner's key, `pip install pyarrow`). Wikipedia's license is CC BY-SA / GFDL (share-alike: its terms may reach a model made from it), FineWeb-Edu's is ODC-By.

## Audits: finding a node that computes wrongly
The swarm computes bit for bit the same on every machine, so two honest holders of a shard answer the same input with the same bits. The leader compares: every two minutes it sends all holders of one shard an input from a fixed formula and compares the answers. A node that differs from a trusted node (an always-on node, or one that holds the owner's key) or from a clear majority is **distrusted**: nothing is placed on it and no request uses it; `ctl status` has an `AUDIT` line, and the owner can undo it with `ctl forgive NODE`. Keep the seed (always-on) among the holders of every shard: with two untrusted holders a disagreement is only reported. Details and limits: `docs/DESIGN.md`, "Fair use, version 2: audits".

## Running as a service
`synczero service install` makes the node of this machine (the one `synczero` set up) start by itself and come back after a crash: on Linux a systemd *user* unit (`~/.config/systemd/user/synczero.service`; add `sudo loginctl enable-linger $USER` to start at boot without logging in), on Windows a scheduled task that runs at logon. `synczero service status` and `synczero service uninstall` do what they say; `synczero service run` is the supervisor itself (it starts the node, passes a stop signal on, and starts it again 10 s after a crash, doubling up to 5 minutes; log in `~/.synczero/service.log`) for a terminal or cron. The service runs the installed program, so an [update](#updates) replaces what it runs.

### Logs, and what else must not grow
A node that runs for weeks keeps its files bounded: `service.log` (everything the node prints under `synczero service`) and the trainer's `<node dir>/trainer.log` are rotated when they pass `SYNCZERO_LOG_MAX` (default 64M): the file is copied to `NAME.1` (older ones move on to `.2`, `.3`, the oldest goes; `SYNCZERO_LOG_KEEP`, default 3) and truncated in place, since the program that writes it holds it open (a few lines written at that very moment are lost). So a log takes at most 4 x 64 MB. Of the staged update packages (`<node dir>/update/`) the newest two stay; on Windows the newest three unpacked builds. A node you start yourself writes to your terminal: redirect it to a file and run `synczero logrotate FILE...` from cron (or the organism script's monitor, which does it for its own logs), or use `service install` (systemd's journal rotates by itself).

### The block architecture
`--arch classic` (the default: learned positions, GELU) or `--arch llama` (rotary positions, SwiGLU, as in today's open models) when a swarm is created, e.g. `synczero node --new --arch llama --d 768 --layers 12 --heads 12 --ff 2048 ...` (SwiGLU has three MLP matrices, so `--ff` about 2/3 of the classic 4 x d gives the same size). `--kv-heads N` (llama only, N divides `--heads`) turns on grouped-query attention: fewer key/value heads, which makes the per-session KV cache `N / heads` of its size (`--heads 12 --kv-heads 4`: a third) at almost no loss in quality. It is fixed for the life of the swarm; `ctl status` shows `llama blocks` in the MODEL line. A swarm of this kind is stored in state format 2: older releases refuse to touch it (see "Updates and formats").

`--experts N [--topk K]` (v0.7, any architecture) makes every block's MLP a **mixture of experts**: N parallel MLPs, each token uses the best K (default 2) chosen by a small router; `--expert-group G` additionally puts G experts into each shard of their own (`l3g0`, `l3g1`, ...), which the master places on any node. A swarm that is already running grows into experts with `synczero ctl grow --experts N` (see Growing a model).

### Watching a swarm from outside: /metrics
`GET http://LEADER:HTTP_PORT/metrics` (the same address as `/status` and `/ui`) answers in the Prometheus text format: health (0 green, 1 yellow, 2 red), nodes alive, disk and memory quota and use, the model's size and parameters, the corpus (bytes, pieces, fewest copies, pieces being copied or lost), the training step and loss, the counters `synczero_trained_tokens_total`, `synczero_served_new_tokens_total`, `synczero_requests_total` and the audits, the serving version and whether it is int8, and per node `synczero_node_up` and `synczero_node_availability`. A Prometheus job needs only `static_configs: [{targets: ['seed.example.org:7080']}]` (its `metrics_path` is `/metrics` by default). Nothing in it changes what the swarm does.

### The router: UPnP and NAT-PMP (on by default)
A node that is meant to be reached from outside - started with `--advertise`, `--relay` or `--join` (or `--upnp`) - first asks the home router to forward its port (UPnP, then NAT-PMP). If the router agrees, the node is reached directly at the router's address (and a `--join` node needs no relay); if not, it goes on as before and says why in its log (`the router was not asked to forward port ...`). The mapping is renewed while the node runs and removed when it stops. `--no-upnp` (or `SYNCZERO_NO_UPNP=1`) turns it off; a node whose advertised address or relay is on this machine never touches a router. What comes through the port is the node's own protocol: authenticated and encrypted end to end, the peer's key pinned. `build/test_upnp` runs the whole exchange against fake gateways.

### Cooling the corpus by itself
When the corpus fills the disks, the leader moves the oldest text into erasure groups (`data cool`, above) on its own: once the corpus uses more than 60% of the swarm's disk quota (`SYNCZERO_COOL_ABOVE`), at most four groups a minute are made, the newest 20% of the chunks are left alone, and the group size follows the number of live nodes (14 nodes or more: 10 + 4, 8: 6 + 2, 6: 4 + 2; fewer: none). Reading for training does not change: the data chunks stay where they are. Not while an always-on node holds a copy of every chunk (the seed does, so that it can wake the swarm alone): coding the rest would save nothing, and the leader says so once an hour. `synczero ctl cool off|on` stops and starts it; `ctl status` shows the erasure groups. tests/test_cooling.cpp.

### Several relays, and hole punching (opt-in)
`--relay HOST:PORT,HOST:PORT` registers a node with several relays and tells the swarm its address through the first that works; when that relay stops answering, the address becomes the next one's within seconds (`tests/relay_failover_demo.sh`). `--punch` (`SYNCZERO_PUNCH=1`) lets two nodes that are both behind routers try for a DIRECT connection instead of going through the relay: the relay only tells each the other's address, then both listen on and connect from the same local port at the same moment (TCP simultaneous open), which most home routers let through. If it does not come up within 2.5 s the relay carries the connection as before and the failure is remembered for ten minutes. It is tested on one machine (`build/test_punch`: no stream through the relay, the key at the other end checked, the fallback) and has **not been tried through real routers**: that is why it is off by default.

### Islands: training over slow links (EXPERIMENTAL)
The swarm trains by pipeline parallelism, which needs fast links between its nodes. **Islands** are for the opposite case: a machine (or a group of nodes on one fast link) that holds the whole model trains it by itself for H steps (default 25) and sends only the CHANGE of its weights - 25 to 100 times less traffic, int8-compressed by default (`--f32` for raw). A coordinator on the owner's machine applies each arrival to the shared weights as it comes (Nesterov momentum; a late arrival counts less, 1/(1 + staleness)^0.5) and publishes the model back into the swarm:

    synczero islands serve --master HOST:PORT --islands 4 --allow KEY1,KEY2 --publish-every 20      # the owner: pulls the swarm's model, prints the coordinator key
    synczero island --coordinator HOST:7200 --coordinator-key KEY --data TEXT --local-steps 25      # each island: prints ITS key (the owner adds it with --allow), trains, pushes, pulls, repeats

An island needs the text to train on (`--data`, a file or folder) and works for byte-level and tokenizer models. Everything between them runs over the secure channel: the coordinator speaks with the owner's key (islands pin it with `--coordinator-key`), and nobody pushes unless their key is allowed (`--allow`, or `--allow-any` on a network you trust). Every arrival is logged (`<dir>/islands.log`) and can be kept (`--keep-deltas DIR`). Publishing takes the model out of service for a moment, so it is periodic (`--publish-every`, in arrivals) and at the end. What it costs: at the same number of training tokens the loss is somewhat worse than synchronous training (about 0.2 nats per byte on the small test model, less with longer training; docs/DESIGN.md, "Islands") - in return the training runs where synchronous training cannot. **Experimental**: tested on one machine (`build/test_islands`, `tests/islands_demo.sh`), not over a real wide-area link, and the outer step runs at the coordinator, not yet at the shard holders.

**The outer step where the shards live (v0.8).** Without anything extra the coordinator keeps the whole model and its momentum in memory and republishes the model now and then (out of service for a moment). With `--at-holders` it keeps no model at all: `synczero islands serve --at-holders --master HOST:PORT --islands 4 --publish-every 10` queues the arrivals and runs the swarm's trainer in a mode where every step is an arrival - the shard holders apply their slice of the pseudo-gradient (Nesterov momentum next to the optimizer state, replicas doing the same step) and commit it like a training step, so the model stays in service, the work is spread over the nodes that hold the shards, and the usual repair of a torn commit and recovery after a change of leader apply. Islands pull the model the swarm serves (its last snapshot, every `--publish-every` arrivals), and the staleness of an arrival is counted from that step. `--max-stale N` refuses an arrival that started more than N outer steps ago (the island pulls again); `--keep-deltas DIR` keeps every applied arrival, and `synczero islands replay --model START_DIR --deltas DIR --out DIR` applies them to the model the run started from: the same weights, bit for bit (`tests/islands_holders_demo.sh`).

### Serving in int8
Training runs in float32, but answers can come from an **int8 copy** of the model: every node quantizes its shards in the background (the matrices become bytes with a scale per column; a block takes about a third of its float size), and when every shard has a copy of a version the leader serves from them (`ctl status` says `serving: int8 weights of version N`). Decoding is bound by memory bandwidth, so the matrix products of an answer are 3 to 5 times faster (measured: `build/bench_int8`), and the serving copies take a quarter of the RAM. Answers lag the newest weights by the few seconds the quantizing takes. `synczero ctl serve int8 off` serves in float32 again (`on` is the default); `synczero eval DIR --data FILE --compare-int8` measures what the quantizing costs in quality (bits per byte, float32 against int8, side by side; `--int8` alone evaluates the int8 model); `SYNCZERO_NO_INT8=1` stops a node from making copies. Two nodes with the same int8 copy compute the same bits, like everywhere else.

### ARM: Raspberry Pi and phones
The release has a `synczero-vX.Y.Z-linux-arm64.tar.gz`: ONE completely static program (built with musl on Alpine, so it needs no libc of the machine), for any 64-bit ARM Linux - a Raspberry Pi 3, 4, 5 or Zero 2 W with a 64-bit OS (the old 32-bit models and 32-bit systems are out) - and for Android in a terminal (Termux, `termux-chroot` or `proot` gives it the `/etc/resolv.conf` it expects: without it use addresses instead of host names). It runs the same node as everywhere else and computes the same bits: the package script refuses to build it unless the self-test says `arithmetic: portable-N` and a short training run gives the same weights as the x86-64 builds (see the line `this build trains weights ...`). There are no hand-tuned ARM kernels yet, so it is slower than the x86-64 build with AVX-512 by a good factor; a Pi is a good always-on node, not a fast one (its write-endurance budget is on by default: `--disk` on an SD card is best kept small). Not covered: an Android app (it would need a foreground service, signing, and the Play Store's rules on downloading code) and iOS (apps are suspended in the background): phones can already ask the swarm questions through its web page (`/ui`).

## Where the nodes are
A node can say where it is: `synczero node --location Berlin` (one of about 90 large cities, from a table in the program: nothing is looked up or sent anywhere) or `--location 52.5,13.4,Berlin` (degrees and an optional name); `synczero` with no arguments asks for it ("Place", empty = say nothing). The coordinates are rounded to 0.1 degree, about 11 km, so nobody gives away more than a city. Nothing is looked up from the address and nothing is required. `ctl status` shows `PLACES  2 of 3 nodes say where they are: Berlin, Oslo`, the dashboard has a *where* column (and a *release* column), `/status` has `place`, `lat`, `lon` for each node. A declared place can be wrong or missing, so routing does not rely on it: **the nodes measure how far apart they are.** Every node asks one peer `PING` each second (round robin) and reports how long a request took, smoothed, with its heartbeat; `ctl status` shows `LATENCY round trip between nodes, 6 pairs measured: median 0.32 ms, slowest 40.48 ms (a -> b)`, `/status` has `rtt_ms` for each node, and **the route is the cheapest there is**: the shards are cut into runs and each run is given to a node that holds it so that the sum of the round trips - from the leader's node through the chosen nodes and back - plus a small price for each hop and for the nodes' load is the smallest (`src/route.hpp`, exact, by dynamic programming: 3,000 nodes and 60 shards take about 170 ms; a pair of nodes nobody has measured counts as the largest round trip known, so an unmeasured detour never beats a measured path; with nothing measured, fewer hops win, as before). The dashboard has a **map**: the nodes on a world outline (Natural Earth, public domain) at the places they declared, a line between nodes that measured each other (green under 20 ms, amber under 100 ms, red above), and the route of a request dashed; nodes that did not say where they are are listed under the map. `tests/latency_demo.sh` (a test switch makes one node answer 40 ms late: the leader shows it, the pipeline avoids it).

## Tests
`build/test_basic`, `build/test_model`, `build/test_kernels`, `build/test_growth`, `build/test_crypto`, `build/test_budget`, `build/test_data` and `build/test_backup` are unit tests (and `build/test_secure`, `build/test_netsec` for the secure channel, below) (GEMM, GELU, attention backward, gradients, KV cache, batching,
UTF-8; the kernel tests also check that results do not depend on the number of threads; SHA-512 and Ed25519 against the FIPS / RFC 8032 vectors; the fair-use arithmetic: budgets follow contribution and add up to less than the serving capacity,
buckets guarantee a share, borrow while idle and refund; a window cut out of a corpus held in chunks of any size is exactly the corpus' bytes, also across chunk boundaries; a backup cut into volumes: rollover, hashes, a damaged file, a missing volume, another backup's volume, a drive that is already used; the options a standing run may be given). `tests/determinism_demo.sh`, `tests/resume_demo.sh` and `tests/crypto_demo.sh` need no ports. The other
scripts in `tests/` start real clusters on localhost (they use ports 7000, 7080, 7101-7110 and 18081, the ones that start `node`s also free ports and a private announcement port; all write under `/tmp` and need `python3` and `curl`; **run one at a time**,
and not next to a real swarm on the same ports; the ones that start `node`s use a private announcement port, so they never meet a real swarm). The scripts that start a swarm with `cluster-init` export its owner key (`SYNCZERO_OWNER_KEY`) the way you would:

| script | what it checks |
|---|---|
| `tests/memory_demo.sh` | what a node keeps: with a 10.9M-parameter model and the working state in RAM, a node's process never holds more than 8x its weights while training, goes back to its pre-run size ten seconds after the run, and what is left on disk is exactly the weights and the two moments (3x) with nothing in `/dev/shm` |
| `tests/hibernation_demo.sh` | the model as one organism: a swarm with a corpus trains by itself (no command) while it keeps answering and takes only its reserved share while it is asked; a manual `dtrain` is refused; the owner's node ends its trainer with a final snapshot when stopped; the whole swarm is stopped (`ctl status`: HIBERNATING), one node that does not hold the owner's key wakes it (waking: incomplete), the owner's node completes it, training goes on at the stored step, and the weights after stop - sleep - wake - go on are identical to one uninterrupted single-process run |
| `tests/backup_demo.sh` | a backup of a swarm that trains by itself (paused and resumed) on several small volumes; `--verify` finds a damaged file and a missing volume; restore into a different swarm: identical weights and corpus, and K more steps end identical to one uninterrupted run (the Adam state came back) |
| `tests/setup_demo.sh` | `synczero` with no arguments: bad answers are asked again, the node starts with exactly what was said (disk, memory, threads, always-on) and the swarm has the shape that was typed; a second computer finds the swarm and joins (it is never offered a second swarm); after a stop `synczero` alone starts the first node again without a question; with nothing saved and no terminal it does not hang |
| `tests/trainer_key_demo.sh` | a node the owner allowed to train trains the swarm with its own key while the owner's node is off (from the stored step); what a trainer's key cannot do is refused (policy, intent, trainers, corpus over HTTP: 401; push and chunks at the workers: forbidden); a node that was not allowed cannot train; taking the permission back refuses its lease; the weights after owner's node - allowed node - owner's node are identical to one uninterrupted run |
| `tests/seed_node_demo.sh` | `--always-on`: the seed holds all 5 shards at replication 2 over three nodes; a node killed during training and a new one: a repair window heals the swarm while it trains, the seed's copies are kept; everything stopped and only the seed started: awake at once and training from the stored step; weights identical to an uninterrupted run |
| `tests/latency_demo.sh` | the nodes measure the round trip to each other (a test switch makes node 2 answer PING 40 ms late): every node has measured both peers within seconds, the leader reports 40.5 ms and 0.26 ms, `ctl status` has the LATENCY line, and the pipeline goes through a near node, not the far one |
| `tests/update_demo.sh` | software updates: three nodes in three release folders; the owner puts release 0.9.9 into the swarm; the nodes install it one at a time with the leader's node last, the opted-out node stays, a release signed by another key is refused, another arithmetic class is held back; the places the nodes declared are in the status (`build/test_update`: versions, the signed manifest, tampering, install and swap) |
| `tests/format_demo.sh` | format versions: a directory from before the versions starts, a newer one is refused (exit code 3), a node of too old a protocol is refused and a newer one taken, a release that migrates and then fails is rolled back with its migration undone, a good one keeps it, and a later release that cannot read the migrated data is refused (`build/test_formats`, `build/test_state_format`: the unit tests) |
| `tests/probe_demo.sh` | `synczero probe`: the demo model served on its own; probes made from its own greedy output are hit, words it never says are not; per-kind counts, greedy repeatability, the project's probe file, `--log` |
| `tests/feed_demo.sh` | the feeder: a fake Hugging Face hub with Wikipedia and FineWeb-Edu as parquet files; the corpus grows to the limit, both sources are recorded with their licenses, the mix follows 1 : 3, titles in front of articles, a second run goes on where the first stopped (no document twice), and with no room it stops with exit code 2 and the state agrees with the corpus |
| `tests/audit_demo.sh` | a node that computes wrongly (`SYNCZERO_TEST_FAULT=wrong_compute`) among honest ones: no false alarm for 25 s, then it is found and distrusted, the swarm is green without it and answers, the owner forgives it and it is found again |
| `tests/update_rollback_demo.sh` | a release that does not work: the node puts the previous program back after its probation, remembers the release as bad, the leader pauses the rollout (UPDATE line: PAUSED), a good release afterwards is installed and kept |
| `tests/service_demo.sh` | `synczero service run`: the supervisor starts the node, starts it again after a hard kill (same node), and a stop signal ends node and supervisor with code 0 |
| `build/test_erasure`, `build/test_avail`, `build/test_gpu_kernels` | Reed-Solomon over GF(256): any K of K + M blocks give the data back (every loss pattern of up to M blocks); how many copies the nodes' availability asks for; the GPU matrix-multiply kernel run as C++ against the CPU's bits |
| `tests/growth_default_demo.sh` | the swarm grows by itself (3 -> 4 -> 5 layers) when more training no longer helps and the disks have room, up to the limit it was given, keeps training and answering; `--no-grow` stops it |
| `tests/portable_demo.sh` | **every build computes the same bits**: seven builds (AVX-512, vector kernels off, AVX2 + FMA, SSE4.2 without FMA, plain x86-64, GCC 14 twice) train identical weights and sample identical text, for three model shapes; the thread count does not matter either |
| `build/test_fmath` | the deterministic math: accuracy, the software fma against the hardware one, the AVX-512 kernels against the scalar definitions bit for bit, a fingerprint of a sweep that is the same in every build |
| `tests/numerics_demo.sh` | a swarm computes with one version of the arithmetic: a node of another version is refused with a message that says so, one of the swarm's joins; a build whose self-test fails (made with `-ffp-contract=fast`) says so and refuses to start a node |
| `tests/hf_fetch_demo.sh` | `scripts/hf_fetch.py` against a fake Hugging Face hub: the license is printed and flagged, a whole file arrives byte for byte behind a redirect, `--max-bytes` takes the first part and cuts after a whole document, a broken connection is resumed, `.jsonl.gz` becomes text, the token is not sent to the CDN host, gated and unknown datasets are explained, `.source.json` holds the sha256 |
| `tests/sources_demo.sh` | where the corpus came from (and, because it restarts two nodes at the same moment, that they do not stay two leaders): `data add` records a directory's `.source.json` (dataset, revision, license, the bytes of the corpus it became) and text of your own with `--source-name`; `.source.json` is not trained on; the records survive a restart, go into a backup and come back on restore, and `data clear` removes them |
| `tests/token_demo.sh` | a model that reads tokens: the swarm has a tokenizer (every node gets it, `ctl status` says so), distributed training on tokens is bit-identical to single-process (corpus in the swarm chained and not, a local file), `ask` equals `sample`, a model with another tokenizer is refused, a backup carries the tokenizer and a restore works |
| `tests/bpe_demo.sh`, `build/test_bpe` | the BPE tokenizer: the same tokenizer file as an independent Python implementation, byte for byte (two vocabulary sizes), the same ids for unseen text, every byte value survives encode and decode |
| `tests/data_demo.sh` | the corpus in the swarm: `data add` refused without the owner's key; 100 chunks each on two nodes; `data cat` reads back the files' bytes; `dtrain` without `--data` (the files moved away from the trainer) ends bit for bit like single-process training, and so does a run that switches to `--data` in the middle; a node holding chunks is killed during a run (identical weights, the lost copies made again); a file is added and read back; TDPUT needs the lease and the right hash, unlisted chunks are dropped, `data clear` empties it |
| `tests/demo_model_demo.sh` | the pre-trained demo model: the checked-in weights match their recorded fingerprint; a fresh swarm of its shape answers noise, `push` is refused without the owner's key and works with it; afterwards the swarm's greedy answers are byte for byte `sample`'s on the model directory and `pull` returns the same fingerprint; a model of another shape is refused; `dtrain` goes on from the loaded weights |
| `tests/privileges_demo.sh` | only nodes may use the model (a request from a machine that runs none gets 403), only the owner may change it: admin requests are refused without a credential, with garbage, with another swarm's key, replayed or with a swapped body; workers refuse training and push commands without the owner's lease (raw TCP); `dtrain` and `push` need the key and, with it, training is bit-identical to single-process training |
| `tests/fairuse_demo.sh` | four nodes with 4, 2, 2 and 1 threads: budgets 4:2:2:1 that add up to 75% of the capacity; a request through a node's own API port, or with its token, is charged to it (a token only while its node runs); forged, foreign-key and expired tokens get 401, a dummy token is ignored, a client on a machine with no node gets 403 - also with forged headers, or headers sent in a second packet; a hog gets 429 + `Retry-After` while a light node is always served, borrowing only while the swarm is idle; an oversized request (413) and a connection flood (503) are turned away and the leader keeps answering |
| `tests/crypto_demo.sh` | the crypto the privileges rest on equals Python's `hashlib` and an independent pure-Python RFC 8032 implementation, on random keys and messages in both directions, and rejects every tampering |
| `tests/secure_demo.sh` | the secure channel (X25519, ChaCha20, Poly1305, the AEAD, HMAC, HKDF and three whole Noise XX handshakes with fixed keys) agrees byte for byte with an independent pure-Python implementation (`tests/secure_ref.py`) for six random seeds, edge inputs included; `build/test_secure` holds the RFC 7748 / 8439 vectors, tampering, replay, reordering and impersonation three ways |
| `tests/autogrow_demo.sh` | a standing run grows the model twice by itself (the weights match the same operations on one machine bit for bit), the grown swarm answers like the grown model, and with too little room it does not grow and says why |
| `tests/node_demo.sh` | one kind of node: a swarm created by `node --new` alone (no `cluster-init`, no `master`), every node shows the dashboard and gives the same answers, `ask` / `chat` through any node, the creating node killed and restarted, everything stopped and ONE other node resuming the swarm |
| `tests/standing_demo.sh` | a standing run (`--steps 0`): stops cleanly on SIGTERM with weights identical to single-process training, picks up files added to the corpus directory, survives three of four workers being rebooted |
| `tests/failover_train_demo.sh` | the trainer survives the death of the master and an election without being restarted; weights identical; the new leader sees the latest published version as the live one |
| `tests/chain_demo.sh` | chained steps (workers pass activations on themselves): weights bit-identical to single-process training for 1, 2 and 4 micro-batches and with `--dp 2`; the trainer's network traffic is several times smaller than with relaying; a worker killed mid-run still ends identical |
| `tests/servetrain_demo.sh` | serving while training: request streams run for a whole distributed run without one failing; every answer is bit-identical to the single-process model of the version that served it; long requests stay on the version they started on; a killed trainer leaves the swarm serving and a restart completes the run identically |
| `tests/election_demo.sh` | workers find the swarm with no `--master`; the master is killed and a worker takes over (identical answers); the old master does not depose it; a node's API port keeps its address across the failover; a worker refuses a stale-term command; a frozen leader is replaced and steps down; a worker away during training comes back and its outdated shards are repaired automatically |
| `tests/microbatch_demo.sh` | micro-batch pipelining: weights bit-identical for 1, 2, 4 micro-batches and to single-process training; faster |
| `tests/dp_demo.sh` | data parallelism (`--dp 2`): bit-identical to single-process `train --dp-groups 2`; refused without enough replicas; faster |
| `tests/budget_demo.sh` | the write budget: snapshots are deferred when a worker's budget is used up, the trainer backs off, the result stays bit-identical, the count survives a restart |
| `tests/ramstate_demo.sh` | RAM-resident training state: far fewer bytes written to disk than per-step commits, and a reboot of every worker (or of most of them) still ends with weights identical to single-process training |
| `tests/join_demo.sh` | workers started with only `--master` and quotas: random IDs, free ports, identity survives a restart, a shared data directory is refused |
| `tests/swarmgrow_demo.sh` | grow a running swarm (2 blocks, wider MLP): identical answers, replicas repaired, training continues and ends bit-identical to the same operations on one machine |
| `tests/growth_demo.sh` | grow a model and its checkpoint: identical generation, the grown run resumes and its next loss is bit-for-bit the old model's, it keeps training; the source is untouched |
| `tests/determinism_demo.sh` | training at 1, 3 and 16 threads gives identical weights (and fails on a crash or an untouched model) |
| `tests/resume_demo.sh` | a training run killed between checkpoints resumes and ends with identical weights; damaged / mismatching checkpoints are refused |
| `tests/dtrain_demo.sh` | distributed training equals single-machine training bit for bit (loss curve and a fingerprint of all weights); every replica identical incl. optimizer state; also with a worker killed mid-training and with the trainer killed and restarted |
| `tests/pipeline_demo.sh` | the swarm answers exactly like one process; a worker is killed in the middle of a 3,000-token generation and the answer is unchanged |
| `tests/cluster_demo.sh` | 1 master + 10 workers: kill workers, watch self-healing, restart one, change the replication factor live |
| `tests/import_demo.sh` | train locally, `push`, identical answers; maintenance gate; worker kill; full restart |
| `tests/ramsplit_demo.sh` | dynamic RAM split under 8 and 24 concurrent sessions, quota never exceeded |
| `tests/tier_demo.sh` | RAM tier versus disk tier on a 455 MB model (about 2 minutes, ~1 GB under `/tmp`) |
| `tests/batch_demo.sh` | continuous batching (opt-in): correctness and throughput |

## Troubleshooting
- **`pipeline unavailable: no live node holds a fresh copy of shard ...`** - not enough live workers, or the shards are not created/replicated yet.
  Check `ctl ... status`: wait for `GREEN`, or start more workers (you need at least as many as the replication factor).
- **A worker shows address `127.0.0.1` and requests fail** - you forgot `--host <its real address>` on a multi-machine setup.
- **`master refused: name '...' is already in use`** - another live worker already uses that identity (a data directory copied to a second machine, or the same `--name`). Give the second worker a fresh `--dir`.
- **`another worker is already using DIR`** - a worker is running on that directory; a second one on this machine needs its own `--dir`.
- **HTTP 503 `model update in progress`** - a `push`, a growth or a training run that could not keep its state in RAM (`--no-ram`) is in progress (or was
  interrupted). It clears when the run ends. After a crash, run the same `dtrain` command again (it resumes and finishes cleanly), or run `push` again.
- **`training stopped: ...`** - the trainer gave up after its retries (for example too few live workers). The model is consistent at the last
  committed step; fix the cause and run the same `dtrain` command again.
- **`cannot start: shards are at different optimizer steps`** - a previous run was killed in the very middle of its commit and the staged
  update is gone. Restore a saved model with `push` (see `pull`) and train again.
- **`HTTP 401 ... this needs the owner's credential`**, **`dtrain: this swarm has an owner ... and training needs the owner's key`** - the swarm has an owner and this machine has no key (or not the right one: `the owner key ... is not this swarm's`).
  `export SYNCZERO_OWNER_KEY=/path/to/owner.key` - the file the first node wrote - or pass `--owner-key FILE`; `synczero owner show` says which key this machine would use. The request is signed for a minute: a clock that is off by more than that gives `expired`.
- **`HTTP 429 ... token budget is used up and the swarm is busy`** - the node has spent its share while others are using the swarm. Wait `Retry-After` seconds; the owner can change the policy (`ctl budget`).
- **`HTTP 403 ... the swarm is used by running a node of it`** - the request came from a machine that runs no node of this swarm. Start one (`synczero node ...`) and use its API port, or send your node's token (`synczero token`) from this machine.
- **`HTTP 401 ... node token`** - the token is forged, expired (make a new one: `synczero token`), made for a node this swarm does not know, or signed with another key than the one the node is bound to.
- **`master refused: ERR identity: node '...' is bound to another key`** - a node ID belongs to the key it first came with. Normally a directory was copied or its `node.key` replaced; give the node a fresh `--dir`, or have the owner release the ID: `synczero ctl HOST:7080 unbind ID`.
- **`another trainer (auto-...) is running: only one run may train the model at a time`** - the swarm trains by itself and a `dtrain` of your own wants the model too: `synczero ctl train off` first (and `ctl train on` afterwards).
- **`LIFE ... waiting - ...`** - the swarm should train by itself but cannot yet: the note says why (no corpus: `data add`; the model is not complete: start the missing nodes; no running node holds the owner's key: start the owner's node; no owner key at all: the swarm was made with `--no-owner`).
- **`backup: ... the model changed while it was copied`** - something trained while the backup ran (a `dtrain` started by hand, or the swarm's own with `--no-pause`): `ctl train off`, then back up again. **`backup --verify` says a volume is missing** - give every drive of the backup; the last volume's `volume.txt` lists them all.
- **`no corpus to train on: the swarm holds no data`** - `dtrain` without `--data` trains on the corpus that lives in the swarm, and there is none: `synczero data add FILE` (the owner's key), or give `--data FILE`.
- **`data shard dNNNNNN from HOST:PORT: ...` / `has no holder`** - a step needed a chunk of the swarm's corpus and no live node has it (all its holders are down). `synczero data list` shows chunks `lost`; they come back when a node that holds them returns.
- **`there is already a swarm on this network ... There is only ONE swarm`** - `--new` creates the swarm, and one exists: start the node without `--new` and it joins it. (For a try-out next to a real swarm give the try-out its own announcement port, `SYNCZERO_BEACON_PORT`.)
- **`more than one swarm announces itself on this network`** - there must be only one: stop the extra one (a forgotten test swarm?), or tell this node which leader to use with `--master HOST:PORT`.
- **`the leader at ... leads a different swarm than the one this node belongs to`** - a node's directory belongs to the swarm it first joined; it refuses another one rather than let a foreign leader overwrite its shards. Give the node a new `--dir`, or point it at its own swarm.
- **`quota exceeded`** - raise `--disk` (add `--force-quota` above 8G) or add workers; the model needs `size x replication` in total.
- **`bind/listen` or `Address already in use`** - another process uses that port; choose different `--port` / `--http` values.
- **`model config mismatch` on push** - the local model's dimensions differ from the cluster's; recreate one of them with the same `--d --layers --heads --ctx --ff`.

## Security
What is protected:
- **Changing the swarm needs the owner's key**: training, `push`, growth, replication and budget changes. Admin requests are signed and expire within a minute; the commands that change weights carry the owner's lease and the workers check it themselves.
  Someone who reaches a worker's port cannot overwrite the model or delete snapshots. A swarm created with `--no-owner` is open and has none of this.
- **Only nodes use the model**, within the fair-use budgets: a node's own API port is charged to the node, a node token to its node (while it runs), everybody else is refused (`403`); requests, connections and bodies are limited ([details](#owner-key-and-fair-use)).
- **Node identities are keys**: a node ID is bound to one key; tokens and assertions are checked with it. Private keys never leave their machine: what travels are signatures (and the two bearer credentials, leases and tokens, see below).
- **Between machines, the nodes talk over an encrypted, mutually authenticated channel.** Every connection between nodes that does not stay on one machine starts with a handshake (Noise XX: X25519, ChaCha20-Poly1305, SHA-512 - written here, checked against the RFC test vectors and an independent Python implementation, see [Tests](#tests)); both ends learn which node key is at the other end, nobody on the path can read anything or change a bit (it ends the connection), and the session keys are fresh each time. A node accepts a plain-text connection only from its own machine (loopback). `SYNCZERO_SECURE=always` makes loopback encrypted too, `never` switches it off (nobody should). A new connection costs about half a millisecond more than a plain one; bulk data moves at about 240 MB/s per connection and core.

What is **not** protected yet - read this before putting a swarm on a network you do not control:
- **The HTTP ports are plain text.** The API of a node (`serve`, the API port) and the master's HTTP port (admin requests, status, the tokenizer) speak HTTP: whoever can watch the network between a client and them can read prompts and answers, and can replay a node token (30 days) to spend that node's budget. (The admin requests are signed and expire within a minute; what the nodes send each other - leases included - travels in the encrypted channel.)
  Reach those ports over a trusted private network, a VPN or an SSH tunnel, or put a TLS proxy in front, and firewall them. TLS in the program itself is on the roadmap.
- **An authenticated node is not yet a member.** The channel proves which key is at the other end; it does not decide who may join. Any process that can reach the leader's control port and holds a key can join as a node (the LAN announcement makes that automatic; `SYNCZERO_BEACON=off` where that is not what you want) and is trusted to store and compute what it is given:
  nothing yet checks that a volunteer computes honestly (no signed model versions, no audits of results), and a node that wins an election is believed about who the owner is (leader certificates are on the roadmap). The heartbeat that carries a node's report is not signed (it is protected by the channel on the wire, but a member can still lie in it).
- **A backup does not contain the owner key** and is not encrypted: keep `<dir>/owner.key` safe on its own, and treat the drives with a backup as you would the model.
- **A lost owner key cannot be replaced**, and there is no way yet to hand a swarm to another owner.
By default everything listens on `127.0.0.1` only. Never expose the control and worker ports to the internet in this state (the channel protects the wire, but there is no admission yet and no check of what a volunteer computes); the API port is the one that is meant to be reachable. Every node opens the model's API (`/admin/` is refused) where the node listens:
on a node that listens on the network, a machine that runs no node of the swarm can reach that port but is refused (`403`) unless it holds a token of a running node.

## Project layout
    src/            header-only implementation
      model.hpp       transformer, forward/backward, KV cache, AdamW        gemm.hpp / parallel.hpp   AVX-512 + portable kernels, thread pool
      fmath.hpp       the deterministic arithmetic (exp, log, tanh, fma, sums in one order)   activation.hpp / attention.hpp   vector kernels, bit-equal to the scalar ones
      master.hpp      registry, placement, self-healing, routing, status    worker.hpp                shards, sessions, quotas, compute
      ramtier.hpp     RAM tier (eviction policy, prefetch)                  weight_store.hpp          shard file format
      server.hpp      HTTP API (Anthropic + OpenAI)   dashboard.hpp  /ui   net.hpp, json.hpp         networking, JSON
      dtrain.hpp      the trainer (dtrain)            gateway.hpp          client.hpp                address that follows the leader; `ask` / `chat`
      crypto.hpp      SHA-512, Ed25519                auth.hpp             owner key, leases, node tokens, signed requests
      data.hpp        the corpus in the swarm: chunks, windows, fetching them
      budget.hpp      fair-use budgets: capacity, entitlements, token buckets
      intent.hpp      the options a standing run may be given        backup.hpp      backups to drives: volumes, hashes, checks
      signals.hpp     stop signals taken by one thread             numerics.hpp    the version of the arithmetic + the startup self-test
      bpe.hpp         the byte-pair-encoding tokenizer
      grow.hpp / widen.hpp / moe.hpp   growing the model in every direction; the mixture of experts: router, upcycling
      quant.hpp       int8 weights for serving (portable, AVX-512 and NEON kernels)     islands.hpp   training over slow links: outer step, coordinator, holder front, replay
      upnp.hpp / relay.hpp / secure.hpp   UPnP and NAT-PMP, relays and hole punching, the encrypted channel     formats.hpp   format versions of the state, the node directory and the protocol
      metrics.hpp     the /metrics page              logrotate.hpp   rotated logs               update.hpp   signed releases and the update waves
    tools/main.cpp  the `synczero` command-line program        tools/launcher.c   (releases) picks the build that suits the CPU
    models/demo/    a small pre-trained model (3.5 MB) and the text it was trained on: for trying `push`, `ask` and `chat` without training anything
    tests/          unit tests, cluster scenario scripts, and ed25519_ref.py (an independent Ed25519 for cross-checking)
    scripts/        hf_fetch.py (text from a Hugging Face dataset, with its license and revision), local-cluster.sh (a swarm on one machine), make-screenshots.sh, quantize_probe.py (what rounding a model to fewer bits costs), package-release.sh (a release package)
    .github/        workflows/release.yml: builds and packages a release when a tag is pushed
    docs/DESIGN.md  design, measurements, roadmap

## License
MIT. See [LICENSE](LICENSE).
