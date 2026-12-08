# Starting the seed on your own computer

> **There is ONE swarm and it exists** (the owner's Raspberry Pi). Do not create another: a computer that wants to take part runs a plain `synczero`. On the Pi, `synczero seed` adopts the swarm it holds and adds the fixed ports, the public address and the corpus feed to its settings (docs/ZERO-CONFIG.md). The manual recipe below is how a swarm is started the first time - a recovery measure now (docs/RECOVERY.md).

The first node of a swarm: it creates the swarm, holds the whole model, trains while nobody asks, and is the address everybody else joins (and, for computers behind a home router, the relay). One node, using as many threads as you give it. Everything here is also in the README ("Joining over the internet"); this is the order to do it in.

## 1. Download

Release page: https://github.com/bjoelkrug78/synczero/releases - take the file for your system:
- Linux: `synczero-vX.Y.Z-linux-x86_64.tar.gz` (check it against the `.sha256` next to it: `sha256sum -c`), then `tar xzf` it and `cd` into the folder.
- Windows: `synczero-vX.Y.Z-windows-x86_64.zip`, unzip it, open a terminal (PowerShell) in the folder.

`./synczero version` says which release you have and which formats it reads.

## 2. Decide what it may use, and the model

The seed never uses more than you say (the defaults are 8 GB of disk and 1 GB of memory; asking for more needs `--force-quota`, as in the command below). Threads: `--threads 16` (say how many of the computer's you give it), memory `--ram 16G`, disk `--disk 1T` (the swarm's corpus and the model live here; a model of 135 million parameters is 0.5 GB, the corpus can be as large as the disk).

The shape of the model is fixed when the swarm is created (the vocabulary and the architecture cannot change later; since v0.7 the depth AND the width can grow in the running swarm, `ctl grow --add-layers` / `--widen`, and so can the experts - so a computer with few cores can start SMALL, for instance `--arch llama --d 384 --layers 8 --heads 6 --kv-heads 2 --ctx 256` with a 16,384-symbol tokenizer, about 25 million parameters, and let the model grow as the swarm does): for a general text model of about 135 million parameters `--arch llama --d 768 --layers 12 --heads 12 --kv-heads 4 --ff 2048 --ctx 512` (the block of today's open models: rotary positions, SwiGLU, and grouped-query attention, which makes the memory of a conversation a third), with a tokenizer made for general text (README, "Towards a general model: the recipe", step 1: `--tokenizer general.bpe`). To try the whole thing first on a small scale, leave the tokenizer out and use `--arch llama --d 128 --layers 4 --heads 4 --ctx 128` (a byte-level model).

## 3. Ports, if others should join over the internet

The router forwards three TCP ports to this computer: **7100** (the node itself, and the relay for computers behind routers), **7000** (the leader's control port) and **7080** (the API and the files nodes fetch). The node must tell the others a name or address they can reach: `--advertise seed.example.org` (or your public IP).

## 4. Start it

```
./synczero node --new --always-on --force-quota --threads 16 --ram 16G --disk 1T \
    --advertise seed.example.org --port 7100 --control-port 7000 --http-port 7080 \
    --arch llama --d 768 --layers 12 --heads 12 --kv-heads 4 --ff 2048 --ctx 512 --tokenizer general.bpe --replication 2
```
Without `--advertise` and the three ports it runs on this computer only (nobody else can join), which is fine for a first try. The owner key is written to `<data dir>/owner.key` (the data dir is `~/.synczero/worker` unless you give `--dir`): **back it up, and give it to nobody** - whoever holds it can change the swarm. To start it again after a restart, and to keep it running as a service, the arguments go into `~/.synczero/node.conf` (one argument per line; the first line is `node`; `./synczero setup` writes such a file from its questions): then `./synczero` with no arguments starts that node, and `./synczero service install` makes it start by itself and come back after a crash.

## 5. The join link for others

```
./synczero link --host seed.example.org --port 7100
```
prints `synczero://seed.example.org:7100/<the seed's key>`. Whoever has it joins with `./synczero node --join <link> --force-quota --threads 4 --ram 8G --disk 100G` (nothing to open on their router). Let in only computers you trust: nothing yet verifies a stranger's node beyond the audits (README, "Audits").

## 6. Text to read, and training

```
pip install pyarrow
scripts/corpus_feed.py --dry-run          # what there is, how big, which licenses
scripts/corpus_feed.py                    # (tested against the real Hugging Face on 2026-12-04: listings, licenses, pieces of both sources, provenance, resuming) feeds Wikipedia 1 : FineWeb-Edu 3 as long as there is room; Ctrl+C stops it, running it again goes on
./synczero ctl train on --batch 64 --lr 6e-4 --grow       # a standing run: it goes on for ever and picks up new text by itself
```
Look: `./synczero ctl status` (the MODEL, TOTALS, RATES lines: size, tokens trained, speed), the dashboard at `http://127.0.0.1:7080/ui`, `./synczero probe data/probes/general.jsonl` (how far the model has come), `./synczero ask "The capital of France is" --max-tokens 20`. Training takes the computer's idle time: while requests are being answered it slows down to a quarter.

## 7. What happens by itself

- **Updates:** when you put a newer release into the swarm (download its `.tar.gz`, then `./synczero release push synczero-vX.Y.Z-linux-x86_64.tar.gz`, with your owner key; `scripts/release-push.sh vX.Y.Z` does the download too) every node installs it, one at a time; a release that does not work is taken back by the node, and the rollout stops.
- **Answers from int8 copies:** every node quantizes its shards in the background and, when every shard has such a copy, the leader serves from them: the matrix products of an answer run 3 to 5 times faster and the serving copies take a quarter of the RAM (`ctl status`: `serving: int8 weights ...`). Training and the audits stay in float32. `./synczero ctl serve int8 off` serves in float32 again; `./synczero eval DIR --data FILE --compare-int8` shows what the quantizing costs in quality (run it on your model once it has trained for a while).
- **Copies:** every shard of the model and every chunk of the text lives on more than one node when there are more nodes (`--replication`), and a node that is away for long has its pieces rebuilt elsewhere.
- **Backups to a drive you can unplug:** add `--backup-dir /mnt/drive --backup-every 24 --backup-keep 3` to the node's arguments (README, "Backups"): the seed then backs itself up every day, verifies each backup, and keeps the newest three. The drive must not be the one the model lives on. `./synczero backup /path/to/drive` makes one by hand.
- **Watching it:** `http://127.0.0.1:7080/metrics` in the Prometheus text format (health, nodes, tokens trained and answered, loss, corpus, int8) for Grafana or `curl`; the dashboard is at `/ui`.

## A small computer (4 cores, 16 GB): an example for an Intel Core i5-4690K on Ubuntu

Give it half the memory and all threads but one, start with a small model (the width can grow later: `ctl grow --widen`), and look after the disk. Speed figures are rough estimates, not measurements: low hundreds of training tokens per second for a model of about 25 million parameters, tens for 135 million; `./synczero ctl status` shows the real rate.

1. **The disk.** The model, the corpus and the optimizer state live in `--dir`: put it on the most reliable drive (`sudo apt install smartmontools; sudo smartctl -a /dev/sdX`), and the backups (`--backup-dir`, daily, the newest three kept) on ANOTHER drive.
2. **Download and check** (section 1): `sha256sum -c ...sha256`, unpack, `./synczero version` must say `arithmetic: portable-1`. The package picks the AVX2 build for this CPU by itself.
3. **The tokenizer first** (the vocabulary cannot change later; see the README, "Towards a general model"). Recent Ubuntu refuses a global `pip install`: `python3 -m venv ~/venv && . ~/venv/bin/activate && pip install pyarrow`. For a small model learn 16,384 symbols (`synczero tokenizer train tok --vocab 16384 --out general.bpe`): with 32,768 the embeddings and the head would be most of the model.
4. **Start the node** (on this computer only; section 3 adds the ports for others):
```
./synczero node --new --always-on --force-quota \
    --dir /path/on/the/good/drive/synczero \
    --threads 3 --ram 8G --disk 300G \
    --arch llama --d 384 --layers 8 --heads 6 --kv-heads 2 --ctx 256 \
    --tokenizer general.bpe --replication 2 \
    --backup-dir /mnt/other-drive --backup-every 24 --backup-keep 3
```
`--ff` is chosen for you (1024). Back up `<dir>/owner.key` at once. With one node and `--replication 2` the swarm may show yellow until a second node joins.
5. **Text and training:** `scripts/corpus_feed.py --dry-run`, then without `--dry-run` (Ctrl+C stops it, running it again goes on); `./synczero ctl train on --batch 16 --lr 1e-3 --grow` (a batch of 16, not 64: a step of 64 sequences takes far too long on three threads).
6. **Start by itself after a reboot:** `./synczero service install`, then `loginctl enable-linger $USER` so that the user service runs without anyone logged in.
7. **Let others join, later:** add `--advertise NAME_OR_IP --port 7100 --control-port 7000 --http-port 7080` (the node asks the router to forward the ports by UPnP and says so in its log - look for "is forwarded by the router"; if it does not, forward them by hand; with `ufw` on: `sudo ufw allow 7100,7000,7080/tcp`), and hand out `./synczero link --host NAME --port 7100`. The leader's dashboard and `/metrics` answer only machines on private addresses; `/status` and `/health` answer everybody.

If something looks wrong: `./synczero ctl status` first, then the node's log (the terminal, or `~/.synczero/service.log` when it runs as a service).
