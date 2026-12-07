# The browser helper (v0.9)

A visitor opens a web page and their browser trains: nothing to download or install. The page runs the same training core as `synczero island` as **WebAssembly** (`web/helper.wasm`, built from `web/helper_core.cpp` with `scripts/build-helper-wasm.sh`; the script checks that WebAssembly and the native build compute the same bits for a fixed round: loss and both update formats are identical). The page is served by the islands coordinator:

    synczero islands serve --at-holders --master PI:7080 --islands 2 --web-port 7300 --web-data CORPUS_FILE_OR_DIR [--web-code WORD] [--web-dir DIR]

Open `http://PI:7300/helper` (add `?code=WORD` if a code is set). The page files are looked up in `web/` next to the program (the release packages contain them). Each round the page downloads the model (float32, the swarm's last snapshot), trains `steps x 4` batches, and uploads the change int8-compressed; the coordinator applies it with the normal outer step (staleness weighting, `--max-stale`). The model stays in the swarm; the visitor holds it only during a round.

What a visitor can see: the model (every round) and a slice of the training text (`/h/text`, 2 MB per visit). **Do not serve a corpus that must stay private.** What a visitor can do: send updates. Safeguards in the door (src/webdoor.hpp): the shared code (`--web-code`), 4 connections and one push per 2 s per address, a body limit, updates that are not numbers or more than 5x the recent median in size are refused before the outer step, and stale updates are refused (`--max-stale`). This limits damage; it is not a proof against a determined poisoner: keep the code private until the swarm has a real defence (the owner's allow-list does not apply to browsers).

Limits of a browser: no TCP, so it is an island and not a node; one thread (no `SharedArrayBuffer` without https); a page in the background or a locked phone is paused by the system (keep the screen on and the charger in); Wake Lock needs https. On mobile data a round costs the model size in download: use Wi-Fi.

## https (needed for the Wake Lock; recommended before the internet)
The door speaks plain HTTP. Put a reverse proxy in front, which gets a certificate by itself. With Caddy on the Pi and a name that points to your router (forward 80 and 443 to the Pi):

    helper.example.org {
        reverse_proxy 127.0.0.1:7300
    }

`caddy run --config Caddyfile`. Then forward only 443 (and 80 for the certificate) on the router, not 7300 itself. A phone on the home network can also use `http://PI:7300/helper` without any of this.
