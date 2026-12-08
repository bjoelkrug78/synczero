# Plan: an agent that can use the internet (not built; for after v0.9.3)

**The idea.** The swarm's model answers questions. An *agent* is a loop around a model: the model writes an action (`search("...")`, `fetch(url)`), a program runs it, the result goes back into the model's context, and the loop repeats until the model answers. The model itself never touches the internet; a trusted program does.

## Principles
- **Tools run on ONE trusted machine** (the leader, or a dedicated "tool node" the owner names). Never on volunteer nodes: a stranger's computer must not make web requests on behalf of whoever asks.
- **Read-only first.** No logins, no cookies, no posting, no downloads that execute. Fetch returns text only.
- **Tool calls cost tokens** from the asker's account (see the token accounts), so they cannot be used as a free scraper.
- **Training stays float32 and untouched;** the agent is an inference-side layer.

## Stages
1. **Corpus curator (no tool skill needed from the model).** A program, not the model, searches for text on topics the owner lists, fetches it, filters it, records the licence and feeds it into the swarm's corpus through the existing feed (`corpus_feed.py`, rolling corpus, `--feed-cap`). Respect robots.txt, rate limits, licence allowlist. Safest, useful at once.
2. **Tool-use API layer.** The leader's `/v1/messages` accepts the Anthropic `tools` field and returns `tool_use` blocks; the client (or the leader's own loop) runs them. One tool: `fetch(url)` on an allowlisted set of domains (e.g. Wikipedia), with a size cap (200 KB), time cap (10 s), text extraction, no redirects to other hosts.
3. **Safety layer (before any non-allowlisted fetch):** block private, loopback and link-local addresses and the router (SSRF), resolve DNS once and connect to that address, strip scripts, treat all fetched text as data (it can contain instructions meant for the model), per-account and per-minute rate limits, a log the owner can read, a switch `ctl agent off`.
4. **Teach the model the format.** Fine-tune on tool-call transcripts (synthetic ones generated from the allowlisted tools), measure how often the call is well-formed and useful. Until the model passes a threshold the layer stays off by default.
5. **More tools, one at a time:** `search(query)` through a search API the owner configures (not scraping a search page), `read_corpus(query)` over the swarm's own corpus, `calc`.

## Risks and what answers them
| Risk | Answer |
|---|---|
| The small model writes bad queries and misreads results | stage 4 gate: off until measured; start with the curator (stage 1) which needs no model skill |
| SSRF: the agent is tricked into hitting the LAN or router | stage 3 blocks, DNS pinning, tool node on its own network segment if possible |
| Prompt injection from fetched pages | fetched text is marked as data; tool results cannot trigger more tools than a per-request limit (default 3) |
| The seed's IP gets blocked or reported | robots.txt, polite rate limits, allowlist, a clear User-Agent with contact |
| Licence and poisoning of the training corpus | curator keeps the licence per source; fetched text from questions is NOT fed back into training |
| Abuse by many browsers | token cost per call, per-account limit |

## Tests to write with it
- unit: URL checks (private ranges, redirects, DNS pinning), size and time caps, robots.txt parsing, tool-call parsing;
- demo: a local fake web server; the leader fetches only allowlisted hosts, refuses `http://127.0.0.1` and `http://10.x`, charges the account, ends at the call limit;
- the curator against the fake server: licence recorded, over-cap text refused.

## Open questions for the owner
- Which domains are allowed at first (Wikipedia, arXiv, ...)?
- A search provider and key, or no search at all in the first version?
- Which machine is the tool node (the Pi seed, or a separate one)?
