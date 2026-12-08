# Starting a new swarm (recovery only)

**There is ONE swarm.** It was started once, on the owner's Raspberry Pi, and every other computer joins it (a plain `synczero`, or `synczero join`). Nothing in normal use creates a swarm: a plain start never does, `synczero setup` has no such option, and `synczero seed` on the Pi only *adopts* the swarm it holds (fixed ports, public address, the corpus feed). A second swarm - on another network, or after a mistake - would be a second, separate model that nobody can merge into the first.

A new swarm is for ONE case: the swarm is gone for good (every copy of its model lost, and no backup that restores it: try `synczero backup` / the restore first, README "Backups"). Then, and only then, on the computer that is to be the seed:

    synczero seed --new --yes            # the hidden flag; all of it by itself: shape from the memory, tokenizer from Hugging Face text, the swarm, the corpus feed
    # or by hand, with a shape of your own:   synczero node --new --always-on --dir DIR --arch llama --d 768 --layers 12 ... --tokenizer general.bpe

Both refuse to create anything while a swarm announces itself on the network, and `synczero seed --new` looks for one before it fetches a byte. They cannot know about a swarm elsewhere on the internet: before creating one, make sure the old swarm is really dead and that its nodes are told to join the new one (the old owner key no longer matters to them: they must be started afresh).
