# Greedy DFly tree verification

Use `--serve --draft dfly --draft-model DFLY21.gguf --draft-max 7 --draft-window tree` with a GPU target and greedy sampling. `--draft-window auto` chooses between one, two, four and eight target rows. A request with `dfly_max=0` runs the ordinary target loop in the same process. The tree requires the merged tensor-core attention path, a DFly2.1 drafter, a repetition penalty of one and at most 32 stop IDs.

The tree shares the drafter's parallel predictions by depth. At most one early alternative can be expanded. Later candidate logits on the alternative branch are estimates from the main path. Two suffix tokens can instead enter the same tree, sharing a common prefix. The branch probabilities affect scheduling only. The device verdict contains four 32-bit fields. The proposal separately transfers draft IDs, confidence scores, alternate IDs, alternate probabilities and finite checks to the host for tree construction and Engram lookup.

## Why a greedy match is exact

Let H be the prefix already cached, and x the last emitted token. The anchor row holds x. For a node i define P(i) as its root-to-node token sequence. Its visible positions are H followed by the set bits of its ancestor mask in row order. Parent indices increase along a path. Therefore the d-th set bit names the only row at depth d visible to i. RoPE uses the logical depth. SWA computes its lower bound in logical positions before ring mapping. Each completed indexer group uses the incoming carry and the corresponding ancestor rows. The selector sees only the closing ancestors in ordinary group order. Engram hashes use the same path.

Assume each target row produces the same greedy ID as the one-row target on H followed by P(i), with the same exclusion and smallest-ID tie rule. At the root this is the next serial ID. If a child matches it, that child's prefix is exactly the extended serial prefix. Induction gives the same result at every visited node. On a miss, a stop or a leaf, the final greedy ID is emitted once as the next anchor. The cache then contains H and the visited rows, excluding that last ID. This is the starting invariant for the next round.

Every selected source row is at or above its destination. Each lane copies the same word in order of increasing depth, so no later source is overwritten. The same argument applies to the closing rows of pooled keys. Restoring the unfinished group, counters, hidden rows and selections makes the next step independent of rejected nodes. Future scratch rows are invalid by length.

The argument is conditional on target arithmetic. A change in expert placement or floating-point reduction can change argmax. The proof alone cannot qualify hardware. Compare all IDs, including after a parked conversation is restored.

## Checks

- `hy4_flash_dfly_tree_test` enumerates every parent assignment for up to eight topologically ordered rows and checks every terminal path. It also checks the width policy.
- `hy4_flash_dfly_tree_device_test` captures the production walk and compaction kernels once per width. It changes the tree and incoming carry on replay and checks both SWA and indexed tensor-core attention against independent single-row histories.
- `tools/hy4_flash/check_dfly_tree.py` runs paired requests in a single process. Supply `--cases` with a JSON list of objects containing a unique `name` and token arrays `prompt`, `interrupt` and `followup`. Append the plain engine command after `--`, including `--serve`, a conversation cache with at least two slots and sufficient context. The harness uses greedy generation and excludes EOS. The first answer is parked, another request intervenes, and the second turn must resume strictly inside the first answer. The report counts repeated captures per width within each turn. Scratch growth, a new prompt, a change of execution mode or crossing the sparse-attention boundary may require a fresh graph.
- Throughput divides generated tokens after the first by wall time after the first. Tau includes the bonus token and ordinary one-row steps. An allocated 262144-token context alone gives no evidence at that depth.
