# Bench baseline

Reference numbers for `lingyun bench <depth>` (LY-Net v1, threads 1, model
`models/lingyun-model.ly1`) measured on the BENCH sandbox (x86_64, release
build). Node counts are deterministic only with `threads = 1`; Lazy SMP runs
(`bench <depth> 4`) vary between runs. Time varies by a few milliseconds.

| Commit | Depth | Nodes | Time |
|---|---|---|---|
| `6a1888e` | 10 | 382236 | ~225-236 ms |
| `6a1888e` | 12 | 1182805 | ~780 ms |

Notes:

- Always rebuild before measuring: after pushing `src/` to the sandbox, run
  `touch` on a source file (or `cargo clean -p lingyun`) so cargo does not
  reuse a stale binary.
- A change is accepted only when the depth-10 node count is strictly lower
  than the baseline above (and depth 12 does not regress).
