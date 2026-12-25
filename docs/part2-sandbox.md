# Part 2: sandbox

One gVisor container per attempt (`rlsandbox/sandbox/docker.py`), with five tools on top
(`tools.py`): `list_files`, `read_file`, `write_file`, `run_command`, `submit`.

Needs the image locally: `docker pull` the `DEFAULT_IMAGE` in `rlsandbox/tasks/schema.py` (pinned by digest). Sandboxes start with `--pull=never`.

## Isolation

`runsc` runtime with no fallback, no network, uid 1000, no capabilities, read-only root,
size-capped tmpfs for `/workspace` and `/tmp`, CPU, memory and pid limits, no host environment.
Only `task.files` may be copied in, never the reference or the hidden cases.

## What gVisor changed in the design

- `docker cp` fails with a read-only root and tmpfs, so files go through `docker exec` and stdin.
- Reaching the container's pid or memory cap kills the whole sandbox. Lower `ulimit`s are set on each
  model command, so a fork bomb or a memory hog normally gets an ordinary error instead.
- Processes left running by a command are killed when it returns. The container's main process has a
  separate user, so the model cannot kill it.
- A command can stop the in-container `timeout`, so the host has a second deadline that destroys the container.

## Results and errors

- Anything the model causes is a result: exit code, `timed_out`, `truncated`, `sandbox_died`, `invalid`.
- `SandboxError` means the infrastructure failed and must never be scored.
- `Toolbox.log` records every call with timestamps, for the process reward in part 7.
- `export()` returns the workspace's regular text files. Treat them as untrusted.

## Capacity

`experiments/sandbox_capacity.py`, one run on the laptop (16 threads, 15 GB RAM):

| sandboxes | start all | one test run in each | remove all | RAM each |
|---|---|---|---|---|
| 1 | 0.5 s | 0.2 s | 0.2 s | 31 MB |
| 16 | 2.3 s | 0.4 s | 0.9 s | 39 MB |
| 64 | 8.8 s | 1.8 s | 3.3 s | 20 MB |

RAM is the drop in the host's available memory while idle, so it is approximate. No warm pool for now.
Limits are per sandbox: 64 sandboxes using their full 512 MB would not fit in this machine's memory.

The table is from a single run with the GPU idle, taken before leftover-process cleanup added one more
short `exec` per command.

## Carry forward

- `sandbox_died` covers deaths caused by the model and by the host. Host-caused ones must be retried or
  dropped before training scores them (part 6).
- The host deadline is the command timeout plus 5 s. Re-measure latency with the GPU busy (part 4).
- The 384 MB per-process limit is on address space, which may break threaded numeric libraries later.
