# Tasks — Scaling LLM Training with PyTorch DDP

Progress log for `ASSIGNMENT.md`. Update checkboxes and the **Log** section as work happens.
Legend: `[ ]` not started · `[~]` in progress · `[x]` done · `[!]` blocked

Last updated: 2026-07-25

---

## Part 1 — Container Image

- [x] Reuse/build `Dockerfile` and push image to Nebius Container Registry
  (`cr.<region>.nebius.cloud/<registry-id>/nebius-trainer:v1`)
- [x] Confirm image is pullable from the mk8s cluster's registry (node-sa +
      group viewer role wired up; both training runs pulled it successfully)
- [x] Record final `image_id` for use in `train_job_ddp.yaml`

**Status:** Docker Desktop confirmed working (native Windows + WSL2
integration). Image built locally as `nebius-trainer:v1`. **Gotcha found the
hard way:** Nebius registry push URLs need the **bare registry ID** (just
drop the `registry-` prefix, keep the rest, e.g. `registry-e00whccewnz4sg9z8w`
→ `e00whccewnz4sg9z8w`) — the old homework's `debugging.md` had already
documented this exact pitfall (`Wrong registry URL format — registry- prefix
not used in URL — Bare ID only`), just missed it (and mis-stripped it once)
on the first couple of tries. Image pushed to
`cr.eu-north1.nebius.cloud/e00whccewnz4sg9z8w/nebius-trainer:v1` (registry
`ariel-mitiushkin-registry`, project `tlv-pe-hw3` — see Part 2 for why the
project changed from the original plan).

---

## Part 2 — Kubernetes Cluster & Node Group

**Final target project:** `tlv-pe-hw3` (`project-e00z7k2gpr006dt0j7yqhk`),
tenant `tenant-e00spm0smz8kvpxn83` (the shared academy tenant — see the
"Project saga" note below for why). This is a shared, multi-student project
(other students' own clusters — e.g. `misha-antonenko-cluster` — already
coexist here); all resources below are separately, clearly named as mine and
don't touch anyone else's.

- [x] Create mk8s cluster — `ariel-mitiushkin-ddp-cluster`
      (`mk8scluster-e00n8vwbh7e1cfkcsm`), k8s 1.31, existing default subnet
      `vpcsubnet-e00pbrc4g7xgymhsz8`. State `RUNNING` immediately.
- [x] Service account `ariel-mitiushkin-node-sa` (`serviceaccount-e00wv2qp0837azrv1e`)
- [x] Container registry `ariel-mitiushkin-registry` (`registry-e00whccewnz4sg9z8w`,
      FQDN `cr.eu-north1.nebius.cloud`)
- [x] IAM group `ariel-registry-pullers` (`group-e00e2f8dft13ndpm52`) granted
      `viewer` role on the registry; node-sa added as member (Nebius requires
      the role on a **group**, not directly on a service account — matches the
      `tlv-mlops-hw1-sa` pattern from the reference repo)
- [x] Node group `ariel-h100-ddp-nodegroup` (`mk8snodegroup-e00e4cvbgkp2z2rsg3`):
      4 nodes, `gpu-h100-sxm` (H100 NVLink), preset `1gpu-16vcpu-200gb`, public
      IPv4 enabled, SSH key (`id_ed25519_nebius.pub`) via cloud-init, driver
      preset `cuda12.8` — **all 4 nodes `Ready`**, no quota errors this time.
- [x] Verified `kubectl get nodes` — 4/4 `Ready`, k8s `v1.31.9`
- [x] Downloaded kubeconfig (`nebius mk8s cluster get-credentials --external`),
      context `nebius-mk8s-ariel-mitiushkin-ddp-cluster-e00n8vwbh7e1cfkcsm`
- [x] `sky check kubernetes` — context shows `enabled`
- [x] Exported node-group config → **`mk8s-ng-config.json`** (repo root).
      Note: `nebius ... --format json 2>&1 | jq ...` mixes the CLI's stderr
      deprecation-warning text into the piped JSON and corrupts it — must
      omit `2>&1` (or redirect stderr to `/dev/null`) before piping to `jq`.

### Project saga (why this isn't the personal-tenant project anymore)

1. First created cluster + 4x H100 node group in **your personal tenant's**
   `default-project-eu-north1` (`project-e00zf77jpr00p8gvzzrwpc`). Hit a hard
   wall: personal tenant's public-IPv4 quota is **3 per region** (account
   default), so only 3/4 nodes came up (`ResourceExhausted`,
   `vpc.ipv4-address.public.count`). Confirmed this is a real ceiling, not
   something `nebius quotas quota-allowance create` can raise — that command
   only re-distributes an existing tenant pool across projects, it can't grow
   the pool itself.
2. Considered switching to `tlv-mlops-hw1` (your own project from the
   previous homework, same shared academy tenant, which has a **70** public-IP
   quota) — but got `PermissionDenied` creating anything there. Your write
   access to that project appears to have been revoked/rotated after the
   previous homework closed (a "current homework only" access model).
3. Tested `tlv-pe-hw3` (a currently-active project in the same academy
   tenant) — create permission works, same generous tenant-wide IP quota.
   **You confirmed:** use it anyway, with clearly-separated, own-named
   resources (not `tlv-mlops-hw2`, which had another student's live cluster
   in it — ruled out earlier for the same reason).
4. **Tore down** everything in the personal-tenant project to stop billing:
   node group, cluster deleted (confirmed via CLI, `status: OK`). Registry
   deletion failed (`FailedPrecondition: remove all artifacts first`) and
   artifact deletion also failed on retry — low priority (storage-only cost,
   no GPUs), left as a manual Nebius Console cleanup item if you want it gone.

**Status:** Part 2 fully complete. Cluster running, all 4 H100 nodes ready,
kubeconfig fetched, SkyPilot connected, `mk8s-ng-config.json` exported.

---

## Part 3 — DDP Training: Experiments and Analysis

### 3.0 Code changes (in this repo)

- [x] **Update `train.py` `GPT2Config` to GPT-2 Large** — done:
  - `n_layer`: 12 → **36**
  - `n_embd`: 768 → **1280**
  - `n_head`: 12 → **20**
  - `n_positions`: 512 → **1024**
- [x] Fill in `train_job_ddp.yaml` placeholders:
  - `resources.infra: k8s/nebius-mk8s-ariel-mitiushkin-ddp-cluster-e00n8vwbh7e1cfkcsm`
  - `resources.image_id: docker:cr.eu-north1.nebius.cloud/e00whccewnz4sg9z8w/nebius-trainer:v1`

**Status:** `train.py` GPT-2 Large config applied, `train_job_ddp.yaml` fully
filled in, batch size finalized at **16** after the probe (see step 2 below).

### 3.1 Experiment steps

- [x] **Step 1 — Verify config.** Launched probe job (`ariel-ddp-probe`
      sky cluster) at batch=1 — `[Comm] Trainable parameters: 774,030,080`
      (~774M, matches "approximately 750M" GPT-2 Large expectation). Full
      job completed cleanly (loss 11.02 → 8.69, final eval_loss 7.748).
- [x] **Step 2 — Max batch size probe.** Tested (not strictly sequential,
      jumped for speed since 1 was trivially easy):
      - batch=1 → OK (full run completed)
      - batch=16 → OK (ran past step 140+ with loss decreasing, cancelled
        early — no need to finish, memory footprint doesn't grow with steps)
      - batch=64 → **OOM** (`CUDA out of memory. Tried to allocate 640 MiB`,
        79.19 GiB total, only 264 MiB free)
      - batch=32 → **OOM** (fails at step 1 during `ForCausalLMLoss`'s
        `logits.float()` cast — the fp32 upcast of the `[32, 512, 50257]`
        logits tensor alone is ~3.3GB, tips it over)
      - **Max per-device batch size: 16.** Used for all subsequent runs.
      - Hit two unrelated infra hiccups during probing (not batch-size
        related): a stale-port `EADDRINUSE` on 29500 from cancelling a job
        mid-flight (fixed by resubmitting), and one transient
        `i/o timeout` reaching the k8s API server (fixed by retrying).
- [x] **Step 3 — 1-GPU run.** `num_nodes: 1`, batch=16, via `sky exec
      ariel-ddp-probe train_job_ddp.yaml` (same content as
      `config/train_job_1gpu.yaml`, created after) — **completed**. 500/500
      steps, loss 11.02 → 8.55 (final logged step), final `eval_loss: 6.975`,
      `eval_samples_per_second: 177.9`. Copied to `logs/1gpu_log.txt`.
      Torn down (`sky down -y ariel-ddp-probe`) afterward to free its node —
      it was blocking the 4-GPU run from getting all 4 nodes simultaneously.
- [x] **Step 4 — 4-GPU DDP run.** `num_nodes: 4`, identical settings
      (`config/train_job_4gpu.yaml`), sky cluster `ariel-ddp-4gpu` —
      **completed**. 500/500 steps, `train_runtime: 2569s`, final
      `eval_loss: 6.803`. Copied to `logs/4gpu_log.txt` (using only the
      full re-streamed log from the reattach — see hiccups below, avoided
      double-counting steps from the two log segments).
      **Headline finding:** communication dominates — `avg_step_time_s`
      steady-state median 5.098s, of which the `[Comm] Communication
      summary`'s measured `avg comm time/optimizer step` (4.791s) accounts
      for ~98.9% of the gap versus the 1-GPU's ideal compute-only step time
      (0.2555s). `[NCCL] NET/IB: No device found` confirms no InfiniBand —
      NCCL fell back to plain TCP sockets, GPU Direct RDMA disabled.
      Effective measured bandwidth ≈0.646 GB/s. Full analysis in `report.md`
      sections 8–9. Net result: 4-GPU training is **~8.5× slower**
      wall-clock than 1-GPU (2569s vs 302s), though 4-GPU **inference**
      is 3.82× *faster* (680 vs 178 samples/sec) since eval has no
      gradient sync to bottleneck it.
      Infra hiccups hit along the way (none batch/OOM-related): (a) two
      failed provision attempts due to the 1-GPU cluster still holding a
      node (fixed by `sky down -y ariel-ddp-probe` first), (b) local log
      streaming disconnected mid-run at step 223/500 — job kept running
      remotely, confirmed via `sky queue` (`STATUS: RUNNING`) and
      recovered by reattaching with `sky logs ariel-ddp-4gpu 1` (which
      re-streams from the beginning, not just the gap — had to use *only*
      that reattached log, not a concatenation, to avoid duplicate step
      counts), (c) a transient API `i/o timeout` on the final node-group
      delete call (delete had actually already gone through server-side,
      confirmed via `get` showing `state: DELETING`).
- [x] **Step 5 — Loss vs. steps graph** (both runs overlaid) → `graphs/loss_vs_steps.png`
- [x] **Step 6 — Training throughput table** → `report.md` §5
- [x] **Step 7 — Inference throughput table** → `report.md` §6
- [x] **Step 8 — Loss vs. time graph** (steps → wall-clock time, both runs overlaid) → `graphs/loss_vs_time.png`
- [x] **Step 9 — "Did DDP improve performance?"** → `report.md` §8 (no — 8.5× slower
      training, comm-bound; but 3.82× faster inference, embarrassingly parallel)
- [x] **Step 10 — Options for improvement** → `report.md` §9 (InfiniBand/RDMA,
      bf16 gradient compression, gradient accumulation, bucket tuning, comm/compute
      overlap, and why FSDP/ZeRO is *not* recommended for this bandwidth-bound case)

**Status: Part 3 fully complete.**

---

## Deliverables / Submission Layout

Target: `<your-name>-ddp-final/` (or flat layout)

- [x] `mk8s-ng-config.json` (repo root)
- [x] `report.md` (all graphs, tables, Q&A from Part 3)
- [x] `logs/1gpu_log.txt`
- [x] `logs/4gpu_log.txt`
- [x] `config/train_job_1gpu.yaml` (`num_nodes: 1`, batch=16)
- [x] `config/train_job_4gpu.yaml` (identical except `num_nodes: 4`)
- [x] `graphs/loss_vs_steps.png`, `graphs/loss_vs_time.png`

**Status: All deliverables present.** Layout is flat-ish (root + `logs/`,
`config/`, `graphs/` subdirs), matching the assignment's allowed layouts.

---

## Report Contents Checklist (for `report.md`)

- [x] 1. Max per-device batch size + probe method
- [x] 2. Model verification (GPT-2 Large config + `[Comm] Trainable parameters` ≈750M)
- [x] 3. Loss-vs-steps graph (both runs)
- [x] 4. Loss-vs-time graph (both runs)
- [x] 5. Training throughput table
- [x] 6. Inference throughput table
- [x] 7. Communication numbers table (total comm time/bytes, avg per all-reduce,
      avg per optimizer step, theoretical grad payload)
- [x] 8. "Did DDP improve performance?" reasoned answer
- [x] 9. Options for improvement, justified with measured numbers

**Status: report.md complete, all 9 required sections present.**

---

## Blockers / Needs User Action

- [x] ~~Nebius CLI / `sky` CLI access~~ — **RESOLVED.** Neither CLI runs natively
      on Windows (`sky` needs the POSIX `resource` module; Nebius only documents
      Ubuntu/macOS). Both are installed and working inside **WSL Ubuntu**
      (`sky` 0.12.3.post1 pip-installed; `nebius` CLI was already present at
      `~/.nebius/bin/nebius` from the previous homework, profile
      `ArielMitiushkin` authenticated and active).
- [x] ~~No live mk8s cluster/node group~~ — created, used for both runs, and
      **fully torn down**: node group deleted (confirmed empty via
      `node-group list`), cluster deleted (`status: OK`). **H100 billing has
      stopped.**
- [x] ~~Registry storage cleanup~~ — **DONE.** Both `ariel-mitiushkin-registry`
      (`tlv-pe-hw3`) and the orphaned `nebius-trainer-registry` (personal
      tenant) had their image artifacts (index + 2 manifests each — index had
      to be deleted first, it's the parent referencing the two manifests, or
      delete fails with `FailedPrecondition: resources depend on the
      artifact`) and then the registries themselves fully deleted. **No
      storage billing remains either.**

**All commands for this project from now on must run via `wsl -d Ubuntu -- bash -lc '...'`**
(single-quoted, so WSL's bash — not the outer Windows shell — expands `$HOME`/`$PATH`),
with `export PATH="$HOME/.nebius/bin:$HOME/.local/bin:$PATH"` prefixed (nebius
CLI + sky CLI both live outside the default non-login-shell PATH).

---

## Log

- 2026-07-24 — Read `ASSIGNMENT.md`, `train.py`, `train_job_ddp.yaml`, `Dockerfile`.
  Confirmed repo currently only has the 4 starter files; no infra, logs, config
  variants, or report exist yet. Created this `tasks.md` to track progress.
  Identified two concrete pending code edits: GPT-2 Large config in `train.py`
  and placeholder values in `train_job_ddp.yaml`.
- 2026-07-24 — Investigated the two infra blockers. Found `nebius`/`sky` CLIs
  don't run on native Windows; found both already usable inside WSL Ubuntu
  (`sky` newly pip-installed, `nebius` pre-existing and authenticated from the
  prior homework). Found `/mnt/d/NEBIUS/nebius-academy-ddp/` — the previous
  assignment's repo, including its own `mk8s-ng-config.json`, `train.py`,
  `train_job.yaml`, `training_log.txt`, and a `Cleanup.md` documenting a
  deliberate teardown of the old cluster/node-group/registry after that
  homework (to stop GPU billing). Confirmed via `nebius mk8s cluster list`
  that no cluster currently exists in the old project (`tlv-mlops-hw1`,
  `project-e00c729vpr00z8297rnt5s`, tenant `tenant-e00spm0smz8kvpxn83`,
  region `eu-north1`). Account has 3 tenants and ~10+ projects total across
  them — need user input on which project to use for this assignment's new
  cluster before creating anything (billable action).
- 2026-07-25 — Completed the full assignment. Built and provisioned
  infrastructure in `tlv-pe-hw3` after the personal tenant hit a hard
  public-IP quota wall (3/region) and `tlv-mlops-hw1` denied write access
  (see Part 2's "Project saga"). Ran the max-batch-size probe (16, both 32
  and 64 OOM), the 1-GPU baseline (302s, eval_loss 6.975), and the 4-GPU DDP
  run (2569s, eval_loss 6.803) — recovering from a log-streaming disconnect
  on the latter via `sky logs` reattachment. Parsed both logs with a Python
  script (matplotlib) to produce `graphs/loss_vs_steps.png` and
  `graphs/loss_vs_time.png`, and to compute exact throughput/communication
  numbers. Wrote `report.md` covering all 9 required sections — headline
  finding: DDP training was ~8.5× *slower* than 1-GPU (not faster), almost
  entirely explained (98.9% of the step-time gap) by measured NCCL
  communication time, itself caused by no InfiniBand being available
  (`NET/IB: No device found`, fell back to plain TCP sockets). DDP
  *inference*, by contrast, was 3.82× faster (no gradient sync needed).
  Tore down the node group and cluster immediately after both runs were
  captured — H100 billing has stopped. All submission deliverables are now
  present: `mk8s-ng-config.json`, `report.md`, `logs/1gpu_log.txt`,
  `logs/4gpu_log.txt`, `config/train_job_1gpu.yaml`,
  `config/train_job_4gpu.yaml`, `graphs/*.png`. Committed and pushed to
  GitHub (`Aikidosan/Inference-Distributed-Data-Parallel`, commit `8abecce`).
- 2026-07-25 — **Full Nebius-side cleanup at user request.** Swept both
  projects (`tlv-pe-hw3` and the personal-tenant `default-project-eu-north1`)
  for anything still billable: clusters, node groups, compute instances,
  disks, static/floating IPs, and registries. Clusters/node groups were
  already gone from the earlier teardown; instances, disks, and static IPs
  came back completely empty in both projects (confirming the mk8s
  node-group deletion had already released its ephemeral VMs, boot disks,
  and public IPs cleanly — nothing orphaned there). The two remaining
  registries (`ariel-mitiushkin-registry` in `tlv-pe-hw3`, and the orphaned
  `nebius-trainer-registry` in the personal tenant) still held their pushed
  image layers (~9GB each, storage-cost only). Deleted all image artifacts
  in both — each registry had 3 artifacts: an OCI image index (tagged `v1`,
  the parent) plus two manifests; the index had to be deleted *first* or
  `registry image delete` fails with `FailedPrecondition: resources depend
  on the artifact` — then deleted both registries themselves. Also checked
  `nebius applications list` or equivalent AI-Services deployments — none
  were ever created this session (only the local, non-billed SkyPilot API
  server was used). **Result: zero billable Nebius resources remain in
  either project.** Left-over IAM objects (`ariel-mitiushkin-node-sa`
  service account, `ariel-registry-pullers` group) are free and were left
  in place — not applicable to a "stop billing" cleanup.
