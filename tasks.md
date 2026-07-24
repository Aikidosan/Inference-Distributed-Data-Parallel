# Tasks — Scaling LLM Training with PyTorch DDP

Progress log for `ASSIGNMENT.md`. Update checkboxes and the **Log** section as work happens.
Legend: `[ ]` not started · `[~]` in progress · `[x]` done · `[!]` blocked

Last updated: 2026-07-24

---

## Part 1 — Container Image

- [ ] Reuse/build `Dockerfile` and push image to Nebius Container Registry
  (`cr.<region>.nebius.cloud/<registry-id>/nebius-trainer:v1`)
- [ ] Confirm image is pullable from the mk8s cluster's registry
- [ ] Record final `image_id` for use in `train_job_ddp.yaml`

**Status:** `Dockerfile` present at repo root, unmodified from reference. Not yet built/pushed (requires Nebius CLI/registry access — outside this workspace).

---

## Part 2 — Kubernetes Cluster & Node Group

- [ ] Create/reuse mk8s cluster in Nebius Cloud Console
- [ ] Create node group: 4 nodes, NVIDIA H100 NVLink, public IPv4 enabled,
      SSH key set, service account `node-sa`
- [ ] Wait for cluster **Running**, verify `kubectl get nodes` shows 4 `Ready` nodes
- [ ] Download kubeconfig, confirm connectivity
- [ ] Connect SkyPilot (`sky check kubernetes`)
- [ ] Export node-group config: `nebius mk8s node-group get --id <id> --format json | jq '{metadata, spec}'`
      → save as **`mk8s-ng-config.json`**

**Status:** Not started. Requires Nebius Cloud Console / CLI access.

---

## Part 3 — DDP Training: Experiments and Analysis

### 3.0 Code changes (in this repo)

- [ ] **Update `train.py` `GPT2Config` to GPT-2 Large** (currently base/124M):
  - `n_layer`: 12 → **36**
  - `n_embd`: 768 → **1280**
  - `n_head`: 12 → **20**
  - `n_positions`: 512 → **1024**
- [ ] Fill in `train_job_ddp.yaml` placeholders: `resources.infra` (cluster name),
      `resources.image_id` (pushed image from Part 1)

**Status:** `train.py:164-172` still has the base GPT-2 config — **not yet updated**. `train_job_ddp.yaml:7,9` still has `<PUT_YOUR_CLUSTER_NAME_HERE>` / `<PUT_YOUR_IMAGE_ID_HERE>` placeholders.

### 3.1 Experiment steps

- [ ] **Step 1 — Verify config.** Run short startup test, confirm
      `[Comm] Trainable parameters:` line shows ~750M
- [ ] **Step 2 — Max batch size probe.** `num_nodes: 1`, double
      `PER_DEVICE_TRAIN_BATCH_SIZE` (powers of 2) until OOM; record largest
      value that succeeds
- [ ] **Step 3 — 1-GPU run.** `num_nodes: 1`, full training run at max batch
      size → save full log as `logs/1gpu_log.txt`
- [ ] **Step 4 — 4-GPU DDP run.** `num_nodes: 4`, identical settings → save
      full log as `logs/4gpu_log.txt` (must include `[NCCL]` init lines)
- [ ] **Step 5 — Loss vs. steps graph** (both runs overlaid)
- [ ] **Step 6 — Training throughput table** (`train_runtime`,
      `train_samples_per_second`, `train_steps_per_second`, avg `[Comm]` step time)
- [ ] **Step 7 — Inference throughput table** (`eval_samples_per_second`, `eval_runtime`, `eval_loss`)
- [ ] **Step 8 — Loss vs. time graph** (steps → wall-clock time, both runs overlaid)
- [ ] **Step 9 — "Did DDP improve performance?"** written analysis (speedup vs. ideal 4×, gap explanation)
- [ ] **Step 10 — Options for improvement** write-up, tied to measured bytes/time

**Status:** Not started — depends on Part 1/2 infra being live and 3.0 code changes being applied first.

---

## Deliverables / Submission Layout

Target: `<your-name>-ddp-final/` (or flat layout)

- [ ] `mk8s-ng-config.json`
- [ ] `report.md` or `report.pdf` (all graphs, tables, Q&A from Part 3)
- [ ] `logs/1gpu_log.txt`
- [ ] `logs/4gpu_log.txt`
- [ ] `config/train_job_1gpu.yaml` (`num_nodes: 1`, chosen batch size, image ID, cluster name)
- [ ] `config/train_job_4gpu.yaml` (identical except `num_nodes: 4`)

**Status:** None of these exist yet in the repo.

---

## Report Contents Checklist (for `report.md`)

- [ ] 1. Max per-device batch size + probe method
- [ ] 2. Model verification (GPT-2 Large config + `[Comm] Trainable parameters` ≈750M)
- [ ] 3. Loss-vs-steps graph (both runs)
- [ ] 4. Loss-vs-time graph (both runs)
- [ ] 5. Training throughput table
- [ ] 6. Inference throughput table
- [ ] 7. Communication numbers table (total comm time/bytes, avg per all-reduce,
      avg per optimizer step, theoretical grad payload)
- [ ] 8. "Did DDP improve performance?" reasoned answer
- [ ] 9. Options for improvement, justified with measured numbers

---

## Blockers / Needs User Action

- [!] Nebius Cloud Console / CLI access needed for Part 1 (registry push) and Part 2
      (cluster + node group) — not doable from this local workspace alone.
- [!] `sky` CLI + live cluster needed to actually launch jobs for Part 3 experiments.

---

## Log

- 2026-07-24 — Read `ASSIGNMENT.md`, `train.py`, `train_job_ddp.yaml`, `Dockerfile`.
  Confirmed repo currently only has the 4 starter files; no infra, logs, config
  variants, or report exist yet. Created this `tasks.md` to track progress.
  Identified two concrete pending code edits: GPT-2 Large config in `train.py`
  and placeholder values in `train_job_ddp.yaml`.
