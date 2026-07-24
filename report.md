# Report — Scaling GPT-2 Large Training with PyTorch DDP on Nebius Cloud

**Author:** Ariel Mitiushkin
**Cluster:** `ariel-mitiushkin-ddp-cluster` (mk8s, project `tlv-pe-hw3`, region `eu-north1`), 4× node group `ariel-h100-ddp-nodegroup` (`gpu-h100-sxm`, 1× H100 per node, public IPv4, service account `ariel-mitiushkin-node-sa`)

---

## 1. Maximum per-device batch size

**Result: `PER_DEVICE_TRAIN_BATCH_SIZE = 16`** is the largest power-of-2 value that runs successfully on a single H100 for GPT-2 Large at `BLOCK_SIZE=512`.

**How it was found:** with `num_nodes: 1`, short probe jobs were launched via `sky exec` on a warm SkyPilot cluster, watching each job's startup log for either an early CUDA OOM traceback or successful loss-printing steps (no need to run all 500 steps to know a batch size fits/fails — OOM, if it happens, happens on the very first step). Probed values (not strictly sequential, since batch=1 was trivially safe and jumping ahead saved time):

| Batch size | Result |
|---|---|
| 1 | ✅ Full run completed (used for Part 3 Step 1 config verification) |
| 16 | ✅ Ran past step 140+ with loss decreasing steadily; cancelled early (memory footprint doesn't grow across steps for fixed batch size, so partial confirmation is sufficient) |
| 64 | ❌ OOM at step 1 — `CUDA out of memory. Tried to allocate 640.00 MiB. GPU 0 has a total capacity of 79.19 GiB of which 264.50 MiB is free.` |
| 32 | ❌ OOM at step 1 — fails inside `ForCausalLMLoss`'s `logits.float()` upcast; the `[32, 512, 50257]` fp32 logits tensor alone needs ~3.3 GB, which tips total memory over the limit: `Tried to allocate 3.07 GiB ... 2.20 GiB is free.` |

32 and 64 both fail, 16 succeeds — so 16 is the confirmed maximum. This batch size was used, unchanged, for both the 1-GPU and 4-GPU deliverable runs.

---

## 2. Model verification — GPT-2 Large

`train.py`'s `GPT2Config` was updated to the GPT-2 Large row of Table 2 in the original GPT-2 paper:

```python
config = GPT2Config(
    vocab_size=50257,
    n_positions=1024,   # standard GPT-2 context window
    n_embd=1280,         # GPT-2 Large
    n_layer=36,          # GPT-2 Large
    n_head=20,           # GPT-2 Large
    bos_token_id=50256,
    eos_token_id=50256,
)
```

Startup log confirmation (identical in both the 1-GPU and 4-GPU logs, since it's the same architecture):

```
[Comm] Trainable parameters: 774,030,080
[Comm] Theoretical grad payload / step (fp32): 3,096,120,320 bytes
```

774,030,080 ≈ **774M parameters** — matches the "approximately 750M" expectation for GPT-2 Large (the paper's own reported ~762M and this implementation's exact count both fall in the same range; small differences come from exact embedding/tying conventions).

---

## 3. Loss vs. Steps

![Loss vs steps](graphs/loss_vs_steps.png)

Both curves fall from ~11.0 to the 7.5–7.7 range over 500 steps. The 4-GPU curve sits consistently *below* the 1-GPU curve step-for-step — expected, since with the same per-device batch (16) but `world_size=4`, the 4-GPU run's *global* batch per optimizer step is 64 vs. 16, giving a less noisy, more representative gradient estimate at every step (visible directly in the `epoch` field: after 500 steps the 4-GPU run has covered ~6.76 epochs of data vs. ~1.70 for 1-GPU — a ~4× ratio, exactly matching the global-batch-size difference).

## 4. Loss vs. Time (fair comparison)

![Loss vs time](graphs/loss_vs_time.png)

Converting steps → wall-clock time using each run's actual `train_runtime` (302 s for 1-GPU, 2569 s for 4-GPU) tells a completely different story than the steps-only graph. The 1-GPU run reaches its final loss plateau by **~300 seconds**. At that same 300-second mark, the 4-GPU run has barely progressed past its first ~55 steps and is still around loss ≈ 9–10. The 4-GPU run doesn't reach a comparable final loss until **~2500+ seconds** — over 8× longer.

---

## 5. Training throughput table

| Metric | 1-GPU | 4-GPU |
|---|---|---|
| `train_runtime` | 302 s | 2569 s |
| `train_samples_per_second` | 26.49 | 12.46 |
| `train_steps_per_second` | 1.655 | 0.195 |
| Avg step time — mean of all `[Comm]` log blocks | 0.452 s | 5.113 s |
| Avg step time — steady-state median (excludes periodic eval/checkpoint blocks) | 0.256 s | 5.098 s |

(The mean is inflated by periodic eval blocks, and especially by the step-250 block, which coincides with both a `eval_steps=50` evaluation *and* the `save_steps=250` checkpoint write — the latter alone takes ~24 s to write model shards to disk, producing the 7.78 s outlier visible in the 1-GPU `[Comm]` log at step 260. The median is a cleaner "pure training step" figure.)

## 6. Inference throughput table

Final `trainer.evaluate()` call after training completes:

| Metric | 1-GPU | 4-GPU |
|---|---|---|
| `eval_samples_per_second` | 177.862 | 680.116 |
| `eval_runtime` | 2.8055 s | 0.7337 s |
| `eval_loss` | 6.975 | 6.803 |

Inference is the one place DDP *does* deliver a strong win: **3.82× speedup** (680.1 / 177.9), i.e. 95.6% of the ideal 4× — because evaluation has no backward pass and no gradient all-reduce; the eval set is simply sharded across the 4 processes and each forward-passes its shard independently. This is genuinely embarrassingly parallel, unlike training.

## 7. Communication numbers table

From the `[Comm] Communication summary` block at the end of each log:

| Metric | 1-GPU | 4-GPU |
|---|---|---|
| Total measured comm time (s) | 0.0000 | 2395.5566 |
| Total measured comm bytes | 0 | 1,548,060,160,000 (~1.548 TB) |
| Avg comm time per all-reduce call (s) | 0.000000 | 0.044042 |
| Avg comm time per optimizer step (s) | 0.000000 | 4.791113 |
| Theoretical gradient payload per step (fp32) | 3,096,120,320 bytes (~3.10 GB) | 3,096,120,320 bytes (~3.10 GB) |
| Theoretical ring all-reduce bytes/GPU/step | 0 (world_size=1) | 4,644,180,480 bytes (~4.64 GB) |

(1-GPU shows zero comm because the timed DDP comm hook only registers when `world_size ≥ 2` — with a single GPU there is nothing to synchronize, exactly as the assignment prompt anticipates.)

---

## 8. Did DDP improve performance? Why or why not?

**No — for training, DDP made things dramatically worse, not better.** The 4-GPU run took **2569 s**, ~8.5× *longer* in wall-clock time than the 1-GPU run's 302 s, and even measured in throughput (not just time) it processed **fewer** samples per second (12.46 vs. 26.49) despite using 4× the hardware. Against the ideal linear-scaling target of 4× (i.e. ~105.96 samples/sec), the actual 4-GPU run achieved only **~11.8%** of ideal scaling efficiency — a net loss, not a speedup. The loss-vs-time graph (Section 4) makes this visually unambiguous: at any fixed wall-clock time up to ~2500 s, the 1-GPU run has *always* reached a lower loss than the 4-GPU run.

**Where the gap comes from — checked quantitatively, not just qualitatively:**

- *Ideal (compute-only) step time*, taken as the 1-GPU steady-state median (since each GPU in DDP does identical per-device compute to the 1-GPU case): **0.2555 s**.
- *Measured 4-GPU steady-state median step time*: **5.098 s**.
- *Gap*: 5.098 − 0.2555 = **4.843 s**.
- *Measured average communication time per optimizer step*, read directly from the `[Comm] Communication summary`: **4.791 s**.
- Measured communication time accounts for **4.791 / 4.843 ≈ 98.9%** of the observed gap between actual and ideal step time. The remaining ~1% is consistent with NCCL kernel-launch/synchronization overhead not captured by the bucket-level comm-hook timer. **The measured communication time fully explains the slowdown** — this is not a mystery, it is bandwidth-bound communication, measured and quantified.

**Why is communication this slow?** The `[NCCL]` initialization lines in `logs/4gpu_log.txt` show the root cause directly:

```
NCCL INFO NET/IB : No device found.
NCCL INFO NET/Socket : Using [0]eth0:10.4.27.75<0>
NCCL INFO NET/Socket : GPU Direct RDMA Disabled for HCA 0 'eth0'
NCCL INFO Channel 00/0 : 0[0] -> 1[0] [receive] via NET/Socket/0
```

No InfiniBand device is present, so NCCL falls back to plain TCP sockets over the node's virtual Ethernet interface, with GPU Direct RDMA explicitly disabled. The measured effective bandwidth confirms this: 1,548,060,160,000 bytes / 2395.5566 s ≈ **0.646 GB/s (~5.2 Gbps)** — orders of magnitude below intra-node NVLink (600+ GB/s) and well below a dedicated InfiniBand fabric (tens of GB/s). Crucially, **NVLink only applies *within* a single physical server**; our 4-node node group is 4 *separate* single-GPU machines, so there was never any NVLink path available for gradient sync in the first place — only whatever the underlying cluster network provides, which here is a modest, non-RDMA virtual NIC. Every step's ~3.1 GB gradient payload must cross that link, and at ~0.65 GB/s that alone takes multiple seconds — dwarfing the ~0.26 s of actual GPU compute per step.

---

## 9. Options for improvement

Ranked by expected impact, tied back to the measured numbers above:

1. **Fast inter-node interconnect (InfiniBand/RDMA).** This is the dominant bottleneck (98.9% of the gap), so it's the highest-leverage fix. Nebius offers H100 SXM node groups with InfiniBand designed for genuine multi-node training (as opposed to bolting together 4 independent 1-GPU nodes on a plain virtual network, as this exercise's node group was configured for the 4-GPU DDP case). Moving effective bandwidth from ~0.65 GB/s to the tens-of-GB/s an InfiniBand fabric provides would cut communication time by roughly one to two orders of magnitude — enough to make the 4× GPU count actually pay off in training throughput, not just inference throughput.

2. **Gradient compression via bf16/fp16 all-reduce.** The current comm hook and theoretical payload figures assume **fp32** gradients (`num_params × 4 bytes` = 3.1 GB). `train.py` already trains in bf16 (`bf16=True`), but PyTorch's default DDP comm hook still all-reduces gradients in fp32. Switching to a `bf16_compress_hook` (or `fp16_compress_hook`) would roughly **halve** the payload to ~1.55 GB, and — since the run is bandwidth-bound, not latency-bound (the measured 0.044 s/all-reduce-call vs. 4.79 s/step shows most time is bytes-on-the-wire, not call overhead) — should roughly halve the measured comm time too. This is a software-only change with no hardware upgrade needed.

3. **Gradient accumulation.** Accumulating gradients over K micro-batches before each all-reduce amortizes the fixed ~4.79 s/sync cost over K× more compute per sync, directly improving the compute:comm ratio without needing more GPU memory (we're already memory-capped at batch=16 per device). E.g. `GRADIENT_ACCUMULATION_STEPS=4` would keep the same effective global batch growth pattern but reduce the number of all-reduces (and hence total comm time) by ~4×, at the cost of 4× fewer optimizer steps for the same data volume — a direct, measurable trade against the current 2395 s of total measured comm time.

4. **Larger DDP bucket sizes.** With `world_size=4`, `avg_step_time_s` includes many separate all-reduce calls per step (bucketed gradient sync). Larger buckets (fewer, bigger calls) typically achieve better sustained throughput over TCP by amortizing fixed per-call overhead — though given the run is clearly bandwidth-bound rather than call-overhead-bound (aggregate bytes, not call count, dominates), this likely offers a smaller win than options 1–3.

5. **Communication/computation overlap** (already partially present via PyTorch DDP's default bucketed backward-pass overlap). With comm this slow (4.79 s) relative to compute (0.26 s), even perfect overlap can only hide ~0.26 s of the 4.79 s inside the backward pass — the network remains the bottleneck regardless. This becomes much more valuable *after* fixing the interconnect (option 1), once compute and comm times are closer in magnitude.

6. **FSDP / ZeRO-style sharding — not recommended here.** These techniques reduce *per-GPU memory* by sharding parameters/optimizer state, but typically *increase* total communication volume (e.g. ZeRO-3 adds parameter all-gathers on every forward pass, on top of gradient sync). Our bottleneck is bandwidth, not memory — batch=16 already fits comfortably, and the failure mode we hit (batch 32/64 OOM) is a separate, memory-side constraint unrelated to the DDP communication problem. Applying FSDP/ZeRO on this same slow network would very likely make the communication bottleneck *worse*, not better, unless paired with fixing the interconnect first.
