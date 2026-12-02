# Krea 2 RL plan with ComfyUI inference

Start a **fresh SIFR run at RL step 0** from [name-of-lora-000008.safetensors](./name-of-lora-000008.safetensors). ComfyUI on Modal generates every image you score. Ostris AI Toolkit applies your scores to the LoRA and exports the updated weights for the next ComfyUI round. Your first action as reviewer is to score a newly generated batch.

## 1. Set the starting point

| Item | Choice for this run |
|---|---|
| New run name | `krea2_comfy_rl_v1` with a fresh output directory, optimizer, EMA reference and round history |
| Seed adapter | Krea 2 Raw LoRA, rank 32, alpha 32, epoch 8, supervised step 4,120. The header contains 264 target modules. |
| Local file SHA-256 | `4ce3a21f2dd52c2fbe2bd794714d0141f0ec65b2970de343d70b2b72bfa795ef` |
| ComfyUI inference | Krea 2 Raw INT8 ConvRot diffusion model, Qwen3-VL 4B INT8 ConvRot text encoder and Qwen-Image VAE. Use this stack for review and evaluation. |
| Ostris optimization | The existing launcher uses Krea 2 Raw BF16 and its native text encoder. Treat this as a different numerical implementation. Verify adapter mapping, conditional predictions and latent decoding across workers in the smoke test before applying ratings. |
| Trainable weights | Transformer LoRA only, including its input, output and conditioning targets. Set `transformer_only: false`, `warmup_steps: 0`, and `datasets: []`. |

Verify the uploaded seed's digest. Load it at strength 1.0 and check both systems match all 264 adapter targets. Initialize the trainer's live and EMA weights from that adapter. Keep the source file as the baseline for the final comparison.

### Prepared inputs for the first review

- [API workflow](./krea2_comfy_rl_v1/round-000000000/workflow.api.json) and [editable ComfyUI workflow](./krea2_comfy_rl_v1/round-000000000/workflow.ui.json) both open on prompt 1, seed 1. The supplied graphs routed the sampler directly to node 5. The prepared copies route node 5 (Raw model) through node 9 (your LoRA at strength 1.0) into node 3 (sampler).
- [First batch](./krea2_comfy_rl_v1/round-000000000/requests.jsonl) contains 20 independent ComfyUI `POST /prompt` request bodies, one per line. Node 10 receives each of the five complete paragraphs from `prompts.txt`, in file order, including its `r1yal` trigger. The four seed values are 45862206397178, 45862206397179, 45862206397180 and 45862206397181 for every prompt. The first seed comes from the supplied sampler. Reusing the quartet makes variants reproducible.
- Place the diffusion model, encoder and VAE in their respective ComfyUI model directories and the seed adapter in `models/loras/`. Record the HF revision and hashes when provisioning. [Diffusion model](https://huggingface.co/Comfy-Org/Krea-2/blob/main/diffusion_models/krea2_raw_int8_convrot.safetensors) · [Text encoder](https://huggingface.co/Comfy-Org/Krea-2/blob/main/text_encoders/qwen3vl_4b_int8_convrot.safetensors) · [VAE](https://huggingface.co/Comfy-Org/Krea-2/blob/main/vae/qwen_image_vae.safetensors)

## 2. Build the ComfyUI handoff

**This is the implementation step before launch.** The current [SIFR trainer](./ai-toolkit/extensions_built_in/moss_image_sifr/trainer.py) calls AI Toolkit's sampler inside `_generate_round`. The [existing Modal launcher](./ai-toolkit/run_modal_krea2_sifr.py) starts that native path. A new run name alone would still use native sampling.

1. **Give the trainer a ComfyUI rollout backend.** Add a backend selector to the Krea 2 SIFR configuration. At each review boundary, export the current live LoRA in ComfyUI-loadable safetensors format. Use an immutable filename containing the run, completed step and adapter digest. A new filename also prevents ComfyUI from serving a cached adapter after an update. Set `rollout_policy: live` so the images show the latest weights. Keep the trainer's EMA reference for the drift penalty.
2. **Run the supplied graph on Modal.** Pin the ComfyUI revision and validate the nodes with `/object_info`. Use the prepared API graph and its 1024 × 1024, batch-one, 50-step Euler sampler with the simple scheduler, CFG 4 and denoise 1. Node 8 supplies zeroed positive conditioning on the negative branch. Node 12 saves the decoded PNG and node 13 saves the same sampler output as a ComfyUI latent file. Use the node 12 and 13 output locators from job history to associate each pair with its sample ID. [ComfyUI server API](https://docs.comfy.org/development/comfyui-server/comms_routes)
3. **Return the image and its exact training latent.** Branch the final sampler output to both VAE decode → PNG and lossless latent export. Map ComfyUI's output to the model-space tensor that Ostris expects, accounting for the pinned latent format's scale, channel means and standard deviations, and any singleton frame axis. At 1024² the trainer expects one finite `[1, 16, 128, 128]` tensor per image. Validate by decoding the imported tensor in Ostris and comparing it with the ComfyUI PNG. Re-encoding the PNG would produce a different training target.
4. **Connect the Modal workers.** Give the ComfyUI GPU worker and the Ostris training worker a shared named volume. Submit the graph to ComfyUI with `POST /prompt`, store its returned `prompt_id`, and check `/history/{prompt_id}` for completion and errors. Read one JSONL record per sample and submit it as a complete request. For later rounds, bind the new live adapter and generate a new manifest. Commit each worker's completed artifacts and reload the volume before the next worker reads them. Persist a sample ID, prompt group, seed, workflow hash, adapter hash and both artifact paths. Publish the round to the reviewer only after every pair validates, in the same order as the manifest. [ComfyUI server API](https://docs.comfy.org/development/comfyui-server/comms_routes)
5. **Release GPUs during human review.** Give the existing ratings page a CPU-backed Modal service that reads the committed round and accepts one complete score submission. Split the current blocking trainer loop at its round checkpoint. A submission starts one GPU update block, which restores that checkpoint and reads the scored latents. Use a per-run single-writer lock and a persisted round ID so a double-click or worker retry cannot apply the same ratings twice. Once the block commits, dispatch the next ComfyUI round.

## 3. Prove the handoff before the full run

Use a separate smoke-test run name. Generate two ComfyUI images for one prompt, check their latent round trips, submit two distinct test scores, apply one optimizer update, then generate a second round. Pass only when all of the following can be demonstrated:

- The original LoRA and the trainer's step-0 export produce matching fixed-seed outputs in the pinned ComfyUI graph within measured repeat-render tolerance. Disabling the LoRA changes the result on a representative prompt. Check the loader's mapped keys as well as the images.
- For each reviewed PNG, the corresponding imported latent decodes to that image within measured decoder/precision tolerance. A swapped image ID or adapter hash is rejected.
- The update produces finite loss and drift, changes the live LoRA tensors and gives the next round a new adapter digest. The ComfyUI job history identifies that new adapter.
- Restart once while ratings are pending and once after submission. The same pending images reappear, and the committed optimizer step advances exactly once.

Start production from the original adapter after the smoke test. Production round 1 gets fresh images and your own scores.

## 4. Run and score the production rounds

**First batch: five portrait prompts × four seeds = 20 images.** Review all 20, then run one proposed block of 20 optimizer steps. With `samples_per_prompt: 4`, `rollout_every: 20` and `train.batch_size: 1`, the trainer shuffles the 20 scored latents and uses each once. Start with learning rate `3e-5` and AdamW8bit. For a one-round pilot, set `train.steps: 20` and save the step-20 adapter. Further rounds can use the same 20-step interval, with a fresh seed quartet and an export at each boundary.

| Prompt in file order | Review subject | Sample IDs |
|---|---|---|
| 1 | Outdoor portrait on a concrete ledge beside a lawn | `sample-0000` through `sample-0003` |
| 2 | Indoor portrait in an off-white room corner | `sample-0004` through `sample-0007` |
| 3 | Nighttime balcony portrait | `sample-0008` through `sample-0011` |
| 4 | Portrait on dark stone steps | `sample-0012` through `sample-0015` |
| 5 | Portrait against a black backdrop | `sample-0016` through `sample-0019` |

**What you do each round.** Open the private Ratings page, read the prompt, and compare its four images together. Score each image from 1 to 5 using the same target throughout. A **1** misses the request or has a severe defect, **3** is usable with a visible compromise, and **5** is a result you would keep. Use **2** and **4** for the cases between them. Check prompt fidelity, the intended LoRA effect and distracting artifacts. Ties are valid. Four equal ratings give that group zero signed preference signal. Submit all 20 together.

**What Ostris does after submission.** It normalizes ratings within each prompt, uses the signed scores in flow regression, measures drift against the EMA reference, updates the LoRA, and saves the optimizer, EMA and drift state at the boundary. Record the score spread per prompt, completed step, drift, budget, penalty multiplier and exported adapter digest. A repeat render of an old adapter or a nonfinite metric pauses the run for investigation.

## 5. Recover, evaluate and choose the LoRA

- **Interrupted render or review.** Resume only the new run ID. Reuse validated image/latent pairs with matching workflow and adapter hashes, render missing pairs, and reopen the pending round. Persist submitted scores before dispatching training. If an update worker dies mid-block, restore the preceding boundary and replay its saved scores once.
- **Preserve candidates.** Retain the original seed adapter and the step-20 export, then each later 20-step export if the run continues. Set retention to cover every candidate or copy each export before pruning. Keep the resolved config, workflow, input hashes, prompts, manifests, ratings, training log and latest restart checkpoint with the run.
- **Choose by blind comparison.** Compare the step-20 adapter against the original on separate held-out prompts using matched seeds. Keep the production graph, settings and LoRA strength identical and randomize left/right placement. Record wins, ties and losses for portrait fidelity, adherence to the requested scene and recurring artifacts. Repeat this comparison for any later candidates. Keep the original adapter if the pilot shows no clear gain.
- **Finish.** Download the selected `.safetensors` file and the pinned ComfyUI workflow, reload them in a clean ComfyUI session, and reproduce a recorded evaluation sample. Record the winning step, adapter hash and comparison results alongside them.
