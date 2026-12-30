# Project knowledge (shared between machines and Claude sessions)

Last updated: 29 Dec 2026, on the RTX 5070 PC (`pc_5070`, host DESKTOP-070Q7MO) before it was reset.

This file holds what is not obvious from the code: decisions and their reasons, known bugs, results, the state of
the paper and what is left to run. It is committed, so every machine has it after `git pull`.

**Using it with Claude Code on any machine.** `CLAUDE.md` is git-ignored (local per machine), so create it once in
the repo root with this single line, and Claude Code loads this file at the start of every session:

```
@knowledge.md
```

Update this file (and commit it) whenever a decision is made, a run finishes or a bug is found.

---

## 1. Working rules for Claude in this repo

- **Never add Claude attribution** to commits or PRs (no `Co-Authored-By: Claude`, no "Generated with Claude Code").
- **The team runs training/inference themselves.** Claude prepares commands and code but does not start training.
- **Ask before proceeding** when context is missing or a choice changes the experiment (hyperparameters,
  quantization, splits). Don't silently change anything that affects results.
- **Commit only when asked.**
- **Never use `git reset --hard`** to undo a commit here: it deleted the small run files (yaml/json/plots) of the
  MS-MGCA E6 run twice (28 Nov 2026). Use `git reset --soft HEAD~1` (keeps changes staged) or `git reset HEAD~1`.
- Shell on the Windows PCs is PowerShell 5.1 (no `&&`). Use the project's conda Python, not the `py` launcher (on
  the old PC `py` was Python 3.14 without transformers). Old PC env: `C:\Users\User\.conda\envs\doctor_vlm\python.exe`.
- To read PDFs in `paper/references/`: `pip install --target <scratch>/pylib pypdf`, then run with
  `PYTHONPATH=<scratch>/pylib`. No LaTeX/pdftoppm was installed on the old PC.

## 2. Project in one paragraph

Word-level recognition of doctors' handwritten prescriptions. Models: CRNN (from scratch, Achkar et al. 2019),
YOLO26-cls n/s/m/l/x as closed-vocabulary word classifiers, Qwen3-VL 2B/4B/8B fine-tuned with QLoRA, and the
proposed **MS-MGCA-Qwen3-VL** (Qwen3-VL + A: multi-scale gated fusion, B: medication-guided cross-attention,
D: confidence head that flags readings for pharmacist review; ablations E1-E6). Paper: IEEE conference format in
`paper/manuscript/main.tex` (Telkom University, 5 authors).

## 3. Machines and environment

| Profile | GPU | Used for |
|---|---|---|
| `laptop_3050ti` | RTX 3050 Ti 4GB | smoke tests only (8B does not fit) |
| `pc_3070ti` | RTX 3070 Ti 8GB, Ryzen 5 3600, 32GB | Qwen3-VL-2B/4B, YOLO26 n/s/m |
| `pc_5070` | RTX 5070 12GB, Ryzen 5 7500F, 32GB | Qwen3-VL-8B, YOLO26 l/x, MS-MGCA 8B |
| `pc_5070ti` | RTX 5070 Ti 16GB | not used yet |

- Profiles change **memory only** (micro-batch x accumulation, workers, gradient checkpointing). The effective batch
  and every hyperparameter are identical on every machine. MS-MGCA always runs micro-batch 1 x 8.
- Versions used for the reported runs (pc_5070, Python 3.11.7): torch 2.11.0+cu128, torchvision 0.26.0,
  transformers 5.18.0, peft 0.21.2, bitsandbytes 0.50.2, accelerate 1.15.0, ultralytics 8.4.171, albumentations
  2.0.8. pc_3070ti reportedly Python 3.13 + torch 2.11 cu128 (not verified; save `pip freeze` there, see section 9).
- **transformers must stay 5.18.x** (`requirements.txt` pins `>=5.18,<5.19`): 5.24 removed
  `Qwen3VLCausalLMOutputWithPast`, which breaks MS-MGCA.
- RTX 50xx (Blackwell sm_120) needs the cu128 torch build and NVIDIA driver >= 570.
- Data is not in git: `Dataset/` (DHP + RxHand, 0.07 GB) must be copied by hand, or point `VLM_DATASET_ROOT` at it.
  `Augmented_Dataset/` (0.68 GB) is regenerated deterministically with `--stage augment --augmentation offline`.

## 4. Code layout (what lives where)

- `main.py` top: **RUN SELECTION** (stage, model, checkpoint, experiment, profile, dataset, augmentation). Every
  constant has a CLI flag (`python main.py --help`): `--stage --model --checkpoint --experiment --queries --profile
  --dataset --augmentation --heldout-test --official-split --resume --epochs --samples`.
  `--checkpoint` also selects the YOLO26 size (`yolo26l-cls.pt`); `docs/MODEL_STATUS.md` and
  `docs/NOTEBOOK_GUIDE.md` wrongly say there is no CLI for it (still to fix).
- `main.py` **EXPERIMENT SETUP** block: every value that changes a result, with references [1]-[18] in comments.
  `configs/config.py` holds only types, paths and the memory-only `HARDWARE_PROFILES`.
- Each run writes `runs/<model>/run_<time>_<profile>[_<exp>_<size>][_rxhand-heldout][_offline]/run_config.json`.
  `--resume` refuses to continue when the setup differs from it (lists the differences).
- `calibrate`/`infer` pick the run with the **newest `checkpoints/final`** (by mtime) whose name matches the
  model/experiment/size tag and `-heldout`. Weights are git-ignored, so infer only works on the machine that trained
  the model (or after copying its `checkpoints/final/`).
- MS-MGCA: `models/ms_mgca.py` adapts `experiments/MS-MGCA-Qwen3-VL/` into the pipeline. Training builds its config
  from `main.py`; calibrate/infer rebuild the architecture from `checkpoints/final/ms_mgca_config.yaml` and fail if
  that file is missing. The experiment's own YAML configs are only used by its standalone scripts.
- `run_ms_mgca_ablations.py`: E1-E6 (or `--sweep-k`) train -> calibrate (E4/E6) -> infer.
  `compare_ms_mgca.py`: ablation table + plots in `runs/MS-MGCA-Qwen3-VL/ablation_report/`.
- Held-out split: `configs/splits/rxhand/{train,val,test}.csv` (committed). Train/val = 80/20 of RxHand
  `Train_Set` (sorted, shuffled with seed 42) = 3,570 / 893; test = official `Test_Set` = 1,115. Never regenerate.
- `.gitignore`: weights by extension (`*.safetensors *.pt *.pth *.bin *.ckpt`), PEFT template
  `runs/**/checkpoints/**/README.md`, `/Dataset/` and `/Augmented_Dataset/` anchored to the root (an unanchored
  `Dataset/` also matched `experiments/MS-MGCA-Qwen3-VL/dataset/` case-insensitively on Windows).

## 5. Experiment setup and why (fixed for the paper, refactor of 26 Nov 2026, commit 5e817c2)

Seeds: training 3407, split 42. Inputs: RxHand images are all 128x128 (MAX_PIXELS 512x512 never applies to them).
Decoding greedy, max 64 new tokens. Prompt: "Read and transcribe the handwritten text from this prescription image
accurately."

**Qwen3-VL and MS-MGCA (QLoRA)**
- NF4 + double quantization, bf16 compute [QLoRA, App. B.2]. LoRA r=64, alpha=16, dropout 0.1, bias none, on all 7
  LM projections (q,k,v,o,gate,up,down) [QLoRA Sec. 4: all linear layers needed]. r=64 also backed by Huttner et al.
  (WACVW 2025, LoRA gains for HTR saturate around 64) and Chung & Choi 2025 (VLM word OCR with r=64).
  Trainable LoRA params ~70M (2B), ~132M (4B), ~175M (8B).
- LR 1.4e-4 = QLoRA's 2e-4 at batch 16 scaled by the square-root rule for Adam (Malladi et al., NeurIPS 2022) to
  effective batch 8. MS-MGCA new modules 1.8e-4 = LLaVA-1.5 connector 1e-3 at batch 256 scaled the same way.
- 10% linear warmup (Wortsman et al., ICLR 2024), cosine decay, weight decay 0.01, 8-bit AdamW (bitsandbytes
  AdamW8bit, also for the MS-MGCA param groups), grad clip 0.3, bf16, max 3 epochs (offline augmentation = 8x data, so
  each original is seen up to 24 times), eval on the full val set every 500 steps, save every 500, keep best on
  **val CER** (val loss kept rising while CER improved), early stopping patience 4 evaluations.
- **Why it changed:** the old setup (lr 2e-4 with alpha/r = 2, i.e. ~8x larger LoRA steps than QLoRA's alpha/r =
  0.25) diverged at peak LR in the E6 8B run (loss jump to ~2, val CER > 1) and overfit.
- MS-MGCA: A = full image + 2x2 crops (224 px, 15% overlap), spatial pooling onto the global token grid, gated fusion;
  B = K=4 queries, 8 heads, dropout 0.1, adapter (residual modulation of visual tokens); D = MLP on mean-pooled
  decoder states, loss L_text + 0.5 L_conf, target z = 1 when the teacher-forced greedy prediction matches every
  answer token, threshold tau = 0.70. Calibrate stage: transcribe val, fit head on 50% (300 AdamW steps, lr 1e-3,
  wd 0.01, batch 64, 20% of that half for step selection), evaluate ECE/Brier/AUROC on the other 50%.

**YOLO26-cls** (recipe fixed 6 Dec 2026, commit 77b3fa2): ImageNet-pretrained, fully fine-tuned, 224 px, one class per
distinct training label (1,219), AdamW lr 5e-4 (ConvNeXt 4e-3 at 4096 scaled by sqrt rule), wd 0.05 (no decay on
BN/bias), label smoothing 0.1, dropout 0.2, 5% warmup + cosine, max 60 epochs, patience 5, batch 64, deterministic.

**CRNN** (Achkar 2019 recipe): 13 VGG16 conv + 3 BiLSTM (256) + CTC, 64x340 grayscale, batch norm added, batch 10,
lr 5e-4 constant, fp32, max 300 epochs, patience 20.

**Augmentation (offline):** original + 7 variants per training image (motion blur, elastic, perspective,
brightness/contrast, rotate 15 deg, shift 0.1/scale 0.2/rotate, mixed) = 28,560 training images; val/test never
augmented.

## 6. Known bugs and quirks

1. **Vision tower is 4-bit although `quantize_vision=False` (UNRESOLVED, decision pending).** In transformers 5.18,
   `llm_int8_skip_modules` entries must match the start or the end of a module name. Qwen3-VL's vision layers are
   `model.visual.blocks...`, so `"visual"` matches neither: all 116 vision linear layers were quantized in every run
   (verified on a meta-device model). Affected lines: `models/models.py` and
   `experiments/MS-MGCA-Qwen3-VL/models/baseline_qwen3vl.py`:
   `skip_modules = None if ...quantize_vision else ["lm_head", "visual"]`. Fix would be
   `["lm_head", r".*\bvisual\b"]` (0/116 quantized), costing ~0.8 GB VRAM on 8B, and every Qwen/MS-MGCA run would
   have to be retrained. Recommended: keep 4-bit (consistent with all results) and make the config say so. The
   paper currently states that the vision encoder is 4-bit too (LaTeX comment marks the sentence).
2. Warning `inner dimension (4304) is not aligned for fast kernel with blocksize=64`: consequence of bug 1 (vision
   MLP `linear_fc2` has 4304 inputs, takes the slow bnb path). Harmless otherwise but slows MS-MGCA's 5 vision passes.
3. Warning `use_cache=True is incompatible with gradient checkpointing`: harmless.
4. MS-MGCA calibrate/infer: `FileNotFoundError ... ms_mgca_config.yaml is missing` means the small files of the run
   were deleted (this was the `git reset --hard` incident). Restore them from git; weights alone are not enough.
5. PEFT writes a template README.md into every adapter folder; it is git-ignored on purpose.

## 7. Results so far (held-out RxHand split)

Validation = 893 images, test = 1,115 images (official Test_Set). Acc = exact match, Norm = case/whitespace-insensitive.

| Model | Run | Val acc | Val CER | Test acc | Test norm | Test CER | Test WER |
|---|---|---|---|---|---|---|---|
| YOLO26-n | run_20261210-103249_pc_3070ti | 59.9 | 0.257 | 22.2 | 28.3 | 0.562 | 0.846 |
| YOLO26-s | run_20261210-111047_pc_3070ti | 61.1 | 0.253 | 23.1 | 28.1 | 0.540 | 0.829 |
| YOLO26-m | run_20261210-115728_pc_3070ti | 63.2 | 0.228 | 24.0 | 29.9 | 0.503 | 0.823 |
| YOLO26-l | run_20261206-124031_pc_5070 | 62.4 | 0.228 | 24.9 | 30.3 | 0.501 | 0.812 |
| YOLO26-x | run_20261206-140834_pc_5070 | 61.3 | 0.247 | 24.0 | 30.0 | 0.520 | 0.808 |
| Qwen3-VL-2B | run_20261201-010040_pc_3070ti | 68.4 | 0.123 | 40.0 | 46.2 | 0.308 | 0.632 |
| Qwen3-VL-4B | run_20261128-221315_pc_3070ti | 66.9 | 0.116 | 41.4 | 49.2 | 0.294 | 0.626 |
| Qwen3-VL-8B | run_20261201-101108_pc_5070 (2nd 8B run, "overfit fix") | 69.0 | 0.105 | 44.0 | 51.6 | 0.288 | 0.598 |
| MS-MGCA E6 8B | run_20261126-155851_pc_5070_e6_full_model_8B | 68.3 | 0.112 | 42.5 | 50.4 | 0.292 | 0.614 |
| CRNN | run_20261230-093435_pc_5070 (stopped at epoch 131) | 43.3 | 0.340 | 13.8 | 17.6 | 0.604 | 0.914 |

Exact McNemar on per-image exact match (test): 8B > 4B p=0.022, 8B > 2B p<0.001, 2B vs 4B p=0.31 (n.s.),
8B vs E6 p=0.10 (n.s., plain 8B slightly better), YOLO26-m vs 2B p<0.001, YOLO26-l vs m p=0.16 (n.s.).
Pair records **by position**, not by `image_id`: the id numbering differs between the two PCs (e.g. the first test
record is `rxhand_test_5223` on pc_3070ti and `rxhand_test_4463` on pc_5070), but ground truths agree at all 1,115
positions.

**E6 confidence head (refitted), test:** ECE 0.060, Brier 0.207, AUROC 0.745; at tau=0.70 76.8% flagged, 65.3% of
flagged are wrong, 87.2% of wrong readings caught, accepted readings 68.3% exact (vs 42.5% all). Seen words: 72.1%
flagged, accepted 80.2% exact; unseen: 83.3% flagged, accepted 40.3% exact. Val evaluation half: jointly trained head
collapsed (all conf > 0.9, ECE 0.287, flags nothing); refit -> ECE 0.148, Brier 0.199, AUROC 0.765, 59.1% flagged,
accepted 86.3%. tau=0.9 gives 17.2% coverage / 5.2% risk on val but 4.8% / 20.4% on test (threshold doesn't
transfer). Latency 646 ms/image, peak VRAM 7.4 GB (RTX 5070).

Ignore for the paper: `run_20261123-120908` (E6 8B, old setup lr 2e-4 r=32), `run_20261130-155421` (first 8B run),
everything without `rxhand-heldout` (older splits; those models saw Test_Set images).

**Key finding: unseen words.** Train has 1,219 distinct labels (1,081 ignoring case). 22.6% of val images (202) and
**41.4% of test images (462)** carry a word that never occurs in training. Normalized test accuracy split:

| Model | Seen (653) | Unseen (462) |
|---|---|---|
| CRNN | 30.0 | 0.0 (open vocabulary via CTC, but learned only the training words) |
| YOLO26-n / s / m / l / x | 48.4 / 47.9 / 51.0 / 51.8 / 51.1 | 0.0 (closed vocabulary; ceiling 58.6%) |
| Qwen3-VL-2B | 66.2 | 18.0 |
| Qwen3-VL-4B | 66.9 | 24.0 |
| Qwen3-VL-8B | 68.9 | 27.1 |
| MS-MGCA E6 8B | 68.8 | 24.5 |

Vocabulary does not explain the whole val-to-test drop: Qwen's seen-word test accuracy (66-69%) is still below its
val normalized accuracy (73.2-74.1%), so the official Test_Set is harder for other reasons too (writers or image
conditions; to check whether RxHandBD separates writers between Train_Set and Test_Set).

Script that produces the seen/unseen numbers (run from the repo root with the project Python; it reads every
held-out `inference_results.json`):

```python
import json
from pathlib import Path
import pandas as pd

norm = lambda s: " ".join(str(s).lower().split())
split = Path("configs/splits/rxhand")
seen = set(pd.read_csv(split / "train.csv").text.map(norm))
for name in ("val", "test"):
    df = pd.read_csv(split / f"{name}.csv")
    unseen = ~df.text.map(norm).isin(seen)
    print(f"{name}: {len(df)} images, unseen {unseen.sum()} ({unseen.mean():.1%})")
for p in sorted(Path("runs").glob("*/run_*heldout*/inference_results.json")):
    recs = json.loads(p.read_text(encoding="utf-8"))
    groups = {"seen": [0, 0], "unseen": [0, 0]}
    for r in recs:
        g = groups["seen" if norm(r["ground_truth"]) in seen else "unseen"]
        g[0] += norm(r["generated_text"]) == norm(r["ground_truth"]); g[1] += 1
    print(p.parent.parent.name, p.parent.name, {k: f"{c}/{n}={c / max(n, 1):.3f}" for k, (c, n) in groups.items()})
```

## 8. Paper state (`paper/manuscript/`)

- Written (draft): abstract, keywords, introduction (3 contributions), related work (by the team; YOLO and Qwen
  subsections still need language polishing), full methodology (dataset/split, augmentation, models, training setup
  with sources, hardware/software, metrics incl. McNemar), all results tables filled (main, seen/unseen, confidence
  Table `tab:conf`, Fig. `fig:confidence`), model-comparison + significance text, confidence analysis, conclusion.
- Figure `fig/confidence.pdf` (+ .png) is made by `python paper/manuscript/fig/make_confidence_fig.py` (repo root).
- Placeholders: red `\todo{...}` text and `\tbd` table cells (macros at the top of `main.tex`). Open items: the
  ablation decision (run E1-E5 on 8B, run on a smaller backbone, or drop the subsection + intro contribution;
  only the E6 row is filled), acknowledgment, the two dataset citations (RxHandBD on Zenodo, DHP on Kaggle),
  library versions on the RTX 3070 Ti PC (RTX 5070 PC confirmed: Python 3.11.7, torch 2.11.0+cu128, transformers
  5.18.0, peft 0.21.2, bitsandbytes 0.50.2, ultralytics 8.4.171), whether RxHandBD separates writers.
- Decisions written into the text: vision encoder described as 4-bit (bug 1); DHP described as development-only
  (remove that sentence if DHP results are added); 8B row uses the second 8B run.
- `References.bib` has all setup sources (LoRA, QLoRA, 8-bit optimizers, Malladi, LLaVA-1.5, Wortsman, Huttner
  WACVW 2025 doi 10.1109/WACVW65960.2025.00146, Chung & Choi, Prechelt, YOLO26 arXiv:2606.03748, ConvNeXt,
  Inception/label smoothing, TrOCR). `sections/02-related-work.tex` is an old unused copy.
- Build: README section "Paper (LaTeX) in VS Code" (MiKTeX + Strawberry Perl or TeX Live, LaTeX Workshop; the
  recipe is in `.vscode/settings.json`). The draft has not been compiled yet (no LaTeX on the old PC); only a
  script check of braces, environments, cite keys, refs and table columns was done.

## 9. Runs still to do (in order)

All flags are given explicitly, so `main.py` constants don't matter. Steps 1-3 and 5 need the weights from the old
pc_5070 (section 10).

Steps 1-4 are **done** (Dec 29-30 2026; results in section 7). Only step 5 (undecided) and step 6 remain.

0. Decide bug 1 (keep 4-bit recommended) before step 5.
1. Qwen3-VL-8B test:
   `python main.py --stage infer --model qwen-vl --checkpoint Qwen/Qwen3-VL-8B-Instruct --profile pc_5070 --dataset rxhand --heldout-test --augmentation offline`
2. YOLO26-l / -x test:
   `python main.py --stage infer --model yolo26 --checkpoint yolo26l-cls.pt --profile pc_5070 --dataset rxhand --heldout-test --augmentation offline` (same with `yolo26x-cls.pt`)
3. MS-MGCA E6 calibrate, then infer:
   `python main.py --stage calibrate --model ms-mgca --experiment e6_full_model --checkpoint Qwen/Qwen3-VL-8B-Instruct --profile pc_5070 --dataset rxhand --heldout-test --augmentation offline` (then `--stage infer`)
4. CRNN train + infer: `python main.py --stage train --model crnn --profile <pc> --dataset rxhand --heldout-test --augmentation offline` (then `--stage infer`)
5. MS-MGCA E1-E5 on 8B (E6 took ~40 h to train; plan a week or more), then the table:
   `python run_ms_mgca_ablations.py --checkpoint Qwen/Qwen3-VL-8B-Instruct --profile pc_5070 --dataset rxhand --heldout-test --augmentation offline --experiments e1_baseline e2_multiscale e3_cross_attention e4_confidence e5_multiscale_crossattn --keep-going` (add `--resume` after an interruption)
   `python compare_ms_mgca.py --dataset rxhand --size 8B --split heldout` (check E6 comes from run_20261126-155851)
6. `pip freeze > runs/environment_<profile>.txt` on each PC (for the paper's software line).

After each run: commit the small files of the run folder, then fill the paper tables (and rerun the section 7 script).

## 10. Moving to a new PC

Git carries code, docs, the split, the paper and every run's small files. It does **not** carry:

- **Model weights** (git-ignored, ~96 GB in `runs/` on the old pc_5070). Only `checkpoints/final/` of these runs
  is needed for the remaining test runs (~2 GB); copy them to the same paths on the new PC:
  - `runs/Qwen3-VL-8B-Instruct/run_20261201-101108_pc_5070_rxhand-heldout_offline/checkpoints/final/` (~0.7 GB)
  - `runs/yolo26l-cls/run_20261206-124031_pc_5070_rxhand-heldout_offline/checkpoints/final/` (~0.06 GB)
  - `runs/yolo26x-cls/run_20261206-140834_pc_5070_rxhand-heldout_offline/checkpoints/final/` (~0.1 GB)
  - `runs/MS-MGCA-Qwen3-VL/run_20261126-155851_pc_5070_e6_full_model_8B_rxhand-heldout_offline/checkpoints/final/` (~1.2 GB)
  Without them, those models must be retrained before their test runs. After copying, touch nothing else: infer picks
  the newest `checkpoints/final` by modification time, so make sure an older copied run is not newer than these.
- `Dataset/` (copy it; `VLM_DATASET_ROOT` can point elsewhere). `Augmented_Dataset/` can be regenerated.
- The conda/venv environment: install torch cu128 first, then `pip install -r requirements.txt`. Afterwards
  `. .\activate_pipeline.ps1` (dot-sourced) activates `doctor_vlm` and moves into the repo in one step. It finds
  conda.exe itself (on the old PC conda was at `C:\ProgramData\anaconda3`, not on PATH, with no `conda init`), and
  prints the create commands if the environment is missing. Fresh Windows needs
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- `CLAUDE.md` (create it with `@knowledge.md`, see the top of this file) and LaTeX (README "Paper (LaTeX)").
- Claude Code's own memory on the old PC (`~/.claude/projects/.../memory/`) is not copied; everything important
  from it is in section 1.
- If the new PC has a different GPU, pick the matching `--profile`; the experiment stays identical. A new
  profile goes in `HARDWARE_PROFILES` in `configs/config.py` (memory settings only).
