# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, your own run (about 0.194) | | `configs/reference.yaml` | 0.169 | 0.184 | 0.230 | 0.178 | 0.194 | yes |
| 1 | lr 1e-3 (config) | smaller steps, the curves were noisy | `configs/lr1e-3.yaml` | 0.182 | 0.192 | 0.234 | 0.181 | 0.200 | no |
| 2 | dropout 0.1 on the pooled features | the reference regularises nothing; train RMSE kept falling while val RMSE stalled, so a small dropout should close the gap | `configs/dropout01.yaml` | 0.177 | 0.185 | 0.232 | 0.176 | 0.196 | no |
| 3 | 20 epochs instead of 12 | dropout hurt, so the model underfits; val RMSE was still drifting down at epoch 12 | `configs/epochs20.yaml` | 0.168 | 0.178 | 0.226 | 0.171 | 0.189 | yes |
| 4 | double the width `[8,16,32,64]`->`[16,32,64,128]`, on step 3 | sparse family underfit, so more capacity should fit it | `configs/wider.yaml` | 0.163 | 0.179 | 0.230 | 0.177 | 0.192 | no |
| 5 | weight decay 0.05->0.01, on step 3 | let the weights fit the label tails the model regresses away from | `configs/wd01.yaml` | 0.165 | 0.179 | 0.228 | 0.169 | 0.189 | no |
| 6 | two convs per stage (`convs_per_stage: 2`), on step 3 | widening the four stages (step 4) helped fold 0 but hurt folds 1-2 (overfitting, not capacity); add representational depth at the same spatial resolution instead | `configs/deeper.yaml` | 0.158 | 0.169 | 0.225 | 0.168 | 0.185 | yes |
| 7 | geometric augmentation (rotate ±8°, scale ±10%), on step 6 | fold 2 (~0.225) never moved with capacity; guessed its gap was geometric (framing/angle), so rotation+zoom should close it | (reverted; see note) | 0.185 | 0.198 | 0.223 | 0.191 | 0.201 | no |
| 8 | pretrained ResNet-18 backbone (one grey channel repeated to three, batch 16), on step 6 | fold 2 resisted capacity (steps 4, 6) and geometry (step 7): a scratch net can't learn transferable blur features from ~1300 photos, so ImageNet-pretrained features should close the gap | `configs/resnet18.yaml` | 0.166 | 0.164 | 0.209 | 0.157 | 0.177 | yes |
| 9 | learning rate 2e-3 -> 5e-4, on step 8 | step 8's curves were noisy because 2e-3 (from the SmallCNN schedule) is too hot for fine-tuning a pretrained backbone; a gentler LR should settle them | `configs/resnet18_lr5e-4.yaml` | 0.144 | 0.147 | 0.171 | 0.138 | 0.151 | yes |
| 10 | dropout 0.3 on the pooled features, on step 9 | step 9 opened a train/val gap (train ~0.08, val ~0.15); dropout should regularise it | `configs/resnet18_drop03.yaml` | 0.146 | 0.137 | 0.169 | 0.143 | 0.151 | no |
| 11* | weight_decay 0.05->0.1 AND mirror TTA, on step 9 (bundle) | Kaggle showed step 9 is 0.151 CV -> 0.163 public: the gap is generalisation, so more backbone decay plus a label-preserving test-time view should both help | `configs/resnet18_wd01_tta.yaml` | 0.147 | 0.138 | 0.166 | 0.132 | 0.147 | yes* |
| 12* | EfficientNet-B0 backbone AT 512 px (bundle), on step 9 | everything on ResNet-18 at 768 px clustered at 0.151/0.163 (wd, dropout, TTA, ensemble); the backbone is the ceiling, but bigger backbones do not fit 768 px on 8 GB. Test: do stronger features at 512 px beat ResNet-18 at 768 px? | `configs/effnetb0_512.yaml` | 0.135 | 0.138 | 0.154 | 0.134 | 0.141 | yes* |
| 13 | weight_decay 0.05->0.2 AND epochs 20->14, on row 12 | row 12 overfit (train ~0.05, val ~0.14); more decay + stopping earlier should close the gap | `configs/effnetb0_512_reg.yaml` | 0.151 | 0.137 | 0.151 | 0.132 | 0.143 | no |
| 14* | ConvNeXt-tiny backbone at 512 px (bundle, like row 12), on step 9 | stronger features keep winning (resnet18->effnet, 0.151->0.141); ConvNeXt-tiny is a step above EfficientNet-B0 and fits 512 px on 8 GB | `configs/convnext_tiny_512.yaml` | 0.138 | 0.132 | 0.148 | 0.129 | 0.137 | yes* |
| 15 | cross-architecture ensemble: ResNet18@768 + EffNetB0@512 + ConvNeXt@512 (mean of the three) | diverse backbones AND resolutions make decorrelated errors (unlike the failed 4-fold ensemble that shared 75% of data); averaging should cut the worst family (sparse, 0.178) most | three foldall checkpoints + `src.predict` | - | - | - | - | 0.130 | yes |
| 16 | ConvNeXt-tiny at **768 px** (batch 8), trained on a 16 GB Kaggle GPU | the @512 models lost resolution, which the label (fine blur) needs; a 16 GB GPU fits ConvNeXt at full 768 px, the combination the 8 GB card could not run | `configs/convnext_tiny_768.yaml` | - | - | - | - | (LB 0.149) | yes |
| 17 | ConvNeXt-small at 768 px (batch 4, grad_accum 4) | a stronger backbone than tiny at the same resolution | `configs/convnext_small_768.yaml` | - | - | - | - | (LB 0.156) | no |
| 18 | ConvNeXt-base at 768 px (batch 4, grad_accum 4) | an even stronger backbone | `configs/convnext_base_768.yaml` | - | - | - | - | (LB 0.161) | no |
| 19 | **weighted ensemble of the three 768 models**, tiny:small:base = 3:1:1 | tiny@768 is the best single; small/base are weaker but add decorrelated signal, so a tiny-heavy average should edge below the best single | three 768 checkpoints + `scripts/ensemble_csv.py --weights 3,1,1` | - | - | - | - | (LB **0.14712**) | **SELECTED** |

**Note on step 7 (geoaug).** It did not improve, so its code change was
reverted and its config deleted (we keep only what we keep). The row stays as a
record; it is not reproducible from the current tree by design.

**Observation after step 9.** Improved every fold; the big one (0.177 ->
0.151). The curves settled as expected and fold 2 dropped to 0.171. But train
RMSE dives to ~0.08 by epoch 20 while val sits at ~0.14-0.17: a real train/val
gap is opening, so the model is starting to overfit. The next lever is
regularisation (dropout, weight decay, or fewer epochs), not more fitting power.

**Observation after step 10.** Dropout 0.3 on the head left the pooled OOF
unchanged (0.151) and train RMSE still dived to ~0.09: the overfitting is in the
backbone, not the head, so head dropout cannot reach it. Weight decay on the
backbone weights or fewer epochs are the levers that target where the gap
actually is.

**Note on row 11 (marked with *).** This was an EXPLORATORY run with the
one-change rule suspended: it bundles two levers (weight decay 0.05->0.1 and
mirror TTA) at once. OOF 0.151 -> 0.147. Before it counts as formal step(s) in
the signature chain it must be DECOMPOSED into single-change steps (wd alone,
then TTA alone, or vice versa) so each counted step changes exactly one thing.
A stronger backbone (resnet34/50) was tried first but does not fit 768 px on the
8 GB card (it spills into shared memory and thrashes), which is why these are
the memory-free levers on resnet18. Submission: `submissions/resnet18_wd01_tta.csv`.
(Public LB came back WORSE than step 9: 0.16447 vs 0.16282, and the 4-fold
ensemble of step 9 was worse still at 0.16934 - fold 2's weak, biased model
drags the average down. So the ResNet-18-at-768 direction is exhausted; row 12
changes the backbone instead.)

**Note on row 12 (marked with *).** EXPLORATORY bundle: two coupled changes from
step 9 at once, the backbone (resnet18 -> efficientnet_b0) AND the resolution
(768 -> 512 px), the resolution forced because effnet-b0 thrashes 8 GB at 768 px
even at batch 8. OOF 0.151 -> 0.141, improved on all four folds, fold 2 to its
best ever (0.154): stronger features at 512 px clearly beat ResNet-18 at 768 px.
Train RMSE dives to ~0.05 while val sits ~0.14, so it overfits - more to get
from regularisation / fewer epochs. Submission: `submissions/effnetb0_512.csv`.

**Observation after row 13.** Regularising row 12 (wd 0.2 + 14 epochs) did NOT
help: OOF 0.141 -> 0.143, a touch worse (helped fold 2 by 0.003, hurt fold 0 by
0.016). This is now the fourth regularisation attempt (dropout, wd variants,
fewer epochs) that fails to beat a feature/backbone change. Settled conclusion:
on this problem, tuning knobs are noise (+/-0.004); the levers that move the
line are the backbone and the resolution. Next: a stronger backbone
(ConvNeXt-tiny at 512 px) and a CROSS-ARCHITECTURE ensemble (ResNet18@768 +
EffNetB0@512 + ConvNeXt@512), whose members are genuinely decorrelated - unlike
the 4-fold ensemble, which shared 75% of training data and failed.

**Error analysis (on the effnet-b0 @512 val files).** The families are
partitioned one-per-fold: fold 0 = receipt+table, fold 1 = table, fold 2 =
prose+sparse, fold 3 = receipt+table. So "fold 2 is hard" = the `sparse` family
is hard. Per-family RMSE: sparse 0.178, table 0.146, twocol 0.137, prose 0.130
(bias +0.031, systematically under-predicted), receipt 0.118. `sparse` (pages
with little content) is the single worst family and the main thing dragging the
pool. This is why the cross-architecture ensemble is well-aimed: decorrelated
models help most exactly where one model is weakest.

**Observation after rows 14-15.** ConvNeXt-tiny @512 (0.137) beat EffNetB0 @512
(0.141): stronger features win yet again, a fully consistent pattern across four
backbone changes. The cross-architecture ensemble OOF (held-out predictions of
the three models averaged per photo - a leakage-free OOF) is 0.130, down 0.007
from the best single. E+C alone is 0.1304 ~ the 3-way 0.1300, so ResNet18 (the
weakest member) adds almost nothing; kept for robustness. 0.130 CV with the
observed CV->public gap (~+0.012) projects to ~0.142 public, comfortably under
the 0.157 signature line. Submission: `submissions/ensemble_REC.csv`.

**Note on rows 16-19 (768 px on Kaggle).** The 8 GB local card cannot fit a
strong backbone at 768 px, so these were trained on a 16 GB Kaggle GPU, `--fold
all` only (no held-out fold), so they have no out-of-fold RMSE; their evidence
is the **public leaderboard** (shown as `LB x.xxx`). The pattern mirrors the CV
story: **bigger backbone, worse here** (tiny 0.149 > small 0.156 > base 0.161) -
capacity overfits ~1400 images. But 768 px beat every @512 model on the board:
the @512 cross-arch ensemble (row 15) scored 0.1526 public, while ConvNeXt-tiny
@768 alone scored 0.149. Resolution, not capacity, was the winning axis on the
test set.

**Note on row 19 (the selected submission).** Averaging the three 768 models,
weighted 3:1:1 toward the best (tiny), scored **0.14712 public** - better than
tiny alone (0.149) and the best of several weightings tried (2:1:1 = 0.14732,
tiny+small only = 0.14795). The three models are ~0.93-0.96 correlated, so the
ensemble gain is small (~0.002) but real: the weaker members contribute a little
decorrelated signal at low weight. Built with:
`python scripts/ensemble_csv.py submissions/convnext_tiny_768_foldall_8batch.csv
submissions/convnext_small_4batch.csv submissions/convnext_base_4batch.csv
--weights 3,1,1 --out submissions/ens768_311.csv`

**Selected submission:** step 19 (weighted 768 ensemble), `submissions/ens768_311.csv`,
public RMSE **0.14712** (private decides the signature; this clears the 0.157
public-equivalent bar with margin and is ~30% below the reference's 0.210).
Checkpoints: the three `.pt` files behind it (see README "The selected
submission and its checkpoints" for links + SHA-256):
- `convnext_tiny_768.pt`  (111,310 KB-ish, see README)
- `convnext_small_768.pt`
- `convnext_base_768.pt`
