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

**Note on step 7 (geoaug).** It did not improve, so its code change was
reverted and its config deleted (we keep only what we keep). The row stays as a
record; it is not reproducible from the current tree by design.

**Observation after step 9.** Improved every fold; the big one (0.177 ->
0.151). The curves settled as expected and fold 2 dropped to 0.171. But train
RMSE dives to ~0.08 by epoch 20 while val sits at ~0.14-0.17: a real train/val
gap is opening, so the model is starting to overfit. The next lever is
regularisation (dropout, weight decay, or fewer epochs), not more fitting power.

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
