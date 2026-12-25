# Training Recipe and Model Size for GN3 on JetSet2

Dec 21, 2026 · @Quentin Anthony

We compared training recipes and model sizes for ATLAS's GN3 jet-flavor tagger [1] at fixed training compute on JetSet2, to choose the recipe and size for a larger run. At GN3's 200-million-jet compute, GN3 with Muon reaches 1.6 to 2.1 times the light-jet and c-jet rejection of GN3 published. Further changes lower total loss about 1% more, while rejections stay at parity within counting noise. Our two budgets barely constrain size scaling, and the choice between exponents 0.5 [2] and 0.10 [3] is the largest uncertainty in model sizing.

![Light-jet and c-jet rejection at 77% b-jet efficiency relative to GN3 published](figures/fig1_rejection_relative_to_gn3.png)

**Figure 1.** Light-jet and c-jet rejection at 77% b-jet efficiency relative to GN3 published, plotted by training arm at the large budget. Panel (a) plots light-jet rejection from 107,157 light jets, and panel (b) plots c-jet rejection from 24,266 c-jets. All jets are top-quark pair jets of 20 to 250 GeV in the validation split. We divide each arm's rejection by GN3 published's rejection, and the dashed line marks a ratio of 1. We evaluate final weights for both GN3 arms and EMA weights for our three arms. Error bars mark 95% intervals from passing background counts (176 to 333 light jets and 1,244 to 2,270 c-jets per arm). We assume independent counts for both arms in each ratio, which overstates the noise because all arms share the validation jets. At 77% b-jet efficiency, GN3 with Muon reaches 1.6 to 1.7 times the light-jet and c-jet rejection of GN3 published. Our three arms are at parity with GN3 with Muon within the 95% counting-noise intervals. Table A3 lists the empirical rejections at 70% and 77% b-jet efficiency.

## Key Results

- **Optimizer and recipe change.** GN3 with Muon reaches **1.6 to 2.1 times the light-jet and c-jet rejection** of GN3 published at the large budget ([Appendix B](#appendix-b-large-budget-arms-and-rejections)). We combined Muon, a smaller batch, and a cosine schedule and never separated those three changes. In a scan at a smaller budget, we varied only Lion's learning rate and closed about a tenth of the total-loss gap ([Appendix C](#appendix-c-optimizer-settings-and-comparisons)). For the scale-up, Muon with our batch size and schedule is the change with the largest effect that we found.
- **Shape and recipe refinements.** **About 1% lower total loss** than GN3 with Muon at the large budget (Figure 2 and [Appendix B](#appendix-b-large-budget-arms-and-rejections)). We combined deeper, narrower models (about a fifth of GN3's parameters), spectral μP, EMA weights, and a larger batch. Each step's paired 95% interval in total loss excludes zero. Total loss resolves differences of about 0.05%. Rejections stay at parity because the 4% to 33% differences are under 2 standard deviations of counting noise. With few passing background jets, we resolve only about 20% light-jet and 8% c-jet rejection differences. We therefore judge these refinements by total loss and need more validation jets to test rejection.
- **Depth at fixed compute.** Models smaller and deeper than GN3 reach **lower total loss up to 10 layers** at about 2.5 million parameters (Figure 2 and [Appendix D](#appendix-d-model-depth-and-width-at-fixed-compute)). Smaller models train on more jets at equal FLOPs. GN3's model exceeds the fitted optimum, so the extra jets outweigh the smaller size. Track origin and track vertexing improve most. Our untested hypothesis is that each attention layer adds one more information exchange between tracks, which helps both track tasks most. At the small budget, 12 × 128 has higher total loss than 10 × 144, but this comparison does not separate depth from head count.
- **Scale-up model size.** **45 million parameters** at 100 times our large budget under exponent 0.5 (Figure 3 and Table 1). Exponent 0.10 gives **7.2 million** [3], and our 68% seed-noise range spans **16 to 143 million** ([Compute-Optimal Size Scaling](#compute-optimal-size-scaling)). Both fitted optima are extrapolations, and the true exponent range is wider.

![Paired change in total loss per step at equal training FLOPs](figures/fig2_paired_loss_change.png)

**Figure 2.** Paired change in total loss plotted by step between two configurations at equal training FLOPs, for (a) the large budget and (b) the small budget. We compare final weights after each step against those before it on the same 245 batches of 2,000 validation jets. A negative change means lower total loss after the step. Bar colors mark the layer count after the step, as in Figure 1. Error bars mark 95% intervals of ±1.96 standard errors of the mean batch difference. These intervals reflect only validation-jet sampling and exclude seed noise, which is 0.048% at the small budget. In the hatched 10 × 144 to 12 × 128 step, we also change the attention heads from 3 to 2. Table A1 lists the changes in each large-budget step. We omit the −10.41% step from GN3 published to GN3 with Muon. Figure 1 plots its rejections, and Tables A2 and A5 list every step's loss.

## Methods and Limitations

We match training FLOPs across JetSet2 runs. GN3 is ATLAS's 4-layer, width-512 tagger with 11.7 million parameters [1]. We write shapes as layers × width. GN3 classifies jets and learns track origin, track vertexing, and transverse-momentum regression ([Appendix A](#appendix-a-data-evaluation-and-the-port)). JetSet2 holds about 11 billion simulated ATLAS jets. We trained our standalone GN3 port on single Google Colab L4 GPUs, and each run used each resampled jet at most once.

Muon replaces each hidden-matrix update with its nearest orthogonal matrix via Newton–Schulz iterations. Spectral μP scales each hidden weight matrix's learning rate with width, so the spectral norm of its update stays constant. EMA weights exponentially average training weights ([Appendix A](#appendix-a-data-evaluation-and-the-port)). CompleteP fixes optimal learning rates across widths and depths. We count analytic forward, backward, and Newton–Schulz FLOPs as training compute. Our large budget equals GN3 on 200 million jets at 5.46 × 10¹⁷ FLOPs. Our small budget is 1.42 × 10¹⁷ FLOPs, 3.86 times less. A batch's total loss is the geometric mean of its four task losses. A model's total loss is the mean over the validation batches, and lower is better. In paired evaluation, we average per-batch loss differences on identical batches. Paired 95% intervals reflect only validation-jet sampling and exclude seed noise. Seed noise is the two-seed loss gap, 0.048% at the small budget. Rejection at 77% b-jet efficiency is the inverse background pass rate, where higher is better. Counting noise is about 1/√n for n passing background jets.

We rely on these assumptions:

- We fix training FLOPs while GPU time varies by shape ([Appendix B](#appendix-b-large-budget-arms-and-rejections)).
- ATLAS tuned GN3 published for 40 passes over about 350 million jets, so we do not measure ATLAS's published performance.
- We ran one seed per setup except our small-budget seed pair.
- We assume independent counts for rejection intervals, which overstates difference noise on shared jets.
- We fixed deep arms at about 2.5 million parameters, below our large-budget optimum, so we varied only depth.
- In our size fit, we use an estimated width-1024 loss and assume 6-, 8-, and 10-layer models share the 4-layer optimum ([Appendix E](#appendix-e-size-fit-method-and-published-scaling-comparisons)).
- We assume Vigl et al.'s exponent holds from 10 to 1,000 times our large budget. We also assume it holds for Muon with spectral μP as for AdamW with CompleteP.
- In Carpe Datum, ATLAS fitted exponent 0.10 for training FLOPs [3]. In the exponent-0.10 columns of Tables 1 and 2, we assume that 0.10 holds from our large-budget optimum under our recipe.
- We assume FLOPs per jet scale proportionally with parameters.

## Compute-Optimal Size Scaling

With three-width parabolas, we fit small- and large-budget optima of 2.3 and 4.5 million parameters ([Appendix E](#appendix-e-size-fit-method-and-published-scaling-comparisons)). Both are below our smallest trained 4-layer models, so both are extrapolations (Figure 3). The scaling exponent is the log-log slope between our two optima, 0.505. Across our 3.86-fold span, seed noise gives the exponent a 68% range of 0.28 to 0.75. We did not measure large-budget seed noise, so the true range is wider.

We adopt 0.5 from Vigl et al., who measured 0.52 ± 0.01 on JetSet2 [2]. We choose 0.5 because we scale batch size and learning rate with parameters and jets, and 0.10 lies outside our 68% range. In Carpe Datum, ATLAS fitted 0.10 for training-only FLOPs in single-epoch runs at batch size 512 [3]. Vigl et al. state that "with tuned hyperparameter scaling and higher dataset sizes, the compute-optimal allocation recovers the equal √C dependence" [2]. Our untested hypothesis is that the gap between 0.10 and 0.5 comes from hyperparameters held fixed across model sizes.

One pass over resampled JetSet2 covers budgets up to about 90 times our large budget at exponent 0.5 and only about 12 times at 0.10 (Table 2). Each pass yields about 4.8 billion jets, so we need about 3.4 passes at 1,000 times under 0.5.

![Compute-optimal parameter count against training compute](figures/fig3_compute_optimal_size.png)

**Figure 3.** Compute-optimal parameter count plotted against training compute in FLOPs on log-log axes. Filled circles mark parabola-fit optima at the small and large budgets, whose compute differs by a factor of 3.86. Error bars span each optimum as the three 4-layer losses shift by one seed standard deviation (0.034%) across all sign combinations. From the large-budget optimum, we extrapolate along the solid line with adopted exponent 0.5 and the gray dashed line with Carpe Datum's exponent 0.10 [3]. Open circles and open squares mark 10, 100, and 1,000 times the large budget on the two lines. The shaded band spans exponents 0.28 to 0.75, the 68% range from 20,000 refits with Gaussian seed noise on every loss. Tables 1 and 2 list the extrapolated parameter counts and training jets.

**Table 1.** Compute-optimal parameter counts extrapolated from the large budget. Size at k times the large budget equals 4.54M × kᵃ for exponent a. Headers list training compute (Compute) and parameters under exponent 0.5 (Exp. 0.5), our 68% range (Exp. 0.28 to 0.75), and Carpe Datum's exponent (Exp. 0.10).

| Compute | Exp. 0.5 | Exp. 0.28 to 0.75 | Exp. 0.10 |
| --- | --- | --- | --- |
| 5.46 × 10¹⁷ FLOPs (1×) | 4.5M | – | 4.5M |
| 5.46 × 10¹⁸ FLOPs (10×) | 14.3M | 8.6M to 25.5M | 5.7M |
| 5.46 × 10¹⁹ FLOPs (100×) | 45.4M | 16.5M to 143M | 7.2M |
| 5.46 × 10²⁰ FLOPs (1,000×) | 143M | 31.4M to 807M | 9.0M |

**Table 2.** Compute-optimal training jets extrapolated from the large budget for single-pass runs. A run at compute C with N parameters trains on about C / (232 × N) jets. Headers list training compute (Compute) and jets under exponent 0.5 (Exp. 0.5), our 68% range (Exp. 0.75 to 0.28), and Carpe Datum's exponent (Exp. 0.10).

| Compute | Exp. 0.5 | Exp. 0.75 to 0.28 | Exp. 0.10 |
| --- | --- | --- | --- |
| 5.46 × 10¹⁷ FLOPs (1×) | 0.52B | – | 0.52B |
| 5.46 × 10¹⁸ FLOPs (10×) | 1.6B | 0.9B to 2.7B | 4.1B |
| 5.46 × 10¹⁹ FLOPs (100×) | 5.2B | 1.6B to 14.3B | 32.7B |
| 5.46 × 10²⁰ FLOPs (1,000×) | 16.4B | 2.9B to 75B | 259B |

## Decisions for the Scale-Up

We face these scale-up decisions:

1. **Target compute and hardware.** Tables 1 and 2 list size and training jets for each target compute. On an L4 GPU, deep, narrow shapes take about 2.7 times as long as GN3's shape at equal FLOPs.
2. **Exponent and cost objective.**
   - Choose 0.5 or 0.10. We can test both for our recipe at 4 times our large budget. At that third budget, exponents 0.5 and 0.10 put the optimum at 9.1 and 5.2 million parameters. Three 4-layer runs at widths 256, 384, and 512 would bracket both optima and cost about 400 Colab compute units. We estimate those runs would separate the exponents by more than 3 standard deviations ([Appendix E](#appendix-e-size-fit-method-and-published-scaling-comparisons)).
   - Decide whether to count simulation and inference cost. Under Carpe Datum's Eq. (7), simulation cost per jet shifts the optimum toward a larger model on fewer jets [3]. Repeated-inference cost shifts the optimum toward a smaller model at either exponent [3].
3. **Retesting 12 layers.** Decide whether to retest 12 layers with a head layout matching 10 × 144's parameter count. A small-budget run costs about 22 Colab compute units.
4. **Evaluation setup.** We need ATLAS's setup to compare against ATLAS's published GN3. We need about 4 to 5 times our validation jets to resolve a 10% light-jet rejection difference at 77% b-jet efficiency with 95% confidence.
5. **Data plan above one pass.** Plan data supply beyond one pass over resampled JetSet2 ([Compute-Optimal Size Scaling](#compute-optimal-size-scaling)).

## References

1. ATLAS Collaboration, "GN3: Multi-task, Multi-modal Transformers for Jet Flavour Tagging in ATLAS," ATL-PHYS-PUB-2026-001, CERN, 2026. https://cds.cern.ch/record/2953652
2. M. Vigl et al., "How to scale your HEP ML models: A recipe for robust architecture comparisons at scale," arXiv:2610.06784, 2026. https://arxiv.org/abs/2610.06784
3. ATLAS Collaboration, "Carpe Datum: Scaling behavior of transformers for heavy hadron flavor identification," ATL-SOFT-PUB-2026-002, CERN, 2026. https://cds.cern.ch/record/2953659. We quote the 1.8 and 1.4 times rejection gains of TN25-86M from [4].
4. M. Giacalone for the ALICE Collaboration, "Machine learning for trigger, reconstruction and generation," LHCP 2026 proceedings, Section 4.3, arXiv:2611.31311, 2026. https://arxiv.org/abs/2611.31311

## Appendix A. Data, Evaluation, and the Port

Salt is the ATLAS framework that trains GN3. Our standalone GN3 port matches salt's gradients and training losses within rounding noise and trains 3.4 times as fast on an NVIDIA L4 GPU. On synthetic jets in fp32 on a CPU, our port's gradients match salt's to 2.1 × 10⁻⁶ or better. In a 1,000-iteration lockstep test from identical weights on the same 4 million jets, our port ends 0.054% above salt in total loss. A salt copy perturbed by 2⁻⁹ to mimic bf16 rounding ends 0.041% above salt, so our port's gap is the size of rounding noise. On one NVIDIA L4 GPU, we train GN3 at 6,886 jets per second in the compiled port against 2,037 in salt. At that throughput, we train on about 0.9 billion jets per run on single L4 GPUs.

GN3 classifies six jet flavors, which are b, c, s, u or d, gluon, and tau. Light jets combine s, u or d, and gluon. Track origin classifies the source of each track. Track vertexing predicts which track pairs share a vertex. Here pT denotes a jet's transverse momentum. Jet pT regression predicts each jet's pT. GN3 takes up to 40 tracks, 50 particle-flow objects, and 10 electrons per jet. Across the five shapes we ran, training costs 228 to 238 FLOPs per parameter per jet, 232 on average.

JetSet2 is CERN Open Data record atlas-160006, with 198 training files. We hold out file 197 for validation and train on the remaining files after GN3-style flavor resampling. Here η denotes a jet's pseudorapidity. In flavor resampling, we keep each jet with a probability that shifts each flavor's pT and |η| distribution toward a common target. We thereby retain 49% of JetSet2's 9.86 billion training jets.

We evaluate total loss on about 490,000 resampled jets from file 197 and count rejections on 107,157 light jets and 24,266 c-jets. We never train on file 197. In each paired evaluation, we run two models on the same 245 batches of 2,000 validation jets. We set the 95% interval to ±1.96 standard errors of the mean batch difference. We compute EMA weights with decay 0.999 during training. We set the b-tag cut with GN3's discriminant at c-jet fraction 0.2 and tau fraction 0.1. We count light-jet and c-jet rejections on top-quark pair jets of 20 to 250 GeV in the validation split.

## Appendix B. Large-Budget Arms and Rejections

At the large budget, every step lowers total loss beyond its paired 95% interval (Tables A1 and A2). In rejection, our three arms stay at parity with GN3 with Muon (Table A3). Their 4% to 33% differences are under 2 standard deviations of counting noise. In the Muon arms, only about 200 light jets and 1,300 c-jets pass the 77% b-jet efficiency cut. Because those counts are small, rejection resolves only differences of about 20% for light jets and 8% for c-jets. At equal FLOPs, we spent 71 Colab compute units on Ours 8 × 168 against about 26 on GN3 with Muon.

**Table A1.** Configurations of the five training arms at the large budget (5.46 × 10¹⁷ FLOPs). In each row, we add the listed changes to the previous arm.

| Arm | Layers × width | Changes |
| --- | --- | --- |
| GN3 published | 4 × 512 | Lion, batch 16,000, one-cycle schedule |
| GN3 with Muon | 4 × 512 | Muon, batch 10,000, cosine schedule |
| Ours 6 × 192 | 6 × 192 | our shape and size, spectral μP, EMA, batch 24,000 |
| Ours 8 × 168 | 8 × 168 | 8 layers at the same parameter count |
| Ours 10 × 144 | 10 × 144 | 10 layers at about the same parameter count |

**Table A2.** Parameter counts, training jets, and total losses of the five arms at the large budget. Headers list parameters (Params) and training jets (Jets). Total loss (EMA) lists final-weight loss with EMA-weight loss in parentheses. Paired change lists paired final-weight loss change from the previous arm with 95% intervals.

| Arm | Params | Jets | Total loss (EMA) | Paired change |
| --- | --- | --- | --- | --- |
| GN3 published | 11.7M | 200M | 0.4206 (0.4212) | – |
| GN3 with Muon | 11.7M | 199M | 0.3768 (not kept) | −10.41% ± 0.09% |
| Ours 6 × 192 | 2.67M | 896M | 0.3745 (0.3735) | −0.648% ± 0.052% |
| Ours 8 × 168 | 2.69M | 878M | 0.3728 (0.3719) | −0.425% ± 0.047% |
| Ours 10 × 144 | 2.47M | 948M | 0.3723 (0.3714) | −0.144% ± 0.041% |

**Table A3.** Light-jet and c-jet rejections of the five arms at the large budget. Headers list weights (Weights), light-jet rejection (Light, 70% and Light, 77%), and c-jet rejection (c, 70% and c, 77%) at 70% and 77% b-jet efficiency. The 95% counting noise spans ±18% to ±29% for light jets at 70% and ±11% to ±15% at 77%. For c-jets, it spans ±6% to ±9% at 70% and ±4% to ±5.6% at 77%.

| Arm | Weights | Light, 70% | Light, 77% | c, 70% | c, 77% |
| --- | --- | --- | --- | --- | --- |
| GN3 published | final | 957 | 322 | 23.8 | 10.7 |
| GN3 with Muon | final | 1,757 | 523 | 50.2 | 18.4 |
| Ours 6 × 192 | EMA | 1,914 | 576 | 53.2 | 19.1 |
| Ours 8 × 168 | EMA | 2,022 | 573 | 55.5 | 19.1 |
| Ours 10 × 144 | EMA | 2,330 | 609 | 55.3 | 19.5 |

## Appendix C. Optimizer Settings and Comparisons

Lion's learning rate is an unlikely cause of the gap between GN3 published and GN3 with Muon. At equal L4 time, Muon also raises rejection over tuned AdamW. In our Muon runs, Muon equalizes the singular values of each 2-D hidden-matrix update. AdamW updates all other parameters. We set Muon's peak learning rate to 4 times our tuned AdamW rate at equal batch size and training jets. Under spectral μP, we divide Muon's hidden learning rate by √(width / 512). In GN3 with Muon, we warmed up the learning rate over the first 8% of training. We then lowered it along a cosine curve to a tenth of its peak in place of GN3's one-cycle schedule.

At the large budget, GN3 published trails GN3 with Muon by 10.4% in total loss (Table A2), and we have not identified why. ATLAS tuned GN3's published learning rate for 40 passes over about 350 million jets, whereas we trained for one pass over 200 million jets. To test that pass-count mismatch, we scanned only Lion's learning rate while holding batch size and schedule fixed. We compared Lion at 0.5, 1, 2, and 4 times the published rate against a Muon run on the same 3.1 million jets. The best tested rate closed 8.5% of the total-loss gap. From a parabola fit, we estimate the optimum near 0.6 times the published rate, where Lion would close about 10% of the gap. We used one seed per rate and batches of 1,000 jets, and we did not repeat the scan at the large budget.

On GN3's 4 × 512 model at equal L4 time on about 50 million jets, Muon exceeds tuned AdamW in rejection (Table A4). At 4 times AdamW's learning rate, Muon raises light-jet rejection at 77% b-jet efficiency by 28%, and the ratio's 95% counting interval excludes 1. In empirical total loss, Muon is 4.1% below tuned AdamW, with no interval because we ran one unpaired seed per optimizer.

**Table A4.** GN3's 4 × 512 model with AdamW and Muon on about 50 million jets at equal L4 time. Headers list optimizer, peak learning rate (Peak LR), training jets (Jets), total loss, and rejections at 77% b-jet efficiency (Light, 77% and c, 77%).

| Optimizer | Peak LR | Jets | Total loss | Light, 77% | c, 77% |
| --- | --- | --- | --- | --- | --- |
| AdamW | 3.3 × 10⁻⁴ (tuned) | 50.0M | 0.4041 | 362 | 12.8 |
| Muon | 3.3 × 10⁻⁴ (1 × AdamW's) | 51.9M | 0.3944 | 434 | 14.3 |
| Muon | 1.32 × 10⁻³ (4 × AdamW's) | 51.9M | 0.3875 | 464 | 15.8 |

## Appendix D. Model Depth and Width at Fixed Compute

At equal training FLOPs, deeper and narrower models lower total loss up to 10 layers at about 2.5 million parameters (Table A5). In each depth pair, parameter counts differ by at most 8%, so the deeper model is narrower. The smallest change, 0.133%, equals 2.8 times the small-budget seed noise of 0.048%. At 12 layers, 12 × 128 has higher total loss than 10 × 144, but this comparison does not separate depth from attention head count. Attention kernels require a head size divisible by 8. With 3 heads, the nearest allowed 12-layer widths shift parameter count by −15% or +17%. We therefore ran 12 × 128 with 2 heads and 5% fewer parameters against 10 × 144 with 3 heads.

**Table A5.** Paired final-weight total-loss comparisons of deeper against shallower models at equal training FLOPs. A negative change means the deeper model has lower total loss. Headers list compared shapes (Comparison), compute level (Budget), parameter counts (Params (deeper, shallower)), total-loss change (Loss change), and paired 95% interval (95% interval).

| Comparison | Budget | Params (deeper, shallower) | Loss change | 95% interval |
| --- | --- | --- | --- | --- |
| 6 × 320 against 4 × 384 | small | 6.85M, 6.76M | −0.539% | ±0.049% |
| 8 × 168 against 6 × 192 | small | 2.69M, 2.67M | −0.164% | ±0.047% |
| 10 × 144 against 8 × 168 | small | 2.47M, 2.69M | −0.273% | ±0.047% |
| 12 × 128 against 10 × 144 | small | 2.35M, 2.47M | +0.133% | ±0.044% |
| 8 × 168 against 6 × 192 | large | 2.69M, 2.67M | −0.425% | ±0.047% |
| 10 × 144 against 8 × 168 | large | 2.47M, 2.69M | −0.144% | ±0.041% |

At 4 layers and equal training FLOPs, widths narrower than GN3's 512 lower total loss at both budgets (Table A6). At the large budget, width 1024 has higher total loss than width 512. We ran paired evaluations for the large-budget rows. For the small-budget rows, we compared unpaired final-weight losses and report no interval. In the width-1024 run, we scaled Muon's hidden learning rate as 1/width before adopting spectral μP. In a short width-1024 run, we measured a 0.26% ± 0.24% spectral-μP gain at 95% confidence, small against the 1.99% gap. On the small-budget width-512 run, we spent 1% more FLOPs than the budget because we omitted Newton–Schulz from its FLOP count.

**Table A6.** Total-loss comparisons of 4-layer models across widths at equal training FLOPs. Headers list widths (Comparison), compute level (Budget), parameters (Params), training jets (Jets), total-loss change (Loss change), and paired 95% interval (95% interval).

| Comparison | Budget | Params | Jets | Loss change | 95% interval |
| --- | --- | --- | --- | --- | --- |
| width 384 against 512 | large | 6.76M against 11.7M | 350M against 199M | −0.280% | ±0.045% |
| width 1024 against 512 | large | 45.7M against 11.7M | 50M against 199M | +1.99% | ±0.056% |
| width 256 against 384 | small | 3.19M against 6.76M | 197M against 90M | −0.475% | not paired |
| width 512 against 384 | small | 11.7M against 6.76M | 52M against 90M | +0.671% | not paired |

## Appendix E. Size-Fit Method and Published Scaling Comparisons

We fit parabolas across three 4-layer widths to find small- and large-budget optima of 2.292 and 4.535 million parameters (Table A6). At each budget, we fit the parabola in log parameter count. Both vertices are below our smallest trained 4-layer models (3.19 and 6.76 million), so both are extrapolations. The fitted scaling exponent equals ln(4.535M / 2.292M) / ln(3.86) = 0.505. For width 1024 at the large budget, we lower its empirical loss by the 0.26% spectral-μP gain, with a 95% interval of ±0.24%. With the unadjusted empirical width-1024 loss, the fitted exponent is 0.61. The 6-layer losses differ by at most 0.10% from 4-layer curves shifted down by one constant factor. We therefore assume depth does not shift the optimum. We did not vary width for 6-, 8-, or 10-layer models.

Under seed-noise refits, we constrain the two-budget exponent only to a 68% range of 0.28 to 0.75. We added Gaussian noise with the seed standard deviation (0.034% of the loss) to all six losses and refitted 20,000 times. Because we did not measure large-budget seed noise, the true range is wider.

Vigl et al. [2] and ATLAS [3] report conflicting scaling exponents near 0.5 and 0.10. Vigl et al. trained GN-family taggers on JetSet2 with AdamW and CompleteP in salt [2]. They measured 0.52 ± 0.01 from the training-curve envelope, 0.55 ± 0.02 from IsoFLOP profiles, and 0.49 ± 0.03 from a full loss-surface fit. They count only training FLOPs, about 256 per parameter per jet against our 232. In Carpe Datum, ATLAS fitted parameter exponent 0.10 and jet exponent 0.90 for training-only FLOPs, as its Eq. (1) defines them [3]. ATLAS fitted its loss surface to single-epoch runs in Section 3.1 with AdamW, a cosine schedule, and batch size 512. ATLAS does not state whether it tuned learning rate or batch size per model size. In Eq. (7), ATLAS adds a simulation cost per jet and a repeated-inference cost per parameter. Both costs shift the optimal trajectory, and ATLAS reports no exponent for them. TN25-86M has 86 million parameters trained on 7.7 billion jets. ATLAS sized TN25-86M with Carpe Datum's repeated-data scaling law in Section 3.2 of [3], without the 0.10 fit. TN25-12M has 12 million parameters trained on 417 million jets. Against TN25-12M, TN25-86M raised rejection at low b-jet efficiency up to 1.8 times for c-jets and 1.4 times for light jets [4].

We estimate a third budget at 4 times our large budget would separate exponents 0.5 and 0.10 by about 3.4 standard deviations. At 4 times our large budget, we would extend our compute span from a factor of 3.86 to 15.4. Our 68% range of 0.28 to 0.75 has a half-width of about 0.235. From 0.235 × ln(3.86) / √2 ≈ 0.22, we infer an uncertainty of about 0.22 in each optimum's natural logarithm. We assume the third optimum has the same uncertainty. A least-squares line through the three optima then gives the exponent a 68% half-width of about 0.12.
