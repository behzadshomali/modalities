# task11 latent-overthinking analysis

Per-iteration correct&harr;wrong transition tables for the `noAlign_lastOnly`
controls (no MTP objective, no state aggregation), plus the T=9 LoopMTP main
model they are compared against.

Produced by `src/modalities/evaluation/overthinking_analysis.py` via
`src/modalities/sbatch/overthinking_analysis.sbatch` on 2026-09-19
(SLURM jobs 58214169, 58215898, 58216224, 58216234). Reproduce with:

```bash
sbatch --array=8,9,10,11,12,13 src/modalities/sbatch/overthinking_analysis.sbatch
```

Every run: `--horizon next`, 512 sequences x 2048 tokens of
`Nemotron-CC-highQuality-sampled_data_part_23_part_00_SMALL_EVAL.pbin`, final
checkpoint, bf16, 1000 bootstrap resamples. `next` is the unconfounded horizon
for the controls: with no MTP objective every iteration targets x_t+1 from the
same context.

## Does overthinking grow with T? (CC+math controls)

| T | final acc | ever correct, finally wrong | 95% CI |
|-|-|-|-|
| 3 | 43.95% | 4.15% | 4.10–4.21% |
| 7 | 44.11% | 5.90% | 5.83–5.97% |
| 9 | 43.88% | 6.75% | 6.67–6.83% |

Final-read-out accuracy is flat across T (43.95 / 44.11 / 43.88%): on
next-token accuracy over this shard the control does **not** degrade as iterations
increase. What does grow monotonically is the overthinking rate itself — the share
of tokens correct at some iteration and wrong at the final read-out. That quantity
makes no cross-iteration comparison, so it is the one number safe to quote.

## LoopMTP main model vs. the T=9 control

| model | T | MTP | aggregation | final acc | ever correct, finally wrong |
|-|-|-|-|-|-|
| `9MTP_align0.15` (main) | 9 | w/ MTP | gated combination | 44.19% | 3.78% |
| `9MTP_noAlign_lastOnly` (control) | 9 | w/o MTP | Only last | 43.88% | 6.75% |

Difference in final accuracy: **+0.31 pp** in favour of the
main model. Both are 12 blocks x 9 recurrences on the CC+math mix, trained to the
same 27,868-step schedule and scored on the identical shard, so the gap isolates
the MTP objective plus the gated aggregation against neither.

## Setup: CC+math mix (w/o MTP, Only last)

### T=3 — `T3_noAlign_lastOnly_next` (job 58215898_8)

| Recurrence | Stage pair | C&rarr;C | C&rarr;W | W&rarr;C | W&rarr;W | lost % (↓) | gained % (↑) | net % |
|-|-|-|-|-|-|-|-|-|
|**T=3**|**r1&rarr;r2**|178422|27775|83581|758798|13.47|9.92|+5.32|
|**T=3**|**r2&rarr;r3**|230008|31995|230869|555704|12.21|29.35|+18.97|
|**T=3**|**r3&rarr;final**|460877|0|0|587699|0.00|0.00|+0.00|

Per-iteration accuracy: r1=19.66%, r2=24.99%, r3=43.95%, final=43.95%

Ever correct at some iteration, wrong at the final read-out: **4.15%** (95% CI 4.10–4.21%).

### T=7 — `T7_noAlign_lastOnly_next` (job 58215898_9)

| Recurrence | Stage pair | C&rarr;C | C&rarr;W | W&rarr;C | W&rarr;W | lost % (↓) | gained % (↑) | net % |
|-|-|-|-|-|-|-|-|-|
|**T=7**|**r1&rarr;r2**|83765|28747|75723|860341|25.55|8.09|+4.48|
|**T=7**|**r2&rarr;r3**|128326|31162|49066|840022|19.54|5.52|+1.71|
|**T=7**|**r3&rarr;r4**|152520|24872|40020|831164|14.02|4.59|+1.44|
|**T=7**|**r4&rarr;r5**|174327|18213|49547|806489|9.46|5.79|+2.99|
|**T=7**|**r5&rarr;r6**|183773|40101|53924|770778|17.91|6.54|+1.32|
|**T=7**|**r6&rarr;r7**|207934|29763|254599|556280|12.52|31.40|+21.44|
|**T=7**|**r7&rarr;final**|462533|0|0|586043|0.00|0.00|+0.00|

Per-iteration accuracy: r1=10.73%, r2=15.21%, r3=16.92%, r4=18.36%, r5=21.35%, r6=22.67%, r7=44.11%, final=44.11%

Ever correct at some iteration, wrong at the final read-out: **5.90%** (95% CI 5.83–5.97%).

### T=9 — `T9_noAlign_lastOnly_next` (job 58214169_10)

| Recurrence | Stage pair | C&rarr;C | C&rarr;W | W&rarr;C | W&rarr;W | lost % (↓) | gained % (↑) | net % |
|-|-|-|-|-|-|-|-|-|
|**T=9**|**r1&rarr;r2**|45723|34799|43218|924836|43.22|4.46|+0.80|
|**T=9**|**r2&rarr;r3**|74651|14290|110122|849513|16.07|11.48|+9.14|
|**T=9**|**r3&rarr;r4**|111155|73618|47816|815987|39.84|5.54|-2.46|
|**T=9**|**r4&rarr;r5**|76382|82589|19754|869851|51.95|2.22|-5.99|
|**T=9**|**r5&rarr;r6**|80812|15324|162866|789574|15.94|17.10|+14.07|
|**T=9**|**r6&rarr;r7**|134082|109596|55707|749191|44.98|6.92|-5.14|
|**T=9**|**r7&rarr;r8**|96892|92897|27080|831707|48.95|3.15|-6.28|
|**T=9**|**r8&rarr;r9**|103707|20265|356398|568206|16.35|38.55|+32.06|
|**T=9**|**r9&rarr;final**|460105|0|0|588471|0.00|0.00|+0.00|

Per-iteration accuracy: r1=7.68%, r2=8.48%, r3=17.62%, r4=15.16%, r5=9.17%, r6=23.24%, r7=18.10%, r8=11.82%, r9=43.88%, final=43.88%

Ever correct at some iteration, wrong at the final read-out: **6.75%** (95% CI 6.67–6.83%).

## Setup: math-only "expert" mix (w/o MTP, Only last)

### T=7 — `T7_mathonly_noAlign_lastOnly_next` (job 58216234_11)

| Recurrence | Stage pair | C&rarr;C | C&rarr;W | W&rarr;C | W&rarr;W | lost % (↓) | gained % (↑) | net % |
|-|-|-|-|-|-|-|-|-|
|**T=7**|**r1&rarr;r2**|26461|16056|39886|966173|37.76|3.96|+2.27|
|**T=7**|**r2&rarr;r3**|47538|18809|29584|952645|28.35|3.01|+1.03|
|**T=7**|**r3&rarr;r4**|60745|16377|29455|941999|21.24|3.03|+1.25|
|**T=7**|**r4&rarr;r5**|77843|12357|45785|912591|13.70|4.78|+3.19|
|**T=7**|**r5&rarr;r6**|94482|29146|44452|880496|23.58|4.81|+1.46|
|**T=7**|**r6&rarr;r7**|116468|22466|257834|651808|16.17|28.34|+22.45|
|**T=7**|**r7&rarr;final**|374302|0|0|674274|0.00|0.00|+0.00|

Per-iteration accuracy: r1=4.05%, r2=6.33%, r3=7.35%, r4=8.60%, r5=11.79%, r6=13.25%, r7=35.70%, final=35.70%

Ever correct at some iteration, wrong at the final read-out: **4.04%** (95% CI 3.97–4.11%).

### T=9 — `T9_mathonly_noAlign_lastOnly_next` (job 58214169_12)

| Recurrence | Stage pair | C&rarr;C | C&rarr;W | W&rarr;C | W&rarr;W | lost % (↓) | gained % (↑) | net % |
|-|-|-|-|-|-|-|-|-|
|**T=9**|**r1&rarr;r2**|81449|30433|56681|880013|27.20|6.05|+2.50|
|**T=9**|**r2&rarr;r3**|107863|30267|40706|869740|21.91|4.47|+1.00|
|**T=9**|**r3&rarr;r4**|118758|29811|33982|866025|20.07|3.78|+0.40|
|**T=9**|**r4&rarr;r5**|130698|22042|37127|858709|14.43|4.14|+1.44|
|**T=9**|**r5&rarr;r6**|144977|22848|31743|849008|13.61|3.60|+0.85|
|**T=9**|**r6&rarr;r7**|160610|16110|47009|824847|9.12|5.39|+2.95|
|**T=9**|**r7&rarr;r8**|178822|28797|49151|791806|13.87|5.84|+1.94|
|**T=9**|**r8&rarr;r9**|200254|27719|174716|645887|12.16|21.29|+14.02|
|**T=9**|**r9&rarr;final**|374970|0|0|673606|0.00|0.00|+0.00|

Per-iteration accuracy: r1=10.67%, r2=13.17%, r3=14.17%, r4=14.57%, r5=16.01%, r6=16.85%, r7=19.80%, r8=21.74%, r9=35.76%, final=35.76%

Ever correct at some iteration, wrong at the final read-out: **6.05%** (95% CI 5.98–6.13%).

## Setup: T=9 LoopMTP main model (w/ MTP, gated combination)

### T=9 — `T9_main_align0.15_next` (job 58216224_13)

| Recurrence | Stage pair | C&rarr;C | C&rarr;W | W&rarr;C | W&rarr;W | lost % (↓) | gained % (↑) | net % |
|-|-|-|-|-|-|-|-|-|
|**T=9**|**r1&rarr;r2**|0|2|80160|968414|100.00|7.64|+7.64|
|**T=9**|**r2&rarr;r3**|62443|17717|13653|954763|22.10|1.41|-0.39|
|**T=9**|**r3&rarr;r4**|57807|18289|6009|966471|24.03|0.62|-1.17|
|**T=9**|**r4&rarr;r5**|59102|4714|21675|963085|7.39|2.20|+1.62|
|**T=9**|**r5&rarr;r6**|64324|16453|15759|952040|20.37|1.63|-0.07|
|**T=9**|**r6&rarr;r7**|72747|7336|107556|860937|9.16|11.11|+9.56|
|**T=9**|**r7&rarr;r8**|65759|114544|14000|854273|63.53|1.61|-9.59|
|**T=9**|**r8&rarr;r9**|40218|39541|1578|967239|49.58|0.16|-3.62|
|**T=9**|**r9&rarr;final**|27558|14238|435763|571017|34.07|43.28|+40.20|

Per-iteration accuracy: r1=0.00%, r2=7.64%, r3=7.26%, r4=6.09%, r5=7.70%, r6=7.64%, r7=17.20%, r8=7.61%, r9=3.99%, final=44.19%

Ever correct at some iteration, wrong at the final read-out: **3.78%** (95% CI 3.74–3.83%).

## Reading these tables

* `rK -> final` is the identity for every **control**: "Only last" has no
  aggregation, so the final read-out *is* rK. The all-zero C&rarr;W / W&rarr;C
  cells in that row are a consistency check, not a result. For the **main model**
  that row is a real transition — it is r9 against the gated combination.
* The `caveat` field inside the control .json files reads "next mode: for
  align_first_head=false models, r1..rK were never supervised on x_t+1; only
  'final' was". **It does not apply to the controls.** The string is selected from
  `--horizon` alone (`overthinking_analysis.py:494`) with no knowledge of whether
  the checkpoint carries an MTP objective. The controls have none — that is the
  point of task11 — so do not copy that sentence into the paper. For the main
  model the caveat *is* accurate.
* Intermediate iterations are read out through the shared lm_head that only the
  final iteration was trained against, the same logit-lens convention prior work
  uses. Expect low and jagged early-iteration accuracy for that reason alone; the
  per-pair ladder is not a clean picture of deliberation dynamics.
* The math-only arms are expert models scored on the **web-text** shard, i.e. out
  of domain. Their transition counts stay internally valid (same context, same
  target at every iteration) but their accuracies are not comparable with the
  CC+math rows.
* `T3_task11_mathonly` is absent: it is the one cell of the
  T=3/7/9 x {CC+math, math-only} grid whose training never finished.

