# Model comparison

DS5007 Assignment 2. Scores are Exact Match and token F1 on the same 1,000 SQuAD 1.1 development questions. Training time is wall-clock time on CPU. The full write-up is `report/Technical_Report.md`. The graphs are in `results/figures/`.

## The three approaches

| Approach | Parameters | Train questions | Train minutes | Dev Exact Match | Dev F1 | Answers visible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DistilBERT, overlapping windows | 66.4M | 1,500 (3,255 windows) | 29.3 | 40.60 | 50.89 | 100% |
| DistilBERT, truncated to 128 tokens | 66.4M | 1,500 | 18.3 | 26.80 | 36.25 | 83.1% |
| Transformer trained from scratch | 3.0M | 2,500 | 1.4 | 2.50 | 6.64 | 86.5% |

The windowed DistilBERT model is the one to keep. It is 13.8 Exact Match and 14.6 F1 above truncation, because stride-48 windows put back the answers that the first 128 tokens cut off. That costs about 11 extra minutes and about 2.25 windows per question.

## Strengths and limitations

**Windows.** The pretrained encoder already knows a great deal of English, and every gold answer is inside some window. Validation F1 was still rising after epoch 2 (45.4 then 46.7), so this fine-tune is not finished. The score is for a 1,500-question, 128-token run, not for a full SQuAD training job at length 384. Negative windows add training cost, and the model can still prefer a wrong span in a window that does not contain the answer.

**Truncation.** Same encoder, one feature per question, 18.3 minutes. It is the better engineering choice when the length limit is long enough to hold the answer. At 128 WordPiece tokens it is not: 16.9% of development answers are invisible, and the model cannot be right on those. Examples recovered only by windows include “Wade Phillips”, “65.5 million years ago”, and “Ilkhanate”.

**From scratch.** About 22 times fewer parameters, and the 2,500-question run finishes in 1.4 minutes. It is the right model for the sweeps below, and a 20-example memorization check reached 100% Exact Match, so the span loss works. Without pretraining, development F1 stays under 10. Training loss falls while validation F1 peaks at epoch 2 and then drops, which is overfitting.

`results/figures/time_vs_f1.png` puts the three costs on one chart. Thirty CPU minutes of windowed fine-tuning reach 50.89 F1. One or two minutes of scratch training stay under 9 F1.

## What the sweeps change

These runs use the from-scratch encoder only. The 2-layer, length-128, 2,500-question model is the middle point of each row.

| Factor | Settings | Dev Exact Match | Dev F1 | Train minutes |
| --- | --- | --- | ---: | ---: |
| Training questions | 800 / 2,500 / 5,000 | 1.60 / 2.50 / 3.10 | 8.24 / 6.64 / 8.19 | 0.8 / 1.4 / 2.1 |
| Maximum length | 64 / 128 / 192 | 2.40 / 2.50 / 1.70 | 7.34 / 6.64 / 7.57 | 0.7 / 1.4 / 1.6 |
| Encoder layers | 1 / 2 / 4 | 1.50 / 2.50 / 2.30 | 6.20 / 6.64 / 7.62 | 0.6 / 1.4 / 2.3 |

More data raises Exact Match slightly. A longer paragraph leaves more answers visible (51.9% at length 64, 96.5% at length 192) and does not raise F1, because the scratch encoder has not learned to use the extra tokens. Four layers gain about one F1 point over one layer and take about four times as long. None of these changes approaches the pretrained models.

## Which approach to submit as the system

Load `checkpoints/distilbert_window` for prediction. Use truncation only as the ablation that shows what the length limit costs. Use the scratch checkpoints to document architecture, data size, and sequence length. Loading instructions are in `README.md`, and `python demo.py --checkpoint checkpoints/distilbert_window` runs the assignment’s Alan Turing example.
