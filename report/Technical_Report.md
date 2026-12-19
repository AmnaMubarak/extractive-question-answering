# Extractive Question Answering on SQuAD 1.1

**Amna Mubarak**\
DS5007 — Natural Language Processing, Fall 2026\
Programming Assignment 2\
19 November 2026

## 1. Problem

Extractive question answering takes a paragraph and a question and returns a continuous span copied from the paragraph. The model predicts the first and last token of that span. It does not write a new sentence. Given “Alan Turing … introduced the concept of the Turing machine in 1936” and the question “In which year did Alan Turing introduce the Turing machine?”, the span is “1936”.

This report compares three Transformer systems on SQuAD 1.1: a small encoder trained from scratch, DistilBERT fine-tuned with truncated paragraphs, and the same fine-tune with overlapping windows. It also measures the effect of training-set size, maximum length, and depth.

## 2. Dataset and preprocessing

SQuAD 1.1 has 87,599 training questions and 10,570 development questions. Each example is a Wikipedia paragraph, a question, and a character offset for the answer. The files are `data/train-v1.1.json` and `data/dev-v1.1.json`.

The full training set is too large for this CPU, which the assignment allows. Every model is scored on the same frozen sample of 1,000 official development questions. Another 400 questions, drawn from paragraphs that are excluded from training, are used only to pick the best epoch. The training pool is shuffled once with seed 42, and smaller sets are prefixes of that shuffle, so 800 questions sit inside 2,500, which sit inside 5,000. The split is `data/splits_val400_dev1000_seed42.json`.

Each example is packed as `[CLS] question [SEP] paragraph [SEP]`. The question is limited to 64 tokens, with at least 16 tokens kept for the paragraph. The gold character span is aligned onto the paragraph tokens. A window that does not contain the full answer is trained to point at `[CLS]`. At test time the decoder still returns a paragraph span: the end must fall at or after the start, and the span may be at most 30 tokens. The best score across windows is the answer.

The scratch model uses a 20,000-word vocabulary learned from the training pool. DistilBERT uses WordPiece. Predicted offsets are mapped back to the original paragraph, so the extracted string keeps its original capitalization.

Exact Match and token F1 follow the official SQuAD normalization: lowercase, no punctuation, articles a/an/the removed, and whitespace collapsed. Several gold answers are scored by the best one. Figures below use the 0–100 scale.

Shortening the paragraph deletes answers. The first 200 characters keep 38.9% of gold answers, the first 400 keep 65.2%, and the first 800 keep 94.0%. At 128 WordPiece tokens, truncation keeps 83.1%. Overlapping windows with stride 48 keep 100%, at 2.25 windows per question on average. At 384 tokens, truncation already keeps every answer in this sample, so windows matter when the limit is short. The curves are in `results/figures/answer_retention.png`.

## 3. Approaches and architectures

Every model uses a Transformer encoder and two linear heads, one for the start index and one for the end index. The loss is the average of the two cross-entropies. Because the heads are independent, decoding searches only legal spans.

**From scratch.** `ExtractiveTransformerQA` is a pre-norm encoder trained from random weights. The base setting is width 128, 4 heads, 2 layers, and feed-forward width 512, about 3.0 million parameters. Token embeddings are scaled by the square root of the width. A segment embedding marks question tokens and paragraph tokens. Dropout is 0.1. A check on 20 short questions, 35 epochs, dropout off, reached 100% Exact Match. The labels and the loss work. The low development scores below come from lack of pretraining.

**DistilBERT, truncated.** A pretrained 6-layer DistilBERT encoder (hidden size 768) is kept and its language-model head is replaced by the two span heads. The encoder is fine-tuned as well. The network has 66.4 million parameters and no segment embedding; `[SEP]` marks the boundary. Tokens past position 128 are dropped. On the 1,500-question fine-tune, 81.9% of gold answers survived that cut.

**DistilBERT, overlapping windows.** The same network and the same 128-token limit are used. The paragraph slides forward with stride 48, so neighboring windows share 48 tokens. Those 1,500 questions become 3,255 features, and every training answer appears in some window.

The three choices follow the measurements above. A scratch encoder is the one that can be resized for the sweeps. DistilBERT already encodes general English, so a small SQuAD subset can adapt it. Windows exist because, at 128 tokens, truncation hides about one answer in six.

## 4. Experimental setup

Training used CPU and PyTorch. Scratch runs use AdamW at 3e-4, weight decay 0.01, batch size 32, and 5 epochs. DistilBERT uses 3e-5 on the encoder, 1e-4 on the new heads, batch size 8, and 2 epochs. The learning rate warms up for 10% of steps and then decays. Gradients are clipped at norm 1. The checkpoint with the best validation F1 is the one tested on the development sample.

| Run | Change | Questions | Max tokens | Epochs |
| --- | --- | ---: | ---: | ---: |
| DistilBERT, truncated | first window only | 1,500 | 128 | 2 |
| DistilBERT, windows | stride 48 | 1,500 | 128 | 2 |
| Scratch, data size | 800, 2,500, 5,000 | varies | 128 | 5 |
| Scratch, length | 64, 128, 192 | 2,500 | varies | 5 |
| Scratch, depth | 1, 2, or 4 layers | 2,500 | 128 | 5 |

The length-128, 2-layer scratch result is the 2,500-question run.

## 5. Results

`results/figures/training_curves.png` plots loss and validation F1. Windowed DistilBERT moves from validation F1 45.4 to 46.7, with training loss 2.47 then 1.30. Truncated DistilBERT climbs from 25.1 to 35.3, and its loss falls from 3.59 to 2.18. Both are still improving at epoch 2. The scratch model with 2,500 questions is different: loss falls from 4.35 to 2.62 over five epochs, while validation F1 peaks at 7.69 on epoch 2 and then declines. That epoch-2 checkpoint is the one evaluated.

Development scores on the shared 1,000 questions:

| Model | Params | Minutes | EM | F1 | Answer visible |
| --- | ---: | ---: | ---: | ---: | ---: |
| DistilBERT, windows | 66.4M | 29.3 | 40.60 | 50.89 | 100% |
| DistilBERT, truncated | 66.4M | 18.3 | 26.80 | 36.25 | 83.1% |
| Scratch, 5,000 questions | 3.0M | 2.1 | 3.10 | 8.19 | 86.5% |
| Scratch, 800 questions | 3.0M | 0.8 | 1.60 | 8.24 | 86.5% |
| Scratch, 2,500 questions | 3.0M | 1.4 | 2.50 | 6.64 | 86.5% |
| Scratch, length 64 | 3.0M | 0.7 | 2.40 | 7.34 | 51.9% |
| Scratch, length 192 | 3.0M | 1.6 | 1.70 | 7.57 | 96.5% |
| Scratch, 4 layers | 3.4M | 2.3 | 2.30 | 7.62 | 86.5% |
| Scratch, 1 layer | 2.8M | 0.6 | 1.50 | 6.20 | 86.5% |

`results/figures/approach_comparison.png` shows the same gap. Windows gain 13.8 Exact Match and 14.6 F1 over truncation, in line with the 16.9% of development answers that truncation never shows the model.

On the scratch encoder alone, more data lifts Exact Match from 1.60 to 2.50 to 3.10, while F1 stays between 6.6 and 8.2 (`results/figures/data_size.png`). Length 64 leaves 51.9% of answers visible and scores 7.34 F1; length 192 leaves 96.5% visible and scores 7.57 F1 (`results/figures/sequence_length.png`). One layer scores 6.20 F1 in 0.6 minutes. Four layers score 7.62 F1 in 2.3 minutes (`results/figures/depth.png`). Extra depth buys about one F1 point.

By answer type, windowed DistilBERT scores highest on dates (Exact Match 62.9, F1 67.6, 97 questions). Names and numbers are near 42–43 Exact Match and about 53 F1. Multi-word answers score 32.8 / 46.9 (238 questions). Single-word answers score 30.6 / 39.7 (124 questions), because a wrong word shares nothing with the gold word.

## 6. Model comparison

**Windows** are the best system: a pretrained encoder, and every answer visible. The cost is 66.4 million parameters, 29.3 CPU minutes, and 3,255 features from 1,500 questions. Validation F1 was still rising at epoch 2, so a longer fine-tune would likely do better. This is a small-subset score, not a full SQuAD leaderboard entry. Windows that do not contain the answer still consume training steps.

**Truncation** uses the same encoder for 18.3 minutes and one feature per question. It is preferable when the length limit holds the answer. At 128 tokens it does not: one development answer in six is invisible. Windows recover cases such as “Wade Phillips”, “65.5 million years ago”, and “Ilkhanate”, where truncation returned a different phrase from the opening of the paragraph.

**From scratch** has about 22 times fewer parameters and trains in 1.4 minutes at 2,500 questions. It is the right tool for the sweeps, and the memorization check shows that it can represent the task. Without pretraining, development F1 stays under 10. Loss falls while validation F1 peaks and then drops, which is overfitting. Longer inputs and a deeper stack do not close the gap.

`results/figures/time_vs_f1.png` makes the tradeoff plain. About 30 CPU minutes of windowed fine-tuning reach 50.89 F1. One or two minutes of scratch training stay under 9 F1. For the scratch model, the missing piece is pretrained features, not minutes of compute.

## 7. Error analysis

Twelve failures of the windowed model are listed in `results/error_analysis.md`. The answer was inside the input in every case. Ten are summarized below.

| Question asks for | Gold | Prediction | Failure |
| --- | --- | --- | --- |
| When Zwilling became active | June 1521 | Christmas | Another date in the passage |
| When the Packers reached 13-0 | 2011 | Green Bay Packers | Team name next to the year |
| Year the special aired | 1983 | Five Doctors | Episode title instead of the year |
| Manning’s interceptions | 17 | 2,249 yards | The wrong statistic |
| Camera resolution | 5K | 36 | A different number |
| Carolina’s yard line | 24 | regulation | The clock phrase, not the yard line |
| Monument to the uprising | Warsaw Uprising Monument | Wincenty Kućma was erected… | Span starts at the sculptor |
| Winner of Super Bowl XXXIII | Broncos | Peyton Manning | A person instead of the team |
| Center renamed after whom | Kennedy | 1963 | The year in the same sentence |
| Where the Dutch delta begins | Millingen aan de Rijn | Lake Constance | Another place on the Rhine |

Two further multi-word errors in the file show the same boundary problem. The model returns “Political Islam” instead of “all spheres of life”, and it copies the next sentence about enthusiastic teachers instead of “student motivation and attitudes towards school”.

The failures fall into three groups. The model selects another entity of the same kind, usually a second number, date, name, or place. It finds the right sentence and then starts or stops on the wrong token. Or it returns a nearby phrase of the wrong type, such as a person where the question asks for a team. Windows remove the errors in which the answer was never shown. They do not remove these confusions. That matches the category table: dates, often a single distinctive token, score highest, and single-word answers score lowest.

## 8. Conclusions

Overlapping windows on fine-tuned DistilBERT are the best of the three approaches: 40.60 Exact Match and 50.89 F1, against 26.80 and 36.25 for truncation and under 4 Exact Match for every scratch setting. The gain matches the coverage gap at 128 tokens and costs about 11 extra CPU minutes.

The scratch sweeps answer the architecture questions. More data moves Exact Match only from 1.60 to 3.10. Length and depth move F1 by about one point. Pretraining dominates all three. The scratch model can memorize a few short examples, and it cannot yet read SQuAD.

The best model’s remaining mistakes are span errors inside a paragraph it did see: the wrong number, the neighboring name, or a boundary that starts too late. A longer fine-tune on more than 1,500 questions is the practical next step. On a GPU, a limit near 384 tokens would make truncation nearly as complete as windows on this dataset.

## References

Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT*.

Rajpurkar, P., Zhang, J., Lopyrev, K., and Liang, P. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text. *EMNLP*.

Sanh, V., Debut, L., Chaumond, J., and Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. *NeurIPS EMC2 Workshop*.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., and Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS*.
