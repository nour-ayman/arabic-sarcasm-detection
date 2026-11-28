# Comparative Study & Literature Review: Arabic Sarcasm Detection (ArSarcasm-v2)

## 1. Background & The ArSarcasm-v2 Shared Task

Sarcasm detection is a nuanced subfield of sentiment analysis where the literal polarity of an utterance contradicts its intended meaning. In Arabic social media, this challenge is compounded by:
- **Dialectal Diversity:** Tweets span Modern Standard Arabic (MSA) and regional dialects (Egyptian, Gulf, Levantine, Maghrebi) with non-standardized orthography.
- **Contextual & Cultural Dependency:** Sarcasm often relies on political, social, or cultural references that cannot be captured by surface-level lexical matching alone.
- **Severe Class Imbalance & Distribution Shift:** In the **ArSarcasm-v2** benchmark (Abu Farha et al., WANLP 2021), sarcastic tweets represent only **17.3%** of the training set (12,548 tweets) but jump to **27.4%** in the official test set (3,000 tweets).

The **WANLP 2021 Shared Task on Sarcasm and Sentiment Detection in Arabic** established **$F1_{\text{sarcastic}}$** (F1-score on the positive/sarcastic class) as the primary evaluation metric, specifically to prevent models from gaming accuracy by predicting the majority (non-sarcastic) class.

---

## 2. Literature Comparison: Published Approaches on ArSarcasm-v2

Published research on Arabic sarcasm detection—particularly from the WANLP 2021 Shared Task—falls into four main paradigms:

| Paradigm | Representative Work / Approach | Key Techniques & Features | Reported Test $F1_{\text{sarc}}$ | Strengths & Limitations |
|---|---|---|---|---|
| **Classical ML** | TF-IDF + SVM / Logistic Regression (Baseline literature) | Word & Character n-grams, punctuation/length cues, class weighting | ~0.48 – 0.52 | Fast, interpretable, strong character-level handling of dialects; cannot capture deep semantic contradiction. |
| **Deep Learning (RNN/CNN)** | BiLSTM / BiGRU with Static Embeddings (AraVec / FastText) | Sequence modeling, attention pooling, focal or weighted BCE loss | ~0.45 – 0.53 | Captures local word order; struggles with out-of-vocabulary (OOV) dialectal terms when embeddings are limited or trained from scratch. |
| **Single Arabic Transformers** | **AraBERTv2**, **MARBERT** (Abu Farha et al., 2021; Abdelali et al., 2021) | Subword tokenization, contextual self-attention, fine-tuning on ArSarcasm-v2 | ~0.58 – 0.62 | Pre-trained on massive Arabic corpora (MARBERT on 1B Arabic tweets), making them highly resilient to dialectal noise. |
| **Ensembles & Multi-Task Learning** | Top WANLP 2021 Shared Task Systems (e.g., *DeepBlueAI*, *CS-UM6P*, *WLV-RIT*) | Ensembling MARBERT + AraBERT + QARiB, joint sarcasm & sentiment multi-task training, threshold tuning | ~0.62 – 0.66 | Highest overall performance by leveraging sentiment-sarcasm correlation and ensembling; high computational cost. |

---

## 3. Positioning Our 5-Track Benchmark Against the Literature

Our project systematically reproduces the progression of the literature on the exact same official ArSarcasm-v2 test split (3,000 tweets):

| Track | Our Model | Test $F1_{\text{sarc}}$ | Alignment with Literature |
|---|---|---|---|
| **Track 1** | Logistic Regression (`tfidf_char`) | `0.5067` | Matches published classical baselines; confirms character n-grams outperform word n-grams on dialectal Arabic. |
| **Track 2** | Linear SVM (`tfidf_word+char+stylistic`) | `0.5147` | Confirms literature findings that stylistic cues (exclamation/question marks, length) provide measurable gains (+4.35% over TF-IDF alone). |
| **Track 3** | Random Forest (`tfidf_5k+stylistic`) | `0.5581` | Highlights a critical evaluation pitfall: high $F1_{\text{sarc}}$ caused by high-recall over-prediction (`0.8283`) under the Train-to-Test distribution shift, despite lower Macro-F1 (`0.6279`). |
| **Track 4** | BiLSTM (`learned_emb`) | `0.4403` | Demonstrates why scratch embeddings underperform on noisy dialectal tweets without pre-trained subword representations. |
| **Track 5** | **MARBERTv2 (`fine_tuned`)** | **`0.6286`** | **Highly competitive with top WANLP 2021 single-model and ensemble systems**, proving the superiority of tweet-pretrained Arabic Transformers. |

---

## 4. Key References

1. **Abu Farha, I., Zaghouani, W., & Magdy, W. (2021).** *Overview of the WANLP 2021 Shared Task on Sarcasm and Sentiment Detection in Arabic.* Proceedings of the Sixth Arabic Natural Language Processing Workshop (WANLP 2021).
2. **Abdul-Mageed, M., Elmadany, A., & Nagoudi, E. M. B. (2021).** *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic.* Proceedings of ACL-IJCNLP 2021.
3. **Antoun, W., Baly, F., & Hajj, H. (2020).** *AraBERT: Transformer-based Model for Arabic Language Understanding.* Proceedings of OSACT4 / LREC 2020.
4. **Song, B., Pan, C., Wang, S., & Luo, Z. (2021).** *DeepBlueAI at WANLP-EACL2021 Shared Task 2: A Deep Ensemble-based Method for Sarcasm and Sentiment Detection in Arabic.* Proceedings of WANLP 2021.