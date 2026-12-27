# Asdak Eh? (قصدك إيه؟)

A pixel-art demo of our Phase 2 model. "Asdak eh?" is Egyptian Arabic for "What do you mean?", which is the question sarcasm always raises.

Wezza the goose reads a tweet and decides whether the writer means it.

| Mode | What it does | Needs the model file |
|---|---|---|
| **Beat Wezza** | Guess 48 real test tweets, then compare with Wezza and the true label | No |
| **Write your own** | Type any Arabic tweet and get a live answer | Yes |

## Run it

Run these from the main project folder.

1. Install the packages:

   ```bash
   uv sync
   ```

2. Get the trained model. `notebooks/phase2/05_final_model.ipynb` saves it to Google Drive as `nlp_phase2/model/sentiment_seed42.pt`. Put it here:

   ```text
   app/model/sentiment_seed42.pt
   ```

   The file is too large for GitHub, so it is not in this repository.

3. Start the app. The first start needs internet to download the small MARBERTv2 tokenizer files. After that it works offline.

   ```bash
   uv run python app/server.py
   ```

   It opens http://localhost:8000. Press `Ctrl+C` to stop it.

To play without the model, open `app/web/index.html` in a browser.

## Check the model

```bash
uv run python app/server.py --check
```

This scores the 48 demo tweets on your computer and compares them with the scores saved from Colab.

## How it works

```text
your tweet -> clean_v3 -> MARBERTv2 tokenizer -> trained model -> probability -> 0.5 or more: sarcastic
```

- `server.py`: a small local web server. It only accepts connections from your own computer.
- `predictor.py`: loads the model and scores one tweet. It uses the same cleaning and model code as training.
- `web/`: the page itself.
- `check.json`: reference scores for the check.

## Good to know

- **Beat Wezza** shows saved answers from the final model, which averages three models (test `F1_sarc` 0.6326).
- **Write your own** uses one of those three (seed 42, test `F1_sarc` 0.6331 on its own) so it runs well without a GPU.
- The 48 tweets were hand-picked to suit a classroom. Wezza is right on 38 of them (79%), the same accuracy as on the full test set.
- The model knows Arabic script only, and it still makes mistakes, especially on Gulf and Levantine tweets.
