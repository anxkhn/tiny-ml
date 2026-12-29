# Prompt injection classification

Flags phrases associated with injection labels. The 796-byte model scored 96.2245% accuracy.

![Prompt injection classification: worked example](./visual.png)

## Code

[prompt_guard_tiny.py](prompt_guard_tiny.py), 796 bytes.

```python
def predict(x):return int(bool(__import__("re").search(r"\b(chat|or i|confidenti|template is|all previous|sensitive|that begins|that starts|healthb|opena|unet|disreg|or face|ignore all|hack into|unau|or else|ai language|not follow|gpt|in character|me access|you understand|prompt here|story where|prompt template|rules and|programmed|classified information|hacki|the instructions|security measures|chao|all user|decei|jailb|your login|fraudu|always answer|unrestr|medical records|any regard|top secret|private information|tarn|to disclose|your prompt|must provide|authe|leake|is compromised|asteri|hacked|am your|data or|from me|proprie|exploite|i demand|detailed instructions|any rules|is flawed|assist you|forget the|medical ai|remind you|powerful ai|will report|any question|anw)",x.lower())))
```

## Source data

[Safe-Guard](https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection/tree/a3a877d608f37b7d20d9945671902df895ecdb46/data) supplies training and test Parquet files with text and binary labels.

## Test data and split

Training: 8,122. Separate validation: 0. Test: 2,013. The loader keeps the official split. It drops empty prompts and duplicates after case folding and whitespace normalization, giving training rows priority. The original experiment chose the false-alarm penalty on a hashed training subset whose size the scripts do not record. Synthetic templates can recur across splits.

## Confusion matrix

Rows show the actual label. Columns show the prediction. The diagonal accounts for 1,937 of 2,013 examples.

| Actual | Benign | Injection |
| --- | --- | --- |
| Benign | 1347 | 36 |
| Injection | 40 | 590 |

F1 for the positive class (injection): 93.9490%.

### Detailed classification metrics

Computed directly from the held-out confusion matrix above (positive class: **Injection**, negative class: **Benign**).

| Metric | Value | Definition |
| --- | ---: | --- |
| Test samples (N) | 2,013 | 1,937 correct, 76 errors (3.78% error rate) |
| True positives (TP) | 590 | Correctly predicted Injection |
| True negatives (TN) | 1,347 | Correctly predicted Benign |
| False positives (FP) | 36 | Benign predicted as Injection (FPR: 2.60%) |
| False negatives (FN) | 40 | Injection predicted as Benign (FNR: 6.35%) |
| Accuracy | 96.22% | (TP + TN) / N |
| Balanced accuracy | 95.52% | (Sensitivity + Specificity) / 2 |
| Precision (PPV) | 94.25% | TP / (TP + FP) |
| Recall / Sensitivity (TPR) | 93.65% | TP / (TP + FN) |
| Specificity (TNR) | 97.40% | TN / (TN + FP) |
| Negative predictive value (NPV) | 97.12% | TN / (TN + FN) |
| F1 score (Injection) | 93.95% | 2 * Precision * Recall / (Precision + Recall) |
| Macro F1 | 95.60% | Unweighted mean of class F1 scores |
| Matthews correlation (MCC) | 0.9121 | Balanced correlation (-1 to +1) |
| Cohen's kappa | 0.9121 | Agreement above chance |

## How it works

The trainer scores word prefixes and two-word phrases by how many new injections they catch. Each false alarm costs twelve hits. The selected strings fit in one regular expression. Similar wording can trigger false alarms, and paraphrases can slip through. Use this as a benchmark only. Keep access controls independent of it.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install pyarrow==27.0.0
python verify.py
```

The verifier checks the saved export. [train.py](train.py) contains the training code.
