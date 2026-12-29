# 100 ML datasets and eight tiny classifiers that cleared 90%

**Start with speech.** [This Python file](fsdd.py) recognizes all ten spoken digits from waveform samples. It got **286/300 correct in 2,598 bytes**. For a demo under 500 bytes, try [pen trajectories](pendigits.py) or [food spectroscopy](Strawberry.py). For a headline image challenge, try Fashion-MNIST next. I found a promising published model but did not verify its compressed accuracy.

This is a curated list of familiar benchmarks and some smaller research datasets chosen for compression experiments. The numbering groups datasets by domain. It is not a download or citation ranking. Scores are representative baselines, sometimes historical, not current records. No two datasets should be ranked by raw accuracy alone.

## Eight picks with measured test results

All eight use the full label set and the publisher's train/test files or recording rule. I fit logistic regression on train, rounded weights to signed bytes, embedded them as Base64 and scored the resulting Python functions. I selected these examples after looking at results across datasets. This was exploratory, not a preregistered evaluation. **BA** is balanced accuracy, the mean recall across classes.

|Rank and classifier source|Train|Test correct|Accuracy|BA|Bytes|What makes it interesting, and the catch|
|---|---:|---:|---:|---:|---:|---|
|1. [FSDD](fsdd.py)|2700|286/300|95.33|95.33|2598|Speech from samples, including the spectral front end. The same six speakers appear on both sides. It says nothing about new speakers.|
|2. [UCI HAR](har.py)|7352|2827/2947|95.93|95.83|4673|Six activities on held-out people. Input is the published feature vector, so this does not include raw accelerometer processing.|
|3. [PenDigits](pendigits.py)|7494|3168/3498|90.57|90.67|457|Ten digits from just eight pen coordinates in sequence. Different writers. Narrow margin over the target. This is trajectory data, distinct from MNIST.|
|4. [Strawberry](Strawberry.py)|613|336/370|90.81|91.84|431|Detect authentic strawberry purée from an infrared spectrum. No claim about arbitrary foods or instruments.|
|5. [Plane](Plane.py)|105|102/105|97.14|97.26|1557|Seven aircraft shapes from outline sequences. The archive already extracted the outline. Two classes are wing configurations of the same aircraft.|
|6. [ItalyPowerDemand](ItalyPowerDemand.py)|67|994/1029|96.60|96.60|145|Identify the half of the year from one day of electricity use. This is seasonal classification, not forecasting.|
|7. [ECGFiveDays](ECGFiveDays.py)|23|827/861|96.05|96.03|297|Tell two recording dates apart for **one person**. This is a striking signal demo but has no demonstrated diagnostic value.|
|8. [Coffee](Coffee.py)|28|28/28|100|100|495|Arabica versus Robusta from infrared measurements. A perfect result on a very small test set is weak evidence of generalization.|

**Accounting.** Bytes are the entire uncompressed `.py` file, including imports, prediction logic, constants and encoded weights. Call `predict(x)` with one float64 NumPy vector in dataset order. FSDD takes decoded mono PCM samples in original signed 16-bit units cast to float64. It computes windowed spectra, log bands and temporal averages internally. Excluded: interpreter, NumPy including FFT, standard library, file decoding, training, working RAM and any preprocessing already baked into the published input. None is a standalone executable under 10 KB. There are no downloaded model dependencies. [Training and scoring](measure.py) · [logged results](results.txt) (name, train, test, classes, model inputs, correct, accuracy %, bytes, BA %).

**Split sources:** [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset#usage) uses indices 0–4 for test and 5–49 for train per speaker and digit. [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) partitions volunteers. [PenDigits](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits) and [OptDigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) use the supplied `.tra` and `.tes` files. UCR rows link to the archive descriptions; I used the original `_TRAIN.txt` and `_TEST.txt`, without resampling. Iris, Wine and WDBC use a separate stratified 25% holdout, seed 42. They cannot qualify for the official-split shortlist.

## How to read the 100 rows

Scores are percentages unless marked. **Tiny / wow**: **Yes** = measured here under 10,000 source bytes; **Local** = same, custom split only; **Try** = credible experiment, unverified; **Long** = low confidence; **No** = no credible route identified; **n/a** = different metric or task. H/M/L rates how surprising a few-hundred-byte result would be, not how likely it is. A dash means ordinary accuracy is not the benchmark. **Measured** rows use our small model as the reference baseline. Other scores describe larger published systems. The links in each section identify the corresponding result tables.

### 1. Computer vision

[CLIP](https://arxiv.org/abs/2103.00020) = linear probe on ViT-L/14 at 336 px, using the paper's split and metric (mpc = mean per class). [CNN](https://arxiv.org/abs/1707.09725) = baseline mean test score. [KM](https://github.com/rois-codh/kmnist#benchmarks) = PreActResNet-18. [Med](https://www.nature.com/articles/s41597-022-01721-8/tables/4) = first 28-pixel ResNet row, accuracy column, not AUC. [MedMNIST definitions and splits](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py). Gray = one channel.

|#|Dataset|Task / classes|Input|Baseline|Tiny / wow|
|---:|---|---|---|---|---|
|1|MNIST|Digits 10|28×28 gray|KM 99.56|Try / M|
|2|[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)|Clothes 10|28×28 gray|ResNet18 94.9|Try / H|
|3|KMNIST|Kuzushiji 10|28×28 gray|KM 97.82|Try / H|
|4|[EMNIST Balanced](https://arxiv.org/abs/1709.09161)|Characters 47|28×28 gray|88.3|Long / H|
|5|[Sign Language MNIST](https://pmc.ncbi.nlm.nih.gov/articles/PMC9078784/)|Static letters 24|28×28 gray|Study 99.67|Try / H|
|6|OptDigits|Digits 10|8×8 block counts|Measured 95.10|Yes / M|
|7|SVHN cropped|Digits 10|32×32 RGB|CNN 96.28|Long / H|
|8|CIFAR-10|Objects 10|32×32 RGB|CLIP 97.9|Long / H|
|9|CIFAR-100|Fine objects 100|32×32 RGB|CLIP 87.4|No / H|
|10|STL-10|Objects 10|96×96 RGB|CLIP 99.7|Long / H|
|11|ImageNet-1K|Objects 1000|RGB photos|CLIP 85.4|No / H|
|12|GTSRB|Signs 43|Variable RGB crops|CNN 99.18|Try / H|
|13|[Quick, Draw!](https://arxiv.org/abs/1912.11258)|Sketches 345|Strokes or raster|Inception 74.22, study subset|No / H|
|14|Cats vs Dogs / Asirra|Species 2|RGB photos|CNN 94.37|Long / H|
|15|Oxford-IIIT Pets|Breeds 37|RGB photos|CLIP 95.1 mpc|No / H|
|16|Oxford Flowers 102|Species 102|RGB photos|CLIP 99.2 mpc|No / H|
|17|Food-101|Dishes 101|RGB photos|CLIP 95.9|No / H|
|18|Stanford Cars|Models 196|RGB photos|CLIP 91.5|No / H|
|19|FGVC Aircraft|Variants 100|RGB photos|CLIP 71.6 mpc|No / H|
|20|FER2013|Expressions 7|48×48 gray faces|CLIP 72.9|No / H|
|21|[EuroSAT](https://arxiv.org/abs/1709.00029)|Land use 10|64×64 RGB or 13 bands|RGB ResNet50 98.57|Try / H|
|22|RESISC45|Aerial scenes 45|256×256 RGB|CLIP 94.9|No / H|
|23|PCam|Metastasis 2|96×96 RGB histology|CLIP 85.6|Long / H|
|24|[NIH Malaria](https://doi.org/10.7717/peerj.4568)|Parasitized cell 2|RGB cell crops|Study 95.9|Try / H|
|25|PathMNIST|Tissue 9|28×28 RGB|Med 90.7|Long / H|
|26|PneumoniaMNIST|Pneumonia 2|28×28 gray X-ray|Med 85.4|Long / H|
|27|BreastMNIST|Lesion group 2|28×28 gray ultrasound|Med 86.3|Long / H|
|28|DermaMNIST|Skin lesions 7|28×28 RGB|Med 73.5|No / H|
|29|BloodMNIST|Blood cells 8|28×28 RGB|Med 95.8|Try / H|
|30|OrganAMNIST|Organs 11|28×28 axial CT|Med 93.5|Try / H|
|31|ChestMNIST|14 concurrent findings|28×28 gray X-ray|Med 94.7 label-wise, AUC .768|n/a / –|
|32|OCTMNIST|Retinal disease 4|28×28 gray OCT|Med 74.3|No / H|
|33|RetinaMNIST|Ordinal severity 5|28×28 RGB fundus|Med 52.4|No / H|
|34|DTD|Textures 47|RGB photos|CLIP 83.0|No / H|
|35|SUN397|Scenes 397|RGB photos|CLIP 82.2|No / H|
|36|Birdsnap|Bird species 500|RGB photos|CLIP 79.9|No / H|

### 2. NLP, text classification and language

[FT](https://arxiv.org/abs/1607.01759) = fastText bigrams, Table 1. [BERT](https://arxiv.org/abs/1810.04805) = BERT-Large test results, including task-specific GLUE metrics. [SVM](https://www.mdpi.com/2227-7390/8/5/851) = Table 2. Language ID results depend heavily on the exact language mix, script overlap and text length.

|#|Dataset|Task / classes|Input|Baseline|Tiny / wow|
|---:|---|---|---|---|---|
|37|AG News|Topic 4|Headline + description|FT 92.5|Long / H|
|38|Sogou News|Topic 5|Chinese news in pinyin|FT 96.8|Long / H|
|39|DBpedia 14|Entity type 14|Title + abstract|FT 98.6|Try / H|
|40|Yelp Polarity|Sentiment 2|Reviews|FT 95.7|Long / H|
|41|Yelp Full|Rating 5|Reviews|FT 63.9|No / H|
|42|Yahoo Answers|Topic 10|Questions + answers|FT 72.3|No / H|
|43|Amazon Full|Rating 5|Reviews|FT 60.2|No / H|
|44|Amazon Polarity|Sentiment 2|Reviews|FT 94.6|Long / H|
|45|IMDb|Sentiment 2|Movie reviews|SVM 88.32|Long / H|
|46|20 Newsgroups|Topic 20|Posts|SVM 70.03|No / H|
|47|[SMS Spam Collection](https://doi.org/10.1145/2034691.2034742)|Spam 2|SMS|SVM 97.64|Try / M|
|48|[WiLI-2018](https://arxiv.org/abs/1801.07779)|Language 235|Wikipedia paragraphs|Study 88.30|No / H|
|49|SST-2|Sentiment 2|Sentences|BERT 94.9|Long / H|
|50|MNLI|Inference 3|Sentence pair|BERT 86.7 matched|No / H|
|51|QNLI|Entailment 2|Question + sentence|BERT 92.7|No / H|
|52|RTE|Entailment 2|Sentence pair|BERT 70.1|No / H|
|53|CoLA|Acceptability 2|Sentence|BERT MCC .605|n/a / –|
|54|QQP|Duplicate 2|Question pair|BERT F1 72.1|n/a / –|
|55|MRPC|Paraphrase 2|Sentence pair|BERT F1 89.3|n/a / –|
|56|STS-B|Similarity regression|Sentence pair|BERT Spearman .865|n/a / –|
|57|SQuAD v1.1|Answer extraction|Question + passage|BERT F1 90.9|n/a / –|
|58|SWAG|Choose ending 4|Context + choices|BERT 86.3|No / H|

### 3. Audio, speech and music

[CAT](https://arxiv.org/abs/2303.07626) reports AudioSet and ESC-50. [Musicnn](https://arxiv.org/abs/1909.06654) reports tag metrics and the fault-filtered GTZAN pipeline. AUC and mAP are on a 0–1 scale. Lower WER and EER are better.

|#|Dataset|Task / classes|Input|Baseline|Tiny / wow|
|---:|---|---|---|---|---|
|59|FSDD|Spoken digits 10|Variable 8 kHz mono|Measured 95.33|Yes / H|
|60|[Speech Commands v2](https://arxiv.org/abs/2104.00769)|Words 35|Up to 1 s, 16 kHz|KWT-3 97.51|Long / H|
|61|[LibriSpeech](https://arxiv.org/abs/2006.11477)|Transcription|16 kHz read speech|wav2vec 2.0 WER 1.8 clean, 3.3 other|n/a / –|
|62|[VoxCeleb1-O](https://arxiv.org/abs/2005.07143)|Speaker verification|Utterance pairs|ECAPA EER 0.87|n/a / –|
|63|ESC-50|Environmental sounds 50|5 s clips|CAT 96.4, five folds|No / H|
|64|AudioSet|Multilabel events|10 s clips|CAT mAP .478|n/a / –|
|65|GTZAN|Genre 10|30 s excerpts|VGGish + SVM 77.58|No / H|
|66|MagnaTagATune|Music tags|Audio excerpts|Musicnn AUC .9069|n/a / –|
|67|Million Song Dataset tags|Music tags|Matched audio previews|Musicnn AUC .8801|n/a / –|

### 4. Tabular, structured, scientific and healthcare

[FTT](https://arxiv.org/abs/2106.11959) = FT-Transformer in the authors' benchmark, using its specific subsets and partitions. [UCI study](https://arxiv.org/abs/2402.05680) = selected reported comparison scores; these are study-specific. RMSE is lower-is-better. The three local experiments use [scikit-learn toy data](https://scikit-learn.org/stable/datasets/toy_dataset.html).

|#|Dataset|Task / classes|Input|Baseline|Tiny / wow|
|---:|---|---|---|---|---|
|68|Iris|Species 3|4 measurements|Measured 92.11|Local / L|
|69|Wine|Cultivar 3|13 chemistry values|Measured 97.78|Local / L|
|70|Wisconsin Diagnostic Breast Cancer|Malignancy 2|30 morphology features|Measured 98.60|Local / M|
|71|Adult|Income 2|14 mixed fields|FTT 86.0|No / M|
|72|California Housing|House value|8 numeric fields|FTT RMSE .454|n/a / –|
|73|HIGGS Small|Signal vs background 2|28 physics features|FTT 73.1|No / H|
|74|Covertype|Forest cover 7|54 features|FTT 97.3|Long / H|
|75|YearPredictionMSD|Release year|90 audio descriptors|FTT RMSE 8.727 years|n/a / –|
|76|Epsilon|Binary 2|2000 numeric features|FTT 89.69|Long / M|
|77|ALOI|Object ID 1000|128 descriptors|FTT 96.6|No / H|
|78|Bank Marketing, small|Subscription 2|Campaign record|UCI study 89.1|Long / L|
|79|German Credit|Risk 2|20 fields|UCI study 74.7|No / M|
|80|Congressional Voting|Party 2|16 votes|UCI study 96.3|Try / L|
|81|[Coffee](https://www.timeseriesclassification.com/description.php?Dataset=Coffee)|Species 2|286 FTIR bins|Measured 100|Yes / M|
|82|[Strawberry](https://www.timeseriesclassification.com/description.php?Dataset=Strawberry)|Authenticity 2|235 FTIR bins|Measured 90.81|Yes / H|

### 5. Time series, signals, graphs, code and security

[ECG study](https://arxiv.org/abs/1805.00794) = segmented heartbeats, not a universal patient-level split. [GCN](https://arxiv.org/abs/1609.02907) = fixed citation-network split. [SAGE](https://arxiv.org/abs/2005.00687) = OGB GraphSAGE. Security rows are defensive classification benchmarks only.

|#|Dataset|Task / classes|Input|Baseline|Tiny / wow|
|---:|---|---|---|---|---|
|83|UCI HAR|Activity 6|561 features per window|Measured 95.93|Yes / H|
|84|PenDigits|Digits 10|8 x,y pairs|Measured 90.57|Yes / H|
|85|[ECGFiveDays](https://www.timeseriesclassification.com/description.php?Dataset=ECGFiveDays)|Date 2|136 values|Measured 96.05|Yes / M|
|86|[ItalyPowerDemand](https://www.timeseriesclassification.com/description.php?Dataset=ItalyPowerDemand)|Season group 2|24 hourly values|Measured 96.60|Yes / M|
|87|[Plane](https://www.timeseriesclassification.com/description.php?Dataset=Plane)|Aircraft shape 7|144 outline values|Measured 97.14|Yes / H|
|88|[SyntheticControl](https://www.timeseriesclassification.com/description.php?Dataset=SyntheticControl)|Chart pattern 6|60 samples|Measured 92.67|Yes / L|
|89|[Wafer](https://www.timeseriesclassification.com/description.php?Dataset=Wafer)|Process fault 2|152 samples|Measured 93.84, BA 77.18|Yes / L|
|90|[MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/1.0.0/)|Beat group 5|Segmented ECG|ECG study 93.4|Try / H|
|91|[PTB Diagnostic ECG](https://physionet.org/content/ptbdb/1.0.0/)|Infarction vs healthy 2|Segmented ECG|ECG study 95.9|Try / H|
|92|Cora|Paper topic 7|Citation graph + text|GCN 81.5|No / H|
|93|CiteSeer|Paper topic 6|Citation graph + text|GCN 70.3|No / H|
|94|PubMed Diabetes|Paper type 3|Citation graph + text|GCN 79.0|No / H|
|95|ogbn-arxiv|Paper field 40|Graph + 128 features|SAGE 71.49|No / H|
|96|ogbn-products|Category 47|Graph + 100 features|SAGE 78.50|No / H|
|97|[HumanEval](https://arxiv.org/abs/2107.03374)|Program synthesis|Python prompt + tests|Codex-12B pass@1 28.81|n/a / –|
|98|[NSL-KDD](https://doi.org/10.1016/j.eswa.2019.01.063)|Intrusion 2|41 connection fields|NBTree 82.02, full split|Long / M|
|99|[CIC-IDS2017](https://www.mdpi.com/2079-9292/16/1/115)|Flow type 15|Flow statistics|RF 99.87 random, macro F1 .882|Try / L|
|100|[BigCloneBench / CodeXGLUE](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Clone-detection-BigCloneBench)|Code clone 2|Java method pairs|CodeBERT F1 94.1|n/a / –|

## What to try next

* **Fashion-MNIST is the best image bet.** [WaveMix](https://github.com/pranavphoenix/WaveMix#parameter-efficiency) reports 90% with 7,156 parameters. At one byte per parameter that leaves 2,844 bytes before the 10,000-byte boundary for scales, constants, decoding and inference. Base64 expands that payload. Quantization could lose the margin. Use the [fixed 60,000/10,000 split](https://github.com/zalandoresearch/fashion-mnist), tune on train only and score the serialized file.
* **BloodMNIST and OrganAMNIST** have more published headroom than BreastMNIST. Try pooled color and texture for blood, and low-resolution spatial templates for CT. Report per-class recall. PneumoniaMNIST reaches 94.6 with Google AutoML in the cited table, but a high AUC alone cannot establish 90% accuracy.
* **EuroSAT, malaria, SMS and language ID:** identify a public split first. EuroSAT's original random-split score does not establish geographic generalization. Keep patients together for malaria. SMS needs spam precision and recall. Selecting easily distinguished scripts from WiLI creates a new task. No 20-language result is claimed here.
* **GTSRB and Speech Commands:** preserve all 43 signs or 35 words. The common 12-output keyword protocol includes unknown and silence. Do not present it as full-vocabulary recognition. For MIT-BIH use patient-separated tests and report minority recall; for intrusion data use time-separated tests. Wafer illustrates the risk: high accuracy with much lower balanced accuracy.

## Reproduction

From this directory, run `sh reproduce.sh`. It downloads public archives to a temporary cache and regenerates the Python classifiers in the current directory. Compare stdout with `results.txt`. The tested environment used Python 3.11, NumPy 2.4.6 and scikit-learn 1.9.1. Floating-point libraries can change the last digits. For the exact scored models, use the linked files as supplied. The signed-byte dot products assume floating-point inputs to avoid integer overflow. FSDD expects trimmed recordings like the original files, not an unsegmented audio stream.
