# Hybrid Intrusion Detection System using Machine Learning

Based on: Y. Madhavee Latha et al., "ML Framework for Intrusion Detection in Cyber
Networks", ICTMIM 2026 (DOI 10.1109/ICTMIM68190.2026.11507952).

## Run
    pip install -r requirements.txt
    python train.py          # trains, writes results/
    streamlit run app.py     # dashboard

## Method
1. Data: NSL-KDD, KDDTrain+ (125,973 rows) and KDDTest+ (22,544 rows), taken from the
   mirror github.com/defcom17/NSL_KDD. Task: normal vs attack.
2. Preprocessing: log scaling and standardisation of numeric features, one-hot encoding,
   SMOTE on the training part only.
3. Supervised: Logistic Regression, Random Forest, SVM (20,000-row sample), Gradient Boosting.
4. Unsupervised: Isolation Forest (on PCA components) and autoencoder, fitted on normal
   traffic only. Thresholds allow about 2% false alarms on validation data.
5. Hybrid: a record is an attack if the Random Forest OR the autoencoder flags it.

## Results on KDDTest+
| Model | Accuracy | F1 | False positive rate | Unseen attack recall |
|---|---|---|---|---|
| Logistic Regression | 0.745 | 0.732 | 0.077 | 0.259 |
| Random Forest | 0.778 | 0.764 | 0.027 | 0.300 |
| SVM | 0.757 | 0.746 | 0.069 | 0.255 |
| Gradient Boosting | 0.797 | 0.788 | 0.028 | 0.400 |
| Isolation Forest | 0.496 | 0.215 | 0.009 | 0.167 |
| Autoencoder | 0.836 | 0.837 | 0.033 | 0.711 |
| Hybrid | 0.875 | 0.881 | 0.039 | 0.717 |

On a random 80/20 split of the training file the supervised models score 98-99.9%.
That overstates real performance, because test attacks then look like training attacks.

## Differences from the paper
- The paper does not define its hybrid; the OR rule is this project's own design.
- Only NSL-KDD is used (not UNSW-NB15 or CICIDS2017).
- NSL-KDD has no IP addresses or port numbers, so those features are not used.
- CNN/RNN and live packet capture are not implemented.
- The paper's figures are not reproduced; all numbers here come from this code.

## Limitations
NSL-KDD is derived from 1998-99 simulated traffic, so results do not show how the
system would do on a modern network. About 19% of test attacks are still missed.
