
# 32. Uncertainty and Calibration in RAG Systems

## 1. Introduction

A production Retrieval-Augmented Generation (RAG) system must do more than generate fluent answers. It must determine:

- Whether retrieved evidence is relevant.
- Whether the evidence is sufficient to answer the query.
- How reliable its predictions are.
- Whether its confidence scores correspond to actual correctness.
- When it should answer, retrieve again, or abstain.
- How uncertainty should be communicated to downstream systems and users.

These capabilities belong to **uncertainty estimation, confidence calibration, and selective prediction**.

A model that reports 95% confidence should be correct approximately 95% of the time on comparable predictions. If it is correct only 70% of the time, it is overconfident.

This distinction is critical in RAG because an answer can be fluent and well-structured while being unsupported by retrieved evidence.

### 1.1 What is uncertainty?

Uncertainty represents incomplete knowledge about a prediction or decision.

Consider a RAG question:

> What is the company's refund policy for international orders?

The system retrieves three documents:

| Document   | Evidence                                        |
| ---------- | ----------------------------------------------- |
| Document A | Refunds are available within 30 days.           |
| Document B | International shipping fees are non-refundable. |
| Document C | No international-order refund policy found.     |

The system may know that a general refund policy exists but remain uncertain whether it applies to international orders.

It should distinguish between:

1. **Answer uncertainty:** Is the generated answer correct?
2. **Retrieval uncertainty:** Did retrieval find the right evidence?
3. **Evidence uncertainty:** Is the retrieved evidence sufficient and trustworthy?
4. **Model uncertainty:** Does the model have enough knowledge to make the prediction?
5. **Data uncertainty:** Is the source information incomplete, ambiguous, or inconsistent?

### 1.2 Why uncertainty matters in RAG

Without uncertainty estimation, a RAG system may:

- Generate unsupported claims.
- Treat irrelevant documents as evidence.
- Produce confident answers from incomplete context.
- Fail to recognize contradictory sources.
- Mislead users with fabricated citations.
- Make unsafe decisions in high-stakes workflows.

A reliable RAG system needs a decision policy, not simply a confidence number.

---

## 2. Types of uncertainty

Two important categories are epistemic and aleatoric uncertainty.

### 2.1 Epistemic uncertainty

Epistemic uncertainty arises from limited knowledge.

Examples:

- A document is missing from the knowledge base.
- The embedding model does not represent a technical concept effectively.
- The model has not encountered the requested domain.
- Retrieved evidence does not cover the question.

Epistemic uncertainty can often be reduced by obtaining more information.

Possible approaches:

- Retrieve more documents.
- Search external trusted sources.
- Improve document coverage.
- Use a stronger or specialized model.
- Ask the user for clarification.

### 2.2 Aleatoric uncertainty

Aleatoric uncertainty arises from inherent ambiguity or variability in the data.

Examples:

- A question has multiple valid interpretations.
- Two authoritative documents provide different answers.
- A source contains approximate measurements.
- A user's request is inherently subjective.

More documents do not necessarily eliminate this uncertainty.

The system may need to:

- Present multiple interpretations.
- Explain conflicting evidence.
- Provide a range instead of a single value.
- Ask a clarifying question.

### 2.3 Comparison

| Property                  | Epistemic                           | Aleatoric                                 |
| ------------------------- | ----------------------------------- | ----------------------------------------- |
| Meaning                   | Lack of knowledge                   | Inherent variability                      |
| Main cause                | Missing or insufficient information | Ambiguity or noisy observations           |
| Can additional data help? | Often                               | Sometimes                                 |
| RAG example               | Missing policy document             | Conflicting interpretations               |
| Response strategy         | Retrieve or acquire evidence        | Express ambiguity or provide alternatives |

### 2.4 Practical RAG architecture

```text
                User Query
                    |
                    v
              Query Analysis
                    |
                    v
               Retrieval
                    |
                    v
           Evidence Assessment
                    |
           +--------+--------+
           |                 |
           v                 v
      Sufficient         Insufficient
       Evidence            Evidence
           |                 |
           v                 v
      Generate Answer    Additional Search
           |                 |
           v                 v
      Verify Claims      Reassess Evidence
           |                 |
           +--------+--------+
                    |
                    v
           Confidence Estimation
                    |
                    v
             Decision Policy
                    |
         +----------+----------+
         |          |          |
         v          v          v
       Answer    Qualify    Abstain
```

---

## 3. Confidence estimation

Confidence estimation assigns a numerical or categorical measure of how reliable a prediction is.

For example:

```json
{
  "question": "What is the refund period?",
  "answer": "Customers can request refunds within 30 days.",
  "confidence": 0.92
}
```

A confidence score ranges from 0 to 1:

| Confidence | Interpretation                 |
| ---------: | ------------------------------ |
| 0.95–1.00 | Very high estimated confidence |
| 0.80–0.94 | High estimated confidence      |
| 0.60–0.79 | Moderate estimated confidence  |
| 0.40–0.59 | Low estimated confidence       |
| 0.00–0.39 | Very low estimated confidence  |

These ranges are illustrative, not universal decision thresholds.

A score of 0.92 is meaningful only if it has been calibrated and validated for the relevant task and population.

### 3.1 Confidence is not probability of correctness by default

A common mistake is treating an LLM's self-reported confidence as a statistically valid probability.

For example:

```text
Question:
What is the maximum API request limit?

Model:
The limit is 10,000 requests per minute.

Confidence:
99%
```

The model may report high confidence because the answer sounds plausible, even if the actual limit is 1,000 requests per minute.

A confidence score becomes useful only after comparing predictions against observed outcomes.

### 3.2 Confidence signals in RAG

Confidence can be estimated from multiple independent signals.

| Signal               | What it measures                                      |
| -------------------- | ----------------------------------------------------- |
| Retrieval similarity | Semantic similarity between query and documents       |
| Retrieval rank       | Position of relevant documents                        |
| Reranker score       | Estimated relevance after reranking                   |
| Evidence coverage    | How much of the question is supported                 |
| Citation support     | Whether answer claims are supported by cited passages |
| Source authority     | Trustworthiness of source documents                   |
| Answer consistency   | Agreement across independently generated answers      |
| Contradiction score  | Conflicts among retrieved evidence                    |
| Entailment score     | Whether evidence supports the generated claim         |

These signals should not be blindly added together. They have different scales, dependencies, and error characteristics.

A learned calibration model can combine them using labeled validation data.

---

## 4. Retrieval score calibration

### 4.1 Similarity score versus confidence

Vector search commonly returns similarity scores.

For example:

| Document | Cosine similarity |
| -------- | ----------------: |
| D1       |              0.94 |
| D2       |              0.88 |
| D3       |              0.81 |
| D4       |              0.62 |

These scores represent geometric similarity in embedding space.

They do not automatically represent:

- Probability that the document answers the query.
- Probability that the document is relevant.
- Probability that the final answer is correct.

A cosine similarity of 0.94 does not mean a 94% probability of relevance.

### 4.2 Why retrieval scores need calibration

Embedding similarity distributions vary according to:

- Embedding model.
- Domain.
- Document length.
- Chunking strategy.
- Query formulation.
- Corpus composition.
- Distance metric.
- Normalization strategy.

A threshold of 0.75 may work for one embedding model but fail for another.

### 4.3 Retrieval relevance calibration

Define a binary relevance label:

```math
y_i =
\begin{cases}
1 & \text{if document } i \text{ is relevant}\\
0 & \text{otherwise}
\end{cases}
```

Let:

```math
s_i = \text{retrieval score}
```

We want a calibration function:

```math
g(s_i) = P(y_i=1 \mid s_i)
```

For example:

| Raw similarity | Calibrated relevance probability |
| -------------: | -------------------------------: |
|           0.50 |                             0.12 |
|           0.60 |                             0.27 |
|           0.70 |                             0.51 |
|           0.80 |                             0.77 |
|           0.90 |                             0.94 |

These values are illustrative. The calibration function must be learned from labeled relevance examples.

### 4.4 Retrieval calibration workflow

```text
Query–Document Pairs
        |
        v
Human Relevance Labels
        |
        v
Raw Similarity Scores
        |
        v
Calibration Dataset
        |
        v
Fit Calibration Model
        |
        +-------------------+
        |                   |
        v                   v
  Platt Scaling       Isotonic Regression
        |                   |
        +---------+---------+
                  |
                  v
          Calibrated Scores
                  |
                  v
        Retrieval Decision Policy
                  |
       +----------+----------+
       |                     |
       v                     v
 Retrieve Candidate     Reject Candidate
```

### 4.5 Important implementation consideration

Train the calibration model using data that is separate from the data used to train the underlying retrieval or reranking model.

Otherwise, calibration may look artificially good because it is evaluated on predictions the model has already seen.

---

## 5. Probability calibration

Probability calibration evaluates whether predicted probabilities match empirical frequencies.

Suppose a system makes 100 predictions with confidence 0.80.

If it is calibrated, approximately 80 predictions should be correct.

Formally, for a predicted probability $`p`$:

```math
P(Y=1 \mid \hat{p}=p) \approx p
```

Where:

- $`Y`$ is the actual outcome.
- $`\hat{p}`$ is the predicted probability.

### 5.1 Example

A RAG model produces 200 answers with confidence 0.90.

Observed correctness:

```math
\frac{150}{200}=0.75
```

Expected correctness:

```math
0.90
```

Calibration gap:

```math
|0.90-0.75|=0.15
```

The model is overconfident in this group.

### 5.2 Calibration versus discrimination

These are different properties.

**Discrimination** measures whether a model can distinguish correct predictions from incorrect predictions.

**Calibration** measures whether predicted probabilities correspond to observed correctness frequencies.

A model may rank correct predictions above incorrect predictions but still produce inaccurate probabilities.

| Property       | Main question                                | Common metrics             |
| -------------- | -------------------------------------------- | -------------------------- |
| Discrimination | Can the model separate classes?              | ROC-AUC, PR-AUC            |
| Calibration    | Are predicted probabilities reliable?        | ECE, Brier score, Log Loss |
| Accuracy       | How many predictions are correct?            | Accuracy, F1               |
| Coverage       | How many predictions are answered?           | Coverage                   |
| Selective risk | How many answered predictions are incorrect? | Selective risk             |

---

## 6. Expected Calibration Error (ECE)

Expected Calibration Error measures the difference between predicted confidence and observed accuracy across confidence bins.

### 6.1 Mathematical definition

Divide predictions into $`M`$ bins.

Let:

- $`B_m`$: predictions in bin $`m`$.
- $`\mathrm{conf}(B_m)`$: average confidence in the bin.
- $`\mathrm{acc}(B_m)`$: empirical accuracy in the bin.
- $`|B_m|`$: number of predictions in the bin.
- $`N`$: total number of predictions.

Then:

```math
ECE =
\sum_^
\frac
\left|
\operatorname(B_m)
------------------

\mathrm{conf}(B_m)
\right|
```

Lower ECE generally indicates better calibration.

### 6.2 Worked example

Suppose a RAG system produces 1,000 answers.

| Confidence bin | Samples | Average confidence | Actual accuracy |
| -------------- | ------: | -----------------: | --------------: |
| 0.0–0.2       |     100 |               0.15 |            0.10 |
| 0.2–0.4       |     150 |               0.32 |            0.25 |
| 0.4–0.6       |     250 |               0.52 |            0.45 |
| 0.6–0.8       |     300 |               0.72 |            0.65 |
| 0.8–1.0       |     200 |               0.91 |            0.82 |

The bin contributions are:

```math
ECE =
0.10(0.05)
+0.15(0.07)
+0.25(0.07)
+0.30(0.07)
+0.20(0.09)
```

```math
ECE=0.073
```

The overall ECE is 0.073, or 7.3 percentage points.

The system is overconfident in every bin in this example.

### 6.3 Python implementation

```python
import numpy as np

def expected_calibration_error(
    confidences,
    correctness,
    n_bins=10
):
    confidences = np.asarray(confidences, dtype=float)
    correctness = np.asarray(correctness, dtype=float)

    if len(confidences) != len(correctness):
        raise ValueError("Input lengths must match.")

    if len(confidences) == 0:
        raise ValueError("Inputs cannot be empty.")

    if np.any((confidences < 0) | (confidences > 1)):
        raise ValueError("Confidence must be between 0 and 1.")

    if np.any((correctness < 0) | (correctness > 1)):
        raise ValueError("Correctness values must be between 0 and 1.")

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (
                (confidences >= lower) &
                (confidences <= upper)
            )
        else:
            mask = (
                (confidences >= lower) &
                (confidences < upper)
            )

        if not np.any(mask):
            continue

        bin_confidence = confidences[mask].mean()
        bin_accuracy = correctness[mask].mean()

        bin_weight = mask.sum() / len(confidences)

        ece += bin_weight * abs(
            bin_accuracy - bin_confidence
        )

    return float(ece)
```

Usage:

```python
confidences = [
    0.95, 0.90, 0.85, 0.80,
    0.70, 0.65, 0.55, 0.40
]

correctness = [
    1, 1, 0, 1,
    1, 0, 1, 0
]

ece = expected_calibration_error(
    confidences,
    correctness,
    n_bins=5
)

print(f"ECE: {ece:.4f}")
```

### 6.4 Limitations of ECE

ECE is useful but has important limitations:

1. Results depend on the number of bins.
2. Different binning strategies can produce different values.
3. Large bins can hide local calibration errors.
4. Small bins can produce noisy accuracy estimates.
5. A single ECE number does not identify where calibration fails.
6. ECE is not a proper scoring rule.
7. ECE does not directly measure the quality of the ranking.

Use ECE with reliability diagrams, Brier score, and task-specific evaluation.

---

## 7. Brier score

The Brier score measures the squared difference between predicted probabilities and actual outcomes.

For binary classification:

```math
BS =
\frac{1}{N}
\sum_{i=1}^{N}
(p_i-y_i)^2
```

Where:

- $`p_i`$: predicted probability.
- $`y_i \in \{0,1\}`$: actual outcome.
- $`N`$: number of predictions.

Lower is better.

The score ranges from 0 to 1 for binary predictions.

### 7.1 Example

| Prediction | Predicted probability | Actual result |
| ---------- | --------------------: | ------------: |
| A          |                  0.90 |             1 |
| B          |                  0.80 |             0 |
| C          |                  0.70 |             1 |
| D          |                  0.20 |             0 |

```math
BS =
\frac{
(0.90-1)^2+
(0.80-0)^2+
(0.70-1)^2+
(0.20-0)^2
}{4}
```

```math
BS =
\frac{0.01+0.64+0.09+0.04}{4}
```

```math
BS=0.195
```

### 7.2 Python implementation

```python
import numpy as np

def brier_score(probabilities, outcomes):
    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    outcomes = np.asarray(
        outcomes,
        dtype=float
    )

    if probabilities.shape != outcomes.shape:
        raise ValueError("Shapes must match.")

    if probabilities.size == 0:
        raise ValueError("Inputs cannot be empty.")

    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be in [0, 1].")

    if np.any((outcomes != 0) & (outcomes != 1)):
        raise ValueError("Outcomes must be binary.")

    return float(np.mean((probabilities - outcomes) ** 2))
```

### 7.3 Brier score versus ECE

| Property                            | ECE                              | Brier score               |
| ----------------------------------- | -------------------------------- | ------------------------- |
| Measures                            | Calibration gap across bins      | Squared probability error |
| Binning required                    | Yes, in standard implementations | No                        |
| Range                               | Usually 0–1                     | 0–1 for binary outcomes  |
| Lower is better                     | Yes                              | Yes                       |
| Proper scoring rule                 | No                               | Yes                       |
| Sensitive to confidence and outcome | Yes                              | Yes                       |
| Measures ranking quality directly   | No                               | No                        |

A Brier score combines calibration, resolution, and uncertainty. Therefore, a low Brier score does not isolate calibration quality.

### 7.4 Multiclass Brier score

For $`K`$ classes:

```math
BS =
\frac{1}{N}
\sum_{i=1}^{N}
\sum_{k=1}^{K}
(p_{ik}-y_{ik})^2
```

Where $`p_{ik}`$ is the predicted probability for class $`k`$, and $`y_{ik}`$ is its one-hot target.

---

## 8. Reliability diagrams

A reliability diagram visually compares predicted confidence with actual accuracy.

- X-axis: average predicted confidence.
- Y-axis: observed accuracy.
- Diagonal: ideal calibration.

### 8.1 Interpretation

```text
Observed Accuracy
1.0 |                         *
    |                    *
0.8 |                *
    |           *
0.6 |       *
    |    *
0.4 |  *
    | *
0.2 |*
    +----------------------------
      0.2  0.4  0.6  0.8  1.0
             Predicted Confidence
```

A point below the diagonal indicates overconfidence.

A point above the diagonal indicates underconfidence.

### 8.2 Python implementation

```python
import numpy as np
import matplotlib.pyplot as plt

def reliability_diagram(
    confidences,
    correctness,
    n_bins=10
):
    confidences = np.asarray(confidences)
    correctness = np.asarray(correctness)

    edges = np.linspace(0, 1, n_bins + 1)

    mean_confidence = []
    mean_accuracy = []

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (
                (confidences >= edges[i]) &
                (confidences <= edges[i + 1])
            )
        else:
            mask = (
                (confidences >= edges[i]) &
                (confidences < edges[i + 1])
            )

        if mask.sum() == 0:
            continue

        mean_confidence.append(
            confidences[mask].mean()
        )

        mean_accuracy.append(
            correctness[mask].mean()
        )

    plt.figure(figsize=(7, 7))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.plot(
        mean_confidence,
        mean_accuracy,
        marker="o",
        label="Model calibration"
    )

    plt.xlabel("Mean predicted confidence")
    plt.ylabel("Observed accuracy")
    plt.title("Reliability Diagram")
    plt.legend()
    plt.grid(True)
    plt.show()
```

### 8.3 Production interpretation

A reliability diagram should be examined by:

- User segment.
- Query category.
- Document source.
- Retrieval strategy.
- Model version.
- Confidence range.
- Time period.

A model may be well-calibrated globally but poorly calibrated for a particular tenant or domain.

---

## 9. Calibration methods

Calibration methods transform model scores or probabilities into better-calibrated probabilities.

Three commonly used methods are:

1. Temperature scaling.
2. Platt scaling.
3. Isotonic regression.

### 9.1 Temperature scaling

Temperature scaling adjusts logits using a positive scalar temperature $`T`$.

Given logits:

```math
z = [z_1,z_2,\ldots,z_K]
```

The calibrated probability is:

```math
P(y=k|x)=
\frac{
\exp(z_k/T)
}{
\sum_{j=1}^{K}\exp(z_j/T)
}
```

Interpretation:

| Temperature | Effect                                        |
| ----------- | --------------------------------------------- |
| $`T=1`$     | Original probabilities                        |
| $`T>1`$     | Softer probabilities, usually less confident  |
| $`T<1`$     | Sharper probabilities, usually more confident |

The temperature is learned on a held-out calibration dataset, commonly by minimizing negative log-likelihood.

#### Python implementation

```python
import torch
import torch.nn.functional as F

def fit_temperature(
    logits,
    labels,
    max_iterations=100
):
    temperature = torch.nn.Parameter(
        torch.ones(1)
    )

    optimizer = torch.optim.LBFGS(
        [temperature],
        lr=0.01,
        max_iter=max_iterations
    )

    def closure():
        optimizer.zero_grad()

        scaled_logits = logits / temperature.clamp(
            min=0.05
        )

        loss = F.cross_entropy(
            scaled_logits,
            labels
        )

        loss.backward()
        return loss

    optimizer.step(closure)

    return temperature.detach().clamp(
        min=0.05
    )
```

Usage:

```python
import torch

temperature = fit_temperature(
    validation_logits,
    validation_labels
)

calibrated_probabilities = torch.softmax(
    test_logits / temperature,
    dim=1
)
```

Temperature scaling is useful for classification systems that expose logits. It does not automatically calibrate arbitrary LLM-generated confidence statements or vector similarity scores.

### 9.2 Platt scaling

Platt scaling uses logistic regression to transform a raw score into a probability.

For raw score $`s`$:

```math
P(y=1|s)=
\frac{1}{
1+\exp(As+B)
}
```

Parameters $`A`$ and $`B`$ are learned from labeled calibration examples.

It is useful when:

- The score has a monotonic relationship with relevance.
- A smooth probability transformation is appropriate.
- Calibration data is limited compared with the flexibility of more complex methods.

#### Python implementation

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

scores = np.array([
    0.45, 0.52, 0.60, 0.68,
    0.72, 0.78, 0.84, 0.91
]).reshape(-1, 1)

labels = np.array([
    0, 0, 0, 0,
    1, 1, 1, 1
])

calibrator = LogisticRegression()
calibrator.fit(scores, labels)

new_scores = np.array([
    0.55, 0.70, 0.90
]).reshape(-1, 1)

probabilities = calibrator.predict_proba(
    new_scores
)[:, 1]

print(probabilities)
```

### 9.3 Isotonic regression

Isotonic regression learns a non-decreasing mapping from raw scores to probabilities.

```math
g(s_1) \leq g(s_2)
\quad \text{when} \quad s_1 \leq s_2
```

Unlike Platt scaling, it does not assume a sigmoid-shaped relationship.

It is flexible but can overfit when the calibration dataset is small.

#### Python implementation

```python
import numpy as np
from sklearn.isotonic import IsotonicRegression

scores = np.array([
    0.42, 0.48, 0.55, 0.61,
    0.66, 0.73, 0.81, 0.90
])

labels = np.array([
    0, 0, 0, 1,
    0, 1, 1, 1
])

calibrator = IsotonicRegression(
    y_min=0,
    y_max=1,
    out_of_bounds="clip"
)

calibrator.fit(scores, labels)

new_scores = np.array([0.50, 0.65, 0.85])

calibrated = calibrator.predict(new_scores)

print(calibrated)
```

### 9.4 Calibration method comparison

| Method              | Transformation                   | Advantages                        | Limitations                            |
| ------------------- | -------------------------------- | --------------------------------- | -------------------------------------- |
| Temperature scaling | Logit division by $`T`$          | Simple, preserves class ranking   | Requires logits; mainly classification |
| Platt scaling       | Logistic function                | Smooth, relatively data-efficient | Assumes sigmoid-shaped mapping         |
| Isotonic regression | Monotonic non-parametric mapping | Flexible                          | Can overfit with small datasets        |

### 9.5 Which method should be used in RAG?

| RAG component                   | Possible method                      |
| ------------------------------- | ------------------------------------ |
| Classifier for answerability    | Temperature scaling                  |
| Binary document relevance score | Platt scaling                        |
| Reranker relevance score        | Platt or isotonic regression         |
| Claim-support classifier        | Temperature scaling or Platt scaling |
| Custom retrieval score          | Platt or isotonic regression         |
| Multi-class query router        | Temperature scaling                  |

The correct choice depends on the underlying score and validation dataset.

---

## 10. Conformal prediction

Conformal prediction is a framework for producing prediction sets with a statistical coverage guarantee under exchangeability assumptions.

Unlike ordinary confidence estimation, it focuses on controlling the probability that the true label is excluded from the prediction set.

### 10.1 Basic concept

A conventional classifier may return:

```json
{
  "prediction": "billing",
  "confidence": 0.72
}
```

A conformal classifier may return:

```json
{
  "prediction_set": [
    "billing",
    "subscription"
  ]
}
```

The system communicates multiple plausible classes instead of presenting one uncertain prediction as certain.

### 10.2 Coverage guarantee

For a target miscoverage level $`\alpha`$:

```math
P(Y_{\text{new}}\in C(X_{\text{new}}))
\geq 1-\alpha
```

Where:

- $`C(X)`$ is the prediction set.
- $`\alpha`$ is the desired miscoverage rate.
- $`1-\alpha`$ is the target coverage.

For example:

```math
\alpha=0.05
```

Target marginal coverage:

```math
1-\alpha=0.95
```

Under the required assumptions, the prediction set aims to contain the true label at least 95% of the time in the marginal sense.

This is not a guarantee that every individual prediction has 95% confidence.

### 10.3 Split conformal prediction

Split conformal prediction uses three datasets:

1. Training dataset.
2. Calibration dataset.
3. Test dataset.

Workflow:

```text
             Labeled Dataset
                    |
          +---------+---------+
          |                   |
          v                   v
      Training             Calibration
          |                   |
          v                   v
      Train Model       Calculate Scores
          |                   |
          +---------+---------+
                    |
                    v
             Conformal Threshold
                    |
                    v
               Test Input
                    |
                    v
           Construct Prediction Set
                    |
                    v
           Coverage Evaluation
```

### 10.4 Nonconformity score

For classification, one common nonconformity score is:

```math
a(x,y)=1-\hat{p}(y|x)
```

A high score indicates that the model assigns low probability to the true class.

For calibration examples:

```math
a_i=1-\hat{p}(y_i|x_i)
```

Sort the $`n`$ calibration scores:

```math
a_{(1)} \leq a_{(2)} \leq \ldots \leq a_{(n)}
```

Set the conformal threshold using the finite-sample quantile:

```math
k=\left\lceil(n+1)(1-\alpha)\right\rceil
```

```math
q=a_{(k)}
```

If $`k>n`$, use an infinite threshold.

The prediction set is:

```math
C(x)=
\left\{
y:
1-\hat{p}(y|x)\leq q
\right\}
```

Equivalently:

```math
C(x)=
\left\{
y:
\hat{p}(y|x)\geq 1-q
\right\}
```

### 10.5 Python implementation

```python
import numpy as np

def fit_conformal_threshold(
    calibration_probabilities,
    calibration_labels,
    alpha=0.05
):
    probabilities = np.asarray(
        calibration_probabilities
    )

    labels = np.asarray(calibration_labels)

    if len(probabilities) != len(labels):
        raise ValueError("Lengths must match.")

    if len(labels) == 0:
        raise ValueError("Calibration data is empty.")

    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1.")

    n = len(labels)

    scores = 1.0 - probabilities[
        np.arange(n),
        labels
    ]

    scores = np.sort(scores)

    k = int(np.ceil((n + 1) * (1 - alpha)))

    if k > n:
        return float("inf")

    return float(scores[k - 1])


def conformal_prediction_set(
    probabilities,
    threshold
):
    probabilities = np.asarray(probabilities)

    scores = 1.0 - probabilities

    return np.flatnonzero(
        scores <= threshold
    ).tolist()
```

Usage:

```python
import numpy as np

calibration_probabilities = np.array([
    [0.80, 0.15, 0.05],
    [0.10, 0.75, 0.15],
    [0.20, 0.20, 0.60],
    [0.70, 0.20, 0.10],
    [0.10, 0.80, 0.10],
    [0.15, 0.15, 0.70]
])

calibration_labels = np.array([
    0, 1, 2, 0, 1, 2
])

threshold = fit_conformal_threshold(
    calibration_probabilities,
    calibration_labels,
    alpha=0.10
)

test_probabilities = np.array([
    0.45, 0.40, 0.15
])

prediction_set = conformal_prediction_set(
    test_probabilities,
    threshold
)

print("Threshold:", threshold)
print("Prediction set:", prediction_set)
```

The example demonstrates the mechanics. Meaningful coverage claims require an appropriately sized and representative calibration dataset.

---

## 11. Prediction sets in RAG

Conformal prediction can support several RAG decisions.

### 11.1 Query classification

A query router may classify a question into:

- Technical documentation.
- Billing.
- Account support.
- Legal policy.
- General knowledge.

Instead of selecting a single route when uncertain, the system can return multiple candidate routes.

Example:

```json
{
  "query": "How can I change my payment method?",
  "prediction_set": [
    "billing",
    "account_support"
  ]
}
```

The retrieval system can search both collections.

### 11.2 Answerability prediction

A classifier can predict whether the retrieved context is sufficient.

Possible classes:

- Answerable.
- Partially answerable.
- Unanswerable.

A prediction set containing both `answerable` and `partially_answerable` can trigger additional evidence inspection.

### 11.3 Retrieval candidate sets

A calibrated relevance model can produce a set of candidate documents rather than relying on a fixed top-K threshold.

However, ordinary conformal classification does not automatically provide a valid coverage guarantee for retrieval relevance or generated answer correctness.

The nonconformity score, target event, calibration examples, and exchangeability assumptions must match the actual RAG decision.

### 11.4 Important limitations

Conformal prediction provides marginal coverage under its assumptions. It does not guarantee:

- Correctness for every individual query.
- Protection against distribution shift.
- Correctness of generated natural-language answers.
- Valid coverage when calibration examples are not representative.
- Correct source attribution.

For production RAG, monitor coverage and prediction-set size over time.

---

## 12. Abstention thresholds

Abstention means deliberately refusing to produce a definitive answer when the system lacks sufficient evidence or confidence.

A reliable RAG system must be allowed to say:

> I cannot determine this from the available documents.

### 12.1 Basic threshold policy

Let:

```math
c(x)=\text{calibrated confidence}
```

Choose threshold $`\tau`$.

```math
Decision(x)=
\begin{cases}
Answer & c(x)\geq\tau\\
Abstain & c(x)<\tau
\end{cases}
```

Example:

```python
def answer_policy(confidence, threshold=0.80):
    if confidence >= threshold:
        return "answer"

    return "abstain"
```

### 12.2 Multi-level policy

A production system may need more than two actions.

```python
def rag_decision(
    confidence,
    evidence_coverage,
    contradiction_score
):
    if contradiction_score >= 0.80:
        return "escalate_conflict"

    if evidence_coverage < 0.50:
        return "retrieve_more"

    if confidence >= 0.90:
        return "answer"

    if confidence >= 0.70:
        return "qualified_answer"

    return "abstain"
```

The thresholds are illustrative and must be determined from evaluation data and business risk.

### 12.3 Cost-sensitive abstention

Abstention thresholds should reflect the relative cost of:

- Incorrect answers.
- Correct answers.
- Abstentions.

Let:

- $`C_w`$: cost of a wrong answer.
- $`C_a`$: cost of abstaining.
- $`p`$: calibrated probability of correctness.

Expected cost of answering:

```math
E[C_{\text{answer}}]=(1-p)C_w
```

Expected cost of abstaining:

```math
E[C_{\text{abstain}}]=C_a
```

Answer when:

```math
(1-p)C_w \leq C_a
```

Therefore:

```math
p \geq 1-\frac{C_a}{C_w}
```

Example:

- Wrong answer cost = 100.
- Abstention cost = 10.

```math
p \geq 1-\frac{10}{100}
```

```math
p \geq 0.90
```

The system should answer only when estimated correctness is at least 90%, assuming these costs accurately represent the application.

### 12.4 Risk-dependent thresholds

| Application                   | Example policy                                            |
| ----------------------------- | --------------------------------------------------------- |
| General FAQ                   | Moderate threshold                                        |
| Internal knowledge assistant  | Moderate-to-high threshold                                |
| Financial policy assistant    | High threshold                                            |
| Legal document assistant      | High threshold with source verification                   |
| Medical information assistant | Conservative threshold and appropriate clinical oversight |

Thresholds must be selected through application-specific risk analysis, not copied from another system.

---

## 13. Selective prediction

Selective prediction allows a model to answer only a subset of inputs.

It separates two important quantities:

1. Coverage.
2. Selective risk.

### 13.1 Coverage

Coverage measures the proportion of inputs for which the model provides an answer.

```math
Coverage(\tau)=
\frac{
\sum_{i=1}^{N}
\mathbb{1}(c_i\geq\tau)
}{N}
```

Where $`\tau`$ is the confidence threshold.

### 13.2 Selective risk

Selective risk measures the error rate among answered inputs.

```math
Risk(\tau)=
\frac{
\sum_{i=1}^{N}
\mathbb{1}(c_i\geq\tau)
\mathbb{1}(\hat{y}_i\neq y_i)
}{
\sum_{i=1}^{N}
\mathbb{1}(c_i\geq\tau)
}
```

Higher thresholds usually reduce coverage and may reduce selective risk, although this is not guaranteed.

### 13.3 Example

A RAG system handles 1,000 queries.

| Threshold | Answered queries | Coverage | Wrong answers | Selective risk |
| --------: | ---------------: | -------: | ------------: | -------------: |
|      0.50 |              950 |      95% |           190 |            20% |
|      0.60 |              850 |      85% |           102 |            12% |
|      0.70 |              700 |      70% |            56 |             8% |
|      0.80 |              500 |      50% |            20 |             4% |
|      0.90 |              250 |      25% |             5 |             2% |

This demonstrates the coverage-risk trade-off.

The system answers fewer questions as the threshold increases, but the remaining answers have lower observed error in this example.

### 13.4 Risk-coverage curve

```text
Selective Risk
    ^
    |
0.20| *
    |    *
0.12|       *
    |          *
0.04|              *
    |                    *
0.00+---------------------------->
       25%  50%  70%  85%  95%
                  Coverage
```

The curve helps choose a threshold based on acceptable risk and required answer availability.

### 13.5 Python implementation

```python
import numpy as np

def selective_metrics(
    confidences,
    correctness,
    threshold
):
    confidences = np.asarray(confidences)
    correctness = np.asarray(correctness)

    selected = confidences >= threshold

    coverage = selected.mean()

    if selected.sum() == 0:
        return {
            "coverage": 0.0,
            "selective_risk": None,
            "answered": 0
        }

    selective_risk = 1.0 - correctness[selected].mean()

    return {
        "coverage": float(coverage),
        "selective_risk": float(selective_risk),
        "answered": int(selected.sum())
    }
```

Usage:

```python
confidences = np.array([
    0.95, 0.90, 0.85, 0.80,
    0.75, 0.70, 0.60, 0.55
])

correctness = np.array([
    1, 1, 1, 0,
    1, 0, 1, 0
])

for threshold in [0.50, 0.60, 0.70, 0.80, 0.90]:
    print(
        threshold,
        selective_metrics(
            confidences,
            correctness,
            threshold
        )
    )
```

---

## 14. Building a calibrated RAG confidence pipeline

A production RAG system should estimate confidence at several stages rather than relying on one final LLM-generated score.

### 14.1 Confidence dimensions

| Stage             | Signal                             | Example                                      |
| ----------------- | ---------------------------------- | -------------------------------------------- |
| Query processing  | Intent confidence                  | Is the query understood?                     |
| Retrieval         | Relevance confidence               | Are retrieved documents relevant?            |
| Evidence analysis | Evidence coverage                  | Are all question components supported?       |
| Generation        | Claim confidence                   | Does each answer claim follow from evidence? |
| Verification      | Citation support                   | Does each citation substantiate its claim?   |
| Final decision    | Calibrated correctness probability | Should the system answer?                    |

### 14.2 Architecture

```text
                  User Query
                      |
                      v
                Query Classifier
                      |
                      v
              Query Classification Score
                      |
                      v
                 Hybrid Search
                      |
                      v
               Reranking Model
                      |
                      v
              Relevance Calibration
                      |
                      v
                Evidence Filter
                      |
                      v
              Evidence Sufficiency
                      |
                      v
                Answer Generator
                      |
                      v
              Claim-level Verifier
                      |
                      v
              Final Confidence Model
                      |
                      v
               Decision Threshold
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
        Answer     Qualify      Abstain
```

### 14.3 Avoid naive confidence aggregation

A tempting approach is:

```math
C =
w_1R+
w_2E+
w_3V+
w_4S
```

Where:

- $`R`$: retrieval score.
- $`E`$: evidence coverage.
- $`V`$: verification score.
- $`S`$: source quality.
- $`w_i`$: weights.

This can be useful as a prototype, but it has limitations:

- Inputs may use incompatible scales.
- Signals may be strongly correlated.
- High retrieval relevance does not imply answer correctness.
- A single unsupported critical claim can invalidate an otherwise correct answer.
- Manually selected weights do not establish probability calibration.

A better production approach is to train a calibrated meta-model using labeled RAG outcomes.

### 14.4 Example meta-model

Feature vector:

```math
x =
[
r,
e,
v,
s,
k,
d
]
```

Where:

- $`r`$: calibrated retrieval relevance.
- $`e`$: evidence coverage.
- $`v`$: claim verification score.
- $`s`$: source reliability.
- $`k`$: contradiction indicator or score.
- $`d`$: document diversity or coverage signal.

Train a model to predict:

```math
P(\text{answer correct}|x)
```

Possible models:

- Logistic regression.
- Gradient-boosted trees.
- Random forest.
- Neural network.

Then calibrate its outputs using a held-out calibration dataset.

---

## 15. End-to-end Python implementation

The following example demonstrates a simple answer-confidence pipeline using retrieval relevance and evidence coverage features.

It is a prototype. A production system must collect real labeled outcomes and evaluate calibration on held-out data.

### 15.1 Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib
```

### 15.2 Training the confidence model

```python
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss
)

# Each row represents one evaluated RAG answer.
#
# Features:
# 0: retrieval relevance
# 1: evidence coverage
# 2: claim verification score
# 3: source reliability
# 4: contradiction score

X = np.array([
    [0.92, 0.95, 0.94, 0.98, 0.02],
    [0.88, 0.90, 0.91, 0.95, 0.03],
    [0.85, 0.80, 0.88, 0.92, 0.05],
    [0.45, 0.35, 0.40, 0.60, 0.30],
    [0.70, 0.60, 0.55, 0.80, 0.20],
    [0.96, 0.98, 0.97, 0.99, 0.01],
    [0.55, 0.40, 0.45, 0.70, 0.25],
    [0.90, 0.92, 0.89, 0.95, 0.04],
    [0.40, 0.30, 0.25, 0.50, 0.50],
    [0.80, 0.75, 0.82, 0.90, 0.08],
    [0.65, 0.55, 0.60, 0.75, 0.20],
    [0.93, 0.94, 0.95, 0.97, 0.01],
])

y = np.array([
    1, 1, 1, 0, 0, 1,
    0, 1, 0, 1, 0, 1
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

base_model = LogisticRegression(
    max_iter=1000
)

# This small example is only for demonstrating the API.
# Real calibration needs substantially more representative data.
calibrated_model = CalibratedClassifierCV(
    estimator=base_model,
    method="sigmoid",
    cv=2
)

calibrated_model.fit(X_train, y_train)

probabilities = calibrated_model.predict_proba(
    X_test
)[:, 1]

predictions = (probabilities >= 0.5).astype(int)

print("Accuracy:", accuracy_score(y_test, predictions))

print(
    "Brier score:",
    brier_score_loss(y_test, probabilities)
)

print(
    "Log loss:",
    log_loss(y_test, probabilities)
)

for probability in probabilities:
    print(f"Estimated correctness: {probability:.3f}")
```

### 15.3 Decision policy

```python
def decide_rag_action(
    correctness_probability,
    evidence_coverage,
    contradiction_score
):
    if contradiction_score > 0.80:
        return "human_review"

    if evidence_coverage < 0.50:
        return "retrieve_more"

    if correctness_probability >= 0.90:
        return "answer"

    if correctness_probability >= 0.75:
        return "qualified_answer"

    return "abstain"
```

### 15.4 Production response structure

```json
{
  "answer": "Refunds are available within 30 days.",
  "decision": "answer",
  "confidence": {
    "estimated_correctness": 0.94,
    "retrieval_relevance": 0.96,
    "evidence_coverage": 0.98,
    "claim_support": 0.95
  },
  "citations": [
    {
      "document_id": "refund-policy-001",
      "chunk_id": "chunk-12"
    }
  ],
  "verification": {
    "supported": true,
    "contradictions_detected": false
  }
}
```

Do not expose internal confidence values to users unless they are meaningful, calibrated, and appropriately explained. A numeric score can create false assurance.

---

## 16. Evaluation methodology

Calibration evaluation must be separate from ordinary answer-quality evaluation.

### 16.1 Build a labeled dataset

Each test record should contain:

```json
{
  "query": "What is the refund period?",
  "retrieved_documents": [
    "refund-policy-001"
  ],
  "generated_answer": "Refunds are available within 30 days.",
  "ground_truth_answer": "Refunds are available within 30 days.",
  "retrieval_relevant": true,
  "evidence_sufficient": true,
  "claim_supported": true,
  "answer_correct": true,
  "confidence": 0.94
}
```

### 16.2 Define correctness precisely

A RAG answer can be partially correct.

For example:

Question:

> What is the refund period and are shipping charges refundable?

Generated answer:

> Refunds are available within 30 days.

The answer correctly states the period but omits the shipping-charge question.

A binary correctness label would hide this distinction.

Consider evaluating separately:

- Answer completeness.
- Claim correctness.
- Citation support.
- Evidence sufficiency.
- Safety.
- Policy compliance.

For claim-level evaluation, represent each answer as a set of atomic claims and label each claim independently.

### 16.3 Dataset splitting

Use separate datasets for:

| Dataset     | Purpose                         |
| ----------- | ------------------------------- |
| Training    | Train the confidence model      |
| Calibration | Fit probability transformations |
| Validation  | Select thresholds and policies  |
| Test        | Final unbiased evaluation       |

For small datasets, use nested cross-validation or carefully designed out-of-fold predictions.

Avoid fitting a calibrator and reporting its performance on the same examples without appropriate validation.

### 16.4 Recommended metrics

| Metric              | Purpose                                     |
| ------------------- | ------------------------------------------- |
| ECE                 | Average confidence–accuracy gap            |
| Adaptive ECE        | Calibration with adaptive bins              |
| Brier score         | Squared probability error                   |
| Log loss            | Penalizes confident incorrect predictions   |
| Reliability diagram | Visual calibration diagnosis                |
| Coverage            | Fraction of queries answered                |
| Selective risk      | Error rate among answered queries           |
| AURC                | Area under the risk–coverage curve         |
| Recall@K            | Retrieval coverage                          |
| Citation precision  | Proportion of citations that support claims |
| Answer correctness  | Final response correctness                  |

### 16.5 Calibration experiment

Compare three confidence models:

| Model               |  ECE | Brier score | Coverage at 5% selective risk |
| ------------------- | ---: | ----------: | ----------------------------: |
| Raw LLM confidence  | 0.18 |        0.21 |                           22% |
| Platt calibrated    | 0.07 |        0.14 |                           43% |
| Isotonic calibrated | 0.05 |        0.12 |                           48% |

These numbers are hypothetical and demonstrate how to structure an experiment, not benchmark results.

A model with lower ECE is not automatically the best production choice. Evaluate risk, coverage, robustness, and subgroup performance together.

---

## 17. Production considerations

### 17.1 Calibration data drift

Calibration can degrade when the production distribution changes.

Sources of drift:

- New documents.
- New query categories.
- New embedding model.
- Changed chunking strategy.
- New reranker.
- New LLM.
- Changed prompts.
- Different user population.
- Updated business policies.

Monitor calibration continuously and retrain when necessary.

### 17.2 Model-version-specific calibration

Calibration parameters are generally specific to:

- Model version.
- Prompt version.
- Retrieval configuration.
- Embedding model.
- Reranker.
- Dataset distribution.

Do not assume that a calibrator trained for one model remains valid after changing the underlying model.

### 17.3 Tenant-specific calibration

In multi-tenant RAG:

- Tenants may have different document distributions.
- Some tenants may have sparse data.
- Different domains may have different error patterns.
- A global confidence model may be poorly calibrated for smaller tenants.

Possible strategies:

1. Global calibration.
2. Domain-level calibration.
3. Tenant-level calibration when sufficient data exists.
4. Hierarchical calibration with shared and tenant-specific parameters.

Avoid training tenant-specific calibrators with insufficient examples.

### 17.4 Confidence logging

A useful telemetry event:

```json
{
  "request_id": "req-123",
  "model_version": "answer-model-v3",
  "retriever_version": "retriever-v2",
  "calibrator_version": "calibrator-v5",
  "confidence": 0.91,
  "retrieval_relevance": 0.94,
  "evidence_coverage": 0.92,
  "claim_support": 0.90,
  "decision": "answer",
  "latency_ms": 840
}
```

Do not log raw sensitive documents or user information unnecessarily. Apply access controls, retention limits, and data minimization.

### 17.5 Monitoring dashboard

Recommended panels:

- ECE over time.
- Brier score over time.
- Reliability diagram by model version.
- Selective risk versus coverage.
- Abstention rate.
- Retrieval relevance calibration.
- Unsupported claim rate.
- Citation support rate.
- Confidence distribution.
- Calibration by query category.
- Calibration by tenant where statistically justified.

### 17.6 Production alerts

Example alert conditions:

```text
ECE exceeds the approved threshold.
Brier score increases significantly.
Selective risk exceeds the target.
Abstention rate changes unexpectedly.
Confidence distribution shifts.
Citation support rate decreases.
A model deployment changes calibration.
```

Alert thresholds should be derived from historical performance and business requirements.

---

## 18. Common mistakes

| Mistake                                                     | Why it is wrong                                                       | Better approach                      |
| ----------------------------------------------------------- | --------------------------------------------------------------------- | ------------------------------------ |
| Treating cosine similarity as probability                   | Similarity is not calibrated relevance                                | Fit a relevance calibrator           |
| Trusting LLM self-reported confidence                       | Self-reported values may be unreliable                                | Validate against labeled outcomes    |
| Using one confidence threshold everywhere                   | Different tasks have different error costs                            | Use risk-specific policies           |
| Evaluating only accuracy                                    | Accuracy hides confidence quality                                     | Add ECE, Brier, and selective risk   |
| Fitting calibrator on test data                             | Causes evaluation leakage                                             | Use separate calibration data        |
| Using too many isotonic bins or too little data             | Produces unstable mappings                                            | Check sample size and validate       |
| Ignoring distribution shift                                 | Calibration can decay                                                 | Monitor and recalibrate              |
| Assuming conformal prediction guarantees answer correctness | Its guarantee applies to a defined prediction event under assumptions | Define and validate the target event |
| Combining scores with arbitrary weights                     | Does not create calibrated probability                                | Train and validate a meta-model      |
| Never abstaining                                            | Forces unsupported answers                                            | Implement selective prediction       |
| Hiding conflicting evidence                                 | Can produce misleading certainty                                      | Detect and expose contradictions     |

---

## 19. Advanced topics

### 19.1 Adaptive calibration

Calibration can be evaluated across changing operating conditions.

A production system may use:

- Rolling-window evaluation.
- Time-based calibration datasets.
- Drift detection.
- Periodic recalibration.
- Model-version-specific calibrators.

Avoid continuously updating calibration parameters from noisy, unlabeled feedback.

### 19.2 Class-conditional calibration

A model may be calibrated overall but poorly calibrated for individual classes.

For example:

| Query category | Predicted confidence | Actual accuracy |
| -------------- | -------------------: | --------------: |
| Billing        |                 0.90 |            0.89 |
| Technical      |                 0.90 |            0.76 |
| Legal policy   |                 0.90 |            0.65 |

The global average can conceal these differences.

Evaluate calibration separately for important categories and apply group-specific methods when justified by sufficient data.

### 19.3 Claim-level calibration

An answer may contain several claims:

> The API supports 10,000 requests per minute, uses OAuth 2.0, and retains logs for 90 days.

Each claim may have a different support level.

A claim-level confidence pipeline:

```text
Generated Answer
       |
       v
Atomic Claim Extraction
       |
       v
Claim-to-Evidence Matching
       |
       v
Entailment / Contradiction Analysis
       |
       v
Claim-level Calibration
       |
       v
Supported Claims Only
       |
       v
Final Answer
```

This is generally more informative than assigning a single confidence value to an entire paragraph.

### 19.4 Distribution-free uncertainty

Conformal prediction is valuable because it can provide finite-sample marginal coverage without requiring the model's probabilities to be perfectly specified.

However, its guarantees depend on exchangeability between calibration and future examples. Significant distribution shift can invalidate the expected coverage.

### 19.5 Group-conditional conformal prediction

If different groups have different distributions, one can use group-specific calibration thresholds.

This may improve group-level coverage, but requires enough representative calibration examples in each group.

### 19.6 Uncertainty-aware retrieval

An uncertainty-aware retriever can adapt its search behavior:

```text
Initial Retrieval
       |
       v
Relevance Calibration
       |
       v
Uncertainty Estimation
       |
       +--------------------+
       |                    |
       v                    v
High Confidence        Low Confidence
       |                    |
       v                    v
Generate Answer       Expand Retrieval
                            |
                            v
                     Query Transformation
                            |
                            v
                       Reranking
                            |
                            v
                    Evidence Reassessment
```

This creates a feedback loop between retrieval quality and answer generation.

---

## 20. Interview preparation

### Q1. What is model calibration?

Calibration measures whether predicted probabilities correspond to observed outcome frequencies. A calibrated model assigning 0.8 confidence to many predictions should be correct approximately 80% of the time in that group.

### Q2. What is the difference between confidence and probability?

Confidence is often an informal model score or estimate. Probability has a statistical interpretation. A confidence score should not be treated as a probability unless it has been appropriately validated and calibrated.

### Q3. What is ECE?

Expected Calibration Error is a weighted average of the absolute differences between average confidence and empirical accuracy across confidence bins.

### Q4. What is the Brier score?

The Brier score is the mean squared error between predicted probabilities and binary outcomes. It is a proper scoring rule and evaluates probabilistic predictions.

### Q5. ECE versus Brier score?

ECE estimates calibration gaps across bins. Brier score measures overall squared probabilistic error and combines calibration, resolution, and outcome uncertainty.

### Q6. What is a reliability diagram?

A plot comparing predicted confidence with observed accuracy. The diagonal represents perfect calibration.

### Q7. Explain temperature scaling.

Temperature scaling divides model logits by a learned positive scalar before softmax. It adjusts probability sharpness without changing the predicted class ranking.

### Q8. Explain Platt scaling.

Platt scaling fits a logistic function to map raw model scores to calibrated probabilities.

### Q9. Explain isotonic regression.

It learns a flexible non-decreasing mapping from raw scores to probabilities without assuming a sigmoid-shaped relationship.

### Q10. What is conformal prediction?

Conformal prediction constructs prediction sets with a statistical coverage guarantee under exchangeability assumptions.

### Q11. What is the difference between confidence intervals and prediction sets?

A confidence interval commonly estimates a parameter or quantity. A conformal prediction set contains candidate outcomes and targets coverage of future observations.

### Q12. What is abstention?

Abstention is the deliberate decision not to produce a definitive prediction when uncertainty or expected error cost is too high.

### Q13. What is selective prediction?

Selective prediction allows a model to answer only a subset of inputs, controlling the trade-off between answer coverage and error risk.

### Q14. Why is cosine similarity not a probability?

It measures geometric similarity between vectors. Its scale does not directly correspond to empirical relevance probability.

### Q15. How would you implement calibrated confidence in RAG?

1. Collect representative query-document-answer examples.
2. Label retrieval relevance and final answer correctness.
3. Extract retrieval, evidence, and verification features.
4. Train a confidence model.
5. Fit a calibrator on held-out data.
6. Evaluate ECE, Brier score, and reliability diagrams.
7. Select thresholds using risk-coverage analysis.
8. Monitor drift and recalibrate.

### Q16. Does conformal prediction guarantee 95% correctness for each answer?

No. Standard conformal prediction provides marginal coverage under exchangeability assumptions for a defined prediction target. It does not guarantee correctness for each individual answer.

### Q17. How should a RAG system handle contradictory sources?

It should detect conflicts, consider source authority and recency, avoid unsupported resolution, and qualify or abstain when evidence is insufficient.

### Q18. What is the most dangerous confidence-related failure in RAG?

A system producing highly confident but unsupported answers. It can create a false sense of reliability while silently violating evidence requirements.

---

## 21. Practical assignments

### Assignment 1 — Implement calibration metrics

Implement:

- ECE.
- Brier score.
- Log loss.
- Reliability diagram.

Test each metric using synthetic predictions and labeled outcomes.

### Assignment 2 — Compare calibration methods

Train a classifier and compare:

- Raw probabilities.
- Temperature scaling.
- Platt scaling.
- Isotonic regression.

Report:

- ECE.
- Brier score.
- Log loss.
- Reliability diagrams.

### Assignment 3 — Calibrate retrieval scores

Create a query-document relevance dataset.

For each pair, record:

- Raw cosine similarity.
- Reranker score.
- Human relevance label.

Train Platt and isotonic calibrators.

Compare probability quality on a held-out test set.

### Assignment 4 — Build an abstention system

Implement:

- Confidence threshold.
- Evidence sufficiency check.
- Contradiction detection.
- Qualified-answer mode.
- Abstention mode.

Evaluate coverage and selective risk.

### Assignment 5 — Build conformal prediction

Implement split conformal classification.

Evaluate:

- Empirical coverage.
- Average prediction-set size.
- Coverage under different alpha values.
- Behavior under distribution shift.

### Assignment 6 — Production RAG confidence service

Build a service that returns:

```json
{
  "answer": "...",
  "confidence": 0.91,
  "evidence_coverage": 0.95,
  "citations_verified": true,
  "decision": "answer"
}
```

Include:

- Confidence-model versioning.
- Calibration evaluation.
- Threshold configuration.
- Logging.
- Monitoring.
- Fallback and abstention behavior.

---

## 22. Knowledge checklist

- [ ] Understand epistemic and aleatoric uncertainty.
- [ ] Understand confidence estimation.
- [ ] Distinguish similarity scores from probabilities.
- [ ] Understand retrieval score calibration.
- [ ] Understand probability calibration.
- [ ] Calculate Expected Calibration Error.
- [ ] Calculate Brier score.
- [ ] Interpret reliability diagrams.
- [ ] Implement temperature scaling.
- [ ] Implement Platt scaling.
- [ ] Implement isotonic regression.
- [ ] Understand conformal prediction.
- [ ] Calculate conformal thresholds.
- [ ] Construct prediction sets.
- [ ] Implement abstention thresholds.
- [ ] Understand selective prediction.
- [ ] Calculate coverage and selective risk.
- [ ] Build a RAG confidence pipeline.
- [ ] Evaluate calibration on held-out data.
- [ ] Monitor calibration drift.
- [ ] Design a production uncertainty-aware RAG system.

---

## 23. References and further reading

### Research papers

1. [On Calibration of Modern Neural Networks — Guo et al. (2017)](https://arxiv.org/abs/1706.04599)
2. [Predicting Good Probabilities With Supervised Learning — Niculescu-Mizil and Caruana (2005)](https://dl.acm.org/doi/10.1145/1102351.1102430)
3. [A Tutorial on Conformal Prediction — Shafer and Vovk (2008)](https://jmlr.org/papers/v9/shafer08a.html)
4. [Conformal Prediction: A Unified Review of Theory and New Challenges — Angelopoulos and Bates](https://arxiv.org/abs/2005.07972)
5. [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500)

### Documentation

- [Scikit-learn probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
- [Scikit-learn calibration API](https://scikit-learn.org/stable/api/sklearn.calibration.html)
- [Scikit-learn isotonic regression](https://scikit-learn.org/stable/modules/isotonic.html)
- [MAPIE — Model Agnostic Prediction Interval Estimator](https://mapie.readthedocs.io/)

---

## 24. Final engineering perspective

Uncertainty estimation is not simply an extra confidence field in a JSON response.

A reliable RAG system must understand the difference between:

- Similarity and relevance.
- Confidence and probability.
- Fluency and correctness.
- Evidence availability and evidence sufficiency.
- Calibration and discrimination.
- Prediction confidence and statistical coverage.
- Answer quality and answer risk.

The engineering objective is not to maximize the number of answered questions. It is to maximize reliable answers while controlling unsupported claims.

**Core principle: A production RAG system should know when it has enough evidence to answer, when it needs more evidence, and when it should abstain.**
