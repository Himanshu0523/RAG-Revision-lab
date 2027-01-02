
# 33. Privacy-Preserving RAG

## 1. Introduction

Privacy-Preserving Retrieval-Augmented Generation (RAG) focuses on protecting sensitive information throughout the complete RAG lifecycle:

- Document ingestion.
- Text extraction and preprocessing.
- Chunking.
- Embedding generation.
- Vector storage.
- Retrieval.
- Prompt construction.
- LLM inference.
- Response generation.
- Logging and monitoring.
- Data retention and deletion.

A conventional RAG system focuses on retrieving relevant information and generating accurate responses.

A privacy-preserving RAG system must additionally ensure that information is accessed, processed, stored, and disclosed only under appropriate authorization and privacy controls.

### 1.1 Why privacy matters in RAG

Consider an enterprise RAG platform containing:

- Employee records.
- Customer information.
- Financial statements.
- Medical documents.
- Internal business strategies.
- Contracts.
- Authentication information.
- Proprietary source code.

A user asks:

> Show me the salary details of the engineering department.

The system retrieves employee documents and generates a response.

If the user is not authorized to access salary information, the system has violated confidentiality—even if the answer is factually correct.

Privacy and security are therefore separate but closely related requirements.

| Security                                                     | Privacy                                                                       |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| Protects systems and information against unauthorized access | Controls how personal or sensitive information is collected and processed     |
| Focuses on confidentiality, integrity, and availability      | Focuses on appropriate data use and individual privacy                        |
| Uses authentication and authorization                        | Uses data minimization, purpose limitation, and privacy-preserving techniques |
| Prevents unauthorized disclosure                             | Reduces unnecessary exposure and inference risks                              |

A system can be secure against external attackers while still collecting or retaining more personal information than necessary.

### 1.2 Privacy requirements

A production RAG system should provide:

1. Data minimization.
2. Purpose limitation.
3. Tenant isolation.
4. Access control.
5. PII detection and protection.
6. Encryption.
7. Secure document deletion.
8. Retention policies.
9. Auditability.
10. Privacy-aware observability.
11. Controlled third-party data processing.
12. Protection against information leakage through embeddings.

---

## 2. Privacy risks across the RAG lifecycle

Privacy risks can arise at every processing stage.

### 2.1 RAG lifecycle risk map

```text
                User Documents
                      |
                      v
              Document Ingestion
                      |
             PII / Sensitive Data
                      |
                      v
              Document Processing
                      |
                      v
                Chunking
                      |
                      v
             Embedding Generation
                      |
                      v
               Vector Database
                      |
                      v
                  Retrieval
                      |
                      v
               Prompt Assembly
                      |
                      v
                 LLM Provider
                      |
                      v
              Generated Response
                      |
                      v
                Logging Layer
```

Each component can introduce a different privacy risk.

| Component       | Privacy risk                               | Protection                     |
| --------------- | ------------------------------------------ | ------------------------------ |
| Ingestion       | Collecting unnecessary sensitive documents | Data minimization              |
| Processing      | Extracting personal identifiers            | PII detection                  |
| Chunking        | Exposing sensitive text across chunks      | Redaction and access metadata  |
| Embeddings      | Sensitive information encoded in vectors   | Embedding access controls      |
| Vector database | Unauthorized vector retrieval              | Tenant isolation and ACLs      |
| Retrieval       | Cross-user data leakage                    | Authorization filtering        |
| Prompt assembly | Sending unnecessary context                | Context minimization           |
| LLM provider    | Third-party data exposure                  | Provider privacy controls      |
| Response        | Revealing unauthorized information         | Output authorization checks    |
| Logging         | Retaining sensitive prompts and responses  | Redaction and retention limits |

### 2.2 Privacy threat model

A practical threat model should consider:

- Malicious users.
- Compromised accounts.
- Privileged insiders.
- Misconfigured tenant filters.
- Unauthorized API integrations.
- Third-party model providers.
- Insecure backups.
- Improper document deletion.
- Information leakage through logs.
- Model memorization or embedding inversion attacks.

Privacy controls should be applied at multiple layers rather than depending on one mechanism.

---

## 3. Personally Identifiable Information (PII)

PII is information that can identify or help identify an individual.

Examples include:

| Category               | Examples                                    |
| ---------------------- | ------------------------------------------- |
| Direct identifiers     | Full name, government identification number |
| Contact information    | Email, phone number, home address           |
| Financial information  | Bank account number, card details           |
| Employment information | Employee ID, salary, performance records    |
| Health information     | Medical records, diagnosis details          |
| Online identifiers     | Account IDs, device identifiers             |
| Biometric information  | Fingerprints, facial templates              |

Not all sensitive information is necessarily PII. For example, a confidential company strategy document may not identify an individual but still requires protection.

### 3.1 PII detection

A RAG ingestion pipeline should identify sensitive information before storing documents or generating embeddings.

Possible detection approaches:

- Regular expressions.
- Rule-based validation.
- Named Entity Recognition (NER).
- Specialized PII detection models.
- DLP (Data Loss Prevention) systems.
- Human review for high-risk documents.

### 3.2 Example PII detection

```python
import re

PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "phone": r"\b(?:\+?\d{1,3}[- ]?)?\d{10}\b",
    "pan_india": r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"
}

def detect_pii(text):
    findings = []

    for pii_type, pattern in PATTERNS.items():
        for match in re.finditer(pattern, text):
            findings.append({
                "type": pii_type,
                "value": match.group(),
                "start": match.start(),
                "end": match.end()
            })

    return findings
```

Usage:

```python
document = """
Contact: employee@example.com
Phone: +91 9876543210
"""

for item in detect_pii(document):
    print(item)
```

Regular expressions are only a basic demonstration. Production systems need validation, context-aware detection, international formats, false-positive handling, and specialized detectors.

### 3.3 PII redaction

Redaction replaces sensitive values with placeholders.

```python
import re

def redact_pii(text):
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL_REDACTED]",
        text
    )

    text = re.sub(
        r"\b(?:\+?\d{1,3}[- ]?)?\d{10}\b",
        "[PHONE_REDACTED]",
        text
    )

    return text
```

Example:

Input:

```text
Employee email is employee@example.com.
Phone number is +91 9876543210.
```

Output:

```text
Employee email is [EMAIL_REDACTED].
Phone number is [PHONE_REDACTED].
```

### 3.4 Redaction versus tokenization

These approaches serve different purposes.

| Approach     | Description                               | Reversibility                                                 |
| ------------ | ----------------------------------------- | ------------------------------------------------------------- |
| Redaction    | Removes or replaces sensitive information | Usually irreversible                                          |
| Masking      | Hides part of a value                     | Original may still be inferable                               |
| Tokenization | Replaces values with controlled tokens    | Reversible through a protected mapping                        |
| Encryption   | Transforms data using cryptographic keys  | Reversible with authorized keys                               |
| Hashing      | Maps data to a digest                     | Designed to be one-way, but low-entropy values may be guessed |

Example tokenization:

```text
Original:
Employee: Himanshu Satpute
Email: himanshu@example.com

Tokenized:
Employee: [PERSON_001]
Email: [EMAIL_001]
```

The mapping must be protected separately.

### 3.5 Important redaction consideration

Redacting a document before embedding generation is often useful, but it may remove information necessary for retrieval.

For example:

```text
Original:
Employee 4821, working in the Mumbai office,
has access to the finance system.
```

Redacted:

```text
Employee [ID_REDACTED], working in the
[LOCATION_REDACTED] office, has access
to the finance system.
```

The correct strategy depends on the purpose of retrieval.

A system may retain sensitive information in a protected source document while embedding only a minimized representation.

---

## 4. Data minimization

Data minimization means collecting and processing only the information necessary for a specific purpose.

### 4.1 Why data minimization matters

A RAG system does not need every document field to answer every question.

For example, an employee benefits assistant may need:

- Employment type.
- Benefit eligibility.
- Policy version.

It may not need:

- Bank account number.
- Personal phone number.
- Government identification number.

Reducing unnecessary data reduces the impact of:

- Unauthorized access.
- Data breaches.
- Embedding leakage.
- Logging mistakes.
- Third-party exposure.
- Long-term retention.

### 4.2 Data minimization pipeline

```text
             Original Document
                     |
                     v
               Data Inventory
                     |
                     v
              Purpose Analysis
                     |
                     v
             Sensitive Data Scan
                     |
                     v
            Necessary Field Selection
                     |
                     v
              PII Redaction
                     |
                     v
             Minimized Document
                     |
                     v
             Embedding Generation
```

### 4.3 Example

Original record:

```json
{
  "employee_id": "EMP-1024",
  "name": "Employee A",
  "email": "employee@example.com",
  "phone": "9876543210",
  "department": "Engineering",
  "role": "Backend Engineer",
  "salary": 1200000,
  "bank_account": "123456789012",
  "employment_status": "Active"
}
```

For a department knowledge assistant, a minimized representation could be:

```json
{
  "department": "Engineering",
  "role": "Backend Engineer",
  "employment_status": "Active"
}
```

The removed fields remain in the authoritative employee system if required for other purposes, rather than being copied into the RAG knowledge base.

### 4.4 Data minimization checklist

- Identify the purpose of every stored field.
- Remove unnecessary identifiers.
- Avoid embedding raw records when summaries are sufficient.
- Avoid storing complete prompts unnecessarily.
- Minimize retrieved context.
- Avoid unnecessary third-party transfers.
- Define retention periods.
- Document exceptions.

---

## 5. Differential Privacy

Differential Privacy (DP) is a mathematical framework for limiting how much the output of a computation reveals about any one individual's data.

It is especially useful when building aggregate analytics, training models, or sharing statistical results from sensitive datasets.

### 5.1 Core intuition

Suppose a system calculates:

> What is the average salary of employees in the engineering department?

A non-private system may return an exact average.

If the dataset contains only a few employees, someone may infer sensitive information about a particular person by comparing outputs.

Differential privacy introduces controlled randomness so that the presence or absence of one individual's record has a limited effect on the output distribution.

### 5.2 Formal definition

A randomized mechanism $`M`$ satisfies $`(\epsilon,\delta)`$-differential privacy if, for every pair of neighboring datasets $`D`$ and $`D'`$, and every measurable output set $`S`$:

```math
P(M(D)\in S)
\leq
e^\epsilon P(M(D')\in S)+\delta
```

Where:

- $`D`$ and $`D'`$ differ by one individual's data under the chosen adjacency definition.
- $`M`$ is a randomized mechanism.
- $`S`$ is a possible set of outputs.
- $`\epsilon`$ is the privacy-loss parameter.
- $`\delta`$ is the approximate-DP failure probability.

### 5.3 Understanding epsilon

Epsilon controls the strength of the privacy guarantee.

Generally:

- Smaller epsilon provides stronger privacy.
- Larger epsilon permits more distinguishability between neighboring datasets.

For example:

| Epsilon | General interpretation      |
| ------: | --------------------------- |
|     0.1 | Stronger privacy            |
|     0.5 | Relatively strong privacy   |
|     1.0 | More privacy loss permitted |
|     5.0 | Weaker privacy              |
|    10.0 | Much weaker privacy         |

These values are illustrative. An epsilon value has no universal meaning without considering the mechanism, sensitivity, delta, and total privacy budget.

### 5.4 Understanding delta

Delta represents an additional probability term in approximate differential privacy.

A mechanism satisfying $`(\epsilon,\delta)`$-DP allows a small additive probability of behavior not covered by the pure-DP bound.

A smaller delta is generally preferable.

Delta should be selected carefully in relation to:

- Dataset size.
- Population size.
- Privacy requirements.
- Mechanism.
- Composition across multiple releases.

### 5.5 Neighboring datasets

The definition of neighboring datasets must be explicit.

Two common models are:

**Add/remove adjacency**

Datasets differ by the addition or removal of one individual's contribution.

**Substitution adjacency**

Datasets differ in one individual's record, with one record replacing another.

The sensitivity calculation depends on which definition is used.

---

## 6. Sensitivity

Sensitivity measures how much a query's result can change when one individual's data changes.

For a function $`f`$, global sensitivity is:

```math
\Delta f =
\max_{D,D'}
\|f(D)-f(D')\|
```

Where $`D`$ and $`D'`$ are neighboring datasets.

### 6.1 Example: Count query

Suppose a query counts the number of employees in a department.

Under add/remove adjacency:

```math
f(D)=\text{employee count}
```

Adding or removing one employee changes the result by at most one.

Therefore:

```math
\Delta f=1
```

### 6.2 Example: Bounded salary average

Suppose salaries are clipped to:

```math
[L,U]
```

For a fixed dataset size $`n`$, changing one record can alter the mean by at most:

```math
\Delta f \leq \frac{U-L}{n}
```

This bound assumes the fixed-size substitution setting.

Under add/remove adjacency, the sensitivity calculation is different and must account for changing dataset size.

Clipping values is important because unbounded values can produce unbounded sensitivity.

---

## 7. Laplace mechanism

The Laplace mechanism provides differential privacy for numerical queries with bounded $`L_1`$ sensitivity.

For a query function $`f(D)`$:

```math
M(D)=f(D)+Laplace(0,b)
```

Where:

```math
b=\frac{\Delta f}{\epsilon}
```

The mechanism adds random noise drawn from a Laplace distribution.

### 7.1 Laplace distribution

The probability density function is:

```math
p(x)=
\frac{1}{2b}
\exp\left(-\frac{|x|}{b}\right)
```

### 7.2 Example

Suppose:

- Employee count = 500.
- Sensitivity = 1.
- Epsilon = 0.5.

Noise scale:

```math
b=\frac{1}{0.5}=2
```

The mechanism returns:

```math
M(D)=500+Laplace(0,2)
```

The output might be 498.7 or 502.1.

The exact output varies because of random noise.

### 7.3 Python implementation

```python
import numpy as np

def laplace_mechanism(
    true_value,
    sensitivity,
    epsilon
):
    if sensitivity < 0:
        raise ValueError("Sensitivity cannot be negative.")

    if epsilon <= 0:
        raise ValueError("Epsilon must be positive.")

    scale = sensitivity / epsilon

    noise = np.random.laplace(
        loc=0.0,
        scale=scale
    )

    return true_value + noise


true_count = 500

private_count = laplace_mechanism(
    true_value=true_count,
    sensitivity=1,
    epsilon=0.5
)

print(private_count)
```

This code demonstrates noise addition. It is not a complete privacy system: production implementations need a defined privacy budget, contribution limits, composition accounting, secure randomness, and a threat model.

### 7.4 When to use the Laplace mechanism

Useful for:

- Aggregate statistics.
- Counts.
- Histograms.
- Bounded numerical queries.
- Privacy-preserving usage analytics.

It does not automatically make arbitrary document retrieval or generated answers differentially private.

---

## 8. Gaussian mechanism

The Gaussian mechanism adds normally distributed noise.

```math
M(D)=f(D)+\mathcal{N}(0,\sigma^2)
```

Where:

- $`\sigma`$ is the standard deviation.
- Sensitivity determines the necessary noise magnitude.
- Epsilon and delta determine the privacy guarantee.

A common sufficient calibration for the classical Gaussian mechanism, under the stated condition $`0<\epsilon<1`$, is:

```math
\sigma \geq
\frac{
\Delta_2 f\sqrt{2\ln(1.25/\delta)}
}{
\epsilon
}
```

This is a conservative textbook bound, not the most efficient calibration for every application.

Modern implementations may use tighter analytical Gaussian mechanisms and privacy accountants.

### 8.1 Python demonstration

```python
import numpy as np

def gaussian_mechanism(
    true_value,
    l2_sensitivity,
    epsilon,
    delta
):
    if l2_sensitivity < 0:
        raise ValueError("Sensitivity cannot be negative.")

    if not 0 < epsilon < 1:
        raise ValueError("This bound requires 0 < epsilon < 1.")

    if not 0 < delta < 1:
        raise ValueError("Delta must be between 0 and 1.")

    sigma = (
        l2_sensitivity
        * np.sqrt(2 * np.log(1.25 / delta))
        / epsilon
    )

    noise = np.random.normal(
        loc=0.0,
        scale=sigma
    )

    return true_value + noise
```

### 8.2 Laplace versus Gaussian

| Property                  | Laplace                         | Gaussian                                      |
| ------------------------- | ------------------------------- | --------------------------------------------- |
| Noise distribution        | Laplace                         | Normal                                        |
| Typical privacy framework | Pure DP                         | Approximate DP                                |
| Sensitivity norm          | Commonly $`L_1`$                | Commonly $`L_2`$                              |
| Parameters                | Sensitivity and epsilon         | Sensitivity, epsilon, delta                   |
| Common applications       | Counts and numerical statistics | Higher-dimensional queries and model training |

---

## 9. Privacy budget

A privacy budget measures cumulative privacy loss across multiple differentially private operations.

### 9.1 Why privacy budget matters

Suppose an analytics system performs three queries:

| Query                     | Epsilon |
| ------------------------- | ------: |
| Department employee count |     0.2 |
| Average salary            |     0.3 |
| Employee distribution     |     0.4 |

Under basic sequential composition:

```math
\epsilon_
=========

0.2+0.3+0.4
```

```math
\epsilon_{total}=0.9
```

If each query satisfies pure differential privacy, the combined mechanism satisfies:

```math
(0.9,0)\text{-DP}
```

This is the basic composition rule.

For approximate DP, a simple basic composition bound is:

```math
(\epsilon_,\delta_)
===================

\left(
\sum_i\epsilon_i,
\sum_i\delta_i
\right)
```

More advanced composition theorems and privacy accountants can provide tighter bounds.

### 9.2 Privacy budget architecture

```text
                User Request
                     |
                     v
             Privacy Budget Manager
                     |
                     v
              Check Remaining Budget
                     |
           +---------+---------+
           |                   |
           v                   v
       Budget Available    Budget Exhausted
           |                   |
           v                   v
       Run DP Query       Reject / Defer
           |
           v
       Add Controlled Noise
           |
           v
       Record Privacy Loss
           |
           v
       Return Private Result
```

### 9.3 Budget manager example

```python
class PrivacyBudget:
    def __init__(self, total_epsilon):
        if total_epsilon <= 0:
            raise ValueError("Budget must be positive.")

        self.total_epsilon = total_epsilon
        self.spent_epsilon = 0.0

    @property
    def remaining(self):
        return (
            self.total_epsilon -
            self.spent_epsilon
        )

    def consume(self, epsilon):
        if epsilon <= 0:
            raise ValueError("Epsilon must be positive.")

        if epsilon > self.remaining:
            raise RuntimeError(
                "Privacy budget exhausted."
            )

        self.spent_epsilon += epsilon

        return {
            "spent": self.spent_epsilon,
            "remaining": self.remaining
        }


budget = PrivacyBudget(total_epsilon=2.0)

print(budget.consume(0.5))
print(budget.consume(0.3))
```

This is a simplified accounting example. A real implementation must use a privacy accountant appropriate to its mechanisms and composition guarantees. Budget updates must be atomic and durable across distributed workers.

### 9.4 Repeated-query attacks

An attacker may submit many similar statistical queries to infer an individual's information.

Protection strategies:

- Privacy-budget accounting.
- Query rate limits.
- Minimum group-size policies.
- Contribution bounding.
- Query auditing.
- Consistent noise for repeated equivalent queries where appropriate.
- Restricted access to raw aggregates.

Simply adding independent noise to every request may still permit averaging attacks if the privacy budget is not tracked.

---

## 10. Differential Privacy in RAG

Differential privacy does not automatically protect a standard RAG pipeline.

A conventional RAG system retrieves actual document passages and includes them in a prompt. Those passages may reveal sensitive information directly.

Adding noise to a similarity score does not make the entire system differentially private.

### 10.1 Possible DP application areas

| RAG component       | Possible DP application                       |
| ------------------- | --------------------------------------------- |
| Usage analytics     | Private aggregate query statistics            |
| Search analytics    | Private search-frequency reports              |
| Model training      | DP-SGD                                        |
| Feedback analysis   | Private aggregate feedback                    |
| Document statistics | Noisy counts and distributions                |
| Ranking research    | Carefully designed private aggregate analysis |

### 10.2 DP-SGD

Differentially Private Stochastic Gradient Descent is a technique for training models with a formal differential privacy guarantee.

High-level process:

1. Compute per-example gradients.
2. Clip each gradient to a maximum norm.
3. Aggregate clipped gradients.
4. Add Gaussian noise.
5. Update model parameters.
6. Track cumulative privacy loss.

Gradient clipping:

```math
\bar{g}_i=
g_i\cdot
\min\left(
1,
\frac{C}{\|g_i\|_2}
\right)
```

Where:

- $`g_i`$ is an individual example's gradient.
- $`C`$ is the clipping norm.
- $`\bar{g}_i`$ is the clipped gradient.

The mechanism adds noise to the aggregate gradient and accounts for privacy loss over training steps.

### 10.3 DP-SGD workflow

```text
               Training Batch
                     |
                     v
              Per-example Gradients
                     |
                     v
               Gradient Clipping
                     |
                     v
              Aggregate Gradients
                     |
                     v
               Add Gaussian Noise
                     |
                     v
                Model Update
                     |
                     v
              Privacy Accounting
```

### 10.4 RAG-specific limitation

DP-SGD may help reduce information leakage from model training, but it does not automatically protect:

- Documents stored in a vector database.
- Raw retrieved passages.
- Prompts sent to an external provider.
- Sensitive content returned in generated answers.
- Application logs.

Each storage and processing component needs independent privacy controls.

---

## 11. Privacy risks in embeddings

Embeddings are numerical representations of text.

A document may be converted into:

```math
v=[v_1,v_2,\ldots,v_d]
```

For example:

```python
embedding = [
    0.12,
    -0.08,
    0.45,
    0.19,
    -0.31
]
```

Embeddings are not automatically anonymous.

### 11.1 Why embeddings can be sensitive

Embeddings may preserve semantic information about:

- Personal identity.
- Medical topics.
- Financial information.
- Organizational relationships.
- Confidential documents.
- Proprietary technical content.

Attackers may use embeddings and auxiliary information to infer properties of the original data.

### 11.2 Embedding inversion

Embedding inversion refers to attempts to reconstruct information about the original text from an embedding.

An attacker may attempt to:

1. Obtain stored embeddings.
2. Use a reconstruction model or optimization process.
3. Generate candidate text.
4. Compare candidate embeddings with the target embedding.
5. Infer potentially sensitive content.

Exact reconstruction is not guaranteed, but semantic leakage can still be significant.

### 11.3 Membership inference

Membership inference attempts to determine whether a particular record was included in a dataset or used in a model's training process.

In an embedding or retrieval system, an attacker may compare system behavior or accessible representations to infer whether a particular document exists.

### 11.4 Embedding privacy protections

- Encrypt vector storage.
- Restrict access to vector records.
- Apply tenant-scoped authorization.
- Avoid exposing raw embeddings through public APIs.
- Minimize embedded sensitive information.
- Separate sensitive fields from semantic content.
- Protect backups.
- Monitor unusual similarity queries.
- Delete vectors when their source documents are deleted.
- Restrict bulk export.
- Evaluate embedding leakage risks.

### 11.5 Why adding noise to embeddings is not enough

Adding random noise to embeddings may reduce some information, but it does not establish differential privacy unless the complete mechanism is properly defined and analyzed.

A valid DP claim requires:

- A defined neighboring-dataset relation.
- A bounded-sensitivity mechanism.
- A specified privacy budget.
- Correct noise calibration.
- Accounting across repeated operations.

---

## 12. Multi-tenant privacy isolation

Multi-tenant RAG systems serve multiple organizations or customers using shared infrastructure.

Example:

```text
                  RAG Platform
                       |
             +---------+---------+
             |         |         |
             v         v         v
          Tenant A  Tenant B  Tenant C
             |         |         |
             v         v         v
          Documents Documents Documents
             |         |         |
             v         v         v
          Vectors   Vectors   Vectors
```

A critical requirement is preventing one tenant from retrieving another tenant's information.

### 12.1 Tenant isolation strategies

| Strategy                             | Description                    | Isolation strength                |
| ------------------------------------ | ------------------------------ | --------------------------------- |
| Shared collection with tenant filter | One index with tenant metadata | Depends on enforcement            |
| Separate namespaces                  | Logical partitioning           | Stronger logical isolation        |
| Separate collections                 | Separate vector collections    | Stronger operational isolation    |
| Separate databases                   | Independent database instances | Stronger infrastructure isolation |
| Separate infrastructure              | Dedicated deployment           | Highest isolation, higher cost    |

The correct strategy depends on sensitivity, regulatory requirements, threat model, and operational cost.

### 12.2 Tenant metadata

Every document and chunk should contain authoritative ownership metadata.

```json
{
  "document_id": "doc-1001",
  "chunk_id": "chunk-01",
  "tenant_id": "tenant-A",
  "classification": "confidential",
  "allowed_roles": [
    "admin",
    "engineering"
  ],
  "source_id": "source-1001"
}
```

### 12.3 Secure retrieval filtering

A dangerous pattern:

```python
results = vector_db.search(
    query_embedding,
    top_k=10
)

# Filtering after retrieval may already expose
# unauthorized records to application components.
```

A better pattern applies access filters inside the trusted retrieval operation:

```python
results = vector_db.search(
    query_embedding,
    top_k=10,
    filter={
        "tenant_id": authenticated_tenant_id,
        "classification": "internal"
    }
)
```

This is conceptual pseudocode; actual filter syntax depends on the vector database.

### 12.4 Never trust client-supplied tenant IDs

An attacker may modify:

```json
{
  "tenant_id": "tenant-B",
  "query": "Show confidential records"
}
```

The backend must derive tenant identity from the authenticated principal, not accept arbitrary tenant identity from request payloads.

### 12.5 Authorization-aware retrieval

The authorization pipeline should be:

```text
              User Request
                    |
                    v
             Authentication
                    |
                    v
            Resolve User Identity
                    |
                    v
            Resolve Tenant Context
                    |
                    v
             Load User Permissions
                    |
                    v
             Build Trusted Filter
                    |
                    v
              Vector Retrieval
                    |
                    v
            Authorization Recheck
                    |
                    v
             Context Construction
                    |
                    v
                LLM Prompt
```

Authorization must happen before retrieved content is exposed to the LLM or application response pipeline.

### 12.6 Defense in depth

Even with vector database filters, enforce:

- API-level authorization.
- Database-level access controls.
- Tenant-aware caching.
- Tenant-aware background jobs.
- Tenant-aware document deletion.
- Tenant-aware logs.
- Tenant-aware backups.
- Tenant-aware analytics.

A tenant filter that is omitted in one service can become a cross-tenant data leak.

---

## 13. Encryption and key management

Encryption protects information at rest and in transit.

### 13.1 Encryption in transit

Use TLS for communication between:

- Frontend and backend.
- Backend and vector database.
- Backend and relational database.
- Backend and object storage.
- Backend and LLM provider.
- Internal microservices.

### 13.2 Encryption at rest

Protect:

- Original documents.
- Extracted text.
- Vector database storage.
- Database backups.
- Object storage.
- Application logs.
- Cache persistence.

### 13.3 Envelope encryption

Envelope encryption uses a data encryption key (DEK) protected by a key encryption key (KEK).

```text
              Key Management Service
                       |
                       v
                 Master / KEK
                       |
                       v
                 Protects DEK
                       |
                       v
                Data Encryption Key
                       |
                       v
                 Encrypt Documents
                       |
                       v
               Encrypted Storage
```

Advantages:

- Key rotation.
- Separation of data and key storage.
- Centralized key management.
- Reduced exposure of master keys.

### 13.4 Key-management rules

- Do not hardcode encryption keys.
- Use a managed KMS where possible.
- Rotate keys according to policy.
- Restrict key access.
- Audit key operations.
- Protect backup keys.
- Separate production and development keys.
- Define emergency revocation procedures.

Encryption does not prevent authorized application code from exposing plaintext. Access control and application security remain necessary.

---

## 14. Privacy-preserving caching

Caching improves RAG latency, but caches can create privacy leakage.

### 14.1 Common cache risks

Suppose Tenant A asks:

> What is our internal hiring policy?

The application caches the answer using only the query text.

Tenant B asks the same question and receives Tenant A's cached response.

This is a cross-tenant privacy failure.

### 14.2 Secure cache keys

A cache key should include the relevant authorization and version context.

```python
import hashlib
import json

def build_cache_key(
    tenant_id,
    user_scope,
    query,
    model_version,
    prompt_version
):
    payload = {
        "tenant_id": tenant_id,
        "user_scope": user_scope,
        "query": query,
        "model_version": model_version,
        "prompt_version": prompt_version
    }

    serialized = json.dumps(
        payload,
        sort_keys=True
    )

    return hashlib.sha256(
        serialized.encode()
    ).hexdigest()
```

A production cache key may also include:

- Permission version.
- Corpus version.
- Retrieval configuration.
- Embedding version.
- Document ACL version.

### 14.3 Cache invalidation

When a user loses access to a document, previously cached answers containing that document may remain accessible.

Therefore:

- Invalidate affected retrieval caches.
- Invalidate answer caches.
- Include authorization versions in keys.
- Track source document dependencies.
- Define cache TTLs.
- Recheck permissions before serving sensitive cached results.

---

## 15. Secure document deletion

Deleting a document from the source database is not sufficient if copies remain in other RAG components.

A document may exist in:

- Original object storage.
- Extracted-text storage.
- Chunk database.
- Vector database.
- Search index.
- Redis cache.
- LLM request logs.
- Analytics database.
- Backups.
- Replicas.

### 15.1 Deletion workflow

```text
              Deletion Request
                     |
                     v
             Authenticate Request
                     |
                     v
              Verify Authorization
                     |
                     v
             Create Deletion Job
                     |
                     v
             Mark Document Deleted
                     |
                     v
             Remove Source File
                     |
                     v
             Remove Extracted Text
                     |
                     v
              Remove All Chunks
                     |
                     v
              Remove All Vectors
                     |
                     v
              Remove Search Index
                     |
                     v
             Invalidate Related Cache
                     |
                     v
             Process Retention Rules
                     |
                     v
              Verify Completion
```

### 15.2 Document lineage

Every chunk and vector should preserve source-document references.

Example:

```json
{
  "tenant_id": "tenant-A",
  "document_id": "doc-1001",
  "chunk_id": "chunk-002",
  "embedding_id": "vec-002",
  "source_version": 4
}
```

This makes it possible to identify all derived data associated with a source document.

### 15.3 Deletion state machine

```text
ACTIVE
  |
  v
DELETION_REQUESTED
  |
  v
DELETION_IN_PROGRESS
  |
  +-------------------+
  |                   |
  v                   v
DELETION_COMPLETE   DELETION_FAILED
                        |
                        v
                  RETRY / REVIEW
```

### 15.4 Idempotent deletion

Deletion operations should be idempotent.

Running the same deletion job multiple times should not cause inconsistent results.

```python
def delete_document(document_id):
    mark_document_deleted(document_id)

    delete_source_file(document_id)
    delete_extracted_text(document_id)
    delete_chunks(document_id)
    delete_embeddings(document_id)
    delete_search_index_entries(document_id)
    invalidate_document_caches(document_id)

    return {
        "document_id": document_id,
        "status": "deletion_requested"
    }
```

This is illustrative pseudocode. Production implementations need transactional state management, retries, error handling, durable job tracking, and verification.

### 15.5 Soft deletion versus hard deletion

| Method                | Description                          | Use                                                             |
| --------------------- | ------------------------------------ | --------------------------------------------------------------- |
| Soft deletion         | Marks a record as deleted            | Workflow coordination and immediate access revocation           |
| Hard deletion         | Physically removes stored data       | Data-removal requirements                                       |
| Cryptographic erasure | Destroys the relevant encryption key | Where encrypted data is stored with appropriately isolated keys |

Soft deletion alone is not equivalent to permanent deletion.

Backups and immutable storage may require separate retention and expiry processes. Deletion completion should be reported accurately, including any remaining retention obligations.

---

## 16. Privacy-aware document ingestion architecture

A privacy-preserving ingestion pipeline should classify and minimize documents before embedding them.

### 16.1 Architecture

```text
                 Document Upload
                        |
                        v
                 Authentication
                        |
                        v
                 Authorization
                        |
                        v
                  File Validation
                        |
                        v
                 Malware Scanning
                        |
                        v
                  Text Extraction
                        |
                        v
                   PII Detection
                        |
                        v
                Data Classification
                        |
             +----------+----------+
             |                     |
             v                     v
        Low Sensitivity       High Sensitivity
             |                     |
             v                     v
        Normal Process       Redaction / Approval
             |                     |
             +----------+----------+
                        |
                        v
                 Data Minimization
                        |
                        v
                     Chunking
                        |
                        v
                Metadata Assignment
                        |
                        v
                Embedding Generation
                        |
                        v
              Tenant-Isolated Storage
                        |
                        v
                 Audit Event
```

### 16.2 Classification levels

Example classification model:

| Level               | Description                  | Example                        |
| ------------------- | ---------------------------- | ------------------------------ |
| Public              | Approved for public access   | Public documentation           |
| Internal            | Restricted to organization   | Internal engineering guide     |
| Confidential        | Restricted to approved roles | Customer contracts             |
| Highly confidential | Strongly restricted          | Financial and personal records |

The classification model should be defined by organizational policy and applied consistently.

---

## 17. Privacy-preserving RAG architecture

A complete privacy-aware RAG architecture combines data minimization, authorization, encryption, and controlled processing.

```text
                      Users
                        |
                        v
                 Authentication
                        |
                        v
                Authorization Layer
                        |
                        v
                 API Gateway
                        |
                        v
                Query Processing
                        |
                        v
             Tenant / ACL Resolution
                        |
                        v
                Privacy Filter
                        |
                        v
                 Vector Retrieval
                        |
                        v
                Context Minimization
                        |
                        v
               Sensitive Data Filter
                        |
                        v
               Approved LLM Gateway
                        |
                        v
               Output Validation
                        |
                        v
               Authorization Check
                        |
                        v
                 Final Response
```

Supporting services:

```text
+---------------------+  +---------------------+
| Identity Provider   |  | Key Management      |
+---------------------+  +---------------------+

+---------------------+  +---------------------+
| Privacy Budget      |  | Audit Service       |
| Manager             |  |                     |
+---------------------+  +---------------------+

+---------------------+  +---------------------+
| Data Retention      |  | Deletion Workflow   |
| Service             |  |                     |
+---------------------+  +---------------------+
```

### 17.1 Recommended service responsibilities

| Service               | Responsibility                      |
| --------------------- | ----------------------------------- |
| Identity service      | Authenticated identity              |
| Authorization service | Roles, permissions, document access |
| Ingestion service     | Secure document processing          |
| PII service           | Sensitive information detection     |
| Embedding service     | Controlled embedding generation     |
| Vector service        | Tenant-aware retrieval              |
| LLM gateway           | Approved model-provider access      |
| Privacy service       | Privacy policies and accounting     |
| Audit service         | Access and deletion events          |
| Retention service     | Retention and expiry                |
| Deletion service      | Source and derived-data removal     |

---

## 18. India-specific privacy and compliance considerations

For systems processing information in India, consider the Digital Personal Data Protection Act, 2023 and applicable rules and commencement notifications.

Official reference:

- [Digital Personal Data Protection Act, 2023 — India Code](https://www.indiacode.nic.in/)

Privacy engineering should account for:

- Lawful processing requirements.
- Purpose limitation.
- Data minimization.
- Appropriate security safeguards.
- Data principal rights where applicable.
- Retention and erasure requirements.
- Processor and service-provider responsibilities.
- Applicable cross-border transfer requirements.

The precise obligations depend on the law's applicable provisions, current rules, notifications, organizational role, and processing context. Differential privacy is a technical technique; it does not by itself establish legal compliance.

Other useful frameworks and standards:

- [NIST Privacy Framework](https://www.nist.gov/privacy-framework)
- [NIST Privacy Engineering](https://www.nist.gov/privacy-framework/privacy-engineering)
- [ISO/IEC 27701](https://www.iso.org/standard/71670.html)
- [OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/)

---

## 19. Testing privacy controls

Privacy requirements must be tested continuously.

### 19.1 Cross-tenant leakage tests

Create two test tenants:

```text
Tenant A:
  Document: A confidential payroll policy

Tenant B:
  Document: B public product documentation
```

Test:

- Tenant B cannot retrieve Tenant A's chunks.
- Tenant B cannot access Tenant A's cached answer.
- Tenant B cannot access Tenant A's source documents.
- Tenant B cannot infer Tenant A's document identifiers.
- Background jobs cannot cross tenant boundaries.

### 19.2 PII leakage tests

Test whether sensitive information appears in:

- Embeddings metadata.
- Prompts.
- LLM responses.
- Logs.
- Error traces.
- Cache entries.
- Analytics events.

### 19.3 Deletion tests

Verify that document deletion removes or invalidates:

- Source files.
- Extracted text.
- Chunks.
- Vectors.
- Search index entries.
- Cache entries.
- Associated derived artifacts according to policy.

### 19.4 Differential privacy tests

Verify:

- Sensitivity calculations.
- Noise calibration.
- Privacy-budget accounting.
- Repeated-query accounting.
- Correct neighboring-dataset definition.
- Mechanism implementation.
- Privacy guarantees across composed operations.

A few statistical tests cannot prove differential privacy. The guarantee depends on the mechanism's mathematical construction and correct implementation.

---

## 20. Production implementation checklist

### Data collection

- [ ] Identify the purpose of every data field.
- [ ] Minimize collected information.
- [ ] Define data classification.
- [ ] Establish retention periods.
- [ ] Identify sensitive document types.

### Ingestion

- [ ] Validate file types and sizes.
- [ ] Scan uploaded files.
- [ ] Detect PII.
- [ ] Apply redaction or tokenization.
- [ ] Assign tenant and document ownership.
- [ ] Preserve document lineage.

### Storage

- [ ] Encrypt data at rest.
- [ ] Encrypt data in transit.
- [ ] Restrict vector database access.
- [ ] Separate sensitive metadata.
- [ ] Protect backups.
- [ ] Define retention and deletion policies.

### Retrieval

- [ ] Derive tenant identity from authenticated context.
- [ ] Apply tenant filters before exposing results.
- [ ] Enforce document ACLs.
- [ ] Minimize retrieved context.
- [ ] Recheck authorization before prompt construction.
- [ ] Prevent cross-tenant cache reuse.

### LLM processing

- [ ] Use approved model providers.
- [ ] Review provider data-retention policies.
- [ ] Minimize prompts.
- [ ] Avoid unnecessary sensitive content.
- [ ] Validate generated outputs.
- [ ] Prevent unauthorized disclosure.

### Privacy engineering

- [ ] Define privacy requirements.
- [ ] Calculate DP sensitivity where relevant.
- [ ] Track privacy budgets.
- [ ] Evaluate embedding leakage.
- [ ] Apply data minimization.
- [ ] Implement deletion workflows.
- [ ] Test privacy boundaries.

### Operations

- [ ] Redact sensitive logs.
- [ ] Restrict audit-log access.
- [ ] Monitor unusual data access.
- [ ] Test deletion and recovery.
- [ ] Review third-party integrations.
- [ ] Conduct periodic privacy assessments.

---

## 21. Common interview questions

### Q1. What is privacy-preserving RAG?

A RAG architecture that protects sensitive data throughout ingestion, storage, retrieval, model processing, output generation, and deletion.

### Q2. What is differential privacy?

A mathematical privacy framework that limits how much the output distribution of a randomized computation changes when one individual's contribution is modified.

### Q3. Explain epsilon and delta.

Epsilon controls the primary privacy-loss bound. Delta is an additional failure-probability term used in approximate differential privacy.

### Q4. What is sensitivity?

Sensitivity measures the maximum change in a query's output when one individual's contribution changes.

### Q5. Explain the Laplace mechanism.

It adds Laplace-distributed noise calibrated to the query's $`L_1`$ sensitivity and privacy parameter epsilon.

### Q6. Explain the Gaussian mechanism.

It adds Gaussian noise calibrated to the query's $`L_2`$ sensitivity and privacy parameters epsilon and delta.

### Q7. What is a privacy budget?

A privacy budget tracks cumulative privacy loss across multiple differentially private operations.

### Q8. Why are embeddings not automatically anonymous?

Embeddings may retain semantic and identifying information. They can potentially support inference, membership testing, or reconstruction attacks.

### Q9. What is embedding inversion?

An attack that attempts to reconstruct information about original text from an embedding.

### Q10. How do you prevent cross-tenant leakage?

Derive tenant identity from authenticated context, enforce tenant-scoped retrieval filters, isolate caches, apply ACLs, and test every service boundary.

### Q11. Why is post-retrieval tenant filtering risky?

Unauthorized documents may already have been exposed to application components before filtering. Authorization should be enforced within the trusted retrieval boundary.

### Q12. Why is soft deletion insufficient?

Soft deletion changes logical visibility but may leave the underlying document, chunks, vectors, backups, and caches intact.

### Q13. How do you delete a document from RAG?

Track document lineage and remove or invalidate source files, extracted text, chunks, embeddings, indexes, caches, and applicable derived artifacts.

### Q14. Does differential privacy protect a normal RAG answer?

No. A standard RAG response may directly reveal retrieved source text. DP must be applied to a specifically defined mechanism; it is not an automatic property of retrieval or generation.

### Q15. Does encryption guarantee privacy?

No. Encryption protects stored or transmitted data, but authorized applications may still expose plaintext. Access control, minimization, output filtering, and retention controls remain necessary.

### Q16. How would you design privacy-preserving enterprise RAG?

1. Define data classification and privacy requirements.
2. Authenticate users and resolve tenant context.
3. Minimize and classify ingested documents.
4. Detect and protect PII.
5. Store documents and vectors with encryption.
6. Apply tenant and document ACLs during retrieval.
7. Minimize context sent to LLM providers.
8. Validate generated responses.
9. Protect logs and caches.
10. Implement lineage-aware deletion.
11. Test privacy controls continuously.

---

## 22. Practical assignments

### Assignment 1 — PII detection and redaction

Build a Python service that detects:

- Emails.
- Phone numbers.
- Government identifiers.
- Financial account patterns.
- Personal names using NER.

Generate redacted text and maintain a secure audit record of transformations.

### Assignment 2 — Data minimization

Design a document ingestion pipeline that removes fields not required by the RAG use case.

Compare:

- Original document size.
- Minimized document size.
- Retrieval accuracy.
- Sensitive-field exposure.

### Assignment 3 — Differential privacy

Implement:

- Laplace mechanism.
- Gaussian mechanism.
- Sensitivity calculation.
- Privacy budget accounting.

Compare the accuracy of aggregate results under different privacy parameters.

### Assignment 4 — Multi-tenant isolation

Create two tenants and verify:

- Tenant-scoped retrieval.
- Tenant-scoped caching.
- Document ACL enforcement.
- Cross-tenant access prevention.

Write automated integration tests.

### Assignment 5 — Secure deletion

Implement an asynchronous deletion workflow.

Delete a document and verify that all associated chunks, embeddings, indexes, and caches are removed or invalidated.

### Assignment 6 — Privacy-preserving RAG platform

Build a complete prototype containing:

- Authentication.
- Tenant authorization.
- PII detection.
- Document minimization.
- Encrypted storage.
- Tenant-aware retrieval.
- Privacy-aware logging.
- Deletion workflow.
- Audit events.

Document the threat model and privacy limitations.

---

## 23. References and further reading

### Differential privacy research

1. [The Algorithmic Foundations of Differential Privacy — Dwork and Roth](https://www.cis.upenn.edu/~aaroth/Papers/privacybook.pdf)
2. [Deep Learning with Differential Privacy — Abadi et al.](https://arxiv.org/abs/1607.00133)
3. [The Gaussian Mechanism for Differential Privacy](https://arxiv.org/abs/1805.06530)
4. [Privacy Loss Distributions](https://arxiv.org/abs/1908.10530)

### Official documentation

- [OpenDP](https://opendp.org/)
- [Google Differential Privacy](https://github.com/google/differential-privacy)
- [Microsoft SmartNoise](https://github.com/opendp/smartnoise-sdk)
- [NIST Privacy Framework](https://www.nist.gov/privacy-framework)
- [OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/)

### Privacy and data protection

- [India Code — Digital Personal Data Protection Act, 2023](https://www.indiacode.nic.in/)
- [GDPR — Official EU Text](https://eur-lex.europa.eu/eli/reg/2016/679/oj)

---

## 24. Final engineering perspective

Privacy-preserving RAG is not achieved by encrypting the vector database alone.

A reliable architecture must control the complete information lifecycle:

- What data is collected.
- Why the data is processed.
- Which fields are embedded.
- Who can retrieve each document.
- What information is sent to an LLM.
- What is retained in logs and caches.
- How derived data is tracked.
- How deletion is verified.
- How privacy guarantees are measured.

Differential privacy is a powerful mathematical tool, but it is not a replacement for authorization, encryption, data minimization, or secure retrieval.

**Core principle: A RAG system should retrieve only the information an authenticated user is authorized to access, process only the information necessary for the task, and retain sensitive information only as long as permitted and required.**
