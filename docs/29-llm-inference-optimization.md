
# 29 — LLM Inference Optimization

> **Objective:** Understand how LLM inference engines optimize memory, computation, throughput, and latency. Master KV cache architecture, prefix caching, speculative decoding, continuous batching, PagedAttention, token streaming, quantization, and context-window optimization.

---

## 1. LLM Inference Fundamentals

### 1.1 What is LLM inference?

LLM inference is the process of using a trained model to generate predictions or output tokens from an input sequence.

For an autoregressive language model:

```math
P(x_1,x_2,\ldots,x_n)
=====================

\prod_{t=1}^{n}P(x_t|x_1,\ldots,x_{t-1})
```

The model generates tokens sequentially, with each new token conditioned on the preceding context.

### 1.2 Two major inference phases

LLM inference is commonly divided into two phases.

**A. Prefill phase**

- Processes the input prompt.
- Computes hidden representations.
- Computes and stores attention keys and values.
- Processes prompt tokens, typically in parallel within the model's computation graph.

**B. Decode phase**

- Generates output tokens autoregressively.
- Reuses previously computed attention keys and values.
- Adds newly generated token representations to the KV cache.

```text
             INPUT PROMPT
                  |
                  v
             TOKENIZATION
                  |
                  v
              PREFILL
                  |
          +-------+-------+
          |               |
          v               v
      KV CACHE       FIRST TOKEN
          |               |
          +-------+-------+
                  |
                  v
                DECODE
                  |
          +-------+-------+
          |       |       |
          v       v       v
        Token   Token   Token
          1       2       3
          |       |       |
          +-------+-------+
                  |
                  v
             FINAL OUTPUT
```

### 1.3 Prefill vs decode

| Dimension        | Prefill                                             | Decode                                        |
| ---------------- | --------------------------------------------------- | --------------------------------------------- |
| Input            | Full prompt                                         | Previous token and cached state               |
| Computation      | Processes prompt sequence                           | Processes generated tokens sequentially       |
| Parallelism      | High across prompt positions in suitable operations | More constrained by autoregressive dependency |
| Main concern     | Prompt processing latency                           | Per-token latency and memory bandwidth        |
| KV cache         | Created                                             | Reused and extended                           |
| Important metric | Time to first token                                 | Time per output token                         |

The exact compute and memory bottlenecks depend on model size, hardware, sequence length, batch size, and inference implementation.

---

## 2. Transformer Attention Review

### 2.1 Self-attention

For hidden representations $`X`$:

```math
Q=XW_Q
```

```math
K=XW_K
```

```math
V=XW_V
```

Scaled dot-product attention:

```math
Attention(Q,K,V)=
softmax\left(
\frac{QK^T}{\sqrt{d_k}}+M
\right)V
```

Where:

- $`Q`$: Query matrix.
- $`K`$: Key matrix.
- $`V`$: Value matrix.
- $`d_k`$: Key dimension.
- $`M`$: Attention mask.

The mask prevents a token from attending to future tokens in a causal language model.

### 2.2 Why is attention expensive?

For a sequence of length $`L`$, standard attention score computation involves an $`L \times L`$ interaction matrix.

Its attention computation has quadratic sequence-length scaling:

```math
O(L^2d)
```

where $`d`$ is the hidden dimension, omitting architectural and implementation-specific constants.

This creates challenges for long-context inference.

### 2.3 Why cache keys and values?

During autoregressive generation, previous tokens do not change.

Without caching, the model would repeatedly recompute attention projections for previous tokens.

The KV cache stores those representations so subsequent decode steps can reuse them.

---

## 3. KV Cache Architecture

### 3.1 What is a KV cache?

The Key-Value cache stores attention key and value tensors for previously processed tokens in transformer attention layers.

For every layer, the model maintains key and value representations.

```text
                  PROMPT
                    |
                    v
                TRANSFORMER
                    |
         +----------+----------+
         |          |          |
         v          v          v
       Layer 1    Layer 2    Layer N
         |          |          |
      +--+--+    +--+--+    +--+--+
      |     |    |     |    |     |
      K     V    K     V    K     V
      |     |    |     |    |     |
      +-----+    +-----+    +-----+
         |          |          |
         +----------+----------+
                    |
                    v
                 KV CACHE
                    |
                    v
              DECODE REUSES
              PREVIOUS STATES
```

### 3.2 KV cache shape

A common conceptual layout is:

```text
[Number of Layers,
 Batch Size,
 Number of KV Heads,
 Sequence Length,
 Head Dimension]
```

Actual tensor layouts differ across frameworks and inference engines.

### 3.3 KV cache growth

For a decoder-only transformer, cache size grows with:

- Number of transformer layers.
- Batch size.
- Sequence length.
- Number of key/value heads.
- Head dimension.
- Bytes per stored element.

### 3.4 KV cache memory formula

For standard K and V storage:

```math
M_{KV}=
2 \times L \times B \times S
\times H_{KV}\times D_H\times Bytes
```

Where:

- $`L`$: Number of transformer layers.
- $`B`$: Number of active sequences.
- $`S`$: Cached sequence length.
- $`H_{KV}`$: Number of KV heads.
- $`D_H`$: Dimension per KV head.
- $`Bytes`$: Bytes per element.
- Factor 2: Key and value tensors.

### 3.5 Example calculation

Assume:

- 32 transformer layers.
- 8 KV heads.
- Head dimension = 128.
- Sequence length = 8,192.
- Batch size = 1.
- BF16 cache = 2 bytes per element.

```math
M_{KV}=
2\times32\times1\times8192
\times8\times128\times2
```

```math
M_{KV}=1,073,741,824\ bytes
```

<badge color="success">1 GiB KV cache</badge>

This estimate excludes temporary buffers, allocator overhead, model weights, and other runtime allocations.

### 3.6 Multi-Head Attention vs Multi-Query Attention

| Architecture |                        KV heads | Memory characteristics |
| ------------ | ------------------------------: | ---------------------- |
| MHA          |    Usually equal to query heads | Higher KV memory       |
| MQA          |              One shared KV head | Lower KV memory        |
| GQA          | Fewer KV heads than query heads | Intermediate memory    |

**Multi-Head Attention (MHA)** uses separate key/value heads for attention heads.

**Multi-Query Attention (MQA)** shares key/value heads across query heads.

**Grouped-Query Attention (GQA)** groups query heads around fewer key/value heads.

Reducing KV heads can substantially reduce KV cache memory.

---

## 4. KV Cache Memory Optimization

### 4.1 Why does KV cache become a bottleneck?

In long-context or high-concurrency systems, KV cache can consume substantial GPU memory.

This reduces the number of simultaneously served sequences.

The resulting problem affects:

- Maximum concurrent requests.
- Maximum context length.
- Throughput.
- Memory fragmentation.
- Scheduling efficiency.

### 4.2 Optimization techniques

| Technique                | Principle                      | Trade-off                           |
| ------------------------ | ------------------------------ | ----------------------------------- |
| GQA/MQA                  | Reduce KV head count           | Model architecture dependent        |
| KV quantization          | Store cache in lower precision | Possible numerical degradation      |
| PagedAttention           | Allocate cache in blocks       | More complex memory management      |
| Prefix caching           | Reuse shared prefix states     | Requires exact prefix compatibility |
| Sliding-window attention | Limit attention history        | Changes available context           |
| Cache eviction           | Remove selected cached state   | May lose historical context         |
| CPU offloading           | Move cache away from GPU       | Transfer latency                    |
| Context reduction        | Process fewer tokens           | May remove useful evidence          |

### 4.3 Memory budgeting

A practical inference memory budget must account for:

```math
M_{total} =
M_{weights}+
M_{KV}+
M_{activations}+
M_{workspace}+
M_{runtime}
```

Do not allocate all GPU memory to model weights. Runtime and KV cache capacity determine serving concurrency.

---

## 5. KV Cache Eviction Policies

### 5.1 What is cache eviction?

Cache eviction determines which stored state should be removed when memory is constrained.

For ordinary application caches, eviction usually removes key-value entries.

For transformer inference, removing historical KV state can affect future attention and therefore the model's output.

KV eviction is not equivalent to ordinary Redis cache eviction.

### 5.2 Common approaches

| Strategy               | Behavior                                   | Limitation                         |
| ---------------------- | ------------------------------------------ | ---------------------------------- |
| Full retention         | Keep all tokens                            | High memory use                    |
| Sliding window         | Retain recent tokens                       | Loses older context                |
| Sink-token retention   | Preserve selected initial tokens           | Not equivalent to full attention   |
| Heavy-hitter retention | Keep frequently attended tokens            | Requires tracking and policy logic |
| Layer-aware eviction   | Apply different retention by layer         | Architecture-dependent             |
| Offloading             | Move selected cache to CPU or other memory | Transfer overhead                  |

### 5.3 Sliding-window attention

A model configured for a sliding window of size $`W`$ attends only to a bounded recent context.

```text
Full sequence:
[T1 T2 T3 T4 T5 T6 T7 T8 T9 T10]

Window size = 4

Current token T10:

                 [T7 T8 T9 T10]
                  RETAINED
```

This can reduce memory growth, but the model cannot directly attend to all earlier tokens under this attention pattern.

### 5.4 Important distinction

Some inference engines manage KV blocks without evicting valid attention history.

Paged allocation is a memory-management technique, not automatically an attention eviction strategy.

---

## 6. Prefix Caching

### 6.1 What is prefix caching?

Prefix caching reuses precomputed attention state for identical or compatible prompt prefixes.

Consider multiple requests:

```text
Request A:
[System Prompt][Company Policy][Question A]

Request B:
[System Prompt][Company Policy][Question B]

Request C:
[System Prompt][Company Policy][Question C]
```

The shared prefix may be processed once and reused.

### 6.2 Prefix caching architecture

```text
                 SHARED PREFIX
                       |
                       v
                  PREFILL ONCE
                       |
                       v
                   PREFIX KV
                       |
          +------------+------------+
          |            |            |
          v            v            v
       Request A   Request B   Request C
          |            |            |
          v            v            v
       Suffix A     Suffix B     Suffix C
          |            |            |
          v            v            v
       Decode       Decode       Decode
```

### 6.3 Benefits

- Reduces repeated prefill computation.
- Improves time to first token for cache hits.
- Increases serving efficiency.
- Helps workloads with repeated system prompts.
- Benefits applications with shared long context.

### 6.4 Prefix cache compatibility

Reuse generally depends on more than similar wording.

Relevant conditions include:

- Exact token sequence.
- Compatible model weights.
- Compatible tokenizer.
- Compatible positional encoding state.
- Compatible attention configuration.
- Correct cache ownership and isolation.

The inference engine defines the exact compatibility rules.

### 6.5 Prefix caching vs response caching

| Dimension           | Prefix caching              | Response caching                         |
| ------------------- | --------------------------- | ---------------------------------------- |
| Stores              | KV state                    | Final output                             |
| Reuses              | Prompt computation          | Completed response                       |
| Requires generation | Yes, for remaining suffix   | No, on cache hit                         |
| Exact query match   | Shared prefix is sufficient | Usually requires compatible full request |
| Primary benefit     | Lower prefill cost          | Avoid repeated model execution           |

### 6.6 Security considerations

Prefix caches must not accidentally expose one tenant's private context to another.

Cache identity and reuse policy should account for:

- Tenant identity.
- Model version.
- Prompt version.
- Authorization scope.
- Data sensitivity.
- Cache lifetime.

---

## 7. Speculative Decoding

### 7.1 What is speculative decoding?

Speculative decoding accelerates autoregressive generation by using a smaller draft model to propose multiple tokens and a larger target model to verify them.

Instead of asking the target model to generate every token independently, the target verifies a group of proposed tokens.

### 7.2 Architecture

```text
                CURRENT CONTEXT
                       |
                       v
                  DRAFT MODEL
                       |
                       v
                PROPOSE TOKENS
                 T1 T2 T3 T4
                       |
                       v
                 TARGET MODEL
                       |
                       v
              VERIFY PROPOSALS
                       |
             +---------+---------+
             |                   |
             v                   v
          ACCEPTED             REJECTED
             |                   |
             v                   v
       KEEP TOKENS         CORRECT / RESAMPLE
             |                   |
             +---------+---------+
                       |
                       v
                 CONTINUE DECODE
```

### 7.3 Draft model

A smaller model predicts likely next tokens.

Advantages:

- Faster token proposals.
- Lower compute cost per proposal.
- Can generate multiple candidate tokens in one draft step.

### 7.4 Target model

The target model verifies the draft proposals.

The verification mechanism must preserve the target model's intended output distribution when exact speculative sampling is required.

A naive implementation that simply accepts every proposed token does not preserve that guarantee.

### 7.5 Acceptance rate

Acceptance rate:

```math
AcceptanceRate=
\frac{\text{Accepted draft tokens}}
{\text{Proposed draft tokens}}
```

A high acceptance rate generally improves the opportunity for speedup.

### 7.6 Expected speedup

Speedup depends on:

- Draft model latency.
- Target model latency.
- Number of draft tokens.
- Acceptance probability.
- Verification implementation.
- Hardware utilization.

There is no universal speedup ratio.

### 7.7 When is speculative decoding useful?

- Large autoregressive models.
- Workloads where the draft model is substantially faster.
- High draft-token acceptance.
- Efficient target verification.
- Serving environments where generation is the bottleneck.

It may not help when the draft model is expensive, acceptance is low, or prefill dominates total latency.

---

## 8. Continuous Batching

### 8.1 Traditional static batching

Static batching processes a fixed group of requests together.

```text
Batch:
A: 100 output tokens
B:  10 output tokens
C:  20 output tokens

All requests may remain grouped
until batch scheduling permits completion.
```

Different generation lengths create inefficient scheduling.

### 8.2 Continuous batching

Continuous batching dynamically adds new requests as other requests finish.

```text
Time 1:
[A] [B] [C]

Time 2:
[A] [B] [D]

Time 3:
[A] [D] [E]

Time 4:
[D] [E] [F]
```

This allows available execution capacity to be reused more effectively.

### 8.3 Benefits

- Better GPU utilization.
- Higher request throughput.
- Improved concurrency.
- Less wasted batch capacity.
- Better handling of variable output lengths.

### 8.4 Challenges

- Scheduling complexity.
- Memory management.
- Request fairness.
- Long-running request interference.
- KV cache capacity.
- Queueing delay.

### 8.5 Continuous batching vs static batching

| Dimension                 | Static batching    | Continuous batching                 |
| ------------------------- | ------------------ | ----------------------------------- |
| Request admission         | Fixed group        | Dynamic                             |
| Scheduling                | Simpler            | More complex                        |
| Variable sequence lengths | Less efficient     | Better utilization                  |
| Throughput                | Workload-dependent | Often better for variable workloads |
| Memory management         | Simpler            | More complex                        |

---

## 9. PagedAttention

### 9.1 What is PagedAttention?

PagedAttention is an attention-memory management approach introduced by vLLM.

It manages KV cache using fixed-size blocks rather than requiring each sequence to occupy one contiguous allocation.

Research paper:

[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)

### 9.2 Traditional KV allocation

A traditional contiguous allocation may reserve memory based on expected sequence length.

```text
GPU MEMORY

Request A:
[ A A A A A A A A ]

Request B:
[ B B B B B B B B ]

Request C:
[ C C C C C C C C ]
```

Variable sequence lengths can cause unused reserved memory and allocation inefficiency.

### 9.3 Paged allocation

PagedAttention divides KV storage into fixed-size blocks.

```text
GPU KV BLOCKS

Block 1 -> Request A
Block 2 -> Request B
Block 3 -> Request A
Block 4 -> Request C
Block 5 -> Request B
Block 6 -> Request A
```

Logical token positions are mapped to physical cache blocks through block tables.

### 9.4 Logical vs physical memory

**Logical sequence:**

```text
Token 1 -> Token 2 -> Token 3 -> Token 4 -> Token 5
```

**Physical storage:**

```text
Block 7 -> Block 2 -> Block 9
```

The logical sequence remains ordered even when its physical blocks are not contiguous.

### 9.5 Benefits

- Reduced fragmentation.
- More flexible KV allocation.
- Better memory utilization.
- Efficient sequence growth.
- Support for memory sharing in suitable implementations.

### 9.6 PagedAttention vs operating-system paging

The conceptual similarity is block-based allocation and mapping.

However, PagedAttention is a GPU KV-cache management design, not simply an implementation of virtual-memory paging for model attention.

### 9.7 PagedAttention vs prefix caching

| PagedAttention                  | Prefix caching                       |
| ------------------------------- | ------------------------------------ |
| KV memory allocation and access | Reuse of existing prefix computation |
| Manages blocks                  | Reuses compatible cached state       |
| Reduces allocation inefficiency | Reduces repeated prefill             |
| Serving-memory technique        | Computation reuse technique          |

They can work together.

---

## 10. Token Streaming

### 10.1 What is token streaming?

Token streaming sends generated output to the client incrementally rather than waiting for the entire response.

```text
LLM GENERATION

Token 1 -> Client
Token 2 -> Client
Token 3 -> Client
Token 4 -> Client
Token 5 -> Client

Client displays output incrementally.
```

### 10.2 Benefits

- Better perceived responsiveness.
- Lower time to visible output.
- Suitable for conversational interfaces.
- Supports progressive user feedback.

### 10.3 Streaming architecture

```text
USER
  |
  v
API SERVER
  |
  v
LLM INFERENCE ENGINE
  |
  v
TOKEN GENERATION
  |
  v
STREAMING TRANSPORT
  |
  v
CLIENT
  |
  v
INCREMENTAL UI UPDATE
```

### 10.4 Common transport mechanisms

| Mechanism             | Characteristics                           |
| --------------------- | ----------------------------------------- |
| Server-Sent Events    | One-way server-to-client stream over HTTP |
| WebSockets            | Bidirectional communication               |
| HTTP chunked transfer | Incremental HTTP response body            |
| gRPC streaming        | Structured streaming between services     |

### 10.5 Example: Server-Sent Events

```python
import asyncio
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()


async def token_stream():
    tokens = ["RAG", " improves", " grounded", " responses."]

    for token in tokens:
        yield f"data: {token}\n\n"
        await asyncio.sleep(0.05)


@app.get("/generate/stream")
async def generate_stream():
    return StreamingResponse(
        token_stream(),
        media_type="text/event-stream"
    )
```

This example demonstrates transport only. A production endpoint should connect to an actual inference stream and handle cancellation, errors, heartbeats, and disconnects.

### 10.6 Streaming considerations

- Detect client disconnects.
- Cancel upstream generation when appropriate.
- Handle incomplete streams.
- Avoid buffering the entire response.
- Apply backpressure.
- Protect sensitive output.
- Ensure proper event framing.
- Support request cancellation.

---

## 11. TTFT and TPOT

### 11.1 Time to First Token (TTFT)

TTFT measures the time from request initiation until the first generated token becomes available.

```math
TTFT =
T_{first\ token}-T_{request\ start}
```

It includes relevant request processing and model prefill time, depending on where measurement starts and ends.

### 11.2 Time Per Output Token (TPOT)

TPOT measures average time per generated output token after the first token.

A simplified formula:

```math
TPOT=
\frac{T_{last\ token}-T_{first\ token}}
{N_{output}-1}
```

for $`N_{output}>1`$.

### 11.3 Inter-token latency

Inter-token latency measures the time gap between consecutive generated tokens.

Averages can hide irregular streaming delays, so percentile measurements are useful.

### 11.4 Important metrics

| Metric               | Measures                         | Main concern                   |
| -------------------- | -------------------------------- | ------------------------------ |
| TTFT                 | First-token delay                | Prompt processing and queueing |
| TPOT                 | Average decode time              | Decode efficiency              |
| Inter-token latency  | Token spacing                    | Streaming smoothness           |
| End-to-end latency   | Total request time               | User experience                |
| Throughput           | Requests or tokens per unit time | Capacity                       |
| Queue time           | Waiting before execution         | Scheduling                     |
| GPU utilization      | Accelerator activity             | Hardware efficiency            |
| KV cache utilization | Cache capacity usage             | Concurrency                    |

### 11.5 Example

A request produces 100 tokens.

- First token arrives at 500 ms.
- Last token arrives at 2,480 ms.

```math
TPOT=\frac{2480-500}{99}
=20\ ms
```

Approximate generation rate:

```math
TokensPerSecond=\frac{1000}{20}=50
```

This uses average inter-token time and is not a substitute for measured end-to-end throughput.

---

## 12. Quantization

### 12.1 What is quantization?

Quantization represents model weights or activations using lower-precision numerical formats.

The goal is to reduce memory consumption and potentially improve inference performance.

### 12.2 Common numerical formats

| Format | Approximate storage per element |
| ------ | ------------------------------: |
| FP32   |                         4 bytes |
| FP16   |                         2 bytes |
| BF16   |                         2 bytes |
| INT8   |                          1 byte |
| INT4   |                       0.5 bytes |

Actual storage may include scales, zero points, packing, alignment, and metadata.

### 12.3 Quantization targets

Quantization can apply to:

- Model weights.
- Activations.
- KV cache.
- Intermediate representations.

Different implementations support different combinations.

### 12.4 Weight quantization

Reduces model weight storage.

For a model with $`P`$ parameters:

```math
Memory \approx P \times BytesPerParameter
```

For 7 billion parameters:

FP16:

```math
7\times10^9\times2
=14\ GB
```

INT4 idealized payload:

```math
7\times10^9\times0.5
=3.5\ GB
```

These are decimal GB estimates and exclude quantization metadata, runtime memory, and KV cache.

### 12.5 Quantization methods

| Method               | General approach                                                 |
| -------------------- | ---------------------------------------------------------------- |
| PTQ                  | Post-training quantization                                       |
| QAT                  | Quantization-aware training                                      |
| GPTQ                 | Post-training weight quantization                                |
| AWQ                  | Activation-aware weight quantization                             |
| SmoothQuant          | Smooth activation/weight outlier handling                        |
| Dynamic quantization | Select or compute precision dynamically for supported operations |

### 12.6 Quantization trade-offs

| Benefit                      | Risk                        |
| ---------------------------- | --------------------------- |
| Lower memory                 | Accuracy degradation        |
| Larger serving capacity      | Kernel compatibility issues |
| Reduced bandwidth demand     | Numerical instability       |
| Potentially faster inference | Hardware-dependent speedup  |
| Lower deployment cost        | Calibration requirements    |

Always benchmark the actual model and workload.

---

## 13. Context-Window Optimization

### 13.1 Why does context length matter?

A RAG prompt can contain:

- System instructions.
- Conversation history.
- Current query.
- Retrieved chunks.
- Tool outputs.
- Structured metadata.

Longer context can increase:

- Prefill computation.
- KV cache memory.
- First-token latency.
- Input token cost.
- Attention complexity.

### 13.2 Context budget

Define:

```math
B_{context}=
B_{system}+
B_{history}+
B_{query}+
B_{retrieval}+
B_{tools}
```

The total must remain within the model's usable context capacity, leaving room for generated output and any required runtime tokens.

### 13.3 Context optimization strategies

1. Remove irrelevant conversation history.
2. Retrieve fewer but more relevant chunks.
3. Deduplicate repeated evidence.
4. Compress retrieved content.
5. Use parent-child retrieval.
6. Summarize older conversation history.
7. Keep stable system prompts reusable.
8. Apply token-aware context packing.
9. Avoid repeating document metadata.
10. Preserve citations and critical qualifiers.

### 13.4 Context packing

Suppose:

- Model context budget = 16,000 tokens.
- System prompt = 1,000 tokens.
- History = 2,000 tokens.
- User query = 200 tokens.
- Reserved output = 2,000 tokens.

Available retrieval budget:

```math
16000-1000-2000-200-2000
=10800
```

The retrieval context should not exceed 10,800 tokens under these assumptions.

### 13.5 Long context vs retrieval

| Long context                          | Retrieval optimization            |
| ------------------------------------- | --------------------------------- |
| Supplies more content                 | Selects relevant content          |
| May increase prefill cost             | Can reduce prompt size            |
| Can preserve broader document context | Depends on retrieval coverage     |
| Useful for cohesive long documents    | Useful for large external corpora |

Long context and retrieval are complementary, not mutually exclusive.

---

## 14. RAG-Specific Inference Optimization

### 14.1 Separate model workloads

A production RAG application may use several model tasks:

```text
                RAG REQUEST
                    |
          +---------+---------+
          |         |         |
          v         v         v
      EMBEDDING  RERANKER    LLM
          |         |         |
          v         v         v
       Retrieval  Ranking  Generation
```

These workloads have different latency, memory, and batching requirements.

### 14.2 Model routing

Use a model router to select an appropriate model based on:

- Query complexity.
- Task type.
- Context length.
- Latency target.
- Cost budget.
- Quality requirements.
- Data sensitivity.

### 14.3 Prompt-prefix reuse

Stable instructions and common context can benefit from prefix caching when supported.

Avoid placing rapidly changing request data before large reusable prefixes.

### 14.4 Streaming and cancellation

If a user disconnects or cancels:

- Stop unnecessary downstream generation.
- Release sequence state when safe.
- Remove request-specific resources.
- Record cancellation metrics.

### 14.5 Inference observability

Record:

- Input tokens.
- Output tokens.
- TTFT.
- TPOT.
- Queue time.
- Prefill time.
- Decode time.
- KV cache utilization.
- Batch size.
- Model version.
- Cache-hit rate.
- Cancellation rate.
- Provider errors.

Avoid logging sensitive prompt contents by default.

---

## 15. Python: KV Cache Memory Calculator

```python
def calculate_kv_cache_memory(
    layers: int,
    batch_size: int,
    sequence_length: int,
    kv_heads: int,
    head_dimension: int,
    bytes_per_element: int = 2,
) -> int:

    if min(
        layers,
        batch_size,
        sequence_length,
        kv_heads,
        head_dimension,
        bytes_per_element
    ) <= 0:
        raise ValueError("All dimensions must be positive")

    return (
        2
        * layers
        * batch_size
        * sequence_length
        * kv_heads
        * head_dimension
        * bytes_per_element
    )


memory = calculate_kv_cache_memory(
    layers=32,
    batch_size=4,
    sequence_length=8192,
    kv_heads=8,
    head_dimension=128,
    bytes_per_element=2,
)

print(f"KV cache: {memory / (1024 ** 3):.2f} GiB")
```

---

## 16. Python: TTFT and TPOT Calculator

```python
def calculate_inference_metrics(
    request_start_ms: float,
    token_timestamps_ms: list[float]
) -> dict:

    if not token_timestamps_ms:
        raise ValueError("At least one token timestamp is required")

    if any(
        current < previous
        for previous, current in zip(
            token_timestamps_ms,
            token_timestamps_ms[1:]
        )
    ):
        raise ValueError("Token timestamps must be ordered")

    ttft = token_timestamps_ms[0] - request_start_ms

    if len(token_timestamps_ms) > 1:
        tpot = (
            token_timestamps_ms[-1]
            - token_timestamps_ms[0]
        ) / (len(token_timestamps_ms) - 1)
    else:
        tpot = None

    return {
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "output_tokens": len(token_timestamps_ms)
    }
```

---

## 17. Production Inference Architecture

```text
                    CLIENT
                       |
                       v
                  API GATEWAY
                       |
                       v
                 REQUEST VALIDATION
                       |
                       v
                   MODEL ROUTER
                       |
              +--------+--------+
              |                 |
              v                 v
         PREFIX CACHE       REQUEST QUEUE
              |                 |
              +--------+--------+
                       |
                       v
                INFERENCE SCHEDULER
                       |
                       v
                CONTINUOUS BATCHING
                       |
                       v
                KV CACHE MANAGER
                       |
                       v
                  GPU WORKERS
                       |
                       v
                TOKEN GENERATION
                       |
                       v
                STREAMING GATEWAY
                       |
                       v
                     CLIENT
```

### Infrastructure responsibilities

| Component         | Responsibility                    |
| ----------------- | --------------------------------- |
| API gateway       | Authentication and request limits |
| Model router      | Model selection                   |
| Request queue     | Admission control                 |
| Prefix cache      | Reusable prompt state             |
| Scheduler         | Request scheduling                |
| KV manager        | Cache allocation and lifecycle    |
| GPU workers       | Model execution                   |
| Streaming gateway | Incremental token delivery        |
| Metrics service   | Performance observability         |

---

## 18. Common Inference Bottlenecks

| Symptom                         | Likely bottleneck                   | Investigation                  |
| ------------------------------- | ----------------------------------- | ------------------------------ |
| High TTFT                       | Large prompt or queue delay         | Measure prefill and queue time |
| High TPOT                       | Decode bottleneck                   | Measure token intervals        |
| GPU OOM                         | Model weights or KV cache           | Inspect memory allocation      |
| Low throughput                  | Poor scheduling or underutilization | Inspect batch behavior         |
| High cache misses               | Prefix inconsistency                | Inspect cache keys             |
| Long queue time                 | Admission overload                  | Inspect queue depth            |
| Unstable latency                | Variable workload or contention     | Compare percentiles            |
| Slow long-context requests      | Prefill and attention cost          | Benchmark prompt length        |
| Quantized model performs poorly | Precision loss or bad kernels       | Compare quality and runtime    |
| Frequent cancellation           | User behavior or slow generation    | Inspect request lifecycle      |

---

## 19. Advanced Interview Questions

**Q1. Why is KV caching necessary?**

It avoids repeatedly calculating key and value representations for previously processed tokens during autoregressive decoding.

**Q2. Why does KV cache memory grow with sequence length?**

Each additional cached token contributes key and value tensors for every relevant transformer layer and KV head.

**Q3. What is the difference between prefill and decode?**

Prefill processes the input prompt. Decode generates output tokens while reusing cached attention state.

**Q4. Why can a long prompt increase TTFT?**

The model must process more input tokens during prefill before it can produce the first output token.

**Q5. Why is MQA memory-efficient?**

It shares key/value heads across query heads, reducing the number of KV representations stored.

**Q6. What is the difference between prefix caching and KV caching?**

KV caching stores attention state for processed tokens. Prefix caching reuses compatible KV state from a shared prompt prefix across requests.

**Q7. How does speculative decoding work?**

A draft model proposes tokens and a target model verifies them, allowing multiple candidate tokens to be evaluated efficiently.

**Q8. Does speculative decoding always improve latency?**

No. It depends on draft speed, acceptance rate, verification overhead, and workload characteristics.

**Q9. Why does continuous batching improve throughput?**

It dynamically replaces completed requests with new requests, improving accelerator utilization under variable generation lengths.

**Q10. What problem does PagedAttention solve?**

It manages KV cache memory in blocks, improving allocation flexibility and reducing fragmentation.

**Q11. Is PagedAttention a KV eviction algorithm?**

No. It is primarily a KV memory allocation and access technique.

**Q12. What is the difference between TTFT and TPOT?**

TTFT measures delay until the first token. TPOT measures average time between generated output tokens after generation starts.

**Q13. What is quantization?**

It reduces numerical precision used for model weights, activations, or KV cache to reduce memory and potentially improve performance.

**Q14. Does INT4 always make inference faster than FP16?**

No. Performance depends on hardware support, kernel efficiency, model architecture, and workload.

**Q15. Why is context optimization important for RAG?**

It reduces prefill cost, KV memory consumption, and input-token cost while keeping relevant evidence.

**Q16. How would you improve throughput without increasing GPU count?**

Investigate continuous batching, prefix caching, memory-efficient KV allocation, suitable quantization, model scheduling, and request-length management.

**Q17. How would you reduce TTFT?**

Reduce queueing and prompt-processing time, use compatible prefix caching, optimize prefill, and avoid unnecessary context.

**Q18. How would you reduce TPOT?**

Optimize decode kernels, batch scheduling, KV access, model precision, and memory bandwidth utilization.

**Q19. How do GQA and PagedAttention differ?**

GQA changes model attention architecture to reduce KV head count. PagedAttention manages KV cache memory allocation.

**Q20. What is the most important metric for interactive generation?**

There is no single universal metric. TTFT, TPOT, inter-token latency, end-to-end latency, and quality should be considered together.

---

## 20. Practical Assignments

### Assignment 1 — KV cache memory

- Calculate memory for MHA.
- Calculate memory for GQA.
- Compare BF16 and INT8 cache storage.
- Estimate memory at different sequence lengths.
- Estimate concurrency under a GPU memory budget.

### Assignment 2 — Streaming API

Build a FastAPI endpoint that:

- Streams output incrementally.
- Handles client disconnects.
- Cancels generation.
- Reports token timing.
- Handles upstream errors.

### Assignment 3 — Inference benchmarking

Benchmark multiple configurations:

- FP16.
- BF16.
- INT8.
- INT4.
- Different batch sizes.
- Different prompt lengths.
- Different output lengths.

Measure TTFT, TPOT, throughput, GPU memory, and answer quality.

### Assignment 4 — Prefix caching

- Create repeated system prefixes.
- Benchmark prefill without caching.
- Benchmark prefill with caching.
- Verify cache compatibility.
- Test tenant isolation.
- Measure hit rate.

### Assignment 5 — Continuous batching

Compare:

- Static batching.
- Dynamic request scheduling.
- Continuous batching.

Measure throughput, queue delay, and p95 latency.

### Assignment 6 — Speculative decoding

- Compare target-only generation.
- Add a smaller draft model.
- Measure draft acceptance rate.
- Measure end-to-end generation speed.
- Verify output-distribution correctness for the selected speculative decoding method.

---

## 21. Completion Checklist

### Architecture

- [ ] Transformer attention.
- [ ] Prefill.
- [ ] Decode.
- [ ] Autoregressive generation.

### KV cache

- [ ] KV cache architecture.
- [ ] Memory formula.
- [ ] MHA.
- [ ] MQA.
- [ ] GQA.
- [ ] Cache eviction.
- [ ] Sliding-window attention.
- [ ] Prefix caching.

### Inference optimization

- [ ] Speculative decoding.
- [ ] Draft and target models.
- [ ] Continuous batching.
- [ ] PagedAttention.
- [ ] Token streaming.
- [ ] Quantization.
- [ ] Context-window optimization.

### Performance

- [ ] TTFT.
- [ ] TPOT.
- [ ] Inter-token latency.
- [ ] Throughput.
- [ ] Queue time.
- [ ] GPU memory.
- [ ] KV utilization.

### Production

- [ ] Request scheduling.
- [ ] Model routing.
- [ ] Streaming cancellation.
- [ ] Cache isolation.
- [ ] Observability.
- [ ] Load testing.
- [ ] Cost optimization.

---

## 22. References

### Research papers

1. [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
2. [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
3. [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
4. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
5. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
6. [FlashAttention-2](https://arxiv.org/abs/2307.08691)
7. [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)
8. [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)

### Engineering documentation

- [vLLM Documentation](https://docs.vllm.ai/)
- [Hugging Face Text Generation Inference](https://huggingface.co/docs/text-generation-inference/)
- [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/)
- [SGLang Documentation](https://docs.sglang.ai/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [NVIDIA CUDA Documentation](https://docs.nvidia.com/cuda/)

---

## Final Engineering Principle

LLM inference optimization is a systems-engineering problem.

Model weights, KV cache, memory allocation, scheduling, prefill, decode, network streaming, and workload distribution must be optimized together.

A production inference engineer should be able to calculate memory requirements, benchmark latency, explain scheduling behavior, identify bottlenecks, and justify every optimization using measured quality and performance results.
