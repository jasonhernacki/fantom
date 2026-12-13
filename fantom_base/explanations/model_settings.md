# Model Settings

The model architecture consists of 3 main parts 
 - Inputs
 - Backbone
 - Output reperesentation

 A given sections hidden dimension is driven by d_model unless specified in the dictionary. 
 # Input 
 ---
 
How fantom converts the raw input into an embedding for the backbone/decoder to see. Static features and Dynamic are each given their own independent layer and are combined functional of backbones "context" (see backbone).
While the results are identical "folding" is used to optimize compute and memory, resulting in significant speed ups across all input types depending on input data representation.
Note: folding only occurs on categoricals that follow the rule vocab_size < n_rows.

Input modules often come direct from research papers descriptions, this should be used as a starting point to see what complexity is needed and fantom.model.inputs should then be further refined on your data. Ex. Is Concatenates projection of numerics really sufficient for your data? Or is it restricting.
### Summed 
---

Similar to BERT's input representation, Sum all the embeddings together.

$h = \mathrm{LN}\Big((\sum_{f=1}^{n\_cat\_feats} e_f ) + W_n x + b_n\Big)$ 

Where: 
 - LN = Layer Norm
 - $e_f$ is categorical feature f's embedding vector
 - $x$ is the matrix of numeric features

Folding: 
 - Off: look up every categoricals embeddings and stack them $[batch\_size*sequence\_len, n\_cats, d\_model]$ or $[batch\_size, n\_cats, d\_model]$ for statics, then sum across the cats
 - On: create $P = [\sum_{f=1}^{n\_cat\_feats} Vocab\_size_f, d\_model]$ by concatenating the tables with an indexer, then look up by index and sum

### Concatenate 
---

Everything concatenated and then fed into a set of linear layers

GELU is chosen as a commonly used choice for transformer style models for smoother convergence and non-stuck neurons.

Inspired by Treasre's input. 

$z = [e_1;\ \dots;\ e_k;\ W_n x + b_n,], \qquad h_1 = \mathrm{GELU}(W_1 z + b_1), \qquad h = (\mathrm{GELU}\circ\mathrm{Linear})^{L-1}(h_1)$

Folding: 
While the equation above holds the code solves it differently, the weight matrix is broken into chunks for each separate input. Folded columns calculate their matrix multiplaction by doing the vocab @ W trick then looking up the associated values while the Non-Folded columns simply concatenate together and matrix multiply by their associated W chunks.

### TODO  DCN-V2 style
---
A different way of handling interactions. giving each input value access to interaction with 
$\text{DCN-V2 cross:}\quad x_{l+1} = x_0 \odot (W x_l + b) + x_l$

### Selection_sum
---
A cheaper version of tft below, same structure but cheaper parts. A context vector of static information and the $e_f$ are used to calculate a softmax $v$ applied to a projected $\tilde e$.

$e_f =$ embedding or linear projection of numeric col one for each feature to create $z = [e_1;\ \dots;\ e_{\text {n\_feats}}]$

$v = \mathrm{Softmax}(s), \qquad s = \begin{cases} W_2 z + W_3c + b_2  & \text{scorer = linear} \\ W_1\,\mathrm{GELU}(W_2 z + W_3c + b_2) + b_1 & \text{scorer = mlp} \\ \Big[\dfrac{(K_f e_f) \cdot (W_3c + b_3)}{\sqrt{d\_score}}\Big]_{f=1}^{n\_feats} & \text{scorer = query} \end{cases}$

$\tilde e_f = e_f + W_{5,f}\,\mathrm{GELU}(W_{4,f}\,e_f + b_{4,f}) + b_{5,f}$

$h = \mathrm{LayerNorm}\Big(\sum_{f=1}^{n\_feats} v_f\, \tilde e_f\Big)$. With transform = None, $\tilde e_f = e_f$ and $h$ is a learned weighted sum of the field vectors.

out_layer on: $h \leftarrow \mathrm{GELU}(W_o h + b_o)$.


### tft (Temporal Fusion)
---
Inspired from Googles Temporal Fusion Transformer. Same steps as selection_sum but leverages 3 Gated Residual Networks (GRN) instead ($\text{GRN}_c, \text{GRN}_v, \text{GRN}_f$). Non-linear and gated, passthrough to ignore context as desired, static features injected into the selection weights. 

GRN, the building block ($e$ = input, $c$ = optional context):

$\eta_2 = \mathrm{ELU}(W_2 e + W_3 c + b_2), \qquad \eta_1 = W_1 \eta_2 + b_1, \qquad \mathrm{GRN}(a, c) = \mathrm{LN}\Big(\mathrm{skip}(a) + \sigma(W_4 \eta_1) \odot (W_5 \eta_1)\Big)$


Cats get their embeddings but Numerics are projected with their own individual [1, d_model] matrices. As compared to the classic result where all numerics are combined into one [1, d_model].

First, $\tilde{c} = \mathrm{GRN}_{c}(c), \qquad v = \mathrm{Softmax}\Big(\mathrm{GRN}_v\big([e_1;\ \dots;\ e_k],\ \tilde{c}\big)\Big), \qquad \tilde{e}_f = \mathrm{GRN}_f(e_f)$

Then, $h = \sum_{f=1}^{n\_feats} v_f\, \tilde{e}_f$

Where:
 - skip is the identity when input and output sizes match, else a linear layer
 - $c$ is the static encoder; the static tft module gets no context

Folding:
 - $\mathrm{GRN}_v$'s first layer ($W_2$) and its skip are applied to each table once and looked up, in one pass
 - categorical $\mathrm{GRN}_f$ run on table rows and are summed by one weighted lookup (embedding_bag)
 - with dropout > 0 the field GRNs are not folded during training, so each row keeps its own dropout mask

### Input Modules Runtime
---

Train step = forward + backward on 64 x 512 rows (RTX 5070 Ti, bf16, $d$ = 256, 14 categoricals + 2 numericals). The backbone takes 16.7 ms on the same batch

| module | train step | peak memory | 1 online row |
|---|---|---|---|
| `summed` | 2.3 ms | 0.23 GB | 0.24 ms |
| `concatenated` | 4.0 ms | 0.30 GB | 0.37 ms |
| `selection_sum` (mlp scorer, mlp transform) | 12 ms | 0.39 GB | 1.1 ms |
| `selection_sum` (transform=None) | 5.0 ms | 0.26 GB | 0.78 ms |
| `tft` d_hidden=64 | 17 ms | 0.91 GB | 1.3 ms |
| `tft` d_hidden=256 | 23 ms | 1.1 GB | 1.3 ms |



# Backbone
The recurrent model that encodes the sequene of transactions. Right now an attention based architecture leveraging an n_layer causal (masked) decoder with layernorm and ffn at each layer. With no positional encoding. 

Queries, keys and values, each $[seq\_len, d\_model]$ per sequence:

$Q = W_q\,\mathrm{LN}(x) + b_q, \qquad K = W_k\,\mathrm{LN}(x) + b_k, \qquad V = W_v\,\mathrm{LN}(x) + b_v$

Split by columns into heads, each $[seq\_len, head\_dim]$:

$Q = [Q_1;\ \dots;\ Q_{n\_heads}], \qquad K = [K_1;\ \dots;\ K_{n\_heads}], \qquad V = [V_1;\ \dots;\ V_{n\_heads}]$

Each head attends on its own slice:

$A_j = \mathrm{Softmax}\Big(\dfrac{Q_j K_j^\top}{\sqrt{head\_dim}} + M\Big)\, V_j$

The heads are joined back to $d\_model$ columns, mixed, and added to the stream:

$x \leftarrow x + W_o\,[A_1;\ \dots;\ A_{n\_heads}] + b_o$

**Feed forward**

$x \leftarrow x + W_2\,\mathrm{ReLU}\big(W_1\,\mathrm{LN}(x) + b_1\big) + b_2$

### Context
---
Defines how we handle static feature information in the backbone. with three main options for injection. None, at the start and all through. 

- None: 

  your classic backbone, static features are not used unless expanded out and included in the dynamic features. Some context information can still be injected via the input methods ex. tft's importance
- Token: 

  the first "token" to the backbone is the static feature's embedding itself. 
- Enrich: 

  before the first block for each txn, the state $h_t$ is mixed with the static information
  
   $h_t \leftarrow \mathrm{GRN}_1(h_t,\ \mathrm{GRN}_{0}(c))$, See tft above for GRN definition

# Output Module
Turns the backbone's final state $s_t$ (where the router sits) into a prediction for each target. Every target gets its own head. What a head outputs is fixed by the target's loss kind, `output_module` only picks the function in between.

- Categorical/InfoNCE: Linear projection to the embeddings dimension

- Numerical (gaussian): $(\mu, \log\sigma)$ of the log value, trained by the Gaussian NLL, $\log\sigma$ clamped to $[\log\Delta - \tfrac12\log 2\pi$, $\log(2\sigma_{\text{train}})]$

### mlp
---
Adds a residual MLP per target in before its Linear.

$\tilde s = s_t + W_2\,\mathrm{GELU}(W_1 s_t + b_1) + b_2, \qquad \text{out} = W \tilde s + b$



 ### TODO's and Notes

- embedding representation/size may need reworking depending on the sizes of your highest cardinality features. As hashing or embedding size minimization strategies are not currently added.
- TFT/Selected sum code has not been thoroughly validated (although parts have been removed)
- TODO dcn-v2 implementation





