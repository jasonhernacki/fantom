# Loss Settings

Defines what loss will be leveraged by the model

Options include
- Primary: the main focus, can get its own defined weighting and conflict resolution strategies for gradient updates
- Next transaction: predict the next transactions feature value(s)
- Signals: predict same transaction post features like auth codes
- Velocity: predict future txn count and sum amounts for specified windows
- Mix: predict a features discrete distribution calculated across a future number of transactions (as opposed to just the binary next)
- Latent: predict either the next or a set of future transaction embeddings

Loss functions are deliberately chosen to be measurable in nats (information/uncertainty) for cross comparison and learning tracking. (with fixed gaussain as an exception)
Numerics: Gaussian
Categoricals: Softmax or InfoNCE
Velocity: Softmax
Mix: Softmax
Latent: InfoNCE

# Loss Kind
---
## Base
---
Base defines a loss class

Values:
- view: desides what is scores on "current" | "next" | "grid" (the [B, L - 1] next-step grid)
- value_dtype, batch_builder the datatype of infed data or function that generates the input data
- performance_name string name of the metrics report_stats/add_batch_sums calcs

Functions
- build_head: calls the model.heads to instantiate its loss head
- loss: calculates the loss for inputed data
- reference_global: general entropy of base learner across the whole data in nats
- reference: how the the base learner would perform on the current data in nats
- init_head: initializes the heads output layer to the reference for a clean starting point if desired
- add_batch_sums: calculates running sum loss and reference for across batch calcs
- report_stats: simply reports back the running sum stats
- loss_ratio: gives the specific stat calc for loss/reference, 0 is perfect for most cases, 1 is as good as reference for categorical learners

### Information
Information is what the router, alarms and evaluation use to track how a loss is learning. It's the reference information.

- Nats: $-\log p(y)$ where p represents the probability is nats, a measurement of "surprise" or uncertainty/information. It tells us how many exponentials are necessary to represent a give probability. For categoricals: a probability of 1 has 0 nats $e^{-0}$, no surprise. 1 nat is $e^{-1} =  0.37$, 5 nats is $0.0067$. 

- Entropy: $\mathbb{E}[-\log p(y)] = -\sum_v p_v \log p_v = -\int p(y)\log p(y)\,dy$ your expected "surprise". 

- Reference $R_i$: $-\log p_{\text{ref}}(y_i)$ nats under a baseline model (ex. guessing the mean/mode everytime)

- reference_global $\bar R$: Global across train nothing learned baseline in nats. 

- Gain: $\text{gain} = \tfrac1N\textstyle\sum_i (R_i - L_i)$, given we're working in nats, we can calculate the average gain in nats. Or the amount of nats explained by the model compared to a fair starting baseline


## Gaussian Loss
 ---
Continuos variables/distributions pose a new challenge, without a scale density functions do not have an upper bound and nats can go negative, to help interpretability we implement a resolution $\Delta$ and reference calculation that can bound the nats to 0 as best case while retaining interpretability through classic SSR/SST $R^2$ for the static case.

To set the stage, classic Gaussian loss would be:

one row: $L_i = \log \sigma_i + \dfrac{(y_i - \mu_i)^2}{2 \sigma_i^2} + \tfrac12 \log 2\pi$ your classic negative log likelihood

batch: $L = \dfrac{1}{N} \sum_{i=1}^{N} L_i$

### Information
- $R_i$: $\tfrac12\Big(\tfrac{y_i-\mu}{\sigma}\Big)^2 + \log \sigma + \tfrac12\log 2\pi$ where $\mu$ and $\sigma$ are calculated from the global train data.
- $\bar R $: $\log\sigma_{\text{train}} +\tfrac12\log(2\pi e)$

From this 2 versions are implemented:
### Static $\sigma$ (Default):
The constants are removed leaving $L_i = \tfrac12\Big(\frac{y_i - \mu_i}{\sigma_{\text{train}}}\Big)^2$, with reference calc simply replacing $\mu_{\text{i}}$ with $\mu_{\text{train}}$. Globally the numerator and denominator cancel out, leaving $\bar R = \tfrac12$ 

We can then see L/R gives us $1 - R^2$, $R - L = \tfrac12R^2$, where $R^2$ is SSR/SST (SST based on the train mean)

### Dynamic $\sigma$:

To be able to get comparable units (nats) to other losses, the goal here is to define a probability to a given continuous value, this can be done by defining probability as $P = \Phi_{\mu,\sigma}(y+\Delta/2) - \Phi_{\mu,\sigma}(y-\Delta/2)$. Where the first order taylor expansion (second order accurate) of this yields the $L_i$ you see below. 

$\Delta$ is set manually and defines the smallest possible $\sigma = \Delta/\sqrt{2\pi}$ that can be learned, it defines the width that is an exact hit. For a logged variable $\Delta = 0.1$ means within ±5% of the raw value, otherwise that 0.1 would mean within 5 cents for amount. This gives us access so a range (ie probability) instead of a density function. 

$$L_i = -\log\big(p(y_i)\,\Delta\big) = \tfrac12\log 2\pi + \log\sigma_i + \frac{(y_i-\mu_i)^2}{2\sigma_i^2} - \log\Delta$$
$$R_i = \tfrac12\log 2\pi + \log\sigma_{\text{train}} + \frac{(y_i - \mu_{\text{train}})^2}{2\,\sigma_{\text{train}}^2} - \log\Delta$$
$$\bar R = \tfrac12\log(2\pi e) + \log\sigma_{\text{train}} - \log\Delta = 1.419 + \log\frac{\sigma_{\text{train}}}{\Delta}$$


A numerical (ex. `amount`, `time_delta_sec`, already log1p), the negative log likelihood under a predicted normal, where the model predicts the mean and std. std is clipped to $\log\sigma = [\log\Delta - \tfrac12\log 2\pi, \log(2\sigma_{\text{train}})]$ gives us a lower bound of 0 nats. Note gain is agnostic to delta.

Mind you all this complexity simply attempts to get gaussian loss on the same scale as the other losses, for the sake of learning this simply creates a synthetic lower bound on $\sigma$. 


## Softmax Loss
 ---
A categorical with a vocab of at most `high_card_threshold` values. The classic softmax cross entropy.

one row: $L_i = -\log \dfrac{e^{q_i \cdot e_v}}{\sum_{v \in \text{vocab}} e^{q_i \cdot e_v}}$ where $s_{i,v} = q_i \cdot e_v$

batch: $L = \dfrac{1}{N} \sum_{i=1}^{N} L_i$

### Information
- $R_i$: $-\log \pi_{y_i}$ where $\pi_v = \dfrac{n_v + 1/2}{N + V/2}$ frequency in the train data along with a smoother. The 1/2 keeps a value never seen in train from costing infinite nats.
- $\bar R $: $-\sum_v \pi_v \log \pi_v$, the entropy of $\pi$

## InfoNCE Loss
 ---
Too many to score means we play the negative sampling game. Same equation as softmax except instead of the full vocab we use a sample of candidates.

- $\sum_{v \in \text{vocab}} e^{q_i \cdot e_v}$ Then becomes summed across num_negatives + every other valid cards next value for this categorical in this batch assuming its scorable. 

### Information
- $R_i$: $-\log \frac{\pi_{y_i} / q_{y_i}}{\sum_{c \in C_i} \pi_c / q_c}$ the reference is asking how frequently does this category appear compared to how frequently it will appear in the negative set ($\pi_c / q_c$). $\pi_c$ is the overall frueqency where $q_c$ is the likelihood the merchant appears in the candidates list. 

    $q_c = \dfrac{n_{\text{valid}}\, \pi_c + n_{\text{neg}} / V}{n_{\text{valid}} + n_{\text{neg}}}$. Here $n_{\text{valid}}\, \pi_c$ is the expected count of merchant c in the batch, $n_{\text{neg}} / V$ is the expected count in the uniform sampled negatives, all divided by the total count.

- $\bar R$: $R$ averaged over the first `reference_batches` train batches.

## Velocity Projection
---
For a set of horizons (future time windows) take the count (log2 binned) or amount (log1p then [min, max (of trainingset)] uniform binned) and for each horizon do a softmax prediction on which bin (where 0 gets its own bin). Amount leverages a smooth hl-gaussian to weight similar bins rather than an all or nothing. Then all horizons are combined into on big loss. 

It's the same as softmax with a few slight tweaks
- The loss mean is aggregated from all horizons
- There's no embedding lookup and update, its just model output to correct value

Note: any horizons that go out of time window are ignored

### Information
- $R_{i,h}$: $-\sum_b y_{i,h,b} \log \pi_{h,b}$
    - $b$ is the bin
    - $\pi_h$ is the train bin frequencies of horizon $h$
    - $y$ is the row's label (one bin for count, the hl-gaussian for amount)
- $\bar R $: $-\dfrac{1}{H} \sum_{h} \sum_{b} \pi_{h,b} \log \pi_{h,b}$, the entropy of $\pi_h$ averaged over the $H$ horizons




 ## Future Mix
 For a specified time window range, this loss is designed to learn the distribution across a categorical features future for any time range within that window. Velocity Projection's solution works well when only predicting a single value or small set of bins however for a large vocab like this case the solutions turns to sampling horizons. 

 Each value in a batch gets its own rng sampled future timewindow (chosen on a log scale). and passes the loss the sampled $T$ timewindow and the generated discrete distribution to be predicted for that value. 
 
 Future Mix takes the model output, keeps the classic prediction heads output, but also jointly builds N_FOURIER * 2 (1 for sin, 1 for cos) fourier features for a cheaper way to learn non-linear patterns. 

horizon $ = [min, max] = [60 * 60,  (60 * 60) * 24 * 30]$ anywhere from 1 hour to 30 days.

Take, $t_i \in T, a \in 1, ..., \text{N\_FOURIER}$ as the sampled timewindow then:

out $=W_0x + b_0 + W_1[sin(a\pi\frac{\log t_i - \log(min)}{(\log(max) - \log(min))}) \mid cos(a\pi\frac{\log t_i - \log(min)}{(\log(max) - \log(min))})]$ Where $W_1$ is initialized at 0. 

Allowing the model to include fourier features in its prediction as desired by the gradient. 

### Information
- $R_i$: $-\sum_v y_{i,v} \log \pi_v$
    - $y_i$ is the row's future distribution
    - $\pi$ is the feature's train frequencies (same as softmax)
- $\bar R $: $-\sum_v \pi_v \log \pi_v$, the entropy of $\pi$


 ## Latent NCE
 ---

Here takes a different more classic GPT approach. predict the embeddings of future transactions. 

It does this in the same style as InfoNCE, currently hosting two forms. 
- latent_next: the positive is the card's next transaction
- latent_future: the set of positives as defined by the horizon specifications (time window and max, functions the same as the sampling seen in future mix, leveraging the fourier as well)

Given features such as BIN can be used for cheating, candidate_fields are what defines the embeddings. other features get masked in the input encoder and then an MLP sat on top for this loss specifically to handle candidate reshaping. Both the model output and candidate's are normalized so that we're only measuring direction.

Candidates $C_i$ for a row
- $P_i$: the positives
- own: the card's next `own_negative_rows` rows right after the positives, the hard negatives (same card, wrong time)
- other cards: `other_card_negative_rows` rows drawn from the whole split and shared by the batch, any that belong to the row's own card are dropped

one row: $L_i = -\sum_{p \in P_i} w_p \log \dfrac{e^{s_{i,p}}}{\sum_{c \in C_i} e^{s_{i,c}}}$ where $s_{i,c} = \alpha\,(q_i \cdot k_c)$, $\alpha$ is a single learned scale and $w_p = \frac{1}{|P_i|}$

batch: $L = \dfrac{1}{N} \sum_{i=1}^{N} L_i$

With one positive this is exactly the softmax equation, $-\log \frac{e^{s_{i,p}}}{\sum_{c \in C_i} e^{s_{i,c}}}$. Note, we're sharing the prob now so the best it can do is $\log |P_i|$ not 0

### Information
- $R_i$: $\log |C_i|$, a uniform guess over that row's own candidates. No train frequencies are needed, a whole transaction has no $\pi$.
- $\bar R$: $\log|C_i|$ averaged over the first `reference_batches` train batches.