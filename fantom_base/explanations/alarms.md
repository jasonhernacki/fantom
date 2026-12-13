# Alarms


A series of alarms that are monitored and triggered during training.

- WASTE: The losses pushes are cancelling out a lot
- CONFLICT: for a given loss its gradients are getting cancelled out by the others
- NOISE: for a given loss its gradients are mostly noise
- BLOW_UP: the loss is diverging
- NOT_LEARNING: for a given loss its not improving past the reference guess

They trigger after `persist` checks in a row activate unless otherwise written below, all simply report except for NOISE.

## WASTE

$|u|² / Σ_k | β_k w_k s_k g_k|² < 0.5 $

Where $u = Σ_k β_k w_k s_k g_k$ (see router_settings.md), conceptually $u$ is the overall gradient push on the trunk/attention model.

So we're looking at the squared magnitude of the push relative to the summed squared magnitudes of the individual losses' pushes. showing us the actual push compared to if the losses were all unrelated. 

looking at $|u|² = |Σ v_k|² = Σ|v_k|² + 2 Σ_{j<k} ⟨v_j, v_k⟩$ helps add some clarity, its checking for if the interaction term is negative and significantly large.

## CONFLICT
$(u \cdot p_k / |p_k|)/|p_k| < 0.5$ Where $p_k = w_k s_k g_k$

So remember cosine similarity is $cos(θ) = a \cdot b / |a||b|$, the dot product holds agreement and magnitude between two vectors. if we only divide by $|p_k|$ we get u's push in the direction of $p_k$, dividing that again by $|p_k|$ gives us how many $p_k$ units in the direction of $p_k$ are being served.

Thus, conflict is checking for underserving a given loss.

## NOISE
By far the most complex, ideas come from OpenAI's 2018 research on gradient noise for batch size optimization. https://arxiv.org/pdf/1812.06162 based on the simple case (ex. 2.9, A.1)

**Intuition**: we want to understand if the gradients are actually learning something or simply spitting out random noise, focusing especially on the push on the attention decoder/trunk. Every batch is different so we can't simply track changes in individual gradients. We want to understand that the gradients are indeed a function( even if that function changes over learning) of the decoders state. For sake of compute we can imagine that the complexity of the decoders state can be modeled simply with a linear weight matrix. That is to say there exists $W$ such that $h = Wz$ where z is the decoder's state vector. Given classic backprop the gradient of $W$ is then $z*g_k$ making a [d_model, d_model] matrix of update gradients this imaginary linear model would get. We can then track these gradients for consistency, ie a function of z over `noise_window` steps. Consistency is measured by comparing summed values squared to their squared sum, giving us insights into sign and magnitude changes.

Let $P$ be a fixed random matrix [d, r] whose values follow N(0, 1/r) which is used as an approximator for statistics calculated on the [d_model, d_model] matrix via Johnson–Lindenstrauss lemma. 

For a given loss:

$zP$ gives the [n, r] matrix of scored row by probe size matrix. 

$G_k = g_kzP$ gives the [d,r] update gradients for the weight matrix

Running averages then track each value in $G_k$ separately over time (sampling every `grad_sample_every` batchs) and sum them all together $G_k$. Separately a single running average for the squared sum: $|G|^2$ is also tracked. 
$$M_{i,k} ← a M_{i,k} + (1−a) G_{i,k}  $$
$$S_k ← a S_k + (1−a) |G_k|² $$
$$a = e^{\text{(−stride / noise-window)}}$$

Given the cold start, and stride, weights are also tracked $w_1  ← a w_1  + (1−a)$, $w_2  ← a² w_2 + (1−a)²$. Giving us a step t representation of $M = Σ_t α_t G_t, \quad S = Σ_t α_t |G_t|², \quad w_1 = Σ α_t, \quad w_2 = Σ α_t²$

We then have our statistic $snr_k = |avg(G)|² / avg(|G|²) = |M/w_1|² / (S/w_1) = |M_k|² / (w_1 · S_k)$. snr = 1 means every $G_t$ is identical, perfect noise (snr_floor) is $w_2 / w_1²$ ≈ stride / (2 · noise_window)


Trigger condition: snr_k < 2·snr_floor, (gain − gain_before_noisewindow < 0.005 * R_k). Noisy and no gain, 2 represents where noise and real are on the same level. 1 is as stated pure noise, higher values are more strict in defining noise. 

Triggers after 6 checks and when active and router is using balance type `grad_share` the size correction $s_k$ is capped at $\bar G/\bar R_k$ so that it does not get amplified. clips are also available pre geomtric mean calculation so its doesnt affect the re-scaling of other losses however the geomtric mean is more robust so it is not on by default. 


## BLOW_UP
Checks for non-finite loss or $L_k / R_k > 2$ the loss being 2 times worse than the reference guess.

Fires immediately, no persistence triggers.

## NOT_LEARNING
$L_k / R_k > 0.98$ after `warmup` percentage of epochs have passed where $L_K$ is the best obtained loss. Affectively just reporting if it's learning, does not trigger if noise is already activated given meaning overlap. 












