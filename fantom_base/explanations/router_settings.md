# Router Settings

Having a variety of loss functions fighting to update the same trunk (encoder) poses a lot of issues. The router works with each loss $L_k$ to define what $push_k$ it is allowed to apply to the trunk. 

The push is defined as follows:

$\qquad \text{push}_k = \beta_k w_k s_k g_k$ where the total push is the sum $\sum_{k=1}^{K}\text{push}_k$

Where,

- $\beta_k$ is the conflict coefficient. if enabled the push is modified to not affect (be at least orthogonal to) a chosen primary loss
- $w_k$ loss weights. The desired specified power given to each loss
- $s_k$ size correction. It rescales gradients from each loss to balance the push
- $g_k$ the raw gradients from $L_k$


## Weight $w_k$
---
weights sum to 1 and are directly applied as is. They are defined in router_settings as either fixed (primary) or multiplicitive. Primary specifices a set percentage, non-primary specifies how many more times important it is than the average non-primary loss. 

Note: loss families such as velocity evenly split the weight across all losses within. If velocity has 10 losses, they are each 1/10 the weight of a non-family loss. 

## Size Correction $s_k$
---
There are a few different ways we can rescale the gradients to have a "fair" push. Each increasing in complexity:

### `weighted`: 
$s_k = 1$ the do nothing case

### `cap_to_primary`: 
Visa's TREASURE solution. $w_k = s_k = 1$, instead going to the gradients, everything is scaled by a primary loss. Here all other losses are only allowed to be as big as the primary in raw value defined by the following equation:

$L = L_p + \dfrac{1}{K - 1} \sum_{k \ne p} \min(L_k, L_p)$ where $L_p$ is the primary loss

Implementation is $L = L_p + \dfrac{1}{K - 1} \sum_{k \ne p} \min(L_k, L_k \frac{ L_p}{L_k})$ where $\frac{ L_p}{L_k}$ gets no backprop updates (detached) so that the loss always flow through all the k's

### `reference`
A reference is calculated for each loss $\bar R_k$ which is used to rescale the gradients by a loss's baseline size. Effectively trying to get everything on the same starting level. Remember that our loss's are all measured in nats/information units giving a consistent scale across them. However given variations in cardinality and loss definition, different losses have more to learn and levels of complexity making the starting point also vary greatly. reference helps get everyone's gradients on the same starting plane but doesnt reach as far as helping in the cases of "more to learn"

$\bar R_k$ is the entropy of a "best guess" model that doesnt see this cards transactions. a global best guess if you will. This gives us the expected nats for a given loss without learning based on prior transactions. Each loss's reference is defined in the loss_settings.md. 

$\bar G = \Big( \prod_{k=1}^{K} \bar R_k \Big)^{1/K}$ is the geometric mean of the fixed references. Compared to an arithmatic mean (which would shrink high $\bar R_k$ values more substantially) 

$s_k = \dfrac{\bar G}{\bar R_k}$

So we rescale each gradients push depending the Loss's scale. The issue is a losses scale doesnt always directly control the gradients push size. Grad share is what builds upon this.

### `grad_share`
In grad share the reference is replaced with the current states gradients scale/magnitude. $\bar R_k$ is replaced with $m_k$ the running mean of prior $\lVert g_k \rVert$. Here is where the geometric mean is more important as some gradients can blow up due to noise or steep shapes which would skew every other loss's weights upward.

$s_k = \dfrac{\bar G}{m_k}$ where $m_k$ is the running average of loss k's gradient magnitude. 


Given the risks of blowing up gradients and variance between batches $s_k$ is clipped between [1/`balance_cap`, `balance_cap`]*$\bar G/\bar R_k$, making sure it never strays too far from a logical safe guess's scale. `anomaly_cap` was also implemented which can clip $m_k$ prior to the calculation of $G$ if explosion becomes too much of an issues (however reworking the loss is likely better at that point).


## Conflict $\beta_k$
---

So we get every loss on the same relative scale nats, balance them by their overall size then desired weight. But if two losses push the gradient in opposite directions they could be cancelling out harming the losses cared about most. Conflict is a means coming from linear algebra to protect a given primary loss from getting pulled in other directions by other losses. 

Conflict is defined as the dot product of two losses being negative $u_k \cdot u_j < 0$

### `none`
$\beta_k = 1$

### `protect_primary`
Here we calculate the push without $\beta_k$ on the whole batch $u_{k} = w_{k} \, s_{k} \, g_{k}$ for each loss $K$ and compare it with the primary loss, if its inner product is negative we project it to orthogonal to the primary $u_p$.

The orthogonal projection is as follows: $u_k \leftarrow u_k - \dfrac{\min(0,\; u_k \cdot u_p)}{\lVert u_p \rVert^2}\, u_p \quad$ for every non-primary $k$. Here we take the total disagreement $u_k \cdot u_p$ lets say -10, but since $u_p$ already has its own magnitude lets say 5. Adding 10 copies of $u_p$ would be adding $10(u_p \cdot u_p)$ or 250. Dividing by $\lVert u_p \rVert^2$ rescales the adjustment to only orthogonality (an update of 10).

<br>

To perform this adjustment, all we need to update is $\beta_k$. Remember $push = \sum_{k = 1}^{K} w_{k} \, s_{k} \, g_{k}\, \beta_{k} = \sum_{k = 1}^{K} u_k\, \beta_{k}$. It's all summed together in the end, so instead of adding each effect to its relative $u_k$, affects can be summed and applied only to $u_p$ (math is done by setting $\beta_\text{ non-primary} = 1$ and solving for $\beta_p$ by setting the $\beta$ injected version equal to projection), resulting in $\beta_p = 1 - \dfrac{\sum_{k \text{ non-primary}} \min(0,\; u_k \cdot u_p)}{\lVert u_p \rVert^2}$

<br>

The math for the update to orthogonality: $0 = (u_k + c\,u_p) \cdot u_p = u_k \cdot u_p + c\,\lVert u_p \rVert^2 \quad\Rightarrow\quad c = -\dfrac{u_k \cdot u_p}{\lVert u_p \rVert^2}$ 

### `protect_primary_rows`
Same as protect primary however dot products are calculated at a transaction state level rather than global batch level. 

$\beta_{p,i} = 1 - \dfrac{\sum_{k \text{ non-primary}} \min(0,\; u_{k,i} \cdot u_{p,i})}{\lVert u_{p,i} \rVert^2}$, and $\beta_{k,i} = 1$ where $i$ defines a specific transaction in a batch: [Batch, Length, dimensionality] -> [i, dimensionality]
### `pcgrad`

Instead of simply protecting primary losses, here all losses are protected against each other in a series of orthogonal projections, order reshuffled every training step. For 5 losses, each loss is updated 4 times (always based on the other losses original push vector) before all 5 losses are then summed together.

So now each Loss gets its own $\beta_k = 1 - \sum_{j \ne k} \frac{\min(0,\; u_j' \cdot u_k)}{\lVert u_k \rVert^2}$







