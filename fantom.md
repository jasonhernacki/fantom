# FANTOM (Foundation Attention Network for Transaction-Ordered Modeling)

## Setting the Stage
The most important pieces to building a fraud solution are understanding the underlying data and properly quantifying the problem at hand. 

- What type of fraud are you fighting and at what rates, what is the opportunity costs
- How does data flow through the system
  - Information delays
  - Latency constraints
  - Varying underlying input data streams and noise
  - Missing or difficult to explain data representations
- how it shows itself and how dynamic the actors are

Being mindful before diving into this complex problem. Simple and more easily explainable solutions should be prioritized, especially if they lend themselves to future proofing as well. Solutions of this complexity should only be leveraged after opportunity cost is well proven. 

Given the lack of open source available non-synthetic data in this domain, this work prioritizes a set of agnostic tooling for developing a Foundational Transaction Model (FANTOM). Prioritizing an experimental approach to finding the optimal solution that can then be readied for productionalization. Conversion to a proper versioned pipeline structure was not part of this design however should be implemented if considered as a solution post initial experimentation.

A standard transaction dataset lends itself to a heterogeneous temporal graph structure. We also see a ever growing movement in the AI space for foundation style models or one model solves most style solutions. The classic powerful solution is to explain subsections or summarizations of this structure via features fed into classic ML modeling. This work is designed for when a project is ready to step beyond simplicity.


## What is FANTOM
In an ideal world we would leverage a multi hop temporal graph architecture where each node can see full history and each convolution step can summarize across all nodes in its given neighborhood. However given runtime constraints, data size, latency or further constraints currently limit this. As such design trade offs must be made. 

Significant work has also been done in graph first solutions especially where relationships and structure are of higher importance, however this work prioritizes entities recurrent information first and supplementing with graph information later. 


## Here you will find:

fantom_base: A causal attention decoder with various inpute representations, context injection and routed multi-loss with gradient monitoring

fantom_parent: an extention to parent id level, adding representations and bias terms for sub-identity learning within

fantom_graph: after a base or parent model is instantiated, either alongside or built partly on top of the reccurent representation, graph convolutions are considered for gathering information the prior two representations are insufficient at handling


## Base
The baseline and strong starting point, encoding static and dynamic information about a transaction and generating predictions at a single entity level.

Currently Losses include the following concepts:
- Signal: current transcation, post outcome information
- Next transaction: information about the upcoming transaction
- Velocity: txn behavior for future time windows
- Mix: a discrete distrubtion across a changing future horizon
- Latent: future transaction embedding representations

Losses all controlled by a router that attempts to balance gradient impacts across a variety of simultaneously running loss functions.

## Parent
A simple but powerful extension to Base, instead of entity level modeling a higher id concept is leveraged/created that contains sub-entities. Ex. household_id with multiple cards/users.
While a lot stays the same, fantom_parent implements tracking and representations for its sub-entities. 

Each sub-entity type gets its own feature set and entity-level learned bias's are added in the attention layers to emphasize prior history if desired. Bias then also potentially gives some insight into how important surrounding information is. 

A variety of different representations here are possible in input and bias representations, from encoding sub-entities, to mlp's on hidden states to generate more intelligent biases. 

## Graph
To include graph information, the simplest method is within the conversion to features. 
Classic ML features already summarize one hop relationships (Ex. \# Txns between this Card and Merchant in the last 30 days). For further information whether a periodically updated snapshot representation or real-time graph, desired information can be specified looking further out as well.

In the context of neural networks the same graphs are created but AI is given the power to decide what information to leverage. 
Across different Neural Network architectures we see 
- Different ways in which we can represent nodes/messages
- The use of memory modules to store recurrent behavior
- Windowing logic to define what subset of neighbors to consider
- Varying convolving/summary strategies
- Variety of Loss function designs
  - self-supervised (Ex. Random Walk negative sampling, Edge prediction)
  - task specific (Ex. classification)

The loss is often directed by the goal however variations are also worth trying. In the end, the power ultimately comes from what neighbors are sampled and how their features are respresented. Graph extends the mindsets seen in Base with having multi-loss however the focus shifts to structure and nieghborhood summarization information.