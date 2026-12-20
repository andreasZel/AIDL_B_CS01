# Lesson 3

## Recurrent Neural Networks

Rnns are networks with hidden layers that `carry information` from the previous hidden layers

They can be represented as one block

![RNN](/resources/RNN.png)

For Natural language processing:

- Input layer:
        
        The current word's embedding vector (representing the input at time step t)

                             +

        The previous hidden state vector (the memory from time step t-1)

- Hidden Layer

    Multiplying these vectors by their respective weight matrices ($\mathbf{U}$ (input weights) and $\mathbf{W}$ (previous layers weights)), summing them, and applying a non-linear activation function to compute the new hidden state.

- Output Layer

    The new predition, probability distribution over the vocabulary. We apply a softmax to transform the predictions into the desired distribution, we want them to be from 0 to 1.

> Advantages:
>
> - Can process any length rather than fixed as most Newral Networks (we can add words)
> - Model size remains the same for longer inputs, the weights remain the same in size 
> - Same weights applied on every time step

> Disadvantages:
> - Slow Computation
> - Serialized Processing, cannot add parallelization

### Kinds of RNNs

The different kinds of RNNs are based on the `ammount` of `input` and `output`

- One to One: Not an RNN, eg. a basic CNN image classification one input, one output
- One to many: Eg and image to a sentence
- Many to one: Eg detecting a sentence nature (good or bad)
- Many to Many:
    
    These are again split as to how the iput is processed

    - read all throught time and then output -> Language Translation
    - read and output, until through time everything is read -> Word tagging 
    
### Back Propagation Through time

1. Forward Pass and Total LossUnrolling: An RNN processes a sequence chronologically step-by-step, generating a prediction and a local loss ($J^{(t)}(\theta)$) at each time step.   Total Loss ($J(\theta)$): The overall loss is the average of all individual time-step losses across the sequence length $T$:
   $$J(\theta) = \frac{1}{T} \sum_{t=1}^{T} J^{(t)}(\theta)$$

2. Backpropagation Through Time (BPTT)

    $$\frac{\partial J}{\partial W_h} = \frac{1}{T} \sum_{t=1}^{T} \sum_{k=1}^{t} \frac{\partial J^{(t)}}{\partial h^{(t)}} \left( \prod_{j=k+1}^{t} \frac{\partial h^{(j)}}{\partial h^{(j-1)}} \right) \frac{\partial h^{(k)}}{\partial W_h}$$

    1. The Outer Sum ($\sum_{t=1}^{T}$): We loop through every time step $t$ where a loss $J^{(t)}$ is calculated because the total loss averages all of them.
    2. The Inner Sum ($\sum_{k=1}^{t}$): An error at time $t$ flows backward to all preceding time steps $k$ ($1$ up to $t$).
    3. The Product Chain ($\prod_{j=k+1}^{t}$): This is the bridge across time. To get from the future error at step $t$ back to step $k$, the gradient must multiply the hidden-to-hidden transition derivatives ($\frac{\partial h^{(j)}}{\partial h^{(j-1)}}$) across every intermediate step.
    3. The Local Derivative ($\frac{\partial h^{(k)}}{\partial W_h}$): At the target step $k$, this connects the hidden state back to the weight $W_h$ we want to update.
<br/>
<br/>
> Vanishing Gradients:
>
>  Because BPTT relies on multiplying these hidden-state derivatives ($\prod$) over and over across long time steps, it creates an exponential compounding effect.   

> Exploding Gradients
>
>If the derivatives are greater than 1, the gradient grows infinitely, destabilizing training.

## Long Short-Term Memory (LSTM)

They avoid the vanishing gradient problem by using some gating mechanisms that learn and remember long-term dependencies.

![LSTM](/resources/LSTM.png)

1. Forget gate: 

    Which information we will keep inside the “cell” and which we are going to
“forget”

    we `multiply` the result to the state, `removing some content`

2. Input Gate

    1. A sigmoid layer called the “input gate” decides `which values we’ll update`.

    2. Next, a tanh layer `creates a vector of new candidate values`, t that could be
added to the state

    3. We multiply the above

    4. We add the result to the state

3. Output Gate

    A sigmoid layer called the “output gate” decides `which values we’ll be passed`
to the next `hidden and sequence layer`

### Bi-directional LSTM

Core Concept: Processes sequential data in both forward and backward directions simultaneously using two independent LSTM layers.

Forward Pass: Reads the input sequence chronologically from start to finish ($x_1 \to x_T$), capturing past context.

Backward Pass: Reads the input sequence in reverse from end to start ($x_T \to x_1$), capturing future context.

Combination: At each time step $t$, the hidden states from both directions ($\vec{h}_t$ and $\leftarrow{h}_t$) are typically concatenated to form a single combined representation:$$h_t = [\vec{h}_t ; \leftarrow{h}_t]$$

Key Advantage: Allows the model to utilize both preceding and succeeding context for any given data point, greatly improving performance on sequence labeling tasks like Named Entity Recognition (NER).

Dissadvantage: Bad at next-word prediction good for tagging or classification, because we see both start and end we have data leakage in the wanted prediction of the future word.

![biLSTM](/resources/bi-directional_LSTM.png)

## Generating Text

We can use RNNs to generate text by feeding the previous output to the next timestep input.

These are called `Autoregressive` models.

To pick the word (from softmax output) we can use:

- greedy method: the word with the highest propability 
- sample: a random word weighted by its propability

![generate_text](/resources/generate_text.png)

> Drawback
>
> Once we choode a word, we cannot go back.

### Beam Search Words

We keep a history of the words.

- We choose a beam size

    this is the ammount of words we keep in each step
- We predict based on greedy for all words
- We choose the best option for each step

![beam_search](/resources/beam_search.png)

#### Hyperparameters

- beam width: the ammount of words kept

    - larger better results
    - smaller faster but worse results

    typically is 5-10

- length normalization

    because each words adds a negative log propability

    beam search woulfd always choose smaller sentences

    > Fix: divide the score by the length

![beam_search_h](/resources/beam_search_h.png)

#### Error Analysis

We pinpoint the issue is on the model or the beam search

![beam_search_assesment](/resources/beam_search_assesment.png)

##### Metrics

1. Billingual Evaluation Understudy Score (BLEU)

We devide the:

- count of times a bigram appears in the prediction by
- most times it appears in any referance

Example:

![BLEU](/resources/BLEU.png)

# Encoder only Transformers (BERT, RoBERTa)

Main job is to `understand`.

The process looks like this:

1. Takes a sentence and `sees it`

2. `Compacts the knowledge` to the classificator token `[CLS]`

3. It has a `small head` (like a small dense network) that outputs a label (true, false or text) to make the token mean something to us

![encoder](/resources/encoder.png)

## how to pre-train?

We use Masked Language Modeling `(MLM)`.

1. We have a phrase
2. We `mask/hide` words randomly (we can hide 15% for example)
3. Encoder reads the phrase 
4. We use softmax and then test the prediction acording to the known answer (masked words)

![MLM](/resources/MLM.png)

## BERT

The process is a before, the only difference is that `it can take multiple phrases`.

For example a `question` and an `answer`.

### BERT Input

1. Start with a `CLS`
2. Add the `phrase 1` with words
3. Add a `SEP` (seperator token)
4. Add the `second phrase` with words
5. End with a `SEP`
6. Train and `pass the knowledge to the CLS` as described
7. Get the answer from a head network

The input contains:
1. position embedding: where each word is in the phrase
2. segment embedding: in what sentence is the word
3. word embedding: embedding made from the word

we sum all of these element wise and input the embeddings that come from it

![BERT](/resources/BERT.png)

### BERT Output

CLS contains a 1 vector per token, so `only 1 word`

>We have to `use decoder` to get sentences

1. CLS vector is inputed to a head (1 layer + softmax)
2. We get a yes/no answer

the head is what decides what kind of problem we have. We can use it for positive/negetive prediction, similarity etc.

![BERT_OUTPUT](/resources/BERT_OUTPUT.png)

> BERT is pretrained with 30k vocabulary

## Encoder Based Models

![Encoder_based_models](/resources/Encoder_based_models.png)