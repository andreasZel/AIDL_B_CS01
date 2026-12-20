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

# Retreival and generation models (RAG)

- RAG: what and why
  - Indexing: load, split, embed, store
  - Retrieval and generation: similarity search, the prompt
  - RAG in code: plain Python and LangChain
  - Making RAG better; RAG without code (n8n)
- Conversation History
  - Memory with a vector database and RAG

## What RAG Fixes

- **Hallucination**
  - **User:** Do you know Panagiotis Kasnesis?
  - **LLM:** Yes! He's an ancient philosopher.
  - **RAG fix:** answer from real text
- **Static knowledge**
  - **User:** What happened in the news today?
  - **LLM:** I don't have access to real-time information...
  - **RAG fix:** add today's documents
- **Lack of expertise**
  - **User:** What does this alert in my BMW X2 mean?
  - **LLM:** Sorry, please check the manual.
  - **RAG fix:** give it the manual

**In simple words:** RAG gives the model the **right text to read** before it answers.

## RAG in One Picture

1. **Question** — “When is the lab open?”
2. **Search** — in your documents
3. **Found text** — “The lab is open Mon–Fri, 9:00–17:00.”
4. **Prompt** — found text + question
5. **LLM answers** — “Mon–Fri, 9:00–17:00.”

*The **app** does steps 2–4; the **LLM** only does step 5 (it reads a longer prompt).*

## What Components does RAG have?

RAG is a technique for **augmenting LLM knowledge** with additional data. A typical RAG application has two main components:

- **1. Indexing**
  - a pipeline for ingesting data from a source and indexing it
  - usually happens **offline**
  - **once**, and again when the documents change
  - *like writing the index of a book*
- **2. Retrieval and generation**
  - the actual RAG chain: takes the user query at run time
  - retrieves the relevant data from the index
  - passes it to the model
  - *like using the index to find the page*

**In simple words:** **prepare once** (indexing), then **search + answer** for every question.[cite: 5]

## RAG or Fine-tuning?

| Aspect | Fine-tuning (week 7) | RAG (today) |
| --- | --- | --- |
| **What changes?** | the model's weights | only the prompt |
| **Data needed** | many examples + a GPU | your documents, as they are |
| **New knowledge** | train again | add a document |
| **Shows its sources?** | no | yes (which document) |
| **Cost per question** | normal prompt | longer prompt (more tokens) |
| **Best for** | behaviour, style, format | facts, documents, fresh data |

**In simple words:** **RAG adds knowledge**, **fine-tuning changes behaviour**; they can be combined.

## Indexing 

- **LOAD:** read the files (code, PDFs, text, images, tables, JSON, URLs)
- **SPLIT:** cut into chunks
- **EMBED:** chunks -> numbers (vectors)
- **STORE:** save in a vector DB

**In simple words:** **load -> split -> embed -> store**: done once, before anyone asks a question.

![indexing1](/resources/indexing1.png)
![indexing1](/resources/indexing2.png)

### Code to do Indexing

![indexing_example1](/resources/indexing_example1.png)

# What Is a Document?

```python
Document(
    page_content="The lab is open Monday to Friday ...",
    metadata={"source": "lab_info.pdf", "page": 0}
)
```

* **`page_content`** = the text
* **`metadata`** = where it came from

## Loaders for common formats

* **`PyPDFLoader`**: PDF files (1 Document per page)
* **`TextLoader`**: `.txt` files
* **`CSVLoader`**: tables (1 Document per row)
* **`WebBaseLoader`**: web pages

**In simple words:** **Document = text + metadata**; the metadata lets us **show the source** later.

## Continue indexing (Loader)

![indexing_example2](/resources/indexing_example2.png)

## chunk_size and chunk_overlap

- **`chunk_size`** = how long each piece is
- **`chunk_overlap`** = how much neighbours share

>**Too big:** one chunk talks about many things; its vector is a blurry average; long prompts
>
>**Too small:** half a sentence has little meaning; the answer is spread over many chunks
>
>**Usually OK:** a few hundred to ~1000 characters; overlap 10–20%

**In simple words:** not too big, not too small; a little **overlap** so no sentence is lost at a border.

*Good to know: `all-MiniLM-L6-v2` reads at most 256 tokens (~1000 English characters); longer chunks are cut.*

## Splitters

- **`CharacterTextSplitter`**
  - splits text using **one fixed separator**
  - a piece that is still too big **is not split further**
  - simple, but chunk sizes can be uneven
- **`RecursiveCharacterTextSplitter`**
  - tries **multiple separators in a priority order**: `["\n\n", "\n", " ", ""]`
  - recursively splits until chunks fit the size limit
  - preserves structure as much as possible
  - `the usual choice`

**In simple words:** Recursive = try **paragraphs**, **then lines**, **then words**, then characters.

![splitter_code](/resources/splitter_code.png)

## Embeddings

![embeddings](/resources/embeddings.png)

### Code of Embeddings

![embeddings_code](/resources/embeddings_code.png)


## Continue indexing (cut chunks with splitter, make embeddings and store)

![indexing_example3](/resources/indexing_example3.png)


## RAG Architecture

![RAG_Architecture](/resources/RAG_Architecture.png)

## What Is a Vector Database?

| id | text (chunk) | vector | metadata |
| --- | --- | --- | --- |
| 0 | The lab is open Monday... | `[0.12, -0.40, ...]` | `lab_info.txt` |
| 1 | The course project has... | `[-0.25, 0.08, ...]` | `lab_info.txt` |
| 2 | The GPU server is used... | `[0.44, 0.19, ...]` | `lab_info.txt` |

**Its job:** given the vector of a question, return the **closest rows**, fast

*rows = chunks; search = “which rows are closest to my question?”*

## Examples

- **Chroma:** easy, inside Python (today)
- **FAISS:** fast search library (Meta)
- **Qdrant, Milvus:** servers
- **pgvector:** inside PostgreSQL

**In simple words:** a table of chunks + vectors, built for one question: **“what is closest to this?”**

# RAG Illustration

- **Pre-production** = indexing (once)
  - Your knowledge base / Documents -> Chunking -> Embedding model -> Knowledge base as a Vector database
- **In production**
  - **1. Retriever:** embed the question, find the **top k** closest chunks (User query -> Embedding model -> Find closest documents to embedded user query -> Top k similar documents)
  - **2. Reader:** chunks + question -> prompt -> LLM -> answer (Context + User query -> LLM Prompt -> LLM -> LLM Answer)
- **Blue notes** = choices you make (chunking, embeddings, reranking, prompt...)

![RAG_architecture_general](/resources/RAG_architecture_general.png)

### Rag architecture: 1. Retrieve

![ways_to_retrieve](/resources/ways_to_retrieve.png)

![STS](/resources/STS.png)

### Rag architecture: 2. Top k

![top_k](/resources/top_k.png)

### Rag architecture: 3. Build Context

![build_context](/resources/build_context.png)

### Rag architecture: 4. Generator

![generator](/resources/generator.png)

Example

- **System prompt:** You are a helpful assistant. Use the provided context to answer.
- **User:**
  - **Context:**
    - `<retrieved document 1>` *(from the retriever)*
    - `<retrieved document 2>`
    - `...`
  - **Question:**
    - `<user question>` *(from the user)*

**In simple words:** **rules + found text + question**, all in one prompt.

![rag_code_prompt](/resources/rag_code_prompt.png)

## Simple RAG Code Example

1. palin python
    ![rag_code](/resources/rag_code.png)
2. langchain tool in python
    ![rag_code_langchain](/resources/rag_code_langchain.png)

# Plain Python vs LangChain

| Step | Plain Python (tiny RAG) | LangChain |
| --- | --- | --- |
| **Load** | a Python list of texts | `TextLoader`, `PyPDFLoader`... |
| **Split** | by hand (one sentence each) | `RecursiveCharacterTextSplitter` |
| **Embed** | `SentenceTransformer.encode` | `HuggingFaceEmbeddings` |
| **Store** | a NumPy array (`doc_vecs`) | `Chroma` |
| **Retrieve** | `doc_vecs @ q_vec + argsort` | `retriever.invoke(question)` |
| **Generate** | `pipeline("text-generation")` | the same pipeline |

**In simple words:** **same six steps**; LangChain just gives you ready-made, swappable parts.


## Factors that affect RAG

- 🟦 **Quality of embeddings**:
    
     how well queries and documents are turned into vectors → finding the right chunks
- 🟩 **Relevance of document corpus**: 

    quality, relevance and diversity of the documents: if the answer is not there, RAG can't find it
- 🟧 **Efficiency of similarity search**:
    
     the search algorithm: speed and accuracy of retrieval
- 🟪 **Model fine-tuning**:
    
     retrieval and generative models fine-tuned on domain data
- 🟥 **System latency and speed**: 
    
    time to search and generate → user experience

![improve_rag](/resources/improving_rag.png)
![improve_rag2](/resources/improving_rag2.png)
![improve_rag3](/resources/improving_rag3.png)

### RAG Reraning in code

![reranking_code](/resources/reranking_code.png)

## When RAG Goes Wrong

| Symptom | Likely cause | Try |
| --- | --- | --- |
| **wrong chunks found** | weak embeddings, odd wording | better embedding model, rewrite, re-rank |
| **answer cut in half** | chunks too small / cut mid-sentence | bigger chunks, overlap, recursive splitter |
| **answer spread over chunks** | k too small | larger k |
| **ignores context, invents** | loose system prompt | “answer only from the context” |
| **outdated answer** | old documents in the DB | re-index the new documents |

## RAG in n8n

We can make a RAG in n8n tool just by drag and drop.

### Same Blocks, Different “Clothes”

| Step | n8n node | Python / LangChain |
| --- | --- | --- |
| **Load** | Form Trigger + Default Data Loader | `TextLoader` / `PyPDFLoader` |
| **Split** | Text Splitter sub-node | `RecursiveCharacterTextSplitter` |
| **Embed** | Embeddings sub-node (e.g. Ollama) | `HuggingFaceEmbeddings` |
| **Store** | Simple Vector Store: Insert Documents | `Chroma.from_documents` |
| **Retrieve** | Vector Store as a Tool of the AI Agent | `retriever.invoke(question)` |
| **Generate** | AI Agent + Chat Model | `pipeline("text-generation")` |

## Memory in RAG

- **Issue:** LLMs are just ML models, they cannot remember previous discussions
- **Memory** is an agent's capacity of remembering previous interactions with the user
- **How it works:** the **app** stores the chat and re-sends it in every prompt

| Strategy | Description |
| --- | --- |
| **all** | keep everything |
| **last k** | window memory |
| **summary** | + recent turns |

This state management can take several forms, including:

1. **Simply stuffing previous messages into a chat model prompt**
2. **The above, but trimming old messages**
3. **Summaries for long conversations; remember only useful entities**
4. **Using a vectorDB and RAG** (`<- today`)

**In simple words:** option 4: keep **all old messages in a vector DB** and fetch only the **relevant** ones.

![RAG_Memory](/resources/RAG_Memory.png)
![RAG_Memory_Code](/resources/RAG_Memory_Code.png)

## Cheat Sheet

![RAG_Cheat_sheet](/resources/RAG_Cheat_sheet.png)
