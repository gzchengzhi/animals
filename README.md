# animals LLM

> \*\*GitHub 发布候选：`v0.1.0`（2026-12-29）\*\*  
> 当前版本包含概念网络、扩展小动物领域、六种随机情绪语调和可选小模型。
> 发布正文见 \[GITHUB\_RELEASE.md](GITHUB\_RELEASE.md)，变更记录见
> \[CHANGELOG.md](CHANGELOG.md)，发布步骤见 \[RELEASE\_CHECKLIST.md](RELEASE\_CHECKLIST.md)。

Companion code for Chapter 3 of *The Principles of Large Language Models and
Their Construction: A Comparative Study Based on Linguistics and Cognitive
Psychology*.

A complete, transparent implementation of a small decoder-only Transformer
language model, built from scratch with PyTorch. The model trains in minutes
on an ordinary personal computer and is designed to be read line by line.

\---

## Overview

This repository accompanies Chapter 3 of the book. It provides:

* A fully transparent implementation of a decoder-only Transformer
* A curated MCS knowledge base with explicit positive, negative, and unknown semantics
* A generated training corpus constrained by that knowledge base
* Deduplicated pretraining text with fact-level provenance
* Balanced SFT dialogues plus parallel knowledge-grounded splits
* A shared tokenizer with atomic role tokens, explicit unknown handling, and
assistant-only shifted SFT labels
* Training and generation scripts that run on a personal computer
* Four verification experiments that compare cognitive models of language
with the miniature LLM's behavior

With the generated 204-token vocabulary, the default model has **835,840
parameters** and a 128-token context. It is a small teaching baseline, not yet
the planned five-million-parameter configuration.

\---

## Repository Structure

animals/
├── README.md # Project overview, training, and usage
├── GITHUB\_RELEASE.md # Copy-ready GitHub Release notes
├── CHANGELOG.md # Semantic-version change history
├── RELEASE\_CHECKLIST.md # Maintainer release and acceptance checklist
├── LICENSE # MIT License
├── requirements.txt # Python dependencies
├── config.py # Central configuration
├── train.py # Pretraining with early stopping and best-checkpoint saving
├── train\_sft.py # Multi-turn supervised fine-tuning
├── generate.py # Chinese pretraining samples; optional English gloss
├── chat.py # Chinese multi-turn SFT inference
├── answer\_engine.py # Deterministic KB answer selection
├── answer\_verifier.py # Entity and polarity checks for paraphrases
├── chat\_verbalizer.py # KB answering plus optional neural verbalization
├── emotion\_verbalizer.py # Random intonation bank by default; optional neural verbalizer
├── concept/
│ ├── core.py # Sparse evidence graph, rules, activation, and persistence
│ ├── adapter.py # MCS compiler and exhaustive shadow validation
│ ├── answerer.py # Expanded-domain concept-primary answer selection
│ ├── emotion.py # Reactions, weight-graded uncertainty, intensity, and verification
│ ├── emotion\_phrases.py # 120 frames, curated intensity subsets, and 40 preference frames
│ └── shadow.py # Per-turn read-only comparison and display formatting
├── tests/
│ ├── test\_concept\_network.py # Evidence, rules, activation, and persistence tests
│ ├── test\_concept\_shadow.py # Live shadow and command-line integration tests
│ ├── test\_emotion\_reactions.py # Emotional reactions, strict verification, and CLI tests
│ └── test\_expanded\_domain.py # Expanded facts, attributes, rules, verifier, and CLI tests
├── data/
│ ├── mcs\_kb.json # Curated entities, roles, states, and facts
│ ├── build\_corpus.py # Validates the KB and generates the legacy corpus
│ ├── build\_pretrain.py # Builds pretrain.txt and fact-traceable JSONL
│ ├── build\_dialogues.py # Builds and group-splits multi-turn SFT data
│ ├── dialogue\_dataset.py # Assistant-only shifted labels and padding collator
│ ├── knowledge.py # Shared fact rendering and rule-based retrieval
│ ├── build\_verbalizer.py # Builds canonical-answer paraphrase pairs
│ ├── build\_tokenizer.py # Fits the shared tokenizer on all text sources
│ ├── pretrain.txt / pretrain.jsonl
│ ├── dialogue\_train.jsonl / dialogue\_validation.jsonl / dialogue\_test.jsonl
│ ├── dialogue\_grounded\_train.jsonl / dialogue\_grounded\_validation.jsonl
│ ├── dialogue\_grounded\_test.jsonl # Parallel knowledge-grounded splits
│ ├── verbalizer\_train.jsonl / verbalizer\_validation.jsonl / verbalizer\_test.jsonl
│ └── tokenizer.json # Shared vocabulary and atomic special tokens
├── model/
│ ├── init.py
│ ├── tokenizer.py # Character-level tokenizer
│ ├── attention.py # Causal self-attention
│ ├── transformer.py # Transformer block and feed-forward network
│ ├── mini\_llm.py # Full model
│ └── glossary.py # Chinese-to-English character gloss
├── experiments/
│ ├── init.py
│ ├── exp\_a\_sentence\_strength.py
│ ├── exp\_b\_semantic\_distance.py
│ ├── exp\_c\_construction\_frequency.py
│ └── exp\_d\_learning\_curve.py
└── notebooks/
└── walkthrough.ipynb # Interactive tutorial (optional)

text

\---

## Quick Start

### Step 1: Clone the repository

```bash
git clone https://github.com/gzchengzhi/animals.git
cd animals
Step 2: Install dependencies
bash
pip install -r requirements.txt
Windows users: if you see the following error when running any script:

text
OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll
already initialized.

The data-building scripts do not require PyTorch. In particular,
build\_tokenizer.py reads JSONL directly and must not import dialogue\_dataset.py.
If that command raises an OpenMP error, update to this revision rather than
setting KMP\_DUPLICATE\_LIB\_OK globally.

For actual PyTorch training on Windows, KMP\_DUPLICATE\_LIB\_OK=TRUE is only a
temporary workaround for duplicate OpenMP runtimes, not a proper dependency
fix. Prefer removing duplicate runtime installations or using a clean virtual
environment when possible.

Step 3: Validate the KB and build all tokenizer/pretraining/SFT data

```bash
python data/build\_corpus.py --validate-only
python data/build\_pretrain.py
python data/build\_dialogues.py
python data/build\_tokenizer.py
```

The KB validator checks entity references, aliases, relation types, role consistency,
duplicate triples, and positive/negative conflicts. Facts absent from both fact lists
are unknown, not implicitly false.

The current deterministic build produces 627 unique pretraining records, 345 balanced
baseline dialogues, and 755 grounded turn-level examples, with a 204-token shared
vocabulary. The grounded set contains 655 examples expanded from individual dialogue
turns plus 100 context-reading examples. Grounded train/validation/test sizes are
453/151/151.

Balancing caps correction and unknown-intent records and adds direct diet questions
and positive fact checks. Each grounded example contains at most four turn-specific
facts and supervises only the current assistant answer. Earlier turns are context,
not repeated targets. Context-reading examples pair the same question with different
true fact subsets and optional distractors, so the answer must depend on `<facts>`.

`dialogue\_dataset.py` shifts labels for the existing MiniLLM interface. Retrieved facts,
user content, earlier assistant turns, role markers, and padding use
`ignore\_index=-100`. Only the current assistant content and its `<eos>` are supervised.

Step 4: Pretrain

```bash
python train.py
```

The default baseline uses a 128-token context, batch size 8, and at most 500
iterations. Validation runs every 20 iterations. The script saves the best
validation checkpoint, not merely the last one, and stops after five evaluations
without sufficient improvement.

Outputs:

* checkpoints/mini\_llm.pt
* checkpoints/tokenizer.json

A falling loss demonstrates learning, but does not by itself establish factual
or fluent generation. Inspect samples before treating pretraining as converged.

Step 5: Run SFT

```bash
python train\_sft.py
```

This loads the pretrained model and shared tokenizer, trains on 207 balanced
baseline dialogues, validates on 69 held-out-template dialogues, and saves the best
validation epoch. Only assistant content and its ending `<eos>` contribute to the loss.

Outputs:

* checkpoints/mcs\_sft.pt
* checkpoints/mcs\_sft\_tokenizer.json

For the turn-level knowledge-grounded experiment, start from the same pretraining
checkpoint. It uses 453 training examples and 151 validation examples:

```bash
python train\_sft.py --grounded --learning-rate 2e-5 --epochs 30 --patience 5
```

Grounded outputs are kept separate from the baseline:

* checkpoints/mcs\_sft\_grounded.pt
* checkpoints/mcs\_sft\_grounded\_tokenizer.json

For a two-step pipeline smoke test:

```bash
python train\_sft.py --epochs 1 --max-steps-per-epoch 2 --eval-batches 2
```

Step 6: Generate pretraining samples or chat

```bash
python generate.py --prompt "虎" --max\_new\_tokens 30
python chat.py
```

Generation is Chinese-only by default. To retain the old bilingual gloss during
a later extension, use `python generate.py --prompt "虎" --show-english`.
For a non-interactive chat smoke test:

```bash
python chat.py --prompt "老虎吃什么？"
```

For grounded inference with inspectable retrieval:

```bash
python chat.py --grounded --temperature 0
python chat.py --grounded --prompt "老虎吃草，对吗？" --show-facts
```

The retriever uses current and recently mentioned entities, relation keywords, and
pronoun inheritance. It is intentionally rule-based and limited to the curated MCS
entities and the listed out-of-domain examples.

Knowledge-decided verbalization

This independent route separates factual correctness from language fluency. The KB
first produces a canonical answer; the small model only paraphrases it. A verifier
rejects changed entities, added domain facts, or reversed negation and falls back to
the canonical answer.

Build the verbalization pairs (913 train, 213 validation, 260 test):

```bash
python data/build\_verbalizer.py
python data/build\_tokenizer.py
python train\_sft.py --stage verbalizer --train-data data/verbalizer\_train.jsonl --validation-data data/verbalizer\_validation.jsonl --learning-rate 2e-4 --epochs 30 --patience 5 --output checkpoints/mcs\_verbalizer.pt
```

Run the knowledge-only baseline without importing PyTorch:

```bash
python chat\_verbalizer.py --template-only
```

Run model verbalization with verification and canonical fallback:

```bash
python chat\_verbalizer.py
python chat\_verbalizer.py --prompt "老虎吃草吗？" --show-decision
```

### 通用概念网络内核（只读影子模式）

`concept/` 是一个仅使用 Python 标准库的独立内核，不导入 PyTorch 或 SymPy。
它把直接证据、推导证据、未知和冲突分开处理；扩散激活只用于联想排序，
不参与事实真值判断。网络采用稀疏存储，不预建实体之间的全连接矩阵。

从现有审定知识库编译网络，并与原 `answer\_engine` 穷举核对全部 400 种
实体—关系组合：

```bash
python data/build\_concept\_network.py
python -m unittest discover -s tests -v
```

当前知识库的验收基线为：33 条正事实、32 条显式否定、335 条未知关系、
0 条冲突，影子核对结果为 400/400 一致。构建命令输出：

* `data/concept\_network.json`：直接证据、人工规则、关联权重和来源信息；
* `data/concept\_network\_validation.json`：逐组合一致性报告。

最小调用方式：

```python
from concept import ConceptNetworkAdapter

adapter = ConceptNetworkAdapter.load("data/concept\_network.json")
result = adapter.query("虎", "吃", "羊")
assert result.status == "direct" and result.value is True

unknown = adapter.query("虎", "追", "狐")
assert unknown.status == "unknown" and unknown.value is None
```

对话程序默认回答路径不变。增加 `--concept-shadow` 后，每轮会在定答之后、
润色之前显示实时核对结果，但最终回答始终沿用原结果：

```bash
python chat\_verbalizer.py --concept-shadow
python chat\_verbalizer.py --template-only --concept-shadow
python chat\_verbalizer.py --template-only --concept-shadow --show-decision --prompt "老虎吃草吗？"
```

二元判断显示概念状态、真值和证据来源；饮食、动作及反向查询核对完整列表；
多轮指代直接复用原定答器解析出的三元组。类别问题和不支持的问题显示“跳过”。
若概念网络与原结果不一致，程序显示警告并保留原回答。影子适配器从当前
`--kb` 文件即时编译，不依赖可能过期的网络缓存。

只有显式加入的人工 Horn 规则才会产生 `inferred` 结论；系统不会把“吃”
“追”等关系自动当成传递关系。`concept/core.py` 提供一次学习、冲突保留、
概念三角形编译、证明来源、稀疏扩散激活、关联权重增强/减弱、指数时间衰减和
JSON 持久化。`concept/shadow.py` 负责逐轮只读比较。

### 扩展动物、关系与属性（概念网络主导模式）

扩展实验保留原有知识库、原回答路径和只读影子模式，改用独立文件与独立润色器，
不覆盖旧检查点。`data/build\_expanded\_domain.py` 在原有领域上新增兔、鹿、鼠、猫、鱼，
以及强壮、敏捷、温顺、胆小、可爱、凶猛六个属性概念。扩展知识库含 90 条正事实、
46 条显式否定和 4 条人工 Horn 规则，共 136 条直接证据。没有证据的关系仍为未知。

四条规则只从网络中的显式事实推导功能角色：

* 吃某种动物的动物是捕食者；
* 被其他动物吃的动物是猎物；
* 同时取食植物和动物（或食物）的动物是杂食者。

捕食者、猎物和杂食者的查询结果为 `inferred`；羊、牛、虫、兔、鹿的植食者证据为
`direct`。实体元数据中的类别只用于构建验收，`concept/answerer.py` 运行时不读取这些
类别来决定答案，也不会自动把“吃”“追”等关系当成传递关系。

构建并验证扩展知识库和网络：

```bash
python data/build\_expanded\_domain.py
python data/build\_expanded\_verbalizer.py
```

输出包括：

* `data/mcs\_kb\_expanded.json`：扩展知识库；
* `data/concept\_network\_expanded.json`：32 个概念、136 条直接证据和 4 个规则神经元；
* `data/expanded\_domain\_validation.json`：事实与 18 个预期动物角色的验收结果；
* `data/expanded/`：按问题组切分的润色训练、验证、测试数据及 169-token 词表。

扩展词表与旧词表不同，因此使用 `--from-scratch` 训练独立的 831,360 参数润色器，
不读取或覆盖旧预训练模型：

```bash
python train\_sft.py --from-scratch --stage verbalizer \\
  --tokenizer data/expanded/tokenizer.json \\
  --train-data data/expanded/verbalizer\_train.jsonl \\
  --validation-data data/expanded/verbalizer\_validation.jsonl \\
  --epochs 50 --patience 8 --batch-size 8 --learning-rate 2e-4 \\
  --output checkpoints/mcs\_expanded\_verbalizer.pt
```

概念网络主导模式下，完整对话历史只供概念回答器解析指代；小模型仅读取当前问题和
网络给出的标准答案。实体、极性、列表完整性或未知状态不合格时，最终回答回退到
标准答案：

```bash
python chat\_verbalizer.py --concept-primary --kb data/mcs\_kb\_expanded.json --template-only
python chat\_verbalizer.py --concept-primary --kb data/mcs\_kb\_expanded.json --temperature 0
python chat\_verbalizer.py --concept-primary --kb data/mcs\_kb\_expanded.json \\
  --prompt "小猫是捕食者吗？" --show-decision
```

独立测试集评估：

```bash
python data/evaluate\_expanded\_verbalizer.py
python -m unittest discover -s tests -v
```

当前训练检查点在 62 个未参与训练的独立测试问题上，以贪心生成直接通过 52 题，
10 题回退，直接接受率为 **83.87%**；回退后的 62 个最终答案全部通过校验。按类型看，
23 个二元关系问题全部直接通过，主要回退集中在未知属性和完整列表表达。详细候选、
标准答案及分类型统计见 `data/expanded/evaluation.json`。全部 50 项自动化测试覆盖原
内核、实时影子、扩展领域、规则推导、多轮指代、校验器和命令行模式。

### 可选短句情绪反应与随机语调库

`emotion\_verbalizer.py` 是独立实验路径，不改变原对话程序。反应方式分为平静、喜悦、
惊讶、恐惧、赞叹、厌恶六类。`concept/emotion\_phrases.py` 为每类保存 20 个语调框架，
共 120 个普通反应框架；平静状态也有“嗯”“对”“是的”“按现有信息”等变化，不再只
重复标准答案。程序随机调用框架，并可由用户显式指定反应。例如强大能力默认引发赞叹，
亲和属性引发喜悦，捕食关系可以引发恐惧，信息空缺保持平静。

默认模式只使用语调库和概念网络，不导入 PyTorch，也不需要模型检查点。旧命令中的
`--template-only` 仍可使用，含义与默认模式相同；只有显式加入 `--use-model` 才加载
小模型润色普通事实回答。`--seed` 可固定随机语调和自动偏好，便于测试与复现：

```bash
python emotion\_verbalizer.py --prompt "小猫吃老鼠吗？" --show-decision
python emotion\_verbalizer.py --prompt "小鹿敏捷吗？" --emotion praise --seed 7
python emotion\_verbalizer.py --prompt "老虎强壮吗？" --template-only
python emotion\_verbalizer.py --use-model --prompt "老虎强壮吗？" --show-decision
```

“你喜欢虫子吗？”等第二人称偏好问题会在事实回答和多轮指代之前单独识别，不再解释为
饮食或捕食问题。喜欢与厌恶各有 20 个框架，可形成“喜欢！喜欢！我太喜欢虫子了！”
或“可怕可怕！虫子太恶心了。”等回答。自动模式第一次询问某动物时选择喜悦或厌恶，
同一会话内对该动物的立场保持一致，但措辞仍可随机变化；显式指定平静则表示没有特别
喜好。这些只是声明为模拟的反应和偏好，不是知识库事实，不自动写回网络，也不主张模型
具有真实情绪或真实喜好。

原有神经实验保持不变。`data/build\_emotion\_verbalizer.py` 从概念网络实际回答构造
139 个问题、287 个问题—反应组合，共 861 条短句样本；训练／验证／测试分别为
513／177／171 条，最长模型输入为 116 token。需要重训旧神经基线时运行：

```bash
python data/build\_emotion\_verbalizer.py
python train\_sft.py --from-scratch --stage verbalizer \\
  --tokenizer data/emotion/tokenizer.json \\
  --train-data data/emotion/emotion\_train.jsonl \\
  --validation-data data/emotion/emotion\_validation.jsonl \\
  --block-size 256 --epochs 50 --patience 8 --batch-size 8 \\
  --learning-rate 2e-4 --output checkpoints/mcs\_emotion\_verbalizer.pt
python data/evaluate\_emotion\_verbalizer.py
```

该模型有 848,512 个参数，最佳验证损失为 0.3054。上一版三框架神经基线在 57 个按问题
隔离的测试反应组合中，39 个直接通过、18 个回退，接受率为 **68.42%**；回退后的 57 个
最终回答全部通过校验。这些数字只描述旧模型的独立测试，不冒充新随机语调库的测试结果。
语调库无需重新训练；其 120 个普通框架已逐一通过事实与情绪标记校验。

情绪叠加不是自由改写：普通事实回答最终仍须完整保留概念网络给出的标准事实句，并检查
类别、主客方向、否定极性、未知状态、必要实体、局部重复和反应词。小模型候选不合格时，
回退到本次随机选中的标准反应。全部 80 项自动化测试可通过
`python -m unittest discover -s tests -v` 运行。

### 关联权重、不确定表达与反应强度

概念之间的关联权重不是事实的 0／1 真值，而是 `(0, 2]` 范围内的联想强度，默认值为
1.0。知识库中的正事实和负事实都可以增加可选的 `weight` 字段，例如：

```json
{"subject": "虎", "relation": "具有", "object": "强壮", "weight": 1.8}
```

`ConceptNetworkAdapter.from\_kb()` 会读取该字段；`data/build\_corpus.py --validate-only`
会拒绝非数值、非有限值及超出范围的权重。已有 `strengthen()`、`weaken()` 和时间衰减
行为保持独立，权重不进入 Horn 规则的真值计算。

对话层将原始权重除以 2 并截断到 `\[0, 1]`，仅用于表达分档：归一化值小于 0.25 为较弱，
大于等于 0.25 且小于 0.75 为中等，达到 0.75 为较强，对应原始权重的主要分界点 0.5 和 1.5。
平静、平稳语调使用较缓和的框架，中等权重使用一般情绪框架，较强关联才使用“太可怕了”
“太精彩了”等强烈框架。平静反应本身不会为了配合权重而变得激烈。

对于未知属性、类别或关系，系统只查看相同主语／关系、相同宾语／关系或相同参与者之间的
**已有相关边**，取最大权重作为联想显著性；它不会给未知命题创建事实边。表达示例如下：

```text
知识库没有记录小鱼是否胆小。相关概念的联想较强，可能存在，也可能不存在，但不能据此定论。
```

这里“没有记录”只描述知识状态，“可能存在，也可能不存在”仍表示未知。高权重不会把未知
改成肯定，不会把显式否定改成不确定，也不会输出未经校准的百分比概率。`--show-decision`
会显示原始权重、归一化值、分档、语调强度和权重依据，便于教学检查。

Step 7: Run verification experiments
bash
python experiments/exp\_a\_sentence\_strength.py
python experiments/exp\_b\_semantic\_distance.py
python experiments/exp\_c\_construction\_frequency.py
python experiments/exp\_d\_learning\_curve.py
Each experiment prints a table comparing a cognitive model's predictions
with the miniature LLM's behavior.

What the Experiments Show
Experiment	Cognitive Model	What It Tests
A	Conceptual triangle	Sentence strength vs. model perplexity
B	Spreading activation	Semantic distance vs. representation similarity
C	Construction grammar	Construction frequency vs. perplexity
D	Language acquisition	Learning curve shape vs. child development
Experiment A: Sentence Strength
The conceptual triangle model assigns each sentence a sentence strength
based on how well its constituents are connected through attribute transfer.
The experiment correlates sentence strength with the miniature LLM's
perplexity on the same sentences. A negative correlation indicates that
sentences judged as more meaningful by the cognitive model are easier for the
LLM to predict.

Experiment B: Semantic Distance
The spreading activation model assigns a semantic distance to each pair
of words based on their distance in a semantic network. The experiment
correlates this distance with the cosine similarity of the LLM's internal
representations for the same word pairs.

Experiment C: Construction Frequency
Usage-based construction grammar predicts that high-frequency constructions
are processed more fluently. The experiment correlates construction frequency
in the training corpus with the LLM's average perplexity on sentences
instantiating each construction.

Experiment D: Learning Curve
Child language acquisition proceeds through distinct developmental stages.
The experiment trains the LLM on subsets of the corpus of increasing size
and records validation perplexity for each subset, revealing the shape of the
learning curve.

Configuration
All hyperparameters are defined in config.py. The key parameters are:

Parameter	Default	Description
block\_size	128	Context length in tokens
n\_layer	4	Number of Transformer blocks
n\_head	4	Number of attention heads
n\_embd	128	Embedding dimension
batch\_size	8	Pretraining batch size
learning\_rate	3e-4	Peak pretraining learning rate
max\_iters	500	Maximum pretraining iterations; early stopping is enabled
temperature	0.3	Sampling temperature for generation
top\_k	10	Top-k sampling for generation
To increase the model's capacity, increase n\_layer, n\_head, and n\_embd.
A standard configuration (n\_layer=6, n\_head=6, n\_embd=384,
block\_size=256) yields approximately 10.6 million parameters and trains in
under an hour on a GPU.

Hardware Requirements
Component	Minimum	Recommended
Python	3.8+	3.10+
RAM	8 GB	16 GB
GPU	Not required	2 GB+ VRAM
Disk space	500 MB	1 GB
Operating system	Windows, macOS, Linux	Any
The model runs on CPU without any specialized hardware. A GPU speeds up
training but is not required.

Troubleshooting
OMP: Error #15 on Windows
Add os.environ\['KMP\_DUPLICATE\_LIB\_OK'] = 'TRUE' at the top of train.py
and generate.py, before importing PyTorch. See Step 2 above.

SyntaxError: invalid syntax in config.py
If line 2 of any file contains ---, remove it. This is a Markdown
separator that should not appear in Python source files.

ModuleNotFoundError: No module named 'torch'
Install PyTorch:

bash
pip install torch numpy
FileNotFoundError: Corpus not found
Run the corpus generator first:

bash
python data/build\_corpus.py
FileNotFoundError: checkpoints/mini\_llm.pt
Train the model first:

bash
python train.py
git branch shows error: cannot spawn less
Disable Git's pager:

bash
git config --global core.pager cat
Reproducing Book Results
To reproduce the exact results reported in Chapter 3:

Use the default configuration in config.py.

Set seed = 1337 (already the default).

Run python train.py to completion.

Run each experiment script in experiments/.

Small variations in results may occur due to hardware differences and
non-determinism in GPU operations. The qualitative patterns reported in the
book should be robust across runs.

Extending the Repository
The code is designed to be modified. Common extensions:

Change the domain. Curate entities, states, and facts in data/mcs\_kb.json,
then rerun build\_pretrain.py, build\_dialogues.py, and build\_tokenizer.py.
Do not introduce facts only in a generator: the knowledge base is the single
source of truth. The shared tokenizer adapts to all resulting text.

Add experiments. Create a new script in experiments/. Import
MiniLLM, CharTokenizer, and the relevant helpers from model/ and
train.py.

Train a larger model. Increase n\_layer, n\_head, and n\_embd in
config.py. Expect longer training times and larger memory requirements.

Add tools or agents. The generate.py script can be extended into a
simple agent by adding a tool-calling loop, as described in Chapter 6.

Related Chapters
This repository is part of a larger book project. Related repositories:

Chapter 4: Qwen3-4B local deployment (see the book for details)

Chapter 6: Minimal reasoning agent

Chapter 7: Multi-agent collaboration

Chapter 8: Multi-agent mathematical problem solving

Citation
If you use this code in academic work, please cite:

Cheng, Z. (2026). The Principles of Large Language Models and Their
Construction: A Comparative Study Based on Linguistics and Cognitive
Psychology. Scientific Research Publishing. December. DOI: 10.4236/9798895073262.
ISBN: 979-8-89507-476-3

License
This project is released under the [MIT License](LICENSE). You are free to use,
modify, and distribute the code for any purpose, including commercial use,
provided that the original copyright notice is retained.

Contact
For questions, corrections, or suggestions, please open an issue on GitHub:

https://github.com/gzchengzhi/animals/issues

Acknowledgments
The architecture of this miniature LLM and animals is inspired by Andrej Karpathy's
NanoGPT and by the original Transformer paper (Vaswani et al., 2017). The
Mini Chinese Language System corpus is based on the conceptual triangle model
proposed in the author's earlier work on computational linguistics.

