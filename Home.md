# YATO: Yet Another deep learning based Text analysis Open toolkit

**YATO**, an open-source Python library for text analysis. In particular, **YATO** focuses on sequence labeling and sequence classification tasks, including extensive fundamental NLP tasks such as part-of-speech tagging, chunking, NER, CCG supertagging, sentiment analysis, and sentence classification. **YATO** can design both specific RNN-based and Transformer-based through user-friendly configuration and integrating the SOTA pre-trained language models, such as BERT.

Its previous version called NCRF++ has been accepted as a demo paper by ACL 2018. The in-depth experimental report based on NCRF++ was accepted as the best paper by COLING 2018. Compared with NCRF++, the highlight of **YATO** is the support for Pre-trained Language Model and sentence classification tasks.
## Quick Links

- [Introduction](#introduction)
  - [Getting Started](#Quick-Start:-Develop-YATO-model-in-10-lines)
  - [Configurations](Configurations.md)
    - [Train Configuration Parameters](Configurations.md#Train-Configuration-Parameters)
    - [Decode Configuration Parameters](Configurations.md#Decode-Configuration-Parameters)
  - [YATO model](YATO-model.md)
    - [YATO Function](YATO-model.md#YATO-Function)
    - [Source Code](YATO-model.md#Source-Code)
  - [Model](Model.md)
    - [CharbiGRU](Model.md#CharbiGRU)
    - [CharbiLSTM](Model.md#CharbiLSTM)
    - [Classification Head](Model.md#Classification-Head)
    - [CRF](Model.md#CRF)
    - [Custom Model](Model.md#Custom-Model)
    - [Transformers](Model.md#Transformers)
    - [Classification Head](Model.md#Classification-Head)
    - [CRF](Model.md#CRF)
    - [Custom Model](Model.md#Custom-Model)
    - [Transformers](Model.md#Transformers)
    - [Sentence Classification](Model.md#Sentence-Classification)
    - [Sequence Labeling](Model.md#Sequence-Labeling)
    - [Word Representation](Model.md#Word-Representation)
    - [Word Sequence](Model.md#Word-Sequence)
  - [Utils](Utils.md)
    - [Alphabet](Utils.md#Alphabet)
    - [Data](Utils.md#Data)
    - [Functions](Utils.md#Functions)
    - [Metric](Utils.md#Metric)
    - [Tag-Scheme Converter](Utils.md#Tag-Scheme-Converter)
    - [Text Attention](Utils.md#Text-Attention)

## Quick Start: Develop YATO model in 10 lines

### Installation
We provide an easy way to use the toolkit **YATO** from PyPI

```python
pip install ylab-yato
```

Or directly install it from the source code


```python
git clone https://github.com/jiesutd/YATO.git
```
### Train

```python
from yato import YATO
model = YATO(configuration file)
model.train()
```

### Decode

```python
from yato import YATO
decode_model = YATO(configuration file)
result_dict = decode_model.decode()
```

