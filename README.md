# rwse-checker

Real-word spelling errors (RWSEs) pose special challenges for detection methods, as they ‘hide’ in the form of another existing word and in many cases even fit in syntactically.
rwse-checker is a modern Transformer-based implementation of earlier probabilistic methods based on confusion sets.
It detects RWSEs with a good balance between missing errors and raising too many false alarms. 
The confusion sets are dynamically configurable, allowing teachers to easily adjust which errors trigger feedback.

## Installation

Requires Python 3.11 or newer.

```
pip install rwse-checker   # or: uv add rwse-checker / poetry add rwse-checker
```

For development, clone the repository and use the tool of your choice:

| | install | run tests |
|---|---|---|
| uv | `uv sync` | `uv run pytest` |
| pip (>= 25.1) | `pip install -e . --group dev` | `pytest` |
| Poetry (>= 2.2) | `poetry install` | `poetry run pytest` |

## Example Usage

```python
from rwse_checker import RWSE_Checker

checker = RWSE_Checker(
    model_name="bert-base-uncased",
    confusion_sets=[['their','there'],['to','too','two']]  # or the path to a comma-separated file
)

# returns (suggestion, certainty, whether a word was not in the model vocabulary)
print(checker.correct("there", "I want to buy __MASK__ cars."))
print(checker.correct("too", "I want __MASK__ buy their cars."))
```
which yields
```
('their', 2.112848155924129, False)
('to', 5.380054309159413, False)
```

A certainty of 2 means that the suggestion is 10² times more likely than the original word.
See [example.py](rwse_checker/example.py) for more (run it with `python -m rwse_checker.example`).

## Citation
If you are using this tool, please cite
[Transformer-Based Real-Word Spelling Error Feedback with Configurable Confusion Sets](https://aclanthology.org/2025.bea-1.29/) (Zesch et al., BEA 2025)

The experimental code for this paper is found in [https://github.com/zesch/rwse-experiments](https://github.com/zesch/rwse-experiments)

```
@inproceedings{zesch-etal-2025-transformer,
    title = "Transformer-Based Real-Word Spelling Error Feedback with Configurable Confusion Sets",
    author = "Zesch, Torsten  and
      Gardner, Dominic  and
      Bexte, Marie",
    booktitle = "Proceedings of the 20th Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2025)",
    month = jul,
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.bea-1.29/",
    doi = "10.18653/v1/2025.bea-1.29",
    pages = "375--383",
    ISBN = "979-8-89176-270-1",
}
```
