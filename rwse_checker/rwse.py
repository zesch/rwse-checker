import csv
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from transformers import AutoTokenizer, pipeline

logger = logging.getLogger(__name__)

T_SENTENCE = 'de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Sentence'
T_RWSE = 'de.tudarmstadt.ukp.dkpro.core.api.anomaly.type.RWSE'
T_TOKEN = 'de.tudarmstadt.ukp.dkpro.core.api.segmentation.type.Token'

MASK = "__MASK__"

# Maximum number of masked sentences sent through the model at once
BATCH_SIZE = 32

class RWSE_Checker:

    def __init__(
        self,
        model_name: str,
        confusion_sets: Union[str, Path, List[List[str]]],
        case_sensitive: bool = False,
        gpu: int = -1
    ) -> None:
        """
        :param model_name: Name of the transformer model to use.
        :param confusion_sets: Either a file path (str or Path) to a CSV-like file (comma separated),
                              or a list of lists of strings.
        :param case_sensitive: If False, tokens, confusion sets and sentences are lowercased.
        :param gpu: GPU device id (-1 for CPU).
        """
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.gpu = gpu
        self.case_sensitive = case_sensitive
        self.confusion_sets = self._load_confusion_sets(confusion_sets)
        self.__mask_token = self._mask_token()
        self.pipe = pipeline(
            "fill-mask", model=self.model_name, tokenizer=self.tokenizer, device=self.gpu
        )

    def __str__(self) -> str:
        # Show up to 5 keys from confusion sets for readability
        keys_preview = list(self.confusion_sets.keys())[:5]
        total_keys = len(self.confusion_sets)
        
        return (
            f"RWSE_Checker(model='{self.model_name}', "
            f"gpu={self.gpu}, "
            f"mask_token='{self.__mask_token}', "
            f"confusion_set_keys={keys_preview}"
            + (f", ... ({total_keys} total)" if total_keys > 5 else "")
            + ")"
        )

    def __repr__(self) -> str:
        # More developer-oriented; show all main attributes in code-like format
        keys_preview = list(self.confusion_sets.keys())[:5]
        total_keys = len(self.confusion_sets)
        
        return (
            f"<RWSE_Checker(model_name={self.model_name!r}, "
            f"gpu={self.gpu}, "
            f"mask_token={self.__mask_token!r}, "
            f"confusion_set_keys={keys_preview}"
            + (f", ... ({total_keys} total)" if total_keys > 5 else "")
            + ")>"
        )

    def _process_confusion_set(self, conf_set: List[str]) -> Dict[str, List[str]]:
        if self.case_sensitive:
            cleaned_set = [item.strip() for item in conf_set if item.strip()]
        else:
            cleaned_set = [item.strip().lower() for item in conf_set if item.strip()]

        if len(cleaned_set) < 2:
            raise ValueError("Each confusion set must have at least two items.")
        # Drop duplicates (e.g. "Three,three" after lowercasing), keeping the order
        cleaned_set = list(dict.fromkeys(cleaned_set))
        return {word: cleaned_set for word in cleaned_set}

    def _load_confusion_sets(
            self,
            data: Union[str, Path, List[List[str]]]
    ) -> Dict[str, List[str]]:
        """
        Loads confusion sets from file or list. Blank lines in files are ignored.
        A word occurring in several sets can be confused with the members of all of them.

        :param data: File path (str or Path) or list of lists.
        :return: Dictionary mapping word to its confusion set.
        """
        if isinstance(data, (str, Path)):
            with open(data, 'r', encoding='utf-8', newline='') as f:
                conf_sets = [row for row in csv.reader(f) if any(item.strip() for item in row)]
        elif isinstance(data, list):
            conf_sets = data
        else:
            raise TypeError("confusion_sets must be either a filepath (str/Path) or a list of lists.")

        result: Dict[str, List[str]] = {}
        for conf_set in conf_sets:
            for word, members in self._process_confusion_set(conf_set).items():
                result[word] = list(dict.fromkeys(result.get(word, []) + members))

        return result
    
    def _mask_token(self) -> str:
        """
        Returns the mask token for the loaded model.
        """
    
        # Check if the tokenizer has a mask_token
        if not hasattr(self.tokenizer, "mask_token") or self.tokenizer.mask_token is None:
            raise ValueError(
                f"The model '{self.model_name}' does not support masked language modeling ('fill-mask' task)."
            )
        
        return self.tokenizer.mask_token
        
    def replace_generic_mask(self, sentence: str) -> str:
        """
        Automatically replaces "__MASK__" with the correct mask token.
        :param sentence: Sentence containing "__MASK__" as placeholder for masking
        :return: Sentence with correct mask token
        """
        
        if MASK not in sentence:
            raise ValueError(f'Input sentence must contain {MASK} as placeholder.')

        # Replace generic placeholder with actual mask token
        masked_sentence = sentence.replace(MASK, self.__mask_token)

        return masked_sentence 
    
    # also called automatically within check, but might be useful to have exposed,
    # e.g. when wanting to show which tokens are in confusion sets without running the (costly) pipeline
    def in_confusion_sets(self, token) -> bool:
        if self.case_sensitive:
            return token in self.confusion_sets
        else:
            return token.lower() in self.confusion_sets

    def _normalize(self, token: str) -> str:
        return token if self.case_sensitive else token.lower()

    def _normalize_sentence(self, sentence: str) -> str:
        """Lowercases everything but the mask placeholder, unless case-sensitive."""
        if self.case_sensitive:
            return sentence
        # Split on the placeholder, as it may be attached to punctuation ("__MASK__.")
        lowered = MASK.join(part.lower() for part in sentence.split(MASK))
        return " ".join(lowered.split())

    def _target_id(self, word: str, masked_sentence: str) -> Tuple[Optional[int], bool]:
        """
        Finds the vocabulary id used to score a word at the mask position.
        :return: Tuple of (id, whether the word is split into subwords). A split word is represented by
        its first subword. The id is None if the model cannot represent the word at all.
        """
        # Many models (e.g. RoBERTa) use different ids for words with and without a preceding space
        before = masked_sentence[:masked_sentence.index(MASK)]
        prefix = " " if before[-1:].isspace() else ""
        ids = self.tokenizer.encode(prefix + word, add_special_tokens=False)
        if not ids or ids[0] == self.tokenizer.unk_token_id:
            return None, True
        return ids[0], len(ids) > 1

    def _score(self, tokens: List[str], masked_sentences: List[str]) -> List[List[Dict[str, Any]]]:
        """
        Scores the confusion sets of (normalized) tokens in the corresponding masked sentences.
        """
        results = []
        for start in range(0, len(tokens), BATCH_SIZE):
            sentences = masked_sentences[start:start + BATCH_SIZE]
            inputs = self.tokenizer(
                [self.replace_generic_mask(sentence) for sentence in sentences],
                return_tensors="pt", padding=True
            )
            is_mask = inputs["input_ids"] == self.tokenizer.mask_token_id
            if not bool((is_mask.sum(dim=1) == 1).all()):
                raise ValueError(f'Input sentence must contain {MASK} exactly once.')
            mask_positions = is_mask.int().argmax(dim=1)

            with torch.inference_mode():
                logits = self.pipe.model(**inputs.to(self.pipe.device)).logits
                rows = torch.arange(len(sentences), device=logits.device)
                probs = logits[rows, mask_positions.to(logits.device)].float().softmax(dim=-1).cpu()

            for token, sentence, sentence_probs in zip(tokens[start:start + BATCH_SIZE], sentences, probs):
                predictions = []
                for word in self.confusion_sets[token]:
                    target_id, is_split = self._target_id(word, sentence)
                    if target_id is None:
                        logger.warning("Word '%s' cannot be represented by the model; skipping it.", word)
                        continue
                    predictions.append({
                        "score": sentence_probs[target_id].item(),
                        "token": target_id,
                        "token_str": word,
                        "sequence": sentence.replace(MASK, word),
                        "oov_fallback": is_split,
                    })
                predictions.sort(key=lambda prediction: prediction["score"], reverse=True)
                results.append(predictions)
        return results

    def check(self, token: str, masked_sentence: str) -> List[Dict[str, Any]]:
        """
        Checks the given token in the context of the masked sentence.
        :param token: The token to check.
        :param masked_sentence: The sentence with a mask token in place of the token to check
        :return: List of predictions with their scores, best first. Words that are not in the model
        vocabulary are scored by their first subword and marked with "oov_fallback".
        """
        token = self._normalize(token)
        if not self.in_confusion_sets(token):
            logger.info("Token '%s' not found in confusion sets. Not running model.", token)
            return []

        return self._score([token], [self._normalize_sentence(masked_sentence)])[0]

    def check_sentence(self, tokens: List[str]) -> List[List[Dict[str, Any]]]:
        """
        Checks all tokens in the given sentence.
        :param tokens: List of tokens in the sentence.
        :return: List of lists of predictions with their scores, one for each token in a confusion set.
        """
        to_check = []
        masked_sentences = []
        for i, token in enumerate(tokens):
            if self.in_confusion_sets(token):
                to_check.append(self._normalize(token))
                # Mask by position, as the same word may occur more than once
                masked = ' '.join(tokens[:i] + [MASK] + tokens[i + 1:])
                masked_sentences.append(self._normalize_sentence(masked))
        return self._score(to_check, masked_sentences)

    def correct(self, token: str, masked_sentence: str, magnitude: float = 10) -> Tuple[str, float, bool]:
        """
        Suggests a correction (from the currently active confusion sets) for the given token in the context of the masked sentence.
        :param token: The token to check.
        :param masked_sentence: The sentence with a mask token in place of the token to check
        :param magnitude: The certainty threshold multiplier.
        :return: Tuple of (suggested correction, certainty, whether oov fallback was used). Returns the original token
        (lowercased unless case-sensitive) with a certainty of 0 if there is no better suggestion.
        The oov fallback is used if the token or the suggestion is not in the model vocabulary and
        was scored by its first subword only, which makes the result less reliable.
        Certainty here expresses the log-ratio. 
        So a certainty of 1 means that the result is ten times bigger than the original. 
        A certainty of 2 means the result is one hundred times bigger, etc.
        """
        token = self._normalize(token)
        results = self.check(token, masked_sentence)

        target = next((result for result in results if result["token_str"] == token), None)
        if target is None:
            return token, 0.0, False

        best = results[0]
        target_score = target["score"]
        if best["score"] <= target_score or best["score"] <= target_score * magnitude:
            return token, 0.0, target["oov_fallback"]

        # Certainty: order-of-magnitude difference compared to original
        if target_score > 0:
            certainty = math.log10(best["score"]) - math.log10(target_score)
        else:
            certainty = math.inf
        return best["token_str"], certainty, target["oov_fallback"] or best["oov_fallback"]


if __name__ == "__main__":
    rwse = RWSE_Checker(
        confusion_sets=[['their','there'],['to','too','two']], 
        model_name="bert-base-uncased"
    )
    print(rwse)
    token = "there"
    masked_sentence = "I want to buy __MASK__ cars."
    for res in rwse.check(token, masked_sentence):
        print(f"Prediction: {res['token_str']} | Score: {res['score']:.6f}")
