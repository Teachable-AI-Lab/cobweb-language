"""
vocab_tokenizer.py

A vocabulary-based tokenizer that maps string keys (attribute names and words)
to integer IDs for use with CobwebDiscreteTree, which requires
Mapping[int, Mapping[int, float]] instances.

Usage
-----
Building and saving during training::

    from vocab_tokenizer import VocabTokenizer

    tokenizer = VocabTokenizer()
    tokenizer.fit(instances)                    # build vocab from all instances
    encoded = tokenizer.encode_instance(inst)  # {int: {int: float}}
    tree.ifit(encoded)
    tokenizer.save("./models-saved/cobweb/tokenizer.json")

Loading and using during inference::

    tokenizer = VocabTokenizer.load("./models-saved/cobweb/tokenizer.json")
    encoded   = tokenizer.encode_instance(question_instance, add_if_missing=False)
    probs_int = tree.predict_probs(encoded, ...)
    probs_str = tokenizer.decode_probs(probs_int)   # {'anchor': {'word': prob, ...}, ...}
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Mapping, Optional


class VocabTokenizer:
    """Bidirectional string<->int mapper for Cobweb instance dicts.

    Maintains two independent ID spaces:
    * **Attributes** – the outer keys of an instance, e.g.
      ``'context-before'``, ``'context-after'``, ``'anchor'``.
    * **Words** – the inner keys (vocabulary items) such as
      ``'the'``, ``'and'``, ``'dressed'``.

    Separating the two namespaces keeps attribute IDs small and stable
    regardless of vocabulary growth.
    """

    # ------------------------------------------------------------------ #
    # Construction / initialisation                                        #
    # ------------------------------------------------------------------ #

    def __init__(self) -> None:
        # Attribute mappings
        self._attr2id: Dict[str, int] = {}
        self._id2attr: Dict[int, str] = {}
        self._next_attr_id: int = 0

        # Word / vocabulary mappings
        self._word2id: Dict[str, int] = {}
        self._id2word: Dict[int, str] = {}
        self._next_word_id: int = 0

    # ------------------------------------------------------------------ #
    # Vocabulary building                                                  #
    # ------------------------------------------------------------------ #

    def fit(self, instances: list[dict]) -> "VocabTokenizer":
        """Populate the vocabulary from a list of raw (string-keyed) instances.

        Parameters
        ----------
        instances:
            List of dicts produced by :func:`utility.get_instance` /
            :func:`utility.story2instances`, e.g.::

                {
                    'context-before': {'word': weight, ...},
                    'context-after':  {'word': weight, ...},
                    'anchor':         {'word': 1},
                }

        Returns
        -------
        self  (fluent interface)
        """
        for instance in instances:
            for attr, inner in instance.items():
                self._add_attr(attr)
                for word in inner:
                    self._add_word(word)
        return self

    def _add_attr(self, attr: str) -> int:
        """Register *attr* if unseen; return its integer ID."""
        if attr not in self._attr2id:
            aid = self._next_attr_id
            self._attr2id[attr] = aid
            self._id2attr[aid] = attr
            self._next_attr_id += 1
        return self._attr2id[attr]

    def _add_word(self, word: str) -> int:
        """Register *word* if unseen; return its integer ID."""
        if word not in self._word2id:
            wid = self._next_word_id
            self._word2id[word] = wid
            self._id2word[wid] = word
            self._next_word_id += 1
        return self._word2id[word]

    # ------------------------------------------------------------------ #
    # Public lookup helpers                                                #
    # ------------------------------------------------------------------ #

    def attr_id(self, attr: str) -> Optional[int]:
        """Return the integer ID for *attr*, or ``None`` if unknown."""
        return self._attr2id.get(attr)

    def id_attr(self, aid: int) -> Optional[str]:
        """Return the attribute name for integer *aid*, or ``None`` if unknown."""
        return self._id2attr.get(aid)

    def word_id(self, word: str) -> Optional[int]:
        """Return the integer ID for *word*, or ``None`` if unknown."""
        return self._word2id.get(word)

    def id_word(self, wid: int) -> Optional[str]:
        """Return the word string for integer *wid*, or ``None`` if unknown."""
        return self._id2word.get(wid)

    @property
    def vocab_size(self) -> int:
        """Number of distinct words in the vocabulary."""
        return self._next_word_id

    @property
    def attr_count(self) -> int:
        """Number of distinct attributes registered."""
        return self._next_attr_id

    # ------------------------------------------------------------------ #
    # Encoding / decoding                                                  #
    # ------------------------------------------------------------------ #

    def encode_instance(
        self,
        instance: dict,
        add_if_missing: bool = True,
    ) -> Dict[int, Dict[int, float]]:
        """Convert a string-keyed instance to an int-keyed instance.

        Parameters
        ----------
        instance:
            Raw instance dict, e.g.
            ``{'context-before': {'the': 0.5, ...}, 'anchor': {'word': 1}}``.
        add_if_missing:
            If ``True`` (default during training), unseen attributes and words
            are added to the vocabulary.  Set to ``False`` during inference to
            avoid polluting a fixed vocabulary; unknown keys are silently
            skipped.

        Returns
        -------
        Dict[int, Dict[int, float]]
            Instance suitable for ``CobwebDiscreteTree.ifit`` / ``predict_probs``.
        """
        encoded: Dict[int, Dict[int, float]] = {}
        for attr, inner in instance.items():
            if add_if_missing:
                aid = self._add_attr(attr)
            else:
                aid = self._attr2id.get(attr)
                if aid is None:
                    continue  # unknown attribute – skip

            inner_enc: Dict[int, float] = {}
            for word, weight in inner.items():
                if add_if_missing:
                    wid = self._add_word(word)
                else:
                    wid = self._word2id.get(word)
                    if wid is None:
                        continue  # OOV word – skip
                inner_enc[wid] = weight

            if inner_enc:  # only include non-empty attribute dicts
                encoded[aid] = inner_enc
        return encoded

    def decode_probs(
        self,
        probs: Mapping[int, Mapping[int, float]],
    ) -> Dict[str, Dict[str, float]]:
        """Convert an int-keyed probability dict back to string keys.

        Useful for interpreting the output of ``tree.predict_probs()``.

        Parameters
        ----------
        probs:
            ``{attr_id: {word_id: probability, ...}, ...}`` as returned by
            ``CobwebDiscreteTree.predict_probs``.

        Returns
        -------
        Dict[str, Dict[str, float]]
            Human-readable ``{'anchor': {'word': prob, ...}, ...}``.
        """
        decoded: Dict[str, Dict[str, float]] = {}
        for aid, inner in probs.items():
            attr = self._id2attr.get(int(aid))
            if attr is None:
                attr = f"__attr_{aid}__"
            inner_dec: Dict[str, float] = {}
            for wid, prob in inner.items():
                word = self._id2word.get(int(wid))
                if word is None:
                    word = f"__word_{wid}__"
                inner_dec[word] = prob
            decoded[attr] = inner_dec
        return decoded

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self, path: str) -> None:
        """Serialise the tokenizer to a JSON file at *path*.

        Parameters
        ----------
        path:
            Destination file path (created/overwritten).
        """
        data = {
            "word2id": self._word2id,
            "attr2id": self._attr2id,
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fout:
            json.dump(data, fout)
        print(f"[VocabTokenizer] Saved — {self.vocab_size} words, "
              f"{self.attr_count} attributes → {path}")

    @classmethod
    def load(cls, path: str) -> "VocabTokenizer":
        """Deserialise a tokenizer from a JSON file produced by :meth:`save`.

        Parameters
        ----------
        path:
            Path to the tokenizer JSON file.

        Returns
        -------
        VocabTokenizer
        """
        with open(path, "r", encoding="utf-8") as fin:
            data = json.load(fin)

        tok = cls()
        tok._word2id = {w: int(i) for w, i in data["word2id"].items()}
        tok._id2word = {int(i): w for w, i in data["word2id"].items()}
        tok._next_word_id = max(tok._word2id.values(), default=-1) + 1

        tok._attr2id = {a: int(i) for a, i in data["attr2id"].items()}
        tok._id2attr = {int(i): a for a, i in data["attr2id"].items()}
        tok._next_attr_id = max(tok._attr2id.values(), default=-1) + 1

        print(f"[VocabTokenizer] Loaded — {tok.vocab_size} words, "
              f"{tok.attr_count} attributes ← {path}")
        return tok
