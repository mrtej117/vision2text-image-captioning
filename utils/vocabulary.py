from collections import Counter
import json
import re

from config import FREQUENCY_THRESHOLD


class Vocabulary:
    """
    Builds a vocabulary from COCO captions and
    converts words into numerical IDs.
    """

    def __init__(self, frequency_threshold):
        self.frequency_threshold = frequency_threshold

        # Integer -> Word
        self.itos = {
            0: "<PAD>",
            1: "<SOS>",
            2: "<EOS>",
            3: "<UNK>"
        }

        # Word -> Integer
        self.stoi = {
            "<PAD>": 0,
            "<SOS>": 1,
            "<EOS>": 2,
            "<UNK>": 3
        }

    def tokenizer(self, text):
        """
        Convert text to lowercase, remove punctuation,
        and split it into words.
        """
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)
        return text.split()

    def build_vocabulary(self, captions):
        """
        Build the vocabulary from a list of captions.
        """
        word_counter = Counter()

        # Count word frequencies
        for caption in captions:
            tokens = self.tokenizer(caption)
            word_counter.update(tokens)

        # Start adding words after the special tokens
        index = len(self.itos)

        for word, count in word_counter.items():
            if count >= self.frequency_threshold:
                self.stoi[word] = index
                self.itos[index] = word
                index += 1

    def numericalize(self, text):
        """
        Convert a sentence into a list of integer IDs.
        Unknown words are replaced with <UNK>.
        """
        tokens = self.tokenizer(text)

        return [
            self.stoi[token] if token in self.stoi else self.stoi["<UNK>"]
            for token in tokens
        ]

    def save(self, filepath):
        """
        Save vocabulary to a JSON file.
        """
        data = {
            "stoi": self.stoi,
            "itos": {str(k): v for k, v in self.itos.items()}
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=4)

    def load(self, filepath):
        """
        Load vocabulary from a JSON file.
        """
        with open(filepath, "r") as f:
            data = json.load(f)

        self.stoi = data["stoi"]
        self.itos = {int(k): v for k, v in data["itos"].items()}


if __name__ == "__main__":

    captions = [
        "A dog is running",
        "A cat is sleeping",
        "The dog is playing"
    ]

    vocab = Vocabulary(FREQUENCY_THRESHOLD)

    vocab.build_vocabulary(captions)

    print("Word to Index (stoi):")
    print(vocab.stoi)

    print("\nIndex to Word (itos):")
    print(vocab.itos)

    print("\nNumericalized Caption:")
    print(vocab.numericalize("A dog is running"))

    # Save vocabulary
    vocab.save("vocab.json")

    # Load vocabulary
    new_vocab = Vocabulary(FREQUENCY_THRESHOLD)
    new_vocab.load("vocab.json")

    print("\nLoaded Vocabulary:")
    print(new_vocab.stoi)