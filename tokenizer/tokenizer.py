import json


class SimpleTokenizer:
    def __init__(
        self,
        vocab_path="tokenizer/vocab/vocab.json",
        max_length=64
    ):
        self.max_length = max_length

        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)

        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.cls_token = "<CLS>"

        self.pad_id = self.vocab[self.pad_token]
        self.unk_id = self.vocab[self.unk_token]
        self.cls_id = self.vocab[self.cls_token]

    def clean_text(self, text):
        text = text.lower().strip()
        text = " ".join(text.split())
        return text

    def tokenize(self, text):
        text = self.clean_text(text)
        return text.split()

    def encode(self, text):
        tokens = self.tokenize(text)

        token_ids = [self.cls_id]

        for token in tokens:
            token_ids.append(
                self.vocab.get(token, self.unk_id)
            )

        token_ids = token_ids[:self.max_length]

        attention_mask = [1] * len(token_ids)

        while len(token_ids) < self.max_length:
            token_ids.append(self.pad_id)
            attention_mask.append(0)

        return {
            "tokens": tokens,
            "token_ids": token_ids,
            "attention_mask": attention_mask
        }


if __name__ == "__main__":
    tokenizer = SimpleTokenizer()

    sample_text = "I feel lonely and abandoned"

    output = tokenizer.encode(sample_text)

    print(json.dumps(output, indent=4))