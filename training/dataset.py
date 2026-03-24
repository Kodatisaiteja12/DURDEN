import torch
from torch.utils.data import Dataset
import sentencepiece as spm


class TextDataset(Dataset):
    def __init__(self, text_file, tokenizer_path, seq_len=16):
        self.seq_len = seq_len

        # Load tokenizer
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(tokenizer_path)

        # Read dataset file
        with open(text_file, "r", encoding="utf-8") as f:
            raw_text = f.read()

        self.samples = []

        # Split dataset into blocks (one example per block)
        blocks = [b.strip() for b in raw_text.split("\n\n") if b.strip()]

        for block in blocks:
            user_text = None
            response_text = None

            for line in block.splitlines():
                line = line.strip()

                if line.startswith("User:"):
                    user_text = line.replace("User:", "").strip()

                elif line.startswith("RESPONSE:"):
                    response_text = line.replace("RESPONSE:", "").strip()

            # Only keep valid samples
            if user_text and response_text:
                combined = f"User: {user_text}\nAssistant: {response_text}"
                self.samples.append(combined)

        if len(self.samples) == 0:
            raise ValueError("No valid samples found in dataset file.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text = self.samples[idx]

        # Tokenize
        tokens = self.sp.encode(text)

        # Ensure fixed length
        tokens = tokens[: self.seq_len + 1]

        x = torch.tensor(tokens[:-1], dtype=torch.long)
        y = torch.tensor(tokens[1:], dtype=torch.long)

        return x, y
