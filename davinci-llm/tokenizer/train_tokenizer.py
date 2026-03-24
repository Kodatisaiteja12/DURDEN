import sentencepiece as spm
import os

# Get project root directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Paths
input_file = os.path.join(BASE_DIR, "data", "raw", "tokenizer_data.txt")
model_prefix = os.path.join(BASE_DIR, "tokenizer", "davinci_tokenizer")
vocab_size = 311

# Train tokenizer
spm.SentencePieceTrainer.train(
    input=input_file,
    model_prefix=model_prefix,
    vocab_size=vocab_size,
    character_coverage=1.0,
    model_type="bpe"
)

print("Tokenizer training complete!")
