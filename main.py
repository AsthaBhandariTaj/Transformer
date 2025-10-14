import torch
from models.embeddings import Embedding, PositionalEncoding

def run_embedding_and_attention_tests():
    d_model = 10
    h = 2
    seq_len = 5
    batch_size = 4 
    vocab_size = 10

    input_tokens_ids = torch.randint(1, 10,(1,10))
    print(f"Start: Input shape is {input_tokens_ids}")

    try:
       token_emb = Embedding(d_model = d_model, vocab_size= vocab_size)
       x = token_emb.forward(input_tokens_ids)
       print(x)
    
    except Exception as e:
        print(f"The error is: {e}")

if __name__ == "__main__":
    run_embedding_and_attention_tests()
