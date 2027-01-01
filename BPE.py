import regex
from collections import Counter
PAT = regex.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

def text_to_ids(text):
    token_ids = list(text.encode("utf-8"))
    return token_ids

def ids_to_text(token_ids):
    text = bytes(token_ids).decode("utf-8")
    return text

def pretokenize(text):
    return PAT.findall(text)

def build_word_freqs(pretokenize_text):
    word_freqs = Counter(pretokenize_text)
    word_freqs_new = {}
    for k,v in word_freqs.items():
        word_freqs_new[tuple(text_to_ids(k))] = v
    return word_freqs_new

def count_pairs(word_freqs):
    counts = Counter()
    for k,v in word_freqs.items():
        for pair in zip(k,k[1:]):
            counts[pair] +=v
    return counts

def merge_word(token_ids,pair,substitute_id):
    i=0
    new_ids = []
    while i< len(token_ids):

        if   i+1<len(token_ids) and (token_ids[i],token_ids[i+1]) == pair:
            new_ids.append(substitute_id)
            i+=2
        else:
            new_ids.append(token_ids[i])
            i+=1
    return tuple(new_ids)

def train_bpe(word_freqs,num_merges):
    merges = {}
    new_id = 256
    
    
    for i in range(num_merges):
        counts = count_pairs(word_freqs)
        if  not counts:
            break
        else:
            
            pair = max(counts,key=lambda x: (counts[x], x))
        new_word_freqs = Counter()
        for k,v in word_freqs.items():
            new_word_freqs[merge_word(k,pair,new_id)] += v
        word_freqs = new_word_freqs
        merges[pair] = new_id
        new_id +=1
    return merges

def build_vocab(merges):
    vocab = {}
    for i in range(256):
        vocab [i] = bytes([i])
    for k,v in merges.items():

        vocab[v] = vocab[k[0]] + vocab[k[1]]
    return vocab

def encode_text(new_text,merges):
    token_ids = []
    pretokenize_text = pretokenize(new_text)
    for chunk in pretokenize_text:
        word = tuple(text_to_ids(chunk))
        for k,v in merges.items():
            word=merge_word(word,k,v)
        token_ids.extend(word)
    return token_ids

def decode_text(token_ids,vocab):
    byte = []
    for token_id in token_ids:

        byte.append(vocab[token_id])
    byte = b"".join(byte)
    text=byte.decode("utf-8", errors="replace")
    return text

