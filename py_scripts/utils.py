import pandas as pd


def count_keyword_in_text(text, keyword):
    if pd.isna(text):
        return 0
    
    total = 0
    keyword_lower = keyword.lower()
    for pair in text.split(','):
        if ':' in pair:
            word, count = pair.split(':')
            if word.lower() == keyword_lower:
                total += int(count)
    return total


def count_weighted_keywords(text, word_weights):
    if pd.isna(text):
        return 0
    
    total = 0
    for pair in text.split(','):
        if ':' in pair:
            word, count = pair.split(':')
            word_lower = word.lower()
            if word_lower in word_weights:
                total += word_weights[word_lower] * int(count)
    return total


def prepare_sentences_from_mxm(mxm):
    sentences = []
    
    for word_count_str in mxm['word_count_str']:
        if pd.isna(word_count_str):
            continue
        
        words = []
        for pair in word_count_str.split(','):
            if ':' in pair:
                word, _ = pair.split(':')
                words.append(word.lower())
        
        if words:
            sentences.append(words)
    
    return sentences