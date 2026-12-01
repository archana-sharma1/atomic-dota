"""Atomic Dota: experimental ML moderation extension (December 2026).
AI-assisted prototype; original moderation_demo.py remains unchanged.
Install: python -m pip install scikit-learn
Run: python ai_moderation.py
Optional real labelled CSV (text,label with binary 0/1 labels):
    python ai_moderation.py --csv comments.csv
Synthetic examples are smoke tests, not evidence of real-world quality.
"""
import argparse
import csv
import json
from time import perf_counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

CLEAN = ["Thanks for your help", "I disagree with your argument", "Great work on this post", "Can we discuss this tomorrow?", "Please review my code", "I enjoyed the discussion", "The weather is lovely", "That solution needs improvement", "I hate waiting for buses", "Report abuse to the moderator", "Welcome to our community", "Your explanation was useful", "The game was difficult", "Please stop sending messages", "I am studying for an exam", "Let us resolve this calmly", "The article discusses threats", "Could you clarify your point?", "Good luck with your project", "I appreciate your feedback"]
HARMFUL = ["You are an idiot", "Nobody likes you loser", "I will hurt you", "You are worthless", "Shut up you fool", "I hate you personally", "You deserve to suffer", "I will threaten you until you leave", "Everyone should bully you", "You are disgusting", "You stupid loser", "I will attack you", "Get lost you pathetic idiot", "You are a horrible person", "I want to hurt you", "You deserve abuse", "I will make you regret this", "Nobody wants you here", "You are ugly and worthless", "I will harass you every day"]

def load_data(path=None):
    if path:
        with open(path, encoding='utf-8-sig', newline='') as f:
            rows = [(r['text'].strip(), int(r['label'])) for r in csv.DictReader(f)]
    else:
        rows = [(x,0) for x in CLEAN] + [(x,1) for x in HARMFUL]
    unique = {}
    for text, label in rows:
        if not text or label not in (0,1):
            raise ValueError('Expected nonempty text and binary labels')
        key = ' '.join(text.casefold().split())
        if key in unique and unique[key][1] != label:
            raise ValueError('Conflicting duplicate labels')
        unique[key] = (text,label)
    x,y = zip(*unique.values())
    return list(x),list(y)

def train_models(x,y):
    word = make_pipeline(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True), LogisticRegression(max_iter=1000, random_state=42))
    char = make_pipeline(TfidfVectorizer(analyzer='char', ngram_range=(3,5), sublinear_tf=True), LogisticRegression(max_iter=1000, random_state=42))
    return word.fit(x,y),char.fit(x,y)

def route(text, word, char, threshold=0.75):
    """Use character model for uncertain word-model predictions."""
    probs = word.predict_proba([text])[0]
    if max(probs) >= threshold:
        return int(word.classes_[probs.argmax()]), 'word', float(max(probs))
    probs = char.predict_proba([text])[0]
    return int(char.classes_[probs.argmax()]), 'word+char', float(max(probs))

def evaluate(name, predict, x, y):
    start = perf_counter()
    predictions = [predict(t) for t in x]
    elapsed = (perf_counter()-start)*1000/len(x)
    p,r,f,_ = precision_recall_fscore_support(y,predictions,average='binary',zero_division=0)
    return dict(model=name, accuracy=round(accuracy_score(y,predictions),4), precision=round(p,4), recall=round(r,4), f1=round(f,4), latency_ms_per_text=round(elapsed,4), confusion_matrix=confusion_matrix(y,predictions,labels=[0,1]).tolist())

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv')
    parser.add_argument('--text')
    args = parser.parse_args()
    x,y = load_data(args.csv)
    a,b,c,d = train_test_split(x,y,test_size=.30,random_state=42,stratify=y)
    word,char = train_models(a,c)
    results = [evaluate('word TF-IDF',lambda t:int(word.predict([t])[0]),b,d),evaluate('character TF-IDF',lambda t:int(char.predict([t])[0]),b,d)]
    try:
        from moderation_demo import moderate_text
    except ImportError:
        print('Original moderation_demo.py unavailable; skipping keyword baseline.')
    else:
        results.insert(0,evaluate('original keyword baseline',lambda t:int(moderate_text(t).label!='clean'),b,d))
    for threshold in (.6,.75,.9):
        result = evaluate(f'cascade {threshold}',lambda t:route(t,word,char,threshold)[0],b,d)
        result['escalation_rate'] = sum(route(t,word,char,threshold)[1]=='word+char' for t in b)/len(b)
        results.append(result)
    print(json.dumps({'dataset': 'user CSV' if args.csv else 'synthetic smoke test','train_size':len(a),'test_size':len(b),'results':results},indent=2))
    if args.text:
        label,model,confidence = route(args.text,word,char)
        print(json.dumps({'model':model,'confidence_uncalibrated':confidence,'suggestion':'human review' if label or confidence<.75 else 'allow candidate'},indent=2))

if __name__ == '__main__':
    main()
