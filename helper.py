import torch
import pickle

model = pickle.load(open('model.pkl', 'rb'))
tokenizer = pickle.load(open('tokenizer.pkl', 'rb'))
MAX_LENGTH = 256


id2label = {0: 'negative', 1: 'positive'}
def predict_sentiment(text):
  inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=MAX_LENGTH)
  model.eval()
  with torch.no_grad():
    logits = model(**inputs).logits
  probs = torch.softmax(logits, dim=1)[0]
  pred_id = torch.argmax(probs).item()
  return {
      'label': id2label[pred_id],
      'confidence': round(probs[pred_id].item(), 4)
  }

# reviews = [
#     "This movie was absolutely fantastic. Brilliant acting and a gripping story.",
#     "I hated this film. It was boring, too long, and badly written.",
#     "It was okay — some good moments, but overall forgettable.",
# ]
# for r in reviews:
#   print(predict_sentiment(r), '->', r[:60], '...')