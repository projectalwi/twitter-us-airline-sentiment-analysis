---
language:
  - en
library_name: transformers
pipeline_tag: text-classification
tags:
  - sentiment-analysis
  - distilbert
  - twitter
  - airline
  - text-classification
---

# Twitter US Airline Sentiment Analysis

A fine-tuned DistilBERT model for classifying customer sentiment toward six major US airlines based on Twitter posts.

## Model Overview

This model is based on `distilbert/distilbert-base-uncased` and fine-tuned for three-class sentiment classification.

It predicts the following sentiment categories:

- **Negative:** Complaints, dissatisfaction, or unfavorable opinions.
- **Neutral:** Factual statements or opinions without clear positive or negative sentiment.
- **Positive:** Satisfaction, appreciation, or favorable opinions.

## Dataset

The model was developed using the Twitter US Airline Sentiment dataset, originally published by CrowdFlower.

- Original observations: 14,640 tweets
- Cleaned observations: 14,402 tweets
- Airlines covered: 6
- Sentiment categories: 3
- Original collection period: February 2015

## Model Performance

The baseline fine-tuned DistilBERT achieved the following performance on the test set:

| Metric | Score |
|---|---:|
| Accuracy | 85.21% |
| Macro F1-score | 80.66% |

### Classification Report

| Sentiment | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Negative | 0.90 | 0.92 | 0.91 |
| Neutral | 0.74 | 0.68 | 0.71 |
| Positive | 0.80 | 0.80 | 0.80 |

## Usage

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_name = "projectalwi/twitter-us-airline-sentiment-distilbert"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

model.eval()

def predict_sentiment(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=96
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    predicted_id = torch.argmax(probabilities, dim=1).item()

    return {
        "sentiment": model.config.id2label[predicted_id],
        "confidence": round(
            probabilities[0][predicted_id].item() * 100, 2
        )
    }

result = predict_sentiment(
    "I love the excellent service from this airline!"
)

print(result)
```

## Limitations

- The dataset contains tweets collected in 2015 and may not fully represent current airline customer experiences.
- The dataset has an imbalanced sentiment distribution.
- Neutral sentiment is more challenging to classify than negative sentiment.
- Informal expressions and ambiguous language may affect prediction performance.
- Model confidence represents the model's predicted probability and does not guarantee correctness.
- The test set was used in multiple model comparisons and experiments. Therefore, the reported performance should not be considered a fully independent final estimate.

## Model Information

- Base model: `distilbert/distilbert-base-uncased`
- Framework: PyTorch
- Library: Hugging Face Transformers
- Task: Sentiment Classification
- Number of labels: 3
- Maximum sequence length: 96

## Acknowledgements

This project was developed for educational and portfolio purposes.

The base model is provided by Hugging Face. The dataset was originally published by CrowdFlower on Kaggle.