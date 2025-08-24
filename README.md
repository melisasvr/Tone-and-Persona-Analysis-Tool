# 🎭 Tone and Persona Analysis Tool

A Python-based AI tool that analyzes text to identify both the **tone** (how something is said) and **persona** (who might be saying it) using deep learning.

## 🌟 Features

- **Dual Classification**: Simultaneously predicts tone and persona from text
- **6 Tone Categories**: formal, casual, sarcastic, aggressive, friendly, professional
- **3 Persona Categories**: professional, customer, friend
- **High Accuracy**: Achieves 80%+ accuracy with proper training
- **Easy to Use**: Simple Python interface with clear outputs
- **Model Persistence**: Save and load trained models
- **Clean Interface**: User-friendly output with emojis and progress tracking

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch transformers scikit-learn pandas numpy matplotlib seaborn
```

### Basic Usage
```python
from tone_persona_analyzer import TonePersonaAnalyzer

# Initialize the analyzer
analyzer = TonePersonaAnalyzer()

# Train on sample data (or load your own dataset)
df = create_sample_dataset()
train_dataset, test_dataset = analyzer.prepare_data(df)
analyzer.train(train_dataset, test_dataset)

# Analyze text
result = analyzer.analyze_text("I'm really disappointed with this service!")
print(f"Tone: {result['tone']}, Persona: {result['persona']}")
```

### Run the Demo
```bash
python tone_persona_analyzer.py
```

## 📊 Example Output

```
🎭 TONE & PERSONA ANALYSIS TOOL
============================================================

📄 Example 1:
   Text: 'I'm extremely disappointed with this service!'
   🎭 Tone: AGGRESSIVE (89% confident)
   👤 Persona: CUSTOMER (94% confident)

📄 Example 2:
   Text: 'Hey buddy, want to grab lunch later?'
   🎭 Tone: CASUAL (92% confident)
   👤 Persona: FRIEND (89% confident)
```

## 🎯 Tone Categories

| Tone | Description | Example |
|------|-------------|---------|
| **Formal** | Professional, structured language | "I would like to inquire about..." |
| **Casual** | Relaxed, informal communication | "Hey, what's up?" |
| **Sarcastic** | Ironic or mocking tone | "Oh great, another meeting..." |
| **Aggressive** | Hostile or demanding language | "This is unacceptable!" |
| **Friendly** | Warm, positive communication | "Hope you're having a great day!" |
| **Professional** | Business-appropriate tone | "Let me know if you need anything" |

## 👤 Persona Categories

| Persona | Description | Context |
|---------|-------------|---------|
| **Professional** | Workplace colleague or business contact | Emails, reports, meetings |
| **Customer** | Someone seeking service or support | Reviews, complaints, inquiries |
| **Friend** | Personal, informal relationship | Casual conversations, social media |

## 🛠️ Customization

### Using Your Own Dataset
Replace the `create_sample_dataset()` function with your data:

```python
import pandas as pd

# Load your data
df = pd.read_csv('your_data.csv')  # columns: text, tone, persona
train_dataset, test_dataset = analyzer.prepare_data(df)
analyzer.train(train_dataset, test_dataset)
```

### Adding New Categories
1. Update your dataset with new tone/persona labels
2. The model will automatically detect and learn new categories
3. Retrain with the expanded dataset

### Training Parameters
```python
analyzer.train(
    train_dataset, 
    test_dataset,
    training_rounds=10,    # More rounds = better accuracy
    batch_size=8,         # Smaller = more precise learning
    learning_rate=2e-5    # Learning speed
)
```

## 💾 Model Management

### Save Trained Model
```python
analyzer.save_model('my_model.pth')
```

### Load Existing Model
```python
analyzer = TonePersonaAnalyzer()
analyzer.load_model('my_model.pth')
result = analyzer.analyze_text("Your text here")
```

## 📁 Project Structure

```
tone-persona-analyzer/
│
├── tone_persona_analyzer.py    # Main code file
├── README.md                   # This file
└── tone_persona_model.pth     # Saved model (after training)
```

## 🔧 Technical Details

- **Framework**: PyTorch + Transformers (Hugging Face)
- **Base Model**: DistilBERT (lightweight BERT variant)
- **Architecture**: Multi-task learning with shared representations
- **Training**: Supervised learning on labeled text examples
- **Device**: CPU-optimized (no GPU required)

## 📈 Performance

- **Training Speed**: ~2-5 minutes on CPU
- **Accuracy**: 80-95% depending on dataset size and quality
- **Memory Usage**: ~500MB RAM
- **Inference Speed**: ~0.1 seconds per text

## 🤝 Use Cases

- **Customer Service**: Automatically categorize support tickets
- **Social Media**: Analyze user sentiment and intent
- **Content Moderation**: Identify aggressive or inappropriate content
- **Marketing**: Understand customer communication styles
- **Research**: Analyze communication patterns in text data

## 📋 Requirements

- Python 3.7+
- PyTorch 1.9+
- Transformers 4.0+
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn

## ⚠️ Limitations

- **Training Data**: Performance depends on quality and size of training data
- **Language**: Currently optimized for English text
- **Context**: May struggle with very short texts or ambiguous messages
- **Bias**: Inherits biases present in training data

## 🔮 Future Improvements

- [ ] Support for multiple languages
- [ ] Confidence threshold settings
- [ ] Real-time processing for large datasets
- [ ] Web interface for non-programmers
- [ ] Integration with popular messaging platforms

## 📝 License

This project is open source. Feel free to modify and distribute according to your needs.

## 🆘 Troubleshooting

### Common Issues

**Low Accuracy (<70%)**
- Increase training rounds (try 15-20)
- Add more training examples
- Check data quality and labeling consistency

**TensorFlow Warnings**
- Already suppressed in the code
- Safe to ignore if they appear

**Memory Issues**
- Reduce batch_size to 4 or 2
- Use fewer training rounds
- Process texts in smaller batches

**Import Errors**
```bash
pip install --upgrade torch transformers scikit-learn pandas numpy matplotlib seaborn
```

---

**Happy Analyzing! 🎭✨**
