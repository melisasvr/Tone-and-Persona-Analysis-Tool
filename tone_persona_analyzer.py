import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional
import json
import pickle
import warnings
import os
import logging

# Suppress ALL warnings and logs for cleaner output
warnings.filterwarnings('ignore')
logging.getLogger("transformers").setLevel(logging.ERROR)
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
logging.getLogger('tensorflow').disabled = True

# Sample dataset creation
def create_sample_dataset() -> pd.DataFrame:
    """Creates a sample dataset for demonstration purposes."""
    sample_data = [
        # Formal tone examples
        ("I would like to inquire about the status of my application.", "formal", "professional"),
        ("Please find attached the requested documentation.", "formal", "professional"),
        ("We regret to inform you that your request cannot be processed.", "formal", "professional"),
        ("I am writing to express my concern regarding this matter.", "formal", "customer"),
        
        # Casual tone examples
        ("Hey, what's up with my order?", "casual", "customer"),
        ("Thanks for getting back to me so quickly!", "casual", "friend"),
        ("No worries, we can figure this out later.", "casual", "friend"),
        ("Dude, that's awesome!", "casual", "friend"),
        
        # Sarcastic tone examples
        ("Oh great, another meeting that could have been an email.", "sarcastic", "professional"),
        ("Wow, what a brilliant idea that definitely hasn't been tried before.", "sarcastic", "professional"),
        ("Sure, because that worked so well last time.", "sarcastic", "friend"),
        ("Perfect, just what I needed today.", "sarcastic", "customer"),
        
        # Aggressive tone examples
        ("This is completely unacceptable and I demand a refund immediately!", "aggressive", "customer"),
        ("You need to fix this right now or I'm taking my business elsewhere!", "aggressive", "customer"),
        ("I can't believe how incompetent this service is!", "aggressive", "customer"),
        ("This is the worst customer service I've ever experienced!", "aggressive", "customer"),
        
        # Friendly tone examples
        ("I hope you're having a wonderful day!", "friendly", "friend"),
        ("Thank you so much for all your help with this project.", "friendly", "professional"),
        ("I really appreciate you taking the time to explain this to me.", "friendly", "customer"),
        ("You're absolutely right, and I'm grateful for your patience.", "friendly", "professional"),
        
        # Professional tone examples
        ("I would appreciate your feedback on the proposed timeline.", "professional", "professional"),
        ("Let me know if you need any additional information.", "professional", "professional"),
        ("I'll follow up on this by the end of the week.", "professional", "professional"),
        ("Thank you for bringing this to my attention.", "professional", "professional"),
    ]
    
    # Extend dataset with more examples for better training
    extended_data = sample_data * 10
    df = pd.DataFrame(extended_data, columns=['text', 'tone', 'persona'])
    return df

class TonePersonaDataset(Dataset):
    """Custom dataset for tone and persona classification"""
    
    def __init__(self, texts: List[str], tones: List[str], personas: List[str], 
                 tokenizer, max_length: int = 128):
        self.texts = texts
        self.tones = tones
        self.personas = personas
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        tone = self.tones[idx]
        persona = self.personas[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'tone': torch.tensor(tone, dtype=torch.long),
            'persona': torch.tensor(persona, dtype=torch.long)
        }

class TonePersonaModel(nn.Module):
    """Neural network for tone and persona classification"""
    
    def __init__(self, model_name: str, num_tone_classes: int, num_persona_classes: int, 
                 dropout_rate: float = 0.3):
        super(TonePersonaModel, self).__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout_rate)
        
        hidden_size = self.bert.config.hidden_size
        
        # Shared layers
        self.shared_layer = nn.Linear(hidden_size, 256)
        self.shared_activation = nn.ReLU()
        self.shared_dropout = nn.Dropout(dropout_rate)
        
        # Task-specific heads
        self.tone_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_tone_classes)
        )
        
        self.persona_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_persona_classes)
        )
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        
        shared_repr = self.shared_activation(self.shared_layer(cls_output))
        shared_repr = self.shared_dropout(shared_repr)
        
        tone_logits = self.tone_classifier(shared_repr)
        persona_logits = self.persona_classifier(shared_repr)
        
        return tone_logits, persona_logits

class TonePersonaAnalyzer:
    """Main class for tone and persona analysis"""
    
    def __init__(self, model_name: str = 'distilbert-base-uncased'):
        print("🤖 Initializing Tone & Persona Analyzer...")
        self.model_name = model_name
        self.model = None
        self.tone_encoder = LabelEncoder()
        self.persona_encoder = LabelEncoder()
        self.device = torch.device('cpu')  # Force CPU usage
        
        # Load tokenizer quietly
        print("📚 Loading language model (this may take a moment)...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("✅ Ready to analyze text!")
    
    def prepare_data(self, df: pd.DataFrame, test_size: float = 0.2) -> Tuple:
        """Prepare and split data for training"""
        
        tone_encoded = self.tone_encoder.fit_transform(df['tone'])
        persona_encoded = self.persona_encoder.fit_transform(df['persona'])
        
        X_train, X_test, y_tone_train, y_tone_test, y_persona_train, y_persona_test = train_test_split(
            df['text'].tolist(), tone_encoded, persona_encoded, 
            test_size=test_size, random_state=42, stratify=tone_encoded
        )
        
        train_dataset = TonePersonaDataset(
            X_train, y_tone_train, y_persona_train, self.tokenizer
        )
        test_dataset = TonePersonaDataset(
            X_test, y_tone_test, y_persona_test, self.tokenizer
        )
        
        return train_dataset, test_dataset
    
    def train(self, train_dataset: TonePersonaDataset, test_dataset: TonePersonaDataset,
              training_rounds: int = 10, batch_size: int = 8, learning_rate: float = 2e-5):
        """
        Train the model
        
        training_rounds: How many times the model sees all the data (more rounds = better learning)
        """
        
        num_tone_classes = len(self.tone_encoder.classes_)
        num_persona_classes = len(self.persona_encoder.classes_)
        
        print(f"\n🎯 Training on {len(train_dataset)} examples")
        print(f"📊 Found {num_tone_classes} tone types and {num_persona_classes} persona types")
        print(f"🔄 Will train for {training_rounds} rounds")
        
        self.model = TonePersonaModel(
            self.model_name, num_tone_classes, num_persona_classes
        ).to(self.device)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate)
        
        print("\n🚀 Starting training...")
        print("=" * 60)
        
        for round_num in range(training_rounds):
            # Training phase
            self.model.train()
            total_loss = 0
            
            for batch in train_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                tone_labels = batch['tone'].to(self.device)
                persona_labels = batch['persona'].to(self.device)
                
                optimizer.zero_grad()
                
                tone_logits, persona_logits = self.model(input_ids, attention_mask)
                
                tone_loss = criterion(tone_logits, tone_labels)
                persona_loss = criterion(persona_logits, persona_labels)
                total_loss_batch = tone_loss + persona_loss
                
                total_loss_batch.backward()
                optimizer.step()
                
                total_loss += total_loss_batch.item()
            
            # Test the model
            tone_accuracy, persona_accuracy = self.evaluate(test_loader)
            
            print(f"Round {round_num+1}/{training_rounds}:")
            print(f"  ✅ Tone prediction accuracy: {tone_accuracy:.1%}")
            print(f"  👤 Persona prediction accuracy: {persona_accuracy:.1%}")
            print(f"  📉 Training error: {total_loss/len(train_loader):.3f}")
            print("-" * 40)
        
        print("🎉 Training completed!")
        return True
    
    def evaluate(self, test_loader: DataLoader) -> Tuple[float, float]:
        """Test model performance"""
        self.model.eval()
        
        tone_predictions = []
        tone_actuals = []
        persona_predictions = []
        persona_actuals = []
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                tone_labels = batch['tone'].to(self.device)
                persona_labels = batch['persona'].to(self.device)
                
                tone_logits, persona_logits = self.model(input_ids, attention_mask)
                
                tone_preds = torch.argmax(tone_logits, dim=1)
                persona_preds = torch.argmax(persona_logits, dim=1)
                
                tone_predictions.extend(tone_preds.cpu().numpy())
                tone_actuals.extend(tone_labels.cpu().numpy())
                persona_predictions.extend(persona_preds.cpu().numpy())
                persona_actuals.extend(persona_labels.cpu().numpy())
        
        tone_accuracy = accuracy_score(tone_actuals, tone_predictions)
        persona_accuracy = accuracy_score(persona_actuals, persona_predictions)
        
        return tone_accuracy, persona_accuracy
    
    def analyze_text(self, text: str) -> Dict[str, str]:
        """Analyze tone and persona of a single text"""
        if self.model is None:
            raise ValueError("❌ Model not trained yet. Call train() first.")
        
        self.model.eval()
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        with torch.no_grad():
            tone_logits, persona_logits = self.model(input_ids, attention_mask)
            
            tone_prob = torch.softmax(tone_logits, dim=1)
            persona_prob = torch.softmax(persona_logits, dim=1)
            
            tone_pred = torch.argmax(tone_logits, dim=1)
            persona_pred = torch.argmax(persona_logits, dim=1)
        
        tone_label = self.tone_encoder.inverse_transform(tone_pred.cpu().numpy())[0]
        persona_label = self.persona_encoder.inverse_transform(persona_pred.cpu().numpy())[0]
        
        tone_confidence = torch.max(tone_prob).item()
        persona_confidence = torch.max(persona_prob).item()
        
        return {
            'text': text,
            'tone': tone_label,
            'tone_confidence': tone_confidence,
            'persona': persona_label,
            'persona_confidence': persona_confidence
        }
    
    def analyze_multiple_texts(self, texts: List[str]) -> List[Dict[str, str]]:
        """Analyze multiple texts at once"""
        return [self.analyze_text(text) for text in texts]
    
    def save_model(self, filepath: str = 'tone_persona_model.pth'):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("❌ No model to save. Train a model first.")
        
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'tone_encoder': self.tone_encoder,
            'persona_encoder': self.persona_encoder,
            'model_name': self.model_name
        }
        
        torch.save(save_dict, filepath)
        print(f"💾 Model saved as: {filepath}")
    
    def load_model(self, filepath: str):
        """Load a previously trained model"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.tone_encoder = checkpoint['tone_encoder']
        self.persona_encoder = checkpoint['persona_encoder']
        self.model_name = checkpoint['model_name']
        
        num_tone_classes = len(self.tone_encoder.classes_)
        num_persona_classes = len(self.persona_encoder.classes_)
        
        self.model = TonePersonaModel(
            self.model_name, num_tone_classes, num_persona_classes
        ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"📂 Model loaded from: {filepath}")

def main():
    """Main demonstration function"""
    
    print("=" * 60)
    print("🎭 TONE & PERSONA ANALYSIS TOOL")
    print("=" * 60)
    
    # Create sample dataset
    print("\n📝 Creating sample dataset...")
    df = create_sample_dataset()
    print(f"📊 Dataset contains {len(df)} text examples")
    print(f"🎯 Tone categories: {', '.join(df['tone'].unique())}")
    print(f"👤 Persona categories: {', '.join(df['persona'].unique())}")
    
    # Initialize analyzer
    analyzer = TonePersonaAnalyzer()
    
    # Prepare data
    print("\n⚙️  Preparing training data...")
    train_dataset, test_dataset = analyzer.prepare_data(df)
    
    # Train model
    analyzer.train(train_dataset, test_dataset, training_rounds=10)
    
    # Test predictions
    print("\n" + "=" * 60)
    print("🧪 TESTING THE MODEL")
    print("=" * 60)
    
    test_texts = [
        "I'm extremely disappointed with this service!",
        "Thank you for your prompt response to my inquiry.",
        "Hey buddy, want to grab lunch later?",
        "Oh wonderful, another system update that breaks everything.",
        "I would appreciate if you could review this document."
    ]
    
    for i, text in enumerate(test_texts, 1):
        result = analyzer.analyze_text(text)
        print(f"\n📄 Example {i}:")
        print(f"   Text: '{text}'")
        print(f"   🎭 Tone: {result['tone'].upper()} ({result['tone_confidence']:.0%} confident)")
        print(f"   👤 Persona: {result['persona'].upper()} ({result['persona_confidence']:.0%} confident)")
    
    # Save model
    print(f"\n💾 Saving trained model...")
    analyzer.save_model()
    
    print("\n✨ All done! You can now use this tool to analyze any text.")
    print("🔄 To use again, just load the saved model with analyzer.load_model()")

if __name__ == "__main__":
    main()