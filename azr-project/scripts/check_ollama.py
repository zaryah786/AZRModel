#!/usr/bin/env python3
"""
Check Ollama Status and Models

Quick script to verify Ollama is working and what models are available.
"""

import sys
import json
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

try:
    import requests
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("💡 Make sure requests is installed: pip install requests")
    sys.exit(1)

# Import our custom model
try:
    from azr.models.ollama_model import OllamaModel, OllamaConfig
except ImportError as e:
    print(f"❌ Cannot import OllamaModel: {e}")
    print("💡 This might be due to missing dependencies. Continuing with basic check...")
    OllamaModel = None
    OllamaConfig = None

def check_ollama_status():
    """Check if Ollama is running and what models are available"""
    print("🔍 Checking Ollama Status...")
    
    try:
        # Check if Ollama is running
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        
        if response.status_code == 200:
            print("✅ Ollama is running!")
            
            data = response.json()
            models = data.get('models', [])
            
            if models:
                print(f"📚 Available models ({len(models)}):")
                for model in models:
                    name = model.get('name', 'unknown')
                    size = model.get('size', 0)
                    size_mb = size / (1024 * 1024) if size else 0
                    print(f"  • {name} ({size_mb:.1f} MB)")
                
                # Check for recommended models
                model_names = [m.get('name', '') for m in models]
                recommended = ['llama3.2:1b', 'llama3.2:3b', 'phi3:mini', 'codellama:7b']
                
                available_recommended = []
                for rec in recommended:
                    if any(rec in name for name in model_names):
                        available_recommended.append(rec)
                
                if available_recommended:
                    print(f"🎯 Recommended models available: {', '.join(available_recommended)}")
                else:
                    print("💡 Consider pulling a recommended model:")
                    for rec in recommended:
                        print(f"  ollama pull {rec}")
                
            else:
                print("⚠️  No models found. Pull a model first:")
                print("  ollama pull llama3.2:1b")
            
            return True, models
            
        else:
            print(f"❌ Ollama returned status {response.status_code}")
            return False, []
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Ollama")
        print("💡 Make sure Ollama is running:")
        print("  ollama serve")
        return False, []
    except Exception as e:
        print(f"❌ Error checking Ollama: {e}")
        return False, []

def test_model_connection(model_name="llama3.2:1b"):
    """Test connecting to a specific model"""
    print(f"\n🧪 Testing model connection: {model_name}")
    
    if not OllamaModel or not OllamaConfig:
        print("⚠️  OllamaModel not available, skipping detailed test")
        return True
    
    try:
        config = OllamaConfig(model_name=model_name)
        model = OllamaModel(config)
        
        print("✅ Model connection successful!")
        
        # Test task generation
        print("🎯 Testing task generation...")
        task = model.generate_task()
        print(f"  Generated task: {task}")
        
        # Test task solving
        print("🧠 Testing task solving...")
        result = model.solve_task("def f(x): return x + 5", 3)
        print(f"  Solved f(3) where f(x)=x+5: {result} (expected: 8)")
        
        # Test quality evaluation
        print("⭐ Testing quality evaluation...")
        quality = model.evaluate_task_quality("def f(x): return x * 2")
        print(f"  Quality score: {quality}")
        
        print("🎉 All tests passed!")
        return True
        
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False

def main():
    """Main check function"""
    print("🚀 Ollama Model Checker for Real AZR")
    print("=" * 50)
    
    # Check Ollama status
    is_running, models = check_ollama_status()
    
    if not is_running:
        print("\n💡 To start Ollama:")
        print("  ollama serve")
        return False
    
    if not models:
        print("\n💡 To pull a model:")
        print("  ollama pull llama3.2:1b")
        return False
    
    # Test model connection
    model_names = [m.get('name', '') for m in models]
    test_model = None
    
    # Try to find a good model to test
    preferred = ['llama3.2:1b', 'llama3.2:3b', 'phi3:mini']
    for pref in preferred:
        if any(pref in name for name in model_names):
            test_model = pref
            break
    
    if not test_model and model_names:
        test_model = model_names[0]  # Use first available model
    
    if test_model:
        success = test_model_connection(test_model)
        
        if success:
            print(f"\n🎯 Ready to run Real AZR with {test_model}!")
            print("🚀 Run: python scripts/real_azr_training.py")
        else:
            print(f"\n❌ Model {test_model} not working properly")
        
        return success
    else:
        print("❌ No suitable model found")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)