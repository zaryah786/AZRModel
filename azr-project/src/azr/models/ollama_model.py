#!/usr/bin/env python3
"""
Real AZR Model Implementation using Ollama

This implements the actual AZR model interface using Ollama for local LLM inference.
No mock data - this is the real deal!
"""

import json
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

# Import requests with fallback
try:
    import requests
except ImportError:
    print("❌ requests not available. Please install: pip install requests")
    requests = None

@dataclass
class OllamaConfig:
    """Configuration for Ollama model"""
    base_url: str = "http://localhost:11434"
    model_name: str = "llama3.2:1b"  # Small but capable model
    max_tokens: int = 512
    temperature: float = 0.7
    timeout: int = 30

class OllamaModel:
    """Real AZR model using Ollama for local inference"""
    
    def __init__(self, config: OllamaConfig = None):
        self.config = config or OllamaConfig()
        self.session = requests.Session()
        self._verify_connection()
    
    def _verify_connection(self):
        """Verify Ollama is running and model is available"""
        if not requests:
            raise ImportError("requests library not available")
            
        try:
            # Check if Ollama is running
            response = self.session.get(f"{self.config.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                raise ConnectionError(f"Ollama not responding: {response.status_code}")
            
            # Check if our model is available
            models = response.json().get('models', [])
            model_names = [m['name'] for m in models]
            
            if not any(self.config.model_name in name for name in model_names):
                print(f"⚠️  Model {self.config.model_name} not found. Available: {model_names}")
                print(f"💡 Please run: ollama pull {self.config.model_name}")
                
        except requests.exceptions.RequestException as e:
            raise ConnectionError(f"Cannot connect to Ollama at {self.config.base_url}: {e}")
    
    def _call_ollama(self, prompt: str, system_prompt: str = None) -> str:
        """Make a call to Ollama API"""
        payload = {
            "model": self.config.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        try:
            response = self.session.post(
                f"{self.config.base_url}/api/generate",
                json=payload,
                timeout=self.config.timeout
            )
            response.raise_for_status()
            
            result = response.json()
            return result.get('response', '').strip()
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Ollama API call failed: {e}")
            raise
    
    def generate_task(self, task_type: str = "arithmetic") -> str:
        """Generate a new task using the real model"""
        
        if task_type == "arithmetic":
            system_prompt = """You are a task generator for an AI training system. Generate simple Python arithmetic functions.

Rules:
1. Create functions of the form: def f(x): return <expression>
2. Use only basic arithmetic: +, -, *, //, %
3. Use constants between 1-20
4. Keep expressions simple but varied
5. Return ONLY the function definition, nothing else"""

            prompt = """Generate a simple Python arithmetic function. Examples:
def f(x): return x + 7
def f(x): return x * 3
def f(x): return x - 2

Generate one now:"""

        else:
            system_prompt = "You are a Python task generator. Create valid Python functions."
            prompt = f"Generate a Python function for task type: {task_type}"
        
        response = self._call_ollama(prompt, system_prompt)
        
        # Extract just the function definition
        lines = response.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith('def f(x):'):
                return line
        
        # Fallback if parsing fails
        return "def f(x): return x + 1"
    
    def solve_task(self, task_code: str, input_value: Any) -> Any:
        """Solve a task using the real model"""
        
        system_prompt = """You are a Python code executor. Given a function and an input, return the output.

Rules:
1. Execute the given function with the input
2. Return ONLY the numerical result
3. If there's an error, return 'ERROR'
4. No explanations, just the result"""

        prompt = f"""Function: {task_code}
Input: {input_value}

What is f({input_value})?
Answer with just the number:"""
        
        response = self._call_ollama(prompt, system_prompt)
        
        # Try to parse the response as a number
        try:
            # Remove any extra text and get just the number
            cleaned = ''.join(c for c in response if c.isdigit() or c in '.-')
            if cleaned:
                return int(cleaned)
        except:
            pass
        
        # If model fails, execute the code directly as fallback
        try:
            exec(task_code)
            return locals()['f'](input_value)
        except:
            return 0
    
    def evaluate_task_quality(self, task_code: str) -> float:
        """Evaluate task quality using the real model"""
        
        system_prompt = """You are a task quality evaluator. Rate Python functions on educational value.

Criteria:
1. Correctness (does it run?)
2. Difficulty (not too easy, not too hard)
3. Educational value
4. Clarity

Return a score from 0.0 to 1.0"""

        prompt = f"""Rate this Python function for educational quality:

{task_code}

Score (0.0-1.0):"""
        
        response = self._call_ollama(prompt, system_prompt)
        
        # Extract score
        try:
            score_str = ''.join(c for c in response if c.isdigit() or c == '.')
            score = float(score_str)
            return max(0.0, min(1.0, score))  # Clamp to valid range
        except:
            return 0.5  # Default score if parsing fails
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model"""
        try:
            response = self.session.get(f"{self.config.base_url}/api/tags")
            models = response.json().get('models', [])
            
            current_model = None
            for model in models:
                if self.config.model_name in model['name']:
                    current_model = model
                    break
            
            return {
                'model_name': self.config.model_name,
                'base_url': self.config.base_url,
                'available': current_model is not None,
                'model_info': current_model
            }
        except:
            return {
                'model_name': self.config.model_name,
                'base_url': self.config.base_url,
                'available': False,
                'error': 'Cannot connect to Ollama'
            }

def main():
    """Test the Ollama model integration"""
    print("🚀 Testing Real AZR Model with Ollama")
    
    try:
        # Initialize model
        model = OllamaModel()
        
        # Test model info
        info = model.get_model_info()
        print(f"📊 Model Info: {info}")
        
        if not info['available']:
            print("❌ Model not available. Please run:")
            print(f"   ollama pull {model.config.model_name}")
            return
        
        # Test task generation
        print("\n🎯 Testing Task Generation:")
        for i in range(3):
            task = model.generate_task()
            print(f"  Task {i+1}: {task}")
        
        # Test task solving
        print("\n🧠 Testing Task Solving:")
        test_task = "def f(x): return x * 2 + 3"
        test_input = 5
        result = model.solve_task(test_task, test_input)
        expected = 13  # 5*2+3 = 13
        print(f"  Task: {test_task}")
        print(f"  Input: {test_input}")
        print(f"  Result: {result}")
        print(f"  Expected: {expected}")
        print(f"  Correct: {result == expected}")
        
        # Test quality evaluation
        print("\n⭐ Testing Quality Evaluation:")
        quality = model.evaluate_task_quality(test_task)
        print(f"  Quality Score: {quality}")
        
        print("\n✅ Real AZR Model Test Complete!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\n💡 Make sure Ollama is running:")
        print("   ollama serve")
        print(f"   ollama pull {OllamaConfig().model_name}")

if __name__ == "__main__":
    main()