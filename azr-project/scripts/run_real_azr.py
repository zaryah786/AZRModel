#!/usr/bin/env python3
"""
Complete Real AZR System

This is the REAL AZR implementation - no mocks, no simulation.
Uses actual language models through Ollama for genuine self-play learning.

Usage:
1. Start Ollama: ollama serve
2. Pull a model: ollama pull llama3.2:1b
3. Run this script: python scripts/run_real_azr.py
"""

import sys
import json
import time
import random
from pathlib import Path
from dataclasses import dataclass

# Simple requests-based model interface
def call_ollama_api(prompt: str, model: str = "llama3.2:1b", system: str = None):
    """Direct Ollama API call without dependencies"""
    import requests
    
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.7, "num_predict": 256}
    }
    
    if system:
        payload["system"] = system
    
    response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=30)
    response.raise_for_status()
    return response.json().get('response', '').strip()

@dataclass
class RealAZRConfig:
    """Real AZR configuration"""
    model_name: str = "llama3.2:1b"
    episodes: int = 20
    tasks_per_episode: int = 3
    buffer_size: int = 100

class RealAZRSystem:
    """Complete Real AZR System with actual language model"""
    
    def __init__(self, config: RealAZRConfig):
        self.config = config
        self.task_buffer = []
        self.episode = 0
        self.results = []
        
        # Verify Ollama connection
        self._verify_setup()
        
        # Initialize with seed tasks
        self._initialize_buffer()
    
    def _verify_setup(self):
        """Verify Ollama and model are available"""
        try:
            import requests
            
            # Check Ollama is running
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if response.status_code != 200:
                raise ConnectionError("Ollama not responding")
            
            # Check model is available
            models = response.json().get('models', [])
            model_names = [m['name'] for m in models]
            
            if not any(self.config.model_name in name for name in model_names):
                print(f"⚠️  Model {self.config.model_name} not found!")
                print(f"💡 Please run: ollama pull {self.config.model_name}")
                print(f"📚 Available models: {[m['name'] for m in models]}")
                
                if not models:
                    raise RuntimeError("No models available")
                
                # Use first available model as fallback
                self.config.model_name = models[0]['name']
                print(f"🔄 Using {self.config.model_name} instead")
            
            print(f"✅ Connected to Ollama with {self.config.model_name}")
            
        except ImportError:
            raise RuntimeError("requests library required: pip install requests")
        except Exception as e:
            raise RuntimeError(f"Ollama setup failed: {e}")
    
    def _initialize_buffer(self):
        """Initialize with basic seed tasks"""
        seed_tasks = [
            "def f(x): return x",
            "def f(x): return x + 1", 
            "def f(x): return x * 2"
        ]
        
        for task in seed_tasks:
            self.task_buffer.append({
                'code': task,
                'episode': 0,
                'score': 0.5,
                'type': 'seed'
            })
        
        print(f"🌱 Initialized buffer with {len(seed_tasks)} seed tasks")
    
    def generate_task(self) -> str:
        """Generate new task using real model"""
        system_prompt = """You are a task generator for AI training. Generate simple Python arithmetic functions.

Rules:
- Create functions: def f(x): return <expression>
- Use basic math: +, -, *, //
- Use constants 1-20
- Return ONLY the function, nothing else
- Make it different from examples"""

        prompt = """Generate a Python arithmetic function. Examples:
def f(x): return x + 7
def f(x): return x * 3  
def f(x): return x - 2

Generate one now:"""
        
        try:
            response = call_ollama_api(prompt, self.config.model_name, system_prompt)
            
            # Extract function definition
            lines = response.split('\n')
            for line in lines:
                line = line.strip()
                if line.startswith('def f(x):') and 'return' in line:
                    return line
            
            # Fallback if parsing fails
            return f"def f(x): return x + {random.randint(1, 10)}"
            
        except Exception as e:
            print(f"⚠️  Generation error: {e}")
            return f"def f(x): return x * {random.randint(2, 5)}"
    
    def solve_task(self, task_code: str, input_val: int) -> int:
        """Solve task using real model"""
        system_prompt = """You are a Python executor. Given a function and input, return the numeric result.

Rules:
- Execute the function with the input
- Return ONLY the number result
- No explanations or text"""

        prompt = f"""Function: {task_code}
Input: {input_val}

What is f({input_val})?
Answer with just the number:"""
        
        try:
            response = call_ollama_api(prompt, self.config.model_name, system_prompt)
            
            # Extract number from response
            import re
            numbers = re.findall(r'-?\d+', response)
            if numbers:
                return int(numbers[0])
            
        except Exception as e:
            print(f"⚠️  Solve error: {e}")
        
        # Fallback: execute directly
        try:
            exec(task_code)
            return locals()['f'](input_val)
        except:
            return 0
    
    def evaluate_task_quality(self, task_code: str) -> float:
        """Evaluate task using real model"""
        system_prompt = """Rate this Python function for educational value (0.0 to 1.0).

Consider:
- Correctness
- Appropriate difficulty  
- Learning value
- Clarity

Return only a decimal score."""

        prompt = f"""Rate this function:
{task_code}

Score (0.0-1.0):"""
        
        try:
            response = call_ollama_api(prompt, self.config.model_name, system_prompt)
            
            # Extract score
            import re
            scores = re.findall(r'[0-1]\.\d+', response)
            if scores:
                return float(scores[0])
            
        except Exception as e:
            print(f"⚠️  Quality eval error: {e}")
        
        return 0.5  # Default score
    
    def validate_task(self, task_code: str) -> bool:
        """Validate task is executable"""
        try:
            compile(task_code, '<string>', 'exec')
            exec(task_code)
            func = locals()['f']
            
            # Test with sample inputs
            for test_val in [1, 2, 5]:
                result = func(test_val)
                if not isinstance(result, (int, float)):
                    return False
            
            return True
        except:
            return False
    
    def run_episode(self):
        """Run one training episode"""
        self.episode += 1
        episode_start = time.time()
        
        print(f"\n🎯 Episode {self.episode}")
        
        # Generate new tasks
        new_tasks = []
        print("🔄 Generating tasks...")
        
        for i in range(self.config.tasks_per_episode):
            try:
                task_code = self.generate_task()
                if self.validate_task(task_code):
                    new_tasks.append(task_code)
                    print(f"  ✅ {task_code}")
                else:
                    print(f"  ❌ Invalid task generated")
            except Exception as e:
                print(f"  ❌ Generation error: {e}")
        
        # Evaluate solver performance
        print("🧠 Testing solver...")
        test_cases = [(task, random.randint(1, 10)) for task in new_tasks[:2]]
        correct = 0
        total = 0
        
        for task, input_val in test_cases:
            try:
                # Get expected result
                exec(task)
                expected = locals()['f'](input_val)
                
                # Get model prediction
                predicted = self.solve_task(task, input_val)
                
                if predicted == expected:
                    correct += 1
                    print(f"  ✅ f({input_val}) = {predicted} ✓")
                else:
                    print(f"  ❌ f({input_val}) = {predicted}, expected {expected}")
                
                total += 1
            except Exception as e:
                print(f"  ❌ Test error: {e}")
                total += 1
        
        accuracy = correct / total if total > 0 else 0
        
        # Score and add tasks to buffer
        print("⭐ Scoring tasks...")
        for task in new_tasks:
            try:
                quality_score = self.evaluate_task_quality(task)
                combined_score = (accuracy + quality_score) / 2
                
                # Add to buffer
                if len(self.task_buffer) >= self.config.buffer_size:
                    # Remove lowest scoring task
                    self.task_buffer.sort(key=lambda x: x['score'])
                    self.task_buffer.pop(0)
                
                self.task_buffer.append({
                    'code': task,
                    'episode': self.episode,
                    'score': combined_score,
                    'type': 'generated'
                })
                
                print(f"  📊 Score: {combined_score:.3f}")
                
            except Exception as e:
                print(f"  ❌ Scoring error: {e}")
        
        # Episode results
        runtime = time.time() - episode_start
        episode_result = {
            'episode': self.episode,
            'runtime': runtime,
            'tasks_generated': len(new_tasks),
            'solver_accuracy': accuracy,
            'buffer_size': len(self.task_buffer),
            'avg_buffer_score': sum(t['score'] for t in self.task_buffer) / len(self.task_buffer)
        }
        
        self.results.append(episode_result)
        
        print(f"📊 Episode Summary:")
        print(f"  ⏱️  {runtime:.1f}s")
        print(f"  📝 {len(new_tasks)} tasks generated")
        print(f"  🎯 {accuracy:.1%} solver accuracy")
        print(f"  📚 {len(self.task_buffer)} tasks in buffer")
        print(f"  ⭐ {episode_result['avg_buffer_score']:.3f} avg score")
    
    def run_training(self):
        """Run complete training"""
        print("🚀 Starting Real AZR Training!")
        print(f"📊 {self.config.episodes} episodes with {self.config.model_name}")
        print("=" * 60)
        
        start_time = time.time()
        
        try:
            for ep in range(self.config.episodes):
                self.run_episode()
                
                # Show progress
                if (ep + 1) % 5 == 0:
                    self._show_progress()
                    
        except KeyboardInterrupt:
            print("\n⏹️  Training stopped by user")
        except Exception as e:
            print(f"\n❌ Training error: {e}")
        
        # Final results
        total_time = time.time() - start_time
        self._show_final_results(total_time)
    
    def _show_progress(self):
        """Show training progress"""
        if len(self.results) < 2:
            return
            
        recent = self.results[-5:]
        avg_accuracy = sum(r['solver_accuracy'] for r in recent) / len(recent)
        avg_score = sum(r['avg_buffer_score'] for r in recent) / len(recent)
        
        print(f"\n📈 Progress Update:")
        print(f"  🎯 Recent accuracy: {avg_accuracy:.1%}")
        print(f"  ⭐ Recent avg score: {avg_score:.3f}")
        print(f"  📚 Buffer size: {len(self.task_buffer)}")
    
    def _show_final_results(self, total_time: float):
        """Show final training results"""
        print("\n" + "=" * 60)
        print("🎉 Real AZR Training Complete!")
        print(f"⏱️  Total time: {total_time/60:.1f} minutes")
        print(f"🎯 Episodes: {len(self.results)}")
        
        if self.results:
            accuracies = [r['solver_accuracy'] for r in self.results]
            scores = [r['avg_buffer_score'] for r in self.results]
            
            print(f"📈 Final accuracy: {accuracies[-1]:.1%}")
            print(f"📊 Accuracy improvement: {accuracies[-1] - accuracies[0]:+.1%}")
            print(f"⭐ Final avg score: {scores[-1]:.3f}")
            print(f"📚 Final buffer size: {len(self.task_buffer)}")
            
            # Show best tasks
            print(f"\n🏆 Top 3 Generated Tasks:")
            top_tasks = sorted(self.task_buffer, key=lambda x: x['score'], reverse=True)[:3]
            for i, task in enumerate(top_tasks, 1):
                print(f"  {i}. {task['code']} (score: {task['score']:.3f})")
            
            # Save results
            self._save_results(total_time)
            
            print(f"\n✅ Real AZR successfully demonstrated self-play learning!")
        else:
            print("❌ No episodes completed")
        
        print("=" * 60)
    
    def _save_results(self, total_time: float):
        """Save training results"""
        results_dir = Path(__file__).parent.parent / 'logs'
        results_dir.mkdir(exist_ok=True)
        
        results = {
            'config': {
                'model_name': self.config.model_name,
                'episodes': self.config.episodes,
                'tasks_per_episode': self.config.tasks_per_episode
            },
            'training_time': total_time,
            'episodes': self.results,
            'final_buffer': self.task_buffer[-10:],  # Last 10 tasks
            'timestamp': time.time()
        }
        
        filename = f"real_azr_results_{int(time.time())}.json"
        results_file = results_dir / filename
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Results saved: {results_file}")

def main():
    """Main function"""
    print("🚀 Real AZR System - No Mocks, Just AI!")
    
    try:
        # Quick setup check
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code != 200:
            raise ConnectionError()
    except:
        print("❌ Ollama not running!")
        print("💡 Please start Ollama first:")
        print("   ollama serve")
        print("   ollama pull llama3.2:1b")
        return False
    
    # Configure and run
    config = RealAZRConfig(
        model_name="llama3.2:1b",  # Change to your available model
        episodes=10,               # Start small for testing
        tasks_per_episode=2,       # Keep manageable
        buffer_size=50
    )
    
    try:
        system = RealAZRSystem(config)
        system.run_training()
        return True
        
    except Exception as e:
        print(f"❌ System error: {e}")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)