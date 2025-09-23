#!/usr/bin/env python3
"""
Quick test script to verify both retrieval and reranking training work.
This runs minimal training steps to test functionality.
"""

import subprocess
import sys
import time
from pathlib import Path

def run_test(script_name, config_name, description):
    """Run a training script and return success status."""
    print(f"\n{'='*60}")
    print(f"🧪 Testing {description}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run([
            sys.executable, f"scripts/{script_name}", 
            "--config", f"configs/{config_name}"
        ], capture_output=True, text=True, timeout=300)  # 5 minute timeout
        
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✅ {description} - SUCCESS ({elapsed:.1f}s)")
            print("📊 Last few lines of output:")
            print("\n".join(result.stdout.split('\n')[-10:]))
            return True
        else:
            print(f"❌ {description} - FAILED ({elapsed:.1f}s)")
            print("Error output:")
            print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {description} - TIMEOUT (5 minutes)")
        return False
    except Exception as e:
        print(f"💥 {description} - ERROR: {e}")
        return False

def main():
    """Run quick tests for both training scripts."""
    print("🚀 Quick Test Suite for Gemma3-270M Training")
    print("This will test both retrieval and reranking training with minimal steps.")
    
    # Change to the correct directory
    script_dir = Path(__file__).parent
    import os
    os.chdir(script_dir)
    
    # Test results
    results = {}
    
    # Test reranking training
    results['reranking'] = run_test(
        "train_reranking.py", 
        "reranking_config.json", 
        "Reranking Training"
    )
    
    # Test retrieval training  
    results['retrieval'] = run_test(
        "train_retrieval.py", 
        "retrieval_config.json", 
        "Retrieval Training"
    )
    
    # Summary
    print(f"\n{'='*60}")
    print("📋 TEST SUMMARY")
    print(f"{'='*60}")
    
    for test_name, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{test_name.capitalize()}: {status}")
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    print(f"\nOverall: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("🎉 All tests passed! Both training scripts are working correctly.")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
    
    return passed_tests == total_tests

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
