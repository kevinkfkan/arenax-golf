#!/usr/bin/env python3
"""
Test runner for Franka Golf RL project.
"""

import os
import sys
import subprocess
from pathlib import Path


def run_test_file(test_file):
    """Run a single test file and return success status."""
    print(f"\n{'='*60}")
    print(f"Running {test_file}")
    print('='*60)
    
    try:
        result = subprocess.run([sys.executable, test_file], 
                              capture_output=False, 
                              check=True)
        print(f"✅ {test_file} PASSED")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {test_file} FAILED with exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"❌ {test_file} ERROR: {e}")
        return False


def main():
    """Run all tests in the tests directory."""
    print("🧪 Running Franka Golf RL Test Suite")
    print("="*60)
    
    # Find all test files
    tests_dir = Path("tests")
    test_files = list(tests_dir.glob("test_*.py"))
    
    if not test_files:
        print("No test files found in tests/ directory")
        return 1
    
    print(f"Found {len(test_files)} test files:")
    for test_file in test_files:
        print(f"  - {test_file}")
    
    # Run all tests
    passed = 0
    failed = 0
    
    for test_file in sorted(test_files):
        if run_test_file(test_file):
            passed += 1
        else:
            failed += 1
    
    # Summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print('='*60)
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    print(f"📊 Total:  {passed + failed}")
    
    if failed == 0:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print(f"\n💥 {failed} test(s) failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())