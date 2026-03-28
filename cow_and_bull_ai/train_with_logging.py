#!/usr/bin/env python
"""
Wrapper script to run training with explicit logging to file.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Redirect output to log file
log_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'training.log')
log_file = open(log_path, 'w', buffering=1)

class Tee:
    """Write to both stdout and a file."""
    def __init__(self, *files):
        self.files = files
    
    def write(self, data):
        for f in self.files:
            f.write(data)
            f.flush()
    
    def flush(self):
        for f in self.files:
            f.flush()

# Replace stdout/stderr with tee
sys.stdout = Tee(sys.stdout, log_file)
sys.stderr = Tee(sys.stderr, log_file)

# Now run the training
from train.train_digit_4digit import train_4digit_efficient

print(f"Log file: {log_path}", flush=True)
result = train_4digit_efficient()
print(f"\nTraining result: {result}", flush=True)
log_file.close()
