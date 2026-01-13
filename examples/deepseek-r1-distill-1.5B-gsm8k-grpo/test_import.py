try:
    from mcore_adapter.parallel_functions import vocab_parallel
    import os
    import inspect
    vocab_parallel_location = os.path.abspath(inspect.getfile(vocab_parallel))
    print(f"vocab_parallel module location: {vocab_parallel_location}")
    print("Successfully imported vocab_parallel!")
except ImportError as e:
    print(f"Failed to import vocab_parallel: {e}")

if __name__ == "__main__":
    print("test_import.py executed.")
