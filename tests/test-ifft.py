import torch
import functools

def memoize_tensor(func):
    """
    A decorator to memoize a function that takes a tensor as input.
    """
    cache = {}
    @functools.wraps(func)
    def wrapper(tensor):
        # Create a hashable key from the tensor's data.
        # We'll use its string representation as a simple key.
        # NOTE: This is a simplistic approach and has limitations.
        # For more robust caching, consider using a hash of the tensor's data.
        key = str(tensor)
        if key not in cache:
            print(f"Computing for tensor with sum: {tensor.sum()}")
            cache[key] = func(tensor)
        else:
            print(f"Returning cached result for tensor with sum: {tensor.sum()}")
        return cache[key]
    return wrapper

# Let's define a 'heavy' function to apply the decorator to
@memoize_tensor
def heavy_computation(x):
    # Simulate an expensive operation
    return torch.sin(x) * torch.cos(x) + torch.sqrt(torch.abs(x))

# --- Let's test it ---
# 1. First call with a specific tensor
a = torch.tensor([[1., 2.], [3., 4.]])
print("First call:")
result1 = heavy_computation(a)
print(result1)

print("\n" + "-"*20 + "\n")

# 2. Second call with the EXACT SAME tensor object
print("Second call (same tensor):")
result2 = heavy_computation(a)
print(result2)

print("\n" + "-"*20 + "\n")

# 3. Call with a different tensor
b = torch.tensor([[5., 6.], [7., 8.]])
print("Third call (different tensor):")
result3 = heavy_computation(b)
print(result3)