"""
Utility functions for printing colored text to the console.
Useful for logs and debugging.
"""

# ANSI color codes
class c:
    """Simple color codes for console output."""
    red     = "\033[91m"
    green   = "\033[92m"
    yellow  = "\033[93m"
    blue    = "\033[94m"
    magenta = "\033[95m"
    cyan    = "\033[96m"
    bold    = "\033[1m"
    dim     = "\033[2m"
    end     = "\033[0m"

def cprint(text, color):
    """Print colored text. Usage: cprint("Error!", c.red)"""
    print(f"{color}{text}{c.end}")

# Example usage:
if __name__ == "__main__":
    # Simple usage
    cprint("Hello, World!", c.red)
    cprint("Success!", c.green)
    cprint("Warning!", c.yellow)
    
    # Manual coloring for complex strings
    print(f"{c.bold}Bold text{c.end} and {c.green}green text{c.end}")
    
    # Mix colors inline
    print(f"{c.red}Error{c.end}: File not found at {c.cyan}/path/to/file{c.end}")