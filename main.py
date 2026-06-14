"""
Neural Network DSL — CLI Entry Point.

Usage:
    python main.py <script.nn>

Example:
    python main.py examples/iris.nn
"""

import os
import sys


def main():
    """Parse and execute a .nn DSL script."""
    if len(sys.argv) < 2:
        print("Usage: python main.py <script.nn>")
        print()
        print("Examples:")
        print("  python main.py examples/iris.nn")
        print("  python main.py examples/xor.nn")
        sys.exit(1)

    script_path = sys.argv[1]

    # Validate the file exists
    if not os.path.exists(script_path):
        print(f"Error: File not found: {script_path}")
        sys.exit(1)

    # Validate extension
    _, ext = os.path.splitext(script_path)
    if ext.lower() != ".nn":
        print(f"Warning: Expected .nn file, got '{ext}'")

    # Read the source file
    with open(script_path, "r") as f:
        source = f.read()

    # Get the directory of the script (for resolving relative paths)
    script_dir = os.path.dirname(os.path.abspath(script_path))

    # Import here to give clean error messages if dependencies missing
    try:
        from nndsl.lexer import Lexer, LexerError
        from nndsl.parser import Parser, ParseError
        from nndsl.interpreter import Interpreter
    except ImportError as e:
        print(f"Error: Missing dependency — {e}")
        print("Run: pip install -r requirements.txt")
        sys.exit(1)

    # Pipeline: Lex → Parse → Interpret
    try:
        # Step 1: Tokenize
        lexer = Lexer(source)
        tokens = lexer.tokenize()

        # Step 2: Parse into AST
        parser = Parser(tokens)
        program = parser.parse()

        # Step 3: Execute
        interpreter = Interpreter(program, script_dir=script_dir)
        interpreter.run()

    except LexerError as e:
        print(f"\n✗ Syntax Error: {e}")
        sys.exit(1)
    except ParseError as e:
        print(f"\n✗ Parse Error: {e}")
        sys.exit(1)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"\n✗ Runtime Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
