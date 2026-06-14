"""
Lexer for the Neural Network DSL.

Tokenizes .nn source files into a stream of tokens for the parser.
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import List


class TokenType(Enum):
    """All token types recognized by the lexer."""

    # Block keywords
    NETWORK = auto()
    DATA = auto()
    TRAIN = auto()
    PREDICT = auto()

    # Layer keywords
    INPUT = auto()
    HIDDEN = auto()
    OUTPUT = auto()

    # Data block keywords
    FILE = auto()
    TARGET = auto()
    NORMALIZE = auto()
    SPLIT = auto()

    # Train block keywords
    EPOCHS = auto()
    LEARNING_RATE = auto()
    BATCH_SIZE = auto()
    LOSS = auto()
    SAVE_WEIGHTS = auto()
    PRINT_EVERY = auto()

    # Predict block keywords
    LOAD_WEIGHTS = auto()

    # Activation names
    RELU = auto()
    SIGMOID = auto()
    TANH = auto()
    SOFTMAX = auto()
    NONE_ACT = auto()

    # Loss function names
    CROSS_ENTROPY = auto()
    MSE = auto()

    # Literals
    NUMBER = auto()
    STRING = auto()
    BOOLEAN = auto()
    ARRAY = auto()

    # Structural
    LBRACE = auto()
    RBRACE = auto()
    IDENTIFIER = auto()
    NEWLINE = auto()
    EOF = auto()


# Mapping from keyword strings to token types
KEYWORDS = {
    "network": TokenType.NETWORK,
    "data": TokenType.DATA,
    "train": TokenType.TRAIN,
    "predict": TokenType.PREDICT,
    "input": TokenType.INPUT,
    "hidden": TokenType.HIDDEN,
    "output": TokenType.OUTPUT,
    "file": TokenType.FILE,
    "target": TokenType.TARGET,
    "normalize": TokenType.NORMALIZE,
    "split": TokenType.SPLIT,
    "epochs": TokenType.EPOCHS,
    "learning_rate": TokenType.LEARNING_RATE,
    "batch_size": TokenType.BATCH_SIZE,
    "loss": TokenType.LOSS,
    "save_weights": TokenType.SAVE_WEIGHTS,
    "print_every": TokenType.PRINT_EVERY,
    "load_weights": TokenType.LOAD_WEIGHTS,
    "relu": TokenType.RELU,
    "sigmoid": TokenType.SIGMOID,
    "tanh": TokenType.TANH,
    "softmax": TokenType.SOFTMAX,
    "none": TokenType.NONE_ACT,
    "cross_entropy": TokenType.CROSS_ENTROPY,
    "mse": TokenType.MSE,
    "true": TokenType.BOOLEAN,
    "false": TokenType.BOOLEAN,
}


@dataclass
class Token:
    """A single token produced by the lexer."""

    type: TokenType
    value: object  # The literal value (str, int, float, bool, list)
    line: int
    col: int

    def __repr__(self):
        return f"Token({self.type.name}, {self.value!r}, L{self.line}:{self.col})"


class LexerError(Exception):
    """Raised when the lexer encounters an unexpected character."""

    def __init__(self, message: str, line: int, col: int):
        self.line = line
        self.col = col
        super().__init__(f"Lexer error at line {line}, col {col}: {message}")


class Lexer:
    """
    Tokenizes a .nn source string into a list of Tokens.

    Usage:
        lexer = Lexer(source_code)
        tokens = lexer.tokenize()
    """

    def __init__(self, source: str):
        self.source = source
        self.pos = 0
        self.line = 1
        self.col = 1
        self.tokens: List[Token] = []

    def _current(self) -> str:
        """Return the current character, or empty string if at end."""
        if self.pos < len(self.source):
            return self.source[self.pos]
        return ""

    def _peek(self, offset: int = 1) -> str:
        """Peek ahead by offset characters."""
        idx = self.pos + offset
        if idx < len(self.source):
            return self.source[idx]
        return ""

    def _advance(self) -> str:
        """Advance one character and return it."""
        ch = self._current()
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        self.pos += 1
        return ch

    def _skip_whitespace(self):
        """Skip spaces and tabs (but not newlines)."""
        while self._current() in (" ", "\t", "\r"):
            self._advance()

    def _skip_comment(self):
        """Skip a comment line (from # to end of line)."""
        while self._current() and self._current() != "\n":
            self._advance()

    def _read_string(self) -> str:
        """Read a double-quoted string literal."""
        quote = self._advance()  # consume opening quote
        start_line, start_col = self.line, self.col
        result = []

        while self._current() and self._current() != quote:
            if self._current() == "\\":
                self._advance()  # consume backslash
                escape_char = self._advance()
                escape_map = {"n": "\n", "t": "\t", "\\": "\\", '"': '"'}
                result.append(escape_map.get(escape_char, escape_char))
            else:
                result.append(self._advance())

        if not self._current():
            raise LexerError("Unterminated string literal", start_line, start_col)

        self._advance()  # consume closing quote
        return "".join(result)

    def _read_number(self) -> object:
        """Read an integer or float number."""
        result = []
        has_dot = False

        # Handle negative numbers
        if self._current() == "-":
            result.append(self._advance())

        while self._current() and (self._current().isdigit() or self._current() == "."):
            if self._current() == ".":
                if has_dot:
                    break
                has_dot = True
            result.append(self._advance())

        num_str = "".join(result)
        if has_dot:
            return float(num_str)
        return int(num_str)

    def _read_word(self) -> str:
        """Read an identifier or keyword."""
        result = []
        while self._current() and (self._current().isalnum() or self._current() == "_"):
            result.append(self._advance())
        return "".join(result)

    def _read_array(self) -> list:
        """Read an array literal like [1.0, 2.5, 3.0]."""
        self._advance()  # consume '['
        values = []

        while True:
            self._skip_whitespace()
            if self._current() == "]":
                self._advance()
                break
            if self._current() == ",":
                self._advance()
                continue
            if self._current() == "\n":
                self._advance()
                continue
            if not self._current():
                raise LexerError("Unterminated array literal", self.line, self.col)

            # Read a number value
            values.append(self._read_number())

        return values

    def tokenize(self) -> List[Token]:
        """
        Tokenize the entire source string and return a list of Tokens.

        Returns:
            List of Token objects, ending with an EOF token.

        Raises:
            LexerError: If an unexpected character is encountered.
        """
        while self.pos < len(self.source):
            self._skip_whitespace()
            ch = self._current()

            if not ch:
                break

            # Newline
            if ch == "\n":
                # Only emit NEWLINE if the last token wasn't already a NEWLINE
                if not self.tokens or self.tokens[-1].type != TokenType.NEWLINE:
                    self.tokens.append(Token(TokenType.NEWLINE, "\\n", self.line, self.col))
                self._advance()
                continue

            # Comment
            if ch == "#":
                self._skip_comment()
                continue

            # Braces
            if ch == "{":
                self.tokens.append(Token(TokenType.LBRACE, "{", self.line, self.col))
                self._advance()
                continue

            if ch == "}":
                self.tokens.append(Token(TokenType.RBRACE, "}", self.line, self.col))
                self._advance()
                continue

            # String literal
            if ch == '"':
                start_line, start_col = self.line, self.col
                value = self._read_string()
                self.tokens.append(Token(TokenType.STRING, value, start_line, start_col))
                continue

            # Array literal
            if ch == "[":
                start_line, start_col = self.line, self.col
                value = self._read_array()
                self.tokens.append(Token(TokenType.ARRAY, value, start_line, start_col))
                continue

            # Number (including negative)
            if ch.isdigit() or (ch == "-" and self._peek().isdigit()):
                start_line, start_col = self.line, self.col
                value = self._read_number()
                self.tokens.append(Token(TokenType.NUMBER, value, start_line, start_col))
                continue

            # Word (keyword or identifier)
            if ch.isalpha() or ch == "_":
                start_line, start_col = self.line, self.col
                word = self._read_word()
                token_type = KEYWORDS.get(word, TokenType.IDENTIFIER)
                value = word

                # Convert boolean strings to actual bool values
                if token_type == TokenType.BOOLEAN:
                    value = word == "true"

                self.tokens.append(Token(token_type, value, start_line, start_col))
                continue

            raise LexerError(f"Unexpected character: {ch!r}", self.line, self.col)

        # Append EOF
        self.tokens.append(Token(TokenType.EOF, None, self.line, self.col))
        return self.tokens
