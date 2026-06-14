"""
Parser for the Neural Network DSL.

Parses a token stream (from the Lexer) into an Abstract Syntax Tree (AST).
"""

from dataclasses import dataclass, field
from typing import List, Optional

from .lexer import Token, TokenType, LexerError


# ---------------------------------------------------------------------------
# AST Node Definitions
# ---------------------------------------------------------------------------

@dataclass
class LayerDef:
    """A single layer in the network definition."""

    layer_type: str       # "input", "hidden", or "output"
    size: int             # number of neurons
    activation: str       # "relu", "sigmoid", "tanh", "softmax", "none"


@dataclass
class NetworkDef:
    """The network architecture definition."""

    name: str
    layers: List[LayerDef] = field(default_factory=list)


@dataclass
class DataBlock:
    """Configuration for loading training data."""

    file: str = ""
    target: str = ""
    normalize: bool = False
    split: float = 0.8


@dataclass
class TrainBlock:
    """Configuration for training the network."""

    epochs: int = 100
    learning_rate: float = 0.01
    batch_size: int = 32
    loss: str = "mse"
    save_weights: str = ""
    print_every: int = 10


@dataclass
class PredictBlock:
    """Configuration for running inference."""

    load_weights: str = ""
    input_data: List[float] = field(default_factory=list)


@dataclass
class Program:
    """The top-level AST node representing a complete .nn program."""

    network: Optional[NetworkDef] = None
    data: Optional[DataBlock] = None
    train: Optional[TrainBlock] = None
    predict: Optional[PredictBlock] = None


# ---------------------------------------------------------------------------
# Parser Error
# ---------------------------------------------------------------------------

class ParseError(Exception):
    """Raised when the parser encounters an unexpected token."""

    def __init__(self, message: str, token: Token):
        self.token = token
        super().__init__(
            f"Parse error at line {token.line}, col {token.col}: {message} "
            f"(got {token.type.name} = {token.value!r})"
        )


# ---------------------------------------------------------------------------
# Activation and loss token sets
# ---------------------------------------------------------------------------

ACTIVATION_TOKENS = {
    TokenType.RELU, TokenType.SIGMOID, TokenType.TANH,
    TokenType.SOFTMAX, TokenType.NONE_ACT,
}

ACTIVATION_MAP = {
    TokenType.RELU: "relu",
    TokenType.SIGMOID: "sigmoid",
    TokenType.TANH: "tanh",
    TokenType.SOFTMAX: "softmax",
    TokenType.NONE_ACT: "none",
}

LOSS_TOKENS = {TokenType.CROSS_ENTROPY, TokenType.MSE}

LOSS_MAP = {
    TokenType.CROSS_ENTROPY: "cross_entropy",
    TokenType.MSE: "mse",
}


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class Parser:
    """
    Parses a list of tokens into an AST (Program).

    Usage:
        parser = Parser(tokens)
        program = parser.parse()
    """

    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0

    def _current(self) -> Token:
        """Return the current token."""
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        # Return a synthetic EOF if we somehow go past the end
        return Token(TokenType.EOF, None, -1, -1)

    def _advance(self) -> Token:
        """Consume the current token and return it."""
        tok = self._current()
        self.pos += 1
        return tok

    def _expect(self, token_type: TokenType) -> Token:
        """Consume the current token if it matches, otherwise raise ParseError."""
        tok = self._current()
        if tok.type != token_type:
            raise ParseError(f"Expected {token_type.name}", tok)
        return self._advance()

    def _skip_newlines(self):
        """Skip over any NEWLINE tokens."""
        while self._current().type == TokenType.NEWLINE:
            self._advance()

    def _expect_newline_or_rbrace(self):
        """Expect a newline, RBRACE, or EOF after a statement."""
        tok = self._current()
        if tok.type in (TokenType.NEWLINE, TokenType.RBRACE, TokenType.EOF):
            return
        raise ParseError("Expected newline or '}'", tok)

    # -------------------------------------------------------------------
    # Top-level parsing
    # -------------------------------------------------------------------

    def parse(self) -> Program:
        """
        Parse the token stream into a Program AST.

        Returns:
            A Program containing all parsed blocks.

        Raises:
            ParseError: If the token stream doesn't match the expected grammar.
        """
        program = Program()

        while self._current().type != TokenType.EOF:
            self._skip_newlines()
            tok = self._current()

            if tok.type == TokenType.EOF:
                break
            elif tok.type == TokenType.NETWORK:
                if program.network is not None:
                    raise ParseError("Duplicate 'network' block", tok)
                program.network = self._parse_network()
            elif tok.type == TokenType.DATA:
                if program.data is not None:
                    raise ParseError("Duplicate 'data' block", tok)
                program.data = self._parse_data()
            elif tok.type == TokenType.TRAIN:
                if program.train is not None:
                    raise ParseError("Duplicate 'train' block", tok)
                program.train = self._parse_train()
            elif tok.type == TokenType.PREDICT:
                if program.predict is not None:
                    raise ParseError("Duplicate 'predict' block", tok)
                program.predict = self._parse_predict()
            else:
                raise ParseError(f"Unexpected top-level token", tok)

        # Validation
        if program.network is None and program.predict is None:
            raise ParseError(
                "A program must have at least a 'network' or 'predict' block",
                self._current(),
            )

        return program

    # -------------------------------------------------------------------
    # Block parsers
    # -------------------------------------------------------------------

    def _parse_network(self) -> NetworkDef:
        """Parse: network <Name> { ... }"""
        self._expect(TokenType.NETWORK)
        name_tok = self._expect(TokenType.IDENTIFIER)
        self._skip_newlines()
        self._expect(TokenType.LBRACE)
        self._skip_newlines()

        network = NetworkDef(name=name_tok.value)

        while self._current().type != TokenType.RBRACE:
            self._skip_newlines()
            if self._current().type == TokenType.RBRACE:
                break

            tok = self._current()
            if tok.type == TokenType.INPUT:
                network.layers.append(self._parse_layer("input"))
            elif tok.type == TokenType.HIDDEN:
                network.layers.append(self._parse_layer("hidden"))
            elif tok.type == TokenType.OUTPUT:
                network.layers.append(self._parse_layer("output"))
            else:
                raise ParseError("Expected 'input', 'hidden', or 'output' layer", tok)

        self._expect(TokenType.RBRACE)

        # Validate layer order
        if not network.layers:
            raise ParseError("Network must have at least one layer", self._current())

        if network.layers[0].layer_type != "input":
            raise ParseError(
                "First layer must be 'input'",
                self._current(),
            )

        if network.layers[-1].layer_type != "output":
            raise ParseError(
                "Last layer must be 'output'",
                self._current(),
            )

        return network

    def _parse_layer(self, layer_type: str) -> LayerDef:
        """Parse: input <N> | hidden <N> <activation> | output <N> <activation>"""
        self._advance()  # consume layer keyword
        size_tok = self._expect(TokenType.NUMBER)

        if not isinstance(size_tok.value, int) or size_tok.value <= 0:
            raise ParseError(
                f"Layer size must be a positive integer, got {size_tok.value}",
                size_tok,
            )

        # Input layers don't have an activation
        activation = "none"
        if layer_type != "input" and self._current().type in ACTIVATION_TOKENS:
            act_tok = self._advance()
            activation = ACTIVATION_MAP[act_tok.type]

        self._expect_newline_or_rbrace()
        return LayerDef(layer_type=layer_type, size=size_tok.value, activation=activation)

    def _parse_data(self) -> DataBlock:
        """Parse: data { ... }"""
        self._expect(TokenType.DATA)
        self._skip_newlines()
        self._expect(TokenType.LBRACE)
        self._skip_newlines()

        data = DataBlock()

        while self._current().type != TokenType.RBRACE:
            self._skip_newlines()
            if self._current().type == TokenType.RBRACE:
                break

            tok = self._current()
            if tok.type == TokenType.FILE:
                self._advance()
                data.file = self._expect(TokenType.STRING).value
            elif tok.type == TokenType.TARGET:
                self._advance()
                data.target = self._expect(TokenType.STRING).value
            elif tok.type == TokenType.NORMALIZE:
                self._advance()
                data.normalize = self._expect(TokenType.BOOLEAN).value
            elif tok.type == TokenType.SPLIT:
                self._advance()
                data.split = self._expect(TokenType.NUMBER).value
            else:
                raise ParseError("Unexpected token in 'data' block", tok)

            self._expect_newline_or_rbrace()

        self._expect(TokenType.RBRACE)
        return data

    def _parse_train(self) -> TrainBlock:
        """Parse: train { ... }"""
        self._expect(TokenType.TRAIN)
        self._skip_newlines()
        self._expect(TokenType.LBRACE)
        self._skip_newlines()

        train = TrainBlock()

        while self._current().type != TokenType.RBRACE:
            self._skip_newlines()
            if self._current().type == TokenType.RBRACE:
                break

            tok = self._current()
            if tok.type == TokenType.EPOCHS:
                self._advance()
                train.epochs = self._expect(TokenType.NUMBER).value
            elif tok.type == TokenType.LEARNING_RATE:
                self._advance()
                train.learning_rate = self._expect(TokenType.NUMBER).value
            elif tok.type == TokenType.BATCH_SIZE:
                self._advance()
                train.batch_size = self._expect(TokenType.NUMBER).value
            elif tok.type == TokenType.LOSS:
                self._advance()
                loss_tok = self._current()
                if loss_tok.type not in LOSS_TOKENS:
                    raise ParseError("Expected 'cross_entropy' or 'mse'", loss_tok)
                self._advance()
                train.loss = LOSS_MAP[loss_tok.type]
            elif tok.type == TokenType.SAVE_WEIGHTS:
                self._advance()
                train.save_weights = self._expect(TokenType.STRING).value
            elif tok.type == TokenType.PRINT_EVERY:
                self._advance()
                train.print_every = self._expect(TokenType.NUMBER).value
            else:
                raise ParseError("Unexpected token in 'train' block", tok)

            self._expect_newline_or_rbrace()

        self._expect(TokenType.RBRACE)
        return train

    def _parse_predict(self) -> PredictBlock:
        """Parse: predict { ... }"""
        self._expect(TokenType.PREDICT)
        self._skip_newlines()
        self._expect(TokenType.LBRACE)
        self._skip_newlines()

        predict = PredictBlock()

        while self._current().type != TokenType.RBRACE:
            self._skip_newlines()
            if self._current().type == TokenType.RBRACE:
                break

            tok = self._current()
            if tok.type == TokenType.LOAD_WEIGHTS:
                self._advance()
                predict.load_weights = self._expect(TokenType.STRING).value
            elif tok.type == TokenType.INPUT:
                self._advance()
                predict.input_data = self._expect(TokenType.ARRAY).value
            else:
                raise ParseError("Unexpected token in 'predict' block", tok)

            self._expect_newline_or_rbrace()

        self._expect(TokenType.RBRACE)
        return predict
