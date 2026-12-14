import tiktoken

from arthur_common.tools.token_count import (
    TIKTOKEN_ENCODER,
    TokenCounter,
    count_tokens_from_messages,
)


def test_long_text_keeps_its_whitespace_when_counted():
    text = "word\n\n\tother  " * 1500
    encoder = tiktoken.get_encoding(TIKTOKEN_ENCODER)

    assert TokenCounter().count(text) == len(encoder.encode(text))
