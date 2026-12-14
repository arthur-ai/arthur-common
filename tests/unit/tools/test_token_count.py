import tiktoken

from arthur_common.tools.token_count import (
    TIKTOKEN_ENCODER,
    TokenCounter,
    count_tokens_from_messages,
    count_tokens_from_string,
)


def test_long_text_keeps_its_whitespace_when_counted():
    text = "word\n\n\tother  " * 1500
    encoder = tiktoken.get_encoding(TIKTOKEN_ENCODER)

    assert TokenCounter().count(text) == len(encoder.encode(text))


def test_messages_with_text_contents_are_counted():
    content_message = {"message": {"role": "user", "content": "where is my order"}}
    contents_message = {
        "message": {
            "role": "user",
            "contents": [
                {"message_content": {"type": "text", "text": "where is my order"}},
            ],
        },
    }

    assert count_tokens_from_messages([contents_message]) == count_tokens_from_messages(
        [content_message],
    )
    assert count_tokens_from_messages([contents_message])


def test_text_with_a_special_token_literal_is_counted_as_text():
    encoder = tiktoken.get_encoding(TIKTOKEN_ENCODER)
    short_text = "before <|endoftext|> after"
    long_text = short_text * 1500

    assert count_tokens_from_string(short_text) == len(
        encoder.encode_ordinary(short_text),
    )
    assert count_tokens_from_string(long_text) == len(
        encoder.encode_ordinary(long_text),
    )
