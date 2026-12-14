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
