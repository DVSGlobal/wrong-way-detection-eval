# Test your own

If yours does better, please open an issue and tell us.

## A vision model

```bash
pip install -e ".[models]"
wrongway evaluate --model claude-opus-5-6
```

It asks the model about the same 163 alarms, with [the same words](../wrongway/prompts), and adds it to the table. It saves every answer, so you can stop it and run it again later. With Claude Opus 5.6 it costs about $4.50. Before using a Claude model, set `ANTHROPIC_API_KEY` or sign in with `ant auth login`.

For a local model that can see pictures, start a [llama.cpp](https://github.com/ggml-org/llama.cpp) server and add its address:

```bash
wrongway evaluate --model any-name --url http://127.0.0.1:8080
```

## A tracker

```bash
pip install -e ".[trackers]"
wrongway evaluate --tracker bot_sort    # links 11 million boxes, in a minute or two
```

To test yours:

1. Write a Python file with a function `follow(frames)`. [The tracker we wrote first](../wrongway/trackers/first_tracker.py) is a short example, and [this page](../wrongway/trackers/__init__.py) says what goes in and what comes out.
2. Choose its settings on the first day: `wrongway evaluate --tracker yours.py --tuning`
3. Score it on the other days: `wrongway evaluate --tracker yours.py`
