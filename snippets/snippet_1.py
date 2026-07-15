def run_chain(text, critique_fn=critique):
    c = critique_fn(text)      # <- aquí puede ir critique() o su mock
    return improve(text, c)