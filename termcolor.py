def colored(text, color=None, on_color=None, attrs=None):
    del color, on_color, attrs
    return text


def cprint(text, color=None, on_color=None, attrs=None, **kwargs):
    del color, on_color, attrs, kwargs
    print(text)
