import qutip
from typing import Literal
from itertools import groupby
import inspect as _inspect
from qutip.core.data.dispatch import _constructed_specialisation
_inspect.Parameter.POSITIONAL_ONLY


def all_dispatcher():
    """
    Return a list of all dispatcher instance.
    """
    return qutip.data.to.dispatchers.copy()


def all_data_format():
    """
    Return a list of all data format registered.
    Include the abstract `Data`
    """
    return [qutip.data.Data] + list(qutip.data.to.dtypes)


def _distpacher_name(dispatcher):
    """
    Some name are reused.
    data.trace and data.norm.trace both have __name__ = "trace"
    """
    if dispatcher is getattr(qutip.data, dispatcher.__name__, None):
        return dispatcher.__name__

    for attr in dir(qutip.data):
        submodule = getattr(qutip.data, attr)  # + extra
        if dispatcher is getattr(submodule, dispatcher.__name__, None):
            return attr + "." + dispatcher.__name__

    raise Exception


def _print_table(entries, title, formats):
    if len(entries) == 0: return
    print()
    print(f"*** {title} ***")
    width = max([len(name) for name, *_ in entries])
    ref_line = f"| {" " * width} |" + "|".join(
        f"{dtype.__name__:^10}" for dtype in formats
    ) + "|"

    print(ref_line)
    print("-" * len(ref_line))
    for line in entries:
        print(f"| {line[0]:<{width}} |" + "|".join(
            f"{str(entry):^10}" for entry in line[3]) + "|"
        )


def show_dispatcher(
    *,
    formats: list | None = None,
    num_input: int | None = None,
    output: bool | None = None,
    accept_partial: bool | None = False,
    order: Literal["num dispatch", "alphabetical"] = "num dispatch"
):
    """
    Print a table of all dispatchers respecting passed conditions.
    """
    def _has_specializations(dispatch, format):
        if accept_partial:
            return any((format in spe) for spe in dispatch._specialisations)
        return (format,) * dispatch._n_dispatch in dispatch._specialisations

    if formats is None:
        formats = all_data_format()

    dispatchers = all_dispatcher()

    entries = []
    for disp in dispatchers:
        if output is not None and output != disp.output:
            continue
        if num_input is not None and num_input != disp._n_inputs:
            continue
        specializations = [
            _has_specializations(disp, format)
            for format in formats
        ]
        entries.append((
            _distpacher_name(disp),
            disp._n_inputs,
            disp.output,
            specializations,
        ))

    entries = sorted(entries, key=lambda val: val[0])
    if order == "alphabetical":
        _print_table(entries, "specializations", formats)

    elif order == "num dispatch":
        key = lambda val: val[1] + val[2]/2
        entries = sorted(entries, key=key)
        for k, g in groupby(entries, key=key):
            titles = {
                0.5: "Output only specialization",
                1.5: "Unitary specialization",
                1.0: "Matrix -> scalar specialization",
                2.5: "Binary specialization",
                2.0: "Binary measurement specialization",
                3.5: "Ternary specialization",
                3.0: "Ternary measurement specialization",
            }
            title = titles[k] if k in titles else "other specialization"
            _print_table(list(g), title, formats)


def bold(txt):
    return "\033[1m" + txt + "\033[0m"


def bold_in_str(word, line):
    split = line.split(word)
    return bold(word).join(split)


def _signature(disp):
    name = disp.__name__
    sign = str(disp.__signature__)
    out = " -> " + bold("out") if disp.output else ""
    for var in disp.inputs:
        sign = bold_in_str(var, sign)

    return name + sign + out


def print_specialization(dispatcher, print_indirect=False):
    """
    Print detailled info about a specialization.

    If ``print_indirect`` is true, it will print the path taken by every 
    mix of format missing pattern.
    """
    N_layer = dispatcher._n_dispatch
    print("--- qutip.data." + bold(_distpacher_name(dispatcher)) + " ---\n")
    print("Signature:")
    print("    ", _signature(dispatcher))
    print("\nRegistered specializations:")
    for key, func in dispatcher._specialisations.items():
        print(
            f"    {func.__name__}("
            + ", ".join([dtype.__name__ for dtype in key])
            + ")"
        )

    if (
        (qutip.core.data.Data,) * dispatcher._n_dispatch
        in dispatcher._specialisations
    ):
        print(
            "\n" + bold("Has generic function:"),
            dispatcher._specialisations[
                (qutip.core.data.Data,) * dispatcher._n_dispatch
            ].__name__
        )
        print_indirect = False

    if not print_indirect:
        return

    print("\nIndirect specializations:")
    for k, func in dispatcher._lookup.items():
        if not isinstance(func, _constructed_specialisation):
            continue
        if len(k) != dispatcher._n_dispatch:
            # No output version in lookup
            continue
        if dispatcher.output and len(k) == dispatcher._n_dispatch:
            tos = tuple(
                converter.to for converter in func._converters[:-1]
            ) + (func._converters[-1].from_,)
        else:
            tos = tuple(converter.to for converter in func._converters)
        func_used = dispatcher._specialisations[tos].__name__
        name = _distpacher_name(dispatcher)

        if dispatcher.output:
            print(
                "    "
                + func_used
                + "("
                + ", ".join([f.from_.__name__ for f in func._converters[:-1]])
                + ") -> "
                + func._converters[-1].to.__name__
            )
        else:
            print(
                "    "
                + func_used
                + "("
                + ", ".join([f.from_.__name__ for f in func._converters])
                + ")"
            )
