"""The CPUs that code compiled by Blood runs on, and how an extension module checks for one."""

from __future__ import annotations

import os
import platform

MACHINE = platform.machine().lower()
"""`x86_64`, `aarch64` on Linux, or `arm64` on a Mac."""

# What a check reads for each feature: (CPUID leaf, register, bit, saved register state) on x86-64,
# and the bit of `getauxval(AT_HWCAP)` on Linux arm64.
_X86 = {
    "SSE3": (0, 2, 0, 0), "SSSE3": (0, 2, 9, 0), "SSE4.1": (0, 2, 19, 0),
    "SSE4.2": (0, 2, 20, 0), "POPCNT": (0, 2, 23, 0), "CMPXCHG16B": (0, 2, 13, 0),
    "LAHF": (2, 2, 0, 0), "AVX": (0, 2, 28, 0x6), "AVX2": (1, 1, 5, 0x6), "BMI1": (1, 1, 3, 0),
    "BMI2": (1, 1, 8, 0), "F16C": (0, 2, 29, 0x6), "FMA": (0, 2, 12, 0x6),
    "LZCNT": (2, 2, 5, 0), "MOVBE": (0, 2, 22, 0), "AVX-512F": (1, 1, 16, 0xE6),
    "AVX-512BW": (1, 1, 30, 0xE6), "AVX-512CD": (1, 1, 28, 0xE6),
    "AVX-512DQ": (1, 1, 17, 0xE6), "AVX-512VL": (1, 1, 31, 0xE6),
}  # fmt: skip
_ARM = {"CRC32": 7, "LSE atomics": 8, "RDM": 12, "dot product": 20}

_V2 = ("SSE3", "SSSE3", "SSE4.1", "SSE4.2", "POPCNT", "CMPXCHG16B", "LAHF")
_V3 = (*_V2, "AVX", "AVX2", "BMI1", "BMI2", "F16C", "FMA", "LZCNT", "MOVBE")
_V4 = (*_V3, "AVX-512F", "AVX-512BW", "AVX-512CD", "AVX-512DQ", "AVX-512VL")
NEEDS = {
    "x86_64": {
        "default": ("x86-64-v3", _V3),
        "generic": ("x86-64", ()),
        "x86-64": ("x86-64", ()),
        "x86-64-v2": ("x86-64-v2", _V2),
        "x86-64-v3": ("x86-64-v3", _V3),
        "x86-64-v4": ("x86-64-v4", _V4),
    },
    "aarch64": {
        "default": ("armv8.2-a with dot product", tuple(_ARM)),
        "generic": ("armv8-a", ()),
    },
    "arm64": {"default": ("Apple M1", ()), "generic": ("Apple M1", ())},
}
"""For each `BLOOD_CPU` that transfuse knows, by machine: the CPUs it is for, and what they have.
`default` is Blood's own choice. Every Mac with Apple silicon runs what Blood compiles for it."""
KNOWN = sorted({level for levels in NEEDS.values() for level in levels})
MESSAGE = "this CPU can't run code compiled for "
"""The start of the ImportError from a module that this CPU can't run."""


def current() -> str:
    """The CPU that a build is for: `BLOOD_CPU`, or `default`."""
    return os.environ.get("BLOOD_CPU", "").strip() or "default"


def levels(wanted: list[str]) -> list[str]:
    """The levels in `wanted` that apply to this machine, fastest first, without duplicates that
    need the same features."""
    for level in wanted:
        if level not in KNOWN:
            raise ValueError(f"unknown CPU target `{level}`; the known ones are {', '.join(KNOWN)}")
    here = NEEDS.get(MACHINE, {})
    kept = {here[level][1]: level for level in reversed(wanted) if level in here}
    if not kept:
        raise ValueError(f"none of {', '.join(wanted)} is for {MACHINE} CPUs")
    return [kept[needs] for needs in sorted(kept, key=len, reverse=True)]


def check_source(level: str) -> str:
    """C for `tf_cpu_lacks`, which says why this CPU can't run code compiled for `level`, or
    returns NULL if it can."""
    name, needs = NEEDS.get(MACHINE, {}).get(level, (level, ()))
    lines = ["const char *tf_cpu_lacks(void);", ""]
    if MACHINE == "x86_64" and needs:
        lines += [
            "#include <cpuid.h>",
            "",
            "const char *tf_cpu_lacks(void)",
            "{",
            "    unsigned int leaf[3][4] = {{0}}, saved = 0, high = 0;",
            "    __get_cpuid(1, &leaf[0][0], &leaf[0][1], &leaf[0][2], &leaf[0][3]);",
            "    __get_cpuid_count(7, 0, &leaf[1][0], &leaf[1][1], &leaf[1][2], &leaf[1][3]);",
            "    __get_cpuid(0x80000001, &leaf[2][0], &leaf[2][1], &leaf[2][2], &leaf[2][3]);",
            "    if (leaf[0][2] >> 27 & 1) { /* which registers the system saves for a thread */",
            '        __asm__("xgetbv" : "=a"(saved), "=d"(high) : "c"(0));',
            "    }",
        ]
        for feature in needs:
            at, register, bit, state = _X86[feature]
            test = f"!(leaf[{at}][{register}] >> {bit} & 1)"
            if state:
                test += f" || (saved & {state:#x}) != {state:#x}"
            lines += [f"    if ({test}) {{", f"        return {_message(name, feature)};", "    }"]
        lines += ["    return 0;", "}"]
    elif MACHINE == "aarch64" and needs:
        lines += [
            "#include <sys/auxv.h>",
            "",
            "const char *tf_cpu_lacks(void)",
            "{",
            "    unsigned long has = getauxval(AT_HWCAP);",
        ]
        for feature in needs:
            lines += [f"    if (!(has >> {_ARM[feature]} & 1)) {{"]
            lines += [f"        return {_message(name, feature)};", "    }"]
        lines += ["    return 0;", "}"]
    else:
        lines += ["const char *tf_cpu_lacks(void) { return 0; }"]
    return "\n".join([*lines, ""])


def start_source(module: str, abi: str) -> str:
    """C source for the extension's module init function. Kept in C so the CPU check runs before
    any Blood-compiled code executes."""
    entry = "PyModExport" if abi == "abi3t" else "PyInit"
    return _START.format(entry=entry, module=module)


_START = """\
void PyErr_SetString(void *kind, const char *message);
extern void *PyExc_ImportError;
void *tf_module(void);

__attribute__((visibility("default"))) void *{entry}_{module}(void)
{{
    const char *lacks = tf_cpu_lacks();
    if (lacks) {{
        PyErr_SetString(PyExc_ImportError, lacks);
        return 0;
    }}
    return tf_module();
}}
"""


def _message(name: str, feature: str) -> str:
    return f'"{MESSAGE}{name}: it lacks {feature}"'


def file_name(module: str, level: str, suffix: str) -> str:
    """The file name of `module` built for `level`, in a wheel with several builds."""
    return f"{module}.{level.replace('-', '_')}{suffix}"


def loader(module: str, levels: list[str], suffix: str) -> str:
    """Python code that replaces itself with the first build of `module` that this CPU can run."""
    files = [file_name(module, level, suffix) for level in levels]
    return _LOADER.format(files=files, message=MESSAGE)


_LOADER = '''\
"""Loads the fastest build of this extension module that the CPU can run."""

import importlib.machinery
import importlib.util
import os
import sys


def _load():
    for file in {files!r}:
        path = os.path.join(os.path.dirname(__file__), file)
        loader = importlib.machinery.ExtensionFileLoader(__name__, path)
        spec = importlib.util.spec_from_file_location(__name__, path, loader=loader)
        try:
            module = importlib.util.module_from_spec(spec)
        except ImportError as error:
            if not str(error).startswith({message!r}):
                raise
            lacks = error
            continue
        sys.modules[__name__] = module
        loader.exec_module(module)
        return
    raise lacks


_load()
'''
